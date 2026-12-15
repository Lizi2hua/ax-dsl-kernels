/* SPDX-License-Identifier: Apache-2.0
 *
 * Fast software NVMe -> AX8860 CMM weight reader.
 *
 * Design (validated on AX8860 PHY2 HMB=0 ZHITAI TiPlus9100):
 *  - Persistent POSIX worker pool (up to 16 threads, fork-safe) with private
 *    4 KiB-aligned bounce buffers (default 12 x 1 MiB = 12 MiB fixed OS RAM).
 *  - Persistent pre-faulted CMM slab mappings (h3_cmm_register_slab): maps the
 *    frozen CmmArena weight slab once at startup (zero VmRSS cost) and avoids
 *    millions of per-call VM_PFNMAP demand minor page faults during inference.
 *  - Lock-free dynamic chunk work-stealing across a single file or a multi-file
 *    batch so the NVMe submission queues stay sequentially fed without barrier
 *    stalls between files.
 *  - O_DIRECT reads bypass the Linux page cache completely (zero page-cache
 *    churn or kswapd pressure), with automatic buffered fallback on filesystems
 *    that reject O_DIRECT (e.g. tmpfs).
 *  - Arbitrary unaligned (offset, length, pa) slices are supported bit-for-bit
 *    by aligning O_DIRECT extents outward to 4 KiB and streaming only the
 *    exact requested byte range into uncached CMM (AX_SYS_Mmap).
 *  - On aarch64, writes use 128-bit NEON non-temporal stores (STNP) plus a
 *    full-system DSB SY barrier on worker completion so external NPU AXI
 *    masters observe every byte with zero CPU cache-coherency risk.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define H3_MAX_WORKERS     16
#define H3_BATCH_WINDOW    64
#define H3_MAX_SLABS       32
#define H3_MMAP_WINDOW_MAX (2ULL << 30) /* 2 GiB safe window for temporary AX_SYS_Mmap */

typedef void* (*ax_sys_mmap_fn)(uint64_t phy_addr, uint64_t size);
typedef int (*ax_sys_munmap_fn)(void* vir_addr, uint64_t size);

static ax_sys_mmap_fn   g_ax_mmap   = NULL;
static ax_sys_munmap_fn g_ax_munmap = NULL;
static pthread_mutex_t  g_sys_mu    = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    uint64_t pa;
    uint64_t size;
    void*    map_base;
    uint64_t map_size;
    uint8_t* base_va;
} MappedSlab;

static pthread_mutex_t g_slab_mu = PTHREAD_MUTEX_INITIALIZER;
static MappedSlab      g_slabs[H3_MAX_SLABS];
static int             g_num_slabs       = 0;
static pid_t           g_slab_pid        = 0;
static int             g_slab_atexit_reg = 0;

static void reset_slabs_if_forked_locked(void) {
    pid_t self = getpid();
    if (g_slab_pid != self) {
        memset(g_slabs, 0, sizeof(g_slabs));
        g_num_slabs = 0;
        g_slab_pid  = self;
    }
}

static void unmap_all_slabs_atexit(void) {
    pid_t self = getpid();
    if (g_slab_pid != self || !g_ax_munmap) {
        return;
    }
    for (int i = 0; i < g_num_slabs; i++) {
        if (g_slabs[i].map_base) {
            g_ax_munmap(g_slabs[i].map_base, g_slabs[i].map_size);
            g_slabs[i].map_base = NULL;
        }
    }
    g_num_slabs = 0;
}

static uint8_t* find_registered_slab_va(uint64_t pa, uint64_t length) {
    uint8_t* found = NULL;
    pthread_mutex_lock(&g_slab_mu);
    reset_slabs_if_forked_locked();
    for (int i = 0; i < g_num_slabs; i++) {
        uint64_t s_pa = g_slabs[i].pa;
        uint64_t s_sz = g_slabs[i].size;
        if (pa >= s_pa && length <= s_sz && (pa - s_pa) <= (s_sz - length)) {
            found = g_slabs[i].base_va + (pa - s_pa);
            break;
        }
    }
    pthread_mutex_unlock(&g_slab_mu);
    return found;
}

static int resolve_ax_sys(void) {
    if (g_ax_mmap && g_ax_munmap) {
        return 0;
    }
    pthread_mutex_lock(&g_sys_mu);
    if (!g_ax_mmap || !g_ax_munmap) {
        void* lib = dlopen("/opt/lib/libax_sys.so", RTLD_NOW | RTLD_NOLOAD);
        if (!lib) {
            lib = dlopen("/opt/lib/libax_sys.so", RTLD_NOW);
        }
        if (!lib) {
            pthread_mutex_unlock(&g_sys_mu);
            return -ENOSYS;
        }
        g_ax_mmap   = (ax_sys_mmap_fn)dlsym(lib, "AX_SYS_Mmap");
        g_ax_munmap = (ax_sys_munmap_fn)dlsym(lib, "AX_SYS_Munmap");
        if (!g_ax_mmap || !g_ax_munmap) {
            g_ax_mmap   = NULL;
            g_ax_munmap = NULL;
            pthread_mutex_unlock(&g_sys_mu);
            return -ENOSYS;
        }
    }
    pthread_mutex_unlock(&g_sys_mu);
    return 0;
}

static inline void memcpy_cmm_stream(void* dst, const void* src, size_t n) {
#if defined(__aarch64__)
    uint8_t*       d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    while (n > 0 && (((uintptr_t)d) & 15ULL)) {
        *d++ = *s++;
        n--;
    }
    size_t n128 = n & ~127ULL;
    size_t i    = 0;
    for (; i < n128; i += 128) {
        __asm__ volatile(
            "prfm pldl1strm, [%0, #512]\n\t"
            "ldp q0, q1, [%0, #0]\n\t"
            "ldp q2, q3, [%0, #32]\n\t"
            "ldp q4, q5, [%0, #64]\n\t"
            "ldp q6, q7, [%0, #96]\n\t"
            "stnp q0, q1, [%1, #0]\n\t"
            "stnp q2, q3, [%1, #32]\n\t"
            "stnp q4, q5, [%1, #64]\n\t"
            "stnp q6, q7, [%1, #96]\n\t"
            :
            : "r"(s + i), "r"(d + i)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
    }
    if (i < n) {
        memcpy(d + i, s + i, n - i);
    }
#else
    memcpy(dst, src, n);
#endif
}

static inline void cmm_store_barrier(void) {
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    atomic_thread_fence(memory_order_seq_cst);
#endif
}

typedef struct {
    int              fds[H3_BATCH_WINDOW];
    int              direct[H3_BATCH_WINDOW];
    uint64_t         file_sizes[H3_BATCH_WINDOW];
    uint64_t         req_offs[H3_BATCH_WINDOW];
    uint64_t         req_lens[H3_BATCH_WINDOW];
    uint8_t*         dst_vas[H3_BATCH_WINDOW];
    uint64_t         prefix_chunks[H3_BATCH_WINDOW + 1];
    int              nitems;
    uint64_t         total_chunks;
    size_t           chunk_sz;
    _Atomic uint64_t next_chunk;
    _Atomic uint64_t total_copied;
    _Atomic int      first_err;
} BatchWork;

/* Persistent thread pool (protected by g_submit_mu, fork-safe via g_pool_pid). */
typedef struct {
    pthread_t tid;
    uint8_t*  buf;
    size_t    buf_cap;
    int       id;
} PoolWorker;

static pthread_mutex_t g_submit_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_mu   = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cv_start  = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_cv_done   = PTHREAD_COND_INITIALIZER;

static PoolWorker g_workers[H3_MAX_WORKERS];
static int        g_num_spawned    = 0;
static pid_t      g_pool_pid       = 0;
static uint64_t   g_gen            = 0;
static int        g_active_workers = 0;
static int        g_remaining      = 0;
static BatchWork* g_cur_work       = NULL;

static int ensure_bounce_buf(PoolWorker* w, size_t need) {
    if (w->buf && w->buf_cap >= need) {
        return 0;
    }
    void* new_buf = NULL;
    if (posix_memalign(&new_buf, 4096, need) != 0) {
        return -ENOMEM;
    }
    memset(new_buf, 0, need);
    free(w->buf);
    w->buf     = (uint8_t*)new_buf;
    w->buf_cap = need;
    return 0;
}

static void execute_work_on_worker(PoolWorker* w, BatchWork* work) {
    if (ensure_bounce_buf(w, work->chunk_sz) != 0) {
        int expected = 0;
        atomic_compare_exchange_strong(&work->first_err, &expected, ENOMEM);
        return;
    }
    uint8_t*     buf = w->buf;
    const size_t csz = work->chunk_sz;

    for (;;) {
        if (atomic_load_explicit(&work->first_err, memory_order_relaxed) != 0) {
            break;
        }
        uint64_t cid = atomic_fetch_add_explicit(&work->next_chunk, 1, memory_order_relaxed);
        if (cid >= work->total_chunks) {
            break;
        }

        int lo = 0, hi = work->nitems - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (work->prefix_chunks[mid] <= cid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        int      ii      = lo;
        uint64_t local_c = cid - work->prefix_chunks[ii];
        uint64_t req_off = work->req_offs[ii];
        uint64_t req_len = work->req_lens[ii];
        uint64_t req_end = req_off + req_len;

        uint64_t read_off;
        uint64_t read_len;
        if (work->direct[ii]) {
            uint64_t a0 = req_off & ~4095ULL;
            uint64_t a1 = (req_end + 4095ULL) & ~4095ULL;
            read_off    = a0 + local_c * csz;
            read_len    = (read_off + csz > a1) ? (a1 - read_off) : csz;
        } else {
            read_off = req_off + local_c * csz;
            read_len = (read_off + csz > req_end) ? (req_end - read_off) : csz;
        }

        uint64_t       done = 0;
        const uint64_t fsz  = work->file_sizes[ii];
        while (done < read_len && read_off + done < fsz) {
            ssize_t r = pread(work->fds[ii], buf + done, (size_t)(read_len - done), (off_t)(read_off + done));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                int expected = 0;
                atomic_compare_exchange_strong(&work->first_err, &expected, errno ? errno : EIO);
                return;
            }
            if (r == 0) {
                break;
            }
            done += (uint64_t)r;
            if (work->direct[ii] && (done & 4095ULL)) {
                /* Short unaligned O_DIRECT return can only happen at EOF; do not issue unaligned pread. */
                break;
            }
        }

        uint64_t vs = (read_off < req_off) ? req_off : read_off;
        uint64_t ve = (read_off + done > req_end) ? req_end : (read_off + done);
        if (ve > vs) {
            size_t copy_n = (size_t)(ve - vs);
            memcpy_cmm_stream(work->dst_vas[ii] + (vs - req_off), buf + (vs - read_off), copy_n);
            atomic_fetch_add_explicit(&work->total_copied, (uint64_t)copy_n, memory_order_relaxed);
        }
    }

    cmm_store_barrier();
}

static void* pool_worker_main(void* arg) {
    PoolWorker* w        = (PoolWorker*)arg;
    uint64_t    seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&g_pool_mu);
        while (g_gen == seen_gen) {
            pthread_cond_wait(&g_cv_start, &g_pool_mu);
        }
        seen_gen          = g_gen;
        int        active = g_active_workers;
        BatchWork* work   = g_cur_work;
        pthread_mutex_unlock(&g_pool_mu);

        if (w->id < active && work != NULL) {
            execute_work_on_worker(w, work);
            pthread_mutex_lock(&g_pool_mu);
            g_remaining--;
            if (g_remaining == 0) {
                pthread_cond_signal(&g_cv_done);
            }
            pthread_mutex_unlock(&g_pool_mu);
        }
    }
    return NULL;
}

static int ensure_pool(int needed, size_t chunk_sz) {
    pid_t self = getpid();
    if (g_pool_pid != self) {
        pthread_mutex_init(&g_pool_mu, NULL);
        pthread_cond_init(&g_cv_start, NULL);
        pthread_cond_init(&g_cv_done, NULL);
        memset(g_workers, 0, sizeof(g_workers));
        g_num_spawned    = 0;
        g_gen            = 0;
        g_active_workers = 0;
        g_remaining      = 0;
        g_cur_work       = NULL;
        g_pool_pid       = self;
    }

    if (needed > H3_MAX_WORKERS) {
        needed = H3_MAX_WORKERS;
    }
    if (needed < 1) {
        needed = 1;
    }

    while (g_num_spawned < needed) {
        int id                = g_num_spawned;
        g_workers[id].id      = id;
        g_workers[id].buf     = NULL;
        g_workers[id].buf_cap = 0;
        if (ensure_bounce_buf(&g_workers[id], chunk_sz) != 0) {
            return -ENOMEM;
        }
        int rc = pthread_create(&g_workers[id].tid, NULL, pool_worker_main, &g_workers[id]);
        if (rc != 0) {
            free(g_workers[id].buf);
            g_workers[id].buf     = NULL;
            g_workers[id].buf_cap = 0;
            return -rc;
        }
        pthread_detach(g_workers[id].tid);
        g_num_spawned++;
    }
    return 0;
}

static int run_window(int                count,
                      const char* const* paths,
                      const uint64_t*    offsets,
                      const uint64_t*    lengths,
                      const uint64_t*    pas,
                      int                num_threads,
                      size_t             chunk_bytes) {
    if (count <= 0 || count > H3_BATCH_WINDOW) {
        return -EINVAL;
    }
    int rc = resolve_ax_sys();
    if (rc != 0) {
        return rc;
    }

    long     page_sz_l = sysconf(_SC_PAGESIZE);
    uint64_t page_sz   = (page_sz_l > 0) ? (uint64_t)page_sz_l : 4096ULL;

    if (chunk_bytes < 65536) {
        chunk_bytes = 65536;
    }
    chunk_bytes = (chunk_bytes + 4095ULL) & ~4095ULL;
    if (chunk_bytes > (4ULL << 20)) {
        chunk_bytes = 4ULL << 20;
    }
    if (num_threads < 1) {
        num_threads = 1;
    }
    if (num_threads > H3_MAX_WORKERS) {
        num_threads = H3_MAX_WORKERS;
    }

    BatchWork work;
    memset(&work, 0, sizeof(work));
    for (int i = 0; i < count; i++) {
        work.fds[i] = -1;
    }

    void*    map_bases[H3_BATCH_WINDOW];
    uint64_t map_sizes[H3_BATCH_WINDOW];
    memset(map_bases, 0, sizeof(map_bases));
    memset(map_sizes, 0, sizeof(map_sizes));

    uint64_t expected_total = 0;
    int      err            = 0;

    work.prefix_chunks[0] = 0;
    for (int i = 0; i < count; i++) {
        if (lengths[i] == 0) {
            work.prefix_chunks[i + 1] = work.prefix_chunks[i];
            continue;
        }

        int use_direct = 1;
        int fd         = open(paths[i], O_RDONLY | O_DIRECT);
        if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM)) {
            use_direct = 0;
            fd         = open(paths[i], O_RDONLY);
        }
        if (fd < 0) {
            err = -(errno ? errno : EIO);
            goto cleanup;
        }
        work.fds[i]    = fd;
        work.direct[i] = use_direct;

        struct stat st;
        if (fstat(fd, &st) != 0) {
            err = -(errno ? errno : EIO);
            goto cleanup;
        }
        if (offsets[i] > (uint64_t)st.st_size || lengths[i] > (uint64_t)st.st_size - offsets[i]) {
            err = -ERANGE;
            goto cleanup;
        }
        work.file_sizes[i] = (uint64_t)st.st_size;

        uint8_t* cached_va = find_registered_slab_va(pas[i], lengths[i]);
        if (cached_va != NULL) {
            work.dst_vas[i] = cached_va;
        } else {
            if (lengths[i] > H3_MMAP_WINDOW_MAX) {
                err = -EFBIG;
                goto cleanup;
            }
            uint64_t delta = pas[i] % page_sz;
            uint64_t m_pa  = pas[i] - delta;
            uint64_t m_sz  = lengths[i] + delta;
            void*    va    = g_ax_mmap(m_pa, m_sz);
            if (!va || va == (void*)(uintptr_t)(-1)) {
                err = -ENOMEM;
                goto cleanup;
            }
            map_bases[i]    = va;
            map_sizes[i]    = m_sz;
            work.dst_vas[i] = (uint8_t*)va + delta;
        }

        work.req_offs[i] = offsets[i];
        work.req_lens[i] = lengths[i];
        expected_total += lengths[i];

        uint64_t span;
        if (use_direct) {
            uint64_t a0 = offsets[i] & ~4095ULL;
            uint64_t a1 = (offsets[i] + lengths[i] + 4095ULL) & ~4095ULL;
            span        = a1 - a0;
        } else {
            span = lengths[i];
        }
        uint64_t nchunks          = (span + chunk_bytes - 1) / chunk_bytes;
        work.prefix_chunks[i + 1] = work.prefix_chunks[i] + nchunks;
    }

    work.nitems       = count;
    work.total_chunks = work.prefix_chunks[count];
    work.chunk_sz     = chunk_bytes;
    atomic_init(&work.next_chunk, 0);
    atomic_init(&work.total_copied, 0);
    atomic_init(&work.first_err, 0);

    if (work.total_chunks > 0) {
        int active = num_threads;
        if ((uint64_t)active > work.total_chunks) {
            active = (int)work.total_chunks;
        }

        pthread_mutex_lock(&g_submit_mu);
        err = ensure_pool(active, chunk_bytes);
        if (err == 0) {
            pthread_mutex_lock(&g_pool_mu);
            g_cur_work       = &work;
            g_active_workers = active;
            g_remaining      = active;
            g_gen++;
            pthread_cond_broadcast(&g_cv_start);
            while (g_remaining > 0) {
                pthread_cond_wait(&g_cv_done, &g_pool_mu);
            }
            g_cur_work = NULL;
            pthread_mutex_unlock(&g_pool_mu);
        }
        pthread_mutex_unlock(&g_submit_mu);

        if (err == 0) {
            int werr = atomic_load(&work.first_err);
            if (werr != 0) {
                err = -werr;
            } else if (atomic_load(&work.total_copied) != expected_total) {
                err = -EIO;
            }
        }
    }

cleanup:
    for (int i = 0; i < count; i++) {
        if (map_bases[i]) {
            if (g_ax_munmap(map_bases[i], map_sizes[i]) != 0 && err == 0) {
                err = -EIO;
            }
        }
        if (work.fds[i] >= 0) {
            if (!work.direct[i] && lengths[i] > 0) {
                (void)posix_fadvise(work.fds[i], (off_t)offsets[i], (off_t)lengths[i], POSIX_FADV_DONTNEED);
            }
            close(work.fds[i]);
        }
    }
    return err;
}

int h3_cmm_read_single(
    const char* path, uint64_t offset, uint64_t length, uint64_t pa, int num_threads, size_t chunk_bytes) {
    if (!path) {
        return -EINVAL;
    }
    if (length == 0) {
        return 0;
    }
    if (find_registered_slab_va(pa, length) != NULL) {
        return run_window(1, &path, &offset, &length, &pa, num_threads, chunk_bytes);
    }
    uint64_t done = 0;
    while (done < length) {
        uint64_t win = length - done;
        if (win > H3_MMAP_WINDOW_MAX) {
            win = H3_MMAP_WINDOW_MAX;
        }
        uint64_t cur_off = offset + done;
        uint64_t cur_pa  = pa + done;
        int      rc      = run_window(1, &path, &cur_off, &win, &cur_pa, num_threads, chunk_bytes);
        if (rc != 0) {
            return rc;
        }
        done += win;
    }
    return 0;
}

int h3_cmm_read_batch(int                count,
                      const char* const* paths,
                      const uint64_t*    offsets,
                      const uint64_t*    lengths,
                      const uint64_t*    pas,
                      int                num_threads,
                      size_t             chunk_bytes) {
    if (count < 0 || (count > 0 && (!paths || !offsets || !lengths || !pas))) {
        return -EINVAL;
    }
    int pos = 0;
    while (pos < count) {
        if (lengths[pos] > H3_MMAP_WINDOW_MAX && find_registered_slab_va(pas[pos], lengths[pos]) == NULL) {
            int rc = h3_cmm_read_single(paths[pos], offsets[pos], lengths[pos], pas[pos], num_threads, chunk_bytes);
            if (rc != 0) {
                return rc;
            }
            pos++;
            continue;
        }
        int end = pos;
        while (end < count && (end - pos) < H3_BATCH_WINDOW &&
               (lengths[end] <= H3_MMAP_WINDOW_MAX || find_registered_slab_va(pas[end], lengths[end]) != NULL)) {
            end++;
        }
        int rc = run_window(end - pos, paths + pos, offsets + pos, lengths + pos, pas + pos, num_threads, chunk_bytes);
        if (rc != 0) {
            return rc;
        }
        pos = end;
    }
    return 0;
}

int h3_cmm_register_slab(uint64_t pa, uint64_t size, int prefault) {
    if (size == 0 || pa == 0) {
        return -EINVAL;
    }
    int rc = resolve_ax_sys();
    if (rc != 0) {
        return rc;
    }

    long     page_sz_l = sysconf(_SC_PAGESIZE);
    uint64_t page_sz   = (page_sz_l > 0) ? (uint64_t)page_sz_l : 4096ULL;

    pthread_mutex_lock(&g_slab_mu);
    reset_slabs_if_forked_locked();
    for (int i = 0; i < g_num_slabs; i++) {
        if (g_slabs[i].pa == pa && g_slabs[i].size == size) {
            pthread_mutex_unlock(&g_slab_mu);
            return 0;
        }
    }
    if (g_num_slabs >= H3_MAX_SLABS) {
        pthread_mutex_unlock(&g_slab_mu);
        return -ENOSPC;
    }

    uint64_t delta = pa % page_sz;
    uint64_t m_pa  = pa - delta;
    uint64_t m_sz  = size + delta;
    void*    va    = g_ax_mmap(m_pa, m_sz);
    if (!va || va == (void*)(uintptr_t)(-1)) {
        pthread_mutex_unlock(&g_slab_mu);
        return -ENOMEM;
    }
    uint8_t* base_va              = (uint8_t*)va + delta;
    g_slabs[g_num_slabs].pa       = pa;
    g_slabs[g_num_slabs].size     = size;
    g_slabs[g_num_slabs].map_base = va;
    g_slabs[g_num_slabs].map_size = m_sz;
    g_slabs[g_num_slabs].base_va  = base_va;
    g_num_slabs++;
    if (!g_slab_atexit_reg) {
        atexit(unmap_all_slabs_atexit);
        g_slab_atexit_reg = 1;
    }
    pthread_mutex_unlock(&g_slab_mu);

    if (prefault) {
        /* Single-thread sequential prefault avoids multi-thread mmap_lock contention
         * and populates every VM_PFNMAP PTE once at startup (zero VmRSS cost). */
        volatile uint8_t* p = base_va;
        for (uint64_t off = 0; off < size; off += page_sz) {
            p[off] = 0;
        }
        cmm_store_barrier();
    }
    return 0;
}

int h3_cmm_unregister_slab(uint64_t pa, uint64_t size) {
    int rc = 0;
    pthread_mutex_lock(&g_slab_mu);
    reset_slabs_if_forked_locked();
    for (int i = 0; i < g_num_slabs; i++) {
        if (g_slabs[i].pa == pa && g_slabs[i].size == size) {
            if (g_slabs[i].map_base && g_ax_munmap) {
                if (g_ax_munmap(g_slabs[i].map_base, g_slabs[i].map_size) != 0) {
                    rc = -EIO;
                }
            }
            for (int j = i; j + 1 < g_num_slabs; j++) {
                g_slabs[j] = g_slabs[j + 1];
            }
            g_num_slabs--;
            break;
        }
    }
    pthread_mutex_unlock(&g_slab_mu);
    return rc;
}
