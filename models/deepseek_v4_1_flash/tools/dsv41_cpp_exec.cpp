#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <atomic>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "axcl_rt.h"
#include "axcl_rt_memory.h"
#include "axcl_rt_stream.h"
#include "axcl_rt_event.h"
#include "axcl_rt_engine.h"
#include "axccl.h"

namespace {

struct KernelCall {
    uint64_t model_id = 0;
    std::vector<AX_ENGINE_IO_BUFFER_T> inputs;
    std::vector<AX_ENGINE_IO_BUFFER_T> outputs;
    AX_ENGINE_IO_T io{};
};

struct LayerSlot {
    bool has_pre = false;
    KernelCall pre;   // optional per-layer pre-kernel (e.g. coarse-to-fine indexer)
    KernelCall attn;
    KernelCall moe;
    void* ar_send = nullptr;
    void* ar_recv = nullptr;
    uint64_t ar_count = 0;
    void* tap_src = nullptr;
    void* tap_dst = nullptr;
    uint64_t tap_nbytes = 0;
    int tap_is_d2d = 0;
};

constexpr int MAX_SLOTS = 8;
int g_rank = -1;
int g_world = 0;
int g_use_run_async = 0;
int g_owns_comp_stream = 0;
axclrtStream g_comp_stream = nullptr;
axclrtStream g_ccl_stream = nullptr;
axclrtEvent g_ev_comp[MAX_SLOTS] = {nullptr};
axclrtEvent g_ev_ccl[MAX_SLOTS] = {nullptr};
int g_slot_pending[MAX_SLOTS] = {0};
axCclComm g_comm = nullptr;
bool g_ccl_inited = false;
double g_last_serial_ms = 0.0;

constexpr uint32_t AXCCL_UNSUPPORTED_OP = 0x80305b04U;
constexpr size_t SHM_MAX_RANKS = 8;
constexpr size_t SHM_MAX_ELEMS = 64 * 5120;
constexpr uint32_t SHM_READY_MAGIC = 0xD541A801U;

struct ShmArRegion {
    std::atomic<uint32_t> ready_magic;
    std::atomic<uint32_t> write_done[SHM_MAX_RANKS];
    std::atomic<uint32_t> read_done[SHM_MAX_RANKS];
    uint16_t in_buf[SHM_MAX_RANKS][SHM_MAX_ELEMS];
    std::atomic<uint32_t> mk_write[SHM_MAX_RANKS];
    std::atomic<uint32_t> mk_read[SHM_MAX_RANKS];
    float mk_val[SHM_MAX_RANKS];
    int32_t mk_id[SHM_MAX_RANKS];
    float mk_val2[SHM_MAX_RANKS];
    int32_t mk_id2[SHM_MAX_RANKS];
};

int g_use_shm_ar = 0;
std::string g_shm_name;
int g_shm_fd = -1;
ShmArRegion* g_shm = nullptr;
uint32_t g_shm_epoch = 0;
uint32_t g_mk_epoch = 0;
std::vector<uint16_t> g_mk_logits_host;
std::vector<uint16_t> g_host_out;

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t fp32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

int shm_allreduce_bf16(void* send_ptr, void* recv_ptr, uint64_t count) {
    if (!g_shm || g_world <= 0 || g_world > (int)SHM_MAX_RANKS || count > SHM_MAX_ELEMS) {
        return -31;
    }
    axclError st = axclrtSynchronizeStream(g_comp_stream);
    if (st != AXCL_SUCC) return (int)st;

    uint32_t epoch = ++g_shm_epoch;
    if (epoch > 1) {
        uint32_t prev = epoch - 1;
        for (int r = 0; r < g_world; ++r) {
            while (g_shm->read_done[r].load(std::memory_order_acquire) < prev) {
                std::this_thread::yield();
            }
        }
    }

    size_t nbytes = static_cast<size_t>(count) * sizeof(uint16_t);
    st = axclrtMemcpy(g_shm->in_buf[g_rank], send_ptr, nbytes, AXCL_MEMCPY_DEVICE_TO_HOST);
    if (st != AXCL_SUCC) return (int)st;

    g_shm->write_done[g_rank].store(epoch, std::memory_order_release);

    for (int r = 0; r < g_world; ++r) {
        while (g_shm->write_done[r].load(std::memory_order_acquire) < epoch) {
            std::this_thread::yield();
        }
    }

    if (g_host_out.size() < count) g_host_out.resize(count);
    uint16_t* dst = g_host_out.data();
    for (uint64_t j = 0; j < count; ++j) {
        float acc = 0.0f;
        for (int r = 0; r < g_world; ++r) {
            acc += bf16_to_fp32(g_shm->in_buf[r][j]);
        }
        dst[j] = fp32_to_bf16(acc);
    }

    g_shm->read_done[g_rank].store(epoch, std::memory_order_release);

    st = axclrtMemcpy(recv_ptr, dst, nbytes, AXCL_MEMCPY_HOST_TO_DEVICE);
    if (st != AXCL_SUCC) return (int)st;
    return 0;
}

std::unordered_map<uint64_t, uint64_t> g_v2_contexts;
std::vector<LayerSlot> g_layers[MAX_SLOTS];
std::vector<KernelCall> g_tails[MAX_SLOTS]; // optional post-40L tail kernels (Final TP4 LM-Head, DSpark Draft Head)

using RunAsyncFn = axclError (*)(uint64_t, const AX_ENGINE_IO_T*, const axclrtEngineStreamRunOptions*, axclrtStream);
RunAsyncFn g_run_async_fn = nullptr;

inline axclError submit_kernel(KernelCall& k, axclrtStream stream) {
    constexpr uint32_t TASK_BUSY = 0x80060089U;
    if (g_use_run_async) {
        axclrtEngineStreamRunOptions opts{};
        opts.nSize = sizeof(opts);
        opts.nVersion = AXCL_ENGINE_STREAM_VERSION;
        opts.nGroupIndex = 0;
        for (int tries = 0; tries < 200000; ++tries) {
            axclError st = g_run_async_fn(k.model_id, &k.io, &opts, stream);
            if (static_cast<uint32_t>(st) != TASK_BUSY) return st;
            if (tries < 200) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return static_cast<axclError>(TASK_BUSY);
    } else {
        auto it = g_v2_contexts.find(k.model_id);
        uint64_t ctx = 0;
        if (it == g_v2_contexts.end()) {
            axclError st = axclrtEngineCreateContext(k.model_id, &ctx);
            if (st != AXCL_SUCC) return st;
            g_v2_contexts[k.model_id] = ctx;
        } else {
            ctx = it->second;
        }
        for (int tries = 0; tries < 200000; ++tries) {
            axclError st = axclrtEngineExecuteAsyncV2(k.model_id, ctx, 0, &k.io, stream);
            if (static_cast<uint32_t>(st) != TASK_BUSY) return st;
            if (tries < 200) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return static_cast<axclError>(TASK_BUSY);
    }
}

void build_io(KernelCall& k, uint64_t model_id,
              uint32_t n_in, const uint64_t* in_ptrs, const uint32_t* in_sizes,
              uint32_t n_out, const uint64_t* out_ptrs, const uint32_t* out_sizes) {
    k.model_id = model_id;
    k.inputs.assign(n_in, AX_ENGINE_IO_BUFFER_T{});
    for (uint32_t i = 0; i < n_in; ++i) {
        k.inputs[i].phyAddr = 0;
        k.inputs[i].pVirAddr = reinterpret_cast<void*>(static_cast<uintptr_t>(in_ptrs[i]));
        k.inputs[i].nSize = in_sizes[i];
    }
    k.outputs.assign(n_out, AX_ENGINE_IO_BUFFER_T{});
    for (uint32_t i = 0; i < n_out; ++i) {
        k.outputs[i].phyAddr = 0;
        k.outputs[i].pVirAddr = reinterpret_cast<void*>(static_cast<uintptr_t>(out_ptrs[i]));
        k.outputs[i].nSize = out_sizes[i];
    }
    std::memset(&k.io, 0, sizeof(k.io));
    k.io.pInputs = k.inputs.data();
    k.io.nInputSize = n_in;
    k.io.pOutputs = k.outputs.data();
    k.io.nOutputSize = n_out;
    k.io.nBatchSize = 0;
}

inline void markov_eval_top2(
    const uint16_t* base_row,
    const float* emb,
    const float* head_w,
    int v_shard,
    int markov_rank,
    int rank_vocab_offset,
    int32_t& out_g1_id,
    float& out_g1_val,
    int32_t& out_g2_id,
    float& out_g2_val
) {
    float b1_v = -1e38f;
    float b2_v = -1e38f;
    int b1_j = 0;
    int b2_j = 1;
#ifdef _OPENMP
    constexpr int kMaxT = 8;
    float tb1_v[kMaxT], tb2_v[kMaxT];
    int tb1_j[kMaxT], tb2_j[kMaxT];
    int n_used = 1;
    #pragma omp parallel num_threads(4)
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        if (tid == 0) n_used = (nt < kMaxT) ? nt : kMaxT;
        float lb1_v = -1e38f, lb2_v = -1e38f;
        int lb1_j = 0, lb2_j = 1;
        #pragma omp for schedule(static) nowait
        for (int j = 0; j < v_shard; ++j) {
            const float* wrow = head_w + static_cast<size_t>(j) * static_cast<size_t>(markov_rank);
            float dot = 0.0f;
            #pragma omp simd reduction(+:dot)
            for (int k = 0; k < markov_rank; ++k) {
                dot += wrow[k] * emb[k];
            }
            float score = bf16_to_fp32(base_row[j]) + dot;
            if (score > lb1_v) {
                lb2_v = lb1_v; lb2_j = lb1_j;
                lb1_v = score; lb1_j = j;
            } else if (score > lb2_v) {
                lb2_v = score; lb2_j = j;
            }
        }
        if (tid < kMaxT) {
            tb1_v[tid] = lb1_v; tb1_j[tid] = lb1_j;
            tb2_v[tid] = lb2_v; tb2_j[tid] = lb2_j;
        }
    }
    for (int t = 0; t < n_used; ++t) {
        const float cands_v[2] = {tb1_v[t], tb2_v[t]};
        const int cands_j[2] = {tb1_j[t], tb2_j[t]};
        for (int c = 0; c < 2; ++c) {
            if (cands_v[c] > b1_v) {
                b2_v = b1_v; b2_j = b1_j;
                b1_v = cands_v[c]; b1_j = cands_j[c];
            } else if (cands_v[c] > b2_v) {
                b2_v = cands_v[c]; b2_j = cands_j[c];
            }
        }
    }
#else
    for (int j = 0; j < v_shard; ++j) {
        const float* wrow = head_w + static_cast<size_t>(j) * static_cast<size_t>(markov_rank);
        float dot = 0.0f;
        for (int k = 0; k < markov_rank; ++k) {
            dot += wrow[k] * emb[k];
        }
        float score = bf16_to_fp32(base_row[j]) + dot;
        if (score > b1_v) {
            b2_v = b1_v;
            b2_j = b1_j;
            b1_v = score;
            b1_j = j;
        } else if (score > b2_v) {
            b2_v = score;
            b2_j = j;
        }
    }
#endif

    uint32_t ep = ++g_mk_epoch;
    if (ep > 1) {
        uint32_t prev_ep = ep - 1;
        for (int r = 0; r < g_world; ++r) {
            while (g_shm->mk_read[r].load(std::memory_order_acquire) < prev_ep) {
                std::this_thread::yield();
            }
        }
    }
    g_shm->mk_val[g_rank] = b1_v;
    g_shm->mk_id[g_rank] = b1_j + rank_vocab_offset;
    g_shm->mk_val2[g_rank] = b2_v;
    g_shm->mk_id2[g_rank] = b2_j + rank_vocab_offset;
    g_shm->mk_write[g_rank].store(ep, std::memory_order_release);

    for (int r = 0; r < g_world; ++r) {
        while (g_shm->mk_write[r].load(std::memory_order_acquire) < ep) {
            std::this_thread::yield();
        }
    }
    float g1_v = -1e38f;
    float g2_v = -1e38f;
    int32_t g1_id = 0;
    int32_t g2_id = 0;
    for (int r = 0; r < g_world; ++r) {
        const float vals[2] = {g_shm->mk_val[r], g_shm->mk_val2[r]};
        const int32_t ids[2] = {g_shm->mk_id[r], g_shm->mk_id2[r]};
        for (int c = 0; c < 2; ++c) {
            if (vals[c] > g1_v) {
                g2_v = g1_v;
                g2_id = g1_id;
                g1_v = vals[c];
                g1_id = ids[c];
            } else if (vals[c] > g2_v) {
                g2_v = vals[c];
                g2_id = ids[c];
            }
        }
    }
    g_shm->mk_read[g_rank].store(ep, std::memory_order_release);
    out_g1_id = g1_id;
    out_g1_val = g1_v;
    out_g2_id = g2_id;
    out_g2_val = g2_v;
}

} // namespace

extern "C" {

int dsv41_cpp_init(int rank, int world_size, const char* root_file, int use_run_async, uint64_t external_comp_stream) {
    g_rank = rank;
    g_world = world_size;
    g_use_run_async = use_run_async;
    for (int s = 0; s < MAX_SLOTS; ++s) {
        g_slot_pending[s] = 0;
        g_layers[s].clear();
        g_tails[s].clear();
    }
    g_v2_contexts.clear();

    if (use_run_async) {
        g_run_async_fn = reinterpret_cast<RunAsyncFn>(dlsym(RTLD_DEFAULT, "axclrtEngineRunAsync"));
        if (!g_run_async_fn) {
            void* h = dlopen("libaxcl_rt.so", RTLD_LAZY);
            if (h) g_run_async_fn = reinterpret_cast<RunAsyncFn>(dlsym(h, "axclrtEngineRunAsync"));
        }
        if (!g_run_async_fn) return -10;
        if (axclrtCreateStream(&g_comp_stream) != AXCL_SUCC) return -11;
        g_owns_comp_stream = 1;
    } else {
        if (external_comp_stream != 0) {
            g_comp_stream = reinterpret_cast<axclrtStream>(static_cast<uintptr_t>(external_comp_stream));
            g_owns_comp_stream = 0;
        } else {
            if (axclrtCreateStream(&g_comp_stream) != AXCL_SUCC) return -12;
            g_owns_comp_stream = 1;
        }
    }

    if (axclrtCreateStream(&g_ccl_stream) != AXCL_SUCC) return -13;
    for (int s = 0; s < MAX_SLOTS; ++s) {
        if (axclrtCreateEvent(&g_ev_comp[s]) != AXCL_SUCC) return -14;
        if (axclrtCreateEvent(&g_ev_ccl[s]) != AXCL_SUCC) return -15;
    }

    if (axCclInit() != 0) return -20;
    g_ccl_inited = true;

    {
        uint64_t h = 14695981039346656037ULL;
        for (const char* p = root_file; p && *p; ++p) {
            h ^= static_cast<uint8_t>(*p);
            h *= 1099511628211ULL;
        }
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "/dsv41_ar_%016llx", static_cast<unsigned long long>(h));
        g_shm_name = name_buf;
        g_shm_epoch = 0;
        const char* env_shm = std::getenv("DSV41_SHM_AR");
        g_use_shm_ar = (env_shm && env_shm[0] == '1') ? 1 : 0;
    }

    axCclRootInfo root_info{};
    if (rank == 0) {
        shm_unlink(g_shm_name.c_str());
        g_shm_fd = shm_open(g_shm_name.c_str(), O_CREAT | O_RDWR, 0666);
        if (g_shm_fd < 0) return -26;
        if (ftruncate(g_shm_fd, sizeof(ShmArRegion)) != 0) return -27;
        void* mp = mmap(nullptr, sizeof(ShmArRegion), PROT_READ | PROT_WRITE, MAP_SHARED, g_shm_fd, 0);
        if (mp == MAP_FAILED) return -28;
        std::memset(mp, 0, sizeof(ShmArRegion));
        g_shm = static_cast<ShmArRegion*>(mp);
        g_shm->ready_magic.store(SHM_READY_MAGIC, std::memory_order_release);

        if (axCclGetRootInfo(&root_info) != 0) return -21;
        char tmp_path[512];
        std::snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", root_file);
        int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return -22;
        if (write(fd, &root_info, sizeof(root_info)) != (ssize_t)sizeof(root_info)) { close(fd); return -23; }
        close(fd);
        if (rename(tmp_path, root_file) != 0) return -24;
    } else {
        for (int i = 0; i < 6000; ++i) {
            int fd = open(root_file, O_RDONLY);
            if (fd >= 0) {
                ssize_t n = read(fd, &root_info, sizeof(root_info));
                close(fd);
                if (n == (ssize_t)sizeof(root_info)) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    if (rank != 0) {
        g_shm_fd = shm_open(g_shm_name.c_str(), O_RDWR, 0666);
        if (g_shm_fd < 0) return -29;
        void* mp = mmap(nullptr, sizeof(ShmArRegion), PROT_READ | PROT_WRITE, MAP_SHARED, g_shm_fd, 0);
        if (mp == MAP_FAILED) return -30;
        g_shm = static_cast<ShmArRegion*>(mp);
        while (g_shm->ready_magic.load(std::memory_order_acquire) != SHM_READY_MAGIC) {
            std::this_thread::yield();
        }
    }
    if (axCclCommInitRank(&g_comm, rank, &root_info, world_size, rank) != 0) return -25;
    return 0;
}

int dsv41_cpp_alloc_layers(int n_layers) {
    g_layers[0].assign(n_layers, LayerSlot{});
    g_layers[1].assign(n_layers, LayerSlot{});
    g_tails[0].clear();
    g_tails[1].clear();
    return 0;
}

int dsv41_cpp_alloc_slot_layers(int slot, int n_layers) {
    if (slot < 0 || slot >= MAX_SLOTS || n_layers < 0) return -1;
    g_layers[slot].assign(n_layers, LayerSlot{});
    g_tails[slot].clear();
    return 0;
}

int dsv41_cpp_register_tap(int slot, int layer, uint64_t src_ptr, uint64_t dst_ptr, uint64_t nbytes, int is_d2d) {
    if (slot < 0 || slot >= MAX_SLOTS || layer < 0 || layer >= (int)g_layers[slot].size()) return -1;
    g_layers[slot][layer].tap_src = reinterpret_cast<void*>(static_cast<uintptr_t>(src_ptr));
    g_layers[slot][layer].tap_dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_ptr));
    g_layers[slot][layer].tap_nbytes = nbytes;
    g_layers[slot][layer].tap_is_d2d = is_d2d;
    return 0;
}

// kind: 0=attn, 1=moe, 2=pre(coarse indexer), 3=tail(post-40L LM-Head / DSpark)
int dsv41_cpp_register_kernel(int slot, int layer, int kind, uint64_t model_id,
                              uint32_t n_in, const uint64_t* in_ptrs, const uint32_t* in_sizes,
                              uint32_t n_out, const uint64_t* out_ptrs, const uint32_t* out_sizes) {
    if (slot < 0 || slot >= MAX_SLOTS) return -1;
    if (kind == 3) {
        g_tails[slot].emplace_back();
        build_io(g_tails[slot].back(), model_id, n_in, in_ptrs, in_sizes, n_out, out_ptrs, out_sizes);
        return 0;
    }
    if (layer < 0 || layer >= (int)g_layers[slot].size()) return -2;
    if (kind == 2) {
        g_layers[slot][layer].has_pre = true;
        build_io(g_layers[slot][layer].pre, model_id, n_in, in_ptrs, in_sizes, n_out, out_ptrs, out_sizes);
    } else {
        KernelCall& k = (kind == 1) ? g_layers[slot][layer].moe : g_layers[slot][layer].attn;
        build_io(k, model_id, n_in, in_ptrs, in_sizes, n_out, out_ptrs, out_sizes);
    }
    return 0;
}

int dsv41_cpp_register_ar(int slot, int layer, uint64_t send_ptr, uint64_t recv_ptr, uint64_t count) {
    if (slot < 0 || slot >= MAX_SLOTS || layer < 0 || layer >= (int)g_layers[slot].size()) return -1;
    g_layers[slot][layer].ar_send = reinterpret_cast<void*>(static_cast<uintptr_t>(send_ptr));
    g_layers[slot][layer].ar_recv = reinterpret_cast<void*>(static_cast<uintptr_t>(recv_ptr));
    g_layers[slot][layer].ar_count = count;
    return 0;
}

int dsv41_cpp_run_compute_only(int slot) {
    auto& ls = g_layers[slot];
    for (size_t i = 0; i < ls.size(); ++i) {
        if (ls[i].has_pre) {
            axclError st = submit_kernel(ls[i].pre, g_comp_stream);
            if (st != AXCL_SUCC) return (int)st;
        }
        axclError st = submit_kernel(ls[i].attn, g_comp_stream);
        if (st != AXCL_SUCC) return (int)st;
        st = submit_kernel(ls[i].moe, g_comp_stream);
        if (st != AXCL_SUCC) return (int)st;
    }
    for (auto& tk : g_tails[slot]) {
        axclError st = submit_kernel(tk, g_comp_stream);
        if (st != AXCL_SUCC) return (int)st;
    }
    return (int)axclrtSynchronizeStream(g_comp_stream);
}

// tail_mask bit 0 (0x1): run tail[0] (LM-Head)
// tail_mask bit 1 (0x2): run L37/38/39 taps + tail[1..] (DSpark main_proj)
int dsv41_cpp_run_serial_c1_ex(int slot, int tail_mask) {
    if (slot < 0 || slot >= MAX_SLOTS) return -1;
    auto t0 = std::chrono::steady_clock::now();
    if (g_comp_stream) {
        axclError st0 = axclrtSynchronizeStream(g_comp_stream);
        if (st0 != AXCL_SUCC) return (int)st0;
    }
    const bool run_lmh = (tail_mask & 1) != 0;
    const bool run_tap_aux = (tail_mask & 2) != 0;
    auto& ls = g_layers[slot];
    for (size_t i = 0; i < ls.size(); ++i) {
        if (ls[i].has_pre) {
            axclError st = submit_kernel(ls[i].pre, g_comp_stream);
            if (st != AXCL_SUCC) return (int)st;
        }
        axclError st = submit_kernel(ls[i].attn, g_comp_stream);
        if (st != AXCL_SUCC) return (int)st;
        if (run_tap_aux && ls[i].tap_nbytes > 0 && ls[i].tap_src && ls[i].tap_dst) {
            if (ls[i].tap_is_d2d) {
                st = axclrtMemcpyAsync(
                    ls[i].tap_dst,
                    ls[i].tap_src,
                    static_cast<size_t>(ls[i].tap_nbytes),
                    AXCL_MEMCPY_DEVICE_TO_DEVICE,
                    g_comp_stream
                );
            } else {
                st = axclrtSynchronizeStream(g_comp_stream);
                if (st != AXCL_SUCC) return (int)st;
                st = axclrtMemcpy(
                    ls[i].tap_dst,
                    ls[i].tap_src,
                    static_cast<size_t>(ls[i].tap_nbytes),
                    AXCL_MEMCPY_DEVICE_TO_HOST
                );
            }
            if (st != AXCL_SUCC) return (int)st;
        }
        st = submit_kernel(ls[i].moe, g_comp_stream);
        if (st != AXCL_SUCC) return (int)st;
        if (g_use_shm_ar) {
            int cr = shm_allreduce_bf16(ls[i].ar_send, ls[i].ar_recv, ls[i].ar_count);
            if (cr != 0) return cr;
        } else {
            st = axclrtRecordEvent(g_ev_comp[slot], g_comp_stream);
            if (st != AXCL_SUCC) return (int)st;
            st = axclrtStreamWaitEvent(g_ccl_stream, g_ev_comp[slot]);
            if (st != AXCL_SUCC) return (int)st;
            if (ls[i].ar_send != ls[i].ar_recv) {
                st = axclrtMemcpyAsync(ls[i].ar_recv, ls[i].ar_send, ls[i].ar_count * 2, AXCL_MEMCPY_DEVICE_TO_DEVICE, g_ccl_stream);
                if (st != AXCL_SUCC) return (int)st;
            }
            int cr = axCclAllReduce(ls[i].ar_recv, ls[i].ar_recv, ls[i].ar_count, AX_CCL_DT_BF16, AX_CCL_OP_SUM, g_comm, g_ccl_stream);
            if (static_cast<uint32_t>(cr) == AXCCL_UNSUPPORTED_OP) {
                g_use_shm_ar = 1;
                if (g_rank == 0) {
                    std::fprintf(stderr, "[dsv41_cpp] axCclAllReduce(BF16) unsupported (0x80305b04); using SHM FP32-acc BF16 AllReduce fallback\n");
                    std::fflush(stderr);
                }
                cr = shm_allreduce_bf16(ls[i].ar_send, ls[i].ar_recv, ls[i].ar_count);
                if (cr != 0) return cr;
            } else if (cr != 0) {
                return cr;
            } else {
                st = axclrtRecordEvent(g_ev_ccl[slot], g_ccl_stream);
                if (st != AXCL_SUCC) return (int)st;
                st = axclrtStreamWaitEvent(g_comp_stream, g_ev_ccl[slot]);
                if (st != AXCL_SUCC) return (int)st;
            }
        }
    }
    for (size_t ti = 0; ti < g_tails[slot].size(); ++ti) {
        if (ti == 0 && !run_lmh) continue;
        if (ti > 0 && !run_tap_aux) continue;
        axclError st = submit_kernel(g_tails[slot][ti], g_comp_stream);
        if (st != AXCL_SUCC) return (int)st;
    }
    axclError st_end = axclrtSynchronizeStream(g_comp_stream);
    g_last_serial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return (int)st_end;
}

int dsv41_cpp_run_serial_c1(int slot) {
    return dsv41_cpp_run_serial_c1_ex(slot, 3);
}

double dsv41_cpp_get_last_run_ms() {
    return g_last_serial_ms;
}

int dsv41_cpp_run_pingpong(int n_pairs) {
    const size_t n_layers = g_layers[0].size();
    for (int p = 0; p < n_pairs; ++p) {
        for (size_t i = 0; i < n_layers; ++i) {
            for (int sid = 0; sid < 2; ++sid) {
                auto& L = g_layers[sid][i];
                if (g_slot_pending[sid]) {
                    axclError st = axclrtStreamWaitEvent(g_comp_stream, g_ev_ccl[sid]);
                    if (st != AXCL_SUCC) return (int)st;
                    g_slot_pending[sid] = 0;
                }
                if (L.has_pre) {
                    axclError st = submit_kernel(L.pre, g_comp_stream);
                    if (st != AXCL_SUCC) return (int)st;
                }
                axclError st = submit_kernel(L.attn, g_comp_stream);
                if (st != AXCL_SUCC) return (int)st;
                st = submit_kernel(L.moe, g_comp_stream);
                if (st != AXCL_SUCC) return (int)st;
                if (g_use_shm_ar) {
                    int cr = shm_allreduce_bf16(L.ar_send, L.ar_recv, L.ar_count);
                    if (cr != 0) return cr;
                    g_slot_pending[sid] = 0;
                } else {
                    st = axclrtRecordEvent(g_ev_comp[sid], g_comp_stream);
                    if (st != AXCL_SUCC) return (int)st;
                    st = axclrtStreamWaitEvent(g_ccl_stream, g_ev_comp[sid]);
                    if (st != AXCL_SUCC) return (int)st;
                    if (L.ar_send != L.ar_recv) {
                        st = axclrtMemcpyAsync(L.ar_recv, L.ar_send, L.ar_count * 2, AXCL_MEMCPY_DEVICE_TO_DEVICE, g_ccl_stream);
                        if (st != AXCL_SUCC) return (int)st;
                    }
                    int cr = axCclAllReduce(L.ar_recv, L.ar_recv, L.ar_count, AX_CCL_DT_BF16, AX_CCL_OP_SUM, g_comm, g_ccl_stream);
                    if (static_cast<uint32_t>(cr) == AXCCL_UNSUPPORTED_OP) {
                        g_use_shm_ar = 1;
                        if (g_rank == 0) {
                            std::fprintf(stderr, "[dsv41_cpp] axCclAllReduce(BF16) unsupported (0x80305b04); using SHM FP32-acc BF16 AllReduce fallback\n");
                            std::fflush(stderr);
                        }
                        cr = shm_allreduce_bf16(L.ar_send, L.ar_recv, L.ar_count);
                        if (cr != 0) return cr;
                        g_slot_pending[sid] = 0;
                    } else if (cr != 0) {
                        return cr;
                    } else {
                        st = axclrtRecordEvent(g_ev_ccl[sid], g_ccl_stream);
                        if (st != AXCL_SUCC) return (int)st;
                        g_slot_pending[sid] = 1;
                    }
                }
            }
        }
        for (int sid = 0; sid < 2; ++sid) {
            if (g_slot_pending[sid]) {
                axclError st = axclrtStreamWaitEvent(g_comp_stream, g_ev_ccl[sid]);
                if (st != AXCL_SUCC) return (int)st;
                g_slot_pending[sid] = 0;
            }
            for (auto& tk : g_tails[sid]) {
                axclError st = submit_kernel(tk, g_comp_stream);
                if (st != AXCL_SUCC) return (int)st;
            }
        }
    }
    return (int)axclrtSynchronizeStream(g_comp_stream);
}

int dsv41_cpp_finalize() {
    if (g_comp_stream) axclrtSynchronizeStream(g_comp_stream);
    if (g_ccl_stream) axclrtSynchronizeStream(g_ccl_stream);
    if (g_comm) { axCclCommFinalize(g_comm); axCclCommDestroy(g_comm); g_comm = nullptr; }
    for (int s = 0; s < MAX_SLOTS; ++s) {
        if (g_ev_comp[s]) { axclrtDestroyEvent(g_ev_comp[s]); g_ev_comp[s] = nullptr; }
        if (g_ev_ccl[s]) { axclrtDestroyEvent(g_ev_ccl[s]); g_ev_ccl[s] = nullptr; }
    }
    if (g_ccl_stream) { axclrtDestroyStream(g_ccl_stream); g_ccl_stream = nullptr; }
    if (g_owns_comp_stream && g_comp_stream) { axclrtDestroyStream(g_comp_stream); g_comp_stream = nullptr; g_owns_comp_stream = 0; }
    if (g_ccl_inited) { axCclFinalize(); g_ccl_inited = false; }
    if (g_shm) { munmap(g_shm, sizeof(ShmArRegion)); g_shm = nullptr; }
    if (g_shm_fd >= 0) { close(g_shm_fd); g_shm_fd = -1; }
    if (g_rank == 0 && !g_shm_name.empty()) { shm_unlink(g_shm_name.c_str()); }
    g_shm_name.clear();
    g_shm_epoch = 0;
    g_mk_epoch = 0;
    g_use_shm_ar = 0;
    g_host_out.clear();
    g_mk_logits_host.clear();
    g_v2_contexts.clear();
    for (int s = 0; s < MAX_SLOTS; ++s) {
        g_layers[s].clear();
        g_tails[s].clear();
    }
    return 0;
}

int dsv41_cpp_markov_draft_tree(
    uint64_t base_logits_dev_ptr,
    uint64_t markov_embed_f32_ptr,
    uint64_t markov_head_shard_f32_ptr,
    int v_shard,
    int markov_rank,
    int rank_vocab_offset,
    int anchor_token,
    int block_size,
    int max_tree_nodes,
    uint64_t out_tokens_i32_ptr,
    uint64_t out_parents_i32_ptr,
    uint64_t out_depths_i32_ptr,
    uint64_t out_margins_f32_ptr,
    uint64_t out_num_nodes_i32_ptr
) {
    if (!g_shm || g_world <= 0 || g_world > (int)SHM_MAX_RANKS || block_size <= 0 || block_size > 8 || v_shard <= 0 || markov_rank <= 0) {
        return -41;
    }
    axclError st = axclrtSynchronizeStream(g_comp_stream);
    if (st != AXCL_SUCC) return (int)st;

    size_t total_elems = static_cast<size_t>(block_size) * static_cast<size_t>(v_shard);
    if (g_mk_logits_host.size() < total_elems) g_mk_logits_host.resize(total_elems);
    st = axclrtMemcpy(
        g_mk_logits_host.data(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(base_logits_dev_ptr)),
        total_elems * sizeof(uint16_t),
        AXCL_MEMCPY_DEVICE_TO_HOST
    );
    if (st != AXCL_SUCC) return (int)st;

    const float* emb_tbl = reinterpret_cast<const float*>(static_cast<uintptr_t>(markov_embed_f32_ptr));
    const float* head_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(markov_head_shard_f32_ptr));
    int32_t* out_tokens = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(out_tokens_i32_ptr));
    int32_t* out_parents = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(out_parents_i32_ptr));
    int32_t* out_depths = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(out_depths_i32_ptr));
    float* out_margins = reinterpret_cast<float*>(static_cast<uintptr_t>(out_margins_f32_ptr));
    int32_t* out_num_nodes = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(out_num_nodes_i32_ptr));

    int32_t main_top1[8] = {0};
    int32_t main_top2[8] = {0};
    float main_margin[8] = {0.0f};

    // 1. Main linear chain (nodes 1..block_size; node 0 is implicit anchor)
    int prev_t = anchor_token;
    int n_nodes = 0;
    for (int di = 0; di < block_size; ++di) {
        const float* emb = emb_tbl + static_cast<size_t>(prev_t) * static_cast<size_t>(markov_rank);
        const uint16_t* base_row = g_mk_logits_host.data() + static_cast<size_t>(di) * static_cast<size_t>(v_shard);
        int32_t g1_id = 0, g2_id = 0;
        float g1_v = 0.0f, g2_v = 0.0f;
        markov_eval_top2(base_row, emb, head_w, v_shard, markov_rank, rank_vocab_offset, g1_id, g1_v, g2_id, g2_v);
        main_top1[di] = g1_id;
        main_top2[di] = g2_id;
        main_margin[di] = g1_v - g2_v;
        if (out_margins) out_margins[di] = main_margin[di];
        if (n_nodes < max_tree_nodes) {
            out_tokens[n_nodes] = g1_id;
            out_parents[n_nodes] = di;       // 0=anchor, 1..block_size-1=previous main chain node
            out_depths[n_nodes] = di + 1;
            ++n_nodes;
        }
        prev_t = g1_id;
    }

    // 2. Zero-NPU Top-2 multi-branch expansion (sorted by smallest logit margin = highest uncertainty)
    if (max_tree_nodes > n_nodes) {
        int order[8];
        for (int i = 0; i < block_size; ++i) order[i] = i;
        // Sort branch candidate positions by ascending margin (prefer earlier depth on tie)
        for (int i = 0; i < block_size; ++i) {
            for (int j = i + 1; j < block_size; ++j) {
                float score_i = main_margin[order[i]] + 0.35f * static_cast<float>(order[i]);
                float score_j = main_margin[order[j]] + 0.35f * static_cast<float>(order[j]);
                if (score_j < score_i) {
                    int tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
            }
        }
        // Budget per branch: up to 4 nodes for earliest/most uncertain branch, 3 for 2nd, 2 for 3rd, 1 for rest
        const int max_branch_len[5] = {4, 3, 2, 2, 1};
        for (int bi = 0; bi < block_size && n_nodes < max_tree_nodes; ++bi) {
            int b_di = order[bi];
            int32_t alt_tok = main_top2[b_di];
            if (alt_tok == main_top1[b_di]) continue;
            int parent_idx = b_di; // 0=anchor for b_di==0, else main chain node index (1-based)
            int cur_node_1based = n_nodes + 1;
            out_tokens[n_nodes] = alt_tok;
            out_parents[n_nodes] = parent_idx;
            out_depths[n_nodes] = b_di + 1;
            ++n_nodes;

            int cap = max_branch_len[bi < 5 ? bi : 4];
            int32_t b_prev = alt_tok;
            for (int step = 1; step < cap && (b_di + step) < block_size && n_nodes < max_tree_nodes; ++step) {
                int di = b_di + step;
                const float* emb = emb_tbl + static_cast<size_t>(b_prev) * static_cast<size_t>(markov_rank);
                const uint16_t* base_row = g_mk_logits_host.data() + static_cast<size_t>(di) * static_cast<size_t>(v_shard);
                int32_t g1_id = 0, g2_id = 0;
                float g1_v = 0.0f, g2_v = 0.0f;
                markov_eval_top2(base_row, emb, head_w, v_shard, markov_rank, rank_vocab_offset, g1_id, g1_v, g2_id, g2_v);
                out_tokens[n_nodes] = g1_id;
                out_parents[n_nodes] = cur_node_1based;
                out_depths[n_nodes] = di + 1;
                cur_node_1based = n_nodes + 1;
                ++n_nodes;
                b_prev = g1_id;
            }
        }
    }

    if (out_num_nodes) *out_num_nodes = n_nodes;
    return 0;
}


int dsv41_cpp_markov_draft(
    uint64_t base_logits_dev_ptr,
    uint64_t markov_embed_f32_ptr,
    uint64_t markov_head_shard_f32_ptr,
    int v_shard,
    int markov_rank,
    int rank_vocab_offset,
    int anchor_token,
    int block_size,
    uint64_t out_drafts_i32_ptr
) {
    if (!g_shm || g_world <= 0 || g_world > (int)SHM_MAX_RANKS || block_size <= 0 || v_shard <= 0 || markov_rank <= 0) {
        return -41;
    }
    axclError st = axclrtSynchronizeStream(g_comp_stream);
    if (st != AXCL_SUCC) return (int)st;

    size_t total_elems = static_cast<size_t>(block_size) * static_cast<size_t>(v_shard);
    if (g_mk_logits_host.size() < total_elems) g_mk_logits_host.resize(total_elems);
    st = axclrtMemcpy(
        g_mk_logits_host.data(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(base_logits_dev_ptr)),
        total_elems * sizeof(uint16_t),
        AXCL_MEMCPY_DEVICE_TO_HOST
    );
    if (st != AXCL_SUCC) return (int)st;

    const float* emb_tbl = reinterpret_cast<const float*>(static_cast<uintptr_t>(markov_embed_f32_ptr));
    const float* head_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(markov_head_shard_f32_ptr));
    int32_t* out_drafts = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(out_drafts_i32_ptr));

    int prev_t = anchor_token;
    for (int di = 0; di < block_size; ++di) {
        const float* emb = emb_tbl + static_cast<size_t>(prev_t) * static_cast<size_t>(markov_rank);
        const uint16_t* base_row = g_mk_logits_host.data() + static_cast<size_t>(di) * static_cast<size_t>(v_shard);

        float best_v = -1e38f;
        int best_j = 0;
        for (int j = 0; j < v_shard; ++j) {
            const float* wrow = head_w + static_cast<size_t>(j) * static_cast<size_t>(markov_rank);
            float dot = 0.0f;
            for (int k = 0; k < markov_rank; ++k) {
                dot += wrow[k] * emb[k];
            }
            float score = bf16_to_fp32(base_row[j]) + dot;
            if (score > best_v) {
                best_v = score;
                best_j = j;
            }
        }

        uint32_t ep = ++g_mk_epoch;
        if (ep > 1) {
            uint32_t prev_ep = ep - 1;
            for (int r = 0; r < g_world; ++r) {
                while (g_shm->mk_read[r].load(std::memory_order_acquire) < prev_ep) {
                    std::this_thread::yield();
                }
            }
        }
        g_shm->mk_val[g_rank] = best_v;
        g_shm->mk_id[g_rank] = best_j + rank_vocab_offset;
        g_shm->mk_write[g_rank].store(ep, std::memory_order_release);

        for (int r = 0; r < g_world; ++r) {
            while (g_shm->mk_write[r].load(std::memory_order_acquire) < ep) {
                std::this_thread::yield();
            }
        }
        float g_best_v = -1e38f;
        int32_t g_best_id = 0;
        for (int r = 0; r < g_world; ++r) {
            if (g_shm->mk_val[r] > g_best_v) {
                g_best_v = g_shm->mk_val[r];
                g_best_id = g_shm->mk_id[r];
            }
        }
        g_shm->mk_read[g_rank].store(ep, std::memory_order_release);

        out_drafts[di] = g_best_id;
        prev_t = g_best_id;
    }
    return 0;
}

} // extern "C"

