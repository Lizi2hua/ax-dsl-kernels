// Standalone AX8860 single-kernel numerical verification + latency benchmark runner.
// Usage:
//   ax_kernel_bench --model foo.axmodel [--in-dir dir] [--out-dir dir]
//                   [--warmup 3] [--reps 20] [--repeat-check] [--list-io]
#include "ax_engine_api.h"
#include "ax_sys_api.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <sys/stat.h>

static uint64_t read_io_nbytes(const AX_ENGINE_IOMETA_T & m) {
    // SDK V0.9.0 widened nSize to 64-bit while legacy header says AX_U32 with 4B padding.
    // Check struct layout: nSize is followed by 4B padding before pShape or similar.
    return (uint64_t) m.nSize;
}

using ax_sys_alloc64_fn = AX_S32 (*)(AX_U64 *, AX_VOID **, uint64_t, AX_U32, const AX_S8 *);
static AX_S32 cmm_alloc_cached(AX_U64 * phy, AX_VOID ** vir, uint64_t size, const char * tag) {
    uint64_t padded = std::max<uint64_t>(size, 64);
    padded = (padded + 127ULL) & ~127ULL;
    if (padded > UINT32_MAX) {
        auto fn = (ax_sys_alloc64_fn) AX_SYS_MemAllocCached;
        return fn(phy, vir, padded, 128, (const AX_S8 *) tag);
    }
    return AX_SYS_MemAllocCached(phy, vir, (AX_U32) padded, 128, (const AX_S8 *) tag);
}

static void set_io_buf(AX_ENGINE_IO_BUFFER_T & b, AX_U64 phy, void * vir, uint64_t size) {
    memset(&b, 0, sizeof(b));
    b.phyAddr = phy;
    b.pVirAddr = vir;
    static_assert(offsetof(AX_ENGINE_IO_BUFFER_T, nSize) == 16, "nSize offset mismatch");
    memcpy(&b.nSize, &size, sizeof(size));
}

static bool file_exists(const std::string & p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

static std::string sanitize_name(const char * s) {
    std::string out(s ? s : "");
    for (char & c : out) {
        if (c == '/' || c == '\\' || c == ':') c = '_';
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path, in_dir, out_dir;
    int warmup = 3;
    int reps = 20;
    bool repeat_check = false;
    bool list_io = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--in-dir" && i + 1 < argc) in_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--repeat-check") repeat_check = true;
        else if (a == "--list-io") list_io = true;
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s --model <axmodel> [--in-dir dir] [--out-dir dir] [--warmup N] [--reps M] [--repeat-check] [--list-io]\n", argv[0]);
        return 2;
    }

    if (AX_SYS_Init() != 0) {
        fprintf(stderr, "AX_SYS_Init failed\n");
        return 1;
    }
    AX_ENGINE_NPU_ATTR_T attr;
    memset(&attr, 0, sizeof(attr));
    attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
    int ret = AX_ENGINE_Init(&attr);
    if (ret != 0) {
        fprintf(stderr, "AX_ENGINE_Init failed: 0x%x\n", ret);
        return 1;
    }

    std::ifstream mf(model_path, std::ios::binary | std::ios::ate);
    if (!mf) {
        fprintf(stderr, "Cannot open model: %s\n", model_path.c_str());
        return 1;
    }
    size_t msize = (size_t) mf.tellg();
    mf.seekg(0);
    std::vector<char> mdata(msize);
    mf.read(mdata.data(), (std::streamsize) msize);

    AX_ENGINE_HANDLE handle = nullptr;
    ret = AX_ENGINE_CreateHandle(&handle, mdata.data(), (AX_U32) mdata.size());
    if (ret != 0) {
        fprintf(stderr, "AX_ENGINE_CreateHandle failed: 0x%x\n", ret);
        return 1;
    }
    ret = AX_ENGINE_CreateContext(handle);
    if (ret != 0) {
        fprintf(stderr, "AX_ENGINE_CreateContext failed: 0x%x\n", ret);
        return 1;
    }
    AX_ENGINE_IO_INFO_T * info = nullptr;
    ret = AX_ENGINE_GetIOInfo(handle, &info);
    if (ret != 0 || !info) {
        fprintf(stderr, "AX_ENGINE_GetIOInfo failed: 0x%x\n", ret);
        return 1;
    }

    if (list_io) {
        printf("Inputs (%u):\n", info->nInputSize);
        for (uint32_t i = 0; i < info->nInputSize; ++i) {
            const auto & m = info->pInputs[i];
            printf("  in[%u] %-40s bytes=%llu dims=[", i, m.pName, (unsigned long long) read_io_nbytes(m));
            for (uint32_t d = 0; d < m.nShapeSize; ++d) printf("%s%d", d ? "," : "", m.pShape[d]);
            printf("] dtype=%d\n", (int) m.eDataType);
        }
        printf("Outputs (%u):\n", info->nOutputSize);
        for (uint32_t i = 0; i < info->nOutputSize; ++i) {
            const auto & m = info->pOutputs[i];
            printf("  out[%u] %-39s bytes=%llu dims=[", i, m.pName, (unsigned long long) read_io_nbytes(m));
            for (uint32_t d = 0; d < m.nShapeSize; ++d) printf("%s%d", d ? "," : "", m.pShape[d]);
            printf("] dtype=%d\n", (int) m.eDataType);
        }
        AX_ENGINE_DestroyHandle(handle);
        AX_ENGINE_Deinit();
        AX_SYS_Deinit();
        return 0;
    }

    struct Buf {
        std::string name;
        AX_U64 phy = 0;
        void * vir = nullptr;
        uint64_t bytes = 0;
        std::vector<uint8_t> init_copy;
    };
    std::vector<Buf> in_bufs(info->nInputSize), out_bufs(info->nOutputSize);
    std::vector<AX_ENGINE_IO_BUFFER_T> in_io(info->nInputSize), out_io(info->nOutputSize);

    uint64_t total_in_bytes = 0, total_out_bytes = 0;
    for (uint32_t i = 0; i < info->nInputSize; ++i) {
        const auto & m = info->pInputs[i];
        auto & b = in_bufs[i];
        b.name = m.pName ? m.pName : ("in_" + std::to_string(i));
        b.bytes = read_io_nbytes(m);
        total_in_bytes += b.bytes;
        if (cmm_alloc_cached(&b.phy, &b.vir, b.bytes, "bench_in") != 0) {
            fprintf(stderr, "CMM alloc failed for input %s (%llu B)\n", b.name.c_str(), (unsigned long long) b.bytes);
            return 1;
        }
        memset(b.vir, 0, b.bytes);
        if (!in_dir.empty()) {
            std::string p = in_dir + "/" + sanitize_name(b.name.c_str()) + ".bin";
            if (file_exists(p)) {
                std::ifstream f(p, std::ios::binary);
                f.read((char *) b.vir, (std::streamsize) b.bytes);
            }
        }
        if (repeat_check) {
            b.init_copy.assign((uint8_t *) b.vir, (uint8_t *) b.vir + b.bytes);
        }
        AX_SYS_MflushCache(b.phy, b.vir, (AX_U32) std::min<uint64_t>(b.bytes, UINT32_MAX));
        set_io_buf(in_io[i], b.phy, b.vir, b.bytes);
    }
    for (uint32_t i = 0; i < info->nOutputSize; ++i) {
        const auto & m = info->pOutputs[i];
        auto & b = out_bufs[i];
        b.name = m.pName ? m.pName : ("out_" + std::to_string(i));
        b.bytes = read_io_nbytes(m);
        total_out_bytes += b.bytes;
        if (cmm_alloc_cached(&b.phy, &b.vir, b.bytes, "bench_out") != 0) {
            fprintf(stderr, "CMM alloc failed for output %s (%llu B)\n", b.name.c_str(), (unsigned long long) b.bytes);
            return 1;
        }
        memset(b.vir, 0, b.bytes);
        AX_SYS_MflushCache(b.phy, b.vir, (AX_U32) std::min<uint64_t>(b.bytes, UINT32_MAX));
        set_io_buf(out_io[i], b.phy, b.vir, b.bytes);
    }

    AX_ENGINE_IO_T io;
    memset(&io, 0, sizeof(io));
    io.pInputs = in_io.data();
    io.nInputSize = (AX_U32) in_io.size();
    io.pOutputs = out_io.data();
    io.nOutputSize = (AX_U32) out_io.size();

    auto restore_inputs = [&]() {
        for (auto & b : in_bufs) {
            if (!b.init_copy.empty()) {
                memcpy(b.vir, b.init_copy.data(), b.bytes);
                AX_SYS_MflushCache(b.phy, b.vir, (AX_U32) std::min<uint64_t>(b.bytes, UINT32_MAX));
            }
        }
    };

    if (repeat_check) {
        ret = AX_ENGINE_RunSync(handle, &io);
        if (ret != 0) { fprintf(stderr, "RunSync(check1) failed: 0x%x\n", ret); return 1; }
        std::vector<std::vector<uint8_t>> snap1(out_bufs.size());
        for (size_t i = 0; i < out_bufs.size(); ++i) {
            AX_SYS_MinvalidateCache(out_bufs[i].phy, out_bufs[i].vir, (AX_U32) std::min<uint64_t>(out_bufs[i].bytes, UINT32_MAX));
            snap1[i].assign((uint8_t *) out_bufs[i].vir, (uint8_t *) out_bufs[i].vir + out_bufs[i].bytes);
        }
        restore_inputs();
        ret = AX_ENGINE_RunSync(handle, &io);
        if (ret != 0) { fprintf(stderr, "RunSync(check2) failed: 0x%x\n", ret); return 1; }
        size_t total_diff = 0;
        for (size_t i = 0; i < out_bufs.size(); ++i) {
            AX_SYS_MinvalidateCache(out_bufs[i].phy, out_bufs[i].vir, (AX_U32) std::min<uint64_t>(out_bufs[i].bytes, UINT32_MAX));
            const uint8_t * p2 = (const uint8_t *) out_bufs[i].vir;
            size_t diff = 0;
            for (size_t k = 0; k < out_bufs[i].bytes; ++k) if (snap1[i][k] != p2[k]) ++diff;
            total_diff += diff;
            if (diff > 0) printf("REPEAT_DIFF out[%zu] %s: %zu / %llu bytes differ\n", i, out_bufs[i].name.c_str(), diff, (unsigned long long) out_bufs[i].bytes);
        }
        printf("REPEAT_CHECK total_diff_bytes=%zu\n", total_diff);
        if (!out_dir.empty()) {
            for (size_t i = 0; i < out_bufs.size(); ++i) {
                std::string p = out_dir + "/" + sanitize_name(out_bufs[i].name.c_str()) + ".bin";
                std::ofstream f(p, std::ios::binary);
                f.write((const char *) snap1[i].data(), (std::streamsize) snap1[i].size());
            }
        }
        restore_inputs();
    } else if (!out_dir.empty()) {
        ret = AX_ENGINE_RunSync(handle, &io);
        if (ret != 0) { fprintf(stderr, "RunSync(dump) failed: 0x%x\n", ret); return 1; }
        for (size_t i = 0; i < out_bufs.size(); ++i) {
            AX_SYS_MinvalidateCache(out_bufs[i].phy, out_bufs[i].vir, (AX_U32) std::min<uint64_t>(out_bufs[i].bytes, UINT32_MAX));
            std::string p = out_dir + "/" + sanitize_name(out_bufs[i].name.c_str()) + ".bin";
            std::ofstream f(p, std::ios::binary);
            f.write((const char *) out_bufs[i].vir, (std::streamsize) out_bufs[i].bytes);
        }
        // Also dump mutated input tensors if requested? Outputs are enough; for in-place state checks put them in outputs.
    }

    for (int i = 0; i < warmup; ++i) {
        ret = AX_ENGINE_RunSync(handle, &io);
        if (ret != 0) { fprintf(stderr, "RunSync(warmup %d) failed: 0x%x\n", i, ret); return 1; }
    }
    std::vector<double> times;
    times.reserve((size_t) reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ret = AX_ENGINE_RunSync(handle, &io);
        auto t1 = std::chrono::steady_clock::now();
        if (ret != 0) { fprintf(stderr, "RunSync(rep %d) failed: 0x%x\n", i, ret); return 1; }
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    if (!times.empty()) {
        std::sort(times.begin(), times.end());
        double mn = times.front();
        double md = times[times.size() / 2];
        double p95 = times[std::min(times.size() - 1, (size_t) (times.size() * 0.95))];
        double mx = times.back();
        double sum = 0.0;
        for (double v : times) sum += v;
        double avg = sum / times.size();
        printf("BENCH model=%s in_MB=%.2f out_MB=%.2f reps=%d min=%.3f med=%.3f avg=%.3f p95=%.3f max=%.3f ms\n",
               model_path.c_str(), total_in_bytes / 1048576.0, total_out_bytes / 1048576.0,
               reps, mn, md, avg, p95, mx);
    }

    for (auto & b : in_bufs) AX_SYS_MemFree(b.phy, b.vir);
    for (auto & b : out_bufs) AX_SYS_MemFree(b.phy, b.vir);
    AX_ENGINE_DestroyHandle(handle);
    AX_ENGINE_Deinit();
    AX_SYS_Deinit();
    return 0;
}
