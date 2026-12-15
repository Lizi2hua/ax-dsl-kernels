// Standalone AX8860 single-kernel numerical verifier + latency bench for Qwen4 prefill kernels.
// Directly loads real Qwen4 weight banks from qwen4exp-banks.json on the board (zero huge fixture transfer!),
// initializes deterministic realistic state/KV caches, runs --ref and --cand across multiple kv_length values,
// and reports exact latency, speedup, REPEAT_CHECK, and cosine similarity / max_abs diff on all outputs.
#include "ax_engine_api.h"
#include "ax_sys_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

using json = nlohmann::json;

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

static void cmm_flush(AX_U64 phy, void * vir, uint64_t size) {
    constexpr uint64_t CHUNK = 512ULL << 20;
    uint64_t off = 0;
    while (off < size) {
        uint64_t k = std::min(CHUNK, size - off);
        AX_SYS_MflushCache(phy + off, (uint8_t *) vir + off, (AX_U32) k);
        off += k;
    }
}

static void cmm_inv(AX_U64 phy, void * vir, uint64_t size) {
    constexpr uint64_t CHUNK = 512ULL << 20;
    uint64_t off = 0;
    while (off < size) {
        uint64_t k = std::min(CHUNK, size - off);
        AX_SYS_MinvalidateCache(phy + off, (uint8_t *) vir + off, (AX_U32) k);
        off += k;
    }
}

static uint64_t meta_bytes64(const AX_ENGINE_IOMETA_T & m) {
    uint64_t elems = 1;
    for (uint32_t d = 0; d < m.nShapeSize; ++d) {
        elems *= (uint64_t) m.pShape[d];
    }
    int dt = (int) m.eDataType;
    if (dt == 3 || dt == 6) return elems * 4ULL;       // F32, I32
    if (dt == 9 || dt == 2) return elems * 2ULL;       // BF16, F16
    if (dt == 8 || dt == 11 || dt == 1 || dt == 4 || dt == 5) return elems; // E8M0, FP8, U8, I8
    if (dt == 15) return elems / 2ULL;                 // NVFP4 (packed x2)
    return (uint64_t) m.nSize;
}

static void set_io_buf(AX_ENGINE_IO_BUFFER_T & b, AX_U64 phy, void * vir, uint64_t size) {
    memset(&b, 0, sizeof(b));
    b.phyAddr = phy;
    b.pVirAddr = vir;
    memcpy(&b.nSize, &size, sizeof(size));
}

struct CmmBuf {
    AX_U64 phy = 0;
    void * vir = nullptr;
    uint64_t bytes = 0;
    int dtype = 0;
    ~CmmBuf() {
        if (vir) AX_SYS_MemFree(phy, vir);
    }
};

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t) (u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static bool g_zipf_mode = false;

static void fill_deterministic(CmmBuf & b, const std::string & name, int dtype) {
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (char c : name) state = (state ^ (uint8_t) c) * 0xbf58476d1ce4e5b9ULL;
    auto next_f = [&]() -> float {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint32_t r = (uint32_t) ((state * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) r / 16777216.0f - 0.5f) * 0.4f;
    };
    if (g_zipf_mode && name == "mixed_ffn" && dtype == 9) {
        // Realistic Zipf-like correlated token representations (16 topic prototypes + noise)
        const size_t n_rows = b.bytes / (2048 * 2);
        uint16_t * p = (uint16_t *) b.vir;
        std::vector<float> proto(16 * 2048);
        for (size_t i = 0; i < proto.size(); ++i) proto[i] = next_f() * 1.5f;
        for (size_t r = 0; r < n_rows; ++r) {
            // Zipf-weighted cluster pick: heavy head on clusters 0..3, long tail on 4..15
            float u = std::abs(next_f()) / 0.2f; // [0, 1]
            int cl = (u < 0.35f) ? 0 : (u < 0.55f) ? 1 : (u < 0.70f) ? 2 : (u < 0.80f) ? 3 : (4 + (int)(r % 12));
            for (int d = 0; d < 2048; ++d) {
                p[r * 2048 + d] = f32_to_bf16(proto[(size_t) cl * 2048 + d] + 0.35f * next_f());
            }
        }
        return;
    }
    if (name == "qsa_index_cache") {
        // Correlated realistic indexer keys (smooth low-rank + sharp sparse spikes) so top-512 union is realistic!
        const size_t n_blocks = b.bytes / (128 * 2);
        uint16_t * p = (uint16_t *) b.vir;
        float basis[8][128];
        for (int k = 0; k < 8; ++k)
            for (int d = 0; d < 128; ++d) basis[k][d] = next_f() * 2.0f;
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            // Mix topic basis smoothly with block index + small noise + periodic high-salience anchor blocks
            int topic = (int) ((blk / 16) % 8);
            float boost = (blk % 97 == 0) ? 3.5f : 1.0f;
            for (int d = 0; d < 128; ++d) {
                float v = boost * (basis[topic][d] + 0.15f * next_f());
                p[blk * 128 + d] = f32_to_bf16(v);
            }
        }
    } else if (name == "qsa_cache") {
        // Fill first 256 MB with deterministic BF16 and replicate across pages for speed (< 0.5s setup!)
        const size_t tile_b = std::min<uint64_t>(b.bytes, 16ULL << 20);
        uint16_t * p = (uint16_t *) b.vir;
        for (size_t i = 0; i < tile_b / 2; ++i) p[i] = f32_to_bf16(next_f());
        for (uint64_t off = tile_b; off < b.bytes; off += tile_b) {
            uint64_t k = std::min(tile_b, b.bytes - off);
            memcpy((uint8_t *) b.vir + off, b.vir, k);
        }
    } else if (dtype == 3) { // F32
        float * p = (float *) b.vir;
        size_t n = b.bytes / 4;
        for (size_t i = 0; i < n; ++i) p[i] = next_f();
    } else if (dtype == 9) { // BF16
        uint16_t * p = (uint16_t *) b.vir;
        size_t n = b.bytes / 2;
        for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(next_f());
    } else {
        memset(b.vir, 0, b.bytes);
    }
}

struct CmpStat {
    double cos = 1.0;
    double max_abs = 0.0;
    size_t nan_a = 0, nan_b = 0;
};

static CmpStat compare_buf(const uint8_t * a, const uint8_t * b, size_t bytes, int dtype) {
    CmpStat st;
    double dot = 0, na = 0, nb = 0;
    if (dtype == 3) {
        const float * fa = (const float *) a;
        const float * fb = (const float *) b;
        size_t n = bytes / 4;
        for (size_t i = 0; i < n; ++i) {
            double x = fa[i], y = fb[i];
            if (!std::isfinite(x)) { ++st.nan_a; continue; }
            if (!std::isfinite(y)) { ++st.nan_b; continue; }
            dot += x * y; na += x * x; nb += y * y;
            st.max_abs = std::max(st.max_abs, std::abs(x - y));
        }
    } else if (dtype == 9) {
        const uint16_t * ba = (const uint16_t *) a;
        const uint16_t * bb = (const uint16_t *) b;
        size_t n = bytes / 2;
        for (size_t i = 0; i < n; ++i) {
            double x = bf16_to_f32(ba[i]), y = bf16_to_f32(bb[i]);
            if (!std::isfinite(x)) { ++st.nan_a; continue; }
            if (!std::isfinite(y)) { ++st.nan_b; continue; }
            dot += x * y; na += x * x; nb += y * y;
            st.max_abs = std::max(st.max_abs, std::abs(x - y));
        }
    }
    if (na > 0 && nb > 0) st.cos = dot / std::sqrt(na * nb);
    return st;
}

struct LoadedKernel {
    AX_ENGINE_HANDLE handle = nullptr;
    AX_ENGINE_IO_INFO_T * info = nullptr;
    bool load(const std::string & path) {
        std::ifstream mf(path, std::ios::binary | std::ios::ate);
        if (!mf) { fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
        size_t sz = (size_t) mf.tellg();
        mf.seekg(0);
        std::vector<char> data(sz);
        mf.read(data.data(), (std::streamsize) sz);
        if (AX_ENGINE_CreateHandle(&handle, data.data(), (AX_U32) sz) != 0) return false;
        if (AX_ENGINE_CreateContext(handle) != 0) return false;
        if (AX_ENGINE_GetIOInfo(handle, &info) != 0) return false;
        return true;
    }
    ~LoadedKernel() {
        if (handle) AX_ENGINE_DestroyHandle(handle);
    }
};

int main(int argc, char ** argv) {
    std::string kernel_dir, ref_path, cand_path, kv_list = "2048,4096,8192,32768,65536,131072,262144";
    int layer_idx = 3, qsa_idx = 0, gdn_idx = 0, warmup = 2, reps = 8;
    bool gdn4k_mode = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--kernel-dir" && i + 1 < argc) kernel_dir = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--cand" && i + 1 < argc) cand_path = argv[++i];
        else if (a == "--kvs" && i + 1 < argc) kv_list = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer_idx = atoi(argv[++i]);
        else if (a == "--qsa" && i + 1 < argc) qsa_idx = atoi(argv[++i]);
        else if (a == "--gdn" && i + 1 < argc) gdn_idx = atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--gdn4k") gdn4k_mode = true;
        else if (a == "--zipf") g_zipf_mode = true;
    }
    if (kernel_dir.empty() || ref_path.empty()) {
        fprintf(stderr, "Usage: %s --kernel-dir <dir> --ref <axmodel> [--cand <axmodel>] [--kvs 4096,32768,...] [--warmup 2] [--reps 8]\n", argv[0]);
        return 2;
    }

    if (AX_SYS_Init() != 0) { fprintf(stderr, "AX_SYS_Init failed\n"); return 1; }
    AX_ENGINE_NPU_ATTR_T attr{};
    attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
    if (AX_ENGINE_Init(&attr) != 0) { fprintf(stderr, "AX_ENGINE_Init failed\n"); return 1; }

    LoadedKernel k_ref, k_cand;
    if (!k_ref.load(ref_path)) { fprintf(stderr, "Failed loading ref %s\n", ref_path.c_str()); return 1; }
    bool has_cand = !cand_path.empty();
    if (has_cand && !k_cand.load(cand_path)) { fprintf(stderr, "Failed loading cand %s\n", cand_path.c_str()); return 1; }

    // Load banks index (+ optional dflash2-banks.json for NVFP4 lm_head_w/s/s2)
    std::ifstream bf(kernel_dir + "/qwen4exp-banks.json");
    if (!bf) { fprintf(stderr, "Cannot open qwen4exp-banks.json\n"); return 1; }
    json bj;
    bf >> bj;
    std::string default_bank_file = bj.at("file").get<std::string>();
    json banks_meta = bj.at("banks");
    {
        std::ifstream df(kernel_dir + "/dflash2-banks.json");
        if (df) {
            json dj;
            df >> dj;
            std::string df_file = dj.value("npu_file", std::string("dflash2-npu-banks.bin"));
            if (dj.contains("npu_banks")) {
                for (auto it = dj["npu_banks"].begin(); it != dj["npu_banks"].end(); ++it) {
                    if (!banks_meta.contains(it.key())) {
                        json entry = it.value();
                        if (!entry.contains("file")) entry["file"] = df_file;
                        banks_meta[it.key()] = entry;
                    }
                }
            }
        }
    }

    // Collect all unique tensor names/sizes across ref (and cand)
    std::map<std::string, std::pair<uint64_t, int>> tensors;
    auto collect = [&](AX_ENGINE_IO_INFO_T * info) {
        for (uint32_t i = 0; i < info->nInputSize; ++i) {
            const auto & m = info->pInputs[i];
            uint64_t nb = meta_bytes64(m);
            tensors[m.pName] = { std::max(tensors[m.pName].first, nb), (int) m.eDataType };
        }
        for (uint32_t i = 0; i < info->nOutputSize; ++i) {
            const auto & m = info->pOutputs[i];
            uint64_t nb = meta_bytes64(m);
            tensors[m.pName] = { std::max(tensors[m.pName].first, nb), (int) m.eDataType };
        }
    };
    collect(k_ref.info);
    if (has_cand) collect(k_cand.info);

    std::map<std::string, int> fds;
    auto get_fd = [&](const std::string & fname) -> int {
        auto it = fds.find(fname);
        if (it != fds.end()) return it->second;
        std::string p = kernel_dir + "/" + fname;
        int fd = open(p.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "Cannot open %s\n", p.c_str()); exit(1); }
        fds[fname] = fd;
        return fd;
    };

    std::map<std::string, CmmBuf> pool;
    std::set<std::string> bank_loaded;
    for (const auto & [name, sz_dt] : tensors) {
        auto & buf = pool[name];
        buf.bytes = sz_dt.first;
        buf.dtype = sz_dt.second;
        if (cmm_alloc_cached(&buf.phy, &buf.vir, buf.bytes, "qbench") != 0) {
            fprintf(stderr, "CMM alloc failed for %s (%llu B)\n", name.c_str(), (unsigned long long) buf.bytes);
            return 1;
        }
        if (banks_meta.contains(name)) {
            const auto & bm = banks_meta.at(name);
            std::string f = bm.value("file", default_bank_file);
            uint64_t off = bm.at("off").get<uint64_t>();
            uint64_t bn = bm.at("bytes").get<uint64_t>();
            int fd = get_fd(f);
            uint64_t got = 0;
            while (got < std::min(bn, buf.bytes)) {
                ssize_t r = pread(fd, (char *) buf.vir + got, std::min<uint64_t>(64ULL << 20, std::min(bn, buf.bytes) - got), (off_t) (off + got));
                if (r <= 0) { fprintf(stderr, "pread failed %s\n", name.c_str()); return 1; }
                got += (uint64_t) r;
            }
            cmm_flush(buf.phy, buf.vir, buf.bytes);
            bank_loaded.insert(name);
        } else {
            fill_deterministic(buf, name, buf.dtype);
            cmm_flush(buf.phy, buf.vir, buf.bytes);
        }
    }
    for (auto & [_, fd] : fds) close(fd);
    printf("Loaded %zu tensors (%zu real weight banks)\n", pool.size(), bank_loaded.size());

    // Helper to bind IO
    auto bind_io = [&](LoadedKernel & lk, std::vector<AX_ENGINE_IO_BUFFER_T> & in_io, std::vector<AX_ENGINE_IO_BUFFER_T> & out_io, AX_ENGINE_IO_T & io) {
        in_io.resize(lk.info->nInputSize);
        out_io.resize(lk.info->nOutputSize);
        for (uint32_t i = 0; i < lk.info->nInputSize; ++i) {
            const auto & m = lk.info->pInputs[i];
            auto & b = pool.at(m.pName);
            set_io_buf(in_io[i], b.phy, b.vir, meta_bytes64(m));
        }
        for (uint32_t i = 0; i < lk.info->nOutputSize; ++i) {
            const auto & m = lk.info->pOutputs[i];
            auto & b = pool.at(m.pName);
            set_io_buf(out_io[i], b.phy, b.vir, meta_bytes64(m));
        }
        memset(&io, 0, sizeof(io));
        io.pInputs = in_io.data();
        io.nInputSize = (AX_U32) in_io.size();
        io.pOutputs = out_io.data();
        io.nOutputSize = (AX_U32) out_io.size();
    };

    std::vector<AX_ENGINE_IO_BUFFER_T> ref_in, ref_out, cand_in, cand_out;
    AX_ENGINE_IO_T io_ref{}, io_cand{};
    bind_io(k_ref, ref_in, ref_out, io_ref);
    if (has_cand) bind_io(k_cand, cand_in, cand_out, io_cand);

    // Initialize static RoPE + pages + scalars
    auto set_i32 = [&](const char * nm, int32_t v) {
        if (!pool.count(nm)) return;
        auto & b = pool.at(nm);
        *(int32_t *) b.vir = v;
        cmm_flush(b.phy, b.vir, b.bytes);
    };
    auto set_f32 = [&](const char * nm, float v) {
        if (!pool.count(nm)) return;
        auto & b = pool.at(nm);
        *(float *) b.vir = v;
        cmm_flush(b.phy, b.vir, b.bytes);
    };
    set_i32("layer_index", layer_idx);
    set_i32("qsa_index", qsa_idx);
    set_i32("gdn_index", gdn_idx);
    set_f32("state_active", 1.0f);
    if (pool.count("pages")) {
        auto & b = pool.at("pages");
        int32_t * p = (int32_t *) b.vir;
        for (size_t i = 0; i < b.bytes / 4; ++i) p[i] = (int32_t) i;
        cmm_flush(b.phy, b.vir, b.bytes);
    }
    // Normalized RoPE cos/sin
    for (const char * nm : { "q_cos", "q_sin", "index_cos", "index_sin" }) {
        if (!pool.count(nm)) continue;
        auto & b = pool.at(nm);
        uint16_t * p = (uint16_t *) b.vir;
        bool is_cos = strstr(nm, "cos") != nullptr;
        for (size_t i = 0; i < b.bytes / 2; ++i) {
            float ang = (float) (i / 32) * 0.01f / std::pow(10000.0f, (float) (i % 32) / 32.0f);
            p[i] = f32_to_bf16(is_cos ? std::cos(ang) : std::sin(ang));
        }
        cmm_flush(b.phy, b.vir, b.bytes);
    }

    // Parse KV lengths
    std::vector<int32_t> kvs;
    if (pool.count("kv_length")) {
        size_t pos = 0;
        while (pos < kv_list.size()) {
            size_t c = kv_list.find(',', pos);
            std::string tok = (c == std::string::npos) ? kv_list.substr(pos) : kv_list.substr(pos, c - pos);
            if (!tok.empty()) kvs.push_back(atoi(tok.c_str()));
            if (c == std::string::npos) break;
            pos = c + 1;
        }
    } else {
        kvs.push_back(256);
    }

    // Save initial input copies of mutable small buffers for clean ref vs cand comparison
    const std::vector<std::string> check_outs = { "res_mid", "res_out", "mixed_attn", "injection_attn", "mixed_ffn", "injection_ffn", "moe_out", "logits" };
    const std::vector<std::string> save_small = { "qsa_raw_tail", "gdn_state", "gdn_conv", "res_mid", "res_out", "mixed_attn", "injection_attn", "mixed_ffn", "injection_ffn", "moe_out", "moe_scratch", "q_scratch", "gate_scratch", "logits" };
    std::map<std::string, std::vector<uint8_t>> init_small;
    for (const auto & nm : save_small) {
        if (!pool.count(nm)) continue;
        auto & b = pool.at(nm);
        if (b.bytes <= (128ULL << 20)) {
            init_small[nm].assign((uint8_t *) b.vir, (uint8_t *) b.vir + b.bytes);
        }
    }

    if (gdn4k_mode && has_cand) {
        // Compare N x page-by-page ref (pre_gdn, 256 rows) vs 1 x cand (pre_gdn_512 / pre_gdn_1024 / pre_gdn_4096).
        const int n_pages = std::max(1, (int) (pool.at("res_in").bytes / (256ULL * 4ULL * 2048ULL * 4ULL)));
        const int cand_rows = n_pages * 256;
        set_i32("layer_index", 0);
        set_i32("gdn_index", 0);
        std::vector<std::string> gdn_outs = { "res_mid", "mixed_ffn", "injection_ffn", "gdn_state", "gdn_conv" };
        auto restore_gdn = [&]() {
            for (const auto & [nm, orig] : init_small) {
                auto & b = pool.at(nm);
                memcpy(b.vir, orig.data(), orig.size());
                cmm_flush(b.phy, b.vir, orig.size());
            }
        };
        auto rebind_ref_page = [&](int p) {
            for (uint32_t i = 0; i < k_ref.info->nInputSize; ++i) {
                const auto & m = k_ref.info->pInputs[i];
                auto & b = pool.at(m.pName);
                uint64_t nb = meta_bytes64(m);
                uint64_t off = (std::string(m.pName) == "res_in" || std::string(m.pName) == "res_mid" ||
                                std::string(m.pName) == "mixed_ffn" || std::string(m.pName) == "injection_ffn")
                               ? (uint64_t) p * nb : 0ULL;
                set_io_buf(ref_in[i], b.phy + off, (uint8_t *) b.vir + off, nb);
            }
            for (uint32_t i = 0; i < k_ref.info->nOutputSize; ++i) {
                const auto & m = k_ref.info->pOutputs[i];
                auto & b = pool.at(m.pName);
                uint64_t nb = meta_bytes64(m);
                uint64_t off = (std::string(m.pName) == "res_mid" || std::string(m.pName) == "mixed_ffn" ||
                                std::string(m.pName) == "injection_ffn") ? (uint64_t) p * nb : 0ULL;
                set_io_buf(ref_out[i], b.phy + off, (uint8_t *) b.vir + off, nb);
            }
        };
        for (float sa0 : { 0.0f, 1.0f }) {
            restore_gdn();
            set_i32("valid_tokens", 256);
            for (int p = 0; p < n_pages; ++p) {
                set_f32("state_active", p == 0 ? sa0 : 1.0f);
                rebind_ref_page(p);
                int rc = AX_ENGINE_RunSync(k_ref.handle, &io_ref);
                if (rc != 0) { fprintf(stderr, "REF RunSync failed p=%d rc=0x%x\n", p, rc); return 1; }
            }
            std::map<std::string, std::vector<uint8_t>> snap_ref, snap_cand;
            for (const auto & nm : gdn_outs) {
                auto & b = pool.at(nm);
                cmm_inv(b.phy, b.vir, b.bytes);
                snap_ref[nm].assign((uint8_t *) b.vir, (uint8_t *) b.vir + b.bytes);
            }
            // Cand run 1
            restore_gdn();
            set_i32("valid_tokens", cand_rows);
            set_f32("state_active", sa0);
            int rc = AX_ENGINE_RunSync(k_cand.handle, &io_cand);
            if (rc != 0) { fprintf(stderr, "CAND RunSync failed rc=0x%x\n", rc); return 1; }
            for (const auto & nm : gdn_outs) {
                auto & b = pool.at(nm);
                cmm_inv(b.phy, b.vir, b.bytes);
                snap_cand[nm].assign((uint8_t *) b.vir, (uint8_t *) b.vir + b.bytes);
            }
            // Cand repeat determinism check
            restore_gdn();
            set_i32("valid_tokens", cand_rows);
            set_f32("state_active", sa0);
            AX_ENGINE_RunSync(k_cand.handle, &io_cand);
            size_t rep_diff = 0;
            for (const auto & nm : gdn_outs) {
                auto & b = pool.at(nm);
                cmm_inv(b.phy, b.vir, b.bytes);
                const auto & s1 = snap_cand.at(nm);
                const uint8_t * p2 = (const uint8_t *) b.vir;
                for (size_t k = 0; k < b.bytes; ++k) if (s1[k] != p2[k]) ++rep_diff;
            }
            // Timing
            std::vector<double> t_ref, t_cand;
            for (int w = 0; w < warmup; ++w) {
                set_i32("valid_tokens", 256);
                for (int p = 0; p < n_pages; ++p) { rebind_ref_page(p); AX_ENGINE_RunSync(k_ref.handle, &io_ref); }
                set_i32("valid_tokens", cand_rows);
                AX_ENGINE_RunSync(k_cand.handle, &io_cand);
            }
            for (int r = 0; r < reps; ++r) {
                set_i32("valid_tokens", 256);
                auto t0 = std::chrono::steady_clock::now();
                for (int p = 0; p < n_pages; ++p) { rebind_ref_page(p); AX_ENGINE_RunSync(k_ref.handle, &io_ref); }
                t_ref.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                set_i32("valid_tokens", cand_rows);
                t0 = std::chrono::steady_clock::now();
                AX_ENGINE_RunSync(k_cand.handle, &io_cand);
                t_cand.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(t_ref.begin(), t_ref.end());
            std::sort(t_cand.begin(), t_cand.end());
            double min_cos = 1.0, max_abs = 0.0;
            size_t total_nan = 0;
            for (const auto & nm : gdn_outs) {
                auto st = compare_buf(snap_ref[nm].data(), snap_cand[nm].data(), snap_ref[nm].size(), pool.at(nm).dtype);
                total_nan += st.nan_a + st.nan_b;
                printf("    [%s] cos=%.7f max_abs=%.4g nan=%zu/%zu\n", nm.c_str(), st.cos, st.max_abs, st.nan_a, st.nan_b);
                min_cos = std::min(min_cos, st.cos);
                max_abs = std::max(max_abs, st.max_abs);
            }
            printf("GDN%d sa=%.0f  %dxREF=%7.3f ms  CAND=%7.3f ms  SPEEDUP=%5.2fx  min_cos=%.7f max_abs=%.4g nan=%zu rep_diff=%zu\n",
                   cand_rows, sa0, n_pages, t_ref[t_ref.size()/2], t_cand[t_cand.size()/2], t_ref[t_ref.size()/2] / t_cand[t_cand.size()/2],
                   min_cos, max_abs, total_nan, rep_diff);
        }
        AX_ENGINE_Deinit();
        AX_SYS_Deinit();
        return 0;
    }

    for (int32_t kvl : kvs) {
        int32_t write_slot = 0;
        if (pool.count("kv_length")) {
            int32_t rows = 256;
            int32_t c0 = std::max(0, kvl - rows);
            write_slot = (c0 / 256) * 10 + qsa_idx;
            set_i32("kv_length", kvl);
            set_i32("prefix", c0);
            set_i32("query_count", rows);
            set_i32("valid_tokens", rows);
            set_i32("cos_block_base", c0 / 4);
            if (pool.count("cache_location")) {
                auto & b = pool.at("cache_location");
                int32_t * cl = (int32_t *) b.vir;
                cl[0] = c0 / 256;
                cl[1] = 0;
                cmm_flush(b.phy, b.vir, b.bytes);
            }
            if (pool.count("positions")) {
                auto & b = pool.at("positions");
                int32_t * posp = (int32_t *) b.vir;
                for (int r = 0; r < rows; ++r) posp[r] = c0 + r;
                cmm_flush(b.phy, b.vir, b.bytes);
            }
        } else if (pool.count("valid_tokens")) {
            int32_t vt = pool.count("res_mid") ? (int32_t) (pool.at("res_mid").bytes / (4 * 2048 * 4)) : 256;
            set_i32("valid_tokens", vt);
        }

        // Snapshot only the written page of qsa_index_cache (16 KiB) & qsa_cache (512 KiB) for this kvl
        std::vector<uint8_t> init_idx_page, init_kv_page;
        uint64_t idx_page_off = (uint64_t) write_slot * 64ULL * 128ULL * 2ULL;
        uint64_t kv_page_off  = (uint64_t) write_slot * 2ULL * 256ULL * 2ULL * 256ULL * 2ULL;
        if (pool.count("qsa_index_cache") && idx_page_off + 16384ULL <= pool.at("qsa_index_cache").bytes) {
            auto & b = pool.at("qsa_index_cache");
            init_idx_page.assign((uint8_t *) b.vir + idx_page_off, (uint8_t *) b.vir + idx_page_off + 16384ULL);
        }
        if (pool.count("qsa_cache") && kv_page_off + 524288ULL <= pool.at("qsa_cache").bytes) {
            auto & b = pool.at("qsa_cache");
            init_kv_page.assign((uint8_t *) b.vir + kv_page_off, (uint8_t *) b.vir + kv_page_off + 524288ULL);
        }

        auto restore_tail = [&]() {
            for (const auto & [nm, orig] : init_small) {
                auto & b = pool.at(nm);
                memcpy(b.vir, orig.data(), orig.size());
                cmm_flush(b.phy, b.vir, orig.size());
            }
            if (!init_idx_page.empty()) {
                auto & b = pool.at("qsa_index_cache");
                memcpy((uint8_t *) b.vir + idx_page_off, init_idx_page.data(), init_idx_page.size());
                cmm_flush(b.phy + idx_page_off, (uint8_t *) b.vir + idx_page_off, init_idx_page.size());
            }
            if (!init_kv_page.empty()) {
                auto & b = pool.at("qsa_cache");
                memcpy((uint8_t *) b.vir + kv_page_off, init_kv_page.data(), init_kv_page.size());
                cmm_flush(b.phy + kv_page_off, (uint8_t *) b.vir + kv_page_off, init_kv_page.size());
            }
        };

        auto run_bench = [&](LoadedKernel & lk, AX_ENGINE_IO_T & io, std::map<std::string, std::vector<uint8_t>> & snap, size_t & rep_diff) -> double {
            restore_tail();
            int rc = AX_ENGINE_RunSync(lk.handle, &io);
            if (rc != 0) { fprintf(stderr, "RunSync failed: 0x%x\n", rc); exit(1); }
            for (const auto & nm : check_outs) {
                if (!pool.count(nm)) continue;
                auto & b = pool.at(nm);
                cmm_inv(b.phy, b.vir, b.bytes);
                snap[nm].assign((uint8_t *) b.vir, (uint8_t *) b.vir + b.bytes);
            }
            // Repeat determinism check
            restore_tail();
            if (AX_ENGINE_RunSync(lk.handle, &io) != 0) { fprintf(stderr, "RunSync repeat failed\n"); exit(1); }
            rep_diff = 0;
            for (const auto & nm : check_outs) {
                if (!pool.count(nm)) continue;
                auto & b = pool.at(nm);
                cmm_inv(b.phy, b.vir, b.bytes);
                const auto & s1 = snap.at(nm);
                const uint8_t * p2 = (const uint8_t *) b.vir;
                for (size_t k = 0; k < b.bytes; ++k) if (s1[k] != p2[k]) ++rep_diff;
            }
            for (int w = 0; w < warmup; ++w) AX_ENGINE_RunSync(lk.handle, &io);
            std::vector<double> ts;
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                AX_ENGINE_RunSync(lk.handle, &io);
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };

        std::map<std::string, std::vector<uint8_t>> snap_ref, snap_cand;
        size_t rd_ref = 0, rd_cand = 0;
        double ms_ref = run_bench(k_ref, io_ref, snap_ref, rd_ref);
        if (!has_cand) {
            printf("KV=%6d  REF=%7.3f ms (rep_diff=%zu)\n", kvl, ms_ref, rd_ref);
        } else {
            double ms_cand = run_bench(k_cand, io_cand, snap_cand, rd_cand);
            double min_cos = 1.0, max_abs = 0.0;
            size_t total_nan = 0;
            std::string worst_nm;
            for (const auto & nm : check_outs) {
                if (!snap_ref.count(nm)) continue;
                auto st = compare_buf(snap_ref[nm].data(), snap_cand[nm].data(), snap_ref[nm].size(), pool.at(nm).dtype);
                total_nan += st.nan_a + st.nan_b;
                printf("    [%s] cos=%.7f max_abs=%.4g nan=%zu/%zu\n", nm.c_str(), st.cos, st.max_abs, st.nan_a, st.nan_b);
                if (nm == "moe_out") continue; // scratch-only output (may be fused away)
                if (st.cos < min_cos) { min_cos = st.cos; worst_nm = nm; }
                max_abs = std::max(max_abs, st.max_abs);
            }
            printf("KV=%6d  REF=%7.3f ms  CAND=%7.3f ms  SPEEDUP=%5.2fx  min_cos=%.7f(%s) max_abs=%.4g nan=%zu rep_diff=%zu\n",
                   kvl, ms_ref, ms_cand, ms_ref / ms_cand, min_cos, worst_nm.empty() ? "all" : worst_nm.c_str(), max_abs, total_nan, rd_cand);
        }
        fflush(stdout);
    }

    AX_ENGINE_Deinit();
    AX_SYS_Deinit();
    return 0;
}
