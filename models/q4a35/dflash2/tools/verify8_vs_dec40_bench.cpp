// End-to-end 40-layer real-weight verification & latency benchmark on AX8860P:
//   qwen4_verify8_fused_v248320.axmodel vs 8x sequential (dec_loop40_256k + dec_head)
//
// Tests:
//   1. Bit-for-bit REPEAT_CHECK on full 40L qwen4_verify8_fused_v248320.axmodel
//   2. Round 1 (c0=0, nprev=0, T=8) numerical & argmax match vs 8x (dec_loop40_256k + dec_head)
//   3. Round 2 (c0=5, nprev=5 partial-accept rollback!, T=8) numerical & argmax match vs dec_loop40_256k + dec_head
//   4. Real-weight 40L latency sweep across ctx = 8, 512, 2048, 4096, 8192 and verify_rows = 8, 6, 5
//      plus dec_loop40_256k + dec_head baseline latency!
#include "ax_engine_api.h"
#include "ax_sys_api.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

struct CmmBuf {
    AX_U64 phy = 0;
    void * vir = nullptr;
    uint64_t size = 0;
    bool owned = false;

    ~CmmBuf() { free_buf(); }
    void free_buf() {
        if (owned && vir) {
            AX_SYS_MemFree(phy, vir);
            phy = 0;
            vir = nullptr;
            size = 0;
            owned = false;
        }
    }
    void alloc(uint64_t nbytes, const char * tag, bool zero = true) {
        free_buf();
        uint64_t padded = std::max<uint64_t>(nbytes, 128);
        padded = (padded + 127ULL) & ~127ULL;
        using alloc64_fn = AX_S32 (*)(AX_U64 *, AX_VOID **, uint64_t, AX_U32, const AX_S8 *);
        AX_S32 r = (padded > UINT32_MAX)
            ? ((alloc64_fn) AX_SYS_MemAllocCached)(&phy, &vir, padded, 128, (const AX_S8 *) tag)
            : AX_SYS_MemAllocCached(&phy, &vir, (AX_U32) padded, 128, (const AX_S8 *) tag);
        if (r != 0 || !vir) {
            fprintf(stderr, "CMM alloc FAILED (%s, %.2f MiB): 0x%x\n", tag, padded / 1048576.0, r);
            exit(1);
        }
        size = padded;
        owned = true;
        if (zero) {
            memset(vir, 0, padded);
            flush(0, padded);
        }
    }
    void flush(uint64_t off, uint64_t nbytes) const {
        constexpr uint64_t CHUNK = 512ULL << 20;
        uint64_t cur = 0;
        while (cur < nbytes) {
            uint64_t k = std::min(CHUNK, nbytes - cur);
            AX_SYS_MflushCache(phy + off + cur, (uint8_t *) vir + off + cur, (AX_U32) k);
            cur += k;
        }
    }
    void invalidate(uint64_t off, uint64_t nbytes) const {
        constexpr uint64_t CHUNK = 512ULL << 20;
        uint64_t cur = 0;
        while (cur < nbytes) {
            uint64_t k = std::min(CHUNK, nbytes - cur);
            AX_SYS_MinvalidateCache(phy + off + cur, (uint8_t *) vir + off + cur, (AX_U32) k);
            cur += k;
        }
    }
};

struct BankView {
    AX_U64 phy = 0;
    void * vir = nullptr;
    uint64_t bytes = 0;
};

static AX_ENGINE_IO_BUFFER_T make_io(AX_U64 phy, void * vir, uint64_t nbytes) {
    AX_ENGINE_IO_BUFFER_T b;
    memset(&b, 0, sizeof(b));
    b.phyAddr = phy;
    b.pVirAddr = vir;
    static_assert(offsetof(AX_ENGINE_IO_BUFFER_T, nSize) == 16, "nSize offset");
    memcpy(&b.nSize, &nbytes, sizeof(nbytes));
    return b;
}

static AX_ENGINE_IO_BUFFER_T make_io(const CmmBuf & c, uint64_t nbytes = 0) {
    return make_io(c.phy, c.vir, nbytes ? nbytes : c.size);
}

static AX_ENGINE_IO_BUFFER_T make_io(const BankView & v) {
    return make_io(v.phy, v.vir, v.bytes);
}

static uint16_t fp32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t) ((u + rounding) >> 16);
}

static float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void parallel_pread(const std::string & path, void * dst, uint64_t bytes, int nthreads = 4) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        exit(1);
    }
    std::vector<std::thread> thrs;
    uint64_t chunk = (bytes + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; ++t) {
        uint64_t s = (uint64_t) t * chunk;
        if (s >= bytes) break;
        uint64_t e = std::min(bytes, s + chunk);
        thrs.emplace_back([fd, dst, s, e]() {
            uint64_t pos = s;
            while (pos < e) {
                size_t want = (size_t) std::min<uint64_t>(e - pos, 64ULL << 20);
                ssize_t got = pread(fd, (uint8_t *) dst + pos, want, (off_t) pos);
                if (got <= 0) {
                    fprintf(stderr, "pread failed at %llu\n", (unsigned long long) pos);
                    exit(1);
                }
                pos += (uint64_t) got;
            }
        });
    }
    for (auto & th : thrs) th.join();
    close(fd);
}

struct LoadedKernel {
    AX_ENGINE_HANDLE handle = nullptr;
    AX_ENGINE_IO_INFO_T * info = nullptr;
    std::vector<AX_ENGINE_IO_BUFFER_T> in_bufs, out_bufs;
    AX_ENGINE_IO_T io{};

    void load(const std::string & path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
        size_t sz = (size_t) f.tellg();
        f.seekg(0);
        std::vector<char> data(sz);
        f.read(data.data(), (std::streamsize) sz);
        int r = AX_ENGINE_CreateHandle(&handle, data.data(), (AX_U32) sz);
        if (r != 0) { fprintf(stderr, "CreateHandle %s failed: 0x%x\n", path.c_str(), r); exit(1); }
        r = AX_ENGINE_CreateContext(handle);
        if (r != 0) { fprintf(stderr, "CreateContext %s failed: 0x%x\n", path.c_str(), r); exit(1); }
        r = AX_ENGINE_GetIOInfo(handle, &info);
        if (r != 0 || !info) { fprintf(stderr, "GetIOInfo %s failed: 0x%x\n", path.c_str(), r); exit(1); }
        in_bufs.resize(info->nInputSize);
        out_bufs.resize(info->nOutputSize);
        memset(&io, 0, sizeof(io));
        io.nInputSize = info->nInputSize;
        io.pInputs = in_bufs.data();
        io.nOutputSize = info->nOutputSize;
        io.pOutputs = out_bufs.data();
    }
    double run_ms() {
        auto t0 = std::chrono::steady_clock::now();
        int r = AX_ENGINE_RunSync(handle, &io);
        auto t1 = std::chrono::steady_clock::now();
        if (r != 0) {
            fprintf(stderr, "AX_ENGINE_RunSync FAILED: 0x%x\n", r);
            exit(1);
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    ~LoadedKernel() {
        if (handle) AX_ENGINE_DestroyHandle(handle);
    }
};

static std::string canonical_bank_name(const std::string & name) {
    static const std::map<std::string, std::string> aliases = {
        {"ple_key_s", "ple_key_scale"},
        {"ple_value_s", "ple_value_scale"},
        {"hc_attn_down_s", "hc_attn_down_scale"},
        {"hc_attn_up_s", "hc_attn_up_scale"},
        {"hc_ffn_down_s", "hc_ffn_down_scale"},
        {"hc_ffn_up_s", "hc_ffn_up_scale"},
        {"final_hc_down_s", "final_hc_down_scale"},
        {"final_hc_up_s", "final_hc_up_scale"},
        {"gdn_w_q_s", "gdn_w_q_scale"}, {"gdn_w_q_s2", "gdn_w_q_scale2"},
        {"gdn_w_k_s", "gdn_w_k_scale"}, {"gdn_w_k_s2", "gdn_w_k_scale2"},
        {"gdn_w_v_s", "gdn_w_v_scale"}, {"gdn_w_v_s2", "gdn_w_v_scale2"},
        {"gdn_w_z_s", "gdn_w_z_scale"}, {"gdn_w_z_s2", "gdn_w_z_scale2"},
        {"gdn_w_o_s", "gdn_w_o_scale"}, {"gdn_w_o_s2", "gdn_w_o_scale2"},
        {"qsa_w_q_s", "qsa_w_q_scale"},
        {"qsa_w_k_s", "qsa_w_k_scale"},
        {"qsa_w_v_s", "qsa_w_v_scale"},
        {"qsa_w_o_s", "qsa_w_o_scale"},
        {"qsa_w_index_qk_s", "qsa_w_index_qk_scale"},
        {"moe_route_s", "moe_route_scale"}, {"moe_route_s2", "moe_route_scale2"},
        {"moe_sh_gp", "moe_shared_gate_proj"}, {"moe_sh_gp_s", "moe_shared_gate_proj_scale"},
        {"moe_sh_up", "moe_shared_up_proj"}, {"moe_sh_up_s", "moe_shared_up_proj_scale"},
        {"moe_sh_dn", "moe_shared_down_proj"}, {"moe_sh_dn_s", "moe_shared_down_proj_scale"},
        {"moe_exp_gu", "moe_expert_gate_up"}, {"moe_exp_gu_s", "moe_expert_gate_up_scale"}, {"moe_exp_gu_s2", "moe_expert_gate_up_scale2"},
        {"moe_exp_dn", "moe_expert_down"}, {"moe_exp_dn_s", "moe_expert_down_scale"}, {"moe_exp_dn_s2", "moe_expert_down_scale2"},
    };
    auto it = aliases.find(name);
    return it != aliases.end() ? it->second : name;
}

static double cosine_f32(const float * a, const float * b, size_t n, double * max_abs_out = nullptr) {
    double dot = 0, na = 0, nb = 0, ma = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        ma = std::max(ma, std::abs(x - y));
    }
    if (max_abs_out) *max_abs_out = ma;
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

int main(int argc, char ** argv) {
    std::string q4_dir = "/mnt/ssd/qtang/Qwen4-35B-A3B-AX8860-llama.cpp/kernels";
    std::string df_dir = "/mnt/ssd/qtang/dflash2_pkg";
    if (argc > 1) q4_dir = argv[1];
    if (argc > 2) df_dir = argv[2];

    if (AX_SYS_Init() != 0) { fprintf(stderr, "AX_SYS_Init failed\n"); return 1; }
    AX_ENGINE_NPU_ATTR_T attr{};
    attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
    if (AX_ENGINE_Init(&attr) != 0) { fprintf(stderr, "AX_ENGINE_Init failed\n"); return 1; }

    auto t_start = std::chrono::steady_clock::now();
    printf("Loading Qwen4 + DFlash2 weight banks into CMM...\n");

    json q4j, dfj;
    { std::ifstream f(q4_dir + "/qwen4exp-banks.json"); q4j = json::parse(f); }
    { std::ifstream f(df_dir + "/dflash2-banks.json"); dfj = json::parse(f); }

    std::map<std::string, CmmBuf> file_cmm;
    std::map<std::string, BankView> banks;

    for (auto & fi : q4j["files"]) {
        std::string fname = fi["file"];
        uint64_t fbytes = fi["bytes"];
        printf("  loading %s (%.2f GiB)...\n", fname.c_str(), fbytes / 1073741824.0);
        auto & buf = file_cmm[fname];
        buf.alloc(fbytes, fname.c_str(), false);
        parallel_pread(q4_dir + "/" + fname, buf.vir, fbytes, 4);
        buf.flush(0, fbytes);
    }
    for (auto & [name, meta] : q4j["banks"].items()) {
        std::string fname = meta["file"];
        uint64_t off = meta["off"];
        uint64_t bytes = meta["bytes"];
        auto & c = file_cmm.at(fname);
        banks[name] = { c.phy + off, (uint8_t *) c.vir + off, bytes };
    }
    {
        std::string df_fname = "dflash2-npu-banks.bin";
        std::ifstream fs(df_dir + "/" + df_fname, std::ios::binary | std::ios::ate);
        uint64_t fbytes = (uint64_t) fs.tellg();
        printf("  loading %s (%.1f MiB)...\n", df_fname.c_str(), fbytes / 1048576.0);
        auto & buf = file_cmm[df_fname];
        buf.alloc(fbytes, df_fname.c_str(), false);
        parallel_pread(df_dir + "/" + df_fname, buf.vir, fbytes, 4);
        buf.flush(0, fbytes);
        for (auto & [name, meta] : dfj["npu_banks"].items()) {
            uint64_t off = meta["off"];
            uint64_t bytes = meta["bytes"];
            banks[name] = { buf.phy + off, (uint8_t *) buf.vir + off, bytes };
        }
    }
    printf("Banks loaded in %.2fs!\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());

    // Load rope.bin (first half cos, second half sin; rotary=32 floats/row)
    std::vector<float> rope_cos, rope_sin;
    {
        std::ifstream rf(q4_dir + "/rope.bin", std::ios::binary | std::ios::ate);
        if (rf) {
            size_t rbytes = (size_t) rf.tellg();
            size_t rows = rbytes / (32 * sizeof(float) * 2);
            rf.seekg(0);
            rope_cos.resize(rows * 32);
            rope_sin.resize(rows * 32);
            rf.read((char *) rope_cos.data(), (std::streamsize) (rows * 32 * 4));
            rf.read((char *) rope_sin.data(), (std::streamsize) (rows * 32 * 4));
            printf("Loaded rope.bin (%zu rows)\n", rows);
        } else {
            size_t rows = 16384;
            rope_cos.resize(rows * 32);
            rope_sin.resize(rows * 32);
            for (size_t p = 0; p < rows; ++p) {
                for (int j = 0; j < 32; ++j) {
                    double inv = 1.0 / std::pow(10000000.0, (2.0 * j) / 64.0);
                    double ang = (double) p * inv;
                    rope_cos[p * 32 + j] = (float) std::cos(ang);
                    rope_sin[p * 32 + j] = (float) std::sin(ang);
                }
            }
        }
    }

    // Load kernels
    LoadedKernel k_dec, k_head, k_v8;
    k_dec.load(q4_dir + "/dec_loop40_256k.axmodel");
    k_head.load(q4_dir + "/dec_head.axmodel");
    k_v8.load(df_dir + "/qwen4_verify8_fused_v248320.axmodel");
    printf("Loaded all 3 kernels cleanly!\n");

    // Allocate shared persistent state (exact 64-bit sizes!)
    constexpr uint64_t SZ_GDN_STATE = 30ULL * 1 * 32 * 128 * 128 * 4;
    constexpr uint64_t SZ_GDN_CONV  = 30ULL * 1 * 3 * 8192 * 2;
    constexpr uint64_t SZ_PLE_STATE = 1ULL * 9 * 8192 * 2;
    constexpr uint64_t SZ_QSA_CACHE = 10240ULL * 2 * 256 * 2 * 256 * 2; // 5 GiB
    constexpr uint64_t SZ_QSA_IDX   = 10240ULL * 64 * 128 * 2;
    constexpr uint64_t SZ_QSA_TAIL  = 10240ULL * 4 * 128 * 2;

    CmmBuf gdn_state, gdn_conv, ple_state, qsa_cache, qsa_index_cache, qsa_raw_tail;
    gdn_state.alloc(SZ_GDN_STATE, "gdn_state");
    gdn_conv.alloc(SZ_GDN_CONV, "gdn_conv");
    ple_state.alloc(SZ_PLE_STATE, "ple_state");
    qsa_cache.alloc(SZ_QSA_CACHE, "qsa_cache", false); // zero only used pages!
    qsa_index_cache.alloc(SZ_QSA_IDX, "qsa_index_cache", true);
    qsa_raw_tail.alloc(SZ_QSA_TAIL, "qsa_raw_tail", true);

    // Zero first 40 pages of qsa_cache (10240 tokens * 10 layers)
    {
        uint64_t z_bytes = 40ULL * 10 * 2 * 256 * 2 * 256 * 2;
        memset(qsa_cache.vir, 0, z_bytes);
        qsa_cache.flush(0, z_bytes);
    }

    auto reset_states = [&]() {
        memset(gdn_state.vir, 0, SZ_GDN_STATE); gdn_state.flush(0, SZ_GDN_STATE);
        memset(gdn_conv.vir, 0, SZ_GDN_CONV); gdn_conv.flush(0, SZ_GDN_CONV);
        memset(ple_state.vir, 0, SZ_PLE_STATE); ple_state.flush(0, SZ_PLE_STATE);
        memset(qsa_raw_tail.vir, 0, 40ULL * 10 * 4 * 128 * 2); qsa_raw_tail.flush(0, 40ULL * 10 * 4 * 128 * 2);
        memset(qsa_index_cache.vir, 0, 40ULL * 10 * 64 * 128 * 2); qsa_index_cache.flush(0, 40ULL * 10 * 64 * 128 * 2);
        uint64_t z_bytes = 40ULL * 10 * 2 * 256 * 2 * 256 * 2;
        memset(qsa_cache.vir, 0, z_bytes); qsa_cache.flush(0, z_bytes);
    };

    // Dynamic buffers for dec_loop40 + dec_head
    std::map<std::string, CmmBuf> d_bufs;
    auto mk = [&](const std::string & name, uint64_t bytes) -> CmmBuf & {
        auto & c = d_bufs[name];
        c.alloc(bytes, name.c_str(), true);
        return c;
    };
    mk("dec_res_in", 32768);
    mk("dec_res_out", 32768);
    mk("dec_state_active", 4);
    mk("dec_positions", 4);
    mk("dec_prefix", 4);
    mk("dec_kv_length", 4);
    mk("dec_query_count", 4);
    mk("dec_cache_location", 8);
    mk("dec_pages", 4096);
    mk("dec_q_cos", 64);
    mk("dec_q_sin", 64);
    mk("dec_index_cos", 256);
    mk("dec_index_sin", 256);
    mk("dec_cos_block_base", 4);
    mk("dec_ple_embd", 4096);
    mk("dec_ple_tmp", 32768);
    mk("dec_gdn_state_sel", 2097152);
    mk("dec_gdn_conv_sel", 49152);
    mk("head_mixed", 4096);
    mk("head_logits", 248320 * 4);

    // Dynamic & delta buffers for verify8
    mk("v8_tok_embd_in", 8 * 2048 * 2);
    mk("v8_ple_embd", 8 * 2048 * 2);
    mk("v8_nprev_i", 4);
    mk("v8_state_active_f", 4);
    mk("v8_verify_rows", 4);
    mk("v8_positions", 32);
    mk("v8_kv_length", 4);
    mk("v8_cache_location", 8);
    mk("v8_pages", 4096);
    mk("v8_q_cos", 8 * 32 * 2);
    mk("v8_q_sin", 8 * 32 * 2);
    mk("v8_index_cos", 4 * 32 * 2);
    mk("v8_index_sin", 4 * 32 * 2);
    mk("v8_cos_block_base", 4);

    // Ping-pong GDN delta banks (slot 0 and slot 1)
    mk("delta_k_0", 30ULL * 32 * 8 * 128 * 2);
    mk("delta_u_0", 30ULL * 32 * 8 * 128 * 4);
    mk("delta_g_0", 30ULL * 32 * 8 * 4);
    mk("delta_c_0", 30ULL * 8 * 8192 * 2);
    mk("delta_k_1", 30ULL * 32 * 8 * 128 * 2);
    mk("delta_u_1", 30ULL * 32 * 8 * 128 * 4);
    mk("delta_g_1", 30ULL * 32 * 8 * 4);
    mk("delta_c_1", 30ULL * 8 * 8192 * 2);

    mk("v8_argmax_ids", 32);
    mk("v8_argmax_vals", 32);
    mk("v8_ctx_raw", 8 * 2048 * 2);
    mk("v8_h_final", 8 * 2048 * 2);
    mk("v8_ple_norm", 8 * 8192 * 2);
    mk("v8_qsa_tail_rows", 8 * 10 * 4 * 128 * 2);

    // Initialize pages = 0..1023
    for (int i = 0; i < 1024; ++i) {
        ((int32_t *) d_bufs["dec_pages"].vir)[i] = i;
        ((int32_t *) d_bufs["v8_pages"].vir)[i] = i;
    }
    d_bufs["dec_pages"].flush(0, 4096);
    d_bufs["v8_pages"].flush(0, 4096);

    // Bind dec_loop40_256k
    std::map<std::string, BankView> state_views = {
        {"gdn_state", {gdn_state.phy, gdn_state.vir, SZ_GDN_STATE}},
        {"gdn_conv", {gdn_conv.phy, gdn_conv.vir, SZ_GDN_CONV}},
        {"ple_state", {ple_state.phy, ple_state.vir, SZ_PLE_STATE}},
        {"qsa_cache", {qsa_cache.phy, qsa_cache.vir, SZ_QSA_CACHE}},
        {"qsa_index_cache", {qsa_index_cache.phy, qsa_index_cache.vir, SZ_QSA_IDX}},
        {"qsa_raw_tail", {qsa_raw_tail.phy, qsa_raw_tail.vir, SZ_QSA_TAIL}},
    };

    for (AX_U32 i = 0; i < k_dec.info->nInputSize; ++i) {
        std::string n = k_dec.info->pInputs[i].pName;
        if (state_views.count(n)) k_dec.in_bufs[i] = make_io(state_views[n]);
        else if (banks.count(n)) k_dec.in_bufs[i] = make_io(banks[n]);
        else if (d_bufs.count("dec_" + n)) k_dec.in_bufs[i] = make_io(d_bufs["dec_" + n], k_dec.info->pInputs[i].nSize);
        else { fprintf(stderr, "Unbound dec_loop40 input: %s\n", n.c_str()); return 1; }
    }
    k_dec.out_bufs[0] = make_io(d_bufs["dec_res_out"], 32768);

    // Bind dec_head
    for (AX_U32 i = 0; i < k_head.info->nInputSize; ++i) {
        std::string n = k_head.info->pInputs[i].pName;
        if (n == "res_in") k_head.in_bufs[i] = make_io(d_bufs["dec_res_out"], 32768);
        else if (n == "mixed") k_head.in_bufs[i] = make_io(d_bufs["head_mixed"], 4096);
        else if (banks.count(n)) k_head.in_bufs[i] = make_io(banks[n]);
        else { fprintf(stderr, "Unbound dec_head input: %s\n", n.c_str()); return 1; }
    }
    k_head.out_bufs[0] = make_io(d_bufs["head_logits"], 248320 * 4);

    // Helper to bind qwen4_verify8_fused with chosen prev/out delta slot (0 or 1)
    auto bind_v8 = [&](int out_slot) {
        int prev_slot = 1 - out_slot;
        std::string ps = std::to_string(prev_slot);
        std::string os = std::to_string(out_slot);
        for (AX_U32 i = 0; i < k_v8.info->nInputSize; ++i) {
            std::string n = k_v8.info->pInputs[i].pName;
            std::string cn = canonical_bank_name(n);
            if (state_views.count(n)) k_v8.in_bufs[i] = make_io(state_views[n]);
            else if (banks.count(cn)) k_v8.in_bufs[i] = make_io(banks[cn]);
            else if (n == "prev_k_bank") k_v8.in_bufs[i] = make_io(d_bufs["delta_k_" + ps], 30ULL*32*8*128*2);
            else if (n == "prev_u_bank") k_v8.in_bufs[i] = make_io(d_bufs["delta_u_" + ps], 30ULL*32*8*128*4);
            else if (n == "prev_g_bank") k_v8.in_bufs[i] = make_io(d_bufs["delta_g_" + ps], 30ULL*32*8*4);
            else if (n == "prev_conv_bank") k_v8.in_bufs[i] = make_io(d_bufs["delta_c_" + ps], 30ULL*8*8192*2);
            else if (d_bufs.count("v8_" + n)) k_v8.in_bufs[i] = make_io(d_bufs["v8_" + n], k_v8.info->pInputs[i].nSize);
            else { fprintf(stderr, "Unbound verify8 input: %s (canon %s)\n", n.c_str(), cn.c_str()); exit(1); }
        }
        std::map<std::string, std::pair<std::string, uint64_t>> out_map = {
            {"argmax_ids_out", {"v8_argmax_ids", 32}},
            {"argmax_vals_out", {"v8_argmax_vals", 32}},
            {"ctx_raw_out", {"v8_ctx_raw", 8*2048*2}},
            {"h_final_out", {"v8_h_final", 8*2048*2}},
            {"ple_norm_out", {"v8_ple_norm", 8*8192*2}},
            {"qsa_tail_rows_out", {"v8_qsa_tail_rows", 8*10*4*128*2}},
            {"out_k_bank", {"delta_k_" + os, 30ULL*32*8*128*2}},
            {"out_u_bank", {"delta_u_" + os, 30ULL*32*8*128*4}},
            {"out_g_bank", {"delta_g_" + os, 30ULL*32*8*4}},
            {"out_conv_bank", {"delta_c_" + os, 30ULL*8*8192*2}},
        };
        for (AX_U32 i = 0; i < k_v8.info->nOutputSize; ++i) {
            std::string n = k_v8.info->pOutputs[i].pName;
            auto & e = out_map.at(n);
            k_v8.out_bufs[i] = make_io(d_bufs[e.first], e.second);
        }
    };
    bind_v8(0);

    // Deterministic synthetic token & PLE embeddings (16 tokens, realistic RMS ~ 0.04)
    constexpr int NTOK = 16;
    std::vector<uint16_t> tok_bf16(NTOK * 2048), ple_bf16(NTOK * 2048);
    uint64_t rng = 0x123456789abcdefULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int32_t v = (int32_t) (rng >> 40) - (1 << 23);
        return (float) v * (0.06f / (float) (1 << 23));
    };
    for (int i = 0; i < NTOK * 2048; ++i) {
        tok_bf16[i] = fp32_to_bf16(next_f());
        ple_bf16[i] = fp32_to_bf16(next_f());
    }
    if (FILE * ft = fopen("/tmp/real_tok16.bin", "rb")) {
        size_t got = fread(tok_bf16.data(), 2, NTOK * 2048, ft);
        fclose(ft);
        if (got == (size_t) NTOK * 2048) {
            printf("Using REAL Qwen4 GGUF token_embd (/tmp/real_tok16.bin) + zero PLE!\n");
            std::fill(ple_bf16.begin(), ple_bf16.end(), (uint16_t) 0);
        }
    }

    auto setup_v8_step = [&](int c0, int nprev, int vr, const uint16_t * tok_rows, const uint16_t * ple_rows) {
        memcpy(d_bufs["v8_tok_embd_in"].vir, tok_rows, 8 * 2048 * 2);
        d_bufs["v8_tok_embd_in"].flush(0, 8 * 2048 * 2);
        memcpy(d_bufs["v8_ple_embd"].vir, ple_rows, 8 * 2048 * 2);
        d_bufs["v8_ple_embd"].flush(0, 8 * 2048 * 2);
        *(int32_t *) d_bufs["v8_nprev_i"].vir = nprev; d_bufs["v8_nprev_i"].flush(0, 4);
        *(float *) d_bufs["v8_state_active_f"].vir = (c0 > 0) ? 1.0f : 0.0f; d_bufs["v8_state_active_f"].flush(0, 4);
        *(int32_t *) d_bufs["v8_verify_rows"].vir = vr; d_bufs["v8_verify_rows"].flush(0, 4);
        int32_t * pos = (int32_t *) d_bufs["v8_positions"].vir;
        for (int r = 0; r < 8; ++r) pos[r] = c0 + r;
        d_bufs["v8_positions"].flush(0, 32);
        *(int32_t *) d_bufs["v8_kv_length"].vir = c0 + vr; d_bufs["v8_kv_length"].flush(0, 4);
        int32_t * cl = (int32_t *) d_bufs["v8_cache_location"].vir;
        cl[0] = c0 / 256; cl[1] = c0 % 256; d_bufs["v8_cache_location"].flush(0, 8);
        int32_t cbb = std::max(c0 / 4 - 1, 0);
        *(int32_t *) d_bufs["v8_cos_block_base"].vir = cbb; d_bufs["v8_cos_block_base"].flush(0, 4);
        uint16_t * qc = (uint16_t *) d_bufs["v8_q_cos"].vir;
        uint16_t * qs = (uint16_t *) d_bufs["v8_q_sin"].vir;
        for (int r = 0; r < 8; ++r) {
            int p = c0 + r;
            for (int j = 0; j < 32; ++j) {
                qc[r * 32 + j] = fp32_to_bf16(rope_cos[p * 32 + j]);
                qs[r * 32 + j] = fp32_to_bf16(rope_sin[p * 32 + j]);
            }
        }
        d_bufs["v8_q_cos"].flush(0, 8 * 32 * 2);
        d_bufs["v8_q_sin"].flush(0, 8 * 32 * 2);
        uint16_t * ic = (uint16_t *) d_bufs["v8_index_cos"].vir;
        uint16_t * is = (uint16_t *) d_bufs["v8_index_sin"].vir;
        for (int r = 0; r < 4; ++r) {
            int p = 4 * (cbb + r);
            for (int j = 0; j < 32; ++j) {
                ic[r * 32 + j] = fp32_to_bf16(rope_cos[p * 32 + j]);
                is[r * 32 + j] = fp32_to_bf16(rope_sin[p * 32 + j]);
            }
        }
        d_bufs["v8_index_cos"].flush(0, 4 * 32 * 2);
        d_bufs["v8_index_sin"].flush(0, 4 * 32 * 2);
    };

    // =========================================================================
    // TEST 1: REPEAT_CHECK on full 40L qwen4_verify8_fused_v248320.axmodel
    // =========================================================================
    printf("\n=== TEST 1: 40L Verify8 REPEAT_CHECK ===\n");
    reset_states();
    bind_v8(0);
    setup_v8_step(0, 0, 8, tok_bf16.data(), ple_bf16.data());
    double t_first = k_v8.run_ms();
    std::vector<std::vector<uint8_t>> snap1(k_v8.info->nOutputSize);
    for (AX_U32 i = 0; i < k_v8.info->nOutputSize; ++i) {
        uint64_t sz = 0; memcpy(&sz, &k_v8.out_bufs[i].nSize, 8);
        AX_SYS_MinvalidateCache(k_v8.out_bufs[i].phyAddr, k_v8.out_bufs[i].pVirAddr, (AX_U32) sz);
        snap1[i].assign((uint8_t *) k_v8.out_bufs[i].pVirAddr, (uint8_t *) k_v8.out_bufs[i].pVirAddr + sz);
    }
    reset_states();
    setup_v8_step(0, 0, 8, tok_bf16.data(), ple_bf16.data());
    double t_second = k_v8.run_ms();
    uint64_t total_diff = 0;
    for (AX_U32 i = 0; i < k_v8.info->nOutputSize; ++i) {
        uint64_t sz = 0; memcpy(&sz, &k_v8.out_bufs[i].nSize, 8);
        AX_SYS_MinvalidateCache(k_v8.out_bufs[i].phyAddr, k_v8.out_bufs[i].pVirAddr, (AX_U32) sz);
        uint64_t db = 0;
        const uint8_t * p = (const uint8_t *) k_v8.out_bufs[i].pVirAddr;
        for (uint64_t k = 0; k < sz; ++k) if (p[k] != snap1[i][k]) ++db;
        if (db) printf("  DIFF out[%u] %s: %llu bytes\n", i, k_v8.info->pOutputs[i].pName, (unsigned long long) db);
        total_diff += db;
    }
    printf("REPEAT_CHECK total_diff_bytes=%llu (run1=%.3f ms, run2=%.3f ms)\n",
           (unsigned long long) total_diff, t_first, t_second);

    // =========================================================================
    // TEST 2 & 3: Numerical oracle vs 13x sequential (dec_loop40 + dec_head)
    //   Round 1: c0=0, nprev=0 -> tokens 0..7
    //   Round 2: c0=5, nprev=5 (partial-accept rollback!) -> tokens 5..12
    // =========================================================================
    printf("\n=== TEST 2 & 3: 40L Verify8 vs dec_loop40_256k + dec_head ===\n");
    reset_states();
    std::vector<int32_t> ref_ids(13);
    std::vector<float> ref_vals(13);
    std::vector<std::vector<float>> ref_mixed(13, std::vector<float>(2048));
    std::vector<double> dec_ms_list;
    for (int t = 0; t < 13; ++t) {
        float * rin = (float *) d_bufs["dec_res_in"].vir;
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < 2048; ++j)
                rin[b * 2048 + j] = bf16_to_fp32(tok_bf16[t * 2048 + j]);
        d_bufs["dec_res_in"].flush(0, 32768);
        memcpy(d_bufs["dec_ple_embd"].vir, ple_bf16.data() + t * 2048, 4096);
        d_bufs["dec_ple_embd"].flush(0, 4096);
        *(float *) d_bufs["dec_state_active"].vir = (t > 0) ? 1.0f : 0.0f; d_bufs["dec_state_active"].flush(0, 4);
        *(int32_t *) d_bufs["dec_positions"].vir = t; d_bufs["dec_positions"].flush(0, 4);
        *(int32_t *) d_bufs["dec_prefix"].vir = t; d_bufs["dec_prefix"].flush(0, 4);
        *(int32_t *) d_bufs["dec_kv_length"].vir = t + 1; d_bufs["dec_kv_length"].flush(0, 4);
        *(int32_t *) d_bufs["dec_query_count"].vir = 1; d_bufs["dec_query_count"].flush(0, 4);
        int32_t * cl = (int32_t *) d_bufs["dec_cache_location"].vir;
        cl[0] = t / 256; cl[1] = t % 256; d_bufs["dec_cache_location"].flush(0, 8);
        int32_t cbb = std::max(t / 4 - 1, 0);
        *(int32_t *) d_bufs["dec_cos_block_base"].vir = cbb; d_bufs["dec_cos_block_base"].flush(0, 4);
        uint16_t * qc = (uint16_t *) d_bufs["dec_q_cos"].vir;
        uint16_t * qs = (uint16_t *) d_bufs["dec_q_sin"].vir;
        for (int j = 0; j < 32; ++j) {
            qc[j] = fp32_to_bf16(rope_cos[t * 32 + j]);
            qs[j] = fp32_to_bf16(rope_sin[t * 32 + j]);
        }
        d_bufs["dec_q_cos"].flush(0, 64); d_bufs["dec_q_sin"].flush(0, 64);
        uint16_t * ic = (uint16_t *) d_bufs["dec_index_cos"].vir;
        uint16_t * is = (uint16_t *) d_bufs["dec_index_sin"].vir;
        for (int r = 0; r < 4; ++r) {
            int p = 4 * (cbb + r);
            for (int j = 0; j < 32; ++j) {
                ic[r * 32 + j] = fp32_to_bf16(rope_cos[p * 32 + j]);
                is[r * 32 + j] = fp32_to_bf16(rope_sin[p * 32 + j]);
            }
        }
        d_bufs["dec_index_cos"].flush(0, 256); d_bufs["dec_index_sin"].flush(0, 256);

        double t_l = k_dec.run_ms();
        double t_h = k_head.run_ms();
        if (t >= 3) dec_ms_list.push_back(t_l + t_h);

        d_bufs["head_mixed"].invalidate(0, 4096);
        const uint16_t * hm = (const uint16_t *) d_bufs["head_mixed"].vir;
        for (int j = 0; j < 2048; ++j) ref_mixed[t][j] = bf16_to_fp32(hm[j]);

        d_bufs["head_logits"].invalidate(0, 248320 * 4);
        const float * lg = (const float *) d_bufs["head_logits"].vir;
        int best = 0; float bv = lg[0];
        for (int v = 1; v < 248320; ++v) if (lg[v] > bv) { bv = lg[v]; best = v; }
        ref_ids[t] = best;
        ref_vals[t] = bv;
    }
    std::sort(dec_ms_list.begin(), dec_ms_list.end());
    printf("Baseline dec_loop40 + dec_head median: %.3f ms/tok\n", dec_ms_list[dec_ms_list.size() / 2]);

    // Now run Verify8 Round 1 (c0=0, nprev=0, tokens 0..7)
    reset_states();
    bind_v8(0);
    setup_v8_step(0, 0, 8, tok_bf16.data(), ple_bf16.data());
    double ms_r1 = k_v8.run_ms();
    d_bufs["v8_argmax_ids"].invalidate(0, 32);
    d_bufs["v8_argmax_vals"].invalidate(0, 32);
    d_bufs["v8_h_final"].invalidate(0, 8 * 2048 * 2);
    d_bufs["v8_ple_norm"].invalidate(0, 8 * 8192 * 2);
    d_bufs["v8_qsa_tail_rows"].invalidate(0, 8 * 10 * 4 * 128 * 2);

    printf("\nRound 1 (c0=0, nprev=0, T=8, %.3f ms):\n", ms_r1);
    int r1_exact = 0;
    double r1_min_cos = 1.0;
    for (int r = 0; r < 8; ++r) {
        std::vector<float> h(2048);
        const uint16_t * hp = (const uint16_t *) d_bufs["v8_h_final"].vir + r * 2048;
        for (int j = 0; j < 2048; ++j) h[j] = bf16_to_fp32(hp[j]);
        double ma = 0;
        double cs = cosine_f32(h.data(), ref_mixed[r].data(), 2048, &ma);
        r1_min_cos = std::min(r1_min_cos, cs);
        int32_t vid = ((int32_t *) d_bufs["v8_argmax_ids"].vir)[r];
        float vval = ((float *) d_bufs["v8_argmax_vals"].vir)[r];
        bool ok = (vid == ref_ids[r]);
        if (ok) ++r1_exact;
        printf("  row %d: h_final_cos=%.6f max_abs=%.4f | argmax v8=%d (%.3f) vs ref=%d (%.3f) %s\n",
               r, cs, ma, vid, vval, ref_ids[r], ref_vals[r], ok ? "MATCH" : "diff");
    }
    printf("Round 1 SUMMARY: h_final min_cos=%.6f, argmax exact=%d/8\n", r1_min_cos, r1_exact);
    printf("ref_mixed[0][:8]:");
    for (int j = 0; j < 8; ++j) printf(" %.4f", ref_mixed[0][j]);
    printf("\nv8_h_fin[0][:8]: ");
    for (int j = 0; j < 8; ++j) printf(" %.4f", bf16_to_fp32(((const uint16_t *) d_bufs["v8_h_final"].vir)[j]));
    printf("\n");
    {
        FILE * f1 = fopen("/tmp/ref_mixed8.bin", "wb");
        for (int r = 0; r < 8; ++r) fwrite(ref_mixed[r].data(), 4, 2048, f1);
        fclose(f1);
        std::vector<float> vh(8 * 2048);
        for (int j = 0; j < 8 * 2048; ++j) vh[j] = bf16_to_fp32(((const uint16_t *) d_bufs["v8_h_final"].vir)[j]);
        FILE * f2 = fopen("/tmp/v8_hfin8.bin", "wb"); fwrite(vh.data(), 4, 8 * 2048, f2); fclose(f2);
    }


    // Commit accept = 5 tokens (rows 0..4 accepted, rows 5..7 rolled back!)
    // 1. Shift ple_state by 5 rows: old[5..8] -> new[0..3], ple_norm_out[0..4] -> new[4..8]
    {
        uint16_t * ps = (uint16_t *) ple_state.vir;
        const uint16_t * pn = (const uint16_t *) d_bufs["v8_ple_norm"].vir;
        memmove(ps, ps + 5 * 8192, 4 * 8192 * 2);
        memcpy(ps + 4 * 8192, pn, 5 * 8192 * 2);
        ple_state.flush(0, SZ_PLE_STATE);
    }
    // 2. Commit qsa_raw_tail at row 4 (accept_row = 4 -> page = 5 / 256 = 0)
    {
        constexpr size_t TAIL_ROW_B = 10 * 4 * 128 * 2;
        memcpy(qsa_raw_tail.vir, (uint8_t *) d_bufs["v8_qsa_tail_rows"].vir + 4 * TAIL_ROW_B, TAIL_ROW_B);
        qsa_raw_tail.flush(0, TAIL_ROW_B);
    }
    // 3. gdn_state & gdn_conv stay UNTOUCHED! Swap delta slot: prev=slot0, out=slot1, nprev=5!
    bind_v8(1);
    setup_v8_step(5, 5, 8, tok_bf16.data() + 5 * 2048, ple_bf16.data() + 5 * 2048);
    double ms_r2 = k_v8.run_ms();
    d_bufs["v8_argmax_ids"].invalidate(0, 32);
    d_bufs["v8_argmax_vals"].invalidate(0, 32);
    d_bufs["v8_h_final"].invalidate(0, 8 * 2048 * 2);

    printf("\nRound 2 (c0=5, nprev=5 partial-accept rollback!, T=8, %.3f ms):\n", ms_r2);
    int r2_exact = 0;
    double r2_min_cos = 1.0;
    for (int r = 0; r < 8; ++r) {
        std::vector<float> h(2048);
        const uint16_t * hp = (const uint16_t *) d_bufs["v8_h_final"].vir + r * 2048;
        for (int j = 0; j < 2048; ++j) h[j] = bf16_to_fp32(hp[j]);
        double ma = 0;
        double cs = cosine_f32(h.data(), ref_mixed[5 + r].data(), 2048, &ma);
        r2_min_cos = std::min(r2_min_cos, cs);
        int32_t vid = ((int32_t *) d_bufs["v8_argmax_ids"].vir)[r];
        float vval = ((float *) d_bufs["v8_argmax_vals"].vir)[r];
        bool ok = (vid == ref_ids[5 + r]);
        if (ok) ++r2_exact;
        printf("  row %d (pos %2d): h_final_cos=%.6f max_abs=%.4f | argmax v8=%d (%.3f) vs ref=%d (%.3f) %s\n",
               r, 5 + r, cs, ma, vid, vval, ref_ids[5 + r], ref_vals[5 + r], ok ? "MATCH" : "diff");
    }
    printf("Round 2 SUMMARY: h_final min_cos=%.6f, argmax exact=%d/8\n", r2_min_cos, r2_exact);

    // =========================================================================
    // TEST 4: Real-weight 40L latency sweep across ctx & verify_rows
    // =========================================================================
    printf("\n=== TEST 4: 40L Verify8 Latency Sweep (real weights) ===\n");
    // Fill realistic non-zero index keys for sparse >2048 testing
    {
        uint16_t * ik = (uint16_t *) qsa_index_cache.vir;
        for (size_t i = 0; i < 36ULL * 10 * 64 * 128; ++i) ik[i] = fp32_to_bf16(next_f());
        qsa_index_cache.flush(0, 36ULL * 10 * 64 * 128 * 2);
    }
    struct BenchCase { int c0; int vr; const char * label; };
    std::vector<BenchCase> cases = {
        {8,    8, "ctx=8    vr=8 (dense)"},
        {8,    6, "ctx=8    vr=6 (dense)"},
        {8,    5, "ctx=8    vr=5 (dense)"},
        {512,  8, "ctx=512  vr=8 (dense)"},
        {2040, 8, "ctx=2040 vr=8 (dense max)"},
        {4088, 8, "ctx=4088 vr=8 (sparse 4K)"},
        {8184, 8, "ctx=8184 vr=8 (sparse 8K)"},
    };
    bind_v8(0);
    for (auto & bc : cases) {
        setup_v8_step(bc.c0, 5, bc.vr, tok_bf16.data(), ple_bf16.data());
        for (int w = 0; w < 2; ++w) k_v8.run_ms();
        std::vector<double> ts;
        for (int rep = 0; rep < 7; ++rep) ts.push_back(k_v8.run_ms());
        std::sort(ts.begin(), ts.end());
        printf("  %-26s : median = %6.3f ms (min=%.3f max=%.3f)\n",
               bc.label, ts[ts.size() / 2], ts.front(), ts.back());
    }

    AX_ENGINE_Deinit();
    AX_SYS_Deinit();
    return 0;
}
