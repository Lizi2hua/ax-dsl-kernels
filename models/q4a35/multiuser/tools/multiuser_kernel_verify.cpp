// End-to-end AX8860P real-weight numerical parity & latency verifier for all 4 Qwen4 multi-user kernels:
//   1) dec_loop40_batch8_v248320.axmodel      vs single-slot qwen4_verify8_fused (T=1)
//   2) qwen4_dflash2_draft_4x8_v248320.axmodel vs single-slot qwen4_dflash2_draft_fused
//   3) qwen4_verify_4x8_fused_v248320.axmodel  vs single-slot qwen4_verify8_fused (Round 1 + Round 2 rollback!)
//   4) qwen4_lm_head32_v248320.axmodel         vs single-slot qwen4_lm_head8
//
// Usage: multiuser_kernel_verify [q4_kernel_dir] [mu_kernel_dir] [mode: all|batch8|draft4x8|verify4x8]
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
            phy = 0; vir = nullptr; size = 0; owned = false;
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
    memcpy(&b.nSize, &nbytes, sizeof(nbytes));
    return b;
}

static AX_ENGINE_IO_BUFFER_T make_io(const CmmBuf & c, uint64_t nbytes = 0) {
    return make_io(c.phy, c.vir, nbytes ? nbytes : c.size);
}

static AX_ENGINE_IO_BUFFER_T make_io_off(const CmmBuf & c, uint64_t off, uint64_t nbytes) {
    return make_io(c.phy + off, (uint8_t *) c.vir + off, nbytes);
}

static AX_ENGINE_IO_BUFFER_T make_io(const BankView & v) {
    return make_io(v.phy, v.vir, v.bytes);
}

static uint16_t fp32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t) ((u + rounding) >> 16);
}

static float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f; memcpy(&f, &u, 4);
    return f;
}

static double cosine_bf16(const uint16_t * a, const uint16_t * b, size_t n, double * max_abs_out = nullptr) {
    double dot = 0, na = 0, nb = 0, ma = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = bf16_to_fp32(a[i]), y = bf16_to_fp32(b[i]);
        dot += x * y; na += x * x; nb += y * y;
        ma = std::max(ma, std::abs(x - y));
    }
    if (max_abs_out) *max_abs_out = ma;
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

static double cosine_f32(const float * a, const float * b, size_t n, double * max_abs_out = nullptr) {
    double dot = 0, na = 0, nb = 0, ma = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
        ma = std::max(ma, std::abs(x - y));
    }
    if (max_abs_out) *max_abs_out = ma;
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

static void parallel_pread(const std::string & path, void * dst, uint64_t bytes, int nthreads = 4) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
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
                if (got <= 0) { fprintf(stderr, "pread failed\n"); exit(1); }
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
    std::string label;

    void load(const std::string & path) {
        label = path;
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
        if (r != 0) { fprintf(stderr, "AX_ENGINE_RunSync(%s) FAILED: 0x%x\n", label.c_str(), r); exit(1); }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    ~LoadedKernel() { if (handle) AX_ENGINE_DestroyHandle(handle); }
};

static std::string canonical_bank_name(const std::string & name) {
    static const std::map<std::string, std::string> aliases = {
        {"ple_key_s", "ple_key_scale"}, {"ple_value_s", "ple_value_scale"},
        {"hc_attn_down_s", "hc_attn_down_scale"}, {"hc_attn_up_s", "hc_attn_up_scale"},
        {"hc_ffn_down_s", "hc_ffn_down_scale"}, {"hc_ffn_up_s", "hc_ffn_up_scale"},
        {"final_hc_down_s", "final_hc_down_scale"}, {"final_hc_up_s", "final_hc_up_scale"},
        {"gdn_w_q_s", "gdn_w_q_scale"}, {"gdn_w_q_s2", "gdn_w_q_scale2"},
        {"gdn_w_k_s", "gdn_w_k_scale"}, {"gdn_w_k_s2", "gdn_w_k_scale2"},
        {"gdn_w_v_s", "gdn_w_v_scale"}, {"gdn_w_v_s2", "gdn_w_v_scale2"},
        {"gdn_w_z_s", "gdn_w_z_scale"}, {"gdn_w_z_s2", "gdn_w_z_scale2"},
        {"gdn_w_o_s", "gdn_w_o_scale"}, {"gdn_w_o_s2", "gdn_w_o_scale2"},
        {"qsa_w_q_s", "qsa_w_q_scale"}, {"qsa_w_k_s", "qsa_w_k_scale"},
        {"qsa_w_v_s", "qsa_w_v_scale"}, {"qsa_w_o_s", "qsa_w_o_scale"},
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

static void fill_det_bf16(uint16_t * dst, size_t n, uint32_t seed, float scale = 0.05f) {
    uint64_t st = (uint64_t) seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = 0; i < n; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        int32_t v = (int32_t) ((st >> 33) & 0xFFFF) - 32768;
        dst[i] = fp32_to_bf16((float) v / 32768.0f * scale);
    }
}

static void fill_rope32_bf16(uint16_t * cos_dst, uint16_t * sin_dst, int pos, double theta = 10000000.0) {
    for (int j = 0; j < 32; ++j) {
        double inv = 1.0 / std::pow(theta, (2.0 * j) / 64.0);
        double ang = (double) pos * inv;
        cos_dst[j] = fp32_to_bf16((float) std::cos(ang));
        sin_dst[j] = fp32_to_bf16((float) std::sin(ang));
    }
}

static void fill_rope128_bf16(uint16_t * cos_dst, uint16_t * sin_dst, int pos, double theta = 10000000.0) {
    for (int j = 0; j < 64; ++j) {
        double inv = 1.0 / std::pow(theta, (2.0 * j) / 128.0);
        double ang = (double) pos * inv;
        uint16_t c = fp32_to_bf16((float) std::cos(ang));
        uint16_t s = fp32_to_bf16((float) std::sin(ang));
        cos_dst[j] = c; cos_dst[j + 64] = c;
        sin_dst[j] = s; sin_dst[j + 64] = s;
    }
}

static void bind_by_name(
    LoadedKernel & k,
    const std::map<std::string, BankView> & banks,
    const std::map<std::string, AX_ENGINE_IO_BUFFER_T> & dyn_in,
    const std::map<std::string, AX_ENGINE_IO_BUFFER_T> & dyn_out
) {
    for (AX_U32 i = 0; i < k.info->nInputSize; ++i) {
        std::string n = k.info->pInputs[i].pName;
        std::string cn = canonical_bank_name(n);
        if (dyn_in.count(n)) {
            k.in_bufs[i] = dyn_in.at(n);
        } else if (banks.count(n)) {
            k.in_bufs[i] = make_io(banks.at(n));
        } else if (banks.count(cn)) {
            k.in_bufs[i] = make_io(banks.at(cn));
        } else {
            fprintf(stderr, "UNBOUND INPUT in %s: %s (canon=%s)\n", k.label.c_str(), n.c_str(), cn.c_str());
            exit(1);
        }
    }
    for (AX_U32 i = 0; i < k.info->nOutputSize; ++i) {
        std::string n = k.info->pOutputs[i].pName;
        if (dyn_out.count(n)) {
            k.out_bufs[i] = dyn_out.at(n);
        } else {
            fprintf(stderr, "UNBOUND OUTPUT in %s: %s\n", k.label.c_str(), n.c_str());
            exit(1);
        }
    }
}

int main(int argc, char ** argv) {
    std::string q4_dir = "/mnt/tangqi/Qwen4-35B-A3B-AX8860-llama.cpp/kernels";
    std::string mu_dir = "/tmp/kernels-mu";
    std::string mode = "all";
    if (argc > 1) q4_dir = argv[1];
    if (argc > 2) mu_dir = argv[2];
    if (argc > 3) mode = argv[3];

    if (AX_SYS_Init() != 0) { fprintf(stderr, "AX_SYS_Init failed\n"); return 1; }
    AX_ENGINE_NPU_ATTR_T attr{};
    attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
    if (AX_ENGINE_Init(&attr) != 0) { fprintf(stderr, "AX_ENGINE_Init failed\n"); return 1; }

    auto t0 = std::chrono::steady_clock::now();
    json q4j, dfj;
    { std::ifstream f(q4_dir + "/qwen4exp-banks.json"); q4j = json::parse(f); }
    { std::ifstream f(q4_dir + "/dflash2-banks.json"); dfj = json::parse(f); }

    std::map<std::string, CmmBuf> file_cmm;
    std::map<std::string, BankView> banks;
    const bool need_q4 = (mode == "all" || mode == "batch8" || mode == "verify4x8" || mode == "verify8x4");
    if (need_q4) {
        for (auto & fi : q4j["files"]) {
            std::string fname = fi["file"];
            uint64_t fbytes = fi["bytes"];
            printf("Loading %s (%.2f GiB)...\n", fname.c_str(), fbytes / 1073741824.0);
            auto & buf = file_cmm[fname];
            buf.alloc(fbytes, fname.c_str(), false);
            parallel_pread(q4_dir + "/" + fname, buf.vir, fbytes, 4);
            buf.flush(0, fbytes);
        }
        for (auto & [name, meta] : q4j["banks"].items()) {
            auto & c = file_cmm.at(meta["file"]);
            uint64_t off = meta["off"], bytes = meta["bytes"];
            banks[name] = { c.phy + off, (uint8_t *) c.vir + off, bytes };
        }
    }
    {
        std::string df_fname = "dflash2-npu-banks.bin";
        std::ifstream fs(q4_dir + "/" + df_fname, std::ios::binary | std::ios::ate);
        uint64_t fbytes = (uint64_t) fs.tellg();
        printf("Loading %s (%.1f MiB)...\n", df_fname.c_str(), fbytes / 1048576.0);
        auto & buf = file_cmm[df_fname];
        buf.alloc(fbytes, df_fname.c_str(), false);
        parallel_pread(q4_dir + "/" + df_fname, buf.vir, fbytes, 4);
        buf.flush(0, fbytes);
        for (auto & [name, meta] : dfj["npu_banks"].items()) {
            uint64_t off = meta["off"], bytes = meta["bytes"];
            banks[name] = { buf.phy + off, (uint8_t *) buf.vir + off, bytes };
        }
    }
    printf("Weights loaded in %.2fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    bool all_pass = true;

    // -------------------------------------------------------------------------
    // TEST 1: qwen4_dflash2_draft_4x8 vs qwen4_dflash2_draft_fused
    // -------------------------------------------------------------------------
    if (mode == "all" || mode == "draft4x8") {
        printf("\n=== TEST 1: qwen4_dflash2_draft_4x8 vs single-slot draft_fused ===\n");
        LoadedKernel k_d1, k_d4;
        k_d1.load(q4_dir + "/qwen4_dflash2_draft_fused_v248320.axmodel");
        k_d4.load(mu_dir + "/qwen4_dflash2_draft_4x8_v248320.axmodel");

        constexpr uint64_t SZ_DKV = 5ULL * 2 * 2052 * 128 * 2;
        CmmBuf kv_k_pool, kv_v_pool, kv_k_ref, kv_v_ref;
        kv_k_pool.alloc(8 * SZ_DKV, "df2_kv_k_pool");
        kv_v_pool.alloc(8 * SZ_DKV, "df2_kv_v_pool");
        kv_k_ref.alloc(SZ_DKV, "df2_kv_k_ref");
        kv_v_ref.alloc(SZ_DKV, "df2_kv_v_ref");

        // Prepare 4 distinct slots [0, 2, 5, 7] with distinct kv_tiles_active [0, 1, 2, 4]
        const int sids[4] = {0, 2, 5, 7};
        const int ktiles[4] = {0, 1, 2, 4};
        const int anchors[4] = {8, 300, 560, 1100};

        // Pre-populate historical KV in pool for each slot
        for (int s = 0; s < 4; ++s) {
            fill_det_bf16((uint16_t *) ((uint8_t *) kv_k_pool.vir + sids[s] * SZ_DKV), SZ_DKV / 2, 1000 + s * 17, 0.08f);
            fill_det_bf16((uint16_t *) ((uint8_t *) kv_v_pool.vir + sids[s] * SZ_DKV), SZ_DKV / 2, 2000 + s * 19, 0.08f);
        }
        kv_k_pool.flush(0, kv_k_pool.size);
        kv_v_pool.flush(0, kv_v_pool.size);

        // Allocate 4x8 IO buffers
        CmmBuf b_as, b_sids, b_noise, b_ctx, b_cslots, b_cpos, b_ccos, b_csin, b_ncos, b_nsin, b_kvpos, b_npos, b_kvt;
        CmmBuf b_t16v, b_t16i, b_selh, b_h7;
        b_as.alloc(4, "as"); b_sids.alloc(16, "sids");
        b_noise.alloc(4 * 8 * 2048 * 2, "noise"); b_ctx.alloc(4 * 8 * 2048 * 2, "ctx");
        b_cslots.alloc(4 * 8 * 4, "cslots"); b_cpos.alloc(4 * 8 * 4, "cpos");
        b_ccos.alloc(4 * 8 * 128 * 2, "ccos"); b_csin.alloc(4 * 8 * 128 * 2, "csin");
        b_ncos.alloc(4 * 8 * 128 * 2, "ncos"); b_nsin.alloc(4 * 8 * 128 * 2, "nsin");
        b_kvpos.alloc(4 * 2048 * 4, "kvpos"); b_npos.alloc(4 * 8 * 4, "npos"); b_kvt.alloc(16, "kvt");
        b_t16v.alloc(4 * 7 * 16 * 4, "t16v"); b_t16i.alloc(4 * 7 * 16 * 4, "t16i");
        b_selh.alloc(4 * 7 * 256 * 4, "selh"); b_h7.alloc(4 * 7 * 2048 * 2, "h7");

        *(int32_t *) b_as.vir = 4;
        for (int s = 0; s < 4; ++s) {
            ((int32_t *) b_sids.vir)[s] = sids[s];
            ((int32_t *) b_kvt.vir)[s] = ktiles[s];
            fill_det_bf16((uint16_t *) b_noise.vir + s * 8 * 2048, 8 * 2048, 300 + s * 31, 0.1f);
            fill_det_bf16((uint16_t *) b_ctx.vir + s * 8 * 2048, 8 * 2048, 400 + s * 37, 0.1f);
            for (int r = 0; r < 8; ++r) {
                int cp = (r < 5) ? (anchors[s] - 5 + r) : -1;
                ((int32_t *) b_cpos.vir)[s * 8 + r] = cp;
                ((int32_t *) b_cslots.vir)[s * 8 + r] = (cp >= 0) ? (cp % 2048) : 2048;
                fill_rope128_bf16((uint16_t *) b_ccos.vir + (s * 8 + r) * 128, (uint16_t *) b_csin.vir + (s * 8 + r) * 128, std::max(0, cp));
                int np = anchors[s] + r;
                ((int32_t *) b_npos.vir)[s * 8 + r] = np;
                fill_rope128_bf16((uint16_t *) b_ncos.vir + (s * 8 + r) * 128, (uint16_t *) b_nsin.vir + (s * 8 + r) * 128, np);
            }
            int32_t * kp = (int32_t *) b_kvpos.vir + s * 2048;
            for (int j = 0; j < 2048; ++j) kp[j] = (j < anchors[s] - 5) ? j : -1;
        }
        for (CmmBuf * b : {&b_as, &b_sids, &b_noise, &b_ctx, &b_cslots, &b_cpos, &b_ccos, &b_csin, &b_ncos, &b_nsin, &b_kvpos, &b_npos, &b_kvt})
            b->flush(0, b->size);

        bind_by_name(k_d4, banks, {
            {"active_slots", make_io(b_as, 4)}, {"slot_ids", make_io(b_sids, 16)},
            {"noise_embd", make_io(b_noise, 4 * 8 * 2048 * 2)}, {"ctx_raw", make_io(b_ctx, 4 * 8 * 2048 * 2)},
            {"ctx_slots", make_io(b_cslots, 4 * 8 * 4)}, {"ctx_pos", make_io(b_cpos, 4 * 8 * 4)},
            {"ctx_cos", make_io(b_ccos, 4 * 8 * 128 * 2)}, {"ctx_sin", make_io(b_csin, 4 * 8 * 128 * 2)},
            {"noise_cos", make_io(b_ncos, 4 * 8 * 128 * 2)}, {"noise_sin", make_io(b_nsin, 4 * 8 * 128 * 2)},
            {"kv_pos", make_io(b_kvpos, 4 * 2048 * 4)}, {"noise_pos", make_io(b_npos, 4 * 8 * 4)},
            {"kv_tiles_active", make_io(b_kvt, 16)},
            {"draft_kv_k_pool", make_io(kv_k_pool, 8 * SZ_DKV)}, {"draft_kv_v_pool", make_io(kv_v_pool, 8 * SZ_DKV)},
        }, {
            {"top16_vals_out", make_io(b_t16v, 4 * 7 * 16 * 4)}, {"top16_ids_out", make_io(b_t16i, 4 * 7 * 16 * 4)},
            {"sel_hidden_out", make_io(b_selh, 4 * 7 * 256 * 4)}, {"h7_out", make_io(b_h7, 4 * 7 * 2048 * 2)},
        });

        // Save clean snapshot of pool BEFORE running 4x8 so ref can start from exact same KV
        std::vector<uint8_t> k_snap(8 * SZ_DKV), v_snap(8 * SZ_DKV);
        memcpy(k_snap.data(), kv_k_pool.vir, 8 * SZ_DKV);
        memcpy(v_snap.data(), kv_v_pool.vir, 8 * SZ_DKV);

        double ms4 = k_d4.run_ms();
        b_t16v.invalidate(0, b_t16v.size); b_t16i.invalidate(0, b_t16i.size);
        b_selh.invalidate(0, b_selh.size); b_h7.invalidate(0, b_h7.size);
        kv_k_pool.invalidate(0, kv_k_pool.size); kv_v_pool.invalidate(0, kv_v_pool.size);

        // Compare each slot against single-slot k_d1
        CmmBuf r_t16v, r_t16i, r_selh, r_h7;
        r_t16v.alloc(7 * 16 * 4, "rt16v"); r_t16i.alloc(7 * 16 * 4, "rt16i");
        r_selh.alloc(7 * 256 * 4, "rselh"); r_h7.alloc(7 * 2048 * 2, "rh7");
        double ms1_sum = 0;
        for (int s = 0; s < 4; ++s) {
            memcpy(kv_k_ref.vir, k_snap.data() + sids[s] * SZ_DKV, SZ_DKV);
            memcpy(kv_v_ref.vir, v_snap.data() + sids[s] * SZ_DKV, SZ_DKV);
            kv_k_ref.flush(0, SZ_DKV); kv_v_ref.flush(0, SZ_DKV);
            bind_by_name(k_d1, banks, {
                {"noise_embd", make_io_off(b_noise, s * 8 * 2048 * 2, 8 * 2048 * 2)},
                {"ctx_raw", make_io_off(b_ctx, s * 8 * 2048 * 2, 8 * 2048 * 2)},
                {"ctx_slots", make_io_off(b_cslots, s * 8 * 4, 8 * 4)},
                {"ctx_pos", make_io_off(b_cpos, s * 8 * 4, 8 * 4)},
                {"ctx_cos", make_io_off(b_ccos, s * 8 * 128 * 2, 8 * 128 * 2)},
                {"ctx_sin", make_io_off(b_csin, s * 8 * 128 * 2, 8 * 128 * 2)},
                {"noise_cos", make_io_off(b_ncos, s * 8 * 128 * 2, 8 * 128 * 2)},
                {"noise_sin", make_io_off(b_nsin, s * 8 * 128 * 2, 8 * 128 * 2)},
                {"kv_pos", make_io_off(b_kvpos, s * 2048 * 4, 2048 * 4)},
                {"noise_pos", make_io_off(b_npos, s * 8 * 4, 8 * 4)},
                {"kv_tiles_active", make_io_off(b_kvt, s * 4, 4)},
                {"draft_kv_k", make_io(kv_k_ref, SZ_DKV)}, {"draft_kv_v", make_io(kv_v_ref, SZ_DKV)},
            }, {
                {"top16_vals_out", make_io(r_t16v, 7 * 16 * 4)}, {"top16_ids_out", make_io(r_t16i, 7 * 16 * 4)},
                {"sel_hidden_out", make_io(r_selh, 7 * 256 * 4)}, {"h7_out", make_io(r_h7, 7 * 2048 * 2)},
            });
            ms1_sum += k_d1.run_ms();
            r_t16v.invalidate(0, r_t16v.size); r_t16i.invalidate(0, r_t16i.size);
            r_selh.invalidate(0, r_selh.size); r_h7.invalidate(0, r_h7.size);
            kv_k_ref.invalidate(0, SZ_DKV); kv_v_ref.invalidate(0, SZ_DKV);

            double h7_ma = 0, sh_ma = 0;
            double h7_cos = cosine_bf16((uint16_t *) b_h7.vir + s * 7 * 2048, (uint16_t *) r_h7.vir, 7 * 2048, &h7_ma);
            double sh_cos = cosine_f32((float *) b_selh.vir + s * 7 * 256, (float *) r_selh.vir, 7 * 256, &sh_ma);
            int top1_eq = 0, top16_eq = 0;
            const int32_t * id4 = (const int32_t *) b_t16i.vir + s * 7 * 16;
            const int32_t * id1 = (const int32_t *) r_t16i.vir;
            for (int r = 0; r < 7; ++r) {
                if (id4[r * 16] == id1[r * 16]) top1_eq++;
                for (int k = 0; k < 16; ++k) if (id4[r * 16 + k] == id1[r * 16 + k]) top16_eq++;
            }
            // Check scattered KV bit-for-bit on valid slots!
            // Compare valid ring slots [0..2047] across all 5*2 planes (skipping dummy sink slots 2048..2051!)
            double kv_dot = 0, kv_na = 0, kv_nb = 0;
            const uint16_t * pk8 = (const uint16_t *) ((uint8_t *) kv_k_pool.vir + sids[s] * SZ_DKV);
            const uint16_t * pk1 = (const uint16_t *) kv_k_ref.vir;
            for (int pl = 0; pl < 10; ++pl) {
                for (int r = 0; r < 2048; ++r) {
                    const uint16_t * a = pk8 + ((size_t) pl * 2052 + r) * 128;
                    const uint16_t * b = pk1 + ((size_t) pl * 2052 + r) * 128;
                    for (int d = 0; d < 128; ++d) {
                        double xa = bf16_to_fp32(a[d]), xb = bf16_to_fp32(b[d]);
                        kv_dot += xa * xb; kv_na += xa * xa; kv_nb += xb * xb;
                    }
                }
            }
            double kv_cos = kv_dot / (std::sqrt(kv_na * kv_nb) + 1e-12);
            bool ok = (h7_cos >= 0.9998 && sh_cos >= 0.9998 && kv_cos >= 0.99999 && top1_eq == 7);
            if (!ok) all_pass = false;
            printf("  slot[%d](sid=%d,kvt=%d): h7_cos=%.6f(ma=%.4f) sel_cos=%.6f kv_cos=%.6f top1=%d/7 top16=%d/112 %s\n",
                   s, sids[s], ktiles[s], h7_cos, h7_ma, sh_cos, kv_cos, top1_eq, top16_eq, ok ? "PASS" : "FAIL");
        }
        // Latency sweep S = 1, 2, 3, 4
        for (int S : {1, 2, 3, 4}) {
            *(int32_t *) b_as.vir = S;
            b_as.flush(0, 4);
            k_d4.run_ms();
            double sum = 0;
            for (int it = 0; it < 10; ++it) sum += k_d4.run_ms();
            printf("  LATENCY draft_4x8 S=%d: %.2f ms (%.2f ms/slot) [vs 4x single-slot %.2f ms]\n",
                   S, sum / 10.0, sum / 10.0 / S, ms1_sum);
        }
    }

    // -------------------------------------------------------------------------
    // TEST 1B: qwen4_dflash2_draft_8x4 vs qwen4_dflash2_draft_fused (rows 0..3!)
    // -------------------------------------------------------------------------
    if (mode == "draft8x4") {
        printf("\n=== TEST 1B: qwen4_dflash2_draft_8x4 vs single-slot draft_fused (rows 0..2) ===\n");
        LoadedKernel k_d1, k_d8;
        k_d1.load(q4_dir + "/qwen4_dflash2_draft_fused_v248320.axmodel");
        k_d8.load(mu_dir + "/qwen4_dflash2_draft_8x4_v248320.axmodel");

        constexpr uint64_t SZ_DKV = 5ULL * 2 * 2052 * 128 * 2;
        CmmBuf kv_k_pool, kv_v_pool, kv_k_ref, kv_v_ref;
        kv_k_pool.alloc(8 * SZ_DKV, "df2_kv_k_pool");
        kv_v_pool.alloc(8 * SZ_DKV, "df2_kv_v_pool");
        kv_k_ref.alloc(SZ_DKV, "df2_kv_k_ref");
        kv_v_ref.alloc(SZ_DKV, "df2_kv_v_ref");

        const int sids[8]    = {0, 1, 2, 3, 4, 5, 6, 7};
        const int ktiles[8]  = {0, 1, 2, 3, 4, 5, 1, 2};
        const int anchors[8] = {8, 300, 560, 820, 1100, 1380, 290, 610};

        for (int s = 0; s < 8; ++s) {
            fill_det_bf16((uint16_t *) ((uint8_t *) kv_k_pool.vir + sids[s] * SZ_DKV), SZ_DKV / 2, 1000 + s * 17, 0.08f);
            fill_det_bf16((uint16_t *) ((uint8_t *) kv_v_pool.vir + sids[s] * SZ_DKV), SZ_DKV / 2, 2000 + s * 19, 0.08f);
        }
        kv_k_pool.flush(0, kv_k_pool.size);
        kv_v_pool.flush(0, kv_v_pool.size);

        CmmBuf b_as, b_sids, b_noise, b_ctx, b_cslots, b_cpos, b_ccos, b_csin, b_ncos, b_nsin, b_kvpos, b_npos, b_kvt;
        CmmBuf b_t16v, b_t16i, b_selh, b_h3;
        b_as.alloc(4, "as"); b_sids.alloc(8 * 4, "sids");
        b_noise.alloc(8 * 4 * 2048 * 2, "noise"); b_ctx.alloc(8 * 4 * 2048 * 2, "ctx");
        b_cslots.alloc(8 * 4 * 4, "cslots"); b_cpos.alloc(8 * 4 * 4, "cpos");
        b_ccos.alloc(8 * 4 * 128 * 2, "ccos"); b_csin.alloc(8 * 4 * 128 * 2, "csin");
        b_ncos.alloc(8 * 4 * 128 * 2, "ncos"); b_nsin.alloc(8 * 4 * 128 * 2, "nsin");
        b_kvpos.alloc(8 * 2048 * 4, "kvpos"); b_npos.alloc(8 * 4 * 4, "npos"); b_kvt.alloc(8 * 4, "kvt");
        b_t16v.alloc(8 * 3 * 16 * 4, "t16v"); b_t16i.alloc(8 * 3 * 16 * 4, "t16i");
        b_selh.alloc(8 * 3 * 256 * 4, "selh"); b_h3.alloc(8 * 3 * 2048 * 2, "h3");

        *(int32_t *) b_as.vir = 8;
        for (int s = 0; s < 8; ++s) {
            ((int32_t *) b_sids.vir)[s] = sids[s];
            ((int32_t *) b_kvt.vir)[s]  = ktiles[s];
            fill_det_bf16((uint16_t *) b_noise.vir + s * 4 * 2048, 4 * 2048, 300 + s * 31, 0.1f);
            fill_det_bf16((uint16_t *) b_ctx.vir + s * 4 * 2048, 4 * 2048, 400 + s * 37, 0.1f);
            const int n_ctx_s = (s % 4) + 1; // 1..4 valid ctx tokens
            for (int r = 0; r < 4; ++r) {
                int cp = (r < n_ctx_s) ? (anchors[s] - n_ctx_s + r) : -1;
                ((int32_t *) b_cpos.vir)[s * 4 + r]   = cp;
                ((int32_t *) b_cslots.vir)[s * 4 + r] = (cp >= 0) ? (cp % 2048) : 2048;
                fill_rope128_bf16((uint16_t *) b_ccos.vir + (s * 4 + r) * 128, (uint16_t *) b_csin.vir + (s * 4 + r) * 128, std::max(0, cp));
                int np = anchors[s] + r;
                ((int32_t *) b_npos.vir)[s * 4 + r] = np;
                fill_rope128_bf16((uint16_t *) b_ncos.vir + (s * 4 + r) * 128, (uint16_t *) b_nsin.vir + (s * 4 + r) * 128, np);
            }
            int32_t * kp = (int32_t *) b_kvpos.vir + s * 2048;
            for (int j = 0; j < 2048; ++j) kp[j] = (j < anchors[s] - n_ctx_s) ? j : -1;
        }
        for (CmmBuf * b : {&b_as, &b_sids, &b_noise, &b_ctx, &b_cslots, &b_cpos, &b_ccos, &b_csin, &b_ncos, &b_nsin, &b_kvpos, &b_npos, &b_kvt})
            b->flush(0, b->size);

        bind_by_name(k_d8, banks, {
            {"active_slots", make_io(b_as, 4)}, {"slot_ids", make_io(b_sids, 8 * 4)},
            {"noise_embd", make_io(b_noise, 8 * 4 * 2048 * 2)}, {"ctx_raw", make_io(b_ctx, 8 * 4 * 2048 * 2)},
            {"ctx_slots", make_io(b_cslots, 8 * 4 * 4)}, {"ctx_pos", make_io(b_cpos, 8 * 4 * 4)},
            {"ctx_cos", make_io(b_ccos, 8 * 4 * 128 * 2)}, {"ctx_sin", make_io(b_csin, 8 * 4 * 128 * 2)},
            {"noise_cos", make_io(b_ncos, 8 * 4 * 128 * 2)}, {"noise_sin", make_io(b_nsin, 8 * 4 * 128 * 2)},
            {"kv_pos", make_io(b_kvpos, 8 * 2048 * 4)}, {"noise_pos", make_io(b_npos, 8 * 4 * 4)},
            {"kv_tiles_active", make_io(b_kvt, 8 * 4)},
            {"draft_kv_k_pool", make_io(kv_k_pool, 8 * SZ_DKV)}, {"draft_kv_v_pool", make_io(kv_v_pool, 8 * SZ_DKV)},
        }, {
            {"top16_vals_out", make_io(b_t16v, 8 * 3 * 16 * 4)}, {"top16_ids_out", make_io(b_t16i, 8 * 3 * 16 * 4)},
            {"sel_hidden_out", make_io(b_selh, 8 * 3 * 256 * 4)}, {"h3_out", make_io(b_h3, 8 * 3 * 2048 * 2)},
        });

        std::vector<uint8_t> k_snap(8 * SZ_DKV), v_snap(8 * SZ_DKV);
        memcpy(k_snap.data(), kv_k_pool.vir, 8 * SZ_DKV);
        memcpy(v_snap.data(), kv_v_pool.vir, 8 * SZ_DKV);

        double ms8 = k_d8.run_ms();
        b_t16v.invalidate(0, b_t16v.size); b_t16i.invalidate(0, b_t16i.size);
        b_selh.invalidate(0, b_selh.size); b_h3.invalidate(0, b_h3.size);
        kv_k_pool.invalidate(0, kv_k_pool.size); kv_v_pool.invalidate(0, kv_v_pool.size);

        // Compare each slot's rows 0..2 against single-slot k_d1 (BLOCK=8 padded with -1 on rows 4..7!)
        CmmBuf r_noi, r_ctx, r_csl, r_cp, r_cc, r_cs, r_nc, r_ns, r_np;
        CmmBuf r_t16v, r_t16i, r_selh, r_h7;
        r_noi.alloc(8 * 2048 * 2, "rnoi"); r_ctx.alloc(8 * 2048 * 2, "rctx");
        r_csl.alloc(8 * 4, "rcsl"); r_cp.alloc(8 * 4, "rcp"); r_np.alloc(8 * 4, "rnp");
        r_cc.alloc(8 * 128 * 2, "rcc"); r_cs.alloc(8 * 128 * 2, "rcs");
        r_nc.alloc(8 * 128 * 2, "rnc"); r_ns.alloc(8 * 128 * 2, "rns");
        r_t16v.alloc(7 * 16 * 4, "rt16v"); r_t16i.alloc(7 * 16 * 4, "rt16i");
        r_selh.alloc(7 * 256 * 4, "rselh"); r_h7.alloc(7 * 2048 * 2, "rh7");
        double ms1_sum = 0;
        for (int s = 0; s < 8; ++s) {
            memcpy(kv_k_ref.vir, k_snap.data() + sids[s] * SZ_DKV, SZ_DKV);
            memcpy(kv_v_ref.vir, v_snap.data() + sids[s] * SZ_DKV, SZ_DKV);
            kv_k_ref.flush(0, SZ_DKV); kv_v_ref.flush(0, SZ_DKV);
            memset(r_noi.vir, 0, r_noi.size); memset(r_ctx.vir, 0, r_ctx.size);
            memcpy(r_noi.vir, (uint16_t *) b_noise.vir + s * 4 * 2048, 4 * 2048 * 2);
            memcpy(r_ctx.vir, (uint16_t *) b_ctx.vir + s * 4 * 2048, 4 * 2048 * 2);
            memcpy(r_cc.vir, (uint16_t *) b_ccos.vir + s * 4 * 128, 4 * 128 * 2);
            memcpy(r_cs.vir, (uint16_t *) b_csin.vir + s * 4 * 128, 4 * 128 * 2);
            memcpy(r_nc.vir, (uint16_t *) b_ncos.vir + s * 4 * 128, 4 * 128 * 2);
            memcpy(r_ns.vir, (uint16_t *) b_nsin.vir + s * 4 * 128, 4 * 128 * 2);
            for (int r = 0; r < 8; ++r) {
                ((int32_t *) r_csl.vir)[r] = (r < 4) ? ((int32_t *) b_cslots.vir)[s * 4 + r] : 2048;
                ((int32_t *) r_cp.vir)[r]  = (r < 4) ? ((int32_t *) b_cpos.vir)[s * 4 + r] : -1;
                ((int32_t *) r_np.vir)[r]  = anchors[s] + r;
            }
            for (CmmBuf * b : {&r_noi, &r_ctx, &r_csl, &r_cp, &r_cc, &r_cs, &r_nc, &r_ns, &r_np})
                b->flush(0, b->size);
            bind_by_name(k_d1, banks, {
                {"noise_embd", make_io(r_noi, 8 * 2048 * 2)}, {"ctx_raw", make_io(r_ctx, 8 * 2048 * 2)},
                {"ctx_slots", make_io(r_csl, 8 * 4)}, {"ctx_pos", make_io(r_cp, 8 * 4)},
                {"ctx_cos", make_io(r_cc, 8 * 128 * 2)}, {"ctx_sin", make_io(r_cs, 8 * 128 * 2)},
                {"noise_cos", make_io(r_nc, 8 * 128 * 2)}, {"noise_sin", make_io(r_ns, 8 * 128 * 2)},
                {"kv_pos", make_io_off(b_kvpos, s * 2048 * 4, 2048 * 4)},
                {"noise_pos", make_io(r_np, 8 * 4)},
                {"kv_tiles_active", make_io_off(b_kvt, s * 4, 4)},
                {"draft_kv_k", make_io(kv_k_ref, SZ_DKV)}, {"draft_kv_v", make_io(kv_v_ref, SZ_DKV)},
            }, {
                {"top16_vals_out", make_io(r_t16v, 7 * 16 * 4)}, {"top16_ids_out", make_io(r_t16i, 7 * 16 * 4)},
                {"sel_hidden_out", make_io(r_selh, 7 * 256 * 4)}, {"h7_out", make_io(r_h7, 7 * 2048 * 2)},
            });
            ms1_sum += k_d1.run_ms();
            r_t16v.invalidate(0, r_t16v.size); r_t16i.invalidate(0, r_t16i.size);
            r_selh.invalidate(0, r_selh.size); r_h7.invalidate(0, r_h7.size);
            kv_k_ref.invalidate(0, SZ_DKV); kv_v_ref.invalidate(0, SZ_DKV);

            double h3_ma = 0, sh_ma = 0;
            double h3_cos = cosine_bf16((uint16_t *) b_h3.vir + s * 3 * 2048, (uint16_t *) r_h7.vir, 3 * 2048, &h3_ma);
            double sh_cos = cosine_f32((float *) b_selh.vir + s * 3 * 256, (float *) r_selh.vir, 3 * 256, &sh_ma);
            int top1_eq = 0, top16_eq = 0;
            const int32_t * id8 = (const int32_t *) b_t16i.vir + s * 3 * 16;
            const int32_t * id1 = (const int32_t *) r_t16i.vir;
            for (int r = 0; r < 3; ++r) {
                if (id8[r * 16] == id1[r * 16]) top1_eq++;
                for (int k = 0; k < 16; ++k) if (id8[r * 16 + k] == id1[r * 16 + k]) top16_eq++;
            }
            // Compare valid ring slots [0..2047] across all 5*2 planes (skipping dummy sink slots 2048..2051!)
            double kv_dot = 0, kv_na = 0, kv_nb = 0;
            const uint16_t * pk8 = (const uint16_t *) ((uint8_t *) kv_k_pool.vir + sids[s] * SZ_DKV);
            const uint16_t * pk1 = (const uint16_t *) kv_k_ref.vir;
            for (int pl = 0; pl < 10; ++pl) {
                for (int r = 0; r < 2048; ++r) {
                    const uint16_t * a = pk8 + ((size_t) pl * 2052 + r) * 128;
                    const uint16_t * b = pk1 + ((size_t) pl * 2052 + r) * 128;
                    for (int d = 0; d < 128; ++d) {
                        double xa = bf16_to_fp32(a[d]), xb = bf16_to_fp32(b[d]);
                        kv_dot += xa * xb; kv_na += xa * xa; kv_nb += xb * xb;
                    }
                }
            }
            double kv_cos = kv_dot / (std::sqrt(kv_na * kv_nb) + 1e-12);
            bool ok = (h3_cos >= 0.9998 && sh_cos >= 0.9998 && kv_cos >= 0.99999 && top1_eq == 3);
            if (!ok) all_pass = false;
            printf("  slot[%d](sid=%d,kvt=%d): h3_cos=%.6f(ma=%.4f) sel_cos=%.6f kv_cos=%.6f top1=%d/3 top16=%d/48 %s\n",
                   s, sids[s], ktiles[s], h3_cos, h3_ma, sh_cos, kv_cos, top1_eq, top16_eq, ok ? "PASS" : "FAIL");
        }
        for (int S : {1, 2, 4, 6, 8}) {
            *(int32_t *) b_as.vir = S;
            b_as.flush(0, 4);
            k_d8.run_ms();
            double sum = 0;
            for (int it = 0; it < 10; ++it) sum += k_d8.run_ms();
            printf("  LATENCY draft_8x4 S=%d: %.2f ms (%.2f ms/slot) [vs 8x single-slot %.2f ms, first=%.2f ms]\n",
                   S, sum / 10.0, sum / 10.0 / S, ms1_sum, ms8);
        }
    }

    // -------------------------------------------------------------------------
    // Shared 40L State Pools for TEST 2 (batch8) and TEST 3 (verify_4x8)
    // -------------------------------------------------------------------------
    if (need_q4) {
        constexpr uint64_t SZ_GS  = 30ULL * 32 * 128 * 128 * 4;
        constexpr uint64_t SZ_GC  = 30ULL * 3 * 8192 * 2;
        constexpr uint64_t SZ_PLE = 9ULL * 8192 * 2;
        constexpr uint64_t SZ_DK  = 30ULL * 32 * 8 * 128 * 2;
        constexpr uint64_t SZ_DU  = 30ULL * 32 * 8 * 128 * 4;
        constexpr uint64_t SZ_DG  = 30ULL * 32 * 8 * 4;
        constexpr uint64_t SZ_DC  = 30ULL * 8 * 8192 * 2;
        constexpr int TEST_PAGES = 256; // 256 logical pages -> 2560 layer-pages (~1.25 GiB)
        constexpr uint64_t SZ_QC_ALLOC = (uint64_t) TEST_PAGES * 10 * 2 * 256 * 2 * 256 * 2;
        constexpr uint64_t SZ_QI_ALLOC = (uint64_t) TEST_PAGES * 10 * 64 * 128 * 2;
        constexpr uint64_t SZ_QT_ALLOC = (uint64_t) TEST_PAGES * 10 * 4 * 128 * 2;
        constexpr uint64_t SZ_QC_DECL  = 10240ULL * 2 * 256 * 2 * 256 * 2;
        constexpr uint64_t SZ_QI_DECL  = 10240ULL * 64 * 128 * 2;
        constexpr uint64_t SZ_QT_DECL  = 10240ULL * 4 * 128 * 2;

        CmmBuf gdn_s_pool, gdn_c_pool, ple_s_pool, qsa_cache, qsa_idx, qsa_tail;
        gdn_s_pool.alloc(8 * SZ_GS, "gdn_s_pool");
        gdn_c_pool.alloc(8 * SZ_GC, "gdn_c_pool");
        ple_s_pool.alloc(8 * SZ_PLE, "ple_s_pool");
        qsa_cache.alloc(SZ_QC_ALLOC, "qsa_cache", true);
        qsa_idx.alloc(SZ_QI_ALLOC, "qsa_idx", true);
        qsa_tail.alloc(SZ_QT_ALLOC, "qsa_tail", true);

        LoadedKernel k_v8;
        k_v8.load(q4_dir + "/qwen4_verify8_fused_v248320.axmodel");

        // Allocate ref Verify8 buffers
        CmmBuf r_tok, r_ple, r_np, r_sa, r_vr, r_pos, r_kvl, r_cloc, r_pg, r_qc, r_qs, r_ic, r_is, r_cbb;
        CmmBuf r_aid, r_aval, r_ctx, r_hfin, r_pout, r_tout, r_pk, r_pu, r_pgb, r_pc, r_ok, r_ou, r_og, r_oc;
        CmmBuf r_gs, r_gc, r_ps;
        r_tok.alloc(8 * 2048 * 2, "rtok"); r_ple.alloc(8 * 2048 * 2, "rple");
        r_np.alloc(4, "rnp"); r_sa.alloc(4, "rsa"); r_vr.alloc(4, "rvr");
        r_pos.alloc(8 * 4, "rpos"); r_kvl.alloc(4, "rkvl"); r_cloc.alloc(8, "rcloc"); r_pg.alloc(1024 * 4, "rpg");
        r_qc.alloc(8 * 32 * 2, "rqc"); r_qs.alloc(8 * 32 * 2, "rqs"); r_ic.alloc(4 * 32 * 2, "ric"); r_is.alloc(4 * 32 * 2, "ris"); r_cbb.alloc(4, "rcbb");
        r_aid.alloc(8 * 4, "raid"); r_aval.alloc(8 * 4, "raval"); r_ctx.alloc(8 * 2048 * 2, "rctx"); r_hfin.alloc(8 * 2048 * 2, "rhfin");
        r_pout.alloc(8 * 8192 * 2, "rpout"); r_tout.alloc(8 * 10 * 4 * 128 * 2, "rtout");
        r_pk.alloc(SZ_DK, "rpk"); r_pu.alloc(SZ_DU, "rpu"); r_pgb.alloc(SZ_DG, "rpgb"); r_pc.alloc(SZ_DC, "rpc");
        r_ok.alloc(SZ_DK, "rok"); r_ou.alloc(SZ_DU, "rou"); r_og.alloc(SZ_DG, "rog"); r_oc.alloc(SZ_DC, "roc");
        r_gs.alloc(SZ_GS, "rgs"); r_gc.alloc(SZ_GC, "rgc"); r_ps.alloc(SZ_PLE, "rps");

        // ---------------------------------------------------------------------
        // TEST 2: dec_loop40_batch8 vs qwen4_verify8_fused (T=1)
        // ---------------------------------------------------------------------
        if (mode == "all" || mode == "batch8") {
            printf("\n=== TEST 2: dec_loop40_batch8 vs single-slot verify8 (T=1) ===\n");
            LoadedKernel k_b8;
            k_b8.load(mu_dir + "/dec_loop40_batch8_v248320.axmodel");

            CmmBuf b_tok, b_ple, b_as, b_sids, b_sa, b_pos, b_kvl, b_cloc, b_pg, b_qc, b_qs, b_ic, b_is;
            CmmBuf b_aid, b_aval, b_hfin;
            b_tok.alloc(8 * 2048 * 2, "btok"); b_ple.alloc(8 * 2048 * 2, "bple");
            b_as.alloc(4, "bas"); b_sids.alloc(8 * 4, "bsids"); b_sa.alloc(8 * 4, "bsa");
            b_pos.alloc(8 * 4, "bpos"); b_kvl.alloc(8 * 4, "bkvl"); b_cloc.alloc(8 * 2 * 4, "bcloc");
            b_pg.alloc(8 * 1024 * 4, "bpg");
            b_qc.alloc(8 * 32 * 2, "bqc"); b_qs.alloc(8 * 32 * 2, "bqs");
            b_ic.alloc(8 * 32 * 2, "bic"); b_is.alloc(8 * 32 * 2, "bis");
            b_aid.alloc(8 * 4, "baid"); b_aval.alloc(8 * 4, "baval"); b_hfin.alloc(8 * 2048 * 2, "bhfin");

            // Load real Qwen4 token embeddings if available (fallback to realistic std=0.008)
            std::vector<uint16_t> real_tok(32 * 2048);
            {
                std::ifstream rf(mu_dir + "/real_tok.bin", std::ios::binary);
                if (rf) {
                    rf.read((char *) real_tok.data(), (std::streamsize) (32 * 2048 * 2));
                } else {
                    fill_det_bf16(real_tok.data(), real_tok.size(), 500, 0.015f);
                }
            }

            // 4 slots with mixed dense & sparse context lengths: pos = [0, 7, 512, 2307] + 2 consecutive steps!
            const int sids[4] = {0, 3, 5, 7};
            const int pos_list[4] = {0, 7, 512, 2307}; // 2307 > 2048 -> exercises exact 1-row SPARSE path!
            // Populate QSA pages 0..127 with deterministic historical KV (disjoint 16 pages per slot)
            fill_det_bf16((uint16_t *) qsa_cache.vir, (size_t) (128ULL * 10 * 2 * 256 * 2 * 256), 777, 0.05f);
            fill_det_bf16((uint16_t *) qsa_idx.vir, (size_t) (128ULL * 10 * 64 * 128), 888, 0.05f);
            fill_det_bf16((uint16_t *) qsa_tail.vir, (size_t) (128ULL * 10 * 4 * 128), 999, 0.05f);
            qsa_cache.flush(0, qsa_cache.size); qsa_idx.flush(0, qsa_idx.size); qsa_tail.flush(0, qsa_tail.size);
            memset(gdn_s_pool.vir, 0, gdn_s_pool.size); gdn_s_pool.flush(0, gdn_s_pool.size);
            memset(gdn_c_pool.vir, 0, gdn_c_pool.size); gdn_c_pool.flush(0, gdn_c_pool.size);
            memset(ple_s_pool.vir, 0, ple_s_pool.size); ple_s_pool.flush(0, ple_s_pool.size);

            // Save clean QSA snapshots before running batch8 (since batch8 mutates in-place!)
            std::vector<uint8_t> qc_snap_b8(128ULL * 10 * 2 * 256 * 2 * 256 * 2);
            std::vector<uint8_t> qt_snap(qsa_tail.size), qi_snap(qsa_idx.size);
            memcpy(qc_snap_b8.data(), qsa_cache.vir, qc_snap_b8.size());
            memcpy(qt_snap.data(), qsa_tail.vir, qsa_tail.size);
            memcpy(qi_snap.data(), qsa_idx.vir, qsa_idx.size);

            bind_by_name(k_b8, banks, {
                {"tok_embd_in", make_io(b_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(b_ple, 8 * 2048 * 2)},
                {"active_slots", make_io(b_as, 4)}, {"slot_ids", make_io(b_sids, 8 * 4)}, {"state_active_f", make_io(b_sa, 8 * 4)},
                {"positions", make_io(b_pos, 8 * 4)}, {"kv_lengths", make_io(b_kvl, 8 * 4)},
                {"cache_locations", make_io(b_cloc, 8 * 2 * 4)}, {"pages", make_io(b_pg, 8 * 1024 * 4)},
                {"q_cos", make_io(b_qc, 8 * 32 * 2)}, {"q_sin", make_io(b_qs, 8 * 32 * 2)},
                {"index_cos", make_io(b_ic, 8 * 32 * 2)}, {"index_sin", make_io(b_is, 8 * 32 * 2)},
                {"gdn_state_pool", make_io(gdn_s_pool, 8 * SZ_GS)}, {"gdn_conv_pool", make_io(gdn_c_pool, 8 * SZ_GC)},
                {"ple_state_pool", make_io(ple_s_pool, 8 * SZ_PLE)},
                {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
            }, {
                {"argmax_ids_out", make_io(b_aid, 8 * 4)}, {"argmax_vals_out", make_io(b_aval, 8 * 4)}, {"h_final_out", make_io(b_hfin, 8 * 2048 * 2)},
            });

            // Run 2 consecutive steps (Step 1 writes GDN/PLE/QSA state; Step 2 reads non-zero mutated state!)
            std::vector<uint16_t> b8_s1_hf(4 * 2048), b8_s2_hf(4 * 2048);
            std::vector<int32_t> b8_s1_id(4), b8_s2_id(4);
            for (int step = 0; step < 2; ++step) {
                *(int32_t *) b_as.vir = 4;
                for (int b = 0; b < 8; ++b) {
                    int s = (b < 4) ? b : 0;
                    int pcur = pos_list[s] + step;
                    ((int32_t *) b_sids.vir)[b] = sids[s];
                    ((float *) b_sa.vir)[b] = (pcur > 0) ? 1.0f : 0.0f;
                    ((int32_t *) b_pos.vir)[b] = pcur;
                    ((int32_t *) b_kvl.vir)[b] = pcur + 1;
                    ((int32_t *) b_cloc.vir)[b * 2 + 0] = pcur / 256;
                    ((int32_t *) b_cloc.vir)[b * 2 + 1] = pcur % 256;
                    memcpy((uint16_t *) b_tok.vir + b * 2048, real_tok.data() + ((s * 2 + step) % 32) * 2048, 2048 * 2);
                    memcpy((uint16_t *) b_ple.vir + b * 2048, real_tok.data() + ((s * 2 + step + 1) % 32) * 2048, 2048 * 2);
                    fill_rope32_bf16((uint16_t *) b_qc.vir + b * 32, (uint16_t *) b_qs.vir + b * 32, pcur);
                    fill_rope32_bf16((uint16_t *) b_ic.vir + b * 32, (uint16_t *) b_is.vir + b * 32, pcur / 4);
                    int32_t * pg_b = (int32_t *) b_pg.vir + b * 1024;
                    for (int p = 0; p < 1024; ++p) pg_b[p] = sids[s] * 16 + (p % 16);
                }
                for (CmmBuf * b : {&b_tok, &b_ple, &b_as, &b_sids, &b_sa, &b_pos, &b_kvl, &b_cloc, &b_pg, &b_qc, &b_qs, &b_ic, &b_is})
                    b->flush(0, b->size);
                k_b8.run_ms();
                b_aid.invalidate(0, b_aid.size); b_hfin.invalidate(0, b_hfin.size);
                if (step == 0) {
                    memcpy(b8_s1_hf.data(), b_hfin.vir, 4 * 2048 * 2);
                    memcpy(b8_s1_id.data(), b_aid.vir, 4 * 4);
                } else {
                    memcpy(b8_s2_hf.data(), b_hfin.vir, 4 * 2048 * 2);
                    memcpy(b8_s2_id.data(), b_aid.vir, 4 * 4);
                }
            }

            // Restore QSA snapshots and verify both steps independently via k_v8 (T=1)!
            memcpy(qsa_cache.vir, qc_snap_b8.data(), qc_snap_b8.size()); qsa_cache.flush(0, qc_snap_b8.size());
            memcpy(qsa_tail.vir, qt_snap.data(), qsa_tail.size); qsa_tail.flush(0, qsa_tail.size);
            memcpy(qsa_idx.vir, qi_snap.data(), qsa_idx.size); qsa_idx.flush(0, qsa_idx.size);

            for (int s = 0; s < 4; ++s) {
                memset(r_gs.vir, 0, SZ_GS); r_gs.flush(0, SZ_GS);
                memset(r_gc.vir, 0, SZ_GC); r_gc.flush(0, SZ_GC);
                memset(r_ps.vir, 0, SZ_PLE); r_ps.flush(0, SZ_PLE);
                double c1 = 0, c2 = 0;
                int32_t id1_r = -1, id2_r = -1;
                for (int step = 0; step < 2; ++step) {
                    int pcur = pos_list[s] + step;
                    memcpy(r_tok.vir, real_tok.data() + ((s * 2 + step) % 32) * 2048, 2048 * 2);
                    memcpy(r_ple.vir, real_tok.data() + ((s * 2 + step + 1) % 32) * 2048, 2048 * 2);
                    *(int32_t *) r_np.vir = step;
                    *(float *) r_sa.vir = (pos_list[s] > 0) ? 1.0f : 0.0f;
                    *(int32_t *) r_vr.vir = 1;
                    for (int r = 0; r < 8; ++r) ((int32_t *) r_pos.vir)[r] = pcur + r;
                    *(int32_t *) r_kvl.vir = pcur + 1;
                    ((int32_t *) r_cloc.vir)[0] = pcur / 256;
                    ((int32_t *) r_cloc.vir)[1] = pcur % 256;
                    for (int p = 0; p < 1024; ++p) ((int32_t *) r_pg.vir)[p] = sids[s] * 16 + (p % 16);
                    fill_rope32_bf16((uint16_t *) r_qc.vir, (uint16_t *) r_qs.vir, pcur);
                    *(int32_t *) r_cbb.vir = pcur / 4;
                    for (int j = 0; j < 4; ++j)
                        fill_rope32_bf16((uint16_t *) r_ic.vir + j * 32, (uint16_t *) r_is.vir + j * 32, pcur / 4 + j);
                    for (CmmBuf * b : {&r_tok, &r_ple, &r_np, &r_sa, &r_vr, &r_pos, &r_kvl, &r_cloc, &r_pg, &r_qc, &r_qs, &r_ic, &r_is, &r_cbb})
                        b->flush(0, b->size);
                    CmmBuf & pk = (step == 1) ? r_ok : r_pk;
                    CmmBuf & pu = (step == 1) ? r_ou : r_pu;
                    CmmBuf & pg = (step == 1) ? r_og : r_pgb;
                    CmmBuf & pc = (step == 1) ? r_oc : r_pc;
                    CmmBuf & ok = (step == 1) ? r_pk : r_ok;
                    CmmBuf & ou = (step == 1) ? r_pu : r_ou;
                    CmmBuf & og = (step == 1) ? r_pgb : r_og;
                    CmmBuf & oc = (step == 1) ? r_pc : r_oc;
                    bind_by_name(k_v8, banks, {
                        {"tok_embd_in", make_io(r_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(r_ple, 8 * 2048 * 2)},
                        {"nprev_i", make_io(r_np, 4)}, {"state_active_f", make_io(r_sa, 4)}, {"verify_rows", make_io(r_vr, 4)},
                        {"positions", make_io(r_pos, 8 * 4)}, {"kv_length", make_io(r_kvl, 4)}, {"cache_location", make_io(r_cloc, 8)},
                        {"pages", make_io(r_pg, 1024 * 4)}, {"q_cos", make_io(r_qc, 8 * 32 * 2)}, {"q_sin", make_io(r_qs, 8 * 32 * 2)},
                        {"index_cos", make_io(r_ic, 4 * 32 * 2)}, {"index_sin", make_io(r_is, 4 * 32 * 2)}, {"cos_block_base", make_io(r_cbb, 4)},
                        {"gdn_state", make_io(r_gs, SZ_GS)}, {"gdn_conv", make_io(r_gc, SZ_GC)}, {"ple_state", make_io(r_ps, SZ_PLE)},
                        {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                        {"prev_k_bank", make_io(pk, SZ_DK)}, {"prev_u_bank", make_io(pu, SZ_DU)},
                        {"prev_g_bank", make_io(pg, SZ_DG)}, {"prev_conv_bank", make_io(pc, SZ_DC)},
                    }, {
                        {"argmax_ids_out", make_io(r_aid, 8 * 4)}, {"argmax_vals_out", make_io(r_aval, 8 * 4)},
                        {"ctx_raw_out", make_io(r_ctx, 8 * 2048 * 2)}, {"h_final_out", make_io(r_hfin, 8 * 2048 * 2)},
                        {"ple_norm_out", make_io(r_pout, 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(r_tout, 8 * 10 * 4 * 128 * 2)},
                        {"out_k_bank", make_io(ok, SZ_DK)}, {"out_u_bank", make_io(ou, SZ_DU)},
                        {"out_g_bank", make_io(og, SZ_DG)}, {"out_conv_bank", make_io(oc, SZ_DC)},
                    });
                    k_v8.run_ms();
                    r_aid.invalidate(0, r_aid.size); r_hfin.invalidate(0, r_hfin.size);
                    r_pout.invalidate(0, r_pout.size); r_tout.invalidate(0, r_tout.size);
                    if (step == 0) {
                        c1 = cosine_bf16(b8_s1_hf.data() + s * 2048, (uint16_t *) r_hfin.vir, 2048);
                        id1_r = ((int32_t *) r_aid.vir)[0];
                        // Commit step 0 PLE & QSA tail into ref state for step 1!
                        uint16_t * ps = (uint16_t *) r_ps.vir;
                        memmove(ps, ps + 8192, 8 * 8192 * 2);
                        memcpy(ps + 8 * 8192, r_pout.vir, 8192 * 2);
                        r_ps.flush(0, SZ_PLE);
                        int phys_p = sids[s] * 16 + ((pcur / 256) % 16);
                        for (int ql = 0; ql < 10; ++ql)
                            memcpy((uint16_t *) qsa_tail.vir + (phys_p * 10 + ql) * 4 * 128,
                                   (uint16_t *) r_tout.vir + ql * 4 * 128, 4 * 128 * 2);
                        qsa_tail.flush(0, qsa_tail.size);
                    } else {
                        c2 = cosine_bf16(b8_s2_hf.data() + s * 2048, (uint16_t *) r_hfin.vir, 2048);
                        id2_r = ((int32_t *) r_aid.vir)[0];
                    }
                }
                bool ok = (c1 >= 0.995 && b8_s1_id[s] == id1_r && c2 >= 0.970);
                if (!ok) all_pass = false;
                printf("  slot[%d](sid=%d,pos=%4d): S1 h=%.6f id=%d/%d | S2(nz-state) h=%.6f id=%d/%d %s\n",
                       s, sids[s], pos_list[s], c1, b8_s1_id[s], id1_r, c2, b8_s2_id[s], id2_r, ok ? "PASS" : "FAIL");
            }
            // Also verify 4x ALL-SPARSE concurrent slots (pos=[4096, 4100, 4107, 4111]) to stress cross-slot sync_sh barrier!
            {
                const int sp_pos[4] = {4096, 4100, 4107, 4111};
                memcpy(qsa_cache.vir, qc_snap_b8.data(), qc_snap_b8.size()); qsa_cache.flush(0, qc_snap_b8.size());
                memcpy(qsa_tail.vir, qt_snap.data(), qsa_tail.size); qsa_tail.flush(0, qsa_tail.size);
                memcpy(qsa_idx.vir, qi_snap.data(), qsa_idx.size); qsa_idx.flush(0, qsa_idx.size);
                memset(gdn_s_pool.vir, 0, gdn_s_pool.size); gdn_s_pool.flush(0, gdn_s_pool.size);
                memset(gdn_c_pool.vir, 0, gdn_c_pool.size); gdn_c_pool.flush(0, gdn_c_pool.size);
                memset(ple_s_pool.vir, 0, ple_s_pool.size); ple_s_pool.flush(0, ple_s_pool.size);
                *(int32_t *) b_as.vir = 4;
                for (int b = 0; b < 8; ++b) {
                    int s = (b < 4) ? b : 0;
                    ((int32_t *) b_sids.vir)[b] = sids[s]; ((float *) b_sa.vir)[b] = 1.0f;
                    ((int32_t *) b_pos.vir)[b] = sp_pos[s]; ((int32_t *) b_kvl.vir)[b] = sp_pos[s] + 1;
                    ((int32_t *) b_cloc.vir)[b * 2 + 0] = sp_pos[s] / 256; ((int32_t *) b_cloc.vir)[b * 2 + 1] = sp_pos[s] % 256;
                    memcpy((uint16_t *) b_tok.vir + b * 2048, real_tok.data() + ((s + 4) % 32) * 2048, 2048 * 2);
                    memcpy((uint16_t *) b_ple.vir + b * 2048, real_tok.data() + ((s + 5) % 32) * 2048, 2048 * 2);
                    fill_rope32_bf16((uint16_t *) b_qc.vir + b * 32, (uint16_t *) b_qs.vir + b * 32, sp_pos[s]);
                    fill_rope32_bf16((uint16_t *) b_ic.vir + b * 32, (uint16_t *) b_is.vir + b * 32, sp_pos[s] / 4);
                    for (int p = 0; p < 1024; ++p) ((int32_t *) b_pg.vir)[b * 1024 + p] = sids[s] * 16 + (p % 16);
                }
                for (CmmBuf * b : {&b_tok, &b_ple, &b_as, &b_sids, &b_sa, &b_pos, &b_kvl, &b_cloc, &b_pg, &b_qc, &b_qs, &b_ic, &b_is})
                    b->flush(0, b->size);
                k_b8.run_ms(); b_aid.invalidate(0, b_aid.size); b_hfin.invalidate(0, b_hfin.size);
                memcpy(b8_s1_hf.data(), b_hfin.vir, 4 * 2048 * 2); memcpy(b8_s1_id.data(), b_aid.vir, 4 * 4);
                memcpy(qsa_cache.vir, qc_snap_b8.data(), qc_snap_b8.size()); qsa_cache.flush(0, qc_snap_b8.size());
                memcpy(qsa_tail.vir, qt_snap.data(), qsa_tail.size); qsa_tail.flush(0, qsa_tail.size);
                memcpy(qsa_idx.vir, qi_snap.data(), qsa_idx.size); qsa_idx.flush(0, qsa_idx.size);
                for (int s = 0; s < 4; ++s) {
                    memset(r_gs.vir, 0, SZ_GS); r_gs.flush(0, SZ_GS); memset(r_gc.vir, 0, SZ_GC); r_gc.flush(0, SZ_GC); memset(r_ps.vir, 0, SZ_PLE); r_ps.flush(0, SZ_PLE);
                    memcpy(r_tok.vir, real_tok.data() + ((s + 4) % 32) * 2048, 2048 * 2);
                    memcpy(r_ple.vir, real_tok.data() + ((s + 5) % 32) * 2048, 2048 * 2);
                    *(int32_t *) r_np.vir = 0; *(float *) r_sa.vir = 1.0f; *(int32_t *) r_vr.vir = 1;
                    for (int r = 0; r < 8; ++r) ((int32_t *) r_pos.vir)[r] = sp_pos[s] + r;
                    *(int32_t *) r_kvl.vir = sp_pos[s] + 1;
                    ((int32_t *) r_cloc.vir)[0] = sp_pos[s] / 256; ((int32_t *) r_cloc.vir)[1] = sp_pos[s] % 256;
                    for (int p = 0; p < 1024; ++p) ((int32_t *) r_pg.vir)[p] = sids[s] * 16 + (p % 16);
                    fill_rope32_bf16((uint16_t *) r_qc.vir, (uint16_t *) r_qs.vir, sp_pos[s]);
                    *(int32_t *) r_cbb.vir = sp_pos[s] / 4;
                    for (int j = 0; j < 4; ++j) fill_rope32_bf16((uint16_t *) r_ic.vir + j * 32, (uint16_t *) r_is.vir + j * 32, sp_pos[s] / 4 + j);
                    for (CmmBuf * b : {&r_tok, &r_ple, &r_np, &r_sa, &r_vr, &r_pos, &r_kvl, &r_cloc, &r_pg, &r_qc, &r_qs, &r_ic, &r_is, &r_cbb}) b->flush(0, b->size);
                    bind_by_name(k_v8, banks, {
                        {"tok_embd_in", make_io(r_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(r_ple, 8 * 2048 * 2)},
                        {"nprev_i", make_io(r_np, 4)}, {"state_active_f", make_io(r_sa, 4)}, {"verify_rows", make_io(r_vr, 4)},
                        {"positions", make_io(r_pos, 8 * 4)}, {"kv_length", make_io(r_kvl, 4)}, {"cache_location", make_io(r_cloc, 8)},
                        {"pages", make_io(r_pg, 1024 * 4)}, {"q_cos", make_io(r_qc, 8 * 32 * 2)}, {"q_sin", make_io(r_qs, 8 * 32 * 2)},
                        {"index_cos", make_io(r_ic, 4 * 32 * 2)}, {"index_sin", make_io(r_is, 4 * 32 * 2)}, {"cos_block_base", make_io(r_cbb, 4)},
                        {"gdn_state", make_io(r_gs, SZ_GS)}, {"gdn_conv", make_io(r_gc, SZ_GC)}, {"ple_state", make_io(r_ps, SZ_PLE)},
                        {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                        {"prev_k_bank", make_io(r_pk, SZ_DK)}, {"prev_u_bank", make_io(r_pu, SZ_DU)},
                        {"prev_g_bank", make_io(r_pgb, SZ_DG)}, {"prev_conv_bank", make_io(r_pc, SZ_DC)},
                    }, {
                        {"argmax_ids_out", make_io(r_aid, 8 * 4)}, {"argmax_vals_out", make_io(r_aval, 8 * 4)},
                        {"ctx_raw_out", make_io(r_ctx, 8 * 2048 * 2)}, {"h_final_out", make_io(r_hfin, 8 * 2048 * 2)},
                        {"ple_norm_out", make_io(r_pout, 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(r_tout, 8 * 10 * 4 * 128 * 2)},
                        {"out_k_bank", make_io(r_ok, SZ_DK)}, {"out_u_bank", make_io(r_ou, SZ_DU)},
                        {"out_g_bank", make_io(r_og, SZ_DG)}, {"out_conv_bank", make_io(r_oc, SZ_DC)},
                    });
                    k_v8.run_ms(); r_aid.invalidate(0, r_aid.size); r_hfin.invalidate(0, r_hfin.size);
                    double c = cosine_bf16(b8_s1_hf.data() + s * 2048, (uint16_t *) r_hfin.vir, 2048);
                    int32_t id_r = ((int32_t *) r_aid.vir)[0];
                    bool ok = (c >= 0.990 && b8_s1_id[s] == id_r);
                    if (!ok) all_pass = false;
                    printf("  ALL-SPARSE slot[%d](pos=%d): h=%.6f id=%d/%d %s\n", s, sp_pos[s], c, b8_s1_id[s], id_r, ok ? "PASS" : "FAIL");
                }
            }
            // Latency sweep B = 1, 2, 4, 8 at ctx=64 and ctx=4096
            for (int ctx_len : {64, 1024, 4096}) {
                for (int b = 0; b < 8; ++b) {
                    ((int32_t *) b_sids.vir)[b] = b;
                    ((float *) b_sa.vir)[b] = 1.0f;
                    ((int32_t *) b_pos.vir)[b] = ctx_len;
                    ((int32_t *) b_kvl.vir)[b] = ctx_len + 1;
                    ((int32_t *) b_cloc.vir)[b * 2 + 0] = ctx_len / 256;
                    ((int32_t *) b_cloc.vir)[b * 2 + 1] = ctx_len % 256;
                    int32_t * pg_b = (int32_t *) b_pg.vir + b * 1024;
                    for (int p = 0; p < 1024; ++p) pg_b[p] = b * 32 + (p % 32);
                }
                b_sids.flush(0, b_sids.size); b_sa.flush(0, b_sa.size); b_pos.flush(0, b_pos.size);
                b_kvl.flush(0, b_kvl.size); b_cloc.flush(0, b_cloc.size); b_pg.flush(0, b_pg.size);
                for (int B : {1, 2, 4, 8}) {
                    *(int32_t *) b_as.vir = B; b_as.flush(0, 4);
                    k_b8.run_ms();
                    double sum = 0;
                    for (int it = 0; it < 5; ++it) sum += k_b8.run_ms();
                    double avg = sum / 5.0;
                    printf("  LATENCY dec_loop40_batch8 ctx=%4d B=%d: %.2f ms -> %.1f agg tok/s (%.1f tok/s/user)\n",
                           ctx_len, B, avg, 1000.0 * B / avg, 1000.0 / avg);
                }
            }
        }

        // ---------------------------------------------------------------------
        // TEST 3: qwen4_verify_4x8_fused + qwen4_lm_head32 vs verify8 + lm_head8
        // ---------------------------------------------------------------------
        if (mode == "all" || mode == "verify4x8") {
            printf("\n=== TEST 3: qwen4_verify_4x8_fused + lm_head32 vs single-slot verify8 (Round 1 + Round 2 rollback!) ===\n");
            LoadedKernel k_v4, k_h32, k_h8;
            k_v4.load(mu_dir + "/qwen4_verify_4x8_fused_v248320.axmodel");
            k_h32.load(mu_dir + "/qwen4_lm_head32_v248320.axmodel");
            k_h8.load(q4_dir + "/qwen4_lm_head8_v248320.axmodel");

            CmmBuf dk_pool, du_pool, dg_pool, dc_pool;
            dk_pool.alloc(16 * SZ_DK, "dk_pool"); du_pool.alloc(16 * SZ_DU, "du_pool");
            dg_pool.alloc(16 * SZ_DG, "dg_pool"); dc_pool.alloc(16 * SZ_DC, "dc_pool");

            CmmBuf v_tok, v_ple, v_as, v_sids, v_np, v_sa, v_vr, v_pdel, v_odel, v_pos, v_kvl, v_cloc, v_pg, v_qc, v_qs, v_ic, v_is, v_cbb;
            CmmBuf v_aid, v_aval, v_ctx, v_hfin, v_pout, v_tout;
            v_tok.alloc(4 * 8 * 2048 * 2, "vtok"); v_ple.alloc(4 * 8 * 2048 * 2, "vple");
            v_as.alloc(4, "vas"); v_sids.alloc(16, "vsids"); v_np.alloc(16, "vnp"); v_sa.alloc(16, "vsa");
            v_vr.alloc(16, "vvr"); v_pdel.alloc(16, "vpdel"); v_odel.alloc(16, "vodel");
            v_pos.alloc(4 * 8 * 4, "vpos"); v_kvl.alloc(16, "vkvl"); v_cloc.alloc(4 * 2 * 4, "vcloc");
            v_pg.alloc(4 * 1024 * 4, "vpg");
            v_qc.alloc(4 * 8 * 32 * 2, "vqc"); v_qs.alloc(4 * 8 * 32 * 2, "vqs");
            v_ic.alloc(4 * 4 * 32 * 2, "vic"); v_is.alloc(4 * 4 * 32 * 2, "vis"); v_cbb.alloc(16, "vcbb");
            v_aid.alloc(4 * 8 * 4, "vaid"); v_aval.alloc(4 * 8 * 4, "vaval");
            v_ctx.alloc(4 * 8 * 2048 * 2, "vctx"); v_hfin.alloc(4 * 8 * 2048 * 2, "vhfin");
            v_pout.alloc(4 * 8 * 8192 * 2, "vpout"); v_tout.alloc(4 * 8 * 10 * 4 * 128 * 2, "vtout");

            // 4 distinct slots [0, 2, 5, 7], mixed verify_rows [8, 6, 8, 5], mixed dense + sparse!
            const int sids[4] = {0, 2, 5, 7};
            const int vrows[4] = {8, 6, 8, 5};
            const int base_pos[4] = {0, 12, 512, 2304}; // slot 3 exercises 256K SPARSE union!
            const int r2_accept[4] = {5, 3, 7, 4};

            fill_det_bf16((uint16_t *) qsa_cache.vir, (size_t) (128ULL * 10 * 2 * 256 * 2 * 256), 1777, 0.05f);
            fill_det_bf16((uint16_t *) qsa_idx.vir, (size_t) (128ULL * 10 * 64 * 128), 1888, 0.05f);
            fill_det_bf16((uint16_t *) qsa_tail.vir, (size_t) (128ULL * 10 * 4 * 128), 1999, 0.05f);
            qsa_cache.flush(0, qsa_cache.size); qsa_idx.flush(0, qsa_idx.size); qsa_tail.flush(0, qsa_tail.size);
            memset(gdn_s_pool.vir, 0, gdn_s_pool.size); gdn_s_pool.flush(0, gdn_s_pool.size);
            memset(gdn_c_pool.vir, 0, gdn_c_pool.size); gdn_c_pool.flush(0, gdn_c_pool.size);
            memset(ple_s_pool.vir, 0, ple_s_pool.size); ple_s_pool.flush(0, ple_s_pool.size);

            // Save clean QSA snapshots for reference runs
            std::vector<uint8_t> qc_snap(128ULL * 10 * 2 * 256 * 2 * 256 * 2);
            std::vector<uint8_t> qi_snap(qsa_idx.size), qt_snap(qsa_tail.size);
            memcpy(qc_snap.data(), qsa_cache.vir, qc_snap.size());
            memcpy(qi_snap.data(), qsa_idx.vir, qi_snap.size());
            memcpy(qt_snap.data(), qsa_tail.vir, qt_snap.size());

            // Pre-generate Round 1 & Round 2 inputs using real Qwen4 token embeddings if available!
            std::vector<uint16_t> r1_tok(4 * 8 * 2048), r1_ple(4 * 8 * 2048);
            std::vector<uint16_t> r2_tok(4 * 8 * 2048), r2_ple(4 * 8 * 2048);
            {
                std::ifstream rf(mu_dir + "/real_tok.bin", std::ios::binary);
                if (rf) {
                    rf.read((char *) r1_tok.data(), (std::streamsize) (32 * 2048 * 2));
                    for (int i = 0; i < 32; ++i) {
                        memcpy(r1_ple.data() + i * 2048, r1_tok.data() + ((i + 1) % 32) * 2048, 2048 * 2);
                        memcpy(r2_tok.data() + i * 2048, r1_tok.data() + ((i + 7) % 32) * 2048, 2048 * 2);
                        memcpy(r2_ple.data() + i * 2048, r1_tok.data() + ((i + 8) % 32) * 2048, 2048 * 2);
                    }
                } else {
                    fill_det_bf16(r1_tok.data(), r1_tok.size(), 2100, 0.015f);
                    fill_det_bf16(r1_ple.data(), r1_ple.size(), 2200, 0.015f);
                    fill_det_bf16(r2_tok.data(), r2_tok.size(), 2300, 0.015f);
                    fill_det_bf16(r2_ple.data(), r2_ple.size(), 2400, 0.015f);
                }
            }

            bind_by_name(k_v4, banks, {
                {"tok_embd_in", make_io(v_tok, 4 * 8 * 2048 * 2)}, {"ple_embd", make_io(v_ple, 4 * 8 * 2048 * 2)},
                {"active_slots", make_io(v_as, 4)}, {"slot_ids", make_io(v_sids, 16)}, {"nprev_i", make_io(v_np, 16)},
                {"state_active_f", make_io(v_sa, 16)}, {"verify_rows", make_io(v_vr, 16)},
                {"prev_delta_idx", make_io(v_pdel, 16)}, {"out_delta_idx", make_io(v_odel, 16)},
                {"positions", make_io(v_pos, 4 * 8 * 4)}, {"kv_lengths", make_io(v_kvl, 16)},
                {"cache_locations", make_io(v_cloc, 4 * 2 * 4)}, {"pages", make_io(v_pg, 4 * 1024 * 4)},
                {"q_cos", make_io(v_qc, 4 * 8 * 32 * 2)}, {"q_sin", make_io(v_qs, 4 * 8 * 32 * 2)},
                {"index_cos", make_io(v_ic, 4 * 4 * 32 * 2)}, {"index_sin", make_io(v_is, 4 * 4 * 32 * 2)},
                {"cos_block_base", make_io(v_cbb, 16)},
                {"gdn_state_pool", make_io(gdn_s_pool, 8 * SZ_GS)}, {"gdn_conv_pool", make_io(gdn_c_pool, 8 * SZ_GC)},
                {"ple_state_pool", make_io(ple_s_pool, 8 * SZ_PLE)},
                {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                {"delta_k_pool", make_io(dk_pool, 16 * SZ_DK)}, {"delta_u_pool", make_io(du_pool, 16 * SZ_DU)},
                {"delta_g_pool", make_io(dg_pool, 16 * SZ_DG)}, {"delta_conv_pool", make_io(dc_pool, 16 * SZ_DC)},
            }, {
                {"argmax_ids_out", make_io(v_aid, 4 * 8 * 4)}, {"argmax_vals_out", make_io(v_aval, 4 * 8 * 4)},
                {"ctx_raw_out", make_io(v_ctx, 4 * 8 * 2048 * 2)}, {"h_final_out", make_io(v_hfin, 4 * 8 * 2048 * 2)},
                {"ple_norm_out", make_io(v_pout, 4 * 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(v_tout, 4 * 8 * 10 * 4 * 128 * 2)},
            });

            auto prep_round = [&](int round) {
                *(int32_t *) v_as.vir = 4;
                memcpy(v_tok.vir, round == 1 ? r1_tok.data() : r2_tok.data(), 4 * 8 * 2048 * 2);
                memcpy(v_ple.vir, round == 1 ? r1_ple.data() : r2_ple.data(), 4 * 8 * 2048 * 2);
                for (int s = 0; s < 4; ++s) {
                    int c0 = base_pos[s] + (round == 2 ? r2_accept[s] : 0);
                    ((int32_t *) v_sids.vir)[s] = sids[s];
                    ((int32_t *) v_np.vir)[s] = (round == 2) ? r2_accept[s] : 0;
                    ((float *) v_sa.vir)[s] = (base_pos[s] > 0) ? 1.0f : 0.0f;
                    ((int32_t *) v_vr.vir)[s] = vrows[s];
                    ((int32_t *) v_pdel.vir)[s] = sids[s] * 2 + (round == 2 ? 0 : 1);
                    ((int32_t *) v_odel.vir)[s] = sids[s] * 2 + (round == 2 ? 1 : 0);
                    ((int32_t *) v_kvl.vir)[s] = c0 + vrows[s];
                    ((int32_t *) v_cloc.vir)[s * 2 + 0] = c0 / 256;
                    ((int32_t *) v_cloc.vir)[s * 2 + 1] = c0 % 256;
                    ((int32_t *) v_cbb.vir)[s] = c0 / 4;
                    for (int r = 0; r < 8; ++r) {
                        ((int32_t *) v_pos.vir)[s * 8 + r] = c0 + r;
                        fill_rope32_bf16((uint16_t *) v_qc.vir + (s * 8 + r) * 32, (uint16_t *) v_qs.vir + (s * 8 + r) * 32, c0 + r);
                    }
                    for (int j = 0; j < 4; ++j)
                        fill_rope32_bf16((uint16_t *) v_ic.vir + (s * 4 + j) * 32, (uint16_t *) v_is.vir + (s * 4 + j) * 32, c0 / 4 + j);
                    int32_t * pg_s = (int32_t *) v_pg.vir + s * 1024;
                    for (int p = 0; p < 1024; ++p) pg_s[p] = sids[s] * 16 + (p % 16);
                }
                for (CmmBuf * b : {&v_tok, &v_ple, &v_as, &v_sids, &v_np, &v_sa, &v_vr, &v_pdel, &v_odel, &v_pos, &v_kvl, &v_cloc, &v_pg, &v_qc, &v_qs, &v_ic, &v_is, &v_cbb})
                    b->flush(0, b->size);
            };

            // Run Round 1 -> host commits PLE & QSA tail for accepted rows -> Run Round 2!
            prep_round(1);
            double ms_r1 = k_v4.run_ms();
            v_aid.invalidate(0, v_aid.size); v_hfin.invalidate(0, v_hfin.size); v_ctx.invalidate(0, v_ctx.size);
            v_pout.invalidate(0, v_pout.size); v_tout.invalidate(0, v_tout.size);
            std::vector<int32_t> r1_aid4(32); std::vector<uint16_t> r1_hf4(32 * 2048), r1_ctx4(32 * 2048);
            memcpy(r1_aid4.data(), v_aid.vir, 32 * 4);
            memcpy(r1_hf4.data(), v_hfin.vir, 32 * 2048 * 2);
            memcpy(r1_ctx4.data(), v_ctx.vir, 32 * 2048 * 2);

            // Commit PLE & QSA tail for Round 1 accepted rows into pool (matches host commit_df2!)
            for (int s = 0; s < 4; ++s) {
                int na = r2_accept[s];
                uint16_t * ps = (uint16_t *) ((uint8_t *) ple_s_pool.vir + sids[s] * SZ_PLE);
                memmove(ps, ps + na * 8192, (9 - na) * 8192 * 2);
                memcpy(ps + (9 - na) * 8192, (uint16_t *) v_pout.vir + s * 8 * 8192, na * 8192 * 2);
                int end_pos = base_pos[s] + na - 1;
                int lp = end_pos / 256;
                int phys_p = sids[s] * 16 + (lp % 16);
                for (int ql = 0; ql < 10; ++ql) {
                    const uint16_t * src = (uint16_t *) v_tout.vir + ((s * 8 + (na - 1)) * 10 + ql) * 4 * 128;
                    uint16_t * dst = (uint16_t *) qsa_tail.vir + (phys_p * 10 + ql) * 4 * 128;
                    memcpy(dst, src, 4 * 128 * 2);
                }
            }
            ple_s_pool.flush(0, ple_s_pool.size); qsa_tail.flush(0, qsa_tail.size);

            prep_round(2);
            double ms_r2 = k_v4.run_ms();
            v_aid.invalidate(0, v_aid.size); v_hfin.invalidate(0, v_hfin.size); v_ctx.invalidate(0, v_ctx.size);
            std::vector<int32_t> r2_aid4(32); std::vector<uint16_t> r2_hf4(32 * 2048), r2_ctx4(32 * 2048);
            memcpy(r2_aid4.data(), v_aid.vir, 32 * 4);
            memcpy(r2_hf4.data(), v_hfin.vir, 32 * 2048 * 2);
            memcpy(r2_ctx4.data(), v_ctx.vir, 32 * 2048 * 2);

            // Also verify qwen4_lm_head32 vs qwen4_lm_head8 on Round-2 h_final!
            CmmBuf lg32, lg8;
            lg32.alloc(32ULL * 248320 * 4, "lg32");
            lg8.alloc(8ULL * 248320 * 4, "lg8");
            bind_by_name(k_h32, banks, {{"h_final_in", make_io(v_hfin, 32 * 2048 * 2)}}, {{"logits_out", make_io(lg32, 32ULL * 248320 * 4)}});
            double ms_h32 = k_h32.run_ms();
            lg32.invalidate(0, lg32.size);
            bind_by_name(k_h8, banks, {{"h_final_in", make_io_off(v_hfin, 2 * 8 * 2048 * 2, 8 * 2048 * 2)}}, {{"logits_out", make_io(lg8, 8ULL * 248320 * 4)}});
            double ms_h8 = k_h8.run_ms();
            lg8.invalidate(0, lg8.size);
            double h_ma = 0;
            double h_cos = cosine_f32((float *) lg32.vir + 2ULL * 8 * 248320, (float *) lg8.vir, 8ULL * 248320, &h_ma);
            printf("  qwen4_lm_head32 (%.2f ms) vs lm_head8 (%.2f ms): cos=%.7f max_abs=%.6f %s\n",
                   ms_h32, ms_h8, h_cos, h_ma, (h_cos >= 0.999999 && h_ma < 1e-4) ? "PASS" : "FAIL");
            if (h_cos < 0.999999) all_pass = false;

            // Now replay Round 1 + Round 2 independently on single-slot k_v8 and verify EVERY slot & row!
            memcpy(qsa_cache.vir, qc_snap.data(), qc_snap.size()); qsa_cache.flush(0, qc_snap.size());
            memcpy(qsa_idx.vir, qi_snap.data(), qi_snap.size()); qsa_idx.flush(0, qi_snap.size());
            memcpy(qsa_tail.vir, qt_snap.data(), qt_snap.size()); qsa_tail.flush(0, qt_snap.size());

            for (int s = 0; s < 4; ++s) {
                memset(r_gs.vir, 0, SZ_GS); r_gs.flush(0, SZ_GS);
                memset(r_gc.vir, 0, SZ_GC); r_gc.flush(0, SZ_GC);
                memset(r_ps.vir, 0, SZ_PLE); r_ps.flush(0, SZ_PLE);

                auto run_ref_round = [&](int round) {
                    int c0 = base_pos[s] + (round == 2 ? r2_accept[s] : 0);
                    memcpy(r_tok.vir, (round == 1 ? r1_tok.data() : r2_tok.data()) + s * 8 * 2048, 8 * 2048 * 2);
                    memcpy(r_ple.vir, (round == 1 ? r1_ple.data() : r2_ple.data()) + s * 8 * 2048, 8 * 2048 * 2);
                    *(int32_t *) r_np.vir = (round == 2) ? r2_accept[s] : 0;
                    *(float *) r_sa.vir = (base_pos[s] > 0) ? 1.0f : 0.0f;
                    *(int32_t *) r_vr.vir = vrows[s];
                    *(int32_t *) r_kvl.vir = c0 + vrows[s];
                    ((int32_t *) r_cloc.vir)[0] = c0 / 256; ((int32_t *) r_cloc.vir)[1] = c0 % 256;
                    *(int32_t *) r_cbb.vir = c0 / 4;
                    for (int r = 0; r < 8; ++r) {
                        ((int32_t *) r_pos.vir)[r] = c0 + r;
                        fill_rope32_bf16((uint16_t *) r_qc.vir + r * 32, (uint16_t *) r_qs.vir + r * 32, c0 + r);
                    }
                    for (int j = 0; j < 4; ++j)
                        fill_rope32_bf16((uint16_t *) r_ic.vir + j * 32, (uint16_t *) r_is.vir + j * 32, c0 / 4 + j);
                    for (int p = 0; p < 1024; ++p) ((int32_t *) r_pg.vir)[p] = sids[s] * 16 + (p % 16);
                    for (CmmBuf * b : {&r_tok, &r_ple, &r_np, &r_sa, &r_vr, &r_pos, &r_kvl, &r_cloc, &r_pg, &r_qc, &r_qs, &r_ic, &r_is, &r_cbb})
                        b->flush(0, b->size);

                    CmmBuf & pk = (round == 2) ? r_ok : r_pk;
                    CmmBuf & pu = (round == 2) ? r_ou : r_pu;
                    CmmBuf & pg = (round == 2) ? r_og : r_pgb;
                    CmmBuf & pc = (round == 2) ? r_oc : r_pc;
                    CmmBuf & ok = (round == 2) ? r_pk : r_ok;
                    CmmBuf & ou = (round == 2) ? r_pu : r_ou;
                    CmmBuf & og = (round == 2) ? r_pgb : r_og;
                    CmmBuf & oc = (round == 2) ? r_pc : r_oc;

                    bind_by_name(k_v8, banks, {
                        {"tok_embd_in", make_io(r_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(r_ple, 8 * 2048 * 2)},
                        {"nprev_i", make_io(r_np, 4)}, {"state_active_f", make_io(r_sa, 4)}, {"verify_rows", make_io(r_vr, 4)},
                        {"positions", make_io(r_pos, 8 * 4)}, {"kv_length", make_io(r_kvl, 4)}, {"cache_location", make_io(r_cloc, 8)},
                        {"pages", make_io(r_pg, 1024 * 4)}, {"q_cos", make_io(r_qc, 8 * 32 * 2)}, {"q_sin", make_io(r_qs, 8 * 32 * 2)},
                        {"index_cos", make_io(r_ic, 4 * 32 * 2)}, {"index_sin", make_io(r_is, 4 * 32 * 2)}, {"cos_block_base", make_io(r_cbb, 4)},
                        {"gdn_state", make_io(r_gs, SZ_GS)}, {"gdn_conv", make_io(r_gc, SZ_GC)}, {"ple_state", make_io(r_ps, SZ_PLE)},
                        {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                        {"prev_k_bank", make_io(pk, SZ_DK)}, {"prev_u_bank", make_io(pu, SZ_DU)},
                        {"prev_g_bank", make_io(pg, SZ_DG)}, {"prev_conv_bank", make_io(pc, SZ_DC)},
                    }, {
                        {"argmax_ids_out", make_io(r_aid, 8 * 4)}, {"argmax_vals_out", make_io(r_aval, 8 * 4)},
                        {"ctx_raw_out", make_io(r_ctx, 8 * 2048 * 2)}, {"h_final_out", make_io(r_hfin, 8 * 2048 * 2)},
                        {"ple_norm_out", make_io(r_pout, 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(r_tout, 8 * 10 * 4 * 128 * 2)},
                        {"out_k_bank", make_io(ok, SZ_DK)}, {"out_u_bank", make_io(ou, SZ_DU)},
                        {"out_g_bank", make_io(og, SZ_DG)}, {"out_conv_bank", make_io(oc, SZ_DC)},
                    });
                    k_v8.run_ms();
                    r_aid.invalidate(0, r_aid.size); r_hfin.invalidate(0, r_hfin.size); r_ctx.invalidate(0, r_ctx.size);
                    r_pout.invalidate(0, r_pout.size); r_tout.invalidate(0, r_tout.size);
                };

                run_ref_round(1);
                double h1_cos = cosine_bf16(r1_hf4.data() + s * 8 * 2048, (uint16_t *) r_hfin.vir, (size_t) vrows[s] * 2048);
                double c1_cos = cosine_bf16(r1_ctx4.data() + s * 8 * 2048, (uint16_t *) r_ctx.vir, (size_t) vrows[s] * 2048);
                int eq1 = 0;
                for (int r = 0; r < vrows[s]; ++r) if (r1_aid4[s * 8 + r] == ((int32_t *) r_aid.vir)[r]) eq1++;

                // Commit ref PLE & QSA tail for accepted rows
                int na = r2_accept[s];
                uint16_t * ps = (uint16_t *) r_ps.vir;
                memmove(ps, ps + na * 8192, (9 - na) * 8192 * 2);
                memcpy(ps + (9 - na) * 8192, r_pout.vir, na * 8192 * 2);
                r_ps.flush(0, SZ_PLE);
                int end_pos = base_pos[s] + na - 1;
                int phys_p = sids[s] * 16 + ((end_pos / 256) % 16);
                for (int ql = 0; ql < 10; ++ql) {
                    memcpy((uint16_t *) qsa_tail.vir + (phys_p * 10 + ql) * 4 * 128,
                           (uint16_t *) r_tout.vir + ((na - 1) * 10 + ql) * 4 * 128, 4 * 128 * 2);
                }
                qsa_tail.flush(0, qsa_tail.size);

                run_ref_round(2);
                double h2_cos = cosine_bf16(r2_hf4.data() + s * 8 * 2048, (uint16_t *) r_hfin.vir, (size_t) vrows[s] * 2048);
                double c2_cos = cosine_bf16(r2_ctx4.data() + s * 8 * 2048, (uint16_t *) r_ctx.vir, (size_t) vrows[s] * 2048);
                int eq2 = 0;
                for (int r = 0; r < vrows[s]; ++r) if (r2_aid4[s * 8 + r] == ((int32_t *) r_aid.vir)[r]) eq2++;

                bool ok = (h1_cos >= 0.990 && c1_cos >= 0.995 && eq1 >= vrows[s] - 1 &&
                           h2_cos >= 0.950 && c2_cos >= 0.970 && eq2 >= vrows[s] - 1);
                if (!ok) all_pass = false;
                printf("  slot[%d](sid=%d,pos=%4d,vr=%d,acc=%d): R1 h=%.6f ctx=%.6f eq=%d/%d | R2 h=%.6f ctx=%.6f eq=%d/%d %s\n",
                       s, sids[s], base_pos[s], vrows[s], na, h1_cos, c1_cos, eq1, vrows[s], h2_cos, c2_cos, eq2, vrows[s], ok ? "PASS" : "FAIL");
            }
            printf("  R1=%.2f ms, R2=%.2f ms\n", ms_r1, ms_r2);

            // Also verify 4x ALL-SPARSE concurrent slots (pos=[4096, 4100, 4104, 4108]) to stress cross-slot sync_sh barrier!
            {
                const int sp_pos[4] = {4096, 4100, 4104, 4108};
                memcpy(qsa_cache.vir, qc_snap.data(), qc_snap.size()); qsa_cache.flush(0, qc_snap.size());
                memcpy(qsa_idx.vir, qi_snap.data(), qi_snap.size()); qsa_idx.flush(0, qi_snap.size());
                memcpy(qsa_tail.vir, qt_snap.data(), qt_snap.size()); qsa_tail.flush(0, qt_snap.size());
                memset(gdn_s_pool.vir, 0, gdn_s_pool.size); gdn_s_pool.flush(0, gdn_s_pool.size);
                memset(gdn_c_pool.vir, 0, gdn_c_pool.size); gdn_c_pool.flush(0, gdn_c_pool.size);
                memset(ple_s_pool.vir, 0, ple_s_pool.size); ple_s_pool.flush(0, ple_s_pool.size);
                *(int32_t *) v_as.vir = 4;
                memcpy(v_tok.vir, r1_tok.data(), 4 * 8 * 2048 * 2); memcpy(v_ple.vir, r1_ple.data(), 4 * 8 * 2048 * 2);
                for (int s = 0; s < 4; ++s) {
                    int c0 = sp_pos[s];
                    ((int32_t *) v_sids.vir)[s] = sids[s]; ((int32_t *) v_np.vir)[s] = 0; ((float *) v_sa.vir)[s] = 1.0f;
                    ((int32_t *) v_vr.vir)[s] = 8; ((int32_t *) v_pdel.vir)[s] = sids[s] * 2 + 1; ((int32_t *) v_odel.vir)[s] = sids[s] * 2;
                    ((int32_t *) v_kvl.vir)[s] = c0 + 8; ((int32_t *) v_cloc.vir)[s * 2 + 0] = c0 / 256; ((int32_t *) v_cloc.vir)[s * 2 + 1] = c0 % 256;
                    ((int32_t *) v_cbb.vir)[s] = c0 / 4;
                    for (int r = 0; r < 8; ++r) {
                        ((int32_t *) v_pos.vir)[s * 8 + r] = c0 + r;
                        fill_rope32_bf16((uint16_t *) v_qc.vir + (s * 8 + r) * 32, (uint16_t *) v_qs.vir + (s * 8 + r) * 32, c0 + r);
                    }
                    for (int j = 0; j < 4; ++j) fill_rope32_bf16((uint16_t *) v_ic.vir + (s * 4 + j) * 32, (uint16_t *) v_is.vir + (s * 4 + j) * 32, c0 / 4 + j);
                    for (int p = 0; p < 1024; ++p) ((int32_t *) v_pg.vir)[s * 1024 + p] = sids[s] * 16 + (p % 16);
                }
                for (CmmBuf * b : {&v_tok, &v_ple, &v_as, &v_sids, &v_np, &v_sa, &v_vr, &v_pdel, &v_odel, &v_pos, &v_kvl, &v_cloc, &v_pg, &v_qc, &v_qs, &v_ic, &v_is, &v_cbb}) b->flush(0, b->size);
                k_v4.run_ms(); v_aid.invalidate(0, v_aid.size); v_hfin.invalidate(0, v_hfin.size); v_ctx.invalidate(0, v_ctx.size);
                memcpy(r1_aid4.data(), v_aid.vir, 32 * 4); memcpy(r1_hf4.data(), v_hfin.vir, 32 * 2048 * 2); memcpy(r1_ctx4.data(), v_ctx.vir, 32 * 2048 * 2);
                memcpy(qsa_cache.vir, qc_snap.data(), qc_snap.size()); qsa_cache.flush(0, qc_snap.size());
                memcpy(qsa_idx.vir, qi_snap.data(), qi_snap.size()); qsa_idx.flush(0, qi_snap.size());
                memcpy(qsa_tail.vir, qt_snap.data(), qt_snap.size()); qsa_tail.flush(0, qt_snap.size());
                for (int s = 0; s < 4; ++s) {
                    int c0 = sp_pos[s];
                    memset(r_gs.vir, 0, SZ_GS); r_gs.flush(0, SZ_GS); memset(r_gc.vir, 0, SZ_GC); r_gc.flush(0, SZ_GC); memset(r_ps.vir, 0, SZ_PLE); r_ps.flush(0, SZ_PLE);
                    memcpy(r_tok.vir, r1_tok.data() + s * 8 * 2048, 8 * 2048 * 2); memcpy(r_ple.vir, r1_ple.data() + s * 8 * 2048, 8 * 2048 * 2);
                    *(int32_t *) r_np.vir = 0; *(float *) r_sa.vir = 1.0f; *(int32_t *) r_vr.vir = 8; *(int32_t *) r_kvl.vir = c0 + 8;
                    ((int32_t *) r_cloc.vir)[0] = c0 / 256; ((int32_t *) r_cloc.vir)[1] = c0 % 256; *(int32_t *) r_cbb.vir = c0 / 4;
                    for (int r = 0; r < 8; ++r) { ((int32_t *) r_pos.vir)[r] = c0 + r; fill_rope32_bf16((uint16_t *) r_qc.vir + r * 32, (uint16_t *) r_qs.vir + r * 32, c0 + r); }
                    for (int j = 0; j < 4; ++j) fill_rope32_bf16((uint16_t *) r_ic.vir + j * 32, (uint16_t *) r_is.vir + j * 32, c0 / 4 + j);
                    for (int p = 0; p < 1024; ++p) ((int32_t *) r_pg.vir)[p] = sids[s] * 16 + (p % 16);
                    for (CmmBuf * b : {&r_tok, &r_ple, &r_np, &r_sa, &r_vr, &r_pos, &r_kvl, &r_cloc, &r_pg, &r_qc, &r_qs, &r_ic, &r_is, &r_cbb}) b->flush(0, b->size);
                    bind_by_name(k_v8, banks, {
                        {"tok_embd_in", make_io(r_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(r_ple, 8 * 2048 * 2)},
                        {"nprev_i", make_io(r_np, 4)}, {"state_active_f", make_io(r_sa, 4)}, {"verify_rows", make_io(r_vr, 4)},
                        {"positions", make_io(r_pos, 8 * 4)}, {"kv_length", make_io(r_kvl, 4)}, {"cache_location", make_io(r_cloc, 8)},
                        {"pages", make_io(r_pg, 1024 * 4)}, {"q_cos", make_io(r_qc, 8 * 32 * 2)}, {"q_sin", make_io(r_qs, 8 * 32 * 2)},
                        {"index_cos", make_io(r_ic, 4 * 32 * 2)}, {"index_sin", make_io(r_is, 4 * 32 * 2)}, {"cos_block_base", make_io(r_cbb, 4)},
                        {"gdn_state", make_io(r_gs, SZ_GS)}, {"gdn_conv", make_io(r_gc, SZ_GC)}, {"ple_state", make_io(r_ps, SZ_PLE)},
                        {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                        {"prev_k_bank", make_io(r_pk, SZ_DK)}, {"prev_u_bank", make_io(r_pu, SZ_DU)},
                        {"prev_g_bank", make_io(r_pgb, SZ_DG)}, {"prev_conv_bank", make_io(r_pc, SZ_DC)},
                    }, {
                        {"argmax_ids_out", make_io(r_aid, 8 * 4)}, {"argmax_vals_out", make_io(r_aval, 8 * 4)},
                        {"ctx_raw_out", make_io(r_ctx, 8 * 2048 * 2)}, {"h_final_out", make_io(r_hfin, 8 * 2048 * 2)},
                        {"ple_norm_out", make_io(r_pout, 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(r_tout, 8 * 10 * 4 * 128 * 2)},
                        {"out_k_bank", make_io(r_ok, SZ_DK)}, {"out_u_bank", make_io(r_ou, SZ_DU)},
                        {"out_g_bank", make_io(r_og, SZ_DG)}, {"out_conv_bank", make_io(r_oc, SZ_DC)},
                    });
                    k_v8.run_ms(); r_aid.invalidate(0, r_aid.size); r_hfin.invalidate(0, r_hfin.size); r_ctx.invalidate(0, r_ctx.size);
                    double hc = cosine_bf16(r1_hf4.data() + s * 8 * 2048, (uint16_t *) r_hfin.vir, 8 * 2048);
                    double cc = cosine_bf16(r1_ctx4.data() + s * 8 * 2048, (uint16_t *) r_ctx.vir, 8 * 2048);
                    int eq = 0; for (int r = 0; r < 8; ++r) if (r1_aid4[s * 8 + r] == ((int32_t *) r_aid.vir)[r]) eq++;
                    bool ok = (hc >= 0.970 && cc >= 0.995 && eq >= 6);
                    if (!ok) all_pass = false;
                    printf("  ALL-SPARSE slot[%d](pos=%d): h=%.6f ctx=%.6f eq=%d/8 %s\n", s, c0, hc, cc, eq, ok ? "PASS" : "FAIL");
                }
            }

            // Latency sweep S = 1, 2, 3, 4 at ctx = 64, 1024, 4096 (all vr=8, nprev=5)
            for (int ctx_len : {64, 1024, 4096}) {
                for (int s = 0; s < 4; ++s) {
                    ((int32_t *) v_sids.vir)[s] = s;
                    ((int32_t *) v_np.vir)[s] = 5;
                    ((float *) v_sa.vir)[s] = 1.0f;
                    ((int32_t *) v_vr.vir)[s] = 8;
                    ((int32_t *) v_pdel.vir)[s] = s * 2;
                    ((int32_t *) v_odel.vir)[s] = s * 2 + 1;
                    ((int32_t *) v_kvl.vir)[s] = ctx_len + 8;
                    ((int32_t *) v_cloc.vir)[s * 2 + 0] = ctx_len / 256;
                    ((int32_t *) v_cloc.vir)[s * 2 + 1] = ctx_len % 256;
                    ((int32_t *) v_cbb.vir)[s] = ctx_len / 4;
                    for (int r = 0; r < 8; ++r) ((int32_t *) v_pos.vir)[s * 8 + r] = ctx_len + r;
                    for (int p = 0; p < 1024; ++p) ((int32_t *) v_pg.vir)[s * 1024 + p] = s * 32 + (p % 32);
                }
                for (CmmBuf * b : {&v_sids, &v_np, &v_sa, &v_vr, &v_pdel, &v_odel, &v_pos, &v_kvl, &v_cloc, &v_pg, &v_cbb})
                    b->flush(0, b->size);
                for (int S : {1, 2, 3, 4}) {
                    *(int32_t *) v_as.vir = S; v_as.flush(0, 4);
                    k_v4.run_ms();
                    double sum = 0;
                    for (int it = 0; it < 5; ++it) sum += k_v4.run_ms();
                    double avg = sum / 5.0;
                    printf("  LATENCY verify_4x8 ctx=%4d S=%d (vr=8): %.2f ms (%.2f ms/slot)\n",
                           ctx_len, S, avg, avg / S);
                }
            }
        }

        // ---------------------------------------------------------------------
        // TEST 4: qwen4_verify_8x4_fused vs single-slot verify8 (S=8 x T=4 = 32 rows)
        // ---------------------------------------------------------------------
        if (mode == "all" || mode == "verify8x4") {
            printf("\n=== TEST 4: qwen4_verify_8x4_fused vs single-slot verify8 (8 slots, Round 1 + Round 2 rollback + ALL-SPARSE!) ===\n");
            LoadedKernel k_v8x4;
            k_v8x4.load(mu_dir + "/qwen4_verify_8x4_fused_v248320.axmodel");

            CmmBuf dk_pool, du_pool, dg_pool, dc_pool;
            dk_pool.alloc(16 * SZ_DK, "dk_pool8"); du_pool.alloc(16 * SZ_DU, "du_pool8");
            dg_pool.alloc(16 * SZ_DG, "dg_pool8"); dc_pool.alloc(16 * SZ_DC, "dc_pool8");

            CmmBuf v_tok, v_ple, v_as, v_sids, v_np, v_sa, v_vr, v_pdel, v_odel, v_pos, v_kvl, v_cloc, v_pg, v_qc, v_qs, v_ic, v_is, v_cbb;
            CmmBuf v_aid, v_aval, v_ctx, v_hfin, v_pout, v_tout;
            v_tok.alloc(8 * 4 * 2048 * 2, "v8tok"); v_ple.alloc(8 * 4 * 2048 * 2, "v8ple");
            v_as.alloc(4, "v8as"); v_sids.alloc(8 * 4, "v8sids"); v_np.alloc(8 * 4, "v8np"); v_sa.alloc(8 * 4, "v8sa");
            v_vr.alloc(8 * 4, "v8vr"); v_pdel.alloc(8 * 4, "v8pdel"); v_odel.alloc(8 * 4, "v8odel");
            v_pos.alloc(8 * 4 * 4, "v8pos"); v_kvl.alloc(8 * 4, "v8kvl"); v_cloc.alloc(8 * 2 * 4, "v8cloc");
            v_pg.alloc(8 * 1024 * 4, "v8pg");
            v_qc.alloc(8 * 4 * 32 * 2, "v8qc"); v_qs.alloc(8 * 4 * 32 * 2, "v8qs");
            v_ic.alloc(8 * 4 * 32 * 2, "v8ic"); v_is.alloc(8 * 4 * 32 * 2, "v8is"); v_cbb.alloc(8 * 4, "v8cbb");
            v_aid.alloc(8 * 4 * 4, "v8aid"); v_aval.alloc(8 * 4 * 4, "v8aval");
            v_ctx.alloc(8 * 4 * 2048 * 2, "v8ctx"); v_hfin.alloc(8 * 4 * 2048 * 2, "v8hfin");
            v_pout.alloc(8 * 4 * 8192 * 2, "v8pout"); v_tout.alloc(8 * 4 * 10 * 4 * 128 * 2, "v8tout");

            // All 8 slots (permuted), mixed verify_rows (1..4), mixed dense & sparse (pos up to 2816 < 32*256)!
            const int sids[8]     = {3, 0, 7, 1, 5, 2, 6, 4};
            const int vrows[8]    = {4, 3, 4, 2, 4, 1, 4, 3};
            const int base_pos[8] = {0, 12, 255, 512, 1024, 2046, 2304, 2816};
            const int r2_acc[8]   = {3, 2, 4, 1, 3, 1, 2, 3};

            fill_det_bf16((uint16_t *) qsa_cache.vir, (size_t) (256ULL * 10 * 2 * 256 * 2 * 256), 2777, 0.05f);
            fill_det_bf16((uint16_t *) qsa_idx.vir, (size_t) (256ULL * 10 * 64 * 128), 2888, 0.05f);
            fill_det_bf16((uint16_t *) qsa_tail.vir, (size_t) (256ULL * 10 * 4 * 128), 2999, 0.05f);
            qsa_cache.flush(0, qsa_cache.size); qsa_idx.flush(0, qsa_idx.size); qsa_tail.flush(0, qsa_tail.size);
            memset(gdn_s_pool.vir, 0, gdn_s_pool.size); gdn_s_pool.flush(0, gdn_s_pool.size);
            memset(gdn_c_pool.vir, 0, gdn_c_pool.size); gdn_c_pool.flush(0, gdn_c_pool.size);
            memset(ple_s_pool.vir, 0, ple_s_pool.size); ple_s_pool.flush(0, ple_s_pool.size);

            std::vector<uint8_t> qc_snap(qsa_cache.size), qi_snap(qsa_idx.size), qt_snap(qsa_tail.size);
            memcpy(qc_snap.data(), qsa_cache.vir, qc_snap.size());
            memcpy(qi_snap.data(), qsa_idx.vir, qi_snap.size());
            memcpy(qt_snap.data(), qsa_tail.vir, qt_snap.size());

            std::vector<uint16_t> r1_tok(32 * 2048), r1_ple(32 * 2048), r2_tok(32 * 2048), r2_ple(32 * 2048);
            {
                std::ifstream rf(mu_dir + "/real_tok.bin", std::ios::binary);
                if (rf) {
                    rf.read((char *) r1_tok.data(), (std::streamsize) (32 * 2048 * 2));
                    for (int i = 0; i < 32; ++i) {
                        memcpy(r1_ple.data() + i * 2048, r1_tok.data() + ((i + 1) % 32) * 2048, 2048 * 2);
                        memcpy(r2_tok.data() + i * 2048, r1_tok.data() + ((i + 7) % 32) * 2048, 2048 * 2);
                        memcpy(r2_ple.data() + i * 2048, r1_tok.data() + ((i + 8) % 32) * 2048, 2048 * 2);
                    }
                } else {
                    fill_det_bf16(r1_tok.data(), r1_tok.size(), 3100, 0.015f);
                    fill_det_bf16(r1_ple.data(), r1_ple.size(), 3200, 0.015f);
                    fill_det_bf16(r2_tok.data(), r2_tok.size(), 3300, 0.015f);
                    fill_det_bf16(r2_ple.data(), r2_ple.size(), 3400, 0.015f);
                }
            }

            bind_by_name(k_v8x4, banks, {
                {"tok_embd_in", make_io(v_tok, 8 * 4 * 2048 * 2)}, {"ple_embd", make_io(v_ple, 8 * 4 * 2048 * 2)},
                {"active_slots", make_io(v_as, 4)}, {"slot_ids", make_io(v_sids, 32)}, {"nprev_i", make_io(v_np, 32)},
                {"state_active_f", make_io(v_sa, 32)}, {"verify_rows", make_io(v_vr, 32)},
                {"prev_delta_idx", make_io(v_pdel, 32)}, {"out_delta_idx", make_io(v_odel, 32)},
                {"positions", make_io(v_pos, 8 * 4 * 4)}, {"kv_lengths", make_io(v_kvl, 32)},
                {"cache_locations", make_io(v_cloc, 8 * 2 * 4)}, {"pages", make_io(v_pg, 8 * 1024 * 4)},
                {"q_cos", make_io(v_qc, 8 * 4 * 32 * 2)}, {"q_sin", make_io(v_qs, 8 * 4 * 32 * 2)},
                {"index_cos", make_io(v_ic, 8 * 4 * 32 * 2)}, {"index_sin", make_io(v_is, 8 * 4 * 32 * 2)},
                {"cos_block_base", make_io(v_cbb, 32)},
                {"gdn_state_pool", make_io(gdn_s_pool, 8 * SZ_GS)}, {"gdn_conv_pool", make_io(gdn_c_pool, 8 * SZ_GC)},
                {"ple_state_pool", make_io(ple_s_pool, 8 * SZ_PLE)},
                {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                {"delta_k_pool", make_io(dk_pool, 16 * SZ_DK)}, {"delta_u_pool", make_io(du_pool, 16 * SZ_DU)},
                {"delta_g_pool", make_io(dg_pool, 16 * SZ_DG)}, {"delta_conv_pool", make_io(dc_pool, 16 * SZ_DC)},
            }, {
                {"argmax_ids_out", make_io(v_aid, 8 * 4 * 4)}, {"argmax_vals_out", make_io(v_aval, 8 * 4 * 4)},
                {"ctx_raw_out", make_io(v_ctx, 8 * 4 * 2048 * 2)}, {"h_final_out", make_io(v_hfin, 8 * 4 * 2048 * 2)},
                {"ple_norm_out", make_io(v_pout, 8 * 4 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(v_tout, 8 * 4 * 10 * 4 * 128 * 2)},
            });

            auto prep_round8 = [&](int round) {
                *(int32_t *) v_as.vir = 8;
                memcpy(v_tok.vir, round == 1 ? r1_tok.data() : r2_tok.data(), 32 * 2048 * 2);
                memcpy(v_ple.vir, round == 1 ? r1_ple.data() : r2_ple.data(), 32 * 2048 * 2);
                for (int s = 0; s < 8; ++s) {
                    int c0 = base_pos[s] + (round == 2 ? r2_acc[s] : 0);
                    ((int32_t *) v_sids.vir)[s] = sids[s];
                    ((int32_t *) v_np.vir)[s]   = (round == 2) ? r2_acc[s] : 0;
                    ((float *)   v_sa.vir)[s]   = (base_pos[s] > 0) ? 1.0f : 0.0f;
                    ((int32_t *) v_vr.vir)[s]   = vrows[s];
                    ((int32_t *) v_pdel.vir)[s] = sids[s] * 2 + (round == 2 ? 0 : 1);
                    ((int32_t *) v_odel.vir)[s] = sids[s] * 2 + (round == 2 ? 1 : 0);
                    ((int32_t *) v_kvl.vir)[s]  = c0 + vrows[s];
                    ((int32_t *) v_cloc.vir)[s * 2 + 0] = c0 / 256;
                    ((int32_t *) v_cloc.vir)[s * 2 + 1] = c0 % 256;
                    ((int32_t *) v_cbb.vir)[s] = c0 / 4;
                    for (int r = 0; r < 4; ++r) {
                        ((int32_t *) v_pos.vir)[s * 4 + r] = c0 + r;
                        fill_rope32_bf16((uint16_t *) v_qc.vir + (s * 4 + r) * 32, (uint16_t *) v_qs.vir + (s * 4 + r) * 32, c0 + r);
                        fill_rope32_bf16((uint16_t *) v_ic.vir + (s * 4 + r) * 32, (uint16_t *) v_is.vir + (s * 4 + r) * 32, c0 / 4 + r);
                    }
                    int32_t * pg_s = (int32_t *) v_pg.vir + s * 1024;
                    for (int p = 0; p < 1024; ++p) pg_s[p] = sids[s] * 32 + (p % 32);
                }
                for (CmmBuf * b : {&v_tok, &v_ple, &v_as, &v_sids, &v_np, &v_sa, &v_vr, &v_pdel, &v_odel, &v_pos, &v_kvl, &v_cloc, &v_pg, &v_qc, &v_qs, &v_ic, &v_is, &v_cbb})
                    b->flush(0, b->size);
            };

            prep_round8(1);
            double ms_r1 = k_v8x4.run_ms();
            v_aid.invalidate(0, v_aid.size); v_hfin.invalidate(0, v_hfin.size); v_ctx.invalidate(0, v_ctx.size);
            v_pout.invalidate(0, v_pout.size); v_tout.invalidate(0, v_tout.size);
            std::vector<int32_t> r1_aid8(32); std::vector<uint16_t> r1_hf8(32 * 2048), r1_ctx8(32 * 2048);
            memcpy(r1_aid8.data(), v_aid.vir, 32 * 4);
            memcpy(r1_hf8.data(), v_hfin.vir, 32 * 2048 * 2);
            memcpy(r1_ctx8.data(), v_ctx.vir, 32 * 2048 * 2);

            for (int s = 0; s < 8; ++s) {
                int na = r2_acc[s];
                uint16_t * ps = (uint16_t *) ((uint8_t *) ple_s_pool.vir + sids[s] * SZ_PLE);
                memmove(ps, ps + na * 8192, (9 - na) * 8192 * 2);
                memcpy(ps + (9 - na) * 8192, (uint16_t *) v_pout.vir + s * 4 * 8192, na * 8192 * 2);
                int end_pos = base_pos[s] + na - 1;
                int phys_p = sids[s] * 32 + ((end_pos / 256) % 32);
                for (int ql = 0; ql < 10; ++ql) {
                    const uint16_t * src = (uint16_t *) v_tout.vir + ((s * 4 + (na - 1)) * 10 + ql) * 4 * 128;
                    uint16_t * dst = (uint16_t *) qsa_tail.vir + (phys_p * 10 + ql) * 4 * 128;
                    memcpy(dst, src, 4 * 128 * 2);
                }
            }
            ple_s_pool.flush(0, ple_s_pool.size); qsa_tail.flush(0, qsa_tail.size);

            prep_round8(2);
            double ms_r2 = k_v8x4.run_ms();
            v_aid.invalidate(0, v_aid.size); v_hfin.invalidate(0, v_hfin.size); v_ctx.invalidate(0, v_ctx.size);
            std::vector<int32_t> r2_aid8(32); std::vector<uint16_t> r2_hf8(32 * 2048), r2_ctx8(32 * 2048);
            memcpy(r2_aid8.data(), v_aid.vir, 32 * 4);
            memcpy(r2_hf8.data(), v_hfin.vir, 32 * 2048 * 2);
            memcpy(r2_ctx8.data(), v_ctx.vir, 32 * 2048 * 2);

            // Replay all 8 slots independently on single-slot k_v8!
            memcpy(qsa_cache.vir, qc_snap.data(), qc_snap.size()); qsa_cache.flush(0, qc_snap.size());
            memcpy(qsa_idx.vir, qi_snap.data(), qi_snap.size()); qsa_idx.flush(0, qi_snap.size());
            memcpy(qsa_tail.vir, qt_snap.data(), qt_snap.size()); qsa_tail.flush(0, qt_snap.size());

            for (int s = 0; s < 8; ++s) {
                memset(r_gs.vir, 0, SZ_GS); r_gs.flush(0, SZ_GS);
                memset(r_gc.vir, 0, SZ_GC); r_gc.flush(0, SZ_GC);
                memset(r_ps.vir, 0, SZ_PLE); r_ps.flush(0, SZ_PLE);

                auto run_ref8 = [&](int round) {
                    int c0 = base_pos[s] + (round == 2 ? r2_acc[s] : 0);
                    memset(r_tok.vir, 0, 8 * 2048 * 2); memset(r_ple.vir, 0, 8 * 2048 * 2);
                    memcpy(r_tok.vir, (round == 1 ? r1_tok.data() : r2_tok.data()) + s * 4 * 2048, 4 * 2048 * 2);
                    memcpy(r_ple.vir, (round == 1 ? r1_ple.data() : r2_ple.data()) + s * 4 * 2048, 4 * 2048 * 2);
                    *(int32_t *) r_np.vir = (round == 2) ? r2_acc[s] : 0;
                    *(float *)   r_sa.vir = (base_pos[s] > 0) ? 1.0f : 0.0f;
                    *(int32_t *) r_vr.vir = vrows[s];
                    *(int32_t *) r_kvl.vir = c0 + vrows[s];
                    ((int32_t *) r_cloc.vir)[0] = c0 / 256; ((int32_t *) r_cloc.vir)[1] = c0 % 256;
                    *(int32_t *) r_cbb.vir = c0 / 4;
                    for (int r = 0; r < 8; ++r) {
                        ((int32_t *) r_pos.vir)[r] = c0 + r;
                        fill_rope32_bf16((uint16_t *) r_qc.vir + r * 32, (uint16_t *) r_qs.vir + r * 32, c0 + r);
                    }
                    for (int j = 0; j < 4; ++j)
                        fill_rope32_bf16((uint16_t *) r_ic.vir + j * 32, (uint16_t *) r_is.vir + j * 32, c0 / 4 + j);
                    for (int p = 0; p < 1024; ++p) ((int32_t *) r_pg.vir)[p] = sids[s] * 32 + (p % 32);
                    for (CmmBuf * b : {&r_tok, &r_ple, &r_np, &r_sa, &r_vr, &r_pos, &r_kvl, &r_cloc, &r_pg, &r_qc, &r_qs, &r_ic, &r_is, &r_cbb})
                        b->flush(0, b->size);
                    CmmBuf & pk = (round == 2) ? r_ok : r_pk;
                    CmmBuf & pu = (round == 2) ? r_ou : r_pu;
                    CmmBuf & pg = (round == 2) ? r_og : r_pgb;
                    CmmBuf & pc = (round == 2) ? r_oc : r_pc;
                    CmmBuf & ok = (round == 2) ? r_pk : r_ok;
                    CmmBuf & ou = (round == 2) ? r_pu : r_ou;
                    CmmBuf & og = (round == 2) ? r_pgb : r_og;
                    CmmBuf & oc = (round == 2) ? r_pc : r_oc;
                    bind_by_name(k_v8, banks, {
                        {"tok_embd_in", make_io(r_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(r_ple, 8 * 2048 * 2)},
                        {"nprev_i", make_io(r_np, 4)}, {"state_active_f", make_io(r_sa, 4)}, {"verify_rows", make_io(r_vr, 4)},
                        {"positions", make_io(r_pos, 8 * 4)}, {"kv_length", make_io(r_kvl, 4)}, {"cache_location", make_io(r_cloc, 8)},
                        {"pages", make_io(r_pg, 1024 * 4)}, {"q_cos", make_io(r_qc, 8 * 32 * 2)}, {"q_sin", make_io(r_qs, 8 * 32 * 2)},
                        {"index_cos", make_io(r_ic, 4 * 32 * 2)}, {"index_sin", make_io(r_is, 4 * 32 * 2)}, {"cos_block_base", make_io(r_cbb, 4)},
                        {"gdn_state", make_io(r_gs, SZ_GS)}, {"gdn_conv", make_io(r_gc, SZ_GC)}, {"ple_state", make_io(r_ps, SZ_PLE)},
                        {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                        {"prev_k_bank", make_io(pk, SZ_DK)}, {"prev_u_bank", make_io(pu, SZ_DU)},
                        {"prev_g_bank", make_io(pg, SZ_DG)}, {"prev_conv_bank", make_io(pc, SZ_DC)},
                    }, {
                        {"argmax_ids_out", make_io(r_aid, 8 * 4)}, {"argmax_vals_out", make_io(r_aval, 8 * 4)},
                        {"ctx_raw_out", make_io(r_ctx, 8 * 2048 * 2)}, {"h_final_out", make_io(r_hfin, 8 * 2048 * 2)},
                        {"ple_norm_out", make_io(r_pout, 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(r_tout, 8 * 10 * 4 * 128 * 2)},
                        {"out_k_bank", make_io(ok, SZ_DK)}, {"out_u_bank", make_io(ou, SZ_DU)},
                        {"out_g_bank", make_io(og, SZ_DG)}, {"out_conv_bank", make_io(oc, SZ_DC)},
                    });
                    k_v8.run_ms();
                    r_aid.invalidate(0, r_aid.size); r_hfin.invalidate(0, r_hfin.size); r_ctx.invalidate(0, r_ctx.size);
                    r_pout.invalidate(0, r_pout.size); r_tout.invalidate(0, r_tout.size);
                };

                run_ref8(1);
                double h1_cos = cosine_bf16(r1_hf8.data() + s * 4 * 2048, (uint16_t *) r_hfin.vir, (size_t) vrows[s] * 2048);
                double c1_cos = cosine_bf16(r1_ctx8.data() + s * 4 * 2048, (uint16_t *) r_ctx.vir, (size_t) vrows[s] * 2048);
                int eq1 = 0;
                for (int r = 0; r < vrows[s]; ++r) if (r1_aid8[s * 4 + r] == ((int32_t *) r_aid.vir)[r]) eq1++;

                int na = r2_acc[s];
                uint16_t * ps = (uint16_t *) r_ps.vir;
                memmove(ps, ps + na * 8192, (9 - na) * 8192 * 2);
                memcpy(ps + (9 - na) * 8192, r_pout.vir, na * 8192 * 2);
                r_ps.flush(0, SZ_PLE);
                int end_pos = base_pos[s] + na - 1;
                int phys_p = sids[s] * 32 + ((end_pos / 256) % 32);
                for (int ql = 0; ql < 10; ++ql) {
                    memcpy((uint16_t *) qsa_tail.vir + (phys_p * 10 + ql) * 4 * 128,
                           (uint16_t *) r_tout.vir + ((na - 1) * 10 + ql) * 4 * 128, 4 * 128 * 2);
                }
                qsa_tail.flush(0, qsa_tail.size);

                run_ref8(2);
                double h2_cos = cosine_bf16(r2_hf8.data() + s * 4 * 2048, (uint16_t *) r_hfin.vir, (size_t) vrows[s] * 2048);
                double c2_cos = cosine_bf16(r2_ctx8.data() + s * 4 * 2048, (uint16_t *) r_ctx.vir, (size_t) vrows[s] * 2048);
                int eq2 = 0;
                for (int r = 0; r < vrows[s]; ++r) if (r2_aid8[s * 4 + r] == ((int32_t *) r_aid.vir)[r]) eq2++;

                bool ok = (h1_cos >= 0.990 && c1_cos >= 0.995 && eq1 >= vrows[s] - 1 &&
                           h2_cos >= 0.950 && c2_cos >= 0.970 && eq2 >= vrows[s] - 1);
                if (!ok) all_pass = false;
                printf("  slot[%d](sid=%d,pos=%4d,vr=%d,acc=%d): R1 h=%.6f ctx=%.6f eq=%d/%d | R2 h=%.6f ctx=%.6f eq=%d/%d %s\n",
                       s, sids[s], base_pos[s], vrows[s], na, h1_cos, c1_cos, eq1, vrows[s], h2_cos, c2_cos, eq2, vrows[s], ok ? "PASS" : "FAIL");
            }
            printf("  R1=%.2f ms, R2=%.2f ms\n", ms_r1, ms_r2);

            // ALL-SPARSE 8 slots (pos = 4096..4124, disjoint 32 pages/slot -> ZERO aliasing!)
            {
                const int sp_pos[8] = {4096, 4100, 4104, 4108, 4112, 4116, 4120, 4124};
                memcpy(qsa_cache.vir, qc_snap.data(), qc_snap.size()); qsa_cache.flush(0, qc_snap.size());
                memcpy(qsa_idx.vir, qi_snap.data(), qi_snap.size()); qsa_idx.flush(0, qi_snap.size());
                memcpy(qsa_tail.vir, qt_snap.data(), qt_snap.size()); qsa_tail.flush(0, qt_snap.size());
                memset(gdn_s_pool.vir, 0, gdn_s_pool.size); gdn_s_pool.flush(0, gdn_s_pool.size);
                memset(gdn_c_pool.vir, 0, gdn_c_pool.size); gdn_c_pool.flush(0, gdn_c_pool.size);
                memset(ple_s_pool.vir, 0, ple_s_pool.size); ple_s_pool.flush(0, ple_s_pool.size);
                *(int32_t *) v_as.vir = 8;
                memcpy(v_tok.vir, r1_tok.data(), 32 * 2048 * 2); memcpy(v_ple.vir, r1_ple.data(), 32 * 2048 * 2);
                for (int s = 0; s < 8; ++s) {
                    int c0 = sp_pos[s];
                    ((int32_t *) v_sids.vir)[s] = sids[s]; ((int32_t *) v_np.vir)[s] = 0; ((float *) v_sa.vir)[s] = 1.0f;
                    ((int32_t *) v_vr.vir)[s] = 4; ((int32_t *) v_pdel.vir)[s] = sids[s] * 2 + 1; ((int32_t *) v_odel.vir)[s] = sids[s] * 2;
                    ((int32_t *) v_kvl.vir)[s] = c0 + 4; ((int32_t *) v_cloc.vir)[s * 2 + 0] = c0 / 256; ((int32_t *) v_cloc.vir)[s * 2 + 1] = c0 % 256;
                    ((int32_t *) v_cbb.vir)[s] = c0 / 4;
                    for (int r = 0; r < 4; ++r) {
                        ((int32_t *) v_pos.vir)[s * 4 + r] = c0 + r;
                        fill_rope32_bf16((uint16_t *) v_qc.vir + (s * 4 + r) * 32, (uint16_t *) v_qs.vir + (s * 4 + r) * 32, c0 + r);
                        fill_rope32_bf16((uint16_t *) v_ic.vir + (s * 4 + r) * 32, (uint16_t *) v_is.vir + (s * 4 + r) * 32, c0 / 4 + r);
                    }
                    for (int p = 0; p < 1024; ++p) ((int32_t *) v_pg.vir)[s * 1024 + p] = sids[s] * 32 + (p % 32);
                }
                for (CmmBuf * b : {&v_tok, &v_ple, &v_as, &v_sids, &v_np, &v_sa, &v_vr, &v_pdel, &v_odel, &v_pos, &v_kvl, &v_cloc, &v_pg, &v_qc, &v_qs, &v_ic, &v_is, &v_cbb}) b->flush(0, b->size);
                k_v8x4.run_ms(); v_aid.invalidate(0, v_aid.size); v_hfin.invalidate(0, v_hfin.size); v_ctx.invalidate(0, v_ctx.size);
                memcpy(r1_aid8.data(), v_aid.vir, 32 * 4); memcpy(r1_hf8.data(), v_hfin.vir, 32 * 2048 * 2); memcpy(r1_ctx8.data(), v_ctx.vir, 32 * 2048 * 2);
                memcpy(qsa_cache.vir, qc_snap.data(), qc_snap.size()); qsa_cache.flush(0, qc_snap.size());
                memcpy(qsa_idx.vir, qi_snap.data(), qi_snap.size()); qsa_idx.flush(0, qi_snap.size());
                memcpy(qsa_tail.vir, qt_snap.data(), qt_snap.size()); qsa_tail.flush(0, qt_snap.size());
                for (int s = 0; s < 8; ++s) {
                    int c0 = sp_pos[s];
                    memset(r_gs.vir, 0, SZ_GS); r_gs.flush(0, SZ_GS); memset(r_gc.vir, 0, SZ_GC); r_gc.flush(0, SZ_GC); memset(r_ps.vir, 0, SZ_PLE); r_ps.flush(0, SZ_PLE);
                    memset(r_tok.vir, 0, 8 * 2048 * 2); memset(r_ple.vir, 0, 8 * 2048 * 2);
                    memcpy(r_tok.vir, r1_tok.data() + s * 4 * 2048, 4 * 2048 * 2); memcpy(r_ple.vir, r1_ple.data() + s * 4 * 2048, 4 * 2048 * 2);
                    *(int32_t *) r_np.vir = 0; *(float *) r_sa.vir = 1.0f; *(int32_t *) r_vr.vir = 4; *(int32_t *) r_kvl.vir = c0 + 4;
                    ((int32_t *) r_cloc.vir)[0] = c0 / 256; ((int32_t *) r_cloc.vir)[1] = c0 % 256; *(int32_t *) r_cbb.vir = c0 / 4;
                    for (int r = 0; r < 8; ++r) { ((int32_t *) r_pos.vir)[r] = c0 + r; fill_rope32_bf16((uint16_t *) r_qc.vir + r * 32, (uint16_t *) r_qs.vir + r * 32, c0 + r); }
                    for (int j = 0; j < 4; ++j) fill_rope32_bf16((uint16_t *) r_ic.vir + j * 32, (uint16_t *) r_is.vir + j * 32, c0 / 4 + j);
                    for (int p = 0; p < 1024; ++p) ((int32_t *) r_pg.vir)[p] = sids[s] * 32 + (p % 32);
                    for (CmmBuf * b : {&r_tok, &r_ple, &r_np, &r_sa, &r_vr, &r_pos, &r_kvl, &r_cloc, &r_pg, &r_qc, &r_qs, &r_ic, &r_is, &r_cbb}) b->flush(0, b->size);
                    bind_by_name(k_v8, banks, {
                        {"tok_embd_in", make_io(r_tok, 8 * 2048 * 2)}, {"ple_embd", make_io(r_ple, 8 * 2048 * 2)},
                        {"nprev_i", make_io(r_np, 4)}, {"state_active_f", make_io(r_sa, 4)}, {"verify_rows", make_io(r_vr, 4)},
                        {"positions", make_io(r_pos, 8 * 4)}, {"kv_length", make_io(r_kvl, 4)}, {"cache_location", make_io(r_cloc, 8)},
                        {"pages", make_io(r_pg, 1024 * 4)}, {"q_cos", make_io(r_qc, 8 * 32 * 2)}, {"q_sin", make_io(r_qs, 8 * 32 * 2)},
                        {"index_cos", make_io(r_ic, 4 * 32 * 2)}, {"index_sin", make_io(r_is, 4 * 32 * 2)}, {"cos_block_base", make_io(r_cbb, 4)},
                        {"gdn_state", make_io(r_gs, SZ_GS)}, {"gdn_conv", make_io(r_gc, SZ_GC)}, {"ple_state", make_io(r_ps, SZ_PLE)},
                        {"qsa_cache", make_io(qsa_cache, SZ_QC_DECL)}, {"qsa_index_cache", make_io(qsa_idx, SZ_QI_DECL)}, {"qsa_raw_tail", make_io(qsa_tail, SZ_QT_DECL)},
                        {"prev_k_bank", make_io(r_pk, SZ_DK)}, {"prev_u_bank", make_io(r_pu, SZ_DU)},
                        {"prev_g_bank", make_io(r_pgb, SZ_DG)}, {"prev_conv_bank", make_io(r_pc, SZ_DC)},
                    }, {
                        {"argmax_ids_out", make_io(r_aid, 8 * 4)}, {"argmax_vals_out", make_io(r_aval, 8 * 4)},
                        {"ctx_raw_out", make_io(r_ctx, 8 * 2048 * 2)}, {"h_final_out", make_io(r_hfin, 8 * 2048 * 2)},
                        {"ple_norm_out", make_io(r_pout, 8 * 8192 * 2)}, {"qsa_tail_rows_out", make_io(r_tout, 8 * 10 * 4 * 128 * 2)},
                        {"out_k_bank", make_io(r_ok, SZ_DK)}, {"out_u_bank", make_io(r_ou, SZ_DU)},
                        {"out_g_bank", make_io(r_og, SZ_DG)}, {"out_conv_bank", make_io(r_oc, SZ_DC)},
                    });
                    k_v8.run_ms(); r_aid.invalidate(0, r_aid.size); r_hfin.invalidate(0, r_hfin.size); r_ctx.invalidate(0, r_ctx.size);
                    double hc = cosine_bf16(r1_hf8.data() + s * 4 * 2048, (uint16_t *) r_hfin.vir, 4 * 2048);
                    double cc = cosine_bf16(r1_ctx8.data() + s * 4 * 2048, (uint16_t *) r_ctx.vir, 4 * 2048);
                    int eq = 0; for (int r = 0; r < 4; ++r) if (r1_aid8[s * 4 + r] == ((int32_t *) r_aid.vir)[r]) eq++;
                    bool ok = (hc >= 0.970 && cc >= 0.995 && eq >= 3);
                    if (!ok) all_pass = false;
                    printf("  ALL-SPARSE slot[%d](pos=%d): h=%.6f ctx=%.6f eq=%d/4 %s\n", s, c0, hc, cc, eq, ok ? "PASS" : "FAIL");
                }
            }

            // Latency sweep S = 1, 2, 4, 6, 8 at ctx = 64, 1024, 4096 (all vr=4, nprev=3)
            for (int ctx_len : {64, 1024, 4096}) {
                for (int s = 0; s < 8; ++s) {
                    ((int32_t *) v_sids.vir)[s] = s;
                    ((int32_t *) v_np.vir)[s] = 3;
                    ((float *)   v_sa.vir)[s] = 1.0f;
                    ((int32_t *) v_vr.vir)[s] = 4;
                    ((int32_t *) v_pdel.vir)[s] = s * 2;
                    ((int32_t *) v_odel.vir)[s] = s * 2 + 1;
                    ((int32_t *) v_kvl.vir)[s] = ctx_len + 4;
                    ((int32_t *) v_cloc.vir)[s * 2 + 0] = ctx_len / 256;
                    ((int32_t *) v_cloc.vir)[s * 2 + 1] = ctx_len % 256;
                    ((int32_t *) v_cbb.vir)[s] = ctx_len / 4;
                    for (int r = 0; r < 4; ++r) ((int32_t *) v_pos.vir)[s * 4 + r] = ctx_len + r;
                    for (int p = 0; p < 1024; ++p) ((int32_t *) v_pg.vir)[s * 1024 + p] = s * 32 + (p % 32);
                }
                for (CmmBuf * b : {&v_sids, &v_np, &v_sa, &v_vr, &v_pdel, &v_odel, &v_pos, &v_kvl, &v_cloc, &v_pg, &v_cbb})
                    b->flush(0, b->size);
                for (int S : {1, 2, 4, 6, 8}) {
                    *(int32_t *) v_as.vir = S; v_as.flush(0, 4);
                    k_v8x4.run_ms();
                    double sum = 0;
                    for (int it = 0; it < 5; ++it) sum += k_v8x4.run_ms();
                    double avg = sum / 5.0;
                    printf("  LATENCY verify_8x4 ctx=%4d S=%d (vr=4): %.2f ms (%.2f ms/slot)\n",
                           ctx_len, S, avg, avg / S);
                }
            }
        }
    }

    AX_ENGINE_Deinit();
    AX_SYS_Deinit();
    printf("\nOVERALL RESULT: %s\n", all_pass ? "ALL_PASS" : "FAILED");
    return all_pass ? 0 : 1;
}
