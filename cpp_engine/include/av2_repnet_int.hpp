#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace av2rep {

// Pure two's-complement integer model (ZERO floating-point ops, ZERO <cmath>).

struct ConvParamsInt {
    int32_t c_out = 0;
    int32_t c_in_per_group = 0;
    int32_t kh = 0;
    int32_t kw = 0;
    int32_t groups = 1;
    std::vector<int8_t> w;
    std::vector<int32_t> b;
    std::vector<int32_t> ds;
};

struct BlockParamsInt {
    ConvParamsInt dw;
    ConvParamsInt pw1;
    int32_t s_u = 0;
    int32_t s_g = 0;
    bool use_sft = false;
    int32_t s_gam = 0;
    int32_t s_sft_out = 0;
    ConvParamsInt sft_gam;
    ConvParamsInt sft_bet;
    ConvParamsInt pw2;
};

struct ModelInt {
    int32_t C = 0;
    int32_t N = 0;
    int32_t C_s = 16;
    int32_t bit_depth = 10;
    int32_t s_syn_in = 0;
    int32_t s_tail = 0;
    bool use_syntax = true;

    // Table I: 6 categorical embedding tables (int8)
    std::vector<int8_t> emb[6];
    static constexpr int32_t EMB_VOCAB[6] = {22, 22, 19, 16, 7, 4};
    static constexpr int32_t EMB_DIM[6]   = {2, 1, 1, 1, 2, 1};

    ConvParamsInt syn_conv1;
    ConvParamsInt syn_conv2;
    ConvParamsInt stem;
    std::vector<BlockParamsInt> blocks;
    ConvParamsInt tail;
};

struct InferenceTelemetry {
    int64_t peak_acc_abs = 0;
    double elapsed_ms = 0.0;
};

// Eq. (28): Deterministic, saturation-safe three-branch bit-shift operator R_shift(z, ds, b_out)
inline int32_t r_shift_int32(int32_t z, int32_t ds, int32_t b_out) {
    const int32_t q_min = -(1 << (b_out - 1));
    const int32_t q_max = (1 << (b_out - 1)) - 1;
    if (ds > 0) {
        const int32_t half = static_cast<int32_t>(1) << (ds - 1);
        const int32_t shifted = (z + half) >> ds;
        if (shifted < q_min) return q_min;
        if (shifted > q_max) return q_max;
        return shifted;
    } else if (ds == 0) {
        if (z < q_min) return q_min;
        if (z > q_max) return q_max;
        return z;
    } else {
        const int32_t shift_l = -ds;
        // Exact integer ceiling/floor of q_min / 2^shift_l and q_max / 2^shift_l
        // For negative q_min = -2^(b_out-1), arithmetic right shift gives floor;
        // ceil(q_min / 2^shift_l) = -((-q_min) >> shift_l)
        const int32_t pre_min = -((-q_min) >> shift_l);
        const int32_t pre_max = q_max >> shift_l;
        int32_t c = z;
        if (c < pre_min) c = pre_min;
        if (c > pre_max) c = pre_max;
        return c << shift_l;
    }
}

bool load_av2rep_binary(const std::string& path, ModelInt& model);

// Full-frame bit-exact inference
void infer_full_frame(
    const ModelInt& model,
    int32_t H, int32_t W,
    const uint16_t* y_in, const uint16_t* cb_in, const uint16_t* cr_in,
    const int8_t* s_cont_int, const int32_t* s_cat,
    int32_t eta_t, int32_t k_y, int32_t k_cb, int32_t k_cr,
    uint16_t* y_out, uint16_t* cb_out, uint16_t* cr_out,
    InferenceTelemetry& telemetry);

// Tiled inference (B_tile in {64, 128, 256}, configurable r_Halo e.g. 2N+6 or 10)
void infer_tiled(
    const ModelInt& model,
    int32_t H, int32_t W,
    int32_t b_tile, int32_t r_halo,
    const uint16_t* y_in, const uint16_t* cb_in, const uint16_t* cr_in,
    const int8_t* s_cont_int, const int32_t* s_cat,
    int32_t eta_t, int32_t k_y, int32_t k_cb, int32_t k_cr,
    uint16_t* y_out, uint16_t* cb_out, uint16_t* cr_out,
    InferenceTelemetry& telemetry);

// Self-contained RFC 1321 MD5 hex digest (no external OpenSSL dependency)
std::string compute_md5_hex(const uint8_t* data, size_t len);

}  // namespace av2rep
