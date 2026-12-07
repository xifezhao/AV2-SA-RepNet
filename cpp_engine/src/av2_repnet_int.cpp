#include "av2_repnet_int.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

namespace av2rep {

static constexpr int32_t AV2REP_MAGIC = 0x52325641;  // 'AV2R'

static inline int32_t reflect_idx(int32_t idx, int32_t size) {
    if (size <= 1) return 0;
    while (idx < 0 || idx >= size) {
        if (idx < 0) idx = -idx;
        if (idx >= size) idx = 2 * size - 2 - idx;
    }
    return idx;
}

static inline int64_t abs64(int64_t v) { return v < 0 ? -v : v; }

static bool read_conv(std::ifstream& ifs, ConvParamsInt& conv,
                      int32_t c_out, int32_t c_in_pg, int32_t kh, int32_t kw, int32_t groups) {
    conv.c_out = c_out;
    conv.c_in_per_group = c_in_pg;
    conv.kh = kh;
    conv.kw = kw;
    conv.groups = groups;
    const size_t w_sz = static_cast<size_t>(c_out) * c_in_pg * kh * kw;
    conv.w.resize(w_sz);
    conv.b.resize(static_cast<size_t>(c_out));
    conv.ds.resize(static_cast<size_t>(c_out));
    ifs.read(reinterpret_cast<char*>(conv.w.data()), w_sz * sizeof(int8_t));
    ifs.read(reinterpret_cast<char*>(conv.b.data()), c_out * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(conv.ds.data()), c_out * sizeof(int32_t));
    return static_cast<bool>(ifs);
}

bool load_av2rep_binary(const std::string& path, ModelInt& m) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    int32_t hdr[9] = {0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != AV2REP_MAGIC || hdr[1] != 1) return false;

    m.C = hdr[2];
    m.N = hdr[3];
    m.C_s = hdr[4];
    m.bit_depth = hdr[5];
    m.s_syn_in = hdr[6];
    m.s_tail = hdr[7];
    m.use_syntax = (hdr[8] != 0);

    if (m.use_syntax) {
        for (int j = 0; j < 6; ++j) {
            const size_t sz = static_cast<size_t>(ModelInt::EMB_VOCAB[j]) * ModelInt::EMB_DIM[j];
            m.emb[j].resize(sz);
            ifs.read(reinterpret_cast<char*>(m.emb[j].data()), sz * sizeof(int8_t));
        }
        if (!read_conv(ifs, m.syn_conv1, m.C_s, 16, 3, 3, 1)) return false;
        if (!read_conv(ifs, m.syn_conv2, m.C_s, m.C_s, 3, 3, 1)) return false;
    }

    if (!read_conv(ifs, m.stem, m.C, 6, 3, 3, 1)) return false;

    m.blocks.resize(static_cast<size_t>(m.N));
    for (int32_t idx = 0; idx < m.N; ++idx) {
        auto& blk = m.blocks[idx];
        if (!read_conv(ifs, blk.dw, m.C, 1, 3, 3, m.C)) return false;
        if (!read_conv(ifs, blk.pw1, 2 * m.C, m.C, 1, 1, 1)) return false;
        int32_t sg[2] = {0};
        ifs.read(reinterpret_cast<char*>(sg), sizeof(sg));
        blk.s_u = sg[0];
        blk.s_g = sg[1];

        blk.use_sft = m.use_syntax && (((idx + 1) % 2) == 0);
        if (blk.use_sft) {
            int32_t sf[2] = {0};
            ifs.read(reinterpret_cast<char*>(sf), sizeof(sf));
            blk.s_gam = sf[0];
            blk.s_sft_out = sf[1];
            if (!read_conv(ifs, blk.sft_gam, m.C, m.C_s, 1, 1, 1)) return false;
            if (!read_conv(ifs, blk.sft_bet, m.C, m.C_s, 1, 1, 1)) return false;
        }
        if (!read_conv(ifs, blk.pw2, m.C, m.C, 1, 1, 1)) return false;
    }

    if (!read_conv(ifs, m.tail, 6, m.C, 3, 3, 1)) return false;
    return static_cast<bool>(ifs);
}

static void conv2d_int32(
    const int32_t* x, int32_t c_in, int32_t H, int32_t W,
    const ConvParamsInt& conv, int32_t b_out, bool relu_out,
    int32_t* y, int64_t& peak_acc) {
    const int32_t pad_h = conv.kh / 2;
    const int32_t pad_w = conv.kw / 2;
    const int32_t hw = H * W;

    if (conv.groups == c_in && conv.groups == conv.c_out) {
        // Depthwise 3x3 convolution
        for (int32_t c = 0; c < conv.c_out; ++c) {
            const int8_t* wc = conv.w.data() + c * conv.kh * conv.kw;
            const int32_t bc = conv.b[c];
            const int32_t ds = conv.ds[c];
            const int64_t half = (ds > 0) ? (static_cast<int64_t>(1) << (ds - 1)) : 0;
            const int32_t* xc = x + c * hw;
            int32_t* yc = y + c * hw;

            for (int32_t r = 0; r < H; ++r) {
                for (int32_t col = 0; col < W; ++col) {
                    int32_t acc = bc;
                    for (int32_t ky = 0; ky < conv.kh; ++ky) {
                        const int32_t rr = reflect_idx(r + ky - pad_h, H);
                        for (int32_t kx = 0; kx < conv.kw; ++kx) {
                            const int32_t cc = reflect_idx(col + kx - pad_w, W);
                            acc += static_cast<int32_t>(wc[ky * conv.kw + kx]) * xc[rr * W + cc];
                        }
                    }
                    const int64_t mag = abs64(static_cast<int64_t>(acc) + half);
                    if (mag > peak_acc) peak_acc = mag;
                    int32_t out_v = r_shift_int32(acc, ds, b_out);
                    if (relu_out && out_v < 0) out_v = 0;
                    yc[r * W + col] = out_v;
                }
            }
        }
    } else if (conv.kh == 1 && conv.kw == 1) {
        // Pointwise 1x1 convolution
        for (int32_t c = 0; c < conv.c_out; ++c) {
            const int8_t* wc = conv.w.data() + c * c_in;
            const int32_t bc = conv.b[c];
            const int32_t ds = conv.ds[c];
            const int64_t half = (ds > 0) ? (static_cast<int64_t>(1) << (ds - 1)) : 0;
            int32_t* yc = y + c * hw;

            for (int32_t pos = 0; pos < hw; ++pos) {
                int32_t acc = bc;
                for (int32_t ic = 0; ic < c_in; ++ic) {
                    acc += static_cast<int32_t>(wc[ic]) * x[ic * hw + pos];
                }
                const int64_t mag = abs64(static_cast<int64_t>(acc) + half);
                if (mag > peak_acc) peak_acc = mag;
                int32_t out_v = r_shift_int32(acc, ds, b_out);
                if (relu_out && out_v < 0) out_v = 0;
                yc[pos] = out_v;
            }
        }
    } else {
        // Standard 3x3 convolution (Stem, Tail, Syntax Conv1/2)
        for (int32_t c = 0; c < conv.c_out; ++c) {
            const int8_t* wc = conv.w.data() + c * c_in * conv.kh * conv.kw;
            const int32_t bc = conv.b[c];
            const int32_t ds = conv.ds[c];
            const int64_t half = (ds > 0) ? (static_cast<int64_t>(1) << (ds - 1)) : 0;
            int32_t* yc = y + c * hw;

            for (int32_t r = 0; r < H; ++r) {
                for (int32_t col = 0; col < W; ++col) {
                    int32_t acc = bc;
                    for (int32_t ic = 0; ic < c_in; ++ic) {
                        const int32_t* xic = x + ic * hw;
                        const int8_t* wic = wc + ic * conv.kh * conv.kw;
                        for (int32_t ky = 0; ky < conv.kh; ++ky) {
                            const int32_t rr = reflect_idx(r + ky - pad_h, H);
                            for (int32_t kx = 0; kx < conv.kw; ++kx) {
                                const int32_t cc = reflect_idx(col + kx - pad_w, W);
                                acc += static_cast<int32_t>(wic[ky * conv.kw + kx]) * xic[rr * W + cc];
                            }
                        }
                    }
                    const int64_t mag = abs64(static_cast<int64_t>(acc) + half);
                    if (mag > peak_acc) peak_acc = mag;
                    int32_t out_v = r_shift_int32(acc, ds, b_out);
                    if (relu_out && out_v < 0) out_v = 0;
                    yc[r * W + col] = out_v;
                }
            }
        }
    }
}

void infer_full_frame(
    const ModelInt& m,
    int32_t H, int32_t W,
    const uint16_t* y_in, const uint16_t* cb_in, const uint16_t* cr_in,
    const int8_t* s_cont_int, const int32_t* s_cat,
    int32_t eta_t, int32_t k_y, int32_t k_cb, int32_t k_cr,
    uint16_t* y_out, uint16_t* cb_out, uint16_t* cr_out,
    InferenceTelemetry& telemetry) {
    const auto t0 = std::chrono::steady_clock::now();
    int64_t peak_acc = 0;

    const int32_t H2 = H / 2, W2 = W / 2, hw2 = H2 * W2;
    const int32_t H4 = H / 4, W4 = W / 4, hw4 = H4 * W4;

    // 1. Space-to-Depth U_2 on integer luma + native chroma -> X_t (6 x H/2 x W/2)
    std::vector<int32_t> x_int(6 * hw2);
    for (int32_t u = 0; u < H2; ++u) {
        for (int32_t v = 0; v < W2; ++v) {
            const int32_t p = u * W2 + v;
            x_int[0 * hw2 + p] = static_cast<int32_t>(y_in[(2 * u + 0) * W + (2 * v + 0)]);
            x_int[1 * hw2 + p] = static_cast<int32_t>(y_in[(2 * u + 0) * W + (2 * v + 1)]);
            x_int[2 * hw2 + p] = static_cast<int32_t>(y_in[(2 * u + 1) * W + (2 * v + 0)]);
            x_int[3 * hw2 + p] = static_cast<int32_t>(y_in[(2 * u + 1) * W + (2 * v + 1)]);
            x_int[4 * hw2 + p] = static_cast<int32_t>(cb_in[p]);
            x_int[5 * hw2 + p] = static_cast<int32_t>(cr_in[p]);
        }
    }

    // 2. Quarter-resolution syntax encoder
    std::vector<int32_t> e_s;
    if (m.use_syntax) {
        std::vector<int32_t> s_t(16 * hw4);
        for (int32_t c = 0; c < 8; ++c) {
            for (int32_t p = 0; p < hw4; ++p) {
                s_t[c * hw4 + p] = static_cast<int32_t>(s_cont_int[c * hw4 + p]);
            }
        }
        int32_t ch_off = 8;
        for (int j = 0; j < 6; ++j) {
            const int32_t dim = ModelInt::EMB_DIM[j];
            for (int32_t p = 0; p < hw4; ++p) {
                const int32_t idx = s_cat[j * hw4 + p];
                for (int32_t d = 0; d < dim; ++d) {
                    s_t[(ch_off + d) * hw4 + p] = static_cast<int32_t>(m.emb[j][idx * dim + d]);
                }
            }
            ch_off += dim;
        }
        std::vector<int32_t> syn_h1(m.C_s * hw4);
        e_s.resize(m.C_s * hw4);
        conv2d_int32(s_t.data(), 16, H4, W4, m.syn_conv1, 8, true, syn_h1.data(), peak_acc);
        conv2d_int32(syn_h1.data(), m.C_s, H4, W4, m.syn_conv2, 8, true, e_s.data(), peak_acc);
    }

    // 3. Stem 3x3 (W8A16 -> INT16)
    std::vector<int32_t> f_int(m.C * hw2);
    conv2d_int32(x_int.data(), 6, H2, W2, m.stem, 16, false, f_int.data(), peak_acc);

    // 4. N cascaded AV2-RepBlocks
    std::vector<int32_t> h_dw(m.C * hw2);
    std::vector<int32_t> u_int(2 * m.C * hw2);
    std::vector<int32_t> g_int(m.C * hw2);
    std::vector<int32_t> delta_f(m.C * hw2);
    std::vector<int32_t> gam_low, bet_low;
    if (m.use_syntax) {
        gam_low.resize(m.C * hw4);
        bet_low.resize(m.C * hw4);
    }

    for (int32_t idx = 0; idx < m.N; ++idx) {
        const auto& blk = m.blocks[idx];
        conv2d_int32(f_int.data(), m.C, H2, W2, blk.dw, 8, false, h_dw.data(), peak_acc);
        conv2d_int32(h_dw.data(), m.C, H2, W2, blk.pw1, 8, false, u_int.data(), peak_acc);

        // Eq. (30): SimpleGate INT8 x INT8 -> INT16
        const int32_t ds_sg = 2 * blk.s_u - blk.s_g;
        for (int32_t c = 0; c < m.C; ++c) {
            const int32_t* u1 = u_int.data() + c * hw2;
            const int32_t* u2 = u_int.data() + (c + m.C) * hw2;
            int32_t* gc = g_int.data() + c * hw2;
            for (int32_t p = 0; p < hw2; ++p) {
                gc[p] = r_shift_int32(u1[p] * u2[p], ds_sg, 16);
            }
        }

        // Eqs. (31)-(32): Even-block SFT modulation with INT32 product-domain bias
        if (blk.use_sft) {
            conv2d_int32(e_s.data(), m.C_s, H4, W4, blk.sft_gam, 8, false, gam_low.data(), peak_acc);
            conv2d_int32(e_s.data(), m.C_s, H4, W4, blk.sft_bet, 29, false, bet_low.data(), peak_acc);
            const int32_t one_s = static_cast<int32_t>(1) << blk.s_gam;
            const int32_t ds_sft = blk.s_gam + blk.s_g - blk.s_sft_out;
            const int64_t half = (ds_sft > 0) ? (static_cast<int64_t>(1) << (ds_sft - 1)) : 0;

            for (int32_t c = 0; c < m.C; ++c) {
                int32_t* gc = g_int.data() + c * hw2;
                const int32_t* gl = gam_low.data() + c * hw4;
                const int32_t* bl = bet_low.data() + c * hw4;
                for (int32_t u = 0; u < H2; ++u) {
                    const int32_t u4 = u >> 1;
                    for (int32_t v = 0; v < W2; ++v) {
                        const int32_t v4 = v >> 1;
                        const int32_t p4 = u4 * W4 + v4;
                        const int32_t p2 = u * W2 + v;
                        const int32_t acc = (one_s + gl[p4]) * gc[p2] + bl[p4];
                        const int64_t mag = abs64(static_cast<int64_t>(acc) + half);
                        if (mag > peak_acc) peak_acc = mag;
                        gc[p2] = r_shift_int32(acc, ds_sft, 16);
                    }
                }
            }
        }

        // PW2 (W8A16 -> INT16) + Saturated Residual Highway Addition
        conv2d_int32(g_int.data(), m.C, H2, W2, blk.pw2, 16, false, delta_f.data(), peak_acc);
        for (size_t i = 0; i < f_int.size(); ++i) {
            int32_t sum = f_int[i] + delta_f[i];
            if (sum < -32768) sum = -32768;
            if (sum > 32767) sum = 32767;
            f_int[i] = sum;
        }
    }

    // 5. Tail 3x3 (W8A16 -> INT16)
    std::vector<int32_t> dx_int(6 * hw2);
    conv2d_int32(f_int.data(), m.C, H2, W2, m.tail, 16, false, dx_int.data(), peak_acc);

    // 6. Eq. (33): U_2^-1 + Exact 2^B Dyadic Residual Scaling & Clamping
    const int32_t max_px = (1 << m.bit_depth) - 1;
    const int32_t ds_out = m.s_tail - m.bit_depth + 3;
    const int32_t b_res = m.bit_depth + 1;

    if (eta_t == 0) {
        std::memcpy(y_out, y_in, static_cast<size_t>(H) * W * sizeof(uint16_t));
        std::memcpy(cb_out, cb_in, static_cast<size_t>(hw2) * sizeof(uint16_t));
        std::memcpy(cr_out, cr_in, static_cast<size_t>(hw2) * sizeof(uint16_t));
    } else {
        auto clamp_px = [max_px](int32_t v) -> uint16_t {
            if (v < 0) return 0;
            if (v > max_px) return static_cast<uint16_t>(max_px);
            return static_cast<uint16_t>(v);
        };
        for (int32_t u = 0; u < H2; ++u) {
            for (int32_t v = 0; v < W2; ++v) {
                const int32_t p = u * W2 + v;
                const int32_t r00 = r_shift_int32(k_y * dx_int[0 * hw2 + p], ds_out, b_res);
                const int32_t r01 = r_shift_int32(k_y * dx_int[1 * hw2 + p], ds_out, b_res);
                const int32_t r10 = r_shift_int32(k_y * dx_int[2 * hw2 + p], ds_out, b_res);
                const int32_t r11 = r_shift_int32(k_y * dx_int[3 * hw2 + p], ds_out, b_res);
                y_out[(2 * u + 0) * W + (2 * v + 0)] = clamp_px(static_cast<int32_t>(y_in[(2 * u + 0) * W + (2 * v + 0)]) + r00);
                y_out[(2 * u + 0) * W + (2 * v + 1)] = clamp_px(static_cast<int32_t>(y_in[(2 * u + 0) * W + (2 * v + 1)]) + r01);
                y_out[(2 * u + 1) * W + (2 * v + 0)] = clamp_px(static_cast<int32_t>(y_in[(2 * u + 1) * W + (2 * v + 0)]) + r10);
                y_out[(2 * u + 1) * W + (2 * v + 1)] = clamp_px(static_cast<int32_t>(y_in[(2 * u + 1) * W + (2 * v + 1)]) + r11);

                const int32_t rcb = r_shift_int32(k_cb * dx_int[4 * hw2 + p], ds_out, b_res);
                const int32_t rcr = r_shift_int32(k_cr * dx_int[5 * hw2 + p], ds_out, b_res);
                cb_out[p] = clamp_px(static_cast<int32_t>(cb_in[p]) + rcb);
                cr_out[p] = clamp_px(static_cast<int32_t>(cr_in[p]) + rcr);
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    telemetry.peak_acc_abs = peak_acc;
    telemetry.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void infer_tiled(
    const ModelInt& m,
    int32_t H, int32_t W,
    int32_t b_tile, int32_t r_halo,
    const uint16_t* y_in, const uint16_t* cb_in, const uint16_t* cr_in,
    const int8_t* s_cont_int, const int32_t* s_cat,
    int32_t eta_t, int32_t k_y, int32_t k_cb, int32_t k_cr,
    uint16_t* y_out, uint16_t* cb_out, uint16_t* cr_out,
    InferenceTelemetry& telemetry) {
    // Round halo up to multiple of 4 for 4x4 MI syntax grid alignment
    const int32_t halo4 = ((r_halo + 3) / 4) * 4;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t peak_acc = 0;

    const int32_t W2 = W / 2;
    const int32_t H4 = H / 4, W4 = W / 4;

    for (int32_t ty = 0; ty < H; ty += b_tile) {
        const int32_t ty_end = std::min(H, ty + b_tile);
        const int32_t ey0 = std::max(0, ty - halo4);
        const int32_t ey1 = std::min(H, ty_end + halo4);
        const int32_t th = ey1 - ey0;

        for (int32_t tx = 0; tx < W; tx += b_tile) {
            const int32_t tx_end = std::min(W, tx + b_tile);
            const int32_t ex0 = std::max(0, tx - halo4);
            const int32_t ex1 = std::min(W, tx_end + halo4);
            const int32_t tw = ex1 - ex0;

            const int32_t th2 = th / 2, tw2 = tw / 2;
            const int32_t th4 = th / 4, tw4 = tw / 4;

            std::vector<uint16_t> ty_in(th * tw), tcb_in(th2 * tw2), tcr_in(th2 * tw2);
            std::vector<uint16_t> ty_out(th * tw), tcb_out(th2 * tw2), tcr_out(th2 * tw2);
            std::vector<int8_t> ts_cont(8 * th4 * tw4);
            std::vector<int32_t> ts_cat(6 * th4 * tw4);

            for (int32_t r = 0; r < th; ++r) {
                std::memcpy(&ty_in[r * tw], &y_in[(ey0 + r) * W + ex0], tw * sizeof(uint16_t));
            }
            for (int32_t r = 0; r < th2; ++r) {
                std::memcpy(&tcb_in[r * tw2], &cb_in[(ey0 / 2 + r) * W2 + ex0 / 2], tw2 * sizeof(uint16_t));
                std::memcpy(&tcr_in[r * tw2], &cr_in[(ey0 / 2 + r) * W2 + ex0 / 2], tw2 * sizeof(uint16_t));
            }
            for (int32_t c = 0; c < 8; ++c) {
                for (int32_t r = 0; r < th4; ++r) {
                    std::memcpy(
                        &ts_cont[(c * th4 + r) * tw4],
                        &s_cont_int[(c * H4 + (ey0 / 4 + r)) * W4 + ex0 / 4],
                        tw4 * sizeof(int8_t));
                }
            }
            for (int32_t c = 0; c < 6; ++c) {
                for (int32_t r = 0; r < th4; ++r) {
                    std::memcpy(
                        &ts_cat[(c * th4 + r) * tw4],
                        &s_cat[(c * H4 + (ey0 / 4 + r)) * W4 + ex0 / 4],
                        tw4 * sizeof(int32_t));
                }
            }

            InferenceTelemetry sub_tel;
            infer_full_frame(
                m, th, tw,
                ty_in.data(), tcb_in.data(), tcr_in.data(),
                ts_cont.data(), ts_cat.data(),
                eta_t, k_y, k_cb, k_cr,
                ty_out.data(), tcb_out.data(), tcr_out.data(),
                sub_tel);
            if (sub_tel.peak_acc_abs > peak_acc) peak_acc = sub_tel.peak_acc_abs;

            // Write back strictly the core [ty..ty_end) x [tx..tx_end)
            const int32_t oy = ty - ey0;
            const int32_t ox = tx - ex0;
            const int32_t ch = ty_end - ty;
            const int32_t cw = tx_end - tx;
            for (int32_t r = 0; r < ch; ++r) {
                std::memcpy(&y_out[(ty + r) * W + tx], &ty_out[(oy + r) * tw + ox], cw * sizeof(uint16_t));
            }
            for (int32_t r = 0; r < ch / 2; ++r) {
                std::memcpy(&cb_out[(ty / 2 + r) * W2 + tx / 2], &tcb_out[(oy / 2 + r) * tw2 + ox / 2], (cw / 2) * sizeof(uint16_t));
                std::memcpy(&cr_out[(ty / 2 + r) * W2 + tx / 2], &tcr_out[(oy / 2 + r) * tw2 + ox / 2], (cw / 2) * sizeof(uint16_t));
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    telemetry.peak_acc_abs = peak_acc;
    telemetry.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// RFC 1321 MD5 implementation (zero external library dependency)
std::string compute_md5_hex(const uint8_t* data, size_t len) {
    static const uint32_t s[64] = {
        7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
        5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
        4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
        6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21
    };
    static const uint32_t K[64] = {
        0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
        0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
        0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
        0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
        0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
        0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
        0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
        0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391
    };

    uint32_t a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
    const size_t new_len = ((len + 8) / 64 + 1) * 64;
    std::vector<uint8_t> msg(new_len, 0);
    std::memcpy(msg.data(), data, len);
    msg[len] = 0x80;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8;
    std::memcpy(msg.data() + new_len - 8, &bit_len, 8);

    auto left_rot = [](uint32_t x, uint32_t c) { return (x << c) | (x >> (32 - c)); };

    for (size_t offset = 0; offset < new_len; offset += 64) {
        uint32_t M[16];
        std::memcpy(M, msg.data() + offset, 64);
        uint32_t A = a0, B = b0, C = c0, D = d0;
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t F = 0, g = 0;
            if (i < 16) { F = (B & C) | ((~B) & D); g = i; }
            else if (i < 32) { F = (D & B) | ((~D) & C); g = (5 * i + 1) % 16; }
            else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
            else { F = C ^ (B | (~D)); g = (7 * i) % 16; }
            F = F + A + K[i] + M[g];
            A = D; D = C; C = B;
            B = B + left_rot(F, s[i]);
        }
        a0 += A; b0 += B; c0 += C; d0 += D;
    }

    uint32_t digest[4] = {a0, b0, c0, d0};
    char hex[33];
    const uint8_t* p = reinterpret_cast<const uint8_t*>(digest);
    for (int i = 0; i < 16; ++i) std::snprintf(hex + 2 * i, 3, "%02x", p[i]);
    hex[32] = '\0';
    return std::string(hex);
}

}  // namespace av2rep
