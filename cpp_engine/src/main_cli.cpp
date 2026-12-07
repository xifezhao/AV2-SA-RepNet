#include "av2_repnet_int.hpp"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 11) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.av2rep> <in.yuv> <s_cont.bin> <s_cat.bin> <out.yuv>"
                  << " <H> <W> <b_tile (0=full)> <r_halo> <k_y> [k_cb] [k_cr]\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string yuv_in_path = argv[2];
    const std::string scont_path = argv[3];
    const std::string scat_path = argv[4];
    const std::string yuv_out_path = argv[5];
    const int32_t H = std::atoi(argv[6]);
    const int32_t W = std::atoi(argv[7]);
    const int32_t b_tile = std::atoi(argv[8]);
    const int32_t r_halo = std::atoi(argv[9]);
    const int32_t k_y = std::atoi(argv[10]);
    const int32_t k_cb = (argc > 11) ? std::atoi(argv[11]) : k_y;
    const int32_t k_cr = (argc > 12) ? std::atoi(argv[12]) : k_y;

    av2rep::ModelInt model;
    if (!av2rep::load_av2rep_binary(model_path, model)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 2;
    }

    const size_t y_sz = static_cast<size_t>(H) * W;
    const size_t uv_sz = static_cast<size_t>(H / 2) * (W / 2);
    const size_t hw4 = static_cast<size_t>(H / 4) * (W / 4);

    std::vector<uint16_t> y_in(y_sz), cb_in(uv_sz), cr_in(uv_sz);
    std::vector<uint16_t> y_out(y_sz), cb_out(uv_sz), cr_out(uv_sz);
    std::vector<int8_t> s_cont(8 * hw4);
    std::vector<int32_t> s_cat(6 * hw4);

    {
        std::ifstream f(yuv_in_path, std::ios::binary);
        f.read(reinterpret_cast<char*>(y_in.data()), y_sz * sizeof(uint16_t));
        f.read(reinterpret_cast<char*>(cb_in.data()), uv_sz * sizeof(uint16_t));
        f.read(reinterpret_cast<char*>(cr_in.data()), uv_sz * sizeof(uint16_t));
    }
    {
        std::ifstream f(scont_path, std::ios::binary);
        f.read(reinterpret_cast<char*>(s_cont.data()), s_cont.size() * sizeof(int8_t));
    }
    {
        std::ifstream f(scat_path, std::ios::binary);
        f.read(reinterpret_cast<char*>(s_cat.data()), s_cat.size() * sizeof(int32_t));
    }

    av2rep::InferenceTelemetry tel;
    if (b_tile <= 0) {
        av2rep::infer_full_frame(
            model, H, W, y_in.data(), cb_in.data(), cr_in.data(),
            s_cont.data(), s_cat.data(), 1, k_y, k_cb, k_cr,
            y_out.data(), cb_out.data(), cr_out.data(), tel);
    } else {
        av2rep::infer_tiled(
            model, H, W, b_tile, r_halo, y_in.data(), cb_in.data(), cr_in.data(),
            s_cont.data(), s_cat.data(), 1, k_y, k_cb, k_cr,
            y_out.data(), cb_out.data(), cr_out.data(), tel);
    }

    {
        std::ofstream f(yuv_out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(y_out.data()), y_sz * sizeof(uint16_t));
        f.write(reinterpret_cast<const char*>(cb_out.data()), uv_sz * sizeof(uint16_t));
        f.write(reinterpret_cast<const char*>(cr_out.data()), uv_sz * sizeof(uint16_t));
    }

    // Compute MD5 over contiguous 10-bit 4:2:0 YUV frame
    std::vector<uint8_t> raw((y_sz + 2 * uv_sz) * sizeof(uint16_t));
    std::memcpy(raw.data(), y_out.data(), y_sz * sizeof(uint16_t));
    std::memcpy(raw.data() + y_sz * sizeof(uint16_t), cb_out.data(), uv_sz * sizeof(uint16_t));
    std::memcpy(raw.data() + (y_sz + uv_sz) * sizeof(uint16_t), cr_out.data(), uv_sz * sizeof(uint16_t));
    const std::string md5 = av2rep::compute_md5_hex(raw.data(), raw.size());

    std::cout << "{\"md5\":\"" << md5
              << "\",\"peak_acc_abs\":" << tel.peak_acc_abs
              << ",\"elapsed_ms\":" << tel.elapsed_ms << "}\n";
    return 0;
}
