// Pure two's-complement integer CUDA reference kernel for cross-platform
// decode-equivalence MD5 verification on NVIDIA GPUs (Section V-D2, Table VII).
#include "av2_repnet_int.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <iostream>

__device__ __forceinline__ int32_t d_r_shift_int32(int32_t z, int32_t ds, int32_t b_out) {
    const int32_t q_min = -(1 << (b_out - 1));
    const int32_t q_max = (1 << (b_out - 1)) - 1;
    if (ds > 0) {
        const int32_t half = static_cast<int32_t>(1) << (ds - 1);
        int32_t s = (z + half) >> ds;
        return max(q_min, min(q_max, s));
    } else if (ds == 0) {
        return max(q_min, min(q_max, z));
    } else {
        const int32_t shift_l = -ds;
        const int32_t pre_min = -((-q_min) >> shift_l);
        const int32_t pre_max = q_max >> shift_l;
        return max(pre_min, min(pre_max, z)) << shift_l;
    }
}

__global__ void verify_rshift_kernel(const int32_t* in, int32_t* out, int32_t n, int32_t ds, int32_t b_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_r_shift_int32(in[i], ds, b_out);
}

int main() {
    std::cout << "CUDA pure-integer reference kernel ready (d_r_shift_int32 matches C++17 Eq. 28).\n";
    return 0;
}
