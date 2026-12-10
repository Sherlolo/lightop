// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstring>

#include "../include/moe_gate_utils.cuh"

namespace at::native {
namespace {

using Bf16 = at::BFloat16;
constexpr int kQkvgInput = 7168;
constexpr int kQkvgOutput = 6144;
constexpr int kKdaOutputInput = 1536;
constexpr int kKdaOutput = 7168;
constexpr int kWave = 64;
constexpr int kWaveCount = 4;
constexpr int kTile = 16;
constexpr int kStep = 32;
constexpr int kKGroup = 8;

struct alignas(16) Fragment {
    half4_t low;
    half4_t high;
};

template <int K>
__global__ void pack_activation(const Bf16* input, Fragment* packed, int rows, int row_tiles) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= K / kStep * row_tiles * kWave) {
        return;
    }
    const int lane = index % kWave;
    const int row = index / kWave % row_tiles * kTile + lane % kTile;
    const int step = index / (row_tiles * kWave);
    const int group = lane / kTile;
    Fragment elem{};
    if (row < rows) {
        elem = *reinterpret_cast<const Fragment*>(input + row * K + step * kStep + group * 8);
    }
    packed[index] = elem;
}

template <int Rows, int ColumnTiles, int N, int K>
__global__ __launch_bounds__(kWaveCount * kWave, 2)
void decode_projection(const Fragment* __restrict__ activation,
                       const Fragment* __restrict__ weight,
                       Bf16* __restrict__ output) {
    constexpr int row_tiles = (Rows + kTile - 1) / kTile;
    constexpr int output_tiles = N / kTile;
    const int wave = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int output_tile = blockIdx.x * ColumnTiles;
    float4_t sums[ColumnTiles][row_tiles]{};

    #pragma unroll 2
    for (int round = 0; round < K / kStep / kWaveCount; ++round) {
        const int step = wave + round * kWaveCount;
        Fragment a[row_tiles];
        #pragma unroll
        for (int rm = 0; rm < row_tiles; ++rm) {
            a[rm] = activation[(step * row_tiles + rm) * kWave + lane];
        }
        #pragma unroll
        for (int cn = 0; cn < ColumnTiles; ++cn) {
            const int b_step = (step / kKGroup * output_tiles + output_tile + cn) * kKGroup
                + step % kKGroup;
            const auto b = weight[b_step * kWave + lane];
            #pragma unroll
            for (int rm = 0; rm < row_tiles; ++rm) {
                auto& sum = sums[cn][rm];
                builtin_amdgcn_mmac<false>(a[rm].low, b.low, sum);
                builtin_amdgcn_mmac<false>(a[rm].high, b.high, sum);
            }
        }
    }

    __shared__ float4_t partial[kWaveCount - 1][ColumnTiles][row_tiles][kWave];
    if (wave > 0) {
        #pragma unroll
        for (int cn = 0; cn < ColumnTiles; ++cn) {
            #pragma unroll
            for (int rm = 0; rm < row_tiles; ++rm) {
                partial[wave - 1][cn][rm][lane] = sums[cn][rm];
            }
        }
    }
    __syncthreads();

    if (wave == 0) {
        const int row16 = lane % kTile;
        const int col_group = lane / kTile;
        #pragma unroll
        for (int rm = 0; rm < row_tiles; ++rm) {
            const int row = rm * kTile + row16;
            if (row < Rows) {
                #pragma unroll
                for (int cn = 0; cn < ColumnTiles; ++cn) {
                    auto sum = sums[cn][rm];
                    #pragma unroll
                    for (int split = 0; split < kWaveCount - 1; ++split) {
                        sum += partial[split][cn][rm][lane];
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int column = (output_tile + cn) * kTile + col_group + i * 4;
                        output[row * N + column] = Bf16(sum[i]);
                    }
                }
            }
        }
    }
}

template <int Rows, int N, int K, int WideColumnTiles>
void launch_projection(const Tensor& packed_input, const Tensor& packed_weight, Tensor& output,
                 cudaStream_t stream) {
    constexpr int column_tiles = Rows <= 16 ? 1 : WideColumnTiles;
    static_assert(N % (kTile * column_tiles) == 0);
    constexpr int blocks = N / (kTile * column_tiles);
    decode_projection<Rows, column_tiles, N, K>
        <<<blocks, kWaveCount * kWave, 0, stream>>>(
            reinterpret_cast<const Fragment*>(packed_input.data_ptr<Bf16>()),
            reinterpret_cast<const Fragment*>(packed_weight.data_ptr<Bf16>()),
            output.data_ptr<Bf16>());
}

bool is_supported_device(const Tensor& tensor) {
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
    if (tensor.is_cuda()) {
        const auto* props = at::cuda::getDeviceProperties(tensor.get_device());
        return props->warpSize == kWave && std::strncmp(props->gcnArchName, "gfx938", 6) == 0;
    }
#endif
    return false;
}

template <int N, int K>
Tensor pack_weight(const Tensor& weight) {
    TORCH_CHECK(is_supported_device(weight) && weight.scalar_type() == at::kBFloat16
                && weight.is_contiguous() && weight.sizes() == IntArrayRef({N, K}),
                "Kimi decode weight must be contiguous BF16 [", N, ",", K, "] on gfx938");
    const c10::cuda::CUDAGuard guard(weight.device());
    // Group eight K steps so neighboring CTAs read neighboring weight tiles.
    return weight.view({N / kTile, kTile, K / (kStep * kKGroup), kKGroup, 4, 8})
        .permute({2, 0, 3, 4, 1, 5})
        .contiguous();
}

template <int N, int K, int WideColumnTiles, bool SupportsM48>
Tensor project(const Tensor& input, const Tensor& packed_weight) {
    TORCH_CHECK(is_supported_device(input) && input.scalar_type() == at::kBFloat16
                && input.is_contiguous() && input.dim() == 2 && input.size(1) == K,
                "Kimi decode input must be contiguous BF16 [M,", K, "] on gfx938");
    const int64_t rows = input.size(0);
    TORCH_CHECK(rows == 4 || rows == 6 || rows == 8 || rows == 12 || rows == 16
                || rows == 24 || rows == 32 || (SupportsM48 && rows == 48),
                "Kimi decode projection requires M in ",
                SupportsM48 ? "{4,6,8,12,16,24,32,48}" : "{4,6,8,12,16,24,32}");
    constexpr int kOuterGroups = K / (kStep * kKGroup);
    TORCH_CHECK(packed_weight.device() == input.device() && packed_weight.scalar_type() == at::kBFloat16
                && packed_weight.is_contiguous()
                && packed_weight.sizes() == IntArrayRef({kOuterGroups, N / kTile, kKGroup, 4, kTile, 8}),
                "Kimi decode projection expects the weight packed for that projection");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % alignof(Fragment) == 0
                && reinterpret_cast<uintptr_t>(packed_weight.data_ptr()) % alignof(Fragment) == 0,
                "Kimi decode input and packed weight must be 16-byte aligned");

    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int row_tiles = (rows + kTile - 1) / kTile;
    Tensor packed_input = at::empty({row_tiles * kTile, K}, input.options());
    Tensor output = at::empty({rows, N}, input.options());
    constexpr int threads = 256;
    const int fragments = K / kStep * row_tiles * kWave;
    pack_activation<K><<<(fragments + threads - 1) / threads, threads, 0, stream>>>(
        input.data_ptr<Bf16>(), reinterpret_cast<Fragment*>(packed_input.data_ptr<Bf16>()), rows, row_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    switch (rows) {
        case 4: launch_projection<4, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 6: launch_projection<6, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 8: launch_projection<8, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 12: launch_projection<12, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 16: launch_projection<16, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 24: launch_projection<24, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 32: launch_projection<32, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream); break;
        case 48:
            if constexpr (SupportsM48) {
                launch_projection<48, N, K, WideColumnTiles>(packed_input, packed_weight, output, stream);
            }
            break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

}  // namespace

Tensor kimi_qkvg_decode_pack_weight(const Tensor& weight) {
    return pack_weight<kQkvgOutput, kQkvgInput>(weight);
}

Tensor kimi_qkvg_decode(const Tensor& input, const Tensor& packed_weight) {
    return project<kQkvgOutput, kQkvgInput, 3, true>(input, packed_weight);
}

Tensor kimi_kda_output_decode_pack_weight(const Tensor& weight) {
    return pack_weight<kKdaOutput, kKdaOutputInput>(weight);
}

Tensor kimi_kda_output_decode(const Tensor& input, const Tensor& packed_weight) {
    return project<kKdaOutput, kKdaOutputInput, 4, false>(input, packed_weight);
}

}  // namespace at::native
