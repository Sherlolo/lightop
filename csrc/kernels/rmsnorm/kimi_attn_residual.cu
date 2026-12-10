// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace at::native {
namespace {

using Bf16 = at::BFloat16;
constexpr int kHidden = 7168;
constexpr int kMaxTokens = 64;
constexpr int kMaxBankRows = 8;
constexpr int kWave = 64;

template <typename T, int Width>
struct alignas(sizeof(T) * Width) Pack {
  T values[Width];
};

template <typename T, int Width>
__device__ __forceinline__ Pack<T, Width> load_pack(const T* src) {
  return *reinterpret_cast<const Pack<T, Width>*>(src);
}

template <typename T, int Width>
__device__ __forceinline__ void store_pack(T* dst, Pack<T, Width> value) {
  *reinterpret_cast<Pack<T, Width>*>(dst) = value;
}

template <int Width>
__device__ __forceinline__ float sum_lanes(float value) {
#pragma unroll
  for (int d = Width / 2; d > 0; d /= 2) {
    value += __shfl_xor(value, d, Width);
  }
  return value;
}

struct ResidualParams {
  const Bf16* prefix;
  const Bf16* addend;
  Bf16* materialized_prefix;
  Bf16* bank;
  const float* score_weight;
  const void* output_weight;
  Bf16* output;
  int64_t prefix_stride;
  int64_t addend_stride;
  int64_t materialized_stride;
  int64_t bank_token_stride;
  int64_t bank_row_stride;
  int64_t output_stride;
  float score_eps;
  float output_eps;
  bool write_prefix;
  bool output_weight_fp32;
};

// Keep the bank at BF16 storage width between the score and mix phases.
// Using exactly 7168 columns avoids dedicating registers to an 8192-wide tile.
template <int BankRows, int Threads, int Width>
__global__ __launch_bounds__(Threads) void kimi_attn_residual_kernel(ResidualParams p) {
  constexpr int Rows = BankRows + 1;
  constexpr int Waves = Threads / kWave;
  constexpr int PacksPerLane = kHidden / (Threads * Width);
  static_assert(kHidden % (Threads * Width) == 0);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int64_t token = blockIdx.x;
  const Bf16* prefix = p.prefix + token * p.prefix_stride;
  Bf16* bank = p.bank + token * p.bank_token_stride;
  Bf16* output = p.output + token * p.output_stride;

  Pack<Bf16, Width> values[Rows][PacksPerLane];
  Pack<float, Width> score_weights[PacksPerLane];
  __shared__ float dots[Rows][Waves];
  __shared__ float squares[Rows][Waves];
  __shared__ float probs[Rows];
  __shared__ float inverse_output_rms;

#pragma unroll
  for (int pack = 0; pack < PacksPerLane; ++pack) {
    const int col = (threadIdx.x + pack * Threads) * Width;
    auto value = load_pack<Bf16, Width>(prefix + col);
    if (p.addend != nullptr) {
      const auto residual =
          load_pack<Bf16, Width>(p.addend + token * p.addend_stride + col);
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        value.values[i] = Bf16(float(value.values[i]) + float(residual.values[i]));
      }
      // The same rounded BF16 bits go to the caller, the score and the bank.
      store_pack(p.materialized_prefix + token * p.materialized_stride + col, value);
    }
    if (p.write_prefix) {
      store_pack(bank + BankRows * p.bank_row_stride + col, value);
    }
    values[BankRows][pack] = value;
    score_weights[pack] = load_pack<float, Width>(p.score_weight + col);
  }
#pragma unroll
  for (int row = 0; row < BankRows; ++row) {
#pragma unroll
    for (int pack = 0; pack < PacksPerLane; ++pack) {
      const int col = (threadIdx.x + pack * Threads) * Width;
      values[row][pack] = load_pack<Bf16, Width>(bank + row * p.bank_row_stride + col);
    }
  }

#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    float dot = 0.f;
    float square = 0.f;
#pragma unroll
    for (int pack = 0; pack < PacksPerLane; ++pack) {
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        const float x = float(values[row][pack].values[i]);
        dot += x * score_weights[pack].values[i];
        square += x * x;
      }
    }
    dot = sum_lanes<kWave>(dot);
    square = sum_lanes<kWave>(square);
    if (lane == 0) {
      dots[row][wave] = dot;
      squares[row][wave] = square;
    }
  }
  __syncthreads();

  // One lane per source row handles its score and the stable softmax.
  if (wave == 0) {
    float score = -INFINITY;
    if (lane < Rows) {
      float dot = 0.f;
      float square = 0.f;
#pragma unroll
      for (int i = 0; i < Waves; ++i) {
        dot += dots[lane][i];
        square += squares[lane][i];
      }
      score = dot * rsqrtf(square * (1.f / kHidden) + p.score_eps);
    }
    float maximum = score;
#pragma unroll
    for (int d = 8; d > 0; d /= 2) {
      maximum = fmaxf(maximum, __shfl_xor(maximum, d, 16));
    }
    const float exponent = lane < Rows ? expf(score - maximum) : 0.f;
    const float denominator = sum_lanes<16>(exponent);
    if (lane < Rows) {
      probs[lane] = __fdividef(exponent, denominator);
    }
  }
  __syncthreads();

  Pack<float, Width> mixtures[PacksPerLane];
  float output_square = 0.f;
#pragma unroll
  for (int pack = 0; pack < PacksPerLane; ++pack) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      float mix = 0.f;
#pragma unroll
      for (int row = 0; row < BankRows; ++row) {
        mix += probs[row] * float(values[row][pack].values[i]);
      }
      mix += probs[BankRows] * float(values[BankRows][pack].values[i]);
      mixtures[pack].values[i] = mix;
      output_square += mix * mix;
    }
  }
  if (p.output_weight != nullptr) {
    output_square = sum_lanes<kWave>(output_square);
    // Scoring is finished, so the first row's LDS slots can hold the norm sum.
    if (lane == 0) {
      squares[0][wave] = output_square;
    }
    __syncthreads();
    if (wave == 0) {
      const float square = sum_lanes<Waves>(lane < Waves ? squares[0][lane] : 0.f);
      if (lane == 0) {
        inverse_output_rms = rsqrtf(square * (1.f / kHidden) + p.output_eps);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int pack = 0; pack < PacksPerLane; ++pack) {
    const int col = (threadIdx.x + pack * Threads) * Width;
    auto values_fp32 = mixtures[pack];
    if (p.output_weight != nullptr) {
      Pack<float, Width> weight;
      if (p.output_weight_fp32) {
        weight = load_pack<float, Width>(static_cast<const float*>(p.output_weight) + col);
      } else {
        const auto bf16_weight =
            load_pack<Bf16, Width>(static_cast<const Bf16*>(p.output_weight) + col);
#pragma unroll
        for (int i = 0; i < Width; ++i) {
          weight.values[i] = float(bf16_weight.values[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        values_fp32.values[i] = values_fp32.values[i] * inverse_output_rms * weight.values[i];
      }
    }
    Pack<Bf16, Width> result;
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      result.values[i] = Bf16(values_fp32.values[i]);
    }
    store_pack(output + col, result);
  }
}

template <int BankRows>
void launch_residual(ResidualParams params, int tokens, cudaStream_t stream) {
  // Larger banks use twice the waves, with fewer retained values per lane.
  constexpr int Threads = BankRows >= 5 ? 512 : 256;
  constexpr int Width = BankRows >= 5 ? 2 : 4;
  kimi_attn_residual_kernel<BankRows, Threads, Width><<<tokens, Threads, 0, stream>>>(params);
}

bool aligned_tensor(const Tensor& tensor, const Tensor& prefix, ScalarType dtype) {
  return tensor.device() == prefix.device() && tensor.scalar_type() == dtype &&
         tensor.layout() == kStrided && !tensor.is_neg() &&
         reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) %
                 (4 * tensor.element_size()) == 0;
}

bool token_rows(const Tensor& tensor, const Tensor& prefix) {
  return aligned_tensor(tensor, prefix, kBFloat16) && tensor.dim() == 2 &&
         tensor.size(0) == prefix.size(0) && tensor.size(1) == kHidden &&
         tensor.stride(1) == 1 && (tensor.size(0) == 0 ||
         (tensor.stride(0) >= kHidden && tensor.stride(0) % 4 == 0));
}

bool feature_weights(const Tensor& tensor, const Tensor& prefix, ScalarType dtype) {
  return aligned_tensor(tensor, prefix, dtype) && tensor.dim() == 1 &&
         tensor.size(0) == kHidden && tensor.stride(0) == 1;
}

bool valid_epsilon(double eps) {
  const float narrowed = static_cast<float>(eps);
  return std::isfinite(narrowed) && narrowed > 0.f;
}

}  // namespace

bool supports_kimi_attn_residual(
    const Tensor& prefix, const Tensor& bank, const Tensor& score_weight,
    const c10::optional<Tensor>& output_weight, const Tensor& out, int64_t nvb,
    double score_eps, double out_eps, const c10::optional<Tensor>& addend,
    const c10::optional<Tensor>& prefix_out, bool write_prefix) {
  if (!prefix.is_cuda() || !token_rows(prefix, prefix) || prefix.size(0) > kMaxTokens ||
      nvb < 1 || nvb > kMaxBankRows || !token_rows(out, prefix) ||
      !aligned_tensor(bank, prefix, kBFloat16) || bank.dim() != 3 ||
      bank.size(0) != prefix.size(0) || bank.size(1) < nvb + write_prefix ||
      bank.size(2) != kHidden || bank.stride(2) != 1 ||
      bank.stride(1) < kHidden || bank.stride(1) % 4 != 0 ||
      bank.stride(0) / bank.stride(1) < bank.size(1) || bank.stride(0) % 4 != 0 ||
      !feature_weights(score_weight, prefix, kFloat) || !valid_epsilon(score_eps)) {
    return false;
  }
  if (output_weight &&
      ((!feature_weights(*output_weight, prefix, kBFloat16) &&
        !feature_weights(*output_weight, prefix, kFloat)) || !valid_epsilon(out_eps))) {
    return false;
  }
  if (addend && (!prefix_out || !token_rows(*addend, prefix) ||
                !token_rows(*prefix_out, prefix))) {
    return false;
  }

  // The model uses fresh outputs. Reject aliasing writes since token CTAs run
  // independently and the bank can be updated in the same launch.
  const Tensor* read_only[] = {
      &prefix, &score_weight, addend ? &*addend : nullptr,
      output_weight ? &*output_weight : nullptr,
  };
  for (const auto* input : read_only) {
    if (input && (out.is_alias_of(*input) || (write_prefix && bank.is_alias_of(*input)) ||
                  (addend && prefix_out->is_alias_of(*input)))) {
      return false;
    }
  }
  if (out.is_alias_of(bank) ||
      (addend && (prefix_out->is_alias_of(bank) || prefix_out->is_alias_of(out)))) {
    return false;
  }
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
  const auto* props = at::cuda::getDeviceProperties(prefix.get_device());
  return props->warpSize == kWave && std::strncmp(props->gcnArchName, "gfx938", 6) == 0;
#else
  return false;
#endif
}

void kimi_attn_residual_out(
    const Tensor& prefix, const Tensor& bank, const Tensor& score_weight,
    const c10::optional<Tensor>& output_weight, const Tensor& out, int64_t nvb,
    double score_eps, double out_eps, const c10::optional<Tensor>& addend,
    const c10::optional<Tensor>& prefix_out, bool write_prefix) {
  TORCH_CHECK(supports_kimi_attn_residual(prefix, bank, score_weight, output_weight, out, nvb,
                                        score_eps, out_eps, addend, prefix_out, write_prefix),
              "unsupported Kimi attention residual shape, dtype, layout, device, or alias");
  const int tokens = prefix.size(0);
  if (tokens == 0) {
    return;
  }
  const c10::cuda::CUDAGuard guard(prefix.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  ResidualParams params{
      prefix.data_ptr<Bf16>(), addend ? addend->data_ptr<Bf16>() : nullptr,
      addend ? prefix_out->data_ptr<Bf16>() : nullptr, bank.data_ptr<Bf16>(),
      score_weight.data_ptr<float>(), output_weight ? output_weight->const_data_ptr() : nullptr,
      out.data_ptr<Bf16>(), prefix.stride(0), addend ? addend->stride(0) : 0,
      addend ? prefix_out->stride(0) : 0, bank.stride(0), bank.stride(1), out.stride(0),
      static_cast<float>(score_eps), static_cast<float>(out_eps), write_prefix,
      output_weight && output_weight->scalar_type() == kFloat,
  };
  switch (nvb) {
    case 1: launch_residual<1>(params, tokens, stream); break;
    case 2: launch_residual<2>(params, tokens, stream); break;
    case 3: launch_residual<3>(params, tokens, stream); break;
    case 4: launch_residual<4>(params, tokens, stream); break;
    case 5: launch_residual<5>(params, tokens, stream); break;
    case 6: launch_residual<6>(params, tokens, stream); break;
    case 7: launch_residual<7>(params, tokens, stream); break;
    case 8: launch_residual<8>(params, tokens, stream); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace at::native
