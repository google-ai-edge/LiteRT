/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/weight_hooks.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor::models::common {

absl::Status BF16ToFp32Hooks::OnLoaded(absl::string_view model_name,
                                       TensorHandle& weight) {
  if (weight.GetType() != Type::kBF16) return absl::OkStatus();
  if (weight.GetBufferPtr() == nullptr) {
    weight.SetType(Type::kFP32);
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, weight.GetBuffer());
  std::shared_ptr<OwningCpuBuffer> fp32 =
      OwningCpuBuffer::Copy<Type::kFP32>(buffer.Lock().As<const bf16_t>());
  if (fp32 == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate the FP32 copy of ", model_name));
  }
  weight.SetType(Type::kFP32);
  weight.SetBuffer(std::move(fp32));
  return absl::OkStatus();
}

absl::Status NormOffsetHooks::OnLoaded(absl::string_view model_name,
                                       TensorHandle& weight) {
  if (!is_zero_centered_norm_(model_name)) return absl::OkStatus();
  if (weight.GetType() != Type::kFP32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "NormOffsetHooks expects FP32 norm weights but '", model_name,
        "' is not FP32; register a type conversion hook before this one."));
  }
  if (weight.GetBufferPtr() == nullptr) return absl::OkStatus();
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, weight.GetBuffer());
  std::vector<float> scale;
  {
    LockedBufferSpan<const std::byte> locked = buffer.Lock();
    const absl::Span<const float> stored = locked.As<const float>();
    scale.assign(stored.begin(), stored.end());
  }
  for (float& v : scale) v += offset_;
  std::shared_ptr<OwningCpuBuffer> offset =
      OwningCpuBuffer::Copy<Type::kFP32>(scale);
  if (offset == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate the norm scale for ", model_name));
  }
  weight.SetBuffer(std::move(offset));
  return absl::OkStatus();
}

absl::Status Conv1dLayoutHooks::OnLoaded(absl::string_view model_name,
                                         TensorHandle& weight) {
  if (!is_conv1d_(model_name)) return absl::OkStatus();
  if (weight.GetType() != Type::kFP32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Conv1dLayoutHooks expects an FP32 conv weight but '", model_name,
        "' is not FP32; register a type conversion hook before this one."));
  }
  const Shape shape = weight.GetShape();
  // [channels, 1, kernel] (PyTorch) or already-squeezed [channels, kernel].
  if (!(shape.size() == 3 && shape[1] == 1) && shape.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("Conv1dLayoutHooks expects '", model_name,
                     "' to be [channels, 1, kernel] or [channels, kernel]."));
  }
  const int channels = shape[0];
  const int kernel = shape.back();
  if (weight.GetBufferPtr() == nullptr) {
    weight.SetShape({1, 1, kernel, channels});
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, weight.GetBuffer());
  std::vector<float> filter(static_cast<size_t>(kernel) * channels);
  {
    LockedBufferSpan<const std::byte> locked = buffer.Lock();
    const absl::Span<const float> stored = locked.As<const float>();
    if (stored.size() != filter.size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Conv weight '", model_name, "' holds ", stored.size(),
                       " values, expected ", filter.size()));
    }
    for (int c = 0; c < channels; ++c) {
      for (int k = 0; k < kernel; ++k) {
        filter[k * channels + c] = stored[c * kernel + k];
      }
    }
  }
  weight = TensorHandle(TensorInit{.name = std::string(model_name),
                                   .type = Type::kFP32,
                                   .shape = {1, 1, kernel, channels},
                                   .buffer = std::move(filter)});
  return absl::OkStatus();
}

namespace {

// Minimum positive normal FP16 value (2^-14 = 6.103515625e-5f). XNNPACK
// converts blockwise scales to FP16 and rejects non-normal FP16 values.
constexpr float kMinFp16Normal = 6.103515625e-5f;

// Raises non-normal scales to `min_normal`; returns how many were changed.
int SanitizeScales(std::vector<float>& scales, float min_normal) {
  int changed = 0;
  for (float& scale : scales) {
    if (!std::isfinite(scale) || scale < min_normal) {
      scale = min_normal;
      ++changed;
    }
  }
  return changed;
}

// Reads row `r` of a [rows, cols] FP32, BF16, I8, I4, or I2 tensor into `out`.
absl::Status ReadRowAsFp32(const TensorHandle& weight,
                           const std::byte* raw_bytes, size_t raw_byte_size,
                           int r, absl::Span<float> out) {
  const size_t offset = static_cast<size_t>(r) * out.size();
  switch (weight.GetType()) {
    case Type::kFP32: {
      if ((offset + out.size()) * sizeof(float) > raw_byte_size) {
        return absl::InvalidArgumentError("FP32 buffer truncated");
      }
      const float* data = reinterpret_cast<const float*>(raw_bytes);
      std::copy_n(data + offset, out.size(), out.begin());
      return absl::OkStatus();
    }
    case Type::kBF16: {
      if ((offset + out.size()) * sizeof(bf16_t) > raw_byte_size) {
        return absl::InvalidArgumentError("BF16 buffer truncated");
      }
      const bf16_t* data = reinterpret_cast<const bf16_t*>(raw_bytes);
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(data[offset + i]);
      }
      return absl::OkStatus();
    }
    case Type::kI8: {
      if (offset + out.size() > raw_byte_size) {
        return absl::InvalidArgumentError("INT8 buffer truncated");
      }
      std::shared_ptr<const Quantization> q = weight.GetQuantization();
      if (q == nullptr) {
        return absl::FailedPreconditionError(absl::StrCat(
            "INT8 weight '", weight.GetName(), "' is missing quantization"));
      }
      const int8_t* data = reinterpret_cast<const int8_t*>(raw_bytes);
      if (auto pcq = q->As<PerChannelAffineQuantization>(); pcq.ok()) {
        if (pcq->scales.empty() ||
            (pcq->scales.size() != 1 &&
             static_cast<size_t>(r) >= pcq->scales.size())) {
          return absl::InvalidArgumentError(absl::StrCat(
              "INT8 weight '", weight.GetName(), "' scales too small"));
        }
        const float scale =
            pcq->scales.size() == 1 ? pcq->scales[0] : pcq->scales[r];
        LRT_TENSOR_ASSIGN_OR_RETURN(const float zp,
                                    pcq->zero_points.At<float>(r));
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = (static_cast<float>(data[offset + i]) - zp) * scale;
        }
        return absl::OkStatus();
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bq,
                                  q->As<BlockwiseQuantization>());
      bq.EnsureMaterialized();
      if (bq.block_size <= 0 ||
          out.size() % static_cast<size_t>(bq.block_size) != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "INT8 weight '", weight.GetName(), "' has invalid block_size"));
      }
      const size_t block_size = static_cast<size_t>(bq.block_size);
      const size_t blocks_per_row = out.size() / block_size;
      const size_t row_blk_base = static_cast<size_t>(r) * blocks_per_row;
      absl::Status status = absl::InternalError(
          absl::StrCat("INT8 weight '", weight.GetName(), "' unmaterialized"));
      bq.WithMaterializedParams([&](absl::Span<const float> scales,
                                    const ZeroPoints& zero_points) {
        if (row_blk_base + blocks_per_row > scales.size()) {
          status = absl::InvalidArgumentError(absl::StrCat(
              "INT8 weight '", weight.GetName(), "' scales too small"));
          return;
        }
        status = zero_points.Visit(scales.size(), [&](auto zp_view) {
          for (size_t b = 0; b < blocks_per_row; ++b) {
            const float scale = scales[row_blk_base + b];
            const float zp = static_cast<float>(zp_view[row_blk_base + b]);
            for (size_t j = 0; j < block_size; ++j) {
              out[b * block_size + j] =
                  (static_cast<float>(data[offset + b * block_size + j]) - zp) *
                  scale;
            }
          }
        });
      });
      return status;
    }
    case Type::kI4: {
      if ((offset + out.size() + 1) / 2 > raw_byte_size) {
        return absl::InvalidArgumentError("INT4 buffer truncated");
      }
      std::shared_ptr<const Quantization> q = weight.GetQuantization();
      if (q == nullptr) {
        return absl::FailedPreconditionError(absl::StrCat(
            "INT4 weight '", weight.GetName(), "' is missing quantization"));
      }
      const int4_t* packed = reinterpret_cast<const int4_t*>(raw_bytes);
      const int4_t* row_packed = packed + offset / 2;
      if (auto pcq = q->As<PerChannelAffineQuantization>(); pcq.ok()) {
        if (pcq->scales.empty() ||
            (pcq->scales.size() != 1 &&
             static_cast<size_t>(r) >= pcq->scales.size())) {
          return absl::InvalidArgumentError(absl::StrCat(
              "INT4 weight '", weight.GetName(), "' scales too small"));
        }
        const float scale =
            pcq->scales.size() == 1 ? pcq->scales[0] : pcq->scales[r];
        LRT_TENSOR_ASSIGN_OR_RETURN(const float zp,
                                    pcq->zero_points.At<float>(r));
        if (out.size() % 2 == 0) {
          for (size_t j = 0; j < out.size(); j += 2) {
            out[j] = (static_cast<float>(row_packed[j / 2].a) - zp) * scale;
            out[j + 1] = (static_cast<float>(row_packed[j / 2].b) - zp) * scale;
          }
        } else {
          for (size_t j = 0; j < out.size(); ++j) {
            const size_t idx = offset + j;
            const int4_t p = packed[idx / 2];
            const int8_t qv = (idx % 2 == 0) ? p.a : p.b;
            out[j] = (static_cast<float>(qv) - zp) * scale;
          }
        }
        return absl::OkStatus();
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bq,
                                  q->As<BlockwiseQuantization>());
      bq.EnsureMaterialized();
      if (bq.block_size <= 0 || bq.block_size % 2 != 0 ||
          out.size() % static_cast<size_t>(bq.block_size) != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "INT4 weight '", weight.GetName(), "' has invalid block_size"));
      }
      const size_t block_size = static_cast<size_t>(bq.block_size);
      const size_t blocks_per_row = out.size() / block_size;
      const size_t row_blk_base = static_cast<size_t>(r) * blocks_per_row;
      absl::Status status = absl::InternalError(
          absl::StrCat("INT4 weight '", weight.GetName(), "' unmaterialized"));
      bq.WithMaterializedParams(
          [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
            if (row_blk_base + blocks_per_row > scales.size()) {
              status = absl::InvalidArgumentError(absl::StrCat(
                  "INT4 weight '", weight.GetName(), "' scales too small"));
              return;
            }
            status = zero_points.Visit(scales.size(), [&](auto zp_view) {
              for (size_t b = 0; b < blocks_per_row; ++b) {
                const float scale = scales[row_blk_base + b];
                const float zp = static_cast<float>(zp_view[row_blk_base + b]);
                const int4_t* blk = row_packed + b * (block_size / 2);
                for (size_t j = 0; j < block_size; j += 2) {
                  out[b * block_size + j] =
                      (static_cast<float>(blk[j / 2].a) - zp) * scale;
                  out[b * block_size + j + 1] =
                      (static_cast<float>(blk[j / 2].b) - zp) * scale;
                }
              }
            });
          });
      return status;
    }
    case Type::kI2: {
      if ((offset + out.size() + 3) / 4 > raw_byte_size) {
        return absl::InvalidArgumentError("INT2 buffer truncated");
      }
      std::shared_ptr<const Quantization> q = weight.GetQuantization();
      if (q == nullptr) {
        return absl::FailedPreconditionError(absl::StrCat(
            "INT2 weight '", weight.GetName(), "' is missing quantization"));
      }
      const int2_t* packed = reinterpret_cast<const int2_t*>(raw_bytes);
      const int2_t* row_packed = packed + offset / 4;
      if (auto pcq = q->As<PerChannelAffineQuantization>(); pcq.ok()) {
        if (pcq->scales.empty() ||
            (pcq->scales.size() != 1 &&
             static_cast<size_t>(r) >= pcq->scales.size())) {
          return absl::InvalidArgumentError(absl::StrCat(
              "INT2 weight '", weight.GetName(), "' scales too small"));
        }
        const float scale =
            pcq->scales.size() == 1 ? pcq->scales[0] : pcq->scales[r];
        LRT_TENSOR_ASSIGN_OR_RETURN(const float zp,
                                    pcq->zero_points.At<float>(r));
        if (out.size() % 4 == 0) {
          for (size_t j = 0; j < out.size(); j += 4) {
            out[j] = (static_cast<float>(row_packed[j / 4].a) - zp) * scale;
            out[j + 1] = (static_cast<float>(row_packed[j / 4].b) - zp) * scale;
            out[j + 2] = (static_cast<float>(row_packed[j / 4].c) - zp) * scale;
            out[j + 3] = (static_cast<float>(row_packed[j / 4].d) - zp) * scale;
          }
        } else {
          for (size_t j = 0; j < out.size(); ++j) {
            const size_t idx = offset + j;
            const int2_t p = packed[idx / 4];
            int8_t qv = 0;
            switch (idx % 4) {
              case 0:
                qv = p.a;
                break;
              case 1:
                qv = p.b;
                break;
              case 2:
                qv = p.c;
                break;
              default:
                qv = p.d;
                break;
            }
            out[j] = (static_cast<float>(qv) - zp) * scale;
          }
        }
        return absl::OkStatus();
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bq,
                                  q->As<BlockwiseQuantization>());
      bq.EnsureMaterialized();
      if (bq.quantized_dimension != 0 || bq.block_size <= 0 ||
          bq.block_size % 4 != 0 || offset % 4 != 0 ||
          out.size() % static_cast<size_t>(bq.block_size) != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "INT2 weight '", weight.GetName(),
            "' has invalid quantized_dimension, offset, or block_size"));
      }
      const size_t block_size = static_cast<size_t>(bq.block_size);
      const size_t blocks_per_row = out.size() / block_size;
      const size_t row_blk_base = static_cast<size_t>(r) * blocks_per_row;
      absl::Status status = absl::InternalError(
          absl::StrCat("INT2 weight '", weight.GetName(), "' unmaterialized"));
      bq.WithMaterializedParams(
          [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
            if (row_blk_base + blocks_per_row > scales.size()) {
              status = absl::InvalidArgumentError(absl::StrCat(
                  "INT2 weight '", weight.GetName(), "' scales too small"));
              return;
            }
            status = zero_points.Visit(scales.size(), [&](auto zp_view) {
              for (size_t b = 0; b < blocks_per_row; ++b) {
                const float scale = scales[row_blk_base + b];
                const float zp = static_cast<float>(zp_view[row_blk_base + b]);
                for (size_t j = 0; j < block_size; j += 4) {
                  const size_t col = b * block_size + j;
                  out[col] =
                      (static_cast<float>(row_packed[col / 4].a) - zp) * scale;
                  out[col + 1] =
                      (static_cast<float>(row_packed[col / 4].b) - zp) * scale;
                  out[col + 2] =
                      (static_cast<float>(row_packed[col / 4].c) - zp) * scale;
                  out[col + 3] =
                      (static_cast<float>(row_packed[col / 4].d) - zp) * scale;
                }
              }
            });
          });
      return status;
    }
    default:
      return absl::UnimplementedError(
          absl::StrCat("Weight '", weight.GetName(), "' has unsupported type ",
                       static_cast<int>(weight.GetType()),
                       " for load-time quantization; expected FP32, BF16, I8, "
                       "I4, or I2"));
  }
}

inline void QuantizeBlock32AffineInt2(const float* block, int2_t* block_packed,
                                      float* out_scale, float* out_fzp) {
  constexpr float kMaxFp16Normal = 65504.0f;
  constexpr float kMaxAbsZp = 1024.0f;

  // Compute min, max, and constant block sum `sx` in a single pass. Sanitize
  // any rare non-finite input into a local stack copy so the inner loop is
  // branch-free and vectorizable.
  float min_val = block[0];
  float max_val = block[0];
  float sx = 0.0f;
  bool all_finite = true;
  for (int j = 0; j < kQ4_0BlockSize; ++j) {
    const float v = block[j];
    all_finite = all_finite && std::isfinite(v);
    min_val = std::min(min_val, v);
    max_val = std::max(max_val, v);
    sx += v;
  }
  alignas(16) float clean_block[kQ4_0BlockSize];
  const float* src = block;
  if (!all_finite) {
    min_val = std::numeric_limits<float>::infinity();
    max_val = -std::numeric_limits<float>::infinity();
    sx = 0.0f;
    for (int j = 0; j < kQ4_0BlockSize; ++j) {
      float v = block[j];
      if (!std::isfinite(v)) {
        v = v > 0.0f ? kMaxFp16Normal : -kMaxFp16Normal;
      }
      clean_block[j] = v;
      min_val = std::min(min_val, v);
      max_val = std::max(max_val, v);
      sx += v;
    }
    src = clean_block;
  }

  const float max_abs = std::max(std::abs(min_val), std::abs(max_val));
  const float min_scale_for_zp = std::min(
      kMaxFp16Normal, std::max(kMinFp16Normal, max_abs / (kMaxAbsZp - 2.0f)));
  float s =
      std::clamp((max_val - min_val) / 3.0f, min_scale_for_zp, kMaxFp16Normal);
  float zp = std::clamp(-2.0f - min_val / s, -kMaxAbsZp, kMaxAbsZp);

  // Each quantized level `q in {-2, -1, 0, 1}` is completely determined by the
  // three midpoints `t0, t1, t2`. Comparing against thresholds avoids per-lane
  // multiply/round/isfinite calls and enables exact fixed-point early exit via
  // the 64-bit packed code bitmask.
  const auto level = [](float x, float t0, float t1, float t2) {
    return static_cast<int>(x >= t0) + static_cast<int>(x >= t1) +
           static_cast<int>(x >= t2);
  };
  uint64_t prev_codes = ~uint64_t{0};
  for (int iter = 0; iter < 6; ++iter) {
    const float t0 = (-1.5f - zp) * s;
    const float t1 = (-0.5f - zp) * s;
    const float t2 = (0.5f - zp) * s;
    int sq = 0;
    int sq2 = 0;
    float sqx = 0.0f;
    uint64_t codes = 0;
    for (int j = 0; j < kQ4_0BlockSize; ++j) {
      const float x = src[j];
      const int u = level(x, t0, t1, t2);
      codes |= static_cast<uint64_t>(u) << (2 * j);
      const int q = u - 2;
      sq += q;
      sq2 += q * q;
      sqx += static_cast<float>(q) * x;
    }
    if (codes == prev_codes) break;
    prev_codes = codes;
    const int det_i = kQ4_0BlockSize * sq2 - sq * sq;
    if (det_i > 0) {
      const float inv_det = 1.0f / static_cast<float>(det_i);
      const float s_new = (static_cast<float>(kQ4_0BlockSize) * sqx -
                           static_cast<float>(sq) * sx) *
                          inv_det;
      const float m_new =
          (static_cast<float>(sq2) * sx - static_cast<float>(sq) * sqx) *
          inv_det;
      if (std::isfinite(s_new) && s_new >= min_scale_for_zp &&
          s_new <= kMaxFp16Normal && std::isfinite(m_new)) {
        const float zp_new = -m_new / s_new;
        if (std::isfinite(zp_new) && std::abs(zp_new) <= kMaxAbsZp) {
          s = s_new;
          zp = zp_new;
        }
      }
    }
  }
  s = static_cast<float>(
      fp16_t(std::clamp(s, min_scale_for_zp, kMaxFp16Normal)));
  zp = static_cast<float>(fp16_t(std::clamp(zp, -kMaxAbsZp, kMaxAbsZp)));
  *out_scale = s;
  *out_fzp = zp;
  if (block_packed != nullptr) {
    const float t0 = (-1.5f - zp) * s;
    const float t1 = (-0.5f - zp) * s;
    const float t2 = (0.5f - zp) * s;
    for (int j = 0; j < kQ4_0BlockSize; j += 4) {
      block_packed[j / 4].a =
          static_cast<int8_t>(level(src[j], t0, t1, t2) - 2);
      block_packed[j / 4].b =
          static_cast<int8_t>(level(src[j + 1], t0, t1, t2) - 2);
      block_packed[j / 4].c =
          static_cast<int8_t>(level(src[j + 2], t0, t1, t2) - 2);
      block_packed[j / 4].d =
          static_cast<int8_t>(level(src[j + 3], t0, t1, t2) - 2);
    }
  }
}

// Runs `fn(r_begin, r_end)` over row range `[0, rows)` using up to 8 shared
// worker threads when the matrix is large enough to amortize dispatch overhead.
template <typename Fn>
void ParallelQuantizeRows(int rows, int cols, Fn&& fn) {
  constexpr size_t kMinGrain = 128;
  const size_t total_elems = static_cast<size_t>(rows) * cols;
  if (rows < 256 || total_elems < (256ULL << 10)) {
    fn(0, rows);
    return;
  }
  ParallelFor(
      static_cast<size_t>(rows), kMinGrain,
      [&](size_t r_begin, size_t r_end) {
        fn(static_cast<int>(r_begin), static_cast<int>(r_end));
      },
      /*max_threads=*/8);
}

// Decodes each row of 2-D `weight` (`[rows, cols]`) as FP32 in parallel and
// invokes `row_fn(row_index, row_fp32)`. Prefers zero-materialization
// `Buffer::TryReadRowAsFp32` when available, falling back cleanly to `Lock()` +
// `ReadRowAsFp32` if direct row decoding is unsupported or fails.
template <typename RowFn>
absl::Status ForEachRowAsFp32Parallel(const TensorHandle& weight, int rows,
                                      int cols, RowFn&& row_fn) {
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, weight.GetBuffer());
  LockedBufferSpan<const std::byte> locked =
      LockedBufferSpan<const std::byte>::Empty();
  const std::byte* raw_bytes = nullptr;
  size_t raw_byte_size = 0;
  std::vector<float> probe_row(cols);

  auto lock_and_validate = [&]() -> absl::Status {
    locked = src_buf.Lock();
    raw_bytes = locked.data();
    raw_byte_size = locked.size();
    return ReadRowAsFp32(weight, raw_bytes, raw_byte_size, rows - 1,
                         absl::MakeSpan(probe_row));
  };

  auto run_pass = [&](bool use_direct) -> absl::Status {
    std::atomic<bool> direct_failed{false};
    std::atomic<int> first_failed_row{-1};
    ParallelQuantizeRows(rows, cols, [&](int r_begin, int r_end) {
      std::vector<float> row(cols);
      for (int r = r_begin; r < r_end; ++r) {
        if (use_direct) {
          if (direct_failed.load(std::memory_order_relaxed)) return;
          if (!src_buf.TryReadRowAsFp32(r, absl::MakeSpan(row))) {
            direct_failed.store(true, std::memory_order_relaxed);
            return;
          }
        } else {
          if (first_failed_row.load(std::memory_order_relaxed) >= 0) return;
          if (!ReadRowAsFp32(weight, raw_bytes, raw_byte_size, r,
                             absl::MakeSpan(row))
                   .ok()) {
            int expected = -1;
            first_failed_row.compare_exchange_strong(expected, r,
                                                     std::memory_order_relaxed);
            return;
          }
        }
        row_fn(r, absl::MakeConstSpan(row));
      }
    });
    if (use_direct && direct_failed.load(std::memory_order_relaxed)) {
      return absl::FailedPreconditionError("direct row read fallback");
    }
    const int failed_row = first_failed_row.load(std::memory_order_relaxed);
    if (failed_row >= 0) {
      return ReadRowAsFp32(weight, raw_bytes, raw_byte_size, failed_row,
                           absl::MakeSpan(probe_row));
    }
    return absl::OkStatus();
  };

  if (src_buf.TryReadRowAsFp32(0, absl::MakeSpan(probe_row))) {
    if (run_pass(/*use_direct=*/true).ok()) {
      return absl::OkStatus();
    }
  }
  LRT_TENSOR_RETURN_IF_ERROR(lock_and_validate());
  return run_pass(/*use_direct=*/false);
}

// Non-owning view over symmetric block-32 `Q4_0` weights: `packed` points
// into the locked weight data and `scales` into the materialized
// `BlockwiseQuantization::scales` of the weight.
struct SymmetricQ4_0View {
  const int4_t* packed = nullptr;
  const float* scales = nullptr;
};

// Dequantizes the `kQ4_0BlockSize` values of the block at `src` with `scale`
// into `dst`.
inline void UnpackSymmetricQ4_0Block(const int4_t* src, float scale,
                                     float* dst) {
  for (int j = 0; j < kQ4_0BlockSize; j += 2) {
    dst[j] = static_cast<float>(src[j / 2].a) * scale;
    dst[j + 1] = static_cast<float>(src[j / 2].b) * scale;
  }
}

// Returns a direct view over symmetric block-32 `Q4_0` weights so row
// quantizers can unpack blocks inline without per-row `ZeroPoints::Visit`
// dispatch. The view is only valid while `locked` stays locked and while the
// quantization of `weight` stays alive and materialized, i.e. without
// concurrent `BlockwiseQuantization::ReleaseMaterializedData()` calls.
std::optional<SymmetricQ4_0View> TryGetSymmetricQ4_0View(
    const TensorHandle& weight ABSL_ATTRIBUTE_LIFETIME_BOUND,
    const LockedBufferSpan<const std::byte>& locked
        ABSL_ATTRIBUTE_LIFETIME_BOUND,
    int rows, int cols) {
  if (weight.GetType() != Type::kI4 || cols % kQ4_0BlockSize != 0) {
    return std::nullopt;
  }
  std::shared_ptr<const Quantization> q = weight.GetQuantization();
  if (q == nullptr) return std::nullopt;
  auto bq = q->As<BlockwiseQuantization>();
  if (!bq.ok() || bq->block_size != kQ4_0BlockSize) {
    return std::nullopt;
  }
  bq->EnsureMaterialized();
  if (!bq->zero_points.IsSymmetric()) {
    return std::nullopt;
  }
  const size_t expected_blocks =
      static_cast<size_t>(rows) * (static_cast<size_t>(cols) / kQ4_0BlockSize);
  const size_t expected_bytes =
      (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 1) / 2;
  if (bq->scales.size() < expected_blocks || locked.size() < expected_bytes) {
    return std::nullopt;
  }
  return SymmetricQ4_0View{
      .packed = reinterpret_cast<const int4_t*>(locked.data()),
      .scales = bq->scales.data()};
}

}  // namespace

absl::Status QuantizedScaleHooks::OnLoaded(absl::string_view model_name,
                                           TensorHandle& weight) {
  if (weight.GetBufferPtr() == nullptr) return absl::OkStatus();
  std::shared_ptr<Quantization> quantization = weight.GetQuantization();
  if (quantization == nullptr) return absl::OkStatus();
  int changed = 0;
  if (auto pcq = quantization->As<PerChannelAffineQuantization>(); pcq.ok()) {
    changed = SanitizeScales(pcq->scales, std::numeric_limits<float>::min());
  } else if (auto bq = quantization->As<BlockwiseQuantization>(); bq.ok()) {
    if (bq->IsPreSanitized()) {
      return absl::OkStatus();
    }
    bq->EnsureMaterialized();
    changed = SanitizeScales(bq->scales, kMinFp16Normal);
    if (changed > 0) {
      bq->InvalidateBf16ScalesCache();
    }
  }
  if (changed > 0) {
    ABSL_LOG(INFO) << "Raised " << changed << " denormal quantization scale(s) "
                   << "of " << model_name << " (dead channels)";
  }
  return absl::OkStatus();
}

absl::string_view WeightQuantizationName(WeightQuantization scheme) {
  switch (scheme) {
    case WeightQuantization::kNone:
      return "none";
    case WeightQuantization::kInt8Channel:
      return "int8_channel";
    case WeightQuantization::kQ4_0:
      return "q4_0";
    case WeightQuantization::kInt4Channel:
      return "int4_channel";
    case WeightQuantization::kMixedQ2Q4Channel:
      return "mixed_q2_q4";
    case WeightQuantization::kMixedQ2ChannelQ4:
      return "mixed_q2_channel_q4";
  }
  return "unknown";
}

namespace {

constexpr int kNumSourceQuantTypes = 3;
constexpr int kNumTargetSchemes = 6;
static_assert(kNumSourceQuantTypes * kNumTargetSchemes <= 64,
              "LossyTransitionBit must fit in a 64-bit bitset");

int TargetSchemeIndex(WeightQuantization target_scheme) {
  switch (target_scheme) {
    case WeightQuantization::kNone:
      return 0;
    case WeightQuantization::kInt8Channel:
      return 1;
    case WeightQuantization::kQ4_0:
      return 2;
    case WeightQuantization::kInt4Channel:
      return 3;
    case WeightQuantization::kMixedQ2Q4Channel:
      return 4;
    case WeightQuantization::kMixedQ2ChannelQ4:
      return 5;
  }
  return -1;
}

// Maps a quantized `(source_type, target_scheme)` pair to a unique bit index
// in [0, 17] (stride `kNumTargetSchemes` per source type plus the scheme index)
// inside a 64-bit deduplication bitset. Returns -1 for non-quantized source
// types or out-of-range enum values, leaving those un-deduplicated.
int LossyTransitionBit(Type source_type, WeightQuantization target_scheme) {
  int src = -1;
  if (source_type == Type::kI8) {
    src = 0;
  } else if (source_type == Type::kI4) {
    src = 1;
  } else if (source_type == Type::kI2) {
    src = 2;
  } else {
    return -1;
  }
  const int dst = TargetSchemeIndex(target_scheme);
  if (dst < 0) return -1;
  return src * kNumTargetSchemes + dst;
}

void LogLossyRequantizationWarning(Type source_type,
                                   WeightQuantization target_scheme,
                                   absl::string_view context) {
  ABSL_LOG(WARNING)
      << "Lossy load-time RTN re-quantization on " << context
      << ": converting already-quantized " << BitSize(source_type)
      << "-bit tensor to " << WeightQuantizationName(target_scheme)
      << " can degrade model quality. Use --weights=none (without --int8_head "
         "or head quantization overrides) to preserve checkpoint quantization.";
}

bool RequantizesPrequantizedType(Type source_type, WeightQuantization scheme) {
  switch (scheme) {
    case WeightQuantization::kQ4_0:
      return source_type == Type::kI8;
    case WeightQuantization::kInt4Channel:
    case WeightQuantization::kMixedQ2Q4Channel:
    case WeightQuantization::kMixedQ2ChannelQ4:
      return source_type == Type::kI8 || source_type == Type::kI4;
    case WeightQuantization::kNone:
    case WeightQuantization::kInt8Channel:
      return false;
  }
  return false;
}

bool HasLinearQuantizationShape(const Shape& shape, WeightQuantization scheme) {
  if (shape.size() != 2 && shape.size() != 3) return false;
  const int cols = shape.back();
  switch (scheme) {
    case WeightQuantization::kQ4_0:
      return cols % kQ4_0BlockSize == 0;
    case WeightQuantization::kInt4Channel:
    case WeightQuantization::kMixedQ2Q4Channel:
    case WeightQuantization::kMixedQ2ChannelQ4:
      return cols % 2 == 0;
    case WeightQuantization::kNone:
    case WeightQuantization::kInt8Channel:
      return true;
  }
  return false;
}

}  // namespace

bool IsLossyRequantization(Type source_type, WeightQuantization target_scheme,
                           const Quantization* source_quantization) {
  if (target_scheme == WeightQuantization::kNone) return false;
  switch (source_type) {
    case Type::kI8:
      if (target_scheme != WeightQuantization::kInt8Channel) return true;
      if (source_quantization == nullptr) return false;
      if (auto pc = source_quantization->As<PerChannelAffineQuantization>();
          pc.ok()) {
        return pc->quantized_dimension != 0 || !pc->zero_points.IsSymmetric();
      }
      return true;
    case Type::kI4:
      if (target_scheme != WeightQuantization::kQ4_0) return true;
      if (source_quantization == nullptr) return false;
      if (auto bwq = source_quantization->As<BlockwiseQuantization>();
          bwq.ok()) {
        return bwq->quantized_dimension != 0 ||
               bwq->block_size != kQ4_0BlockSize ||
               bwq->MayHaveFloatZeroPoints() || bwq->HasIntegerZeroPoints();
      }
      return true;
    case Type::kI2:
      return true;
    default:
      return false;
  }
}

bool WillRequantizeLinearWeight(Type source_type, const Shape& shape,
                                WeightQuantization scheme) {
  return RequantizesPrequantizedType(source_type, scheme) &&
         HasLinearQuantizationShape(shape, scheme);
}

void WarnIfLossyRequantization(Type source_type,
                               WeightQuantization target_scheme,
                               absl::string_view context,
                               const Quantization* source_quantization) {
  if (!IsLossyRequantization(source_type, target_scheme, source_quantization)) {
    return;
  }
  LogLossyRequantizationWarning(source_type, target_scheme, context);
}

absl::StatusOr<TensorHandle> QuantizeTensorToInt8Channel(
    absl::string_view name, const TensorHandle& weight) {
  const Shape shape = weight.GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "QuantizeTensorToInt8Channel expects a 2-D matrix for ", name));
  }
  const int rows = shape[0];
  const int cols = shape[1];
  if (weight.GetBufferPtr() == nullptr) {
    return TensorHandle(TensorInit{
        .name = std::string(name),
        .type = Type::kI8,
        .shape = {rows, cols},
        .quantization = std::make_shared<PerChannelAffineQuantization>(
            std::vector<float>(rows, 1.0f), std::vector<int64_t>(1, 0),
            /*quantized_dimension=*/0)});
  }
  std::vector<int8_t> quantized(static_cast<size_t>(rows) * cols);
  std::vector<float> scales(rows);
  LRT_TENSOR_RETURN_IF_ERROR(ForEachRowAsFp32Parallel(
      weight, rows, cols, [&](int r, absl::Span<const float> row) {
        float amax = 0.0f;
        for (float v : row) amax = std::max(amax, std::abs(v));
        const float scale =
            std::max(amax / 127.0f, std::numeric_limits<float>::min());
        scales[r] = scale;
        int8_t* out = quantized.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
          const float q = std::nearbyint(row[c] / scale);
          out[c] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
        }
      }));
  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI8,
                 .shape = {rows, cols},
                 .buffer = std::move(quantized),
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::move(scales), std::vector<int64_t>(1, 0),
                     /*quantized_dimension=*/0)});
}

absl::StatusOr<TensorHandle> QuantizeTensorToInt4Channel(
    absl::string_view name, const TensorHandle& weight) {
  const Shape shape = weight.GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      shape[1] % 2 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "QuantizeTensorToInt4Channel expects a 2-D [rows, cols] matrix with "
        "even cols for ",
        name));
  }
  if (shape[0] < 2) {
    return QuantizeTensorToInt8Channel(name, weight);
  }
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t total_elements = static_cast<size_t>(rows) * cols;
  if (weight.GetBufferPtr() == nullptr) {
    return TensorHandle(TensorInit{
        .name = std::string(name),
        .type = Type::kI4,
        .shape = {rows, cols},
        .quantization = std::make_shared<PerChannelAffineQuantization>(
            std::vector<float>(rows, 1.0f), std::vector<int64_t>{},
            /*quantized_dimension=*/0)});
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, weight.GetBuffer());
  LockedBufferSpan<const std::byte> locked = src_buf.Lock();
  std::vector<float> probe_row(cols);
  LRT_TENSOR_RETURN_IF_ERROR(ReadRowAsFp32(weight, locked.data(), locked.size(),
                                           rows - 1,
                                           absl::MakeSpan(probe_row)));

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate INT4 channel buffer for ", name));
  }
  int4_t* packed = dst_buf->Span<int4_t>().data();
  std::vector<float> scales(rows);

  const std::optional<SymmetricQ4_0View> q4_view =
      TryGetSymmetricQ4_0View(weight, locked, rows, cols);
  ParallelQuantizeRows(rows, cols, [&](int r_begin, int r_end) {
    std::vector<float> row(cols);
    for (int r = r_begin; r < r_end; ++r) {
      if (q4_view.has_value()) {
        const size_t blocks_per_row =
            static_cast<size_t>(cols) / kQ4_0BlockSize;
        const size_t row_blk_base = static_cast<size_t>(r) * blocks_per_row;
        const int4_t* row_src =
            q4_view->packed + static_cast<size_t>(r) * (cols / 2);
        for (size_t b = 0; b < blocks_per_row; ++b) {
          UnpackSymmetricQ4_0Block(row_src + b * (kQ4_0BlockSize / 2),
                                   q4_view->scales[row_blk_base + b],
                                   row.data() + b * kQ4_0BlockSize);
        }
      } else {
        (void)ReadRowAsFp32(weight, locked.data(), locked.size(), r,
                            absl::MakeSpan(row));
      }
      float min_val = row[0];
      float max_val = row[0];
      for (int c = 1; c < cols; ++c) {
        min_val = std::min(min_val, row[c]);
        max_val = std::max(max_val, row[c]);
      }
      float scale =
          std::max({std::abs(min_val) / 8.0f, std::abs(max_val) / 7.0f,
                    std::numeric_limits<float>::min()});
      const auto quantize_q4 = [](float x, float inv_s) -> int {
        const float scaled = x * inv_s;
        if (!std::isfinite(scaled)) {
          return std::isnan(scaled) ? 0 : (scaled > 0.0f ? 7 : -8);
        }
        return static_cast<int>(
            std::clamp(std::nearbyint(scaled), -8.0f, 7.0f));
      };
      for (int iter = 0; iter < 3; ++iter) {
        const float inv_s = 1.0f / scale;
        float num = 0.0f;
        float den = 0.0f;
        for (int c = 0; c < cols; ++c) {
          const float qf = static_cast<float>(quantize_q4(row[c], inv_s));
          num += row[c] * qf;
          den += qf * qf;
        }
        if (den > 0.0f) {
          const float candidate = num / den;
          if (std::isfinite(candidate) &&
              candidate >= std::numeric_limits<float>::min()) {
            const float diff = std::abs(candidate - scale);
            scale = candidate;
            if (diff <= 1e-6f * scale) break;
          }
        }
      }
      scales[r] = scale;
      const float inv_scale = 1.0f / scale;
      int4_t* row_packed = packed + static_cast<size_t>(r) * (cols / 2);
      for (int c = 0; c < cols; c += 2) {
        const int q0 = quantize_q4(row[c], inv_scale);
        const int q1 = quantize_q4(row[c + 1], inv_scale);
        row_packed[c / 2].a = static_cast<int8_t>(q0);
        row_packed[c / 2].b = static_cast<int8_t>(q1);
      }
    }
  });

  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI4,
                 .shape = {rows, cols},
                 .buffer = std::move(dst_buf),
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::move(scales), std::vector<int64_t>{},
                     /*quantized_dimension=*/0)});
}

absl::StatusOr<TensorHandle> QuantizeTensorToInt2Channel(
    absl::string_view name, const TensorHandle& weight) {
  const Shape shape = weight.GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      shape[1] % 4 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "QuantizeTensorToInt2Channel expects a 2-D [rows, cols] matrix with "
        "cols divisible by 4 for ",
        name));
  }
  if (shape[0] < 2) {
    return QuantizeTensorToInt8Channel(name, weight);
  }
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t total_elements = static_cast<size_t>(rows) * cols;
#if defined(__ARM_FEATURE_SME2)
  constexpr bool kUseMidRiserZeroPoint = false;
#else
  constexpr bool kUseMidRiserZeroPoint = true;
#endif
  if (weight.GetBufferPtr() == nullptr) {
    ZeroPoints zps = kUseMidRiserZeroPoint
                         ? ZeroPoints::Float(std::vector<float>(rows, -0.5f))
                         : ZeroPoints{};
    return TensorHandle(TensorInit{
        .name = std::string(name),
        .type = Type::kI2,
        .shape = {rows, cols},
        .quantization = std::make_shared<PerChannelAffineQuantization>(
            std::vector<float>(rows, 1.0f), std::move(zps),
            /*quantized_dimension=*/0)});
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, weight.GetBuffer());
  LockedBufferSpan<const std::byte> locked = src_buf.Lock();
  std::vector<float> probe_row(cols);
  LRT_TENSOR_RETURN_IF_ERROR(ReadRowAsFp32(weight, locked.data(), locked.size(),
                                           rows - 1,
                                           absl::MakeSpan(probe_row)));

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI2>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate INT2 channel buffer for ", name));
  }
  int2_t* packed = dst_buf->Span<int2_t>().data();
  std::vector<float> scales(rows);
  const float zp = kUseMidRiserZeroPoint ? -0.5f : 0.0f;

  ParallelQuantizeRows(rows, cols, [&](int r_begin, int r_end) {
    std::vector<float> row(cols);
    for (int r = r_begin; r < r_end; ++r) {
      (void)ReadRowAsFp32(weight, locked.data(), locked.size(), r,
                          absl::MakeSpan(row));
      double sum_sq = 0.0;
      for (int c = 0; c < cols; ++c) {
        sum_sq += static_cast<double>(row[c]) * static_cast<double>(row[c]);
      }
      const float rms =
          static_cast<float>(std::sqrt(sum_sq / std::max(1, cols)));
      float scale = std::max(rms * 0.9957f, std::numeric_limits<float>::min());
      const auto quantize_q2 = [](float x, float inv_s, float z) -> int {
        const float scaled = x * inv_s + z;
        if (!std::isfinite(scaled)) {
          return std::isnan(scaled) ? 0 : (scaled > 0.0f ? 1 : -2);
        }
        return static_cast<int>(
            std::clamp(std::nearbyint(scaled), -2.0f, 1.0f));
      };
      for (int iter = 0; iter < 6; ++iter) {
        const float inv_s = 1.0f / scale;
        double num = 0.0;
        double den = 0.0;
        for (int c = 0; c < cols; ++c) {
          const int q = quantize_q2(row[c], inv_s, zp);
          const double v = static_cast<double>(q) - static_cast<double>(zp);
          num += static_cast<double>(row[c]) * v;
          den += v * v;
        }
        if (den > 0.0) {
          const float candidate = static_cast<float>(num / den);
          if (std::isfinite(candidate) &&
              candidate >= std::numeric_limits<float>::min()) {
            scale = candidate;
          }
        }
      }
      scales[r] = scale;
      const float inv_scale = 1.0f / scale;
      int2_t* row_packed = packed + static_cast<size_t>(r) * (cols / 4);
      for (int c = 0; c < cols; c += 4) {
        const int q0 = quantize_q2(row[c], inv_scale, zp);
        const int q1 = quantize_q2(row[c + 1], inv_scale, zp);
        const int q2 = quantize_q2(row[c + 2], inv_scale, zp);
        const int q3 = quantize_q2(row[c + 3], inv_scale, zp);
        row_packed[c / 4].a = static_cast<int8_t>(q0);
        row_packed[c / 4].b = static_cast<int8_t>(q1);
        row_packed[c / 4].c = static_cast<int8_t>(q2);
        row_packed[c / 4].d = static_cast<int8_t>(q3);
      }
    }
  });

  ZeroPoints zps = kUseMidRiserZeroPoint
                       ? ZeroPoints::Float(std::vector<float>(rows, -0.5f))
                       : ZeroPoints{};
  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI2,
                 .shape = {rows, cols},
                 .buffer = std::move(dst_buf),
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::move(scales), std::move(zps),
                     /*quantized_dimension=*/0)});
}

absl::StatusOr<TensorHandle> QuantizeTensorToInt2Block32(
    absl::string_view name, const TensorHandle& weight) {
  const Shape shape = weight.GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      shape[1] % kQ4_0BlockSize != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "QuantizeTensorToInt2Block32 expects a 2-D [rows, cols] matrix with "
        "cols divisible by ",
        kQ4_0BlockSize, " for ", name));
  }
  if (shape[0] < 2) {
    return QuantizeTensorToInt8Channel(name, weight);
  }
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kQ4_0BlockSize;
  const size_t total_elements = static_cast<size_t>(rows) * cols;
  if (weight.GetBufferPtr() == nullptr) {
    // Bufferless warm-cache stub: leave `scales` empty to avoid allocating
    // tens/hundreds of MB of dummy floats, and retain a 1-element non-zero
    // float zero-point sentinel so downstream lowering knows a `:zp:` tensor
    // must be resolved from the persistent weight cache.
    return TensorHandle(TensorInit{
        .name = std::string(name),
        .type = Type::kI2,
        .shape = {rows, cols},
        .quantization = std::make_shared<BlockwiseQuantization>(
            std::vector<float>{}, ZeroPoints::Float(std::vector<float>{1.0f}),
            kQ4_0BlockSize, /*quantized_dimension=*/0)});
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, weight.GetBuffer());
  LockedBufferSpan<const std::byte> locked = src_buf.Lock();
  std::vector<float> probe_row(cols);
  LRT_TENSOR_RETURN_IF_ERROR(ReadRowAsFp32(weight, locked.data(), locked.size(),
                                           rows - 1,
                                           absl::MakeSpan(probe_row)));

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI2>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate INT2 block-32 buffer for ", name));
  }
  int2_t* packed = dst_buf->Span<int2_t>().data();
  std::vector<float> scales(static_cast<size_t>(rows) * blocks_per_row);
  std::vector<float> float_zps(static_cast<size_t>(rows) * blocks_per_row);

  const std::optional<SymmetricQ4_0View> q4_view =
      TryGetSymmetricQ4_0View(weight, locked, rows, cols);
  ParallelQuantizeRows(rows, cols, [&](int r_begin, int r_end) {
    if (q4_view.has_value()) {
      alignas(16) float blk[kQ4_0BlockSize];
      for (int r = r_begin; r < r_end; ++r) {
        const size_t row_blk_base = static_cast<size_t>(r) * blocks_per_row;
        const int4_t* row_src =
            q4_view->packed + static_cast<size_t>(r) * (cols / 2);
        int2_t* row_packed = packed + static_cast<size_t>(r) * (cols / 4);
        float* row_scales = scales.data() + row_blk_base;
        float* row_fzps = float_zps.data() + row_blk_base;
        for (int b = 0; b < blocks_per_row; ++b) {
          UnpackSymmetricQ4_0Block(row_src + b * (kQ4_0BlockSize / 2),
                                   q4_view->scales[row_blk_base + b], blk);
          QuantizeBlock32AffineInt2(blk, row_packed + b * (kQ4_0BlockSize / 4),
                                    &row_scales[b], &row_fzps[b]);
        }
      }
      return;
    }
    std::vector<float> row(cols);
    for (int r = r_begin; r < r_end; ++r) {
      (void)ReadRowAsFp32(weight, locked.data(), locked.size(), r,
                          absl::MakeSpan(row));
      int2_t* row_packed = packed + static_cast<size_t>(r) * (cols / 4);
      float* row_scales =
          scales.data() + static_cast<size_t>(r) * blocks_per_row;
      float* row_fzps =
          float_zps.data() + static_cast<size_t>(r) * blocks_per_row;
      for (int b = 0; b < blocks_per_row; ++b) {
        QuantizeBlock32AffineInt2(row.data() + b * kQ4_0BlockSize,
                                  row_packed + b * (kQ4_0BlockSize / 4),
                                  &row_scales[b], &row_fzps[b]);
      }
    }
  });

  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI2,
                 .shape = {rows, cols},
                 .buffer = std::move(dst_buf),
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::move(scales), ZeroPoints::Float(std::move(float_zps)),
                     kQ4_0BlockSize, /*quantized_dimension=*/0)});
}

absl::StatusOr<TensorHandle> QuantizeTensorToQ4_0(absl::string_view name,
                                                  const TensorHandle& weight) {
  const Shape shape = weight.GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      shape[1] % kQ4_0BlockSize != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("QuantizeTensorToQ4_0 expects a 2-D [rows, cols] matrix "
                     "with cols divisible by ",
                     kQ4_0BlockSize, " for ", name));
  }
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kQ4_0BlockSize;
  const size_t total_elements = static_cast<size_t>(rows) * cols;
  if (weight.GetBufferPtr() == nullptr) {
    // Bufferless warm-cache stub: omit dummy block-32 scales (resolved from
    // the persistent weight cache).
    auto bq = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{}, std::vector<int64_t>{}, kQ4_0BlockSize,
        /*quantized_dimension=*/0);
    bq->SetPreSanitized(true);
    return TensorHandle(TensorInit{.name = std::string(name),
                                   .type = Type::kI4,
                                   .shape = {rows, cols},
                                   .quantization = std::move(bq)});
  }

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q4_0 buffer for ", name));
  }
  int4_t* packed = dst_buf->Span<int4_t>().data();
  std::vector<float> scales(static_cast<size_t>(rows) * blocks_per_row);
  constexpr float kMaxFp16Normal = 65504.0f;

  LRT_TENSOR_RETURN_IF_ERROR(ForEachRowAsFp32Parallel(
      weight, rows, cols, [&](int r, absl::Span<const float> row) {
        int4_t* row_packed = packed + static_cast<size_t>(r) * (cols / 2);
        float* row_scales =
            scales.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
          const float* block = row.data() + b * kQ4_0BlockSize;
          float min_val = block[0];
          float max_val = block[0];
          for (int j = 1; j < kQ4_0BlockSize; ++j) {
            min_val = std::min(min_val, block[j]);
            max_val = std::max(max_val, block[j]);
          }
          // Positive-scale block-32 symmetric [-8, 7] scale (matching
          // `QuantizeToBlockwiseI4`), rounded through FP16 and clamped to the
          // normal FP16 range.
          const float raw_d =
              std::max(std::abs(min_val) / 8.0f, std::abs(max_val) / 7.0f);
          const float d = static_cast<float>(
              fp16_t(std::clamp(raw_d, kMinFp16Normal, kMaxFp16Normal)));
          row_scales[b] = d;
          const float inv_d = 1.0f / d;
          int4_t* block_packed = row_packed + b * (kQ4_0BlockSize / 2);
          for (int j = 0; j < kQ4_0BlockSize; j += 2) {
            const int q0 = std::clamp(
                static_cast<int>(std::nearbyint(block[j] * inv_d)), -8, 7);
            const int q1 = std::clamp(
                static_cast<int>(std::nearbyint(block[j + 1] * inv_d)), -8, 7);
            block_packed[j / 2].a = static_cast<int8_t>(q0);
            block_packed[j / 2].b = static_cast<int8_t>(q1);
          }
        }
      }));
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kQ4_0BlockSize,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI4,
                                 .shape = {rows, cols},
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

absl::Status LinearWeightQuantizationHooks::OnLoaded(
    absl::string_view model_name, TensorHandle& weight) {
  if (scheme_ == WeightQuantization::kNone) return absl::OkStatus();
  const bool is_prequantized = weight.GetQuantization() != nullptr;
  if (is_prequantized &&
      !RequantizesPrequantizedType(weight.GetType(), scheme_)) {
    return absl::OkStatus();
  }
  if (!is_linear_weight_(model_name)) return absl::OkStatus();
  // Flatten 3-D stacked MoE expert tensors from Hugging Face `.safetensors`
  // checkpoints (`experts.gate_up_proj` `[num_experts, 2 * moe_inter,
  // hidden_size]` and `experts.down_proj` `[num_experts, hidden_size,
  // moe_inter]`) to 2-D `[rows, cols]` so row-wise quantizers can quantize them
  // per row. Check alignment requirements before mutating `weight`'s shape so
  // skipped 3-D tensors keep their original shape.
  const Shape orig_shape = weight.GetShape();
  if (!HasLinearQuantizationShape(orig_shape, scheme_)) {
    return absl::OkStatus();
  }
  const int raw_rows = orig_shape.size() == 3 ? orig_shape[1] : orig_shape[0];
  const int cols = orig_shape.back();
  if (orig_shape.size() == 3) {
    weight.SetShape({orig_shape[0] * orig_shape[1], orig_shape[2]});
  }
  const int rows = weight.GetShape()[0];

  if (is_prequantized &&
      IsLossyRequantization(weight.GetType(), scheme_,
                            weight.GetQuantization().get())) {
    const int bit = LossyTransitionBit(weight.GetType(), scheme_);
    bool should_warn = true;
    if (bit >= 0) {
      const uint64_t flag = uint64_t{1} << bit;
      should_warn = (warned_lossy_transitions_.fetch_or(
                         flag, std::memory_order_relaxed) &
                     flag) == 0;
    }
    if (should_warn) {
      LogLossyRequantizationWarning(weight.GetType(), scheme_, "linear weight");
    }
  }
  switch (scheme_) {
    case WeightQuantization::kNone:
      return absl::OkStatus();
    case WeightQuantization::kInt8Channel: {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          weight, QuantizeTensorToInt8Channel(model_name, weight));
      return absl::OkStatus();
    }
    case WeightQuantization::kQ4_0: {
      LRT_TENSOR_ASSIGN_OR_RETURN(weight,
                                  QuantizeTensorToQ4_0(model_name, weight));
      return absl::OkStatus();
    }
    case WeightQuantization::kInt4Channel: {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          weight, QuantizeTensorToInt4Channel(model_name, weight));
      return absl::OkStatus();
    }
    case WeightQuantization::kMixedQ2Q4Channel:
    case WeightQuantization::kMixedQ2ChannelQ4: {
      const bool is_ple_or_narrow =
          cols < 256 || rows < 2 ||
          absl::StrContains(model_name, "per_layer_") ||
          absl::StrContains(model_name, "embed_tokens_per_layer");
      if (is_ple_or_narrow) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            weight, QuantizeTensorToInt8Channel(model_name, weight));
        return absl::OkStatus();
      }
      const int64_t total_elems = static_cast<int64_t>(rows) * cols;
      const bool is_down_proj = absl::StrContains(model_name, "down_proj") ||
                                absl::StrContains(model_name, "ffn_down");
      const bool is_mlp = absl::StrContains(model_name, "mlp.") ||
                          absl::StrContains(model_name, "ffn_") ||
                          absl::StrContains(model_name, "experts.");
      const bool blockwise_int2 =
          scheme_ == WeightQuantization::kMixedQ2Q4Channel &&
          use_blockwise_int2_;
      const int int2_align = blockwise_int2 ? kQ4_0BlockSize : 4;
      const bool match_q2_channel =
          scheme_ == WeightQuantization::kMixedQ2ChannelQ4 && is_mlp &&
          !is_down_proj && cols % 4 == 0 && raw_rows >= 12288;
      const bool match_q2_mixed =
          scheme_ == WeightQuantization::kMixedQ2Q4Channel && is_mlp &&
          !is_down_proj && cols % int2_align == 0 &&
          total_elems >= 1536LL * 12288LL;
      if (match_q2_channel || match_q2_mixed) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            weight, blockwise_int2
                        ? QuantizeTensorToInt2Block32(model_name, weight)
                        : QuantizeTensorToInt2Channel(model_name, weight));
        return absl::OkStatus();
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          weight, QuantizeTensorToInt4Channel(model_name, weight));
      return absl::OkStatus();
    }
  }
  return absl::OkStatus();
}

absl::flat_hash_map<std::string, std::string> IdentityNameMapping(
    absl::Span<const std::string> checkpoint_names, const NamePredicate& keep) {
  absl::flat_hash_map<std::string, std::string> mapping;
  for (const std::string& name : checkpoint_names) {
    if (keep(name)) mapping.emplace(name, name);
  }
  return mapping;
}

}  // namespace litert::tensor::models::common
