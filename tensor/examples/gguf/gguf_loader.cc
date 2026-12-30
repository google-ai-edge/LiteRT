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

#include "tensor/examples/gguf/gguf_loader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ggml.h"  // from @llama_cpp
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/gguf/gguf_header_reader.h"
#include "tensor/examples/gguf/gguf_parser.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor {
namespace {

constexpr int kBlockSize16 = 16;
constexpr int kBlockSize32 = 32;
// Minimum positive normal FP16 value (2^-14 = 6.103515625e-5f). XNNPACK
// converts blockwise scales to FP16 and rejects non-normal FP16 values.
constexpr float kMinFp16Normal = 6.103515625e-5f;
constexpr float kMaxFp16Normal = 65504.0f;

// Non-linear 4-bit lookup table shared by GGML `IQ4_NL` and `IQ4_XS`
// (`kvalues_iq4nl` in `ggml-common.h`).
constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

float ReadFp16(const uint8_t* ptr) {
  fp16_t val;
  std::memcpy(&val, ptr, sizeof(fp16_t));
  return static_cast<float>(val);
}

size_t BlockSizeForType(uint32_t type) {
  if (type >= GGML_TYPE_COUNT) return 0;
  return static_cast<size_t>(
      std::max<int64_t>(0, ggml_blck_size(static_cast<ggml_type>(type))));
}

size_t TypeBytesPerBlock(uint32_t type) {
  if (type >= GGML_TYPE_COUNT) return 0;
  return ggml_type_size(static_cast<ggml_type>(type));
}

// Packs 16 GGUF nibble-split bytes (`lo = qs[0..15] & 0x0F`,
// `hi = qs[0..15] >> 4`) shifted by `-8` into 16 `int4_t` pairs (`32` signed
// 4-bit integers in `[-8, 7]`).
inline void PackShiftedU4BlockFromSplitNibbles(const uint8_t* qs,
                                               int4_t* block_packed) {
  static_assert(sizeof(int4_t) == 1);
#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || \
    defined(_WIN32)
  auto* out = reinterpret_cast<uint8_t*>(block_packed);
  for (int k = 0; k < 8; ++k) {
    const uint8_t b0 = static_cast<uint8_t>(qs[2 * k] ^ 0x88);
    const uint8_t b1 = static_cast<uint8_t>(qs[2 * k + 1] ^ 0x88);
    out[k] = static_cast<uint8_t>((b0 & 0x0F) | ((b1 & 0x0F) << 4));
    out[8 + k] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0));
  }
#else
  for (int k = 0; k < 8; ++k) {
    const uint8_t b0 = qs[2 * k];
    const uint8_t b1 = qs[2 * k + 1];
    block_packed[k].a = static_cast<int8_t>(static_cast<int>(b0 & 0x0F) - 8);
    block_packed[k].b = static_cast<int8_t>(static_cast<int>(b1 & 0x0F) - 8);
    block_packed[8 + k].a = static_cast<int8_t>(static_cast<int>(b0 >> 4) - 8);
    block_packed[8 + k].b = static_cast<int8_t>(static_cast<int>(b1 >> 4) - 8);
  }
#endif
}

// Packs a 32-byte `Q4_K` chunk (`q[0..31]`) shifted by `-8` into up to two
// 32-element `int4_t` sub-blocks (`dst_lo` from `q & 0x0F`, `dst_hi` from
// `q >> 4`).
inline void PackShiftedU4PairFromQ4KChunk(const uint8_t* q, int4_t* dst_lo,
                                          bool write_lo, int4_t* dst_hi,
                                          bool write_hi) {
  static_assert(sizeof(int4_t) == 1);
#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || \
    defined(_WIN32)
  if (write_lo) {
    auto* out_lo = reinterpret_cast<uint8_t*>(dst_lo);
    for (int k = 0; k < 16; ++k) {
      const uint8_t b0 = static_cast<uint8_t>(q[2 * k] ^ 0x88);
      const uint8_t b1 = static_cast<uint8_t>(q[2 * k + 1] ^ 0x88);
      out_lo[k] = static_cast<uint8_t>((b0 & 0x0F) | ((b1 & 0x0F) << 4));
    }
  }
  if (write_hi) {
    auto* out_hi = reinterpret_cast<uint8_t*>(dst_hi);
    for (int k = 0; k < 16; ++k) {
      const uint8_t b0 = static_cast<uint8_t>(q[2 * k] ^ 0x88);
      const uint8_t b1 = static_cast<uint8_t>(q[2 * k + 1] ^ 0x88);
      out_hi[k] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0));
    }
  }
#else
  if (write_lo) {
    for (int j = 0; j < 32; j += 2) {
      dst_lo[j / 2].a = static_cast<int8_t>(static_cast<int>(q[j] & 0x0F) - 8);
      dst_lo[j / 2].b =
          static_cast<int8_t>(static_cast<int>(q[j + 1] & 0x0F) - 8);
    }
  }
  if (write_hi) {
    for (int j = 0; j < 32; j += 2) {
      dst_hi[j / 2].a = static_cast<int8_t>(static_cast<int>(q[j] >> 4) - 8);
      dst_hi[j / 2].b =
          static_cast<int8_t>(static_cast<int>(q[j + 1] >> 4) - 8);
    }
  }
#endif
}

absl::Status ValidateDequantizableType(uint32_t type,
                                       const ggml_type_traits** out_traits) {
  if (type >= GGML_TYPE_COUNT) {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported GGUF tensor type ", type));
  }
  const auto gtype = static_cast<ggml_type>(type);
  if (gtype == GGML_TYPE_F32) {
    *out_traits = nullptr;
    return absl::OkStatus();
  }
  const ggml_type_traits* traits = ggml_get_type_traits(gtype);
  if (traits == nullptr || traits->to_float == nullptr) {
    return absl::UnimplementedError(absl::StrCat(
        "Unsupported GGUF tensor type ", type, " (", GgmlTypeName(type), ")"));
  }
  *out_traits = traits;
  return absl::OkStatus();
}

void DequantizeWithTraits(const ggml_type_traits* traits, const uint8_t* src,
                          size_t num_elements, float* dst) {
  if (traits == nullptr) {
    std::memcpy(dst, src, num_elements * sizeof(float));
  } else {
    traits->to_float(src, dst, static_cast<int64_t>(num_elements));
  }
}

// Dequantizes `num_elements` values of `type` starting at `src` into `dst`
// using `ggml_get_type_traits(type)->to_float`.
absl::Status DequantizeElements(uint32_t type, const uint8_t* src,
                                size_t num_elements, float* dst) {
  const ggml_type_traits* traits = nullptr;
  LRT_TENSOR_RETURN_IF_ERROR(ValidateDequantizableType(type, &traits));
  const size_t block_size = BlockSizeForType(type);
  const size_t bytes_per_block = TypeBytesPerBlock(type);
  if (block_size > 0 && bytes_per_block > 0 && num_elements % block_size == 0 &&
      num_elements >= 65536) {
    const size_t total_blocks = num_elements / block_size;
    ParallelFor(total_blocks, /*min_grain=*/2048,
                [&](size_t b_begin, size_t b_end) {
                  DequantizeWithTraits(traits, src + b_begin * bytes_per_block,
                                       (b_end - b_begin) * block_size,
                                       dst + b_begin * block_size);
                });
    return absl::OkStatus();
  }
  DequantizeWithTraits(traits, src, num_elements, dst);
  return absl::OkStatus();
}

bool IsLowBitQuantizedType(uint32_t type) {
  switch (type) {
    case kGgmlTypeQ1_0:
    case kGgmlTypeQ2_0:
    case kGgmlTypeQ2_K:
    case kGgmlTypeQ3_K:
    case kGgmlTypeIQ2_XXS:
    case kGgmlTypeIQ2_XS:
    case kGgmlTypeIQ3_XXS:
    case kGgmlTypeIQ1_S:
    case kGgmlTypeIQ4_NL:
    case kGgmlTypeIQ3_S:
    case kGgmlTypeIQ2_S:
    case kGgmlTypeIQ4_XS:
    case kGgmlTypeIQ1_M:
    case kGgmlTypeTQ1_0:
    case kGgmlTypeTQ2_0:
    case kGgmlTypeMXFP4:
    case kGgmlTypeNVFP4:
      return true;
    default:
      return false;
  }
}

// 4-bit GGML formats that `GgufLoader::SetCompactQ4ExpertsBlockSize` may
// re-quantize into compact symmetric block-64 / block-128 `Type::kI4`.
bool IsCompactable4BitType(uint32_t type) {
  return type == kGgmlTypeQ4_0 || type == kGgmlTypeQ4_1 ||
         type == kGgmlTypeQ4_K;
}

bool IsHighBitQuantizedType(uint32_t type) {
  switch (type) {
    case kGgmlTypeQ5_0:
    case kGgmlTypeQ5_1:
    case kGgmlTypeQ5_K:
    case kGgmlTypeQ6_K:
    case kGgmlTypeF8_E4M3:
      return true;
    default:
      return false;
  }
}

struct DecodedScaleMinK4 {
  uint8_t sc = 0;
  uint8_t m = 0;
};

// Decodes 6-bit sub-block scale and min for `Q4_K` / `Q5_K` super-blocks (`j`
// in 0..7).
inline DecodedScaleMinK4 DecodeScaleMinK4(int j, const uint8_t* scales) {
  if (j < 4) {
    return {.sc = static_cast<uint8_t>(scales[j] & 63),
            .m = static_cast<uint8_t>(scales[j + 4] & 63)};
  }
  return {.sc = static_cast<uint8_t>((scales[j + 4] & 0x0F) |
                                     ((scales[j - 4] >> 6) << 4)),
          .m = static_cast<uint8_t>((scales[j + 4] >> 4) |
                                    ((scales[j] >> 6) << 4))};
}

// Packs a 32-element affine unsigned-5-bit block (`w = scale_orig * q_u5 +
// min_offset`, `q_u5[j]` in `[0, 31]`) into signed `int8_t` (`q_s8` in
// `[-128, 127]`) with `w = (*out_scale) * (q_s8 - (*out_zp))`.
//
// When `scale_orig * 0.125f >= kMinFp16Normal`, `q_u5` is left-shifted by 3
// (`q_s8 = 8 * q_u5 - 128` in `[-128, 120]`, `out_scale = scale_orig * 0.125f`)
// so ML Drift FP16 shaders (`w_bias = -w_scale * (128 + w_zp)`) retain 3 extra
// bits of mantissa precision on `w_bias`.
void PackAffineU5BlockToI8(absl::Span<const uint8_t> q_u5, float scale_orig,
                           float min_offset, int8_t* dst_qs, float* out_scale,
                           float* out_zp) {
  constexpr float kMaxFp16Normal = 65504.0f;
  constexpr float kMaxSafeFp16Zp = 32768.0f;
  if (!std::isfinite(scale_orig)) scale_orig = 0.0f;
  if (!std::isfinite(min_offset)) min_offset = 0.0f;

  if (scale_orig * 0.125f >= kMinFp16Normal && scale_orig <= kMaxFp16Normal) {
    const float s8 = scale_orig * 0.125f;
    const float zp8 = -(128.0f + min_offset / s8);
    if (std::isfinite(zp8) && std::abs(zp8) <= kMaxSafeFp16Zp &&
        std::abs(s8 * (128.0f + zp8)) <= kMaxFp16Normal) {
      for (int j = 0; j < kBlockSize32; ++j) {
        dst_qs[j] = static_cast<int8_t>(8 * static_cast<int>(q_u5[j]) - 128);
      }
      *out_scale = s8;
      *out_zp = zp8 == 0.0f ? 0.0f : zp8;
      return;
    }
  }
  if (scale_orig >= kMinFp16Normal && scale_orig <= kMaxFp16Normal) {
    const float zp = -(16.0f + min_offset / scale_orig);
    if (std::isfinite(zp) && std::abs(zp) <= kMaxSafeFp16Zp &&
        std::abs(scale_orig * (128.0f + zp)) <= kMaxFp16Normal) {
      for (int j = 0; j < kBlockSize32; ++j) {
        dst_qs[j] = static_cast<int8_t>(static_cast<int>(q_u5[j]) - 16);
      }
      *out_scale = scale_orig;
      *out_zp = zp == 0.0f ? 0.0f : zp;
      return;
    }
  }
  if (-scale_orig * 0.125f >= kMinFp16Normal && -scale_orig <= kMaxFp16Normal) {
    const float pos_s8 = -scale_orig * 0.125f;
    const float zp8 = 120.0f + min_offset / (-pos_s8);
    if (std::isfinite(zp8) && std::abs(zp8) <= kMaxSafeFp16Zp &&
        std::abs(pos_s8 * (128.0f + zp8)) <= kMaxFp16Normal) {
      for (int j = 0; j < kBlockSize32; ++j) {
        dst_qs[j] = static_cast<int8_t>(120 - 8 * static_cast<int>(q_u5[j]));
      }
      *out_scale = pos_s8;
      *out_zp = zp8 == 0.0f ? 0.0f : zp8;
      return;
    }
  }
  if (-scale_orig >= kMinFp16Normal && -scale_orig <= kMaxFp16Normal) {
    const float pos_scale = -scale_orig;
    const float zp = 15.0f + min_offset / scale_orig;
    if (std::isfinite(zp) && std::abs(zp) <= kMaxSafeFp16Zp &&
        std::abs(pos_scale * (128.0f + zp)) <= kMaxFp16Normal) {
      for (int j = 0; j < kBlockSize32; ++j) {
        dst_qs[j] = static_cast<int8_t>(15 - static_cast<int>(q_u5[j]));
      }
      *out_scale = pos_scale;
      *out_zp = zp == 0.0f ? 0.0f : zp;
      return;
    }
  }

  float vals[kBlockSize32];
  float min_val = 0.0f;
  float max_val = 0.0f;
  for (int j = 0; j < kBlockSize32; ++j) {
    vals[j] = scale_orig * static_cast<float>(q_u5[j]) + min_offset;
    if (j == 0) {
      min_val = vals[0];
      max_val = vals[0];
    } else {
      min_val = std::min(min_val, vals[j]);
      max_val = std::max(max_val, vals[j]);
    }
  }
  if (min_val == 0.0f && max_val == 0.0f) {
    std::memset(dst_qs, 0, kBlockSize32);
    *out_scale = kMinFp16Normal;
    *out_zp = 0.0f;
    return;
  }
  if (min_val == max_val) {
    std::memset(dst_qs, 0, kBlockSize32);
    if (std::abs(min_val) < kMinFp16Normal) {
      *out_scale = kMinFp16Normal;
      *out_zp = -min_val / kMinFp16Normal;
    } else {
      const float s = static_cast<float>(
          fp16_t(std::min(std::abs(min_val), kMaxFp16Normal)));
      *out_scale = s;
      *out_zp = -min_val / s;
    }
    return;
  }
  const float raw_s =
      std::max({kMinFp16Normal, (max_val - min_val) / 255.0f,
                std::abs(min_val) / 16384.0f, std::abs(max_val) / 16384.0f});
  const float s = static_cast<float>(fp16_t(std::min(raw_s, kMaxFp16Normal)));
  const float zp =
      std::clamp(-(128.0f + min_val / s), -kMaxSafeFp16Zp, kMaxSafeFp16Zp);
  *out_scale = s;
  *out_zp = zp == 0.0f ? 0.0f : zp;
  for (int j = 0; j < kBlockSize32; ++j) {
    dst_qs[j] = static_cast<int8_t>(
        std::clamp(static_cast<int>(std::rint(vals[j] / s + zp)), -128, 127));
  }
}

// Packs a 32-element affine unsigned-4-bit block (`w = scale_orig * q_u4 +
// min_offset`, `q_u4[j]` in `[0, 15]`) into signed `int4_t` pairs (`q_s4` in
// `[-8, 7]`) with `w = (*out_scale) * (q_s4 - (*out_zp))`.
void PackAffineU4Block(absl::Span<const uint8_t> q_u4, float scale_orig,
                       float min_offset, int4_t* block_packed, float* out_scale,
                       float* out_zp) {
  constexpr float kMaxFp16Normal = 65504.0f;
  constexpr float kMaxSafeFp16Zp = 32768.0f;
  if (!std::isfinite(scale_orig)) scale_orig = 0.0f;
  if (!std::isfinite(min_offset)) min_offset = 0.0f;

  if (scale_orig >= kMinFp16Normal && scale_orig <= kMaxFp16Normal) {
    const float zp = -(8.0f + min_offset / scale_orig);
    if (std::isfinite(zp) && std::abs(zp) <= kMaxSafeFp16Zp) {
      for (int j = 0; j < kBlockSize32; j += 2) {
        block_packed[j / 2].a =
            static_cast<int8_t>(static_cast<int>(q_u4[j]) - 8);
        block_packed[j / 2].b =
            static_cast<int8_t>(static_cast<int>(q_u4[j + 1]) - 8);
      }
      *out_scale = scale_orig;
      *out_zp = zp == 0.0f ? 0.0f : zp;
      return;
    }
  }
  if (-scale_orig >= kMinFp16Normal && -scale_orig <= kMaxFp16Normal) {
    const float pos_scale = -scale_orig;
    const float zp = 7.0f + min_offset / scale_orig;
    if (std::isfinite(zp) && std::abs(zp) <= kMaxSafeFp16Zp) {
      for (int j = 0; j < kBlockSize32; j += 2) {
        block_packed[j / 2].a =
            static_cast<int8_t>(7 - static_cast<int>(q_u4[j]));
        block_packed[j / 2].b =
            static_cast<int8_t>(7 - static_cast<int>(q_u4[j + 1]));
      }
      *out_scale = pos_scale;
      *out_zp = zp == 0.0f ? 0.0f : zp;
      return;
    }
  }

  float vals[kBlockSize32];
  float min_val = 0.0f;
  float max_val = 0.0f;
  for (int j = 0; j < kBlockSize32; ++j) {
    vals[j] = scale_orig * static_cast<float>(q_u4[j]) + min_offset;
    if (j == 0) {
      min_val = vals[0];
      max_val = vals[0];
    } else {
      min_val = std::min(min_val, vals[j]);
      max_val = std::max(max_val, vals[j]);
    }
  }
  if (min_val == 0.0f && max_val == 0.0f) {
    std::memset(block_packed, 0, (kBlockSize32 / 2) * sizeof(int4_t));
    *out_scale = kMinFp16Normal;
    *out_zp = 0.0f;
    return;
  }
  if (min_val == max_val) {
    std::memset(block_packed, 0, (kBlockSize32 / 2) * sizeof(int4_t));
    if (std::abs(min_val) < kMinFp16Normal) {
      *out_scale = kMinFp16Normal;
      *out_zp = -min_val / kMinFp16Normal;
    } else {
      const float s = static_cast<float>(
          fp16_t(std::min(std::abs(min_val), kMaxFp16Normal)));
      *out_scale = s;
      *out_zp = -min_val / s;
    }
    return;
  }
  const float raw_s =
      std::max({kMinFp16Normal, (max_val - min_val) / 15.0f,
                std::abs(min_val) / 16384.0f, std::abs(max_val) / 16384.0f});
  const float s = static_cast<float>(fp16_t(std::min(raw_s, kMaxFp16Normal)));
  const float zp =
      std::clamp(-(8.0f + min_val / s), -kMaxSafeFp16Zp, kMaxSafeFp16Zp);
  *out_scale = s;
  *out_zp = zp == 0.0f ? 0.0f : zp;
  for (int j = 0; j < kBlockSize32; j += 2) {
    block_packed[j / 2].a = static_cast<int8_t>(
        std::clamp(static_cast<int>(std::rint(vals[j] / s + zp)), -8, 7));
    block_packed[j / 2].b = static_cast<int8_t>(
        std::clamp(static_cast<int>(std::rint(vals[j + 1] / s + zp)), -8, 7));
  }
}

void UnpackQ8_0Into(const Shape& shape, const uint8_t* src, int8_t* dst,
                    float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;

  ParallelFor(
      total_blocks, /*min_grain=*/4096, [&](size_t b_begin, size_t b_end) {
        for (size_t b = b_begin; b < b_end; ++b) {
          const uint8_t* blk = src + b * 34;
          const float d = ReadFp16(blk);
          int8_t* dst_qs = dst + b * kBlockSize32;
          if (!std::isfinite(d) || d == 0.0f) {
            scales[b] = kMinFp16Normal;
            std::memset(dst_qs, 0, kBlockSize32);
            continue;
          }
          if (d >= kMinFp16Normal) {
            scales[b] = d;
            std::memcpy(dst_qs, blk + 2, kBlockSize32);
            continue;
          }
          int8_t qs[kBlockSize32];
          std::memcpy(qs, blk + 2, kBlockSize32);
          if (d < 0.0f && -d >= kMinFp16Normal) {
            bool has_min_int8 = false;
            for (int j = 0; j < kBlockSize32; ++j) {
              if (qs[j] == -128) {
                has_min_int8 = true;
                break;
              }
            }
            if (!has_min_int8) {
              scales[b] = -d;
              for (int j = 0; j < kBlockSize32; ++j) {
                dst_qs[j] = static_cast<int8_t>(-static_cast<int>(qs[j]));
              }
              continue;
            }
          }
          float vals[kBlockSize32];
          float min_val = 0.0f;
          float max_val = 0.0f;
          for (int j = 0; j < kBlockSize32; ++j) {
            vals[j] = static_cast<float>(qs[j]) * d;
            if (j == 0) {
              min_val = vals[0];
              max_val = vals[0];
            } else {
              min_val = std::min(min_val, vals[j]);
              max_val = std::max(max_val, vals[j]);
            }
          }
          if (min_val == 0.0f && max_val == 0.0f) {
            scales[b] = kMinFp16Normal;
            std::memset(dst_qs, 0, kBlockSize32);
            continue;
          }
          const float raw_d =
              std::max(std::abs(min_val) / 128.0f, std::abs(max_val) / 127.0f);
          const float d_pos = static_cast<float>(
              fp16_t(std::clamp(raw_d, kMinFp16Normal, kMaxFp16Normal)));
          scales[b] = d_pos;
          const float inv_d = 1.0f / d_pos;
          for (int j = 0; j < kBlockSize32; ++j) {
            dst_qs[j] = static_cast<int8_t>(std::clamp(
                static_cast<int>(std::rint(vals[j] * inv_d)), -128, 127));
          }
        }
      });
}

// Unpacks a 2-D `Q8_0` tensor (`34` bytes per 32 elements: `fp16 d`, `int8_t
// qs[32]`) directly into `Type::kI8` with `BlockwiseQuantization(32)`.
absl::StatusOr<TensorHandle> UnpackQ8_0Matrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q8_0 buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackQ8_0Into(shape, src, dst_buf->Span<int8_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ4_1Into(const Shape& shape, const uint8_t* src, int4_t* packed,
                    float* scales, float* float_zps) {
  constexpr float kMaxFp16Normal = 65504.0f;
  constexpr float kMaxSafeFp16Zp = 32768.0f;
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;

  ParallelFor(
      total_blocks, /*min_grain=*/4096, [&](size_t b_begin, size_t b_end) {
        uint8_t q_u4[kBlockSize32];
        for (size_t b = b_begin; b < b_end; ++b) {
          const uint8_t* blk = src + b * 20;
          const float d = ReadFp16(blk);
          const float m = ReadFp16(blk + 2);
          const uint8_t* qs = blk + 4;
          int4_t* dst_blk = packed + b * (kBlockSize32 / 2);
          if (std::isfinite(d) && std::isfinite(m) && d >= kMinFp16Normal &&
              d <= kMaxFp16Normal) {
            const float zp = -(8.0f + m / d);
            if (std::isfinite(zp) && std::abs(zp) <= kMaxSafeFp16Zp) {
              PackShiftedU4BlockFromSplitNibbles(qs, dst_blk);
              scales[b] = d;
              float_zps[b] = zp == 0.0f ? 0.0f : zp;
              continue;
            }
          }
          for (int j = 0; j < 16; ++j) {
            q_u4[j] = qs[j] & 0x0F;
            q_u4[j + 16] = qs[j] >> 4;
          }
          PackAffineU4Block(q_u4, d, m, dst_blk, &scales[b], &float_zps[b]);
        }
      });
}

// Unpacks a 2-D `Q4_1` tensor (`20` bytes per 32 elements: `fp16 d`, `fp16 m`,
// `uint8_t qs[16]`) into `Type::kI4` with `BlockwiseQuantization(32)` and exact
// per-block `float_zero_points`.
absl::StatusOr<TensorHandle> UnpackQ4_1Matrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q4_1 buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  std::vector<float> float_zps(total_blocks);
  UnpackQ4_1Into(shape, src, dst_buf->Span<int4_t>().data(), scales.data(),
                 float_zps.data());
  const bool any_non_zero_zp = std::any_of(float_zps.begin(), float_zps.end(),
                                           [](float zp) { return zp != 0.0f; });
  ZeroPoints zps =
      any_non_zero_zp ? ZeroPoints::Float(std::move(float_zps)) : ZeroPoints{};
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), std::move(zps), kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI4,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ4_KInto(const Shape& shape, const uint8_t* src, int4_t* packed,
                    float* scales, float* float_zps) {
  constexpr float kMaxFp16Normal = 65504.0f;
  constexpr float kMaxSafeFp16Zp = 32768.0f;
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(
      total_superblocks, /*min_grain=*/512,
      [&](size_t sb_begin, size_t sb_end) {
        uint8_t q_u4_lo[kBlockSize32];
        uint8_t q_u4_hi[kBlockSize32];
        const uint8_t q_zero[kBlockSize32] = {};
        for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
          const uint8_t* sb = src + sb_idx * 144;
          const float d = ReadFp16(sb);
          const float dmin = ReadFp16(sb + 2);
          const uint8_t* sb_scales = sb + 4;
          const uint8_t* qs = sb + 16;
          const bool finite_hdr = std::isfinite(d) && std::isfinite(dmin);
          for (int chunk = 0; chunk < 4; ++chunk) {
            const int is = 2 * chunk;
            const auto [sc0, m0] = DecodeScaleMinK4(is + 0, sb_scales);
            const auto [sc1, m1] = DecodeScaleMinK4(is + 1, sb_scales);
            const uint8_t* q = qs + chunk * 32;
            const size_t b0 = sb_idx * 8 + static_cast<size_t>(is);
            const size_t b1 = b0 + 1;
            const float min_off0 = -dmin * static_cast<float>(m0);
            const float min_off1 = -dmin * static_cast<float>(m1);
            const float s0 = (sc0 == 0 && m0 > 0 && std::isfinite(dmin) &&
                              dmin >= kMinFp16Normal)
                                 ? dmin
                                 : d * static_cast<float>(sc0);
            const float s1 = (sc1 == 0 && m1 > 0 && std::isfinite(dmin) &&
                              dmin >= kMinFp16Normal)
                                 ? dmin
                                 : d * static_cast<float>(sc1);

            bool fast0 = false;
            if (finite_hdr && sc0 > 0 && s0 >= kMinFp16Normal &&
                s0 <= kMaxFp16Normal) {
              const float zp0 = -(8.0f + min_off0 / s0);
              if (std::isfinite(zp0) && std::abs(zp0) <= kMaxSafeFp16Zp) {
                scales[b0] = s0;
                float_zps[b0] = zp0 == 0.0f ? 0.0f : zp0;
                fast0 = true;
              }
            }
            bool fast1 = false;
            if (finite_hdr && sc1 > 0 && s1 >= kMinFp16Normal &&
                s1 <= kMaxFp16Normal) {
              const float zp1 = -(8.0f + min_off1 / s1);
              if (std::isfinite(zp1) && std::abs(zp1) <= kMaxSafeFp16Zp) {
                scales[b1] = s1;
                float_zps[b1] = zp1 == 0.0f ? 0.0f : zp1;
                fast1 = true;
              }
            }
            if (fast0 || fast1) {
              PackShiftedU4PairFromQ4KChunk(
                  q, packed + b0 * (kBlockSize32 / 2), fast0,
                  packed + b1 * (kBlockSize32 / 2), fast1);
            }
            if (!fast0) {
              if (sc0 != 0) {
                for (int l = 0; l < 32; ++l) q_u4_lo[l] = q[l] & 0x0F;
              }
              const absl::Span<const uint8_t> u0 =
                  (sc0 == 0) ? absl::MakeConstSpan(q_zero)
                             : absl::MakeConstSpan(q_u4_lo);
              PackAffineU4Block(u0, s0, min_off0,
                                packed + b0 * (kBlockSize32 / 2), &scales[b0],
                                &float_zps[b0]);
            }
            if (!fast1) {
              if (sc1 != 0) {
                for (int l = 0; l < 32; ++l) q_u4_hi[l] = q[l] >> 4;
              }
              const absl::Span<const uint8_t> u1 =
                  (sc1 == 0) ? absl::MakeConstSpan(q_zero)
                             : absl::MakeConstSpan(q_u4_hi);
              PackAffineU4Block(u1, s1, min_off1,
                                packed + b1 * (kBlockSize32 / 2), &scales[b1],
                                &float_zps[b1]);
            }
          }
        }
      });
}

// Unpacks a 2-D `Q4_K` tensor (`144` bytes per 256-element super-block = 8
// sub-blocks of 32) into `Type::kI4` with `BlockwiseQuantization(32)` and exact
// per-sub-block `float_zero_points`.
absl::StatusOr<TensorHandle> UnpackQ4_KMatrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 8;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q4_K buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  std::vector<float> float_zps(total_blocks);
  UnpackQ4_KInto(shape, src, dst_buf->Span<int4_t>().data(), scales.data(),
                 float_zps.data());
  const bool any_non_zero_zp = std::any_of(float_zps.begin(), float_zps.end(),
                                           [](float zp) { return zp != 0.0f; });
  ZeroPoints zps =
      any_non_zero_zp ? ZeroPoints::Float(std::move(float_zps)) : ZeroPoints{};
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), std::move(zps), kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI4,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ5_KInto(const Shape& shape, const uint8_t* src, int8_t* dst,
                    float* scales, float* float_zps) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(
      total_superblocks, /*min_grain=*/512,
      [&](size_t sb_begin, size_t sb_end) {
        uint8_t q_u5_lo[kBlockSize32];
        uint8_t q_u5_hi[kBlockSize32];
        const uint8_t q_zero[kBlockSize32] = {};
        for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
          const uint8_t* sb = src + sb_idx * 176;
          const float d = ReadFp16(sb);
          const float dmin = ReadFp16(sb + 2);
          const uint8_t* sb_scales = sb + 4;
          const uint8_t* qh = sb + 16;
          const uint8_t* qs = sb + 48;
          for (int chunk = 0; chunk < 4; ++chunk) {
            const int is = 2 * chunk;
            const auto [sc0, m0] = DecodeScaleMinK4(is + 0, sb_scales);
            const auto [sc1, m1] = DecodeScaleMinK4(is + 1, sb_scales);
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * chunk));
            const uint8_t u2 = static_cast<uint8_t>(2u << (2 * chunk));
            const uint8_t* ql = qs + chunk * 32;
            for (int l = 0; l < 32; ++l) {
              q_u5_lo[l] = static_cast<uint8_t>((ql[l] & 0x0F) |
                                                ((qh[l] & u1) ? 16u : 0u));
              q_u5_hi[l] = static_cast<uint8_t>((ql[l] >> 4) |
                                                ((qh[l] & u2) ? 16u : 0u));
            }
            const size_t b0 = sb_idx * 8 + static_cast<size_t>(is);
            const size_t b1 = b0 + 1;
            const float s0 = (sc0 == 0 && m0 > 0 && std::isfinite(dmin) &&
                              dmin >= kMinFp16Normal)
                                 ? dmin
                                 : d * static_cast<float>(sc0);
            const absl::Span<const uint8_t> u0 =
                (sc0 == 0) ? absl::MakeConstSpan(q_zero)
                           : absl::MakeConstSpan(q_u5_lo);
            PackAffineU5BlockToI8(u0, s0, -dmin * static_cast<float>(m0),
                                  dst + b0 * kBlockSize32, &scales[b0],
                                  &float_zps[b0]);

            const float s1 = (sc1 == 0 && m1 > 0 && std::isfinite(dmin) &&
                              dmin >= kMinFp16Normal)
                                 ? dmin
                                 : d * static_cast<float>(sc1);
            const absl::Span<const uint8_t> u1_span =
                (sc1 == 0) ? absl::MakeConstSpan(q_zero)
                           : absl::MakeConstSpan(q_u5_hi);
            PackAffineU5BlockToI8(u1_span, s1, -dmin * static_cast<float>(m1),
                                  dst + b1 * kBlockSize32, &scales[b1],
                                  &float_zps[b1]);
          }
        }
      });
}

// Unpacks a 2-D `Q5_K` tensor (`176` bytes per 256-element super-block = 8
// sub-blocks of 32: `fp16 d`, `fp16 dmin`, `scales[12]`, `qh[32]`, `qs[128]`)
// losslessly into `Type::kI8` with `BlockwiseQuantization(32)` and exact
// per-sub-block `float_zero_points`.
absl::StatusOr<TensorHandle> UnpackQ5_KMatrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 8;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q5_K buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  std::vector<float> float_zps(total_blocks);
  UnpackQ5_KInto(shape, src, dst_buf->Span<int8_t>().data(), scales.data(),
                 float_zps.data());
  const bool any_non_zero_zp = std::any_of(float_zps.begin(), float_zps.end(),
                                           [](float zp) { return zp != 0.0f; });
  ZeroPoints zps =
      any_non_zero_zp ? ZeroPoints::Float(std::move(float_zps)) : ZeroPoints{};
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), std::move(zps), kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ6_KInto(const Shape& shape, const uint8_t* src, int8_t* dst,
                    float* scales) {
  constexpr float kMaxFp16Normal = 65504.0f;
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(
      total_superblocks, /*min_grain=*/512,
      [&](size_t sb_begin, size_t sb_end) {
        int q6[kBlockSize32];
        float vals[kBlockSize32];
        for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
          const uint8_t* sb = src + sb_idx * 210;
          const uint8_t* sb_ql = sb;
          const uint8_t* sb_qh = sb + 128;
          const int8_t* sb_sc = reinterpret_cast<const int8_t*>(sb + 192);
          const float d = ReadFp16(sb + 208);

          for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql = sb_ql + half_idx * 64;
            const uint8_t* qh = sb_qh + half_idx * 32;
            const int8_t* sc = sb_sc + half_idx * 8;

            for (int b_local = 0; b_local < 4; ++b_local) {
              const size_t b =
                  sb_idx * 8 + static_cast<size_t>(half_idx * 4 + b_local);
              int8_t* dst_qs = dst + b * kBlockSize32;
              const int8_t sc_a = sc[2 * b_local];
              const int8_t sc_b = sc[2 * b_local + 1];
              if (!std::isfinite(d) || d == 0.0f || (sc_a == 0 && sc_b == 0)) {
                scales[b] = kMinFp16Normal;
                std::memset(dst_qs, 0, kBlockSize32);
                continue;
              }

              const int ql_offset = (b_local & 1) * 32;
              const int ql_shift = (b_local >= 2) ? 4 : 0;
              const int qh_shift = 2 * b_local;
              for (int l = 0; l < kBlockSize32; ++l) {
                const uint8_t lo4 = (ql[ql_offset + l] >> ql_shift) & 0x0F;
                const uint8_t hi2 = (qh[l] >> qh_shift) & 0x03;
                q6[l] = static_cast<int>(lo4 | (hi2 << 4)) - 32;
              }

              if (sc_a == sc_b) {
                const float s = d * static_cast<float>(sc_a);
                const float abs_s = std::abs(s);
                if (abs_s >= kMinFp16Normal && abs_s <= kMaxFp16Normal) {
                  scales[b] = abs_s;
                  if (s >= 0.0f) {
                    for (int l = 0; l < kBlockSize32; ++l) {
                      dst_qs[l] = static_cast<int8_t>(q6[l]);
                    }
                  } else {
                    for (int l = 0; l < kBlockSize32; ++l) {
                      dst_qs[l] = static_cast<int8_t>(-q6[l]);
                    }
                  }
                  continue;
                }
              }

              const float s_a = d * static_cast<float>(sc_a);
              const float s_b = d * static_cast<float>(sc_b);
              float min_val = 0.0f;
              float max_val = 0.0f;
              for (int l = 0; l < 16; ++l) {
                vals[l] = s_a * static_cast<float>(q6[l]);
                if (l == 0) {
                  min_val = vals[0];
                  max_val = vals[0];
                } else {
                  min_val = std::min(min_val, vals[l]);
                  max_val = std::max(max_val, vals[l]);
                }
              }
              for (int l = 16; l < kBlockSize32; ++l) {
                vals[l] = s_b * static_cast<float>(q6[l]);
                min_val = std::min(min_val, vals[l]);
                max_val = std::max(max_val, vals[l]);
              }
              if (min_val == 0.0f && max_val == 0.0f) {
                scales[b] = kMinFp16Normal;
                std::memset(dst_qs, 0, kBlockSize32);
                continue;
              }
              const float raw_d = std::max(std::abs(min_val) / 128.0f,
                                           std::abs(max_val) / 127.0f);
              const float d_pos = static_cast<float>(
                  fp16_t(std::clamp(raw_d, kMinFp16Normal, kMaxFp16Normal)));
              scales[b] = d_pos;
              const float inv_d = 1.0f / d_pos;
              for (int l = 0; l < kBlockSize32; ++l) {
                dst_qs[l] = static_cast<int8_t>(std::clamp(
                    static_cast<int>(std::rint(vals[l] * inv_d)), -128, 127));
              }
            }
          }
        }
      });
}

// Unpacks a 2-D `Q6_K` tensor (`210` bytes per 256-element super-block = 16
// sub-blocks of 16: `ql[128]`, `qh[64]`, `int8_t scales[16]`, `fp16 d`) into
// `Type::kI8` with symmetric `BlockwiseQuantization(32)` by pairing adjacent
// 16-element sub-blocks.
absl::StatusOr<TensorHandle> UnpackQ6_KMatrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 8;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q6_K buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackQ6_KInto(shape, src, dst_buf->Span<int8_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

// Packs a 16-element affine unsigned-2-bit sub-block (`w = scale_orig * q_u2 +
// min_offset`, `q_u2[j]` in `[0, 3]`) into 4 `int2_t` quads (`q_s2` in
// `[-2, 1]`) with `w = (*out_scale) * (q_s2 - (*out_zp))`.
void PackAffineU2Block(absl::Span<const uint8_t> q_u2, float scale_orig,
                       float min_offset, int2_t* block_packed, float* out_scale,
                       float* out_zp) {
  if (!std::isfinite(scale_orig)) scale_orig = 0.0f;
  if (!std::isfinite(min_offset)) min_offset = 0.0f;

  if (scale_orig >= std::numeric_limits<float>::min()) {
    const float zp = -(2.0f + min_offset / scale_orig);
    if (std::isfinite(zp)) {
      for (int k = 0; k < kBlockSize16 / 4; ++k) {
        block_packed[k] = int2_t{
            .a = static_cast<int8_t>(static_cast<int>(q_u2[4 * k]) - 2),
            .b = static_cast<int8_t>(static_cast<int>(q_u2[4 * k + 1]) - 2),
            .c = static_cast<int8_t>(static_cast<int>(q_u2[4 * k + 2]) - 2),
            .d = static_cast<int8_t>(static_cast<int>(q_u2[4 * k + 3]) - 2),
        };
      }
      *out_scale = scale_orig;
      *out_zp = zp == 0.0f ? 0.0f : zp;
      return;
    }
  }
  if (-scale_orig >= std::numeric_limits<float>::min()) {
    const float pos_scale = -scale_orig;
    const float zp = 1.0f + min_offset / scale_orig;
    if (std::isfinite(zp)) {
      for (int k = 0; k < kBlockSize16 / 4; ++k) {
        block_packed[k] = int2_t{
            .a = static_cast<int8_t>(1 - static_cast<int>(q_u2[4 * k])),
            .b = static_cast<int8_t>(1 - static_cast<int>(q_u2[4 * k + 1])),
            .c = static_cast<int8_t>(1 - static_cast<int>(q_u2[4 * k + 2])),
            .d = static_cast<int8_t>(1 - static_cast<int>(q_u2[4 * k + 3])),
        };
      }
      *out_scale = pos_scale;
      *out_zp = zp == 0.0f ? 0.0f : zp;
      return;
    }
  }

  float vals[kBlockSize16];
  float min_val = 0.0f;
  float max_val = 0.0f;
  for (int j = 0; j < kBlockSize16; ++j) {
    vals[j] = scale_orig * static_cast<float>(q_u2[j]) + min_offset;
    if (j == 0) {
      min_val = vals[0];
      max_val = vals[0];
    } else {
      min_val = std::min(min_val, vals[j]);
      max_val = std::max(max_val, vals[j]);
    }
  }
  if (min_val == 0.0f && max_val == 0.0f) {
    std::memset(block_packed, 0, (kBlockSize16 / 4) * sizeof(int2_t));
    *out_scale = kMinFp16Normal;
    *out_zp = 0.0f;
    return;
  }
  if (min_val == max_val) {
    std::memset(block_packed, 0, (kBlockSize16 / 4) * sizeof(int2_t));
    const float s = std::max(std::abs(min_val), kMinFp16Normal);
    *out_scale = s;
    *out_zp = -min_val / s;
    return;
  }
  const float s = std::max(kMinFp16Normal, (max_val - min_val) / 3.0f);
  const float zp = -(2.0f + min_val / s);
  *out_scale = s;
  *out_zp = zp == 0.0f ? 0.0f : zp;
  for (int k = 0; k < kBlockSize16 / 4; ++k) {
    block_packed[k] = int2_t{
        .a = static_cast<int8_t>(std::clamp(
            static_cast<int>(std::rint(vals[4 * k] / s + zp)), -2, 1)),
        .b = static_cast<int8_t>(std::clamp(
            static_cast<int>(std::rint(vals[4 * k + 1] / s + zp)), -2, 1)),
        .c = static_cast<int8_t>(std::clamp(
            static_cast<int>(std::rint(vals[4 * k + 2] / s + zp)), -2, 1)),
        .d = static_cast<int8_t>(std::clamp(
            static_cast<int>(std::rint(vals[4 * k + 3] / s + zp)), -2, 1)),
    };
  }
}

void UnpackQ2_KInto(const Shape& shape, const uint8_t* src, int2_t* packed,
                    float* scales, float* float_zps) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(total_superblocks, /*min_grain=*/512,
              [&](size_t sb_begin, size_t sb_end) {
                uint8_t q_u2[kBlockSize16];
                const uint8_t q_zero[kBlockSize16] = {};
                for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
                  const uint8_t* sb = src + sb_idx * 84;
                  const uint8_t* sb_scales = sb;
                  const uint8_t* sb_qs = sb + 16;
                  const float d = ReadFp16(sb + 80);
                  const float dmin = ReadFp16(sb + 82);
                  for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint8_t* q = sb_qs + half_idx * 32;
                    for (int j = 0; j < 4; ++j) {
                      const int shift = 2 * j;
                      for (int sub = 0; sub < 2; ++sub) {
                        const int is = half_idx * 8 + 2 * j + sub;
                        const size_t b = sb_idx * 16 + static_cast<size_t>(is);
                        const uint8_t sc = sb_scales[is];
                        const uint8_t sc_lo = sc & 0x0F;
                        const uint8_t sc_hi = sc >> 4;
                        const float dl = d * static_cast<float>(sc_lo);
                        const float min_off = -dmin * static_cast<float>(sc_hi);
                        if (sc_lo != 0) {
                          const uint8_t* q_sub = q + sub * 16;
                          for (int l = 0; l < kBlockSize16; ++l) {
                            q_u2[l] = (q_sub[l] >> shift) & 0x03;
                          }
                        }
                        PackAffineU2Block(
                            (sc_lo == 0) ? absl::MakeConstSpan(q_zero)
                                         : absl::MakeConstSpan(q_u2),
                            dl, min_off, packed + b * (kBlockSize16 / 4),
                            &scales[b], &float_zps[b]);
                      }
                    }
                  }
                }
              });
}

// Unpacks a 2-D `Q2_K` tensor (`84` bytes per 256-element super-block = 16
// sub-blocks of 16: `scales[16]`, `qs[64]`, `fp16 d`, `fp16 dmin`) losslessly
// into `Type::kI2` with `BlockwiseQuantization(16)` and exact per-sub-block
// `float_zero_points`.
absl::StatusOr<TensorHandle> UnpackQ2_KMatrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 16;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI2>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q2_K buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  std::vector<float> float_zps(total_blocks);
  UnpackQ2_KInto(shape, src, dst_buf->Span<int2_t>().data(), scales.data(),
                 float_zps.data());
  const bool any_non_zero_zp = std::any_of(float_zps.begin(), float_zps.end(),
                                           [](float zp) { return zp != 0.0f; });
  ZeroPoints zps =
      any_non_zero_zp ? ZeroPoints::Float(std::move(float_zps)) : ZeroPoints{};
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), std::move(zps), kBlockSize16,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI2,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ6_KSubblocksInto(const Shape& shape, const uint8_t* src,
                             int8_t* dst, float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(
      total_superblocks, /*min_grain=*/512,
      [&](size_t sb_begin, size_t sb_end) {
        for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
          const uint8_t* sb = src + sb_idx * 210;
          const uint8_t* sb_ql = sb;
          const uint8_t* sb_qh = sb + 128;
          const float d = ReadFp16(sb + 208);

          for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql = sb_ql + half_idx * 64;
            const uint8_t* qh = sb_qh + half_idx * 32;

            for (int b_local = 0; b_local < 4; ++b_local) {
              const int ql_offset = (b_local & 1) * 32;
              const int ql_shift = (b_local >= 2) ? 4 : 0;
              const int qh_shift = 2 * b_local;

              for (int sub = 0; sub < 2; ++sub) {
                const int is = half_idx * 8 + 2 * b_local + sub;
                const size_t b = sb_idx * 16 + static_cast<size_t>(is);
                int8_t* dst_qs = dst + b * kBlockSize16;
                const float s =
                    d * static_cast<float>(static_cast<int8_t>(sb[192 + is]));
                if (!std::isfinite(s) ||
                    std::abs(s) < std::numeric_limits<float>::min()) {
                  scales[b] = kMinFp16Normal;
                  std::memset(dst_qs, 0, kBlockSize16);
                  continue;
                }
                scales[b] = std::abs(s);
                const int sign = (s >= 0.0f) ? 1 : -1;
                const uint8_t* ql_sub = ql + ql_offset + sub * 16;
                const uint8_t* qh_sub = qh + sub * 16;
                for (int l = 0; l < kBlockSize16; ++l) {
                  const uint8_t lo4 = (ql_sub[l] >> ql_shift) & 0x0F;
                  const uint8_t hi2 = (qh_sub[l] >> qh_shift) & 0x03;
                  const int q6 = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                  dst_qs[l] = static_cast<int8_t>(sign * q6);
                }
              }
            }
          }
        }
      });
}

// Unpacks a 2-D `Q6_K` tensor (`210` bytes per 256-element super-block = 16
// sub-blocks of 16) losslessly into `Type::kI8` with symmetric
// `BlockwiseQuantization(16)`.
absl::StatusOr<TensorHandle> UnpackQ6_KSubblockMatrix(absl::string_view name,
                                                      const Shape& shape,
                                                      const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 16;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q6_K buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackQ6_KSubblocksInto(shape, src, dst_buf->Span<int8_t>().data(),
                          scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize16,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackIQ4_NLInto(const Shape& shape, const uint8_t* src, int8_t* dst,
                      float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;

  ParallelFor(total_blocks, /*min_grain=*/4096,
              [&](size_t b_begin, size_t b_end) {
                for (size_t b = b_begin; b < b_end; ++b) {
                  const uint8_t* blk = src + b * 18;
                  const float d = ReadFp16(blk);
                  const uint8_t* qs = blk + 2;
                  int8_t* dst_qs = dst + b * kBlockSize32;
                  if (!std::isfinite(d) ||
                      std::abs(d) < std::numeric_limits<float>::min()) {
                    scales[b] = kMinFp16Normal;
                    std::memset(dst_qs, 0, kBlockSize32);
                    continue;
                  }
                  scales[b] = std::abs(d);
                  const int sign = (d >= 0.0f) ? 1 : -1;
                  for (int j = 0; j < 16; ++j) {
                    dst_qs[j] = static_cast<int8_t>(
                        sign * static_cast<int>(kValuesIq4Nl[qs[j] & 0x0F]));
                    dst_qs[j + 16] = static_cast<int8_t>(
                        sign * static_cast<int>(kValuesIq4Nl[qs[j] >> 4]));
                  }
                }
              });
}

// Unpacks a 2-D `IQ4_NL` tensor (`18` bytes per 32 elements: `fp16 d`,
// `uint8_t qs[16]`) losslessly via `kValuesIq4Nl` into `Type::kI8` with
// symmetric `BlockwiseQuantization(32)`.
absl::StatusOr<TensorHandle> UnpackIQ4_NLMatrix(absl::string_view name,
                                                const Shape& shape,
                                                const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate IQ4_NL buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackIQ4_NLInto(shape, src, dst_buf->Span<int8_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackIQ4_XSInto(const Shape& shape, const uint8_t* src, int8_t* dst,
                      float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(total_superblocks, /*min_grain=*/512,
              [&](size_t sb_begin, size_t sb_end) {
                for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
                  const uint8_t* sb = src + sb_idx * 136;
                  const float d = ReadFp16(sb);
                  uint16_t scales_h = 0;
                  std::memcpy(&scales_h, sb + 2, sizeof(uint16_t));
                  const uint8_t* scales_l = sb + 4;
                  const uint8_t* sb_qs = sb + 8;
                  for (int ib = 0; ib < 8; ++ib) {
                    const size_t b = sb_idx * 8 + static_cast<size_t>(ib);
                    int8_t* dst_qs = dst + b * kBlockSize32;
                    const int ls =
                        ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                        (((scales_h >> (2 * ib)) & 0x03) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    if (!std::isfinite(dl) ||
                        std::abs(dl) < std::numeric_limits<float>::min()) {
                      scales[b] = kMinFp16Normal;
                      std::memset(dst_qs, 0, kBlockSize32);
                      continue;
                    }
                    scales[b] = std::abs(dl);
                    const int sign = (dl >= 0.0f) ? 1 : -1;
                    const uint8_t* qs = sb_qs + ib * 16;
                    for (int j = 0; j < 16; ++j) {
                      dst_qs[j] = static_cast<int8_t>(
                          sign * static_cast<int>(kValuesIq4Nl[qs[j] & 0x0F]));
                      dst_qs[j + 16] = static_cast<int8_t>(
                          sign * static_cast<int>(kValuesIq4Nl[qs[j] >> 4]));
                    }
                  }
                }
              });
}

// Unpacks a 2-D `IQ4_XS` tensor (`136` bytes per 256-element super-block = 8
// sub-blocks of 32: `fp16 d`, `uint16_t scales_h`, `uint8_t scales_l[4]`,
// `uint8_t qs[128]`) losslessly via `kValuesIq4Nl` into `Type::kI8` with
// symmetric `BlockwiseQuantization(32)`.
absl::StatusOr<TensorHandle> UnpackIQ4_XSMatrix(absl::string_view name,
                                                const Shape& shape,
                                                const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 8;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate IQ4_XS buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackIQ4_XSInto(shape, src, dst_buf->Span<int8_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ3_KInto(const Shape& shape, const uint8_t* src, int4_t* packed,
                    float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;

  ParallelFor(
      total_superblocks, /*min_grain=*/512,
      [&](size_t sb_begin, size_t sb_end) {
        for (size_t sb_idx = sb_begin; sb_idx < sb_end; ++sb_idx) {
          const uint8_t* sb = src + sb_idx * 110;
          const uint8_t* sb_hmask = sb;
          const uint8_t* sb_qs = sb + 32;
          const uint8_t* sb_scales = sb + 96;
          const float d_all = ReadFp16(sb + 108);

          uint8_t sc_raw[16];
          for (int k = 0; k < 4; ++k) {
            sc_raw[k] =
                static_cast<uint8_t>((sb_scales[k] & 0x0F) |
                                     (((sb_scales[8 + k] >> 0) & 0x03) << 4));
            sc_raw[4 + k] =
                static_cast<uint8_t>((sb_scales[4 + k] & 0x0F) |
                                     (((sb_scales[8 + k] >> 2) & 0x03) << 4));
            sc_raw[8 + k] =
                static_cast<uint8_t>(((sb_scales[k] >> 4) & 0x0F) |
                                     (((sb_scales[8 + k] >> 4) & 0x03) << 4));
            sc_raw[12 + k] =
                static_cast<uint8_t>(((sb_scales[4 + k] >> 4) & 0x0F) |
                                     (((sb_scales[8 + k] >> 6) & 0x03) << 4));
          }

          for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* q = sb_qs + half_idx * 32;
            for (int j = 0; j < 4; ++j) {
              const int shift = 2 * j;
              const uint8_t m = static_cast<uint8_t>(1u << (half_idx * 4 + j));
              for (int sub = 0; sub < 2; ++sub) {
                const int is = half_idx * 8 + 2 * j + sub;
                const size_t b = sb_idx * 16 + static_cast<size_t>(is);
                int4_t* dst_blk = packed + b * (kBlockSize16 / 2);
                const float dl = d_all * static_cast<float>(
                                             static_cast<int>(sc_raw[is]) - 32);
                if (!std::isfinite(dl) ||
                    std::abs(dl) < std::numeric_limits<float>::min()) {
                  scales[b] = kMinFp16Normal;
                  std::memset(dst_blk, 0, (kBlockSize16 / 2) * sizeof(int4_t));
                  continue;
                }
                scales[b] = std::abs(dl);
                const int sign = (dl >= 0.0f) ? 1 : -1;
                const uint8_t* q_sub = q + sub * 16;
                const uint8_t* hm_sub = sb_hmask + sub * 16;
                for (int l = 0; l < kBlockSize16; l += 2) {
                  const int q0 = static_cast<int>((q_sub[l] >> shift) & 0x03) -
                                 ((hm_sub[l] & m) ? 0 : 4);
                  const int q1 =
                      static_cast<int>((q_sub[l + 1] >> shift) & 0x03) -
                      ((hm_sub[l + 1] & m) ? 0 : 4);
                  dst_blk[l / 2] = int4_t{
                      .a = static_cast<int8_t>(sign * q0),
                      .b = static_cast<int8_t>(sign * q1),
                  };
                }
              }
            }
          }
        }
      });
}

// Unpacks a 2-D `Q3_K` tensor (`110` bytes per 256-element super-block = 16
// sub-blocks of 16: `hmask[32]`, `qs[64]`, `scales[12]`, `fp16 d`) losslessly
// into `Type::kI4` with symmetric `BlockwiseQuantization(16)`.
absl::StatusOr<TensorHandle> UnpackQ3_KMatrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t superblocks_per_row = static_cast<size_t>(cols / 256);
  const size_t total_superblocks =
      static_cast<size_t>(rows) * superblocks_per_row;
  const size_t total_blocks = total_superblocks * 16;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q3_K buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackQ3_KInto(shape, src, dst_buf->Span<int4_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize16,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI4,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ5_0Into(const Shape& shape, const uint8_t* src, int8_t* dst,
                    float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;

  ParallelFor(
      total_blocks, /*min_grain=*/4096, [&](size_t b_begin, size_t b_end) {
        for (size_t b = b_begin; b < b_end; ++b) {
          const uint8_t* blk = src + b * 22;
          const float d = ReadFp16(blk);
          const uint32_t qh_bits = static_cast<uint32_t>(blk[2]) |
                                   (static_cast<uint32_t>(blk[3]) << 8) |
                                   (static_cast<uint32_t>(blk[4]) << 16) |
                                   (static_cast<uint32_t>(blk[5]) << 24);
          const uint8_t* qs = blk + 6;
          int8_t* dst_qs = dst + b * kBlockSize32;
          if (!std::isfinite(d) ||
              std::abs(d) < std::numeric_limits<float>::min()) {
            scales[b] = kMinFp16Normal;
            std::memset(dst_qs, 0, kBlockSize32);
            continue;
          }
          scales[b] = std::abs(d);
          const int sign = (d >= 0.0f) ? 1 : -1;
          for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 =
                static_cast<uint8_t>(((qh_bits >> j) & 1u) << 4);
            const uint8_t xh_1 =
                static_cast<uint8_t>(((qh_bits >> (j + 16)) & 1u) << 4);
            const int x0 = static_cast<int>((qs[j] & 0x0F) | xh_0) - 16;
            const int x1 = static_cast<int>((qs[j] >> 4) | xh_1) - 16;
            dst_qs[j] = static_cast<int8_t>(sign * x0);
            dst_qs[j + 16] = static_cast<int8_t>(sign * x1);
          }
        }
      });
}

// Unpacks a 2-D `Q5_0` tensor (`22` bytes per 32 elements: `fp16 d`,
// `uint8_t qh[4]`, `uint8_t qs[16]`) losslessly into `Type::kI8` with symmetric
// `BlockwiseQuantization(32)`.
absl::StatusOr<TensorHandle> UnpackQ5_0Matrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q5_0 buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackQ5_0Into(shape, src, dst_buf->Span<int8_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ5_1Into(const Shape& shape, const uint8_t* src, int8_t* dst,
                    float* scales, float* float_zps) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;

  ParallelFor(
      total_blocks, /*min_grain=*/4096, [&](size_t b_begin, size_t b_end) {
        uint8_t q_u5[kBlockSize32];
        for (size_t b = b_begin; b < b_end; ++b) {
          const uint8_t* blk = src + b * 24;
          const float d = ReadFp16(blk);
          const float m = ReadFp16(blk + 2);
          const uint32_t qh_bits = static_cast<uint32_t>(blk[4]) |
                                   (static_cast<uint32_t>(blk[5]) << 8) |
                                   (static_cast<uint32_t>(blk[6]) << 16) |
                                   (static_cast<uint32_t>(blk[7]) << 24);
          const uint8_t* qs = blk + 8;
          for (int j = 0; j < 16; ++j) {
            q_u5[j] = static_cast<uint8_t>((qs[j] & 0x0F) |
                                           (((qh_bits >> j) & 1u) << 4));
            q_u5[j + 16] = static_cast<uint8_t>(
                (qs[j] >> 4) | (((qh_bits >> (j + 16)) & 1u) << 4));
          }
          PackAffineU5BlockToI8(q_u5, d, m, dst + b * kBlockSize32, &scales[b],
                                &float_zps[b]);
        }
      });
}

// Unpacks a 2-D `Q5_1` tensor (`24` bytes per 32 elements: `fp16 d`, `fp16 m`,
// `uint8_t qh[4]`, `uint8_t qs[16]`) losslessly into `Type::kI8` with
// `BlockwiseQuantization(32)` and exact per-block `float_zero_points`.
absl::StatusOr<TensorHandle> UnpackQ5_1Matrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q5_1 buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  std::vector<float> float_zps(total_blocks);
  UnpackQ5_1Into(shape, src, dst_buf->Span<int8_t>().data(), scales.data(),
                 float_zps.data());
  const bool any_non_zero_zp = std::any_of(float_zps.begin(), float_zps.end(),
                                           [](float zp) { return zp != 0.0f; });
  ZeroPoints zps =
      any_non_zero_zp ? ZeroPoints::Float(std::move(float_zps)) : ZeroPoints{};
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), std::move(zps), kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI8,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

void UnpackQ4_0Into(const Shape& shape, const uint8_t* src, int4_t* packed,
                    float* scales) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;

  ParallelFor(
      total_blocks, /*min_grain=*/4096, [&](size_t b_begin, size_t b_end) {
        for (size_t b = b_begin; b < b_end; ++b) {
          const uint8_t* blk = src + b * 18;
          float d = ReadFp16(blk);
          const uint8_t* qs = blk + 2;
          int4_t* block_packed = packed + b * (kBlockSize32 / 2);
          if (!std::isfinite(d) || d >= 0.0f) {
            if (!std::isfinite(d) || d < kMinFp16Normal) {
              d = kMinFp16Normal;
            }
            scales[b] = d;
            PackShiftedU4BlockFromSplitNibbles(qs, block_packed);
            continue;
          }
          int8_t elems[kBlockSize32];
          for (int j = 0; j < kBlockSize32 / 2; ++j) {
            elems[j] = static_cast<int8_t>(static_cast<int>(qs[j] & 0x0F) - 8);
            elems[j + kBlockSize32 / 2] =
                static_cast<int8_t>(static_cast<int>(qs[j] >> 4) - 8);
          }
          float vals[kBlockSize32];
          float min_val = 0.0f;
          float max_val = 0.0f;
          for (int j = 0; j < kBlockSize32; ++j) {
            vals[j] = static_cast<float>(elems[j]) * d;
            if (j == 0) {
              min_val = vals[0];
              max_val = vals[0];
            } else {
              min_val = std::min(min_val, vals[j]);
              max_val = std::max(max_val, vals[j]);
            }
          }
          const float raw_d =
              std::max(std::abs(min_val) / 8.0f, std::abs(max_val) / 7.0f);
          d = static_cast<float>(
              fp16_t(std::clamp(raw_d, kMinFp16Normal, kMaxFp16Normal)));
          scales[b] = d;
          const float inv_d = 1.0f / d;
          for (int j = 0; j < kBlockSize32; ++j) {
            elems[j] = static_cast<int8_t>(std::clamp(
                static_cast<int>(std::rint(vals[j] * inv_d)), -8, 7));
          }
          for (int j = 0; j < kBlockSize32; j += 2) {
            block_packed[j / 2].a = elems[j];
            block_packed[j / 2].b = elems[j + 1];
          }
        }
      });
}

// Unpacks a 2-D `Q4_0` tensor into `Type::kI4` with `BlockwiseQuantization`
// (`block_size = 32`, `quantized_dimension = 0`).
absl::StatusOr<TensorHandle> UnpackQ4_0Matrix(absl::string_view name,
                                              const Shape& shape,
                                              const uint8_t* src) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / kBlockSize32;
  const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate Q4_0 buffer for ", name));
  }
  std::vector<float> scales(total_blocks);
  UnpackQ4_0Into(shape, src, dst_buf->Span<int4_t>().data(), scales.data());
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, kBlockSize32,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI4,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

absl::Status TranscodeLowBitInto(uint32_t type, const Shape& shape,
                                 const uint8_t* src, int4_t* packed,
                                 float* scales, int block_size = kBlockSize32) {
  const ggml_type_traits* traits = nullptr;
  LRT_TENSOR_RETURN_IF_ERROR(ValidateDequantizableType(type, &traits));
  const int rows = shape[0];
  const int cols = shape[1];
  const int blk =
      (block_size > 0 && cols % block_size == 0) ? block_size : kBlockSize32;
  const int blocks_per_row = cols / blk;
  const size_t row_bytes =
      (static_cast<size_t>(cols) / BlockSizeForType(type)) *
      TypeBytesPerBlock(type);

  ParallelFor(
      static_cast<size_t>(rows), /*min_grain=*/64,
      [&](size_t r_begin, size_t r_end) {
        std::vector<float> row(cols);
        for (size_t r = r_begin; r < r_end; ++r) {
          DequantizeWithTraits(traits, src + r * row_bytes, cols, row.data());
          for (float& v : row) {
            if (!std::isfinite(v)) v = 0.0f;
          }
          int4_t* row_packed = packed + r * (cols / 2);
          float* row_scales = scales + r * blocks_per_row;
          for (int b = 0; b < blocks_per_row; ++b) {
            const float* block = row.data() + b * blk;
            float min_val = block[0];
            float max_val = block[0];
            for (int j = 1; j < blk; ++j) {
              min_val = std::min(min_val, block[j]);
              max_val = std::max(max_val, block[j]);
            }
            const float raw_d =
                std::max(std::abs(min_val) / 8.0f, std::abs(max_val) / 7.0f);
            const float d = static_cast<float>(
                fp16_t(std::clamp(raw_d, kMinFp16Normal, kMaxFp16Normal)));
            row_scales[b] = d;
            const float inv_d = 1.0f / d;
            int4_t* block_packed = row_packed + b * (blk / 2);
            for (int j = 0; j < blk; j += 2) {
              const int q0 = static_cast<int>(
                  std::clamp(std::rint(block[j] * inv_d), -8.0f, 7.0f));
              const int q1 = static_cast<int>(
                  std::clamp(std::rint(block[j + 1] * inv_d), -8.0f, 7.0f));
              block_packed[j / 2].a = static_cast<int8_t>(q0);
              block_packed[j / 2].b = static_cast<int8_t>(q1);
            }
          }
        }
      });
  return absl::OkStatus();
}

// Streams rows of a 2-4 bit GGUF tensor through FP32 into `Type::kI4` with
// `BlockwiseQuantization` (`block_size` in `{32, 64, 128}`,
// `quantized_dimension = 0`).
absl::StatusOr<TensorHandle> TranscodeMatrixToBlockwiseI4(
    absl::string_view name, uint32_t type, const Shape& shape,
    const uint8_t* src, int block_size = kBlockSize32) {
  const int rows = shape[0];
  const int cols = shape[1];
  const int blk =
      (block_size > 0 && cols % block_size == 0) ? block_size : kBlockSize32;
  const int blocks_per_row = cols / blk;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI4>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate I4 buffer for ", name));
  }
  std::vector<float> scales(static_cast<size_t>(rows) * blocks_per_row);
  LRT_TENSOR_RETURN_IF_ERROR(TranscodeLowBitInto(
      type, shape, src, dst_buf->Span<int4_t>().data(), scales.data(), blk));
  auto bq = std::make_shared<BlockwiseQuantization>(
      std::move(scales), /*zero_points=*/std::vector<int64_t>{}, blk,
      /*quantized_dimension=*/0);
  bq->SetPreSanitized(true);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kI4,
                                 .shape = shape,
                                 .buffer = std::move(dst_buf),
                                 .quantization = std::move(bq)});
}

// Streams rows of a 5-8 bit GGUF tensor through FP32 into `Type::kI8` with
// symmetric `PerChannelAffineQuantization` (`quantized_dimension = 0`).
absl::StatusOr<TensorHandle> TranscodeMatrixToPerChannelI8(
    absl::string_view name, uint32_t type, const Shape& shape,
    const uint8_t* src) {
  const ggml_type_traits* traits = nullptr;
  LRT_TENSOR_RETURN_IF_ERROR(ValidateDequantizableType(type, &traits));
  const int rows = shape[0];
  const int cols = shape[1];
  const size_t total_elements = static_cast<size_t>(rows) * cols;
  const size_t row_bytes =
      (static_cast<size_t>(cols) / BlockSizeForType(type)) *
      TypeBytesPerBlock(type);

  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::Allocate<Type::kI8>(total_elements);
  if (dst_buf == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate I8 buffer for ", name));
  }
  int8_t* quantized = dst_buf->Span<int8_t>().data();
  std::vector<float> scales(rows);

  ParallelFor(
      static_cast<size_t>(rows), /*min_grain=*/64,
      [&](size_t r_begin, size_t r_end) {
        std::vector<float> row(cols);
        for (size_t r = r_begin; r < r_end; ++r) {
          DequantizeWithTraits(traits, src + r * row_bytes, cols, row.data());
          float amax = 0.0f;
          for (float& v : row) {
            if (!std::isfinite(v)) v = 0.0f;
            amax = std::max(amax, std::abs(v));
          }
          const float scale =
              std::max(amax / 127.0f, std::numeric_limits<float>::min());
          scales[r] = scale;
          const float inv_scale = 1.0f / scale;
          int8_t* out = quantized + r * cols;
          for (int c = 0; c < cols; ++c) {
            const float q = std::rint(row[c] * inv_scale);
            out[c] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
          }
        }
      });
  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI8,
                 .shape = shape,
                 .buffer = std::move(dst_buf),
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::move(scales), std::vector<int64_t>(1, 0),
                     /*quantized_dimension=*/0)});
}

absl::Status ValidateInfoAndSpan(const GgufTensorInfo& info,
                                 absl::Span<const uint8_t> data,
                                 Shape* out_shape, size_t* out_num_elements) {
  if (info.dimensions.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF tensor '", info.name, "' has empty dimensions"));
  }
  const size_t block_size = BlockSizeForType(info.type);
  const size_t bytes_per_block = TypeBytesPerBlock(info.type);
  if (block_size == 0 || bytes_per_block == 0) {
    return absl::UnimplementedError(
        absl::StrCat("GGUF tensor '", info.name, "' has unsupported type ",
                     info.type, " (", GgmlTypeName(info.type), ")"));
  }
  if (info.dimensions[0] == 0 || info.dimensions[0] % block_size != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF tensor '", info.name, "' innermost dimension ",
                     info.dimensions[0],
                     " is not a positive multiple of block size ", block_size));
  }
  Shape shape;
  shape.reserve(info.dimensions.size());
  size_t num_elements = 1;
  for (auto it = info.dimensions.rbegin(); it != info.dimensions.rend(); ++it) {
    const uint64_t dim = *it;
    if (dim > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        (dim != 0 && num_elements > std::numeric_limits<size_t>::max() / dim)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "GGUF tensor '", info.name, "' dimension ", dim, " is out of range"));
    }
    shape.push_back(static_cast<int>(dim));
    num_elements *= static_cast<size_t>(dim);
  }
  const size_t expected_bytes = (num_elements / block_size) * bytes_per_block;
  if (data.size() != expected_bytes) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF tensor '", info.name, "' has ", data.size(),
                     " bytes, expected ", expected_bytes));
  }
  *out_shape = std::move(shape);
  *out_num_elements = num_elements;
  return absl::OkStatus();
}

// GGUF MoE checkpoints store stacked expert weight matrices (e.g.
// `blk.{l}.ffn_{gate,up,down}_exps.weight`) as 3-D tensors with GGUF dimensions
// `[in_dim, out_dim, num_experts]`, which `ValidateInfoAndSpan` reverses to
// row-major `[num_experts, out_dim, in_dim]`. Flattens the leading
// `[num_experts, out_dim]` axes of such stacked MoE expert tensors into a 2-D
// `[num_experts * out_dim, in_dim]` matrix so they go through the 2-D quantized
// matrix paths, leaving every other shape untouched.
bool IsStackedExpertsName(absl::string_view name) {
  return absl::EndsWith(name, "_exps.weight") || absl::EndsWith(name, "_exps");
}

// True for stacked MoE down-projection expert tensors (`*ffn_down_exps.weight`
// or `*ffn_down_exps`), mirroring `IsStackedExpertsName`.
bool IsDownExpertsName(absl::string_view name) {
  static constexpr absl::string_view kDownExpertSuffixes[] = {
      "ffn_down_exps.weight",
      "ffn_down_exps",
  };
  for (absl::string_view suffix : kDownExpertSuffixes) {
    if (absl::EndsWith(name, suffix)) return true;
  }
  return false;
}

absl::Status MaybeFlattenStackedExperts(absl::string_view name, Shape* shape) {
  if (shape->size() != 3 || !IsStackedExpertsName(name)) {
    return absl::OkStatus();
  }
  const int64_t rows = static_cast<int64_t>((*shape)[0]) * (*shape)[1];
  if (rows > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF stacked expert tensor '", name, "' has ", rows,
                     " flattened rows, which exceeds INT_MAX"));
  }
  *shape = {static_cast<int>(rows), (*shape)[2]};
  return absl::OkStatus();
}

// Resolves whether native subblock unpacking applies to tensor `name`. Keeps
// dense projections lossless while disabling native subblock unpacking for
// stacked 3-D MoE `*_exps` tensors when `!native_subblock_stacked_experts` (so
// `Q2_K`/`Q3_K`/`IQ4_NL`/`IQ4_XS` fall back to `block_size = 32` `kI4`, `Q6_K`
// falls back to `block_size = 32` `kI8`, and `Q5_0`/`Q5_1` fall back to
// per-channel `kI8` until fused MoE upload supports `kI2`, `block_size = 16`,
// and FP32 scale/zero-point promotion).
bool EffectiveNativeSubblockForTensor(absl::string_view name,
                                      bool native_subblock_quantization,
                                      bool native_subblock_stacked_experts) {
  return native_subblock_quantization &&
         (native_subblock_stacked_experts || !IsStackedExpertsName(name));
}

struct LazyMatrixParams {
  Type unpacked_type = Type::kUnknown;
  int block_size = kBlockSize32;
  bool may_have_fzp = false;
};

std::optional<LazyMatrixParams> SupportsLazyBlockwiseMatrix(
    uint32_t ggml_type, const Shape& shape, bool native_subblock_quantization,
    int low_bit_block_size = kBlockSize32) {
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      shape[1] % kBlockSize32 != 0) {
    return std::nullopt;
  }
  if (native_subblock_quantization) {
    switch (ggml_type) {
      case kGgmlTypeQ2_K:
        if (shape[1] % 256 != 0) return std::nullopt;
        return LazyMatrixParams{.unpacked_type = Type::kI2,
                                .block_size = kBlockSize16,
                                .may_have_fzp = true};
      case kGgmlTypeQ3_K:
        if (shape[1] % 256 != 0) return std::nullopt;
        return LazyMatrixParams{.unpacked_type = Type::kI4,
                                .block_size = kBlockSize16,
                                .may_have_fzp = false};
      case kGgmlTypeQ5_0:
        return LazyMatrixParams{.unpacked_type = Type::kI8,
                                .block_size = kBlockSize32,
                                .may_have_fzp = false};
      case kGgmlTypeQ5_1:
        return LazyMatrixParams{.unpacked_type = Type::kI8,
                                .block_size = kBlockSize32,
                                .may_have_fzp = true};
      case kGgmlTypeQ6_K:
        if (shape[1] % 256 != 0) return std::nullopt;
        return LazyMatrixParams{.unpacked_type = Type::kI8,
                                .block_size = kBlockSize16,
                                .may_have_fzp = false};
      case kGgmlTypeIQ4_NL:
        return LazyMatrixParams{.unpacked_type = Type::kI8,
                                .block_size = kBlockSize32,
                                .may_have_fzp = false};
      case kGgmlTypeIQ4_XS:
        if (shape[1] % 256 != 0) return std::nullopt;
        return LazyMatrixParams{.unpacked_type = Type::kI8,
                                .block_size = kBlockSize32,
                                .may_have_fzp = false};
      default:
        break;
    }
  }
  switch (ggml_type) {
    case kGgmlTypeQ4_0:
      return LazyMatrixParams{.unpacked_type = Type::kI4,
                              .block_size = kBlockSize32,
                              .may_have_fzp = false};
    case kGgmlTypeQ4_1:
      return LazyMatrixParams{.unpacked_type = Type::kI4,
                              .block_size = kBlockSize32,
                              .may_have_fzp = true};
    case kGgmlTypeQ4_K:
      if (shape[1] % 256 != 0) return std::nullopt;
      return LazyMatrixParams{.unpacked_type = Type::kI4,
                              .block_size = kBlockSize32,
                              .may_have_fzp = true};
    case kGgmlTypeQ5_K:
      if (shape[1] % 256 != 0) return std::nullopt;
      return LazyMatrixParams{.unpacked_type = Type::kI8,
                              .block_size = kBlockSize32,
                              .may_have_fzp = true};
    case kGgmlTypeQ6_K:
      if (shape[1] % 256 != 0) return std::nullopt;
      return LazyMatrixParams{.unpacked_type = Type::kI8,
                              .block_size = kBlockSize32,
                              .may_have_fzp = false};
    case kGgmlTypeQ8_0:
      return LazyMatrixParams{.unpacked_type = Type::kI8,
                              .block_size = kBlockSize32,
                              .may_have_fzp = false};
    default:
      if (IsLowBitQuantizedType(ggml_type)) {
        const ggml_type_traits* traits = nullptr;
        if (!ValidateDequantizableType(ggml_type, &traits).ok()) {
          return std::nullopt;
        }
        const int blk =
            (low_bit_block_size > 0 && shape[1] % low_bit_block_size == 0)
                ? low_bit_block_size
                : kBlockSize32;
        return LazyMatrixParams{.unpacked_type = Type::kI4,
                                .block_size = blk,
                                .may_have_fzp = false};
      }
      return std::nullopt;
  }
}

absl::Status UnpackBlockwiseMatrixInto(uint32_t ggml_type, const Shape& shape,
                                       bool native_subblock_quantization,
                                       int block_size, const uint8_t* src,
                                       std::byte* dst_bytes, float* scales,
                                       float* float_zps,
                                       bool* out_any_non_zero_fzp) {
  const size_t total_blocks = static_cast<size_t>(shape[0]) *
                              static_cast<size_t>(shape[1] / block_size);
  bool any_fzp = false;
  if (block_size > kBlockSize32 && IsCompactable4BitType(ggml_type)) {
    // Compact re-quantized expert matrices (`SetCompactQ4ExpertsBlockSize`).
    LRT_TENSOR_RETURN_IF_ERROR(TranscodeLowBitInto(
        ggml_type, shape, src, reinterpret_cast<int4_t*>(dst_bytes), scales,
        block_size));
    if (float_zps != nullptr) {
      std::fill_n(float_zps, total_blocks, 0.0f);
    }
    if (out_any_non_zero_fzp != nullptr) {
      *out_any_non_zero_fzp = false;
    }
    return absl::OkStatus();
  }
  if (native_subblock_quantization) {
    switch (ggml_type) {
      case kGgmlTypeQ2_K:
        if (block_size != kBlockSize16 || shape[1] % 256 != 0) {
          return absl::InvalidArgumentError(
              "Q2_K native unpack requires block_size = 16 and "
              "cols % 256 == 0");
        }
        if (float_zps == nullptr) {
          return absl::InvalidArgumentError("Q2_K unpack requires float_zps.");
        }
        UnpackQ2_KInto(shape, src, reinterpret_cast<int2_t*>(dst_bytes), scales,
                       float_zps);
        any_fzp = std::any_of(float_zps, float_zps + total_blocks,
                              [](float v) { return v != 0.0f; });
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = any_fzp;
        }
        return absl::OkStatus();
      case kGgmlTypeQ3_K:
        if (block_size != kBlockSize16 || shape[1] % 256 != 0) {
          return absl::InvalidArgumentError(
              "Q3_K native unpack requires block_size = 16 and "
              "cols % 256 == 0");
        }
        UnpackQ3_KInto(shape, src, reinterpret_cast<int4_t*>(dst_bytes),
                       scales);
        if (float_zps != nullptr) {
          std::fill_n(float_zps, total_blocks, 0.0f);
        }
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = false;
        }
        return absl::OkStatus();
      case kGgmlTypeQ5_0:
        UnpackQ5_0Into(shape, src, reinterpret_cast<int8_t*>(dst_bytes),
                       scales);
        if (float_zps != nullptr) {
          std::fill_n(float_zps, total_blocks, 0.0f);
        }
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = false;
        }
        return absl::OkStatus();
      case kGgmlTypeQ5_1:
        if (float_zps == nullptr) {
          return absl::InvalidArgumentError("Q5_1 unpack requires float_zps.");
        }
        UnpackQ5_1Into(shape, src, reinterpret_cast<int8_t*>(dst_bytes), scales,
                       float_zps);
        any_fzp = std::any_of(float_zps, float_zps + total_blocks,
                              [](float v) { return v != 0.0f; });
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = any_fzp;
        }
        return absl::OkStatus();
      case kGgmlTypeQ6_K:
        if (block_size != kBlockSize16 || shape[1] % 256 != 0) {
          return absl::InvalidArgumentError(
              "Q6_K native unpack requires block_size = 16 and "
              "cols % 256 == 0");
        }
        UnpackQ6_KSubblocksInto(shape, src,
                                reinterpret_cast<int8_t*>(dst_bytes), scales);
        if (float_zps != nullptr) {
          std::fill_n(float_zps, total_blocks, 0.0f);
        }
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = false;
        }
        return absl::OkStatus();
      case kGgmlTypeIQ4_NL:
        UnpackIQ4_NLInto(shape, src, reinterpret_cast<int8_t*>(dst_bytes),
                         scales);
        if (float_zps != nullptr) {
          std::fill_n(float_zps, total_blocks, 0.0f);
        }
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = false;
        }
        return absl::OkStatus();
      case kGgmlTypeIQ4_XS:
        if (shape[1] % 256 != 0) {
          return absl::InvalidArgumentError(
              "IQ4_XS native unpack requires cols % 256 == 0");
        }
        UnpackIQ4_XSInto(shape, src, reinterpret_cast<int8_t*>(dst_bytes),
                         scales);
        if (float_zps != nullptr) {
          std::fill_n(float_zps, total_blocks, 0.0f);
        }
        if (out_any_non_zero_fzp != nullptr) {
          *out_any_non_zero_fzp = false;
        }
        return absl::OkStatus();
      default:
        break;
    }
  }
  switch (ggml_type) {
    case kGgmlTypeQ4_0:
      UnpackQ4_0Into(shape, src, reinterpret_cast<int4_t*>(dst_bytes), scales);
      if (float_zps != nullptr) {
        std::fill_n(float_zps, total_blocks, 0.0f);
      }
      break;
    case kGgmlTypeQ4_1:
      if (float_zps == nullptr) {
        return absl::InvalidArgumentError("Q4_1 unpack requires float_zps.");
      }
      UnpackQ4_1Into(shape, src, reinterpret_cast<int4_t*>(dst_bytes), scales,
                     float_zps);
      any_fzp = std::any_of(float_zps, float_zps + total_blocks,
                            [](float v) { return v != 0.0f; });
      break;
    case kGgmlTypeQ4_K:
      if (float_zps == nullptr) {
        return absl::InvalidArgumentError("Q4_K unpack requires float_zps.");
      }
      UnpackQ4_KInto(shape, src, reinterpret_cast<int4_t*>(dst_bytes), scales,
                     float_zps);
      any_fzp = std::any_of(float_zps, float_zps + total_blocks,
                            [](float v) { return v != 0.0f; });
      break;
    case kGgmlTypeQ5_K:
      if (float_zps == nullptr) {
        return absl::InvalidArgumentError("Q5_K unpack requires float_zps.");
      }
      UnpackQ5_KInto(shape, src, reinterpret_cast<int8_t*>(dst_bytes), scales,
                     float_zps);
      any_fzp = std::any_of(float_zps, float_zps + total_blocks,
                            [](float v) { return v != 0.0f; });
      break;
    case kGgmlTypeQ6_K:
      UnpackQ6_KInto(shape, src, reinterpret_cast<int8_t*>(dst_bytes), scales);
      if (float_zps != nullptr) {
        std::fill_n(float_zps, total_blocks, 0.0f);
      }
      break;
    case kGgmlTypeQ8_0:
      UnpackQ8_0Into(shape, src, reinterpret_cast<int8_t*>(dst_bytes), scales);
      if (float_zps != nullptr) {
        std::fill_n(float_zps, total_blocks, 0.0f);
      }
      break;
    default:
      if (IsLowBitQuantizedType(ggml_type)) {
        LRT_TENSOR_RETURN_IF_ERROR(TranscodeLowBitInto(
            ggml_type, shape, src, reinterpret_cast<int4_t*>(dst_bytes), scales,
            block_size));
        if (float_zps != nullptr) {
          std::fill_n(float_zps, total_blocks, 0.0f);
        }
        break;
      }
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported lazy GGUF matrix type: ", GgmlTypeName(ggml_type)));
  }
  if (out_any_non_zero_fzp != nullptr) {
    *out_any_non_zero_fzp = any_fzp;
  }
  return absl::OkStatus();
}

// Returns the 16 MB lookahead chunk size for sequential GGUF mmap unpacking
// (`LRT_GGUF_WILLNEED_LOOKAHEAD_MB`, `0` disables lookahead).
size_t GgufWillNeedLookaheadBytes() {
  static const size_t kBytes = []() -> size_t {
    const char* env = std::getenv("LRT_GGUF_WILLNEED_LOOKAHEAD_MB");
    if (env != nullptr && env[0] != '\0') {
      int mb = 0;
      if (absl::SimpleAtoi(env, &mb)) {
        if (mb <= 0) return 0;
        constexpr size_t kMaxMb = std::numeric_limits<size_t>::max() >> 20;
        return std::min(static_cast<size_t>(mb), kMaxMb) << 20;
      }
    }
    return size_t{16} << 20;
  }();
  return kBytes;
}

// Streams large mmap-backed 2-D GGUF matrices in 16 MB sequential chunks,
// issuing one-chunk-ahead `MADV_WILLNEED` lookahead before unpacking each
// chunk and `MADV_DONTNEED` eviction afterward so cold GGUF packing overlaps
// NVMe readahead with CPU unpacking while keeping RSS bounded.
absl::Status UnpackBlockwiseMatrixWithLookahead(
    const GgufParser& parser, const GgufTensorInfo& info, const Shape& shape,
    bool native_subblock_quantization, int block_size, size_t raw_bytes,
    size_t unpacked_bytes, const uint8_t* src, std::byte* dst_bytes,
    float* scales, float* float_zps, bool* out_any_non_zero_fzp) {
  const size_t lookahead_bytes = GgufWillNeedLookaheadBytes();
  const int rows = shape[0];
  const int cols = shape[1];
  const int blocks_per_row = cols / block_size;
  if (lookahead_bytes == 0 || raw_bytes <= lookahead_bytes || rows <= 1 ||
      (raw_bytes % static_cast<size_t>(rows)) != 0 ||
      (unpacked_bytes % static_cast<size_t>(rows)) != 0) {
    if (lookahead_bytes > 0) {
      parser.AdviseWillNeedRange(info, 0, raw_bytes);
    }
    LRT_TENSOR_RETURN_IF_ERROR(UnpackBlockwiseMatrixInto(
        info.type, shape, native_subblock_quantization, block_size, src,
        dst_bytes, scales, float_zps, out_any_non_zero_fzp));
    parser.AdviseDontNeed(info);
    return absl::OkStatus();
  }

  const size_t row_raw_bytes = raw_bytes / static_cast<size_t>(rows);
  const size_t row_unpacked_bytes = unpacked_bytes / static_cast<size_t>(rows);
  const int chunk_rows =
      std::max<int>(1, static_cast<int>(lookahead_bytes / row_raw_bytes));

  parser.AdviseWillNeedRange(info, 0,
                             static_cast<size_t>(chunk_rows) * row_raw_bytes);
  bool any_fzp = false;
  for (int r = 0; r < rows; r += chunk_rows) {
    const int n_rows = std::min(chunk_rows, rows - r);
    const size_t src_off = static_cast<size_t>(r) * row_raw_bytes;
    const size_t src_len = static_cast<size_t>(n_rows) * row_raw_bytes;
    const int next_r = r + n_rows;
    if (next_r < rows) {
      const int next_rows = std::min(chunk_rows, rows - next_r);
      parser.AdviseWillNeedRange(
          info, static_cast<size_t>(next_r) * row_raw_bytes,
          static_cast<size_t>(next_rows) * row_raw_bytes);
    }
    const size_t dst_off = static_cast<size_t>(r) * row_unpacked_bytes;
    const size_t scale_off =
        static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row);
    bool chunk_fzp = false;
    LRT_TENSOR_RETURN_IF_ERROR(UnpackBlockwiseMatrixInto(
        info.type, Shape{n_rows, cols}, native_subblock_quantization,
        block_size, src + src_off, dst_bytes + dst_off, scales + scale_off,
        float_zps != nullptr ? float_zps + scale_off : nullptr, &chunk_fzp));
    any_fzp = any_fzp || chunk_fzp;
    parser.AdviseDontNeedRange(info, src_off, src_len);
  }
  if (out_any_non_zero_fzp != nullptr) {
    *out_any_non_zero_fzp = any_fzp;
  }
  return absl::OkStatus();
}

void DequantizeBlockwiseI2Row(const int2_t* row_packed, int blocks_per_row,
                              int block_size,
                              absl::Span<const float> row_scales,
                              absl::Span<const float> row_zps,
                              absl::Span<float> out) {
  for (int b = 0; b < blocks_per_row; ++b) {
    const float s = row_scales[b];
    const float zp = row_zps.empty() ? 0.0f : row_zps[b];
    const int2_t* bp = row_packed + b * (block_size / 4);
    float* dst = out.data() + b * block_size;
    for (int j = 0; j < block_size; j += 4) {
      dst[j] = (static_cast<float>(bp[j / 4].a) - zp) * s;
      dst[j + 1] = (static_cast<float>(bp[j / 4].b) - zp) * s;
      dst[j + 2] = (static_cast<float>(bp[j / 4].c) - zp) * s;
      dst[j + 3] = (static_cast<float>(bp[j / 4].d) - zp) * s;
    }
  }
}

void DequantizeBlockwiseI4Row(const int4_t* row_packed, int blocks_per_row,
                              int block_size,
                              absl::Span<const float> row_scales,
                              absl::Span<const float> row_zps,
                              absl::Span<float> out) {
  for (int b = 0; b < blocks_per_row; ++b) {
    const float s = row_scales[b];
    const float zp = row_zps.empty() ? 0.0f : row_zps[b];
    const int4_t* bp = row_packed + b * (block_size / 2);
    float* dst = out.data() + b * block_size;
    for (int j = 0; j < block_size; j += 2) {
      dst[j] = (static_cast<float>(bp[j / 2].a) - zp) * s;
      dst[j + 1] = (static_cast<float>(bp[j / 2].b) - zp) * s;
    }
  }
}

void DequantizeBlockwiseI8Row(const int8_t* row_qs, int blocks_per_row,
                              int block_size,
                              absl::Span<const float> row_scales,
                              absl::Span<const float> row_zps,
                              absl::Span<float> out) {
  for (int b = 0; b < blocks_per_row; ++b) {
    const float s = row_scales[b];
    const float zp = row_zps.empty() ? 0.0f : row_zps[b];
    const int8_t* bp = row_qs + b * block_size;
    float* dst = out.data() + b * block_size;
    for (int j = 0; j < block_size; ++j) {
      dst[j] = (static_cast<float>(bp[j]) - zp) * s;
    }
  }
}

// Deferred mmap-backed buffer for a 2-D blockwise-quantized GGUF weight matrix.
// Keeps host RAM unallocated until a backend calls `Lock()` or its paired
// `BlockwiseQuantization` calls `EnsureMaterialized()`, supports streaming
// directly into fused/permuted buffers via `TryUnpackQuantizedInto` and single-
// row FP32 decoding via `TryReadRowAsFp32`, and frees host RAM + advises
// `MADV_DONTNEED` when `ReleaseMaterializedData()` is invoked after repacking.
class LazyGgufMatrixBuffer final : public Buffer {
 public:
  LazyGgufMatrixBuffer(std::shared_ptr<const GgufParser> parser,
                       GgufTensorInfo info, const uint8_t* raw_ptr,
                       size_t raw_bytes, Type unpacked_type, Shape shape,
                       int block_size, bool may_have_fzp,
                       bool native_subblock_quantization)
      : parser_(std::move(parser)),
        info_(std::move(info)),
        raw_ptr_(raw_ptr),
        raw_bytes_(raw_bytes),
        unpacked_type_(unpacked_type),
        shape_(std::move(shape)),
        block_size_(block_size),
        may_have_fzp_(may_have_fzp),
        native_subblock_quantization_(native_subblock_quantization),
        total_elements_(static_cast<size_t>(shape_[0]) *
                        static_cast<size_t>(shape_[1])),
        total_blocks_(static_cast<size_t>(shape_[0]) *
                      static_cast<size_t>(shape_[1] / block_size_)),
        unpacked_bytes_(BufferSize(unpacked_type_, total_elements_)) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<LazyGgufMatrixBuffer>();
  }

  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override { return unpacked_bytes_; }

  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }

  std::optional<uint64_t> UnmaterializedRowBytes() const {
    if (IsMaterialized() || shape_.size() != 2 || shape_[0] <= 0) {
      return std::nullopt;
    }
    return static_cast<uint64_t>(raw_bytes_ / static_cast<size_t>(shape_[0]));
  }

  bool HasDeterministicRawHash() const override { return true; }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn == nullptr || state == nullptr) return;
    struct Header {
      uint32_t ggml_type;
      int32_t unpacked_type;
      int32_t block_size;
      uint32_t native_subblock;
    };
    static_assert(sizeof(Header) == 16);
    const Header hdr{info_.type, static_cast<int32_t>(unpacked_type_),
                     block_size_, native_subblock_quantization_ ? 1u : 0u};
    mix_fn(state, reinterpret_cast<const std::byte*>(&hdr), sizeof(hdr));
    mix_fn(state, reinterpret_cast<const std::byte*>(raw_ptr_), raw_bytes_);
  }

  void BindQuantization(const std::shared_ptr<BlockwiseQuantization>& bq) {
    weak_bq_ = bq;
  }

  BlockwiseQuantization::MaterializedBlockwiseParams
  EnsureMaterializedAndReturnParams() {
    BlockwiseQuantization::MaterializedBlockwiseParams params;
    (void)EnsureMaterializedInternal(&params, /*export_params=*/true);
    return params;
  }

  LockedBufferSpan<const std::byte> Lock() override {
    std::shared_ptr<OwningCpuBuffer> buf =
        EnsureMaterializedInternal(/*out_params=*/nullptr,
                                   /*export_params=*/false);
    if (buf == nullptr) {
      return LockedBufferSpan<const std::byte>::Empty();
    }
    return buf->Lock();
  }

  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    const int rows = shape_[0];
    const int cols = shape_[1];
    if (row < 0 || row >= rows || out.size() != static_cast<size_t>(cols)) {
      return false;
    }
    if (IsMaterialized() && TryReadMaterializedRowAsFp32(row, out)) {
      return true;
    }
    return TryReadUnmaterializedRowAsFp32(row, out);
  }

  bool TryUnpackQuantizedInto(absl::Span<std::byte> dst,
                              absl::Span<float> scales_dst,
                              absl::Span<float> float_zps_dst) const override {
    if (dst.size() != unpacked_bytes_ || scales_dst.size() != total_blocks_) {
      return false;
    }
    if (may_have_fzp_ && float_zps_dst.size() != total_blocks_) {
      return false;
    }
    if (!float_zps_dst.empty() && float_zps_dst.size() != total_blocks_) {
      return false;
    }

    if (IsMaterialized()) {
      std::shared_ptr<OwningCpuBuffer> buf;
      {
        absl::MutexLock lock(mu_);
        buf = buffer_;
      }
      auto bq = weak_bq_.lock();
      if (buf != nullptr && bq != nullptr) {
        bq->EnsureMaterialized();
        bool copied = false;
        bq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
              if (scales.size() != total_blocks_) return;
              std::memcpy(dst.data(), buf->data(), unpacked_bytes_);
              std::copy_n(scales.data(), total_blocks_, scales_dst.data());
              if (!float_zps_dst.empty()) {
                zero_points.CopyTo<float>(float_zps_dst).IgnoreError();
              }
              copied = true;
            });
        if (copied) return true;
      }
    }

    if (!UnpackBlockwiseMatrixWithLookahead(
             *parser_, info_, shape_, native_subblock_quantization_,
             block_size_, raw_bytes_, unpacked_bytes_, raw_ptr_, dst.data(),
             scales_dst.data(),
             float_zps_dst.empty() ? nullptr : float_zps_dst.data(), nullptr)
             .ok()) {
      return false;
    }
    return true;
  }

  void ReleaseMaterializedData() override {
    {
      absl::MutexLock lock(mu_);
      materialized_.store(false, std::memory_order_release);
      buffer_.reset();
      if (auto bq = weak_bq_.lock()) {
        bq->ReleaseMaterializedData();
      }
    }
    parser_->AdviseDontNeed(info_);
  }

  bool SupportsConcatMemoization() const override { return true; }

 private:
  bool TryReadMaterializedRowAsFp32(int row, absl::Span<float> out) const {
    std::shared_ptr<OwningCpuBuffer> buf;
    {
      absl::MutexLock lock(mu_);
      buf = buffer_;
    }
    auto bq = weak_bq_.lock();
    if (buf == nullptr || bq == nullptr) return false;
    bq->EnsureMaterialized();
    const int cols = shape_[1];
    const int blocks_per_row = cols / block_size_;
    const size_t row_blk_base =
        static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row);
    bool decoded = false;
    bq->WithMaterializedParams([&](absl::Span<const float> scales,
                                   const ZeroPoints& zero_points) {
      if (scales.size() != total_blocks_) return;
      absl::Span<const float> row_scales =
          scales.subspan(row_blk_base, blocks_per_row);
      std::array<float, 256> stack_zps;
      std::vector<float> heap_zps;
      absl::Span<const float> row_zps;
      if (!zero_points.IsSymmetric()) {
        float* zp_dst = nullptr;
        if (static_cast<size_t>(blocks_per_row) <= stack_zps.size()) {
          zp_dst = stack_zps.data();
        } else {
          heap_zps.resize(blocks_per_row);
          zp_dst = heap_zps.data();
        }
        if (!zero_points
                 .Visit(total_blocks_,
                        [&](auto zp_view) {
                          for (int b = 0; b < blocks_per_row; ++b) {
                            zp_dst[b] =
                                static_cast<float>(zp_view[row_blk_base + b]);
                          }
                        })
                 .ok()) {
          return;
        }
        row_zps = absl::MakeConstSpan(zp_dst, blocks_per_row);
      }
      if (unpacked_type_ == Type::kI2) {
        const int2_t* row_packed =
            buf->Span<const int2_t>().data() +
            static_cast<size_t>(row) * static_cast<size_t>(cols / 4);
        DequantizeBlockwiseI2Row(row_packed, blocks_per_row, block_size_,
                                 row_scales, row_zps, out);
        decoded = true;
      } else if (unpacked_type_ == Type::kI4) {
        const int4_t* row_packed =
            buf->Span<const int4_t>().data() +
            static_cast<size_t>(row) * static_cast<size_t>(cols / 2);
        DequantizeBlockwiseI4Row(row_packed, blocks_per_row, block_size_,
                                 row_scales, row_zps, out);
        decoded = true;
      } else if (unpacked_type_ == Type::kI8) {
        const int8_t* row_qs =
            buf->Span<const int8_t>().data() +
            static_cast<size_t>(row) * static_cast<size_t>(cols);
        DequantizeBlockwiseI8Row(row_qs, blocks_per_row, block_size_,
                                 row_scales, row_zps, out);
        decoded = true;
      }
    });
    return decoded;
  }

  bool TryReadUnmaterializedRowAsFp32(int row, absl::Span<float> out) const {
    const int rows = shape_[0];
    const int cols = shape_[1];
    const int blocks_per_row = cols / block_size_;
    const size_t row_raw_bytes = raw_bytes_ / static_cast<size_t>(rows);
    const uint8_t* row_src =
        raw_ptr_ + static_cast<size_t>(row) * row_raw_bytes;
    const Shape row_shape = {1, cols};
    const size_t row_unpacked_bytes =
        BufferSize(unpacked_type_, static_cast<size_t>(cols));

    std::array<std::byte, 4096> stack_q;
    std::array<float, 256> stack_scales;
    std::array<float, 256> stack_fzps;
    std::vector<std::byte> heap_q;
    std::vector<float> heap_scales;
    std::vector<float> heap_fzps;

    std::byte* q_ptr = nullptr;
    if (row_unpacked_bytes <= stack_q.size()) {
      q_ptr = stack_q.data();
    } else {
      heap_q.resize(row_unpacked_bytes);
      q_ptr = heap_q.data();
    }
    float* s_ptr = nullptr;
    float* zp_ptr = nullptr;
    if (static_cast<size_t>(blocks_per_row) <= stack_scales.size()) {
      s_ptr = stack_scales.data();
      zp_ptr = may_have_fzp_ ? stack_fzps.data() : nullptr;
    } else {
      heap_scales.resize(blocks_per_row);
      s_ptr = heap_scales.data();
      if (may_have_fzp_) {
        heap_fzps.resize(blocks_per_row);
        zp_ptr = heap_fzps.data();
      }
    }

    if (!UnpackBlockwiseMatrixInto(info_.type, row_shape,
                                   native_subblock_quantization_, block_size_,
                                   row_src, q_ptr, s_ptr, zp_ptr, nullptr)
             .ok()) {
      return false;
    }

    const absl::Span<const float> row_scales(s_ptr, blocks_per_row);
    const absl::Span<const float> row_zps =
        zp_ptr != nullptr ? absl::Span<const float>(zp_ptr, blocks_per_row)
                          : absl::Span<const float>();
    if (unpacked_type_ == Type::kI2) {
      DequantizeBlockwiseI2Row(reinterpret_cast<const int2_t*>(q_ptr),
                               blocks_per_row, block_size_, row_scales, row_zps,
                               out);
      return true;
    }
    if (unpacked_type_ == Type::kI4) {
      DequantizeBlockwiseI4Row(reinterpret_cast<const int4_t*>(q_ptr),
                               blocks_per_row, block_size_, row_scales, row_zps,
                               out);
      return true;
    }
    if (unpacked_type_ == Type::kI8) {
      DequantizeBlockwiseI8Row(reinterpret_cast<const int8_t*>(q_ptr),
                               blocks_per_row, block_size_, row_scales, row_zps,
                               out);
      return true;
    }
    return false;
  }

  std::shared_ptr<OwningCpuBuffer> EnsureMaterializedInternal(
      BlockwiseQuantization::MaterializedBlockwiseParams* out_params,
      bool export_params) {
    if (materialized_.load(std::memory_order_acquire) && !export_params) {
      absl::MutexLock lock(mu_);
      if (buffer_ != nullptr) return buffer_;
    }

    absl::MutexLock lock(mu_);
    if (buffer_ == nullptr) {
      std::shared_ptr<OwningCpuBuffer> dst_buf =
          OwningCpuBuffer::AllocateAs(unpacked_type_, total_elements_);
      if (dst_buf == nullptr) return nullptr;
      std::vector<float> scales_for_bq(total_blocks_);
      std::vector<float> fzps_for_bq;
      if (may_have_fzp_) {
        fzps_for_bq.resize(total_blocks_);
      }
      bool any_fzp = false;
      if (!UnpackBlockwiseMatrixWithLookahead(
               *parser_, info_, shape_, native_subblock_quantization_,
               block_size_, raw_bytes_, unpacked_bytes_, raw_ptr_,
               dst_buf->data(), scales_for_bq.data(),
               may_have_fzp_ ? fzps_for_bq.data() : nullptr, &any_fzp)
               .ok()) {
        return nullptr;
      }
      if (!any_fzp) {
        fzps_for_bq.clear();
      }
      buffer_ = std::move(dst_buf);
      materialized_.store(true, std::memory_order_release);
      if (export_params && out_params != nullptr) {
        out_params->scales = std::move(scales_for_bq);
        out_params->float_zero_points = std::move(fzps_for_bq);
      } else if (auto bq = weak_bq_.lock()) {
        // Populate `bq` while holding `mu_` so a concurrent
        // `ReleaseMaterializedData()` cannot interleave and lose its reset.
        bq->SetMaterializedParams(std::move(scales_for_bq),
                                  std::move(fzps_for_bq));
      }
      return buffer_;
    }

    if (export_params && out_params != nullptr) {
      bool copied = false;
      if (auto bq = weak_bq_.lock()) {
        bq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
              if (scales.size() != total_blocks_) return;
              out_params->scales.assign(scales.begin(), scales.end());
              if (zero_points.IsSymmetric()) {
                out_params->float_zero_points.clear();
              } else {
                out_params->float_zero_points =
                    zero_points.CopyAs<float>(total_blocks_)
                        .value_or(std::vector<float>{});
              }
              copied = true;
            });
      }
      if (!copied) {
        // Never write into `buffer_->data()` once `buffer_` is published.
        std::vector<std::byte> scratch(unpacked_bytes_);
        std::vector<float> tmp_scales(total_blocks_);
        std::vector<float> tmp_fzps(may_have_fzp_ ? total_blocks_ : 0);
        bool any_fzp = false;
        if (UnpackBlockwiseMatrixInto(
                info_.type, shape_, native_subblock_quantization_, block_size_,
                raw_ptr_, scratch.data(), tmp_scales.data(),
                may_have_fzp_ ? tmp_fzps.data() : nullptr, &any_fzp)
                .ok()) {
          out_params->scales = std::move(tmp_scales);
          if (any_fzp) {
            out_params->float_zero_points = std::move(tmp_fzps);
          } else {
            out_params->float_zero_points.clear();
          }
        }
      }
    }
    return buffer_;
  }

  std::shared_ptr<const GgufParser> parser_;
  GgufTensorInfo info_;
  const uint8_t* raw_ptr_ = nullptr;
  size_t raw_bytes_ = 0;
  Type unpacked_type_ = Type::kUnknown;
  Shape shape_;
  int block_size_ = kBlockSize32;
  bool may_have_fzp_ = false;
  bool native_subblock_quantization_ = false;
  size_t total_elements_ = 0;
  size_t total_blocks_ = 0;
  size_t unpacked_bytes_ = 0;
  std::weak_ptr<BlockwiseQuantization> weak_bq_;

  mutable absl::Mutex mu_;
  std::shared_ptr<OwningCpuBuffer> buffer_ ABSL_GUARDED_BY(mu_);
  std::atomic<bool> materialized_{false};
};

TensorHandle BuildLazyBlockwiseMatrix(
    absl::string_view name, const std::shared_ptr<const GgufParser>& parser,
    const GgufTensorInfo& info, absl::Span<const uint8_t> data,
    const Shape& shape, Type unpacked_type, int block_size, bool may_have_fzp,
    bool native_subblock_quantization) {
  const size_t total_blocks = static_cast<size_t>(shape[0]) *
                              static_cast<size_t>(shape[1] / block_size);
  auto lazy_buf = std::make_shared<LazyGgufMatrixBuffer>(
      parser, info, data.data(), data.size(), unpacked_type, shape, block_size,
      may_have_fzp, native_subblock_quantization);
  std::weak_ptr<LazyGgufMatrixBuffer> weak_buf = lazy_buf;
  const uint8_t* raw_ptr = data.data();
  const uint32_t ggml_type = info.type;
  auto lazy_bq = BlockwiseQuantization::CreateLazily(
      block_size, /*quantized_dimension=*/0, total_blocks,
      [weak_buf, parser, info, raw_ptr, ggml_type, shape, unpacked_type,
       block_size, may_have_fzp, native_subblock_quantization]()
          -> BlockwiseQuantization::MaterializedBlockwiseParams {
        if (auto buf = weak_buf.lock()) {
          return buf->EnsureMaterializedAndReturnParams();
        }
        BlockwiseQuantization::MaterializedBlockwiseParams params;
        const size_t num_elems =
            static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[1]);
        const size_t num_blks = static_cast<size_t>(shape[0]) *
                                static_cast<size_t>(shape[1] / block_size);
        auto tmp = OwningCpuBuffer::AllocateAs(unpacked_type, num_elems);
        std::vector<float> scales(num_blks);
        std::vector<float> fzps(may_have_fzp ? num_blks : 0);
        bool any_fzp = false;
        if (tmp != nullptr &&
            UnpackBlockwiseMatrixInto(
                ggml_type, shape, native_subblock_quantization, block_size,
                raw_ptr, tmp->data(), scales.data(),
                may_have_fzp ? fzps.data() : nullptr, &any_fzp)
                .ok()) {
          params.scales = std::move(scales);
          if (any_fzp) {
            params.float_zero_points = std::move(fzps);
          }
        }
        parser->AdviseDontNeed(info);
        return params;
      },
      BlockwiseQuantization::LazyOptions{
          .zero_points =
              may_have_fzp
                  ? BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat
                  : BlockwiseQuantization::ZeroPointPresence::kNone,
          .pre_sanitized = true,
      });
  lazy_buf->BindQuantization(lazy_bq);
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = unpacked_type,
                                 .shape = shape,
                                 .buffer = std::move(lazy_buf),
                                 .quantization = std::move(lazy_bq)});
}

}  // namespace

absl::string_view GgmlTypeName(uint32_t type) {
  switch (type) {
    case kGgmlTypeF32:
      return "F32";
    case kGgmlTypeF16:
      return "F16";
    case kGgmlTypeQ4_0:
      return "Q4_0";
    case kGgmlTypeQ4_1:
      return "Q4_1";
    case kGgmlTypeQ5_0:
      return "Q5_0";
    case kGgmlTypeQ5_1:
      return "Q5_1";
    case kGgmlTypeQ8_0:
      return "Q8_0";
    case kGgmlTypeQ2_K:
      return "Q2_K";
    case kGgmlTypeQ3_K:
      return "Q3_K";
    case kGgmlTypeQ4_K:
      return "Q4_K";
    case kGgmlTypeQ5_K:
      return "Q5_K";
    case kGgmlTypeQ6_K:
      return "Q6_K";
    case kGgmlTypeIQ2_XXS:
      return "IQ2_XXS";
    case kGgmlTypeIQ2_XS:
      return "IQ2_XS";
    case kGgmlTypeIQ3_XXS:
      return "IQ3_XXS";
    case kGgmlTypeIQ1_S:
      return "IQ1_S";
    case kGgmlTypeIQ4_NL:
      return "IQ4_NL";
    case kGgmlTypeIQ3_S:
      return "IQ3_S";
    case kGgmlTypeIQ2_S:
      return "IQ2_S";
    case kGgmlTypeIQ4_XS:
      return "IQ4_XS";
    case kGgmlTypeIQ1_M:
      return "IQ1_M";
    case kGgmlTypeBF16:
      return "BF16";
    case kGgmlTypeTQ1_0:
      return "TQ1_0";
    case kGgmlTypeTQ2_0:
      return "TQ2_0";
    case kGgmlTypeMXFP4:
      return "MXFP4";
    case kGgmlTypeNVFP4:
      return "NVFP4";
    case kGgmlTypeQ1_0:
      return "Q1_0";
    case kGgmlTypeQ2_0:
      return "Q2_0";
    case kGgmlTypeF8_E4M3:
      return "F8_E4M3";
    default:
      if (type < GGML_TYPE_COUNT) {
        const char* name = ggml_type_name(static_cast<ggml_type>(type));
        if (name != nullptr) return name;
      }
      return "UNKNOWN";
  }
}

// TODO(b/498762109): Unify `GgufLoader` with
// `::litert::agent::GgufWeightLoader`
// (`third_party/odml/litert/agent/runner/gguf_weight_loader.cc`) so GGUF
// weights are loaded as-is and transformed via declarative ExecutionPlan
// transforms.
int GgufLoader::CompactQ4ExpertsBlockSizeFor(absl::string_view name,
                                             uint32_t ggml_type,
                                             const Shape& shape) const {
  int blk = compact_q4_experts_block_size_;
  if (compact_q4_down_experts_block_size_ > 0 && IsDownExpertsName(name)) {
    blk = compact_q4_down_experts_block_size_;
  }
  if (blk <= kBlockSize32 || !IsCompactable4BitType(ggml_type) ||
      !IsStackedExpertsName(name) || shape.size() != 2 || shape[0] <= 0 ||
      shape[1] <= 0 || shape[1] % blk != 0 ||
      (ggml_type == kGgmlTypeQ4_K && shape[1] % 256 != 0)) {
    return 0;
  }
  return blk;
}

absl::StatusOr<std::shared_ptr<const GgufParser>> GgufLoader::ParserForTensor(
    absl::string_view name) const {
  auto it = tensor_to_shard_.find(name);
  if (it == tensor_to_shard_.end()) {
    return absl::NotFoundError(absl::StrCat("Tensor not found: ", name));
  }
  return parsers_[it->second];
}

void GgufLoader::AdviseRandom(absl::string_view name) const {
  if (absl::StatusOr<std::shared_ptr<const GgufParser>> shard_parser =
          ParserForTensor(name);
      shard_parser.ok()) {
    if (absl::StatusOr<GgufTensorInfo> info =
            (*shard_parser)->GetTensorInfo(std::string(name));
        info.ok()) {
      (*shard_parser)->AdviseRandom(*info);
    }
  }
}

void GgufLoader::AdviseDontNeed(absl::string_view name) const {
  auto shard_or = ParserForTensor(name);
  if (!shard_or.ok()) return;
  auto info_or = (*shard_or)->GetTensorInfo(std::string(name));
  if (!info_or.ok()) return;
  (*shard_or)->AdviseDontNeed(*info_or);
}

std::string GgufLoader::GetShardPathForTensor(absl::string_view name) const {
  auto shard_or = ParserForTensor(name);
  if (!shard_or.ok()) return "";
  return (*shard_or)->GetFilePath();
}

absl::StatusOr<std::unique_ptr<GgufLoader>> GgufLoader::Load(
    absl::string_view file_path) {
  std::unique_ptr<GgufLoader> loader(new GgufLoader());
  if (const char* env = std::getenv("LRT_GGUF_LOW_BIT_BLOCK_SIZE");
      env != nullptr && env[0] != '\0') {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed) &&
        (parsed == 32 || parsed == 64 || parsed == 128 || parsed == 256)) {
      loader->SetLowBitBlockSize(parsed);
    }
  }
  if (const char* env = std::getenv("LRT_GGUF_COMPACT_Q4_EXPERTS_BLOCK_SIZE");
      env != nullptr && env[0] != '\0') {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed)) {
      loader->SetCompactQ4ExpertsBlockSize(parsed);
    }
  }
  if (const char* env =
          std::getenv("LRT_GGUF_COMPACT_Q4_DOWN_EXPERTS_BLOCK_SIZE");
      env != nullptr && env[0] != '\0') {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed)) {
      loader->SetCompactQ4DownExpertsBlockSize(parsed);
    }
  }
  const std::vector<std::string> candidate_shards =
      ParseGgufSplitPaths(file_path);
  // Load the primary shard first to read `split.count` before resolving (and
  // probing for) its siblings.
  const std::string primary = candidate_shards.size() > 1
                                  ? candidate_shards[0]
                                  : std::string(file_path);
  if (primary != file_path) {
    std::error_code ec;
    if (!std::filesystem::exists(primary, ec) || ec) {
      return absl::NotFoundError(
          absl::StrCat("GGUF split primary shard not found: ", primary,
                       " (requested via ", file_path, ")"));
    }
  }
  LRT_TENSOR_RETURN_IF_ERROR(loader->parser_->Load(primary));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const std::vector<std::string> shards_to_load,
      ResolveGgufSplitShards(file_path, candidate_shards,
                             loader->parser_->GetMetadataInt("split.count")));

  loader->parsers_.reserve(shards_to_load.size());
  loader->parsers_.push_back(loader->parser_);
  for (size_t s = 1; s < shards_to_load.size(); ++s) {
    auto shard_parser = std::make_shared<GgufParser>();
    LRT_TENSOR_RETURN_IF_ERROR(shard_parser->Load(shards_to_load[s]));
    loader->parsers_.push_back(std::move(shard_parser));
  }

  size_t total_tensors = 0;
  for (const auto& shard : loader->parsers_) {
    total_tensors += shard->GetTensorInfos().size();
  }
  loader->tensor_names_.reserve(total_tensors);
  loader->tensor_to_shard_.reserve(total_tensors);
  for (size_t s = 0; s < loader->parsers_.size(); ++s) {
    for (const GgufTensorInfo& info : loader->parsers_[s]->GetTensorInfos()) {
      if (!loader->tensor_to_shard_.emplace(info.name, s).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Duplicate GGUF tensor '", info.name, "' across split shards"));
      }
      loader->tensor_names_.push_back(info.name);
    }
  }
  return loader;
}

absl::StatusOr<TensorHandle> GgufLoader::LoadTensorAsFp32(
    absl::string_view name) const {
  const std::string name_str(name);
  LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<const GgufParser> shard_parser,
                              ParserForTensor(name));
  LRT_TENSOR_ASSIGN_OR_RETURN(GgufTensorInfo info,
                              shard_parser->GetTensorInfo(name_str));
  LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const uint8_t> data,
                              shard_parser->GetTensorData(name_str));
  Shape shape;
  size_t num_elements = 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      ValidateInfoAndSpan(info, data, &shape, &num_elements));

  std::vector<float> values(num_elements);
  LRT_TENSOR_RETURN_IF_ERROR(
      DequantizeElements(info.type, data.data(), num_elements, values.data()));
  shard_parser->AdviseDontNeed(info);
  return TensorHandle(TensorInit{.name = name_str,
                                 .type = Type::kFP32,
                                 .shape = std::move(shape),
                                 .buffer = std::move(values)});
}

absl::Status GgufRowReader::ReadRow(int row, absl::Span<float> dst) const {
  if (!valid()) {
    return absl::FailedPreconditionError("GgufRowReader is not initialized");
  }
  if (row < 0 || row >= rows_) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF row index ", row, " out of range [0, ", rows_, ")"));
  }
  if (dst.size() != static_cast<size_t>(cols_)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "GGUF row destination size ", dst.size(), " != cols ", cols_));
  }
  return DequantizeElements(ggml_type_,
                            data_ + static_cast<size_t>(row) * row_bytes_,
                            static_cast<size_t>(cols_), dst.data());
}

void GgufRowReader::AdviseDontNeed() const {
  if (owner_ == nullptr || tensor_name_.empty()) return;
  owner_->AdviseDontNeed(tensor_name_);
}

absl::StatusOr<GgufRowReader> GgufLoader::CreateRowReader(
    std::shared_ptr<const GgufLoader> loader, absl::string_view name) {
  if (loader == nullptr) {
    return absl::InvalidArgumentError(
        "GgufLoader::CreateRowReader: null loader");
  }
  const std::string name_str(name);
  LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<const GgufParser> shard_parser,
                              loader->ParserForTensor(name));
  LRT_TENSOR_ASSIGN_OR_RETURN(GgufTensorInfo info,
                              shard_parser->GetTensorInfo(name_str));
  LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const uint8_t> data,
                              shard_parser->GetTensorData(name_str));
  Shape shape;
  size_t num_elements = 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      ValidateInfoAndSpan(info, data, &shape, &num_elements));
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "GGUF row reader requires a positive 2-D tensor for '", name, "'"));
  }
  const size_t block_size = BlockSizeForType(info.type);
  const size_t bytes_per_block = TypeBytesPerBlock(info.type);
  const size_t row_bytes =
      (static_cast<size_t>(shape[1]) / block_size) * bytes_per_block;
  return GgufRowReader(std::move(loader), name_str, info.type, shape[0],
                       shape[1], row_bytes, data.data());
}

absl::StatusOr<TensorHandle> GgufLoader::LoadTensorMetadataOnly(
    absl::string_view name) const {
  const std::string name_str(name);
  LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<const GgufParser> shard_parser,
                              ParserForTensor(name));
  LRT_TENSOR_ASSIGN_OR_RETURN(GgufTensorInfo info,
                              shard_parser->GetTensorInfo(name_str));
  // Validates the header dimensions against the payload span exactly like
  // `LoadTensor` (without touching payload pages) so crafted headers can't
  // drive oversized placeholder allocations.
  LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const uint8_t> data,
                              shard_parser->GetTensorData(name_str));
  Shape shape;
  size_t num_elements = 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      ValidateInfoAndSpan(info, data, &shape, &num_elements));
  LRT_TENSOR_RETURN_IF_ERROR(MaybeFlattenStackedExperts(name, &shape));
  // Mirrors the storage type and quantization kind chosen by `LoadTensor`.
  if (const int compact_blk =
          CompactQ4ExpertsBlockSizeFor(name, info.type, shape);
      compact_blk > 0) {
    return TensorHandle(TensorInit{
        .name = name_str,
        .type = Type::kI4,
        .shape = std::move(shape),
        .quantization = std::make_shared<BlockwiseQuantization>(
            std::vector<float>{}, ZeroPoints{}, compact_blk,
            /*quantized_dimension=*/0)});
  }
  if (shape.size() == 2 && shape[0] > 0 && shape[1] > 0 &&
      shape[1] % kBlockSize32 == 0) {
    const int rows = shape[0];
    const bool use_native_subblock = EffectiveNativeSubblockForTensor(
        name, native_subblock_quantization_, native_subblock_stacked_experts_);
    if (std::optional<LazyMatrixParams> params = SupportsLazyBlockwiseMatrix(
            info.type, shape, use_native_subblock, low_bit_block_size_);
        params.has_value()) {
      // Leave `scales` empty on bufferless stubs so warm-cache graph builds do
      // not allocate hundreds of MB of dummy block-32 scale vectors; consumers
      // resolve scales from the persistent GPU/XNNPACK weight cache. A
      // 1-element float zero point marks affine (non-symmetric) weights.
      ZeroPoints zero_points = params->may_have_fzp
                                   ? ZeroPoints::Float(std::vector<float>{1.0f})
                                   : ZeroPoints{};
      return TensorHandle(TensorInit{
          .name = name_str,
          .type = params->unpacked_type,
          .shape = std::move(shape),
          .quantization = std::make_shared<BlockwiseQuantization>(
              std::vector<float>{}, std::move(zero_points), params->block_size,
              /*quantized_dimension=*/0)});
    }
    if (IsHighBitQuantizedType(info.type)) {
      return TensorHandle(TensorInit{
          .name = name_str,
          .type = Type::kI8,
          .shape = std::move(shape),
          .quantization = std::make_shared<PerChannelAffineQuantization>(
              std::vector<float>(rows, 1.0f), std::vector<int64_t>(1, 0),
              /*quantized_dimension=*/0)});
    }
  }
  return TensorHandle(TensorInit{
      .name = name_str, .type = Type::kFP32, .shape = std::move(shape)});
}

absl::StatusOr<TensorHandle> GgufLoader::LoadTensor(
    absl::string_view name) const {
  const std::string name_str(name);
  LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<const GgufParser> shard_parser,
                              ParserForTensor(name));
  LRT_TENSOR_ASSIGN_OR_RETURN(GgufTensorInfo info,
                              shard_parser->GetTensorInfo(name_str));
  LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const uint8_t> data,
                              shard_parser->GetTensorData(name_str));
  Shape shape;
  size_t num_elements = 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      ValidateInfoAndSpan(info, data, &shape, &num_elements));

  LRT_TENSOR_RETURN_IF_ERROR(MaybeFlattenStackedExperts(name, &shape));
  if (const int compact_blk =
          CompactQ4ExpertsBlockSizeFor(name, info.type, shape);
      compact_blk > 0) {
    if (lazy_quantized_matrices_) {
      return BuildLazyBlockwiseMatrix(name, shard_parser, info, data, shape,
                                      Type::kI4, compact_blk,
                                      /*may_have_fzp=*/false,
                                      /*native_subblock_quantization=*/false);
    }
    absl::StatusOr<TensorHandle> res = TranscodeMatrixToBlockwiseI4(
        name, info.type, shape, data.data(), compact_blk);
    shard_parser->AdviseDontNeed(info);
    return res;
  }
  if (shape.size() == 2 && shape[1] % kBlockSize32 == 0) {
    const bool use_native_subblock = EffectiveNativeSubblockForTensor(
        name, native_subblock_quantization_, native_subblock_stacked_experts_);
    if (lazy_quantized_matrices_) {
      if (std::optional<LazyMatrixParams> params = SupportsLazyBlockwiseMatrix(
              info.type, shape, use_native_subblock, low_bit_block_size_);
          params.has_value()) {
        if (name == "token_embd.weight" ||
            absl::EndsWith(name, ".embed_tokens.weight")) {
          shard_parser->AdviseRandom(info);
        }
        return BuildLazyBlockwiseMatrix(
            name, shard_parser, info, data, shape, params->unpacked_type,
            params->block_size, params->may_have_fzp, use_native_subblock);
      }
    }
    if (use_native_subblock) {
      if (info.type == kGgmlTypeQ2_K && shape[1] % 256 == 0) {
        absl::StatusOr<TensorHandle> res =
            UnpackQ2_KMatrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
      if (info.type == kGgmlTypeQ3_K && shape[1] % 256 == 0) {
        absl::StatusOr<TensorHandle> res =
            UnpackQ3_KMatrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
      if (info.type == kGgmlTypeQ5_0) {
        absl::StatusOr<TensorHandle> res =
            UnpackQ5_0Matrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
      if (info.type == kGgmlTypeQ5_1) {
        absl::StatusOr<TensorHandle> res =
            UnpackQ5_1Matrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
      if (info.type == kGgmlTypeQ6_K && shape[1] % 256 == 0) {
        absl::StatusOr<TensorHandle> res =
            UnpackQ6_KSubblockMatrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
      if (info.type == kGgmlTypeIQ4_NL) {
        absl::StatusOr<TensorHandle> res =
            UnpackIQ4_NLMatrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
      if (info.type == kGgmlTypeIQ4_XS && shape[1] % 256 == 0) {
        absl::StatusOr<TensorHandle> res =
            UnpackIQ4_XSMatrix(name, shape, data.data());
        shard_parser->AdviseDontNeed(info);
        return res;
      }
    }
    if (info.type == kGgmlTypeQ4_0) {
      absl::StatusOr<TensorHandle> res =
          UnpackQ4_0Matrix(name, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (info.type == kGgmlTypeQ4_1) {
      absl::StatusOr<TensorHandle> res =
          UnpackQ4_1Matrix(name, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (info.type == kGgmlTypeQ4_K && shape[1] % 256 == 0) {
      absl::StatusOr<TensorHandle> res =
          UnpackQ4_KMatrix(name, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (info.type == kGgmlTypeQ5_K && shape[1] % 256 == 0) {
      absl::StatusOr<TensorHandle> res =
          UnpackQ5_KMatrix(name, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (info.type == kGgmlTypeQ6_K && shape[1] % 256 == 0) {
      absl::StatusOr<TensorHandle> res =
          UnpackQ6_KMatrix(name, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (info.type == kGgmlTypeQ8_0) {
      absl::StatusOr<TensorHandle> res =
          UnpackQ8_0Matrix(name, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (IsLowBitQuantizedType(info.type)) {
      absl::StatusOr<TensorHandle> res = TranscodeMatrixToBlockwiseI4(
          name, info.type, shape, data.data(), low_bit_block_size_);
      shard_parser->AdviseDontNeed(info);
      return res;
    }
    if (IsHighBitQuantizedType(info.type)) {
      absl::StatusOr<TensorHandle> res =
          TranscodeMatrixToPerChannelI8(name, info.type, shape, data.data());
      shard_parser->AdviseDontNeed(info);
      return res;
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle fp32, LoadTensorAsFp32(name));
  if (fp32.GetShape().size() == 3 && IsStackedExpertsName(name)) {
    const Shape& s = fp32.GetShape();
    fp32.SetShape({s[0] * s[1], s[2]});
  }
  return fp32;
}

std::optional<uint64_t> TryGetGgufSourceRowBytes(const Buffer& buffer) {
  if (buffer.IsA(LazyGgufMatrixBuffer::TypeId())) {
    return static_cast<const LazyGgufMatrixBuffer&>(buffer)
        .UnmaterializedRowBytes();
  }
  return std::nullopt;
}

}  // namespace litert::tensor
