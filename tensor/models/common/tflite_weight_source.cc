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

#include "tensor/models/common/tflite_weight_source.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/string.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/fp16.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tensor::models::common {

namespace {

absl::string_view ToAbslStringView(const flatbuffers::String* str) {
  return str == nullptr ? absl::string_view{}
                        : absl::string_view(str->c_str(), str->size());
}

// Advises the OS to drop clean file-backed pages strictly interior to
// `[data, data + byte_size)` without freeing or unmapping the shared mapping.
void AdviseReleaseInteriorPages(const std::byte* data, size_t byte_size,
                                bool is_file_backed_mmap) {
#if !defined(_WIN32)
  if (!is_file_backed_mmap || data == nullptr || byte_size == 0) {
    return;
  }
  const int64_t page_size_raw = sysconf(_SC_PAGESIZE);
  if (page_size_raw <= 0) {
    return;
  }
  const size_t page_size = static_cast<size_t>(page_size_raw);
  const uintptr_t raw_start = reinterpret_cast<uintptr_t>(data);
  const uintptr_t raw_end = raw_start + byte_size;
  if (raw_end < raw_start) {
    return;
  }
  const uintptr_t aligned_start =
      (raw_start + page_size - 1) & ~(uintptr_t{page_size - 1});
  const uintptr_t aligned_end = raw_end & ~(uintptr_t{page_size - 1});
  if (aligned_end > aligned_start) {
    (void)madvise(reinterpret_cast<void*>(aligned_start),
                  aligned_end - aligned_start, MADV_DONTNEED);
  }
#else
  (void)data;
  (void)byte_size;
  (void)is_file_backed_mmap;
#endif
}

absl::StatusOr<Type> MapTfliteTensorType(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_FLOAT32:
      return Type::kFP32;
    case tflite::TensorType_FLOAT16:
      return Type::kFP16;
    case tflite::TensorType_BFLOAT16:
      return Type::kBF16;
    case tflite::TensorType_INT32:
      return Type::kI32;
    case tflite::TensorType_INT64:
      return Type::kI64;
    case tflite::TensorType_UINT8:
      return Type::kU8;
    case tflite::TensorType_INT8:
      return Type::kI8;
    case tflite::TensorType_INT4:
      return Type::kI4;
    case tflite::TensorType_INT2:
      return Type::kI2;
    case tflite::TensorType_BOOL:
      return Type::kBOOL;
    default:
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported TFLite tensor type: ", static_cast<int>(type)));
  }
}

absl::StatusOr<size_t> ExpectedByteSize(Type type,
                                        absl::Span<const int> shape) {
  size_t elements = 1;
  for (const int dim : shape) {
    if (dim < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Dynamic/negative TFLite tensor dimension: ", dim));
    }
    const size_t udim = static_cast<size_t>(dim);
    if (udim != 0 && elements > std::numeric_limits<size_t>::max() / udim) {
      return absl::InvalidArgumentError("TFLite tensor element count overflow");
    }
    elements *= udim;
  }
  switch (type) {
    case Type::kI2:
      return (elements + 3) / 4;
    case Type::kI4:
      return (elements + 1) / 2;
    case Type::kI8:
    case Type::kU8:
    case Type::kBOOL:
      return elements;
    case Type::kFP16:
    case Type::kBF16:
      if (elements > std::numeric_limits<size_t>::max() / 2) {
        return absl::InvalidArgumentError("TFLite tensor byte size overflow");
      }
      return elements * 2;
    case Type::kFP32:
    case Type::kI32:
      if (elements > std::numeric_limits<size_t>::max() / 4) {
        return absl::InvalidArgumentError("TFLite tensor byte size overflow");
      }
      return elements * 4;
    case Type::kI64:
      if (elements > std::numeric_limits<size_t>::max() / 8) {
        return absl::InvalidArgumentError("TFLite tensor byte size overflow");
      }
      return elements * 8;
    default:
      return absl::UnimplementedError("Unsupported tensor element type");
  }
}

float ClampNonZeroNormalScale(float s) {
  constexpr float kMinNormal = std::numeric_limits<float>::min();
  if (!std::isfinite(s)) {
    return kMinNormal;
  }
  if (s > -kMinNormal && s < kMinNormal) {
    return std::signbit(s) ? -kMinNormal : kMinNormal;
  }
  return s;
}

void MixU64(void (*mix_fn)(uint64_t*, const std::byte*, size_t),
            uint64_t* state, uint64_t value) {
  mix_fn(state, reinterpret_cast<const std::byte*>(&value), sizeof(value));
}

struct RawBlockwiseParams {
  int block_size = 0;
  int quantized_dimension = 0;
  size_t num_blocks = 0;
  Type scales_type = Type::kUnknown;
  const std::byte* scales_data = nullptr;
  size_t scales_byte_size = 0;
  bool has_zero_points = false;
  Type zp_type = Type::kUnknown;
  const std::byte* zp_data = nullptr;
  size_t zp_byte_size = 0;
  size_t num_zps = 0;
};

bool IsFloatType(Type type) {
  return type == Type::kFP32 || type == Type::kFP16 || type == Type::kBF16;
}

bool IsSupportedZeroPointType(Type type) {
  return IsFloatType(type) || type == Type::kI8 || type == Type::kU8 ||
         type == Type::kI32 || type == Type::kI64 || type == Type::kI4;
}

absl::StatusOr<size_t> ComputeElementCount(absl::Span<const int> shape) {
  size_t elements = 1;
  for (const int dim : shape) {
    if (dim < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Dynamic/negative TFLite tensor dimension: ", dim));
    }
    const size_t udim = static_cast<size_t>(dim);
    if (udim != 0 && elements > std::numeric_limits<size_t>::max() / udim) {
      return absl::InvalidArgumentError("TFLite tensor element count overflow");
    }
    elements *= udim;
  }
  return elements;
}

float ReadFloatElement(Type type, const std::byte* data, size_t idx) {
  const auto* u8 = reinterpret_cast<const uint8_t*>(data);
  switch (type) {
    case Type::kFP32: {
      float v = 0.0f;
      std::memcpy(&v, u8 + idx * sizeof(float), sizeof(float));
      return v;
    }
    case Type::kFP16: {
      uint16_t bits = 0;
      std::memcpy(&bits, u8 + idx * sizeof(uint16_t), sizeof(uint16_t));
      return fp16_ieee_to_fp32_value(bits);
    }
    case Type::kBF16: {
      bf16_t b;
      std::memcpy(&b.val, u8 + idx * sizeof(uint16_t), sizeof(uint16_t));
      return static_cast<float>(b);
    }
    default:
      return 0.0f;
  }
}

int64_t ReadInt64Element(Type type, const std::byte* data, size_t idx) {
  const auto* u8 = reinterpret_cast<const uint8_t*>(data);
  switch (type) {
    case Type::kI8:
      return static_cast<int64_t>(reinterpret_cast<const int8_t*>(data)[idx]);
    case Type::kU8:
      return static_cast<int64_t>(u8[idx]);
    case Type::kI32: {
      int32_t v = 0;
      std::memcpy(&v, u8 + idx * sizeof(int32_t), sizeof(int32_t));
      return static_cast<int64_t>(v);
    }
    case Type::kI64: {
      int64_t v = 0;
      std::memcpy(&v, u8 + idx * sizeof(int64_t), sizeof(int64_t));
      return v;
    }
    case Type::kI4: {
      const uint8_t nibble = (u8[idx / 2] >> ((idx & 1u) * 4u)) & 0xFu;
      return (nibble & 0x8u) ? static_cast<int64_t>(nibble) - 16
                             : static_cast<int64_t>(nibble);
    }
    default:
      return 0;
  }
}

float ReadZeroPointAsFloat(const RawBlockwiseParams& bwq, size_t block_idx) {
  if (!bwq.has_zero_points || bwq.zp_data == nullptr || bwq.num_zps == 0) {
    return 0.0f;
  }
  const size_t idx = bwq.num_zps == 1 ? 0 : block_idx;
  if (idx >= bwq.num_zps) {
    return 0.0f;
  }
  if (IsFloatType(bwq.zp_type)) {
    return ReadFloatElement(bwq.zp_type, bwq.zp_data, idx);
  }
  return static_cast<float>(ReadInt64Element(bwq.zp_type, bwq.zp_data, idx));
}

std::vector<float> DecodeFloatSpan(Type type, const std::byte* data,
                                   size_t count) {
  std::vector<float> out(count);
  if (count == 0 || data == nullptr) {
    return out;
  }
  if (type == Type::kFP32) {
    std::memcpy(out.data(), data, count * sizeof(float));
    return out;
  }
  for (size_t i = 0; i < count; ++i) {
    out[i] = ReadFloatElement(type, data, i);
  }
  return out;
}

std::vector<int64_t> DecodeInt64Span(Type type, const std::byte* data,
                                     size_t count) {
  std::vector<int64_t> out(count);
  if (count == 0 || data == nullptr) {
    return out;
  }
  for (size_t i = 0; i < count; ++i) {
    out[i] = ReadInt64Element(type, data, i);
  }
  return out;
}

ZeroPoints DecodeRawZeroPoints(const RawBlockwiseParams& bwq) {
  if (!bwq.has_zero_points || bwq.zp_data == nullptr || bwq.num_zps == 0) {
    return ZeroPoints();
  }
  if (IsFloatType(bwq.zp_type)) {
    std::vector<float> zps =
        DecodeFloatSpan(bwq.zp_type, bwq.zp_data, bwq.num_zps);
    bool any_nonzero = false;
    for (float z : zps) {
      if (z != 0.0f) {
        any_nonzero = true;
        break;
      }
    }
    return any_nonzero ? ZeroPoints::Float(std::move(zps)) : ZeroPoints();
  }
  std::vector<int64_t> zps =
      DecodeInt64Span(bwq.zp_type, bwq.zp_data, bwq.num_zps);
  bool any_nonzero = false;
  for (int64_t z : zps) {
    if (z != 0) {
      any_nonzero = true;
      break;
    }
  }
  return any_nonzero ? ZeroPoints::Int(std::move(zps)) : ZeroPoints();
}

std::shared_ptr<Quantization> MakeQuantizationFromRawBlockwise(
    const RawBlockwiseParams& raw_bwq, absl::Span<const int> target_shape,
    std::shared_ptr<const void> keepalive) {
  // Normalize 2-D tensors with one block per row to per-channel quantization so
  // backends use their faster per-channel kernels (e.g. `qcint4`).
  if (target_shape.size() == 2 && raw_bwq.block_size == target_shape[1] &&
      raw_bwq.num_blocks == static_cast<size_t>(target_shape[0])) {
    std::vector<float> scales = DecodeFloatSpan(
        raw_bwq.scales_type, raw_bwq.scales_data, raw_bwq.num_blocks);
    ZeroPoints zps = DecodeRawZeroPoints(raw_bwq);
    return std::make_shared<PerChannelAffineQuantization>(
        std::move(scales), std::move(zps), /*quantized_dimension=*/0);
  }
  if (!raw_bwq.has_zero_points || IsFloatType(raw_bwq.zp_type)) {
    BlockwiseQuantization::LazyOptions lazy_opts;
    lazy_opts.zero_points =
        raw_bwq.has_zero_points
            ? BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat
            : BlockwiseQuantization::ZeroPointPresence::kNone;
    return BlockwiseQuantization::CreateLazily(
        raw_bwq.block_size, raw_bwq.quantized_dimension, raw_bwq.num_blocks,
        [raw = raw_bwq, keep = std::move(keepalive)]()
            -> BlockwiseQuantization::MaterializedBlockwiseParams {
          BlockwiseQuantization::MaterializedBlockwiseParams params;
          params.scales =
              DecodeFloatSpan(raw.scales_type, raw.scales_data, raw.num_blocks);
          if (raw.has_zero_points && raw.zp_data != nullptr &&
              raw.num_zps > 0) {
            std::vector<float> fzps =
                DecodeFloatSpan(raw.zp_type, raw.zp_data, raw.num_zps);
            bool any_nonzero = false;
            for (float z : fzps) {
              if (z != 0.0f) {
                any_nonzero = true;
                break;
              }
            }
            if (any_nonzero) {
              if (fzps.size() == 1 && raw.num_blocks > 1) {
                fzps.assign(raw.num_blocks, fzps[0]);
              }
              params.float_zero_points = std::move(fzps);
            }
          }
          return params;
        },
        lazy_opts);
  }
  std::vector<float> scales = DecodeFloatSpan(
      raw_bwq.scales_type, raw_bwq.scales_data, raw_bwq.num_blocks);
  ZeroPoints zps = DecodeRawZeroPoints(raw_bwq);
  return std::make_shared<BlockwiseQuantization>(
      std::move(scales), std::move(zps), raw_bwq.block_size,
      raw_bwq.quantized_dimension);
}

void HashQuantizedTensorMetadataAndBytes(
    void (*mix_fn)(uint64_t*, const std::byte*, size_t), uint64_t* state,
    Type type, absl::Span<const int> shape,
    const PerChannelAffineQuantization* pcq, const RawBlockwiseParams* raw_bwq,
    const std::byte* data, size_t byte_size) {
  MixU64(mix_fn, state, static_cast<uint64_t>(type));
  MixU64(mix_fn, state, static_cast<uint64_t>(shape.size()));
  for (const int d : shape) {
    MixU64(mix_fn, state, static_cast<uint64_t>(d));
  }
  if (raw_bwq != nullptr) {
    MixU64(mix_fn, state, 2);  // Blockwise quantization tag.
    MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->block_size));
    MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->quantized_dimension));
    MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->num_blocks));
    MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->scales_type));
    MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->scales_byte_size));
    if (raw_bwq->scales_data != nullptr && raw_bwq->scales_byte_size > 0) {
      mix_fn(state, raw_bwq->scales_data, raw_bwq->scales_byte_size);
    }
    if (raw_bwq->has_zero_points && raw_bwq->zp_data != nullptr &&
        raw_bwq->zp_byte_size > 0) {
      // `num_zps` disambiguates sub-byte payloads: an INT4 broadcast `{3}`
      // and a per-block `{3, 0}` share the same single byte.
      MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->zp_type));
      MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->num_zps));
      MixU64(mix_fn, state, static_cast<uint64_t>(raw_bwq->zp_byte_size));
      mix_fn(state, raw_bwq->zp_data, raw_bwq->zp_byte_size);
    } else {
      MixU64(mix_fn, state, 0);
    }
  } else if (pcq != nullptr) {
    MixU64(mix_fn, state, static_cast<uint64_t>(pcq->quantized_dimension));
    MixU64(mix_fn, state, static_cast<uint64_t>(pcq->scales.size()));
    if (!pcq->scales.empty()) {
      mix_fn(state, reinterpret_cast<const std::byte*>(pcq->scales.data()),
             pcq->scales.size() * sizeof(float));
    }
    if (auto izps = pcq->zero_points.Data<int64_t>();
        izps.ok() && !izps->empty()) {
      MixU64(mix_fn, state, static_cast<uint64_t>(izps->size()));
      mix_fn(state, reinterpret_cast<const std::byte*>(izps->data()),
             izps->size() * sizeof(int64_t));
    } else if (auto fzps = pcq->zero_points.Data<float>();
               fzps.ok() && !fzps->empty()) {
      MixU64(mix_fn, state, static_cast<uint64_t>(fzps->size()));
      mix_fn(state, reinterpret_cast<const std::byte*>(fzps->data()),
             fzps->size() * sizeof(float));
    } else {
      MixU64(mix_fn, state, 0);
    }
  } else {
    MixU64(mix_fn, state, 0);
  }
  MixU64(mix_fn, state, static_cast<uint64_t>(byte_size));
  if (data != nullptr && byte_size > 0) {
    mix_fn(state, data, byte_size);
  }
}

// Decodes one row `[row, 0..cols)` from raw TFLite bytes `data` into `out`.
bool DequantizeRowToFp32(Type type, int rows, int cols, const std::byte* data,
                         size_t byte_size,
                         const PerChannelAffineQuantization* pcq,
                         const RawBlockwiseParams* raw_bwq, int row,
                         absl::Span<float> out) {
  if (row < 0 || row >= rows || cols <= 0 ||
      out.size() != static_cast<size_t>(cols) || data == nullptr) {
    return false;
  }
  const size_t elem_offset =
      static_cast<size_t>(row) * static_cast<size_t>(cols);
  const auto* u8 = reinterpret_cast<const uint8_t*>(data);

  switch (type) {
    case Type::kFP32: {
      if ((elem_offset + static_cast<size_t>(cols)) * sizeof(float) >
          byte_size) {
        return false;
      }
      std::memcpy(out.data(), u8 + elem_offset * sizeof(float),
                  static_cast<size_t>(cols) * sizeof(float));
      return true;
    }
    case Type::kFP16: {
      if ((elem_offset + static_cast<size_t>(cols)) * 2 > byte_size) {
        return false;
      }
      const uint8_t* src = u8 + elem_offset * sizeof(uint16_t);
      for (int j = 0; j < cols; ++j) {
        uint16_t bits = 0;
        std::memcpy(&bits, src + static_cast<size_t>(j) * sizeof(uint16_t),
                    sizeof(uint16_t));
        out[j] = fp16_ieee_to_fp32_value(bits);
      }
      return true;
    }
    case Type::kBF16: {
      if ((elem_offset + static_cast<size_t>(cols)) * 2 > byte_size) {
        return false;
      }
      const uint8_t* src = u8 + elem_offset * sizeof(uint16_t);
      for (int j = 0; j < cols; ++j) {
        bf16_t val;
        std::memcpy(&val.val, src + static_cast<size_t>(j) * sizeof(uint16_t),
                    sizeof(uint16_t));
        out[j] = static_cast<float>(val);
      }
      return true;
    }
    case Type::kI8:
    case Type::kI4:
    case Type::kI2: {
      if (raw_bwq != nullptr) {
        if (raw_bwq->block_size <= 0 || cols % raw_bwq->block_size != 0 ||
            raw_bwq->scales_data == nullptr) {
          return false;
        }
        const size_t block_size = static_cast<size_t>(raw_bwq->block_size);
        const size_t blocks_per_row = static_cast<size_t>(cols) / block_size;
        const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
        if (row_block_base + blocks_per_row > raw_bwq->num_blocks) {
          return false;
        }
        const size_t end_elem = elem_offset + static_cast<size_t>(cols);
        if (type == Type::kI8 && end_elem > byte_size) return false;
        if (type == Type::kI4 && (end_elem + 1) / 2 > byte_size) return false;
        if (type == Type::kI2 && (end_elem + 3) / 4 > byte_size) return false;
        for (size_t b = 0; b < blocks_per_row; ++b) {
          const size_t block_idx = row_block_base + b;
          const float scale = ReadFloatElement(raw_bwq->scales_type,
                                               raw_bwq->scales_data, block_idx);
          const float zp = ReadZeroPointAsFloat(*raw_bwq, block_idx);
          const size_t col_start = b * block_size;
          if (type == Type::kI8) {
            const auto* i8 = reinterpret_cast<const int8_t*>(data);
            for (size_t k = 0; k < block_size; ++k) {
              out[col_start + k] =
                  (static_cast<float>(i8[elem_offset + col_start + k]) - zp) *
                  scale;
            }
          } else if (type == Type::kI4) {
            for (size_t k = 0; k < block_size; ++k) {
              const size_t elem = elem_offset + col_start + k;
              const uint8_t nibble =
                  (u8[elem / 2] >> ((elem & 1u) * 4u)) & 0xFu;
              const int q = (nibble & 0x8u) ? static_cast<int>(nibble) - 16
                                            : static_cast<int>(nibble);
              out[col_start + k] = (static_cast<float>(q) - zp) * scale;
            }
          } else {
            for (size_t k = 0; k < block_size; ++k) {
              const size_t elem = elem_offset + col_start + k;
              const uint8_t crumb = (u8[elem / 4] >> ((elem & 3u) * 2u)) & 0x3u;
              const int q = (crumb & 0x2u) ? static_cast<int>(crumb) - 4
                                           : static_cast<int>(crumb);
              out[col_start + k] = (static_cast<float>(q) - zp) * scale;
            }
          }
        }
        return true;
      }
      if (pcq == nullptr || pcq->quantized_dimension != 0 ||
          pcq->scales.empty() ||
          (pcq->scales.size() != 1 &&
           static_cast<size_t>(row) >= pcq->scales.size())) {
        return false;
      }
      const float scale =
          pcq->scales.size() == 1 ? pcq->scales[0] : pcq->scales[row];
      const absl::StatusOr<float> zero_point = pcq->zero_points.At<float>(row);
      if (!zero_point.ok()) {
        return false;
      }

      if (type == Type::kI8) {
        if (elem_offset + static_cast<size_t>(cols) > byte_size) {
          return false;
        }
        const auto* i8 = reinterpret_cast<const int8_t*>(data);
        for (int j = 0; j < cols; ++j) {
          out[j] =
              (static_cast<float>(i8[elem_offset + j]) - *zero_point) * scale;
        }
        return true;
      }
      if (type == Type::kI4) {
        const size_t end_elem = elem_offset + static_cast<size_t>(cols);
        if ((end_elem + 1) / 2 > byte_size) {
          return false;
        }
        if ((elem_offset & 1u) == 0 && (cols & 1) == 0) {
          const int4_t* packed =
              reinterpret_cast<const int4_t*>(data) + elem_offset / 2;
          for (int j = 0; j < cols; j += 2) {
            out[j] =
                (static_cast<float>(packed[j / 2].a) - *zero_point) * scale;
            out[j + 1] =
                (static_cast<float>(packed[j / 2].b) - *zero_point) * scale;
          }
          return true;
        }
        for (int j = 0; j < cols; ++j) {
          const size_t elem = elem_offset + static_cast<size_t>(j);
          const uint8_t nibble = (u8[elem / 2] >> ((elem & 1u) * 4u)) & 0xFu;
          const int q = (nibble & 0x8u) ? static_cast<int>(nibble) - 16
                                        : static_cast<int>(nibble);
          out[j] = (static_cast<float>(q) - *zero_point) * scale;
        }
        return true;
      }
      // Type::kI2
      const size_t end_elem = elem_offset + static_cast<size_t>(cols);
      if ((end_elem + 3) / 4 > byte_size) {
        return false;
      }
      if ((elem_offset & 3u) == 0 && (cols & 3) == 0) {
        const int2_t* packed =
            reinterpret_cast<const int2_t*>(data) + elem_offset / 4;
        for (int j = 0; j < cols; j += 4) {
          const int2_t p = packed[j / 4];
          out[j] = (static_cast<float>(p.a) - *zero_point) * scale;
          out[j + 1] = (static_cast<float>(p.b) - *zero_point) * scale;
          out[j + 2] = (static_cast<float>(p.c) - *zero_point) * scale;
          out[j + 3] = (static_cast<float>(p.d) - *zero_point) * scale;
        }
        return true;
      }
      for (int j = 0; j < cols; ++j) {
        const size_t elem = elem_offset + static_cast<size_t>(j);
        const uint8_t crumb = (u8[elem / 4] >> ((elem & 3u) * 2u)) & 0x3u;
        const int q = (crumb & 0x2u) ? static_cast<int>(crumb) - 4
                                     : static_cast<int>(crumb);
        out[j] = (static_cast<float>(q) - *zero_point) * scale;
      }
      return true;
    }
    default:
      return false;
  }
}

// Zero-copy read-only `Buffer` viewing a slice inside a TFLite FlatBuffer or
// external weight section kept alive via `keepalive`.
uint64_t TfliteQuantizedRowBytes(Type type, int rows, int cols,
                                 const PerChannelAffineQuantization* pcq,
                                 const RawBlockwiseParams* raw_bwq) {
  if (rows <= 0 || cols <= 0) return 0;
  uint64_t bytes =
      (static_cast<uint64_t>(cols) * static_cast<uint64_t>(BitSize(type)) + 7) /
      8;
  if (raw_bwq != nullptr && raw_bwq->block_size > 0 &&
      cols % raw_bwq->block_size == 0) {
    const uint64_t blocks_per_row =
        static_cast<uint64_t>(cols / raw_bwq->block_size);
    bytes += (blocks_per_row *
                  static_cast<uint64_t>(BitSize(raw_bwq->scales_type)) +
              7) /
             8;
    if (raw_bwq->has_zero_points && raw_bwq->zp_data != nullptr &&
        static_cast<uint64_t>(raw_bwq->num_zps) >=
            static_cast<uint64_t>(rows) * blocks_per_row) {
      bytes +=
          (blocks_per_row * static_cast<uint64_t>(BitSize(raw_bwq->zp_type)) +
           7) /
          8;
    }
  } else if (pcq != nullptr && pcq->quantized_dimension == 0) {
    if (pcq->scales.size() >= static_cast<size_t>(rows)) {
      bytes += sizeof(float);
    }
    if (!pcq->zero_points.empty() && !pcq->zero_points.IsSymmetric() &&
        pcq->zero_points.size() >= static_cast<size_t>(rows)) {
      bytes += pcq->zero_points.Data<float>().ok() ? sizeof(float)
                                                   : sizeof(int64_t);
    }
  }
  return bytes;
}

class TfliteMappedBuffer final : public Buffer {
 public:
  TfliteMappedBuffer(const std::byte* data, size_t byte_size, Type type,
                     Shape shape,
                     std::shared_ptr<const PerChannelAffineQuantization> pcq,
                     std::optional<RawBlockwiseParams> raw_bwq,
                     std::shared_ptr<const void> keepalive,
                     bool is_file_backed_mmap)
      : data_(data),
        byte_size_(byte_size),
        type_(type),
        shape_(std::move(shape)),
        pcq_(std::move(pcq)),
        raw_bwq_(std::move(raw_bwq)),
        keepalive_(std::move(keepalive)),
        is_file_backed_mmap_(is_file_backed_mmap) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<TfliteMappedBuffer>();
  }

  internal::TypeId GetTypeId() const override { return TypeId(); }

  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override { return byte_size_; }

  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Unowned(data_, byte_size_);
  }

  bool SupportsConcatMemoization() const override { return true; }

  bool HasDeterministicRawHash() const override { return true; }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    HashQuantizedTensorMetadataAndBytes(
        mix_fn, state, type_, shape_, pcq_.get(),
        raw_bwq_.has_value() ? &*raw_bwq_ : nullptr, data_, byte_size_);
  }

  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (shape_.size() != 2) {
      return false;
    }
    return DequantizeRowToFp32(
        type_, shape_[0], shape_[1], data_, byte_size_, pcq_.get(),
        raw_bwq_.has_value() ? &*raw_bwq_ : nullptr, row, out);
  }

  std::optional<uint64_t> SourceRowBytes() const {
    if (shape_.size() != 2 || shape_[0] <= 0 || shape_[1] <= 0) {
      return std::nullopt;
    }
    return TfliteQuantizedRowBytes(
        type_, shape_[0], shape_[1], pcq_.get(),
        raw_bwq_.has_value() ? &*raw_bwq_ : nullptr);
  }

  void ReleaseMaterializedData() override {
    AdviseReleaseInteriorPages(data_, byte_size_, is_file_backed_mmap_);
  }

  bool HasStableAddressAfterRelease() const override {
    return is_file_backed_mmap_;
  }

 private:
  const std::byte* data_;
  size_t byte_size_;
  Type type_;
  Shape shape_;
  std::shared_ptr<const PerChannelAffineQuantization> pcq_;
  std::optional<RawBlockwiseParams> raw_bwq_;
  std::shared_ptr<const void> keepalive_;
  bool is_file_backed_mmap_ = false;
};

// Zero-materialization `Buffer` concatenating `L` `[vocab, d_i]` TFLite
// embedding tables along axis 1 and decoding one row per token on demand.
class TfliteMultiTableRowBuffer final : public Buffer {
 public:
  struct TableSlice {
    const std::byte* data = nullptr;
    size_t byte_size = 0;
    Type type = Type::kUnknown;
    int rows = 0;
    int cols = 0;
    std::shared_ptr<const PerChannelAffineQuantization> pcq;
    std::optional<RawBlockwiseParams> raw_bwq;
  };

  TfliteMultiTableRowBuffer(std::vector<TableSlice> tables, int rows,
                            int total_cols,
                            std::shared_ptr<const void> keepalive,
                            bool is_file_backed_mmap)
      : tables_(std::move(tables)),
        rows_(rows),
        total_cols_(total_cols),
        keepalive_(std::move(keepalive)),
        is_file_backed_mmap_(is_file_backed_mmap) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<TfliteMultiTableRowBuffer>();
  }

  internal::TypeId GetTypeId() const override { return TypeId(); }

  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override {
    return static_cast<size_t>(rows_) * static_cast<size_t>(total_cols_) *
           sizeof(float);
  }

  bool IsMaterialized() const override { return false; }

  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Empty();
  }

  bool HasDeterministicRawHash() const override { return true; }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    MixU64(mix_fn, state, static_cast<uint64_t>(tables_.size()));
    for (const TableSlice& t : tables_) {
      const int shape_dims[2] = {t.rows, t.cols};
      HashQuantizedTensorMetadataAndBytes(
          mix_fn, state, t.type, shape_dims, t.pcq.get(),
          t.raw_bwq.has_value() ? &*t.raw_bwq : nullptr, t.data, t.byte_size);
    }
  }

  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (row < 0 || row >= rows_ ||
        out.size() != static_cast<size_t>(total_cols_)) {
      return false;
    }
    size_t col_offset = 0;
    for (const TableSlice& t : tables_) {
      if (!DequantizeRowToFp32(
              t.type, t.rows, t.cols, t.data, t.byte_size, t.pcq.get(),
              t.raw_bwq.has_value() ? &*t.raw_bwq : nullptr, row,
              out.subspan(col_offset, static_cast<size_t>(t.cols)))) {
        return false;
      }
      col_offset += static_cast<size_t>(t.cols);
    }
    return true;
  }

  uint64_t SourceRowBytes() const {
    uint64_t total = 0;
    for (const TableSlice& t : tables_) {
      total += TfliteQuantizedRowBytes(
          t.type, t.rows, t.cols, t.pcq.get(),
          t.raw_bwq.has_value() ? &*t.raw_bwq : nullptr);
    }
    return total;
  }

  void ReleaseMaterializedData() override {
    for (const TableSlice& t : tables_) {
      AdviseReleaseInteriorPages(t.data, t.byte_size, is_file_backed_mmap_);
    }
  }

 private:
  std::vector<TableSlice> tables_;
  int rows_ = 0;
  int total_cols_ = 0;
  std::shared_ptr<const void> keepalive_;
  bool is_file_backed_mmap_ = false;
};

// `.litertlm` `ExternalBufferGroup` names (see `litertlm_builder.py` and
// `externalize_tflite_flatbuffer.py`): a plain `<weight_group_name>` (default
// `"tflite_weights"`) selects the owning model's `TFLiteWeights` section, and
// `<weight_group_name>:<model_type>` selects another model's section after the
// builder deduplicates weights shared across models. Group 0 is an unnamed
// placeholder when groups are present.
constexpr char kWeightGroupModelTypeSeparator = ':';

absl::string_view ExternalWeightsForRole(const TfliteModelBuffers& buffers,
                                         TfliteModelRole role) {
  switch (role) {
    case TfliteModelRole::kPrefillDecode:
      return buffers.prefill_decode_weights;
    case TfliteModelRole::kEmbedder:
      return buffers.embedder_weights;
    case TfliteModelRole::kPerLayerEmbedder:
      return buffers.per_layer_embedder_weights;
  }
  return {};
}

// Maps a `.litertlm` TFLite model type wire string (the lowercase
// `LlmMetadata::TfLiteModelType` enum name) to its `TfliteModelRole`.
std::optional<TfliteModelRole> RoleFromModelTypeWireString(
    absl::string_view wire_name) {
  if (wire_name == "tf_lite_prefill_decode") {
    return TfliteModelRole::kPrefillDecode;
  }
  if (wire_name == "tf_lite_embedder") {
    return TfliteModelRole::kEmbedder;
  }
  if (wire_name == "tf_lite_per_layer_embedder") {
    return TfliteModelRole::kPerLayerEmbedder;
  }
  return std::nullopt;
}

struct ParsedModel {
  absl::string_view raw_bytes;
  const tflite::Model* model = nullptr;
  absl::flat_hash_map<uint32_t, const tflite::ExternalBuffer*>
      external_buffers_by_id;
  // External weights payload backing each `ExternalBuffer::group()` index, or
  // `std::nullopt` for groups naming a section this source does not hold.
  std::vector<std::optional<absl::string_view>> external_weights_by_group;
};

struct ResolvedTensorView {
  Type type = Type::kUnknown;
  Shape shape;
  const std::byte* data = nullptr;
  size_t byte_size = 0;
  bool has_data = false;
  bool has_quantization = false;
  std::shared_ptr<PerChannelAffineQuantization> pcq;
  std::optional<RawBlockwiseParams> raw_bwq;
  int quantized_dimension = 0;
  int block_size = 0;
  size_t num_scales = 0;
  float min_abs_scale = 0.0f;
  bool has_non_zero_zp = false;
  std::optional<TfliteStaticRange> static_range;
};

struct RawTensorSpan {
  Type type = Type::kUnknown;
  Shape shape;
  const std::byte* data = nullptr;
  size_t byte_size = 0;
  bool has_data = false;
};

// Resolves the raw bytes of tensor `t` from `parsed`: an `ExternalBuffer`
// slice of the weights section selected by its `group()`, an out-of-band
// `Buffer.offset`/`Buffer.size` region, or an inline `Buffer.data` vector.
// Bounds-checks the slice against its backing bytes and rejects payloads
// smaller than `type x shape` (trailing padding is allowed).
absl::StatusOr<RawTensorSpan> ResolveTensorDataSpan(const ParsedModel& parsed,
                                                    const tflite::Tensor* t) {
  if (t == nullptr) {
    return absl::InvalidArgumentError("Null TFLite tensor entry");
  }
  const tflite::Model* model = parsed.model;
  RawTensorSpan span;
  LRT_TENSOR_ASSIGN_OR_RETURN(span.type, MapTfliteTensorType(t->type()));
  if (const auto* shape = t->shape()) {
    span.shape.assign(shape->begin(), shape->end());
  }

  const uint32_t ext_id = t->external_buffer();
  if (ext_id != 0) {
    auto it = parsed.external_buffers_by_id.find(ext_id);
    if (it == parsed.external_buffers_by_id.end() || it->second == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Missing TFLite ExternalBuffer entry for id ", ext_id));
    }
    const tflite::ExternalBuffer* eb = it->second;
    if (eb->packing() != nullptr && !eb->packing()->empty() &&
        ToAbslStringView(eb->packing()) != "unpacked") {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported TFLite ExternalBuffer packing: ",
                       ToAbslStringView(eb->packing())));
    }
    const uint32_t group = eb->group();
    if (group >= parsed.external_weights_by_group.size() ||
        !parsed.external_weights_by_group[group].has_value()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unresolved TFLite ExternalBuffer group ", group, " (id=", ext_id,
          "): no matching weights section"));
    }
    const absl::string_view external_weights =
        *parsed.external_weights_by_group[group];
    const uint64_t offset = eb->offset();
    const uint64_t length = eb->length();
    if (offset > external_weights.size() ||
        length > external_weights.size() - offset) {
      return absl::InvalidArgumentError(
          absl::StrCat("Out-of-bounds TFLite ExternalBuffer slice (id=", ext_id,
                       ", offset=", offset, ", length=", length,
                       ", available=", external_weights.size(), ")"));
    }
    span.data =
        reinterpret_cast<const std::byte*>(external_weights.data() + offset);
    span.byte_size = static_cast<size_t>(length);
    span.has_data = length > 0;
  } else {
    const uint32_t buf_idx = t->buffer();
    if (buf_idx >= model->buffers()->size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid TFLite buffer index: ", buf_idx));
    }
    const tflite::Buffer* buf = model->buffers()->Get(buf_idx);
    if (buf != nullptr) {
      if (buf->offset() != 0 || buf->size() != 0) {
        const uint64_t offset = buf->offset();
        const uint64_t size = buf->size();
        if (offset > parsed.raw_bytes.size() ||
            size > parsed.raw_bytes.size() - offset) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Out-of-bounds TFLite Buffer offset/size (buffer=", buf_idx,
              ", offset=", offset, ", size=", size,
              ", model_bytes=", parsed.raw_bytes.size(), ")"));
        }
        span.data = reinterpret_cast<const std::byte*>(parsed.raw_bytes.data() +
                                                       offset);
        span.byte_size = static_cast<size_t>(size);
        span.has_data = size > 0;
      } else if (buf->data() != nullptr && !buf->data()->empty()) {
        const uint8_t* ptr = buf->data()->data();
        const size_t size = buf->data()->size();
        const auto uptr = reinterpret_cast<uintptr_t>(ptr);
        const auto ubase = reinterpret_cast<uintptr_t>(parsed.raw_bytes.data());
        if (uptr < ubase || (uptr - ubase) > parsed.raw_bytes.size() ||
            size > parsed.raw_bytes.size() - (uptr - ubase)) {
          return absl::InvalidArgumentError(
              "Out-of-bounds inline TFLite Buffer.data span");
        }
        span.data = reinterpret_cast<const std::byte*>(ptr);
        span.byte_size = size;
        span.has_data = true;
      }
    }
  }

  if (span.has_data) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const size_t expected_bytes,
                                ExpectedByteSize(span.type, span.shape));
    if (span.byte_size < expected_bytes) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Truncated TFLite tensor '", ToAbslStringView(t->name()), "': got ",
          span.byte_size, " bytes, expected ", expected_bytes));
    }
  }
  return span;
}

std::optional<TfliteStaticRange> ComputeStaticRange(Type type, float scale,
                                                    int64_t zero_point) {
  if (!std::isfinite(scale) || scale <= 0.0f) {
    return std::nullopt;
  }
  int64_t qmin = 0;
  int64_t qmax = 0;
  switch (type) {
    case Type::kI8:
      qmin = -128;
      qmax = 127;
      break;
    case Type::kU8:
      qmin = 0;
      qmax = 255;
      break;
    case Type::kI4:
      qmin = -8;
      qmax = 7;
      break;
    case Type::kI2:
      qmin = -2;
      qmax = 1;
      break;
    default:
      return std::nullopt;
  }
  return TfliteStaticRange{
      .min = static_cast<float>(qmin - zero_point) * scale,
      .max = static_cast<float>(qmax - zero_point) * scale,
  };
}

absl::StatusOr<ParsedModel> ParseFlatBufferModel(
    absl::string_view raw_bytes, TfliteModelRole role,
    const TfliteModelBuffers& buffers) {
  if (raw_bytes.size() < 8) {
    return absl::InvalidArgumentError(
        "TFLite FlatBuffer truncated (smaller than 8 bytes)");
  }
  uint32_t root_offset = 0;
  std::memcpy(&root_offset, raw_bytes.data(), sizeof(root_offset));
  if (root_offset < sizeof(uint32_t) ||
      root_offset + sizeof(int32_t) > raw_bytes.size()) {
    return absl::InvalidArgumentError(
        "Invalid TFLite FlatBuffer root table offset");
  }
  // Verify every table, vector, and string offset before dereferencing the
  // model. `max_size` admits > 2 GiB sections whose weights live out of band
  // (`Buffer.offset` / `Buffer.size`), as in LiteRT's `VerifyFlatbuffer`.
  flatbuffers::Verifier::Options verifier_options;
  verifier_options.max_size = std::numeric_limits<size_t>::max();
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(raw_bytes.data()), raw_bytes.size(),
      verifier_options);
  if (!tflite::VerifyModelBuffer(verifier)) {
    return absl::InvalidArgumentError("Invalid TFLite FlatBuffer");
  }
  const tflite::Model* model = tflite::GetModel(raw_bytes.data());
  if (model == nullptr || model->subgraphs() == nullptr ||
      model->buffers() == nullptr) {
    return absl::InvalidArgumentError(
        "Invalid TFLite FlatBuffer: missing subgraphs or buffers");
  }
  ParsedModel parsed;
  parsed.raw_bytes = raw_bytes;
  parsed.model = model;
  if (const auto* ext = model->external_buffers()) {
    parsed.external_buffers_by_id.reserve(ext->size());
    for (uint32_t i = 0; i < ext->size(); ++i) {
      if (const auto* eb = ext->Get(i); eb != nullptr) {
        parsed.external_buffers_by_id[eb->id()] = eb;
      }
    }
  }
  // Without `external_buffer_groups`, every `ExternalBuffer` uses group 0 and
  // indexes into this model's own weights section.
  const absl::string_view own_weights = ExternalWeightsForRole(buffers, role);
  const auto* groups = model->external_buffer_groups();
  if (groups == nullptr || groups->empty()) {
    parsed.external_weights_by_group.push_back(own_weights);
  } else {
    parsed.external_weights_by_group.resize(groups->size());
    // Two distinct own-section names would silently alias one weights section.
    std::optional<absl::string_view> own_group_name;
    for (uint32_t i = 0; i < groups->size(); ++i) {
      const tflite::ExternalBufferGroup* group = groups->Get(i);
      if (group == nullptr || group->name() == nullptr ||
          group->name()->empty()) {
        continue;
      }
      const absl::string_view name = ToAbslStringView(group->name());
      const size_t sep = name.rfind(kWeightGroupModelTypeSeparator);
      if (sep == absl::string_view::npos) {
        if (own_group_name.has_value() && *own_group_name != name) {
          return absl::InvalidArgumentError(absl::StrCat(
              "TFLite model has multiple own-section ExternalBufferGroup "
              "names: '",
              *own_group_name, "' and '", name, "'"));
        }
        own_group_name = name;
        parsed.external_weights_by_group[i] = own_weights;
      } else if (std::optional<TfliteModelRole> group_role =
                     RoleFromModelTypeWireString(name.substr(sep + 1));
                 group_role.has_value()) {
        parsed.external_weights_by_group[i] =
            ExternalWeightsForRole(buffers, *group_role);
      }
    }
  }
  return parsed;
}

std::string DescribeOperator(const tflite::Model* model,
                             const tflite::Operator* op) {
  if (op == nullptr || model->operator_codes() == nullptr ||
      op->opcode_index() >= model->operator_codes()->size()) {
    return "UNKNOWN";
  }
  const tflite::OperatorCode* code =
      model->operator_codes()->Get(op->opcode_index());
  if (code == nullptr) {
    return "UNKNOWN";
  }
  tflite::BuiltinOperator builtin = code->builtin_code();
  if (builtin == tflite::BuiltinOperator_ADD &&
      code->deprecated_builtin_code() != 0) {
    builtin =
        static_cast<tflite::BuiltinOperator>(code->deprecated_builtin_code());
  }
  if (builtin == tflite::BuiltinOperator_CUSTOM) {
    return code->custom_code()
               ? absl::StrCat("CUSTOM:", ToAbslStringView(code->custom_code()))
               : "CUSTOM";
  }
  if (builtin == tflite::BuiltinOperator_STABLEHLO_COMPOSITE) {
    if (op->builtin_options_2_type() ==
        tflite::BuiltinOptions2_StableHLOCompositeOptions) {
      if (const auto* opts =
              op->builtin_options_2_as_StableHLOCompositeOptions();
          opts != nullptr && opts->name() != nullptr) {
        return absl::StrCat("STABLEHLO_COMPOSITE:",
                            ToAbslStringView(opts->name()));
      }
    }
    return "STABLEHLO_COMPOSITE";
  }
  const char* enum_name = tflite::EnumNameBuiltinOperator(builtin);
  return enum_name != nullptr ? std::string(enum_name) : "UNKNOWN";
}

// Resolves the sibling `scales` / `zero_points` tensors referenced by a
// `BlockwiseQuantization` or `MultiAxisQuantization` on tensor `t` (whose data
// is already in `view`) into `view.raw_bwq` (when `include_pcq`), and records
// the block metadata on `view`. `effective_block_size` must evenly divide the
// innermost dimension, `scales` must hold one FP32/FP16/BF16 entry per block,
// and `zero_points` (`zp_idx >= 0`, or `-1` for symmetric) must hold one or
// one-per-block entries. `kind_label` prefixes error messages.
absl::Status ResolveSiblingQuantParams(const ParsedModel& parsed,
                                       const tflite::SubGraph* subgraph,
                                       const tflite::Tensor* t,
                                       int32_t scales_idx, int32_t zp_idx,
                                       int effective_block_size,
                                       absl::string_view kind_label,
                                       bool include_pcq,
                                       ResolvedTensorView& view) {
  const absl::string_view tensor_name = ToAbslStringView(t->name());
  if (effective_block_size <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(kind_label, " quantization has non-positive block size ",
                     effective_block_size, " on tensor '", tensor_name, "'"));
  }
  if (view.shape.empty() || view.shape.back() <= 0 ||
      view.shape.back() % effective_block_size != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        kind_label, " quantization block size ", effective_block_size,
        " does not divide innermost dimension of tensor '", tensor_name, "'"));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t total_elems,
                              ComputeElementCount(view.shape));
  const size_t expected_blocks =
      total_elems / static_cast<size_t>(effective_block_size);
  const uint32_t num_tensors = subgraph->tensors()->size();
  if (scales_idx < 0 || static_cast<uint32_t>(scales_idx) >= num_tensors) {
    return absl::InvalidArgumentError(absl::StrCat(
        kind_label, " quantization invalid scales tensor index ", scales_idx,
        " on tensor '", tensor_name, "'"));
  }
  if (zp_idx < -1 ||
      (zp_idx >= 0 && static_cast<uint32_t>(zp_idx) >= num_tensors)) {
    return absl::InvalidArgumentError(absl::StrCat(
        kind_label, " quantization invalid zero_points tensor index ", zp_idx,
        " on tensor '", tensor_name, "'"));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const RawTensorSpan scales_span,
      ResolveTensorDataSpan(
          parsed, subgraph->tensors()->Get(static_cast<uint32_t>(scales_idx))));
  if (!scales_span.has_data || !IsFloatType(scales_span.type)) {
    return absl::InvalidArgumentError(absl::StrCat(
        kind_label,
        " quantization scales tensor must be constant FP32/FP16/BF16 on "
        "tensor '",
        tensor_name, "'"));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_scales,
                              ComputeElementCount(scales_span.shape));
  if (num_scales != expected_blocks) {
    return absl::InvalidArgumentError(absl::StrCat(
        kind_label, " quantization scale count ", num_scales,
        " does not match expected block count ", expected_blocks,
        " on tensor '", tensor_name, "'"));
  }

  // Clamp byte sizes to the exact payload so trailing alignment padding is
  // never hashed or compared.
  RawBlockwiseParams raw;
  raw.block_size = effective_block_size;
  raw.quantized_dimension = 0;
  raw.num_blocks = num_scales;
  raw.scales_type = scales_span.type;
  raw.scales_data = scales_span.data;
  LRT_TENSOR_ASSIGN_OR_RETURN(
      raw.scales_byte_size,
      ExpectedByteSize(scales_span.type, scales_span.shape));

  if (zp_idx >= 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const RawTensorSpan zp_span,
        ResolveTensorDataSpan(
            parsed, subgraph->tensors()->Get(static_cast<uint32_t>(zp_idx))));
    if (!zp_span.has_data || !IsSupportedZeroPointType(zp_span.type)) {
      return absl::InvalidArgumentError(
          absl::StrCat(kind_label,
                       " quantization unsupported zero_points tensor on '",
                       tensor_name, "'"));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_zps,
                                ComputeElementCount(zp_span.shape));
    if (num_zps != 1 && num_zps != num_scales) {
      return absl::InvalidArgumentError(absl::StrCat(
          kind_label, " quantization zero_point count ", num_zps,
          " does not match scale count ", num_scales, " on tensor '",
          tensor_name, "'"));
    }
    raw.has_zero_points = true;
    raw.zp_type = zp_span.type;
    raw.zp_data = zp_span.data;
    LRT_TENSOR_ASSIGN_OR_RETURN(raw.zp_byte_size,
                                ExpectedByteSize(zp_span.type, zp_span.shape));
    raw.num_zps = num_zps;
  }

  view.has_quantization = true;
  view.quantized_dimension = 0;
  view.block_size = effective_block_size;
  view.num_scales = num_scales;
  // Conservative: any `zero_points` tensor counts as non-zero, since scanning
  // sibling payloads is deferred until the quantization is materialized.
  view.has_non_zero_zp = raw.has_zero_points;
  if (include_pcq) {
    view.raw_bwq = raw;
  }
  return absl::OkStatus();
}

// Validates `MultiAxisQuantization.quantized_dimensions` on a rank >= 2
// tensor: axes must be strictly ascending (sibling `scales` are laid out in
// axis order), must cover every non-unit outer axis, and must exclude the
// innermost axis.
absl::Status ValidateMultiAxisQuantizedDimensions(
    const flatbuffers::Vector<int32_t>& quantized_dimensions,
    absl::Span<const int> shape, absl::string_view tensor_name) {
  const int rank = static_cast<int>(shape.size());
  const int last_axis = rank - 1;
  std::vector<bool> axis_quantized(shape.size(), false);
  int prev_axis = -1;
  for (const int32_t axis : quantized_dimensions) {
    if (axis < 0 || axis >= rank) {
      return absl::InvalidArgumentError(
          absl::StrCat("MultiAxisQuantization axis ", axis,
                       " out of range on tensor '", tensor_name, "'"));
    }
    if (axis <= prev_axis) {
      return absl::InvalidArgumentError(absl::StrCat(
          "MultiAxisQuantization quantized_dimensions must be strictly "
          "ascending on tensor '",
          tensor_name, "'"));
    }
    prev_axis = axis;
    axis_quantized[axis] = true;
  }
  if (axis_quantized[last_axis]) {
    return absl::UnimplementedError(
        absl::StrCat("MultiAxisQuantization on innermost axis is not "
                     "supported on '",
                     tensor_name, "'"));
  }
  for (int axis = 0; axis < last_axis; ++axis) {
    if (!axis_quantized[axis] && shape[axis] != 1) {
      return absl::UnimplementedError(absl::StrCat(
          "MultiAxisQuantization must cover all non-unit outer axes on '",
          tensor_name, "'"));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<ResolvedTensorView> ResolveTensorView(
    const ParsedModel& parsed, int subgraph_index, int tensor_index,
    bool include_pcq = true) {
  const tflite::Model* model = parsed.model;
  if (subgraph_index < 0 ||
      static_cast<uint32_t>(subgraph_index) >= model->subgraphs()->size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid TFLite subgraph index: ", subgraph_index));
  }
  const tflite::SubGraph* subgraph =
      model->subgraphs()->Get(static_cast<uint32_t>(subgraph_index));
  if (subgraph == nullptr || subgraph->tensors() == nullptr ||
      tensor_index < 0 ||
      static_cast<uint32_t>(tensor_index) >= subgraph->tensors()->size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid TFLite tensor index: ", tensor_index,
                     " in subgraph ", subgraph_index));
  }
  const tflite::Tensor* t =
      subgraph->tensors()->Get(static_cast<uint32_t>(tensor_index));
  if (t == nullptr) {
    return absl::InvalidArgumentError("Null TFLite tensor entry");
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(RawTensorSpan primary,
                              ResolveTensorDataSpan(parsed, t));
  ResolvedTensorView view;
  view.type = primary.type;
  view.shape = std::move(primary.shape);
  view.data = primary.data;
  view.byte_size = primary.byte_size;
  view.has_data = primary.has_data;

  if (const auto* quant = t->quantization()) {
    if (quant->details_type() ==
        tflite::QuantizationDetails_BlockwiseQuantization) {
      const auto* bq = quant->details_as_BlockwiseQuantization();
      if (bq == nullptr) {
        return absl::InvalidArgumentError(
            absl::StrCat("Missing BlockwiseQuantization details on tensor '",
                         ToAbslStringView(t->name()), "'"));
      }
      int effective_block_size = bq->block_size();
      if (const auto* block_shape = bq->block_shape();
          block_shape != nullptr && !block_shape->empty()) {
        if (block_shape->size() != view.shape.size()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "BlockwiseQuantization block_shape rank ", block_shape->size(),
              " does not match tensor rank ", view.shape.size(), " on '",
              ToAbslStringView(t->name()), "'"));
        }
        for (size_t d = 0; d + 1 < block_shape->size(); ++d) {
          if (block_shape->Get(d) != 1) {
            return absl::UnimplementedError(absl::StrCat(
                "Unsupported non-unit outer BlockwiseQuantization block_shape "
                "dim ",
                block_shape->Get(d), " at axis ", d, " on '",
                ToAbslStringView(t->name()), "'"));
          }
        }
        effective_block_size = block_shape->Get(block_shape->size() - 1);
      }
      LRT_TENSOR_RETURN_IF_ERROR(ResolveSiblingQuantParams(
          parsed, subgraph, t, bq->scales(), bq->zero_points(),
          effective_block_size, "Blockwise", include_pcq, view));
    } else if (quant->details_type() ==
               tflite::QuantizationDetails_MultiAxisQuantization) {
      const auto* ma = quant->details_as_MultiAxisQuantization();
      if (ma == nullptr || ma->quantized_dimensions() == nullptr ||
          ma->quantized_dimensions()->empty()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid MultiAxisQuantization details on tensor '",
                         ToAbslStringView(t->name()), "'"));
      }
      if (view.shape.size() < 2) {
        return absl::InvalidArgumentError(
            absl::StrCat("MultiAxisQuantization requires rank >= 2 on tensor '",
                         ToAbslStringView(t->name()), "'"));
      }
      if (ma->block_size() < 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MultiAxisQuantization has negative block size ", ma->block_size(),
            " on tensor '", ToAbslStringView(t->name()), "'"));
      }
      LRT_TENSOR_RETURN_IF_ERROR(ValidateMultiAxisQuantizedDimensions(
          *ma->quantized_dimensions(), view.shape,
          ToAbslStringView(t->name())));
      const int effective_block_size =
          ma->block_size() > 0 ? ma->block_size() : view.shape.back();
      LRT_TENSOR_RETURN_IF_ERROR(ResolveSiblingQuantParams(
          parsed, subgraph, t, ma->scales(), ma->zero_points(),
          effective_block_size, "MultiAxis", include_pcq, view));
      // Pure channelwise multi-axis (`block_size == 0` or `== inner_dim`) maps
      // directly to per-row `PerChannelAffineQuantization` along flattened
      // outer axis 0 (`[outer_rows, inner_dim]`), while keeping `block_size=0`
      // in metadata so callers distinguish it from sub-row blockwise quant.
      if (effective_block_size == view.shape.back()) {
        view.block_size = 0;
        if (include_pcq && view.raw_bwq.has_value()) {
          view.pcq = std::make_shared<PerChannelAffineQuantization>(
              DecodeFloatSpan(view.raw_bwq->scales_type,
                              view.raw_bwq->scales_data,
                              view.raw_bwq->num_blocks),
              DecodeRawZeroPoints(*view.raw_bwq),
              /*quantized_dimension=*/0);
          view.raw_bwq.reset();
        }
      }
    } else if (quant->scale() != nullptr && !quant->scale()->empty()) {
      const int qdim = quant->quantized_dimension();
      const size_t num_scales = quant->scale()->size();
      if (num_scales > 1) {
        bool valid_scales = qdim >= 0 &&
                            static_cast<size_t>(qdim) < view.shape.size() &&
                            static_cast<size_t>(view.shape[qdim]) == num_scales;
        if (!valid_scales && qdim == 0 && view.shape.size() > 2) {
          // Allow flattened outer-axis per-row scales (e.g. `[E, out, in]`
          // with `E * out` scales).
          LRT_TENSOR_ASSIGN_OR_RETURN(
              const size_t outer_rows,
              ComputeElementCount(absl::MakeConstSpan(view.shape)
                                      .subspan(0, view.shape.size() - 1)));
          valid_scales = (outer_rows == num_scales);
        }
        if (!valid_scales) {
          return absl::InvalidArgumentError(
              absl::StrCat("TFLite per-channel scale count ", num_scales,
                           " does not match quantized_dimension ", qdim,
                           " of tensor '", ToAbslStringView(t->name()), "'"));
        }
      }
      bool has_non_zero_zp = false;
      int64_t first_zp = 0;
      if (quant->zero_point() != nullptr && !quant->zero_point()->empty()) {
        const size_t num_zps = quant->zero_point()->size();
        if (num_zps != 1 && num_zps != num_scales) {
          return absl::InvalidArgumentError(
              absl::StrCat("TFLite zero_point count ", num_zps,
                           " does not match scale count ", num_scales));
        }
        first_zp = quant->zero_point()->Get(0);
        for (const int64_t zp : *quant->zero_point()) {
          if (zp != 0) {
            has_non_zero_zp = true;
            break;
          }
        }
      }
      view.has_quantization = true;
      view.quantized_dimension = qdim;
      view.num_scales = num_scales;
      view.has_non_zero_zp = has_non_zero_zp;
      float min_abs = std::numeric_limits<float>::infinity();
      if (include_pcq) {
        std::vector<float> scales(quant->scale()->begin(),
                                  quant->scale()->end());
        for (const float s : scales) {
          min_abs = std::min(min_abs, std::abs(s));
        }
        ZeroPoints zero_points;
        if (has_non_zero_zp) {
          std::vector<int64_t> zps(quant->zero_point()->begin(),
                                   quant->zero_point()->end());
          zero_points = ZeroPoints::Int(std::move(zps));
        }
        view.pcq = std::make_shared<PerChannelAffineQuantization>(
            std::move(scales), std::move(zero_points), qdim);
      } else {
        for (const float s : *quant->scale()) {
          min_abs = std::min(min_abs, std::abs(s));
        }
      }
      view.min_abs_scale = min_abs;
      if (num_scales == 1) {
        view.static_range =
            ComputeStaticRange(view.type, quant->scale()->Get(0), first_zp);
      }
    }
  }
  return view;
}

bool SameZeroPoints(const ZeroPoints& a, const ZeroPoints& b) {
  if (a.IsSymmetric() && b.IsSymmetric()) {
    return true;
  }
  return a == b;
}

// Narrows a 2-D `view` to rows `[slice.offset, slice.offset + slice.count)`
// without copying: advances `view.data` to the first selected row, shrinks
// `view.byte_size` and `view.shape[0]`, and slices per-channel scales and
// zero-points (one per row) or blockwise scales and zero-points (one per
// block) to match. INT4 / INT2 payloads (and INT4 blockwise zero-points) must
// split on byte boundaries.
absl::Status SliceTensorViewRows(ResolvedTensorView& view,
                                 const TfliteRowSlice& slice,
                                 absl::string_view graph_name) {
  if (view.shape.size() != 2 || view.shape[0] <= 0 || view.shape[1] <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "row_slice on '", graph_name, "' requires a non-empty 2-D tensor"));
  }
  const int total_rows = view.shape[0];
  const int cols = view.shape[1];
  if (slice.offset < 0 || slice.count <= 0 ||
      slice.offset > total_rows - slice.count) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Out-of-range row_slice [", slice.offset, ", ",
        static_cast<int64_t>(slice.offset) + slice.count, ") for '",
        graph_name, "' with ", total_rows, " rows"));
  }
  size_t row_bytes = 0;
  switch (view.type) {
    case Type::kI2:
      if (cols % 4 != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "INT2 row_slice on '", graph_name, "' requires cols % 4 == 0"));
      }
      row_bytes = static_cast<size_t>(cols) / 4;
      break;
    case Type::kI4:
      if (cols % 2 != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "INT4 row_slice on '", graph_name, "' requires cols % 2 == 0"));
      }
      row_bytes = static_cast<size_t>(cols) / 2;
      break;
    case Type::kI8:
    case Type::kU8:
    case Type::kBOOL:
      row_bytes = static_cast<size_t>(cols);
      break;
    case Type::kFP16:
    case Type::kBF16:
      row_bytes = static_cast<size_t>(cols) * 2;
      break;
    case Type::kFP32:
    case Type::kI32:
      row_bytes = static_cast<size_t>(cols) * 4;
      break;
    case Type::kI64:
      row_bytes = static_cast<size_t>(cols) * 8;
      break;
    default:
      return absl::UnimplementedError(
          absl::StrCat("Unsupported type for row_slice on '", graph_name, "'"));
  }
  const size_t byte_offset = static_cast<size_t>(slice.offset) * row_bytes;
  const size_t slice_bytes = static_cast<size_t>(slice.count) * row_bytes;
  if (byte_offset > view.byte_size ||
      slice_bytes > view.byte_size - byte_offset) {
    return absl::InvalidArgumentError(
        absl::StrCat("row_slice exceeds buffer bounds for '", graph_name, "'"));
  }
  view.data += byte_offset;
  view.byte_size = slice_bytes;
  view.shape = {slice.count, cols};

  if (view.pcq != nullptr && view.pcq->scales.size() > 1) {
    if (view.pcq->quantized_dimension != 0 ||
        view.pcq->scales.size() != static_cast<size_t>(total_rows)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Per-channel row_slice on '", graph_name,
          "' requires quantized_dimension == 0 and one scale per row"));
    }
    std::vector<float> sliced_scales(
        view.pcq->scales.begin() + slice.offset,
        view.pcq->scales.begin() + slice.offset + slice.count);
    ZeroPoints sliced_zps;
    if (auto izps = view.pcq->zero_points.Data<int64_t>();
        izps.ok() && !izps->empty()) {
      if (izps->size() == 1) {
        sliced_zps = ZeroPoints::Int({(*izps)[0]});
      } else {
        sliced_zps = ZeroPoints::Int(std::vector<int64_t>(
            izps->begin() + slice.offset,
            izps->begin() + slice.offset + slice.count));
      }
    } else if (auto fzps = view.pcq->zero_points.Data<float>();
               fzps.ok() && !fzps->empty()) {
      if (fzps->size() == 1) {
        sliced_zps = ZeroPoints::Float({(*fzps)[0]});
      } else {
        sliced_zps = ZeroPoints::Float(std::vector<float>(
            fzps->begin() + slice.offset,
            fzps->begin() + slice.offset + slice.count));
      }
    }
    view.pcq = std::make_shared<PerChannelAffineQuantization>(
        std::move(sliced_scales), std::move(sliced_zps),
        /*quantized_dimension=*/0);
    view.num_scales = static_cast<size_t>(slice.count);
  } else if (view.raw_bwq.has_value()) {
    RawBlockwiseParams& bwq = *view.raw_bwq;
    if (bwq.block_size <= 0 || cols % bwq.block_size != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise row_slice on '", graph_name,
          "' requires cols divisible by block_size=", bwq.block_size));
    }
    const size_t blocks_per_row =
        static_cast<size_t>(cols) / static_cast<size_t>(bwq.block_size);
    const size_t block_offset =
        static_cast<size_t>(slice.offset) * blocks_per_row;
    const size_t block_count =
        static_cast<size_t>(slice.count) * blocks_per_row;
    if (block_offset > bwq.num_blocks ||
        block_count > bwq.num_blocks - block_offset) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise row_slice exceeds scale count for '", graph_name, "'"));
    }
    const size_t scale_elem_bytes = bwq.scales_type == Type::kFP32 ? 4 : 2;
    bwq.scales_data += block_offset * scale_elem_bytes;
    bwq.scales_byte_size = block_count * scale_elem_bytes;
    bwq.num_blocks = block_count;
    view.num_scales = block_count;
    if (bwq.has_zero_points && bwq.num_zps > 1) {
      if (bwq.zp_type == Type::kI4) {
        if ((block_offset & 1u) != 0 || (block_count & 1u) != 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "INT4 zero-point blockwise row_slice on '", graph_name,
              "' requires even block offset and count"));
        }
        bwq.zp_data += block_offset / 2;
        bwq.zp_byte_size = block_count / 2;
      } else {
        const size_t zp_elem_bytes =
            (bwq.zp_type == Type::kI8 || bwq.zp_type == Type::kU8)     ? 1
            : (bwq.zp_type == Type::kFP16 || bwq.zp_type == Type::kBF16) ? 2
            : (bwq.zp_type == Type::kI64)                                ? 8
                                                                         : 4;
        bwq.zp_data += block_offset * zp_elem_bytes;
        bwq.zp_byte_size = block_count * zp_elem_bytes;
      }
      bwq.num_zps = block_count;
    }
  }
  return absl::OkStatus();
}

Shape ResolveTargetShape(const ResolvedTensorView& view,
                         const std::optional<Shape>& reshape) {
  if (!reshape.has_value()) {
    return view.shape;
  }
  return *reshape;
}

absl::Status ValidateReshape(absl::Span<const int> src_shape,
                             absl::Span<const int> dst_shape,
                             absl::string_view graph_name) {
  size_t src_elems = 1;
  for (int d : src_shape) {
    if (d <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid reshape source dimension ", d, " for '", graph_name, "'"));
    }
    const size_t dim = static_cast<size_t>(d);
    if (dim > std::numeric_limits<size_t>::max() / src_elems) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Reshape source element count overflow for '", graph_name, "'"));
    }
    src_elems *= dim;
  }
  size_t dst_elems = 1;
  for (int d : dst_shape) {
    if (d <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid reshape target dimension ", d, " for '", graph_name, "'"));
    }
    const size_t dim = static_cast<size_t>(d);
    if (dim > std::numeric_limits<size_t>::max() / dst_elems) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Reshape target element count overflow for '", graph_name, "'"));
    }
    dst_elems *= dim;
  }
  if (src_elems != dst_elems) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Reshape element count mismatch for '", graph_name, "': source has ",
        src_elems, " elements, target has ", dst_elems));
  }
  return absl::OkStatus();
}

}  // namespace

struct TfliteWeightSource::Impl {
  TfliteModelBuffers buffers;
  ParsedModel prefill_decode;
  std::optional<ParsedModel> embedder;
  std::optional<ParsedModel> per_layer_embedder;

  absl::StatusOr<const ParsedModel*> GetModel(TfliteModelRole role) const {
    switch (role) {
      case TfliteModelRole::kPrefillDecode:
        return &prefill_decode;
      case TfliteModelRole::kEmbedder:
        if (!embedder.has_value()) {
          return absl::NotFoundError("TFLite embedder model is not loaded");
        }
        return &*embedder;
      case TfliteModelRole::kPerLayerEmbedder:
        if (!per_layer_embedder.has_value()) {
          return absl::NotFoundError(
              "TFLite per_layer_embedder model is not loaded");
        }
        return &*per_layer_embedder;
    }
    return absl::InvalidArgumentError("Unknown TfliteModelRole");
  }
};

TfliteWeightSource::TfliteWeightSource(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TfliteWeightSource::~TfliteWeightSource() = default;

absl::StatusOr<std::shared_ptr<const TfliteWeightSource>>
TfliteWeightSource::Open(TfliteModelBuffers buffers) {
  if (buffers.prefill_decode.empty()) {
    return absl::InvalidArgumentError(
        "TfliteModelBuffers.prefill_decode must be non-empty");
  }
  auto impl = std::make_unique<Impl>();
  impl->buffers = std::move(buffers);
  LRT_TENSOR_ASSIGN_OR_RETURN(
      impl->prefill_decode, ParseFlatBufferModel(impl->buffers.prefill_decode,
                           TfliteModelRole::kPrefillDecode, impl->buffers));
  if (!impl->buffers.embedder.empty()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(impl->embedder,
                                ParseFlatBufferModel(impl->buffers.embedder,
                                     TfliteModelRole::kEmbedder,
                                     impl->buffers));
  }
  if (!impl->buffers.per_layer_embedder.empty()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        impl->per_layer_embedder,
        ParseFlatBufferModel(impl->buffers.per_layer_embedder,
                             TfliteModelRole::kPerLayerEmbedder,
                             impl->buffers));
  }
  return std::shared_ptr<const TfliteWeightSource>(
      new TfliteWeightSource(std::move(impl)));
}

bool TfliteWeightSource::HasModel(TfliteModelRole role) const {
  switch (role) {
    case TfliteModelRole::kPrefillDecode:
      return true;
    case TfliteModelRole::kEmbedder:
      return impl_->embedder.has_value();
    case TfliteModelRole::kPerLayerEmbedder:
      return impl_->per_layer_embedder.has_value();
  }
  return false;
}

absl::StatusOr<int> TfliteWeightSource::FindSignatureSubgraph(
    TfliteModelRole role, absl::string_view signature_key,
    SignatureLookupMode mode) const {
  const bool allow_fallback = mode == SignatureLookupMode::kAllowFallback;
  LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed, impl_->GetModel(role));
  const tflite::Model* model = parsed->model;
  if (const auto* sigs = model->signature_defs()) {
    for (uint32_t i = 0; i < sigs->size(); ++i) {
      const tflite::SignatureDef* sig = sigs->Get(i);
      if (sig != nullptr && sig->signature_key() != nullptr &&
          ToAbslStringView(sig->signature_key()) == signature_key) {
        const uint32_t idx = sig->subgraph_index();
        if (idx >= model->subgraphs()->size()) {
          return absl::InvalidArgumentError(
              absl::StrCat("Signature '", signature_key,
                           "' references out-of-range ", "subgraph ", idx));
        }
        return static_cast<int>(idx);
      }
    }
    if (allow_fallback) {
      for (uint32_t i = 0; i < sigs->size(); ++i) {
        const tflite::SignatureDef* sig = sigs->Get(i);
        if (sig != nullptr && sig->signature_key() != nullptr &&
            ToAbslStringView(sig->signature_key()) == "serving_default") {
          const uint32_t idx = sig->subgraph_index();
          if (idx < model->subgraphs()->size()) {
            return static_cast<int>(idx);
          }
        }
      }
    }
  }
  if (allow_fallback && !model->subgraphs()->empty()) {
    return 0;
  }
  return absl::NotFoundError(
      absl::StrCat("TFLite signature '", signature_key, "' not found"));
}

absl::StatusOr<TfliteSubgraphInfo> TfliteWeightSource::InspectSubgraph(
    TfliteModelRole role, int subgraph_index) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed, impl_->GetModel(role));
  const tflite::Model* model = parsed->model;
  if (subgraph_index < 0 ||
      static_cast<uint32_t>(subgraph_index) >= model->subgraphs()->size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid TFLite subgraph index: ", subgraph_index));
  }
  const tflite::SubGraph* sg =
      model->subgraphs()->Get(static_cast<uint32_t>(subgraph_index));
  if (sg == nullptr || sg->tensors() == nullptr) {
    return absl::InvalidArgumentError("TFLite subgraph missing tensors table");
  }

  TfliteSubgraphInfo info;
  info.role = role;
  info.subgraph_index = subgraph_index;
  if (sg->name() != nullptr) {
    info.name = sg->name()->str();
  }
  if (sg->inputs() != nullptr) {
    info.input_tensor_indices.assign(sg->inputs()->begin(),
                                     sg->inputs()->end());
  }
  if (sg->outputs() != nullptr) {
    info.output_tensor_indices.assign(sg->outputs()->begin(),
                                      sg->outputs()->end());
  }

  const uint32_t num_tensors = sg->tensors()->size();
  info.tensors.resize(num_tensors);
  for (uint32_t ti = 0; ti < num_tensors; ++ti) {
    const tflite::Tensor* t = sg->tensors()->Get(ti);
    TfliteTensorMeta& meta = info.tensors[ti];
    meta.ref = TfliteTensorRef{
        .role = role,
        .subgraph_index = subgraph_index,
        .tensor_index = static_cast<int>(ti),
    };
    if (t == nullptr) continue;
    if (t->name() != nullptr) {
      meta.name = t->name()->str();
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ResolvedTensorView view,
        ResolveTensorView(*parsed, subgraph_index,
                          static_cast<int>(ti), /*include_pcq=*/false));
    meta.type = view.type;
    meta.shape = std::move(view.shape);
    meta.byte_size = view.byte_size;
    meta.has_data = view.has_data;
    meta.has_quantization = view.has_quantization;
    meta.quantized_dimension = view.quantized_dimension;
    meta.block_size = view.block_size;
    meta.num_scales = view.num_scales;
    meta.min_abs_scale = view.min_abs_scale;
    meta.has_non_zero_zp = view.has_non_zero_zp;
    meta.static_range = view.static_range;
  }

  if (const auto* ops = sg->operators()) {
    for (uint32_t oi = 0; oi < ops->size(); ++oi) {
      const tflite::Operator* op = ops->Get(oi);
      if (op == nullptr || op->inputs() == nullptr) continue;
      const std::string op_name = DescribeOperator(model, op);
      std::vector<int> input_indices(op->inputs()->begin(),
                                     op->inputs()->end());
      std::vector<int> output_indices;
      std::vector<std::string> output_names;
      std::vector<std::vector<int>> output_shapes;
      if (op->outputs() != nullptr) {
        output_indices.assign(op->outputs()->begin(), op->outputs()->end());
        output_names.reserve(op->outputs()->size());
        output_shapes.reserve(op->outputs()->size());
        for (const int32_t out_idx : *op->outputs()) {
          if (out_idx >= 0 && static_cast<uint32_t>(out_idx) < num_tensors) {
            output_names.push_back(info.tensors[out_idx].name);
            output_shapes.push_back(info.tensors[out_idx].shape);
          } else {
            output_names.push_back("");
            output_shapes.push_back({});
          }
        }
      }
      for (uint32_t slot = 0; slot < op->inputs()->size(); ++slot) {
        const int32_t in_idx = op->inputs()->Get(slot);
        if (in_idx < 0 || static_cast<uint32_t>(in_idx) >= num_tensors) {
          continue;
        }
        info.tensors[in_idx].consumers.push_back(TfliteConsumerInfo{
            .op_name = op_name,
            .op_index = static_cast<int>(oi),
            .input_slot = static_cast<int>(slot),
            .input_tensor_indices = input_indices,
            .output_tensor_indices = output_indices,
            .output_names = output_names,
            .output_shapes = output_shapes,
        });
      }
    }
  }
  return info;
}

absl::StatusOr<std::vector<float>> TfliteWeightSource::ReadTensorAsFloatVector(
    TfliteTensorRef ref) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed,
                              impl_->GetModel(ref.role));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const ResolvedTensorView view,
      ResolveTensorView(*parsed, ref.subgraph_index, ref.tensor_index));
  if (!view.has_data) {
    return absl::NotFoundError("TFLite tensor has no constant buffer data");
  }
  size_t elems = 1;
  for (int d : view.shape) elems *= static_cast<size_t>(d);
  std::vector<float> out(elems);
  if (view.type == Type::kFP32) {
    std::memcpy(out.data(), view.data, elems * sizeof(float));
    return out;
  }
  const auto* src = reinterpret_cast<const uint8_t*>(view.data);
  if (view.type == Type::kFP16) {
    for (size_t i = 0; i < elems; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, src + i * sizeof(uint16_t), sizeof(uint16_t));
      out[i] = fp16_ieee_to_fp32_value(bits);
    }
    return out;
  }
  if (view.type == Type::kBF16) {
    for (size_t i = 0; i < elems; ++i) {
      bf16_t b;
      std::memcpy(&b.val, src + i * sizeof(uint16_t), sizeof(uint16_t));
      out[i] = static_cast<float>(b);
    }
    return out;
  }
  if (view.type == Type::kI32) {
    for (size_t i = 0; i < elems; ++i) {
      int32_t v = 0;
      std::memcpy(&v, src + i * sizeof(int32_t), sizeof(int32_t));
      out[i] = static_cast<float>(v);
    }
    return out;
  }
  if (view.type == Type::kI64) {
    for (size_t i = 0; i < elems; ++i) {
      int64_t v = 0;
      std::memcpy(&v, src + i * sizeof(int64_t), sizeof(int64_t));
      out[i] = static_cast<float>(v);
    }
    return out;
  }
  return absl::InvalidArgumentError(
      "ReadTensorAsFloatVector supports FP32/FP16/BF16/INT32/INT64 only");
}

absl::StatusOr<bool> TfliteWeightSource::BuffersHaveIdenticalContent(
    TfliteTensorRef a, TfliteTensorRef b) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed_a,
                              impl_->GetModel(a.role));
  LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed_b,
                              impl_->GetModel(b.role));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const ResolvedTensorView view_a,
      ResolveTensorView(*parsed_a, a.subgraph_index, a.tensor_index));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const ResolvedTensorView view_b,
      ResolveTensorView(*parsed_b, b.subgraph_index, b.tensor_index));
  if (view_a.type != view_b.type || view_a.shape != view_b.shape ||
      view_a.byte_size != view_b.byte_size || !view_a.has_data ||
      !view_b.has_data) {
    return false;
  }
  if ((view_a.pcq == nullptr) != (view_b.pcq == nullptr) ||
      view_a.raw_bwq.has_value() != view_b.raw_bwq.has_value()) {
    return false;
  }
  if (view_a.pcq != nullptr) {
    if (view_a.pcq->quantized_dimension != view_b.pcq->quantized_dimension ||
        view_a.pcq->scales != view_b.pcq->scales ||
        !SameZeroPoints(view_a.pcq->zero_points, view_b.pcq->zero_points)) {
      return false;
    }
  }
  if (view_a.raw_bwq.has_value()) {
    const RawBlockwiseParams& ba = *view_a.raw_bwq;
    const RawBlockwiseParams& bb = *view_b.raw_bwq;
    if (ba.block_size != bb.block_size ||
        ba.quantized_dimension != bb.quantized_dimension ||
        ba.num_blocks != bb.num_blocks) {
      return false;
    }
    if (ba.scales_type == bb.scales_type &&
        ba.scales_byte_size == bb.scales_byte_size) {
      if (ba.scales_byte_size > 0 && std::memcmp(ba.scales_data, bb.scales_data,
                                                 ba.scales_byte_size) != 0) {
        return false;
      }
    } else if (DecodeFloatSpan(ba.scales_type, ba.scales_data, ba.num_blocks) !=
               DecodeFloatSpan(bb.scales_type, bb.scales_data, bb.num_blocks)) {
      return false;
    }
    if (!SameZeroPoints(DecodeRawZeroPoints(ba), DecodeRawZeroPoints(bb))) {
      return false;
    }
  }
  return std::memcmp(view_a.data, view_b.data, view_a.byte_size) == 0;
}

absl::StatusOr<TensorHandle> TfliteWeightSource::LoadTensor(
    absl::string_view graph_name, const TfliteWeightSpec& spec,
    TensorLoadMode mode) const {
  const bool metadata_only = mode == TensorLoadMode::kMetadataOnly;
  const std::string name_str(graph_name);
  if (spec.single.has_value()) {
    if (!spec.multi_table_rows.empty() || !spec.stack_rows.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("TfliteWeightSpec for '", graph_name,
                       "' cannot combine single with multi_table_rows or "
                       "stack_rows"));
    }
    const TfliteTensorRef& ref = *spec.single;
    LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed,
                                impl_->GetModel(ref.role));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ResolvedTensorView view,
        ResolveTensorView(*parsed, ref.subgraph_index, ref.tensor_index));
    if (!view.has_data) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Mapped TFLite tensor for '", graph_name, "' has no constant data"));
    }
    if (spec.row_slice.has_value()) {
      LRT_TENSOR_RETURN_IF_ERROR(
          SliceTensorViewRows(view, *spec.row_slice, graph_name));
    }
    Shape shape = ResolveTargetShape(view, spec.reshape);
    if (spec.reshape.has_value()) {
      LRT_TENSOR_RETURN_IF_ERROR(
          ValidateReshape(view.shape, shape, graph_name));
      if (view.pcq != nullptr && view.pcq->scales.size() > 1) {
        const int qd = view.pcq->quantized_dimension;
        bool valid_pcq =
            qd >= 0 && qd < static_cast<int>(shape.size()) &&
            static_cast<size_t>(shape[qd]) == view.pcq->scales.size();
        if (!valid_pcq && qd == 0 && shape.size() > 2) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              const size_t outer_rows,
              ComputeElementCount(
                  absl::MakeConstSpan(shape).subspan(0, shape.size() - 1)));
          valid_pcq = (outer_rows == view.pcq->scales.size());
        }
        if (!valid_pcq) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Reshape of per-channel quantized tensor '", graph_name,
              "' is incompatible with quantized_dimension=", qd,
              " and scales.size()=", view.pcq->scales.size()));
        }
      }
      if (view.raw_bwq.has_value()) {
        if (shape.empty() || shape.back() <= 0 ||
            shape.back() % view.raw_bwq->block_size != 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Reshape of blockwise quantized tensor '", graph_name,
              "' is incompatible with block_size=", view.raw_bwq->block_size));
        }
      }
    }
    std::shared_ptr<Quantization> quantization;
    std::shared_ptr<const PerChannelAffineQuantization> buffer_pcq;
    std::optional<RawBlockwiseParams> buffer_raw_bwq;
    if (view.raw_bwq.has_value()) {
      quantization = MakeQuantizationFromRawBlockwise(*view.raw_bwq, shape,
                                                      impl_->buffers.keepalive);
      if (auto pcq_or = quantization->As<const PerChannelAffineQuantization>();
          pcq_or.ok()) {
        buffer_pcq =
            std::static_pointer_cast<const PerChannelAffineQuantization>(
                quantization);
      } else {
        buffer_raw_bwq = *view.raw_bwq;
      }
    } else if (view.pcq != nullptr) {
      buffer_pcq = view.pcq;
      quantization = std::move(view.pcq);
    }
    if (metadata_only) {
      return TensorHandle(TensorInit{
          .name = name_str,
          .type = view.type,
          .shape = std::move(shape),
          .quantization = std::move(quantization),
      });
    }
    auto buffer = std::make_shared<TfliteMappedBuffer>(
        view.data, view.byte_size, view.type, shape, std::move(buffer_pcq),
        std::move(buffer_raw_bwq), impl_->buffers.keepalive,
        impl_->buffers.is_file_backed_mmap);
    return TensorHandle(TensorInit{
        .name = name_str,
        .type = view.type,
        .shape = std::move(shape),
        .buffer = std::move(buffer),
        .quantization = std::move(quantization),
    });
  }

  if (!spec.stack_rows.empty()) {
    if (!spec.multi_table_rows.empty() || spec.row_slice.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrCat("TfliteWeightSpec for '", graph_name,
                       "' cannot combine stack_rows with multi_table_rows or "
                       "row_slice"));
    }
    int common_cols = -1;
    std::vector<float> stacked;
    for (const TfliteTensorRef& ref : spec.stack_rows) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed,
                                  impl_->GetModel(ref.role));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const ResolvedTensorView view,
          ResolveTensorView(*parsed, ref.subgraph_index, ref.tensor_index,
                            /*include_pcq=*/false));
      if (!view.has_data || !IsFloatType(view.type)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "stack_rows source for '", graph_name,
            "' must be a constant FP32/FP16/BF16 tensor"));
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(const size_t elems,
                                  ComputeElementCount(view.shape));
      if (elems == 0 ||
          elems > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid stack_rows element count for '", graph_name,
                         "'"));
      }
      const int cols = static_cast<int>(elems);
      if (common_cols < 0) {
        common_cols = cols;
        if (!metadata_only) {
          stacked.reserve(spec.stack_rows.size() * static_cast<size_t>(cols));
        }
      } else if (cols != common_cols) {
        return absl::InvalidArgumentError(absl::StrCat(
            "stack_rows length mismatch for '", graph_name, "': expected ",
            common_cols, ", got ", cols));
      }
      if (!metadata_only) {
        const std::vector<float> decoded =
            DecodeFloatSpan(view.type, view.data, elems);
        stacked.insert(stacked.end(), decoded.begin(), decoded.end());
      }
    }
    Shape base_shape = {static_cast<int>(spec.stack_rows.size()), common_cols};
    Shape shape = spec.reshape.has_value() ? *spec.reshape : base_shape;
    if (spec.reshape.has_value()) {
      LRT_TENSOR_RETURN_IF_ERROR(
          ValidateReshape(base_shape, shape, graph_name));
    }
    if (metadata_only) {
      return TensorHandle(TensorInit{
          .name = name_str,
          .type = Type::kFP32,
          .shape = std::move(shape),
      });
    }
    return TensorHandle(TensorInit{
        .name = name_str,
        .type = Type::kFP32,
        .shape = std::move(shape),
        .buffer = std::move(stacked),
    });
  }

  if (spec.multi_table_rows.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Empty TfliteWeightSpec for '", graph_name, "'"));
  }
  int common_rows = -1;
  int total_cols = 0;
  std::vector<TfliteMultiTableRowBuffer::TableSlice> slices;
  slices.reserve(spec.multi_table_rows.size());
  for (const TfliteTensorRef& ref : spec.multi_table_rows) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed,
                                impl_->GetModel(ref.role));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ResolvedTensorView view,
        ResolveTensorView(*parsed, ref.subgraph_index, ref.tensor_index));
    if (!view.has_data || view.shape.size() != 2 || view.shape[0] <= 0 ||
        view.shape[1] <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Multi-table PLE source for '", graph_name,
                       "' must be a non-empty 2-D constant tensor"));
    }
    if (common_rows < 0) {
      common_rows = view.shape[0];
    } else if (view.shape[0] != common_rows) {
      return absl::InvalidArgumentError(
          absl::StrCat("Multi-table PLE row count mismatch for '", graph_name,
                       "': expected ", common_rows, ", got ", view.shape[0]));
    }
    if (view.pcq != nullptr) {
      if (view.pcq->quantized_dimension != 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("Multi-table PLE source for '", graph_name,
                         "' requires quantized_dimension == 0"));
      }
      for (float& s : view.pcq->scales) {
        s = ClampNonZeroNormalScale(s);
      }
    }
    total_cols += view.shape[1];
    slices.push_back(TfliteMultiTableRowBuffer::TableSlice{
        .data = view.data,
        .byte_size = view.byte_size,
        .type = view.type,
        .rows = view.shape[0],
        .cols = view.shape[1],
        .pcq = std::move(view.pcq),
        .raw_bwq = std::move(view.raw_bwq),
    });
  }
  Shape shape = {common_rows, total_cols};
  if (metadata_only) {
    return TensorHandle(TensorInit{
        .name = name_str,
        .type = Type::kFP32,
        .shape = std::move(shape),
    });
  }
  auto buffer = std::make_shared<TfliteMultiTableRowBuffer>(
      std::move(slices), common_rows, total_cols, impl_->buffers.keepalive,
      impl_->buffers.is_file_backed_mmap);
  return TensorHandle(TensorInit{
      .name = name_str,
      .type = Type::kFP32,
      .shape = std::move(shape),
      .buffer = std::move(buffer),
  });
}

::litert::tensor::examples::LazyTensorMapping
TfliteWeightSource::CreateTensorMapping(
    std::shared_ptr<const TfliteWeightSource> self, TfliteWeightMapping mapping,
    std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data) {
  absl::flat_hash_map<std::string, std::string> identity_mapping;
  identity_mapping.reserve(mapping.graph_to_tflite.size());
  for (const auto& [graph_name, unused_spec] : mapping.graph_to_tflite) {
    identity_mapping.emplace(graph_name, graph_name);
  }
  return ::litert::tensor::examples::LazyTensorMapping(
      identity_mapping,
      [source = std::move(self), mapping = std::move(mapping),
       skip = std::move(skip_weight_data)](
          absl::string_view graph_name) -> absl::StatusOr<TensorHandle> {
        auto it = mapping.graph_to_tflite.find(graph_name);
        if (it == mapping.graph_to_tflite.end()) {
          return absl::NotFoundError(
              absl::StrCat("TFLite weight '", graph_name, "' is not mapped"));
        }
        const TensorLoadMode mode =
            skip != nullptr && *skip && (*skip)(graph_name)
                ? TensorLoadMode::kMetadataOnly
                : TensorLoadMode::kWithData;
        return source->LoadTensor(graph_name, it->second, mode);
      });
}

absl::Status TfliteWeightSource::ReleaseTensorPages(TfliteTensorRef ref) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const ParsedModel* parsed,
                              impl_->GetModel(ref.role));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const ResolvedTensorView view,
      ResolveTensorView(*parsed, ref.subgraph_index, ref.tensor_index,
                        /*include_pcq=*/false));
  AdviseReleaseInteriorPages(view.data, view.byte_size,
                             impl_->buffers.is_file_backed_mmap);
  return absl::OkStatus();
}

uint64_t TfliteWeightSource::MetadataFingerprint() const {
  uint64_t h = 0xcbf29ce484222325ULL;
  auto mix_u64 = [&h](uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= static_cast<uint8_t>(v >> (i * 8));
      h *= 0x100000001b3ULL;
    }
  };
  auto mix_bytes = [&h](const char* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint8_t>(data[i]);
      h *= 0x100000001b3ULL;
    }
  };
  auto mix_str = [&](absl::string_view s) {
    mix_u64(s.size());
    mix_bytes(s.data(), s.size());
  };

  mix_u64(impl_->buffers.prefill_decode.size());
  mix_u64(impl_->buffers.embedder.size());
  mix_u64(impl_->buffers.per_layer_embedder.size());
  mix_u64(impl_->buffers.prefill_decode_weights.size());
  mix_u64(impl_->buffers.embedder_weights.size());
  mix_u64(impl_->buffers.per_layer_embedder_weights.size());

  auto hash_model = [&](TfliteModelRole role, const ParsedModel* parsed) {
    mix_u64(static_cast<uint64_t>(role));
    mix_u64(parsed != nullptr ? 1 : 0);
    if (parsed == nullptr || parsed->model == nullptr) {
      return;
    }
    const tflite::Model* m = parsed->model;
    if (const auto* bufs = m->buffers()) {
      mix_u64(bufs->size());
      for (uint32_t i = 0; i < bufs->size(); ++i) {
        if (const auto* b = bufs->Get(i);
            b != nullptr && (b->offset() != 0 || b->size() != 0)) {
          mix_u64(i);
          mix_u64(b->offset());
          mix_u64(b->size());
        }
      }
    } else {
      mix_u64(0);
    }
    if (const auto* ext = m->external_buffers()) {
      mix_u64(ext->size());
      for (uint32_t i = 0; i < ext->size(); ++i) {
        if (const auto* eb = ext->Get(i)) {
          mix_u64(eb->id());
          mix_u64(eb->group());
          mix_u64(eb->offset());
          mix_u64(eb->length());
        }
      }
    } else {
      mix_u64(0);
    }
    if (const auto* groups = m->external_buffer_groups()) {
      mix_u64(groups->size());
      for (const tflite::ExternalBufferGroup* group : *groups) {
        mix_str(group != nullptr ? ToAbslStringView(group->name())
                                 : absl::string_view());
      }
    } else {
      mix_u64(0);
    }

    std::vector<uint32_t> target_sgs;
    if (const auto* sigs = m->signature_defs()) {
      mix_u64(sigs->size());
      for (uint32_t i = 0; i < sigs->size(); ++i) {
        const auto* sig = sigs->Get(i);
        if (sig != nullptr) {
          mix_u64(sig->subgraph_index());
          mix_str(ToAbslStringView(sig->signature_key()));
          target_sgs.push_back(sig->subgraph_index());
        }
      }
    } else {
      mix_u64(0);
    }
    if (const auto* sgs = m->subgraphs()) {
      mix_u64(sgs->size());
      if (target_sgs.empty() && !sgs->empty()) {
        target_sgs.push_back(0);
      } else {
        std::sort(target_sgs.begin(), target_sgs.end());
        target_sgs.erase(std::unique(target_sgs.begin(), target_sgs.end()),
                         target_sgs.end());
      }
      for (const uint32_t sg_idx : target_sgs) {
        if (sg_idx >= sgs->size()) continue;
        const tflite::SubGraph* sg = sgs->Get(sg_idx);
        if (sg == nullptr) {
          mix_u64(0);
          continue;
        }
        mix_u64(sg_idx);
        mix_u64(sg->tensors() ? sg->tensors()->size() : 0);
        mix_u64(sg->operators() ? sg->operators()->size() : 0);
        if (const auto* tensors = sg->tensors()) {
          for (uint32_t ti = 0; ti < tensors->size(); ++ti) {
            const tflite::Tensor* t = tensors->Get(ti);
            if (t == nullptr) continue;
            mix_str(ToAbslStringView(t->name()));
            mix_u64(static_cast<uint64_t>(t->type()));
            mix_u64(t->buffer());
            mix_u64(t->external_buffer());
            if (const auto* shp = t->shape()) {
              mix_u64(shp->size());
              for (int32_t d : *shp) {
                mix_u64(static_cast<uint64_t>(d));
              }
            }
            if (const auto* q = t->quantization()) {
              mix_u64(static_cast<uint64_t>(q->details_type()));
              if (q->details_type() ==
                  tflite::QuantizationDetails_BlockwiseQuantization) {
                if (const auto* bw = q->details_as_BlockwiseQuantization()) {
                  mix_u64(static_cast<uint64_t>(bw->block_size()));
                  mix_u64(static_cast<uint64_t>(bw->scales()));
                  mix_u64(static_cast<uint64_t>(bw->zero_points()));
                  if (const auto* bs = bw->block_shape()) {
                    mix_u64(bs->size());
                    for (int32_t d : *bs) mix_u64(static_cast<uint64_t>(d));
                  }
                }
              } else if (q->details_type() ==
                         tflite::QuantizationDetails_MultiAxisQuantization) {
                if (const auto* ma = q->details_as_MultiAxisQuantization()) {
                  mix_u64(static_cast<uint64_t>(ma->block_size()));
                  mix_u64(static_cast<uint64_t>(ma->scales()));
                  mix_u64(static_cast<uint64_t>(ma->zero_points()));
                  if (const auto* qdims = ma->quantized_dimensions()) {
                    mix_u64(qdims->size());
                    for (int32_t d : *qdims) mix_u64(static_cast<uint64_t>(d));
                  }
                }
              }
              if (q->scale() != nullptr && !q->scale()->empty()) {
                mix_u64(q->quantized_dimension());
                mix_u64(q->scale()->size());
                const float s0 = q->scale()->Get(0);
                uint32_t s0_bits = 0;
                std::memcpy(&s0_bits, &s0, sizeof(s0_bits));
                mix_u64(s0_bits);
              }
              if (q->zero_point() != nullptr && !q->zero_point()->empty()) {
                mix_u64(q->zero_point()->size());
                mix_u64(static_cast<uint64_t>(q->zero_point()->Get(0)));
              }
            }
          }
        }
        if (const auto* ops = sg->operators()) {
          for (uint32_t oi = 0; oi < ops->size(); ++oi) {
            const tflite::Operator* op = ops->Get(oi);
            if (op == nullptr) continue;
            mix_u64(op->opcode_index());
            mix_str(DescribeOperator(m, op));
            if (const auto* ins = op->inputs()) {
              mix_u64(ins->size());
              for (int32_t idx : *ins) mix_u64(static_cast<uint64_t>(idx));
            } else {
              mix_u64(0);
            }
            if (const auto* outs = op->outputs()) {
              mix_u64(outs->size());
              for (int32_t idx : *outs) mix_u64(static_cast<uint64_t>(idx));
            } else {
              mix_u64(0);
            }
          }
        }
      }
    }
  };

  hash_model(TfliteModelRole::kPrefillDecode, &impl_->prefill_decode);
  hash_model(TfliteModelRole::kEmbedder,
             impl_->embedder.has_value() ? &*impl_->embedder : nullptr);
  hash_model(TfliteModelRole::kPerLayerEmbedder,
             impl_->per_layer_embedder.has_value() ? &*impl_->per_layer_embedder
                                                   : nullptr);
  return h;
}

namespace {

constexpr uint32_t kTfliteMetaCacheMagic = 0x4D544C54u;  // "TLTM"
constexpr uint32_t kTfliteMetaCacheVersion = 3;

uint64_t ComputeFnv1a64(absl::string_view data) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : data) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
void AppendPod(std::string& dst, const T& value) {
  dst.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

void AppendString(std::string& dst, absl::string_view s) {
  const uint32_t len = static_cast<uint32_t>(s.size());
  AppendPod(dst, len);
  dst.append(s.data(), len);
}

void AppendTensorRef(std::string& dst, const TfliteTensorRef& ref) {
  AppendPod<uint32_t>(dst, static_cast<uint32_t>(ref.role));
  AppendPod<int32_t>(dst, static_cast<int32_t>(ref.subgraph_index));
  AppendPod<int32_t>(dst, static_cast<int32_t>(ref.tensor_index));
}

template <typename T>
bool ReadPod(const char*& cur, const char* end, T* out) {
  if (static_cast<size_t>(end - cur) < sizeof(T)) return false;
  std::memcpy(out, cur, sizeof(T));
  cur += sizeof(T);
  return true;
}

bool ReadString(const char*& cur, const char* end, std::string* out) {
  uint32_t len = 0;
  if (!ReadPod(cur, end, &len)) return false;
  if (static_cast<size_t>(end - cur) < len) return false;
  out->assign(cur, len);
  cur += len;
  return true;
}

bool ReadTensorRef(const char*& cur, const char* end, TfliteTensorRef* out) {
  uint32_t role_u32 = 0;
  int32_t sg = 0;
  int32_t ti = 0;
  if (!ReadPod(cur, end, &role_u32) || !ReadPod(cur, end, &sg) ||
      !ReadPod(cur, end, &ti)) {
    return false;
  }
  if (role_u32 > static_cast<uint32_t>(TfliteModelRole::kPerLayerEmbedder)) {
    return false;
  }
  out->role = static_cast<TfliteModelRole>(role_u32);
  out->subgraph_index = sg;
  out->tensor_index = ti;
  return true;
}

}  // namespace

bool TfliteWeightSource::IsValidTensorRef(TfliteTensorRef ref) const {
  if (ref.subgraph_index < 0 || ref.tensor_index < 0) return false;
  absl::StatusOr<const ParsedModel*> parsed = impl_->GetModel(ref.role);
  if (!parsed.ok() || *parsed == nullptr || (*parsed)->model == nullptr) {
    return false;
  }
  const auto* sgs = (*parsed)->model->subgraphs();
  if (sgs == nullptr ||
      static_cast<uint32_t>(ref.subgraph_index) >= sgs->size()) {
    return false;
  }
  const tflite::SubGraph* sg =
      sgs->Get(static_cast<uint32_t>(ref.subgraph_index));
  if (sg == nullptr || sg->tensors() == nullptr) return false;
  return static_cast<uint32_t>(ref.tensor_index) < sg->tensors()->size();
}

std::optional<TfliteMetadataCacheEntry> LoadTfliteMetadataCache(
    absl::string_view cache_path, absl::string_view model_name,
    absl::string_view model_token, const TfliteWeightSource& source) {
  if (cache_path.empty()) return std::nullopt;
  const std::string path_str(cache_path);
  std::ifstream in(path_str, std::ios::binary | std::ios::ate);
  if (!in) return std::nullopt;
  const std::streamoff size_off = in.tellg();
  if (size_off <= static_cast<std::streamoff>(sizeof(uint64_t)) ||
      size_off > static_cast<std::streamoff>(64 * 1024 * 1024)) {
    return std::nullopt;
  }
  const size_t file_size = static_cast<size_t>(size_off);
  in.seekg(0, std::ios::beg);
  std::string bytes(file_size, '\0');
  if (!in.read(bytes.data(), static_cast<std::streamsize>(file_size))) {
    return std::nullopt;
  }

  const size_t payload_size = bytes.size() - sizeof(uint64_t);
  uint64_t stored_checksum = 0;
  std::memcpy(&stored_checksum, bytes.data() + payload_size, sizeof(uint64_t));
  if (stored_checksum !=
      ComputeFnv1a64(absl::string_view(bytes).substr(0, payload_size))) {
    return std::nullopt;
  }

  const char* cur = bytes.data();
  const char* end = bytes.data() + payload_size;
  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t fingerprint = 0;
  std::string file_model_name;
  std::string file_model_token;
  if (!ReadPod(cur, end, &magic) || !ReadPod(cur, end, &version) ||
      !ReadPod(cur, end, &fingerprint) ||
      !ReadString(cur, end, &file_model_name) ||
      !ReadString(cur, end, &file_model_token)) {
    return std::nullopt;
  }
  if (magic != kTfliteMetaCacheMagic || version != kTfliteMetaCacheVersion ||
      fingerprint != source.MetadataFingerprint() ||
      file_model_name != model_name || file_model_token != model_token) {
    return std::nullopt;
  }

  std::string config_blob;
  if (!ReadString(cur, end, &config_blob)) return std::nullopt;

  uint32_t num_entries = 0;
  if (!ReadPod(cur, end, &num_entries)) return std::nullopt;
  // Each serialized entry consumes at least 10 bytes (4-byte name length +
  // 1-byte has_single + 4-byte num_multi + 1-byte has_reshape).
  constexpr size_t kMinEntryBytes = 10;
  if (static_cast<size_t>(num_entries) >
      static_cast<size_t>(end - cur) / kMinEntryBytes) {
    return std::nullopt;
  }
  TfliteWeightMapping mapping;
  mapping.graph_to_tflite.reserve(num_entries);
  for (uint32_t i = 0; i < num_entries; ++i) {
    std::string graph_name;
    uint8_t has_single = 0;
    if (!ReadString(cur, end, &graph_name) || !ReadPod(cur, end, &has_single)) {
      return std::nullopt;
    }
    TfliteWeightSpec spec;
    if (has_single != 0) {
      TfliteTensorRef ref;
      if (!ReadTensorRef(cur, end, &ref) || !source.IsValidTensorRef(ref)) {
        return std::nullopt;
      }
      spec.single = ref;
    }
    uint32_t num_multi = 0;
    if (!ReadPod(cur, end, &num_multi)) return std::nullopt;
    // Each `TfliteTensorRef` consumes 12 bytes (uint32 role + int32 subgraph +
    // int32 tensor).
    constexpr size_t kTensorRefBytes = 12;
    if (static_cast<size_t>(num_multi) >
        static_cast<size_t>(end - cur) / kTensorRefBytes) {
      return std::nullopt;
    }
    spec.multi_table_rows.reserve(num_multi);
    for (uint32_t m = 0; m < num_multi; ++m) {
      TfliteTensorRef ref;
      if (!ReadTensorRef(cur, end, &ref) || !source.IsValidTensorRef(ref)) {
        return std::nullopt;
      }
      spec.multi_table_rows.push_back(ref);
    }
    uint32_t num_stack = 0;
    if (!ReadPod(cur, end, &num_stack)) return std::nullopt;
    if (static_cast<size_t>(num_stack) >
        static_cast<size_t>(end - cur) / kTensorRefBytes) {
      return std::nullopt;
    }
    spec.stack_rows.reserve(num_stack);
    for (uint32_t s = 0; s < num_stack; ++s) {
      TfliteTensorRef ref;
      if (!ReadTensorRef(cur, end, &ref) || !source.IsValidTensorRef(ref)) {
        return std::nullopt;
      }
      spec.stack_rows.push_back(ref);
    }
    uint8_t has_row_slice = 0;
    if (!ReadPod(cur, end, &has_row_slice)) return std::nullopt;
    if (has_row_slice != 0) {
      int32_t offset = 0;
      int32_t count = 0;
      if (!ReadPod(cur, end, &offset) || !ReadPod(cur, end, &count) ||
          offset < 0 || count <= 0) {
        return std::nullopt;
      }
      spec.row_slice = TfliteRowSlice{.offset = offset, .count = count};
    }
    uint8_t has_reshape = 0;
    if (!ReadPod(cur, end, &has_reshape)) return std::nullopt;
    if (has_reshape != 0) {
      uint32_t rank = 0;
      if (!ReadPod(cur, end, &rank) || rank > 8) return std::nullopt;
      Shape reshape;
      reshape.reserve(rank);
      for (uint32_t d = 0; d < rank; ++d) {
        int32_t dim = 0;
        if (!ReadPod(cur, end, &dim)) return std::nullopt;
        reshape.push_back(dim);
      }
      spec.reshape = std::move(reshape);
    }
    if (!mapping.graph_to_tflite
             .try_emplace(std::move(graph_name), std::move(spec))
             .second) {
      return std::nullopt;
    }
  }
  if (cur != end) return std::nullopt;
  return TfliteMetadataCacheEntry{.config_blob = std::move(config_blob),
                                  .mapping = std::move(mapping)};
}

void SaveTfliteMetadataCache(absl::string_view cache_path,
                             absl::string_view model_name,
                             absl::string_view model_token,
                             const TfliteWeightSource& source,
                             absl::string_view config_blob,
                             const TfliteWeightMapping& mapping) {
  if (cache_path.empty()) return;
  std::string payload;
  payload.reserve(256 + config_blob.size() +
                  mapping.graph_to_tflite.size() * 48);
  AppendPod<uint32_t>(payload, kTfliteMetaCacheMagic);
  AppendPod<uint32_t>(payload, kTfliteMetaCacheVersion);
  AppendPod<uint64_t>(payload, source.MetadataFingerprint());
  AppendString(payload, model_name);
  AppendString(payload, model_token);
  AppendString(payload, config_blob);

  std::vector<absl::string_view> keys;
  keys.reserve(mapping.graph_to_tflite.size());
  for (const auto& [name, unused_spec] : mapping.graph_to_tflite) {
    keys.push_back(name);
  }
  std::sort(keys.begin(), keys.end());
  AppendPod<uint32_t>(payload, static_cast<uint32_t>(keys.size()));
  for (const absl::string_view key : keys) {
    const TfliteWeightSpec& spec = mapping.graph_to_tflite.at(key);
    AppendString(payload, key);
    AppendPod<uint8_t>(payload, spec.single.has_value() ? 1 : 0);
    if (spec.single.has_value()) {
      AppendTensorRef(payload, *spec.single);
    }
    AppendPod<uint32_t>(payload,
                        static_cast<uint32_t>(spec.multi_table_rows.size()));
    for (const TfliteTensorRef& ref : spec.multi_table_rows) {
      AppendTensorRef(payload, ref);
    }
    AppendPod<uint32_t>(payload, static_cast<uint32_t>(spec.stack_rows.size()));
    for (const TfliteTensorRef& ref : spec.stack_rows) {
      AppendTensorRef(payload, ref);
    }
    AppendPod<uint8_t>(payload, spec.row_slice.has_value() ? 1 : 0);
    if (spec.row_slice.has_value()) {
      AppendPod<int32_t>(payload, static_cast<int32_t>(spec.row_slice->offset));
      AppendPod<int32_t>(payload, static_cast<int32_t>(spec.row_slice->count));
    }
    AppendPod<uint8_t>(payload, spec.reshape.has_value() ? 1 : 0);
    if (spec.reshape.has_value()) {
      AppendPod<uint32_t>(payload, static_cast<uint32_t>(spec.reshape->size()));
      for (const int dim : *spec.reshape) {
        AppendPod<int32_t>(payload, static_cast<int32_t>(dim));
      }
    }
  }
  AppendPod<uint64_t>(payload, ComputeFnv1a64(payload));

  static std::atomic<uint64_t> tmp_counter{0};
  const uint64_t suffix = tmp_counter.fetch_add(1, std::memory_order_relaxed);
#if defined(_WIN32)
  const uint64_t pid = static_cast<uint64_t>(_getpid());
#elif defined(__linux__) || defined(__APPLE__)
  const uint64_t pid = static_cast<uint64_t>(getpid());
#else
  const uint64_t pid = 0;
#endif
  const std::string path_str(cache_path);
  const std::string tmp_path =
      absl::StrCat(path_str, ".tmp.", pid, ".", suffix);
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  if (!out) return;
  out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  out.flush();
  const bool ok = out.good();
  out.close();
  if (!ok) {
    std::remove(tmp_path.c_str());
    return;
  }
#if defined(_WIN32)
  std::remove(path_str.c_str());
#endif
  if (std::rename(tmp_path.c_str(), path_str.c_str()) != 0) {
    std::remove(tmp_path.c_str());
  }
}

std::optional<uint64_t> TryGetTfliteSourceRowBytes(const Buffer& buffer) {
  if (buffer.IsA(TfliteMultiTableRowBuffer::TypeId())) {
    return static_cast<const TfliteMultiTableRowBuffer&>(buffer)
        .SourceRowBytes();
  }
  if (buffer.IsA(TfliteMappedBuffer::TypeId())) {
    return static_cast<const TfliteMappedBuffer&>(buffer).SourceRowBytes();
  }
  return std::nullopt;
}

}  // namespace litert::tensor::models::common
