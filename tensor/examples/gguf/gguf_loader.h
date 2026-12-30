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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_LOADER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_LOADER_H_

// Loads GGUF tensors into LiteRT Tensor API `TensorHandle`s.
//
// GGUF stores tensor dimensions in GGML column-major order `[ne[0], ne[1],
// ...]`; `GgufLoader` reverses them to Tensor API row-major `Shape`
// (`[ne[n-1], ..., ne[0]]`).
//
// Supported GGUF tensor types (`ggml_type` enum values):
//   * Floating-point: `F32` (0), `F16` (1), `BF16` (30) -> `Type::kFP32`.
//   * 1-D tensors of any type (norms, biases, `ssm_a`) -> `Type::kFP32`.
//   * 2-D tensors in `Q4_0` (2): unpacked into `Type::kI4` with
//     `BlockwiseQuantization` (`block_size = 32`, `quantized_dimension = 0`).
//     Blocks with positive `d` are unpacked bit-exactly; blocks with negative
//     `d` (`quantize_row_q4_0_ref`'s `d = max / -8`, where `q = -8` stores
//     `+8 * |d|`) are dequantized and re-quantized into `[-8, 7]` with positive
//     scale `d_pos = fp16(max(|min|/8, |max|/7))` (scaling the step by `8/7`
//     when `q = -8` is present) so the full dynamic range is preserved without
//     clipping `-(-8)` to `7`.
//   * 2-D tensors in `Q4_1` (3) and `Q4_K` (12, `cols % 256 == 0`): unpacked
//     near-losslessly (without an FP32 re-quantization round-trip, up to FP32
//     `scale` / `float_zero_point` arithmetic rounding) into `Type::kI4` with
//     `BlockwiseQuantization` (`block_size = 32`, `quantized_dimension = 0`)
//     and per-block `float_zero_points`.
//   * 2-D tensors in `Q8_0` (8): unpacked losslessly into `Type::kI8` with
//     `BlockwiseQuantization` (`block_size = 32`, `quantized_dimension = 0`).
//   * 2-D tensors in `Q5_K` (13, `cols % 256 == 0`): unpacked losslessly into
//     `Type::kI8` with `BlockwiseQuantization` (`block_size = 32`,
//     `quantized_dimension = 0`) and exact per-sub-block `float_zero_points`.
//   * 2-D tensors in `Q6_K` (14, `cols % 256 == 0`): unpacked into `Type::kI8`
//     with symmetric `BlockwiseQuantization` (`block_size = 32` by default, or
//     lossless `block_size = 16` when `SetNativeSubblockQuantization(true)` is
//     enabled).
//   * 2-D tensors in other 1-4 bit formats (`Q1_0` (41), `Q2_0` (42),
//     `Q2_K` (10), `Q3_K` (11), `IQ2_XXS` (16), `IQ2_XS` (17), `IQ3_XXS` (18),
//     `IQ1_S` (19), `IQ4_NL` (20), `IQ3_S` (21), `IQ2_S` (22), `IQ4_XS` (23),
//     `IQ1_M` (29), `TQ1_0` (34), `TQ2_0` (35), `MXFP4` (39), `NVFP4` (40)):
//     by default, dequantized row-by-row via
//     `ggml_get_type_traits(type)->to_float` to FP32 and quantized into
//     `Type::kI4` with `BlockwiseQuantization` (`block_size` configured via
//     `SetLowBitBlockSize`, default `32`, `quantized_dimension = 0`). When
//     `SetNativeSubblockQuantization(true)` is enabled, `Q2_K` (`cols % 256 ==
//     0`) unpacks losslessly into `Type::kI2` (`block_size = 16`,
//     `float_zero_points`), `Q3_K` (`cols % 256 == 0`) unpacks losslessly into
//     `Type::kI4` (`block_size = 16`), and `IQ4_NL` / `IQ4_XS` unpack
//     losslessly via the `kvalues_iq4nl` LUT into `Type::kI8` (`block_size =
//     32`).
//   * 2-D tensors in remaining 5-8 bit formats (`Q5_0` (6), `Q5_1` (7),
//     `F8_E4M3` (43)): by default, dequantized row-by-row via
//     `ggml_get_type_traits(type)->to_float` to FP32 and quantized into
//     `Type::kI8` with symmetric `PerChannelAffineQuantization`
//     (`quantized_dimension = 0`). When `SetNativeSubblockQuantization(true)`
//     is enabled, `Q5_0` and `Q5_1` unpack losslessly into `Type::kI8` with
//     `BlockwiseQuantization` (`block_size = 32`, plus `float_zero_points` for
//     `Q5_1`).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/examples/gguf/gguf_parser.h"
#include "tensor/tensor.h"

namespace litert::tensor {

enum GgmlType : uint32_t {
  kGgmlTypeF32 = 0,
  kGgmlTypeF16 = 1,
  kGgmlTypeQ4_0 = 2,
  kGgmlTypeQ4_1 = 3,
  kGgmlTypeQ5_0 = 6,
  kGgmlTypeQ5_1 = 7,
  kGgmlTypeQ8_0 = 8,
  kGgmlTypeQ2_K = 10,
  kGgmlTypeQ3_K = 11,
  kGgmlTypeQ4_K = 12,
  kGgmlTypeQ5_K = 13,
  kGgmlTypeQ6_K = 14,
  kGgmlTypeIQ2_XXS = 16,
  kGgmlTypeIQ2_XS = 17,
  kGgmlTypeIQ3_XXS = 18,
  kGgmlTypeIQ1_S = 19,
  kGgmlTypeIQ4_NL = 20,
  kGgmlTypeIQ3_S = 21,
  kGgmlTypeIQ2_S = 22,
  kGgmlTypeIQ4_XS = 23,
  kGgmlTypeIQ1_M = 29,
  kGgmlTypeBF16 = 30,
  kGgmlTypeTQ1_0 = 34,
  kGgmlTypeTQ2_0 = 35,
  kGgmlTypeMXFP4 = 39,
  kGgmlTypeNVFP4 = 40,
  kGgmlTypeQ1_0 = 41,
  kGgmlTypeQ2_0 = 42,
  kGgmlTypeF8_E4M3 = 43,
};

absl::string_view GgmlTypeName(uint32_t type);

class GgufLoader;

// Zero-copy, on-demand row dequantizer for a 2-D GGUF tensor backed by the
// mmap'd `GgufLoader`. Avoids eagerly transcoding multi-GB host-only embedding
// tables (such as Gemma 4's `per_layer_token_embd.weight`) at startup.
class GgufRowReader {
 public:
  GgufRowReader() = default;
  // Copies are cheap: they share the `GgufLoader` that keeps the mmap alive.
  GgufRowReader(const GgufRowReader&) = default;
  GgufRowReader& operator=(const GgufRowReader&) = default;
  GgufRowReader(GgufRowReader&&) = default;
  GgufRowReader& operator=(GgufRowReader&&) = default;

  bool valid() const { return owner_ != nullptr && data_ != nullptr; }
  int rows() const { return rows_; }
  int cols() const { return cols_; }
  uint32_t ggml_type() const { return ggml_type_; }
  size_t row_bytes() const { return row_bytes_; }

  // Dequantizes row `row` into `dst` (which must have size `cols()`).
  absl::Status ReadRow(int row, absl::Span<float> dst) const;

  // Advises the OS kernel that the mmap pages backing this tensor can be
  // evicted from resident memory (`MADV_DONTNEED`) while keeping the mapping
  // valid for subsequent reads.
  void AdviseDontNeed() const;

 private:
  friend class GgufLoader;
  GgufRowReader(std::shared_ptr<const GgufLoader> owner,
                std::string tensor_name, uint32_t ggml_type, int rows, int cols,
                size_t row_bytes, const uint8_t* data)
      : owner_(std::move(owner)),
        tensor_name_(std::move(tensor_name)),
        ggml_type_(ggml_type),
        rows_(rows),
        cols_(cols),
        row_bytes_(row_bytes),
        data_(data) {}

  std::shared_ptr<const GgufLoader> owner_;
  std::string tensor_name_;
  uint32_t ggml_type_ = 0;
  int rows_ = 0;
  int cols_ = 0;
  size_t row_bytes_ = 0;
  const uint8_t* data_ = nullptr;
};

// Returns the raw encoded byte count per 2-D row for an unmaterialized lazy
// GGUF matrix buffer (including block headers/scales), or `std::nullopt` for
// materialized or non-GGUF buffers.
std::optional<uint64_t> TryGetGgufSourceRowBytes(const Buffer& buffer);

// TODO(b/498762109): Unify `GgufLoader` with
// `::litert::agent::GgufWeightLoader`
// (`third_party/odml/litert/agent/runner/gguf_weight_loader.h`) so GGUF
// weights are loaded as-is and transformed via declarative ExecutionPlan
// transforms.
class GgufLoader {
 public:
  static absl::StatusOr<std::unique_ptr<GgufLoader>> Load(
      absl::string_view file_path);

  // Opens an on-demand row reader for a 2-D tensor `name` without materializing
  // or transcoding the full matrix into heap memory.
  static absl::StatusOr<GgufRowReader> CreateRowReader(
      std::shared_ptr<const GgufLoader> loader, absl::string_view name);

  const std::vector<std::string>& GetTensorNames() const {
    return tensor_names_;
  }
  size_t GetShardCount() const { return parsers_.size(); }
  const GgufParser& parser() const { return *parser_; }
  std::shared_ptr<const GgufParser> shared_parser() const { return parser_; }

  // Advises the OS kernel that the mmap pages backing `name` will be read in
  // random order (`MADV_RANDOM`), avoiding sequential readahead on large
  // host-only tables (e.g. `per_layer_token_embd.weight`).
  void AdviseRandom(absl::string_view name) const;

  // Advises the OS kernel that the mmap pages exclusively backing `name` are no
  // longer needed in resident memory (`MADV_DONTNEED`).
  void AdviseDontNeed(absl::string_view name) const;

  // Returns the backing shard file path for `name`, or empty if not found.
  std::string GetShardPathForTensor(absl::string_view name) const;

  // When enabled, 2-D blockwise-quantized matrices (`Q4_0`, `Q4_1`, `Q4_K`,
  // `Q5_K`, `Q6_K`, `Q8_0`, and 2-4 bit K/I-quants) are returned with a lazy
  // mmap-backed `Buffer` and lazy `BlockwiseQuantization` that defer unpacking
  // until locked or directly unpacked into a fused weight buffer.
  void SetLazyQuantizedMatrices(bool enabled) {
    lazy_quantized_matrices_ = enabled;
  }
  bool lazy_quantized_matrices() const { return lazy_quantized_matrices_; }

  // When enabled, 2-D `Q2_K`, `Q3_K`, `Q5_0`, `Q5_1`, `Q6_K`, `IQ4_NL`, and
  // `IQ4_XS` matrices unpack losslessly into native blockwise / sub-block / LUT
  // representations (`Q2_K` -> `kI2` with `block_size = 16` and
  // `float_zero_points`; `Q3_K` -> `kI4` with `block_size = 16`; `Q5_0` /
  // `Q5_1` -> `kI8` with `block_size = 32`; `Q6_K` -> `kI8` with
  // `block_size = 16`; `IQ4_NL` / `IQ4_XS` -> `kI8` with `block_size = 32`) for
  // backends that support `Type::kI2`, blockwise `kI8`, and `block_size = 16`
  // (such as YNNPACK and ML Drift). Native unpackers preserve FP32-normal
  // scales (`>= FLT_MIN`, unclipped above FP16 max) and mark
  // `SetPreSanitized(true)` to skip FP16-range clamping; do not enable on
  // XNNPACK, which requires FP16/BF16-normal symmetric bounds. Disabled by
  // default so XNNPACK continues receiving `kI4`/`kI8` with `block_size = 32`
  // or per-channel `kI8`.
  void SetNativeSubblockQuantization(bool enabled) {
    native_subblock_quantization_ = enabled;
  }
  bool native_subblock_quantization() const {
    return native_subblock_quantization_;
  }

  // Controls whether stacked MoE expert matrices (`*_exps.weight`) also use
  // native sub-block unpacking when `native_subblock_quantization` is enabled
  // (default `true`). Backends whose fused MoE shader only supports
  // `{32, 64, 128, 256}` `kI4` and `block_size = 32` `kI8` without FP32
  // scale/zero-point promotion (such as ML Drift) set this to `false`, keeping
  // dense projections lossless while excluding stacked experts from unclamped
  // native unpacking (`Q2_K`/`Q3_K`/`IQ4_NL`/`IQ4_XS` -> `block_size = 32`
  // `kI4`, `Q6_K` -> `block_size = 32` `kI8`, `Q5_0`/`Q5_1` -> per-channel
  // `kI8`).
  void SetNativeSubblockStackedExperts(bool enabled) {
    native_subblock_stacked_experts_ = enabled;
  }
  bool native_subblock_stacked_experts() const {
    return native_subblock_stacked_experts_;
  }

  // Configures the block size (`32`, `64`, `128`, or `256`) used when
  // transcoding 2-4 bit K/I-quant matrices (`IQ4_XS`, `Q3_K`, `IQ3_*`, `Q2_K`,
  // `IQ2_*`) into compact symmetric `Type::kI4` when
  // `native_subblock_quantization` is disabled (default `32`, or overridden by
  // `LRT_GGUF_LOW_BIT_BLOCK_SIZE`). Using `64` preserves `IQ4_XS`'s 4.25 bpw
  // memory footprint; `128` drops it to 4.125 bpw and `256` to 4.0625 bpw.
  // Falls back to `32` if `cols % block_size != 0`.
  void SetLowBitBlockSize(int block_size) {
    if (block_size == 32 || block_size == 64 || block_size == 128 ||
        block_size == 256) {
      low_bit_block_size_ = block_size;
    }
  }
  int low_bit_block_size() const { return low_bit_block_size_; }

  // Opt-in compaction of stacked MoE expert matrices (`*_exps.weight`) stored
  // as 4-bit `Q4_0` / `Q4_1` / `Q4_K`: when set to `64`, `128`, or `256`, those
  // tensors are re-quantized to symmetric `Type::kI4` with
  // `BlockwiseQuantization(block_size)` (4.25 / 4.125 / 4.0625 bpw) instead of
  // the lossless block-32 affine unpack (up to 5.0 bpw with float zero points).
  // Dense (non-expert) tensors are unaffected. `0` (default) disables it; also
  // set by `LRT_GGUF_COMPACT_Q4_EXPERTS_BLOCK_SIZE`.
  void SetCompactQ4ExpertsBlockSize(int block_size) {
    if (block_size == 0 || block_size == 64 || block_size == 128 ||
        block_size == 256) {
      compact_q4_experts_block_size_ = block_size;
    }
  }
  int compact_q4_experts_block_size() const {
    return compact_q4_experts_block_size_;
  }
  // Optional override of `compact_q4_experts_block_size` specifically for
  // stacked MoE `down` expert matrices (`*ffn_down_exps.weight` /
  // `*ffn_down_exps`).
  // `0` (default) inherits `compact_q4_experts_block_size`; `32` preserves
  // lossless block-32 unpacking; `64`, `128`, or `256` compacts to that block
  // size. Also set by `LRT_GGUF_COMPACT_Q4_DOWN_EXPERTS_BLOCK_SIZE`.
  void SetCompactQ4DownExpertsBlockSize(int block_size) {
    if (block_size == 0 || block_size == 32 || block_size == 64 ||
        block_size == 128 || block_size == 256) {
      compact_q4_down_experts_block_size_ = block_size;
    }
  }
  int compact_q4_down_experts_block_size() const {
    return compact_q4_down_experts_block_size_;
  }

  // Loads `name` from the GGUF file as a `TensorHandle`.
  absl::StatusOr<TensorHandle> LoadTensor(absl::string_view name) const;

  // Returns a bufferless `TensorHandle` carrying the exact `Type`, `Shape`, and
  // quantization structure that `LoadTensor(name)` would produce, without
  // reading or unpacking any weight payload bytes. Used on warm cache hits when
  // the backend already holds the packed weights on disk.
  absl::StatusOr<TensorHandle> LoadTensorMetadataOnly(
      absl::string_view name) const;

  // Dequantizes `name` from the GGUF file into a `Type::kFP32` `TensorHandle`
  // regardless of its stored quantization format.
  absl::StatusOr<TensorHandle> LoadTensorAsFp32(absl::string_view name) const;

 private:
  GgufLoader() : parser_(std::make_shared<GgufParser>()) {}

  absl::StatusOr<std::shared_ptr<const GgufParser>> ParserForTensor(
      absl::string_view name) const;

  // Returns the compact block size for `name` when
  // `compact_q4_experts_block_size_` applies to it (stacked expert matrix in a
  // compactable 4-bit format with compatible columns), or `0` otherwise.
  int CompactQ4ExpertsBlockSizeFor(absl::string_view name, uint32_t ggml_type,
                                   const Shape& shape) const;

  // Primary metadata shard (shard 0 for split GGUF sets).
  std::shared_ptr<GgufParser> parser_;
  // All loaded shards (`parsers_[0] == parser_`).
  std::vector<std::shared_ptr<GgufParser>> parsers_;
  absl::flat_hash_map<std::string, size_t> tensor_to_shard_;
  std::vector<std::string> tensor_names_;
  bool lazy_quantized_matrices_ = false;
  bool native_subblock_quantization_ = false;
  bool native_subblock_stacked_experts_ = true;
  int low_bit_block_size_ = 32;
  int compact_q4_experts_block_size_ = 0;
  int compact_q4_down_experts_block_size_ = 0;
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_LOADER_H_
