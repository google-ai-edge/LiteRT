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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_HOOKS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_HOOKS_H_

// Model-agnostic `TensorMappingHooks` and load-time weight quantization for
// text decoders built on the Tensor API.
//
// A model directory (`models/<name>/`) composes these with its own tensor-name
// predicates: which norms are zero-centered, which weights are depthwise conv
// filters, which 2-D weights are `FullyConnected` projections. The hooks
// themselves know nothing about any checkpoint layout.

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common {

// Selects tensors by their graph (`model_name`) name.
using NamePredicate = std::function<bool(absl::string_view)>;

// Type conversion. Released checkpoints store most tensors as BF16; the graphs
// run in FP32. Converts BF16 tensors on load and leaves the others untouched.
// Register it before hooks that expect FP32.
class BF16ToFp32Hooks : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;
};

// Zero-centered norms. Some model families store RMSNorm scales as `w` and
// scale by `1 + w` (Gemma, Qwen3.5); the Tensor API `RmsNorm` scales by `w`.
// Adds `offset` once at load time to the FP32 tensors selected by
// `is_zero_centered_norm`. Register it after `BF16ToFp32Hooks`.
class NormOffsetHooks : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  explicit NormOffsetHooks(NamePredicate is_zero_centered_norm,
                           float offset = 1.0f)
      : is_zero_centered_norm_(std::move(is_zero_centered_norm)),
        offset_(offset) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;

 private:
  NamePredicate is_zero_centered_norm_;
  float offset_;
};

// Depthwise causal conv layout. PyTorch stores a depthwise `Conv1d` filter as
// `[channels, 1, kernel]`; the graphs consume it as a `DepthwiseConv2D` filter
// `[1, 1, kernel, channels]` applied along the sequence axis. Transposes the
// FP32 tensors selected by `is_conv1d` once at load time.
class Conv1dLayoutHooks
    : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  explicit Conv1dLayoutHooks(NamePredicate is_conv1d)
      : is_conv1d_(std::move(is_conv1d)) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;

 private:
  NamePredicate is_conv1d_;
};

// Quantized checkpoints. Per-channel / per-block scales must be finite,
// positive and normalized for the backends (XNNPACK rejects the value
// otherwise). Some checkpoints quantize dead output channels and store a
// denormal scale for them; this hook raises such scales to the smallest
// positive normal (FP32 for per-channel, FP16 for blockwise), which keeps the
// dequantized rows at ~0. Finite normal scales are untouched.
class QuantizedScaleHooks
    : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;
};

// Load-time weight quantization schemes for 2-D `FullyConnected` weights of a
// floating-point (BF16/FP32) checkpoint.
enum class WeightQuantization {
  // Keep checkpoint precision (BF16 -> FP32, or pre-quantized tensors as-is).
  kNone = 0,
  // LiteRT-LM `dynamic_wi8_afp32` recipe: per-channel symmetric INT8
  // (`scale = max|row| / 127`, round half to even, `Type::kI8` with
  // `PerChannelAffineQuantization` on axis 0).
  kInt8Channel = 1,
  // Block-32 symmetric INT4 recipe (positive-scale Q4_0 / LiteRT-LM
  // `QuantizeToBlockwiseI4`): `scale = fp16(max(|min| / 8, |max| / 7))`,
  // `q = clamp(round(v / d), -8, 7)` packed into `int4_t`, `Type::kI4` with
  // `BlockwiseQuantization` of `block_size = 32` on axis 0. Unlike upstream
  // `ggml`'s `quantize_row_q4_0_ref`, which uses a signed scale `d = max / -8`
  // when the largest magnitude in the block is positive, this always stores a
  // positive normal FP16 scale as required by XNNPACK and ML Drift.
  kQ4_0 = 2,
  // Per-channel symmetric INT4 (`xnn_datatype_qcint4`): `Type::kI4` with
  // `PerChannelAffineQuantization` on axis 0 (`[-8, 7]`, refined via 3-step
  // alternating least-squares scale optimization). Unlocks KleidiAI ARM SME2,
  // ARM I8MM, and x86 AVX512-AMX while saving blockwise scale bandwidth.
  kInt4Channel = 3,
  // `.litertlm`-style mixed 2-bit / 4-bit / 8-bit quantization recipe:
  //   * `Type::kI2` (block-32 affine on ML Drift/YNNPACK, per-channel on
  //     XNNPACK) on large FFN & MoE `gate_proj` / `up_proj` matrices
  //     (`rows * cols >= 1536 * 12288`, keeping `down_proj` in INT4);
  //   * `Type::kI8` per-channel on Per-Layer Input (`per_layer_*`) and narrow
  //     projections (`cols < 256`);
  //   * `Type::kI4` per-channel on attention (`q/k/v/o`), `down_proj`, regular
  //     FFN projections, and tied `lm_head` (block-32 `INT2` on ML Drift/
  //     YNNPACK for 262K+ vocabularies).
  kMixedQ2Q4Channel = 4,
  // `.litertlm`-matched per-channel INT2 recipe (see `gemma-4-E2B/E4B-it`):
  //   * `Type::kI2` per-channel (`QuantizeTensorToInt2Channel`) on double-wide
  //     MLP `gate`/`up` tensors (`!is_down_proj && rows >= 12288`, keeping
  //     `down_proj` in INT4 because load-time RTN from Q4_0 to per-channel
  //     INT2 without QAT breaks accuracy) and tied 262K+ `lm_head`;
  //   * `Type::kI8` per-channel on `per_layer_*` and narrow (`cols < 256`);
  //   * `Type::kI4` per-channel on attention (`q/k/v/o`), `down_proj`, and
  //     remaining MLPs.
  kMixedQ2ChannelQ4 = 5,
};

inline constexpr int kQ4_0BlockSize = 32;

absl::string_view WeightQuantizationName(WeightQuantization scheme);

// Returns true when re-quantizing an already-quantized tensor of `source_type`
// (and optional `source_quantization`) into `target_scheme` via load-time RTN
// is lossy or changes quantization granularity or symmetry (for example,
// kI8 -> kQ4_0/kInt4Channel/kMixedQ2*, blockwise or asymmetric kI8 ->
// kInt8Channel, kI4 -> kInt4Channel/kMixedQ2*, or non-Q4_0/asymmetric kI4 ->
// kQ4_0). When `source_quantization` is null, only `source_type` is checked.
bool IsLossyRequantization(Type source_type, WeightQuantization target_scheme,
                           const Quantization* source_quantization = nullptr);

// Returns true when `LinearWeightQuantizationHooks` configured with `scheme`
// will re-quantize an already-quantized linear weight of `source_type` and
// `shape` (checking scheme/type compatibility, rank 2 or 3, and column
// alignment).
bool WillRequantizeLinearWeight(Type source_type, const Shape& shape,
                                WeightQuantization scheme);

// Emits an ABSL_LOG(WARNING) (never stdout) when `IsLossyRequantization` is
// true. `LinearWeightQuantizationHooks` deduplicates warnings per
// `(source_type, target_scheme)` pair per hook instance; single-call paths such
// as `PrepareEmbeddingTable` call this directly.
void WarnIfLossyRequantization(
    Type source_type, WeightQuantization target_scheme,
    absl::string_view context,
    const Quantization* source_quantization = nullptr);

// Per-row symmetric INT8 round-to-nearest quantization of a [rows, cols] FP32
// or BF16 `TensorHandle` (`Type::kI8`, `PerChannelAffineQuantization` on
// dimension 0).
absl::StatusOr<TensorHandle> QuantizeTensorToInt8Channel(
    absl::string_view name, const TensorHandle& weight);

// Per-row symmetric INT4 quantization of a [rows, cols] `TensorHandle`
// (`Type::kI4`, `PerChannelAffineQuantization` on dimension 0, `[-8, 7]` with
// alternating least-squares row scale refinement).
absl::StatusOr<TensorHandle> QuantizeTensorToInt4Channel(
    absl::string_view name, const TensorHandle& weight);

// Per-row 2-bit quantization of a [rows, cols] `TensorHandle` (`Type::kI2`,
// `PerChannelAffineQuantization` on dimension 0; uses mid-riser `-0.5f`
// channelwise zero-point on `qd8_f32_qc2w` targets and `0.0f` on ARM SME2).
absl::StatusOr<TensorHandle> QuantizeTensorToInt2Channel(
    absl::string_view name, const TensorHandle& weight);

// Block-32 affine INT2 quantization of a [rows, cols] `TensorHandle`
// (`Type::kI2`, `BlockwiseQuantization` with `block_size = 32` on dimension 0,
// FP16-rounded positive normal scales and per-block `float_zero_points`).
absl::StatusOr<TensorHandle> QuantizeTensorToInt2Block32(
    absl::string_view name, const TensorHandle& weight);

// Block-32 symmetric INT4 (`Q4_0`) quantization of a [rows, cols] FP32 or BF16
// `TensorHandle` (`Type::kI4`, `BlockwiseQuantization` with `block_size = 32`
// on dimension 0, FP16-rounded positive normal scales).
absl::StatusOr<TensorHandle> QuantizeTensorToQ4_0(absl::string_view name,
                                                  const TensorHandle& weight);

// Quantizes unquantized (BF16 or FP32) 2-D weights selected by
// `is_linear_weight` at load time according to `scheme`. Register it before
// `BF16ToFp32Hooks` so BF16 weights are quantized directly from the mmap'ed
// BF16 buffer without an intermediate FP32 allocation.
class LinearWeightQuantizationHooks
    : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  LinearWeightQuantizationHooks(WeightQuantization scheme,
                                NamePredicate is_linear_weight,
                                bool use_blockwise_int2 = false)
      : scheme_(scheme),
        is_linear_weight_(std::move(is_linear_weight)),
        use_blockwise_int2_(use_blockwise_int2) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;

 private:
  WeightQuantization scheme_;
  NamePredicate is_linear_weight_;
  bool use_blockwise_int2_ = false;
  std::atomic<uint64_t> warned_lossy_transitions_{0};
};

// Identity name mapping (checkpoint name -> graph name) over the names among
// `checkpoint_names` that satisfy `keep`, for `LazyTensorMapping`.
absl::flat_hash_map<std::string, std::string> IdentityNameMapping(
    absl::Span<const std::string> checkpoint_names, const NamePredicate& keep);

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_HOOKS_H_
