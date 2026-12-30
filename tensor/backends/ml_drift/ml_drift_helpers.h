/* Copyright 2025 Google LLC.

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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_HELPERS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_HELPERS_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

// Compile-time decision for dynamic INT8 activations on a quantized FC.
// Reports the first failed check, not the final GPU kernel or its performance.
struct MlDriftFcActivationDecision {
  enum class Reason {
    kSelected,
    kDisabled,
    kMissingWeightSums,
    kMultipleScaleBlocks,
    kMissingAdditiveZeroPoint,
    kBelowMinTokens,
    kPreferDirectFc,
    kUnsupportedInt8Convolution,
  };

  Reason reason;
  Type weight_type;
  ml_drift::BHWC input_shape;
  ml_drift::OHWI weight_shape;
  // Zero if an earlier check rejected the path before evaluating the threshold.
  int min_tokens;
  // Identifies the graph operation even when shapes and weights are shared.
  // Only meaningful in the originating process, not a persistent cache key.
  uint64_t operation_id = 0;
};

// These are counts of lowering decisions, not GPU dispatches. Use only fixed
// identifiers (never tensor names or other model data).
// TODO(b/600104863): Replace ad-hoc string keys with a scalable op-level
// reporting mechanism (for example, op names derived from the Mixin op
// template).
struct MlDriftSdpaStats {
  absl::flat_hash_map<std::string, size_t> counts;
  void Record(absl::string_view key) { ++counts[std::string(key)]; }
};

struct MlDriftBuildContext {
  // The GpuModelBuilder to append the operations.Provided by the conversion API
  // caller.
  ml_drift::GpuModelBuilder* gpu_model_builder = nullptr;
  ml_drift::DataType default_float_type = ml_drift::DataType::kUnknown;

  // Tensor to MlDrift tensor handle map.
  absl::flat_hash_map<graph::Tensor, ml_drift::GpuModelBuilder::TensorHandle>
      graph_tensor_to_handle;

  // Monotonic emission order (1-based; 0 = unproduced input or constant) for
  // produced ML Drift values, used by commutative elementwise lowering to place
  // the later-emitted produced operand at input 0 for `LinkNodes` fusion.
  absl::flat_hash_map<ml_drift::GpuModelBuilder::ValueId, size_t>
      producer_order;
  size_t next_producer_order = 1;

  // Handles of constant tensors uploaded in their own layout ([B]HWC) because
  // their handle in `graph_tensor_to_handle` has the layout of another
  // consumer, e.g. the packed weights of a fully connected op. See
  // `GetConstantTensorHandleInTensorLayout`.
  absl::flat_hash_map<graph::Tensor, ml_drift::GpuModelBuilder::TensorHandle>
      constant_handles_in_tensor_layout;

  // Shared cache for weights to avoid duplicate compilation and enable sharing.
  absl::flat_hash_map<std::string, ml_drift::GpuModelBuilder::TensorHandle>
      weight_name_to_handle;

  // Set of weight names that are compiled as external placeholder tensors
  // (not constant).
  absl::flat_hash_set<std::string> external_weight_names;

  // Optional cache of packed constant weight descriptors keyed by weight name,
  // populated during `Prepare()` and shared across signatures (e.g. prefill and
  // decode) to skip redundant CPU weight unpacking and rearrangement.
  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor>*
      shared_weight_descriptors = nullptr;

  // Optional callback invoked by custom ops (such as `SparseMoeGatedMlp`) to
  // register a new shared constant weight descriptor: streams it to an active
  // persistent weight cache (`on_pack_move`) or uploads it immediately to GPU
  // (`UploadAndCachePackedWeight`), dropping host bytes right away, inserting
  // `{name, handle}` into `weight_name_to_handle` when `name` is non-empty,
  // and returning a dataless `TensorHandle`.
  absl::AnyInvocable<absl::StatusOr<ml_drift::GpuModelBuilder::TensorHandle>(
      const std::string&, ml_drift::TensorDescriptor)>
      upload_or_store_shared_weight;

  // True when the weights packed into `shared_weight_descriptors` by this
  // compilation are also persisted for later runs (a persistent weight cache
  // being built), so that packing costs are paid once.
  bool persists_shared_weights = false;

  // True when the GpuModelBuilder may run large quantized FullyConnected /
  // convolutions with dynamically INT8-quantized activations (i.e. it was
  // created without `ModelHints::kDisallow8bitConvs`).
  bool allow_8bit_convs = false;

  // The hints `gpu_model_builder` was created with (for ops that select ML
  // Drift kernels themselves, e.g. to produce their weights in the kernel's
  // layout).
  ml_drift::ModelHints hints;

  // Per-output-channel sums of the signed quantized values of per-channel
  // quantized constant FullyConnected weights (`sum_i`), keyed by the weights
  // tensor. Only populated when `allow_8bit_convs`: ML Drift needs them to run
  // large FullyConnected layers with INT8-quantized activations.
  absl::flat_hash_map<graph::Tensor, ml_drift::GpuModelBuilder::TensorHandle>
      weight_sum_i;

  // Host time and output bytes of packing constant weights into kernel
  // layouts, by kind (e.g. "int4", "fp"; ops that pack their own weights add
  // their own kinds), for compile-time breakdowns.
  struct WeightPackStat {
    // Host wall time spent at compile time producing the weights of this kind
    // in their kernel layout: unpacking, rearranging and computing `sum_i` on
    // the CPU. It doesn't include the host -> GPU upload of the packed weights
    // (nor anything about paging). Exception: "gpu_convert" is the whole GPU
    // conversion (upload of the raw weights, conversion models, waiting for
    // the GPU).
    absl::Duration time;
    // Bytes of the weights in their kernel layout.
    size_t bytes = 0;
    // Number of weight tensors.
    int count = 0;
  };
  absl::flat_hash_map<std::string, WeightPackStat> weight_pack_stats;

  // Optional synchronous observer. No GPU execution or profiling is required.
  absl::AnyInvocable<void(const MlDriftFcActivationDecision&)>
      on_fc_activation_decision;

  // Optional, non-owning collector for the duration of lowering.
  MlDriftSdpaStats* sdpa_stats = nullptr;

  // Adds `count` weight tensors of `kind` packed in `time` into `bytes`
  // bytes.
  void AddWeightPackStat(absl::string_view kind, absl::Duration time,
                         size_t bytes, int count = 1);
};

// The boolean value (`1`/`0`/`true`/`false`/etc.) of the environment variable
// `env_var_name`, or `std::nullopt` if it isn't set or isn't a boolean.
std::optional<bool> BoolFromEnv(const char* env_var_name);

// `LRT_ALLOW_8BIT_CONVS=1`/`0`: overrides whether ML Drift may run large
// quantized FullyConnected / convolutions with dynamically INT8-quantized
// activations and INT8 dot products.
inline bool Allow8BitConvsFromEnv(bool default_value = false) {
  return BoolFromEnv("LRT_ALLOW_8BIT_CONVS").value_or(default_value);
}

// The additive float zero points `-scale * zero_point` of the `num_channels`
// output channels of per-channel quantized FullyConnected weights, as ML
// Drift's INT8 convolution dequantization takes them, for integer or float
// zero points. Fails unless `num_channels >= 0`, the scales have one value or
// one per channel, and the zero points have none (meaning zero), one or one per
// channel.
absl::StatusOr<std::vector<float>> AdditiveZeroPoints(
    const graph::PerChannelAffineQuantization& pcq, int num_channels);

// Computes per-output-channel sums (`sum_i`, length `shape.o`) of the signed
// 2-bit quantized values (`[-2, 1]`, packed four per byte in `src`, low bits
// first) across input channels for `FullyConnected` INT8-activation lowering.
absl::StatusOr<std::vector<int32_t>> ComputePackedInt2WeightsSumI(
    absl::Span<const uint8_t> src, const ml_drift::OHWI& shape);

// Computes per-output-channel sums (`sum_i`, length `shape.o`) of the signed
// 8-bit quantized values (`[-128, 127]`) across input channels for
// `FullyConnected` INT8-activation lowering.
absl::StatusOr<std::vector<int32_t>> ComputeInt8WeightsSumI(
    absl::Span<const int8_t> src, const ml_drift::OHWI& shape);

inline ml_drift::TensorDescriptor CopyDescriptorWithoutData(
    const ml_drift::TensorDescriptor& src) {
  ml_drift::TensorDescriptor dst;
  src.CopyWithoutData(&dst);
  dst.SetBHWDCShape(src.GetBHWDCShape());
  return dst;
}

absl::StatusOr<ml_drift::BHWC> ShapeToBHWC(const std::vector<int>& shape,
                                           int fill_value = 1);

// Helper functions for converting LiteRT tensor graphs to ML Drift models.
absl::StatusOr<ml_drift::DataType> GetMlDriftDataType(
    Type ty,
    ml_drift::DataType ml_drift_float_type = ml_drift::DataType::kFloat32);

absl::StatusOr<ml_drift::GpuModelBuilder::TensorHandle> GetTensorHandle(
    MlDriftBuildContext& ctx, const graph::Tensor& t,
    bool create_if_not_found = true, bool create_linear_tensor = false,
    bool force_buffer_storage = false,
    ml_drift::TensorDescriptor::PhysicalLayout1D physical_layout_1d =
        ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);

// Returns a handle of the constant tensor `t` in its own layout ([B]HWC), for
// consumers like elementwise ops: the handle of `t` in
// `ctx.graph_tensor_to_handle` may have the layout of another consumer, e.g.
// the packed weights of a fully connected op. Uploads `t` again if needed.
absl::StatusOr<ml_drift::GpuModelBuilder::TensorHandle>
GetConstantTensorHandleInTensorLayout(MlDriftBuildContext& ctx,
                                      const graph::Tensor& t);

template <typename T>
std::string ShapeStr(const T& shape) {
  return absl::StrCat("[", absl::StrJoin(shape, ", "), "]");
}

template <typename T>
int Product(const T& array) {
  int numel = 1;
  for (int i = 0; i < array.size(); ++i) {
    numel *= array[i];
  }
  return numel;
}

template <typename T>
absl::Status CheckOutputSameNumElements(MlDriftBuildContext& ctx, const T& op) {
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<graph::Tensor> outputs,
                              graph::GetOutputs(op));
  for (const graph::Tensor& out : outputs) {
    absl::StatusOr<const graph::TensorInformation&> info = graph::GetInfo(out);
    ABSL_CHECK(info.ok()) << "Failed to get info for tensor: " << out.index;
    int expected_numel = Product(info->shape);
    auto actual_bhwc =
        ctx.graph_tensor_to_handle.at(out).tensor_desc.GetBHWCShape();
    int actual_numel = actual_bhwc.DimensionsProduct();
    if (expected_numel != actual_numel) {
      std::string expected_shape_str = ShapeStr(info->shape);
      auto actual_bhwc =
          ctx.graph_tensor_to_handle.at(out).tensor_desc.GetBHWCShape();
      std::string actual_shape_str = ShapeStr(std::vector<int>{
          actual_bhwc.b, actual_bhwc.h, actual_bhwc.w, actual_bhwc.c});
      return absl::InternalError(absl::StrCat(
          "Operation ", op.GetName(),
          ": failed to build MlDrift GpuOperation: number of "
          "output elements mismatch. Expected: ",
          expected_numel, " (", expected_shape_str, "), actual: ", actual_numel,
          " (", actual_shape_str, ")"));
    }
  }
  return absl::OkStatus();
}

template <typename T>
absl::Status CheckGpuOpOk(MlDriftBuildContext& ctx, const T& op) {
  return CheckOutputSameNumElements(ctx, op);
}

// Smallest magnitude kept in FP16 for quantized FC weight scales: 2^-13 gives
// a 2x margin above the IEEE-754 binary16 smallest normal (2^-14 = 6.1035e-5).
// Smaller nonzero scales flush to 0.0 on GPUs with FP16 FTZ (e.g. Adreno 750
// under `-cl-fast-relaxed-math`) or lose mantissa precision on other GPUs.
inline constexpr float kMinNormalFp16Scale = 1.220703125e-4f;
inline constexpr float kMaxNormalFp16Value = 65504.0f;
// Leaves headroom for the unsigned storage range shift (`<= 128` for `kI8`)
// added to `zero_point` in FP16 quantized FC kernels (`range_shift + zp`).
inline constexpr float kMaxSafeFp16ZeroPoint = 32768.0f;
// Largest power-of-two shift applied to FP16-subnormal FC scales on the
// multi-token path so FP16 output headroom stays at least +-4094 before `*
// 2^-s`.
inline constexpr int kMaxFp16ScalePow2Shift = 4;

// Returns true when any nonzero scale requires `kFloat32` to avoid FP16 FTZ
// underflow (`< kMinNormalFp16Scale`) or FP16 overflow (`> 65504`).
inline bool NeedsFp32ScaleInFp16(absl::Span<const float> values) {
  return absl::c_any_of(values, [](float v) {
    const float abs_v = std::fabs(v);
    return (abs_v > 0.0f && abs_v < kMinNormalFp16Scale) ||
           abs_v > kMaxNormalFp16Value;
  });
}

inline float MaxQuantizedWeightMagnitude(Type weight_type) {
  switch (weight_type) {
    case Type::kI2:
      return 2.0f;
    case Type::kI4:
      return 8.0f;
    case Type::kI8:
      return 128.0f;
    default:
      return 0.0f;
  }
}

// Returns true when any zero point exceeds the safe FP16 range-shift headroom
// (`|zp| > kMaxSafeFp16ZeroPoint`) or when `|scale| * (max_q + |zp|)` would
// overflow `half4` (`> kMaxNormalFp16Value`) when computing
// `-w_scale * (range_shift + w_zp)`.
inline bool HasOverflowFp16ZeroPoint(absl::Span<const float> values,
                                     absl::Span<const float> scales,
                                     Type weight_type) {
  const float max_q = MaxQuantizedWeightMagnitude(weight_type);
  for (size_t i = 0; i < values.size(); ++i) {
    const float abs_zp = std::fabs(values[i]);
    if (abs_zp > kMaxSafeFp16ZeroPoint) {
      return true;
    }
    if (!scales.empty()) {
      const float s = scales.size() == 1
                          ? scales[0]
                          : (i < scales.size() ? scales[i] : 0.0f);
      if (std::fabs(s) * (max_q + abs_zp) > kMaxNormalFp16Value) {
        return true;
      }
    }
  }
  return false;
}

// Returns the smallest power-of-two shift in `[1, kMaxFp16ScalePow2Shift]` that
// lifts every nonzero `raw_scales` entry to at least `kMinNormalFp16Scale`,
// keeping `|s| * max_q * 2^shift <= 1.0` and (when `zero_points` is non-empty)
// keeping the rescaled affine offset `|s| * (max_q + |zp|) * 2^shift` within
// `kMaxNormalFp16Value / 2^kMaxFp16ScalePow2Shift` so
// `-w_scale * (range_shift + w_zp)` stays inside FP16 headroom. Returns `0`
// when no shift is needed or no valid shift exists.
inline int ComputeFp16ScalePow2Shift(absl::Span<const float> raw_scales,
                                     absl::Span<const float> zero_points,
                                     Type weight_type) {
  const float max_q = MaxQuantizedWeightMagnitude(weight_type);
  if (raw_scales.empty() || max_q <= 0.0f) {
    return 0;
  }
  float min_abs = 0.0f;
  float max_abs = 0.0f;
  for (const float v : raw_scales) {
    const float abs_v = std::fabs(v);
    if (abs_v > 0.0f) {
      if (min_abs == 0.0f || abs_v < min_abs) min_abs = abs_v;
      if (abs_v > max_abs) max_abs = abs_v;
    }
  }
  if (min_abs == 0.0f || !(min_abs < kMinNormalFp16Scale)) {
    return 0;
  }
  int shift = 0;
  while (shift < kMaxFp16ScalePow2Shift &&
         std::ldexp(min_abs, shift) < kMinNormalFp16Scale) {
    ++shift;
  }
  if (std::ldexp(min_abs, shift) < kMinNormalFp16Scale ||
      std::ldexp(max_abs, shift) * max_q > 1.0f) {
    return 0;
  }
  constexpr float kMaxRescaledFp16Offset =
      kMaxNormalFp16Value / static_cast<float>(1 << kMaxFp16ScalePow2Shift);
  for (size_t i = 0; i < zero_points.size(); ++i) {
    const float s = raw_scales.size() == 1
                        ? raw_scales[0]
                        : (i < raw_scales.size() ? raw_scales[i] : max_abs);
    if (std::ldexp(std::fabs(s), shift) * (max_q + std::fabs(zero_points[i])) >
        kMaxRescaledFp16Offset) {
      return 0;
    }
  }
  return shift;
}

// Shared descriptor cache key for `<tensor_name>:<param_suffix>:<dtype>`.
inline std::string WeightParamKey(absl::string_view tensor_name,
                                  absl::string_view param_suffix,
                                  ml_drift::DataType param_type) {
  return absl::StrCat(tensor_name, ":", param_suffix, ":",
                      static_cast<int>(param_type));
}
}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_HELPERS_H_
