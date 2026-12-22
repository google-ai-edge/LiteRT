// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_CACHE_EXTENSION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_CACHE_EXTENSION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// A KV cache the graph only reads, extended by rows the graph has for its own
// tokens before attention reads it: the form of a model that attends over the
// caches another model keeps, without writing them.
//   keys:   CONCATENATION(cache [1, H, S, D], rows [1, H, n, D]; axis 2)
//   values: CONCATENATION(cache [1, H, D, S], rows [1, H, D, n]; axis 3)
// each read by one odml.sdpa_transposed, as its keys (operand 1) or its
// values (operand 2). A cache may have several extensions: each is judged
// alone.
//
// Plain predicates over the graph, without TensorRT or CUDA, so that a host
// test holds them.
namespace litert::nvidia {

inline constexpr char kSdpaTransposedCompositeName[] = "odml.sdpa_transposed";

// The kind of such a CONCATENATION in the compile log's tracked ops
// (tracked_ops_log.h), and why one is not lowered as an extension. The first
// three are MatchCacheExtension's; the last is the graph builder's.
inline constexpr char kCacheExtensionTrackedKind[] = "cache_extension";
inline constexpr char kCacheExtensionBaseNotGraphInput[] =
    "base_not_graph_input";
inline constexpr char kCacheExtensionAxisOrShape[] = "axis_or_shape";
inline constexpr char kCacheExtensionReader[] = "reader";
inline constexpr char kCacheExtensionSwitchOff[] = "switch_off";

// The shapes of an extension.
struct CacheExtension {
  // The value cache, extended along its last axis; the key cache otherwise.
  bool values = false;
  int32_t heads = 0;       // H
  int32_t depth = 0;       // D
  int32_t cache_rows = 0;  // S
  int32_t new_rows = 0;    // n
};

// The extension, or the token of the first condition it fails.
struct CacheExtensionMatch {
  std::optional<CacheExtension> extension;
  const char* reject_reason = nullptr;
};

namespace cache_extension_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

// The dimensions of an unquantized float tensor of rank 4 whose dimensions
// are all positive and that has no strides.
inline std::optional<std::array<int32_t, 4>> StaticFloatRank4Dims(
    const litert::compiler::Tensor& tensor) {
  if (!IsFloatLike(tensor.ElementType()) ||
      tensor.QTypeId() != kLiteRtQuantizationNone) {
    return std::nullopt;
  }
  const auto type = tensor.RankedTensorType();
  if (!type || type->Layout().Rank() != 4 || type->Layout().HasStrides()) {
    return std::nullopt;
  }
  std::array<int32_t, 4> dims;
  const auto shape = type->Layout().Dimensions();
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = shape[i];
    if (dims[i] <= 0) {
      return std::nullopt;
    }
  }
  return dims;
}

inline bool IsSdpaTransposed(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeShloComposite) {
    return false;
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  const char* have = nullptr;
  return ctx != nullptr &&
         LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_shlo_composite_op_name) &&
         ctx->get_shlo_composite_op_name(op.Get(), &have) == kLiteRtStatusOk &&
         have != nullptr &&
         std::strcmp(have, kSdpaTransposedCompositeName) == 0;
}

}  // namespace cache_extension_internal

// Whether `op` is a CONCATENATION some odml.sdpa_transposed reads as its keys
// or its values: the ops the form speaks for, extensions or not.
inline bool IsCacheConcatenation(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeTflConcatenation || op.Outputs().size() != 1) {
    return false;
  }
  for (const auto& use : op.Outputs()[0].Uses()) {
    if ((use.user_arg_ind == 1 || use.user_arg_ind == 2) &&
        cache_extension_internal::IsSdpaTransposed(use.user)) {
      return true;
    }
  }
  return false;
}

// Matches `op` against the form:
//  - its first input is an input of the graph (base_not_graph_input);
//  - a CONCATENATION of two inputs without a fused activation, the second
//    not a constant; both inputs and the result unquantized floats of one
//    type, static, of rank 4 with a leading 1; along axis 2 over
//    [1, H, S, D] and [1, H, n, D] (keys) or along axis 3 over [1, H, D, S]
//    and [1, H, D, n] (values) (axis_or_shape);
//  - whose result does not leave the graph and has one reader, an
//    odml.sdpa_transposed that takes it as operand 1 (keys) or 2 (values)
//    (reader).
// There is no condition on the other readers of the cache.
inline CacheExtensionMatch MatchCacheExtension(const litert::compiler::Op& op) {
  namespace internal = cache_extension_internal;
  const auto reject = [](const char* reason) {
    return CacheExtensionMatch{std::nullopt, reason};
  };
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  const LiteRtCompilerContext* ctx = op.ctx();
  if (op.Code() != kLiteRtOpCodeTflConcatenation || inputs.size() != 2 ||
      outputs.size() != 1 || ctx == nullptr) {
    return reject(kCacheExtensionAxisOrShape);
  }
  const litert::compiler::Tensor base = inputs[0];
  const litert::compiler::Tensor rows = inputs[1];
  const litert::compiler::Tensor result = outputs[0];
  if (!base.IsSubgraphInput()) {
    return reject(kCacheExtensionBaseNotGraphInput);
  }

  uint32_t activation = litert::kActivationFunctionTypeNone;
  int32_t axis = 0;
  if (ctx->get_concatenation_fused_activation_option(op.Get(), &activation) !=
          kLiteRtStatusOk ||
      activation != litert::kActivationFunctionTypeNone ||
      ctx->get_concatenation_axis_option(op.Get(), &axis) != kLiteRtStatusOk) {
    return reject(kCacheExtensionAxisOrShape);
  }
  if (axis < 0) {
    axis += 4;
  }
  const auto base_dims = internal::StaticFloatRank4Dims(base);
  const auto rows_dims = internal::StaticFloatRank4Dims(rows);
  const auto result_dims = internal::StaticFloatRank4Dims(result);
  if ((axis != 2 && axis != 3) || rows.HasWeights() || !base_dims ||
      !rows_dims || !result_dims || rows.ElementType() != base.ElementType() ||
      result.ElementType() != base.ElementType()) {
    return reject(kCacheExtensionAxisOrShape);
  }
  // The axis the rows are added along, and the other of the last two.
  const size_t along = static_cast<size_t>(axis);
  const size_t across = along == 2 ? 3 : 2;
  const std::array<int32_t, 4>& b = *base_dims;
  const std::array<int32_t, 4>& r = *rows_dims;
  const std::array<int32_t, 4>& o = *result_dims;
  if (b[0] != 1 || r[0] != 1 || o[0] != 1 || r[1] != b[1] || o[1] != b[1] ||
      r[across] != b[across] || o[across] != b[across] ||
      static_cast<int64_t>(o[along]) !=
          static_cast<int64_t>(b[along]) + static_cast<int64_t>(r[along])) {
    return reject(kCacheExtensionAxisOrShape);
  }

  CacheExtension extension;
  extension.values = axis == 3;
  extension.heads = b[1];
  extension.depth = b[across];
  extension.cache_rows = b[along];
  extension.new_rows = r[along];

  const auto uses = result.Uses();
  if (result.IsSubgraphOutput() || uses.size() != 1 ||
      uses[0].user_arg_ind !=
          static_cast<LiteRtParamIndex>(extension.values ? 2 : 1) ||
      !internal::IsSdpaTransposed(uses[0].user)) {
    return reject(kCacheExtensionReader);
  }
  return CacheExtensionMatch{extension, nullptr};
}

// Whether some odml.sdpa_transposed of `graph` reads a cache extension.
inline bool HasCacheExtensionAttention(
    const litert::compiler::Subgraph& graph) {
  for (const auto& op : graph.Ops()) {
    if (op.Code() == kLiteRtOpCodeTflConcatenation &&
        MatchCacheExtension(op).extension.has_value()) {
      return true;
    }
  }
  return false;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_CACHE_EXTENSION_H_
