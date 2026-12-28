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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_INT8_CACHE_SDPA_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_INT8_CACHE_SDPA_H_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/vendors/nvidia/compiler/cache_extension.h"

// Dense odml.sdpa_transposed with an unquantized float query over INT8
// per-tensor KV caches:
//   (q [1, Hq, n, D] float, k_cache [1, H, S, D] int8,
//    v_cache [1, H, D, S] int8, mask [1, 1, 1 | n, S] bool, params)
//   -> attention [1, Hq, n, D] float
// where the caches are subgraph inputs or the outputs of one odml.cache_update.
//
// Plain predicates over the graph and kernel shapes, without TensorRT or CUDA,
// so that a host test holds them.
namespace litert::nvidia {

// The kind of such an odml.sdpa_transposed in the compile log's tracked ops
// (tracked_ops_log.h), and why one is not taken.
inline constexpr char kInt8CacheSdpaTrackedKind[] = "int8_cache_sdpa";
// MatchInt8CacheSdpa's tokens.
inline constexpr char kInt8CacheSdpaOperands[] = "operands";
inline constexpr char kInt8CacheSdpaAttributes[] = "attributes";
inline constexpr char kInt8CacheSdpaCacheForm[] = "cache_form";
inline constexpr char kInt8CacheSdpaCacheSource[] = "cache_source";
inline constexpr char kInt8CacheSdpaQueryShape[] = "query_shape";
inline constexpr char kInt8CacheSdpaMask[] = "mask";
// Int8CacheSdpaKernelReject's tokens.
inline constexpr char kInt8CacheSdpaDecodeShape[] = "decode_shape";
inline constexpr char kInt8CacheSdpaCacheLength[] = "cache_length";
inline constexpr char kInt8CacheSdpaTiledShape[] = "tiled_shape";
inline constexpr char kInt8CacheSdpaTiledUnavailable[] = "tiled_unavailable";
inline constexpr char kInt8CacheSdpaSharedShape[] = "shared_shape";
inline constexpr char kInt8CacheSdpaSharedUnavailable[] = "shared_unavailable";
// The graph builder's mode token.
inline constexpr char kInt8CacheSdpaMode[] = "mode";

// The shapes and cache quantization of a matched composite.
struct Int8CacheSdpa {
  int32_t heads = 0;      // H, KV heads
  int32_t seq = 0;        // S, cache length
  int32_t depth = 0;      // D, head depth
  int32_t group = 0;      // Hq / H
  int32_t tokens = 0;     // n
  int32_t mask_rows = 0;  // 1 or n
  float k_scale = 0.0f;
  float v_scale = 0.0f;
  int32_t k_zero_point = 0;
  int32_t v_zero_point = 0;
};

// The form, or the token of the first condition it fails.
struct Int8CacheSdpaMatch {
  std::optional<Int8CacheSdpa> form;
  const char* reject_reason = nullptr;
};

namespace int8_cache_sdpa_internal {

inline constexpr char kCacheUpdateCompositeName[] = "odml.cache_update";
inline constexpr int32_t kMaxTiledKeys = 262144;
inline constexpr int64_t kMaxCudaGridY = 65535;

struct Int8Quant {
  float scale = 0.0f;
  int32_t zero_point = 0;
};

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

inline bool IsUnquantizedFloat(const litert::compiler::Tensor& tensor) {
  return IsFloatLike(tensor.ElementType()) &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

inline bool IsPerTensorInt8(const litert::compiler::Tensor& tensor) {
  return tensor.ElementType() == litert::ElementType::Int8 &&
         tensor.QTypeId() == kLiteRtQuantizationPerTensor;
}

inline std::optional<Int8Quant> ParseInt8Quant(
    const litert::compiler::Tensor& tensor) {
  if (!IsPerTensorInt8(tensor)) {
    return std::nullopt;
  }
  const auto q = tensor.PerTensorQuantization();
  if (!std::isfinite(q.scale) || q.scale <= 0.0f || q.zero_point < -128 ||
      q.zero_point > 127) {
    return std::nullopt;
  }
  return Int8Quant{q.scale, static_cast<int32_t>(q.zero_point)};
}

// The dimensions of a tensor of rank 4 whose dimensions are all positive and
// that has no strides.
inline std::optional<std::array<int32_t, 4>> StaticRank4Dims(
    const litert::compiler::Tensor& tensor) {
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

inline bool IsComposite(const litert::compiler::Op& op, const char* name) {
  if (op.Code() != kLiteRtOpCodeShloComposite) {
    return false;
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  const char* have = nullptr;
  return ctx != nullptr &&
         LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_shlo_composite_op_name) &&
         ctx->get_shlo_composite_op_name(op.Get(), &have) == kLiteRtStatusOk &&
         have != nullptr && std::strcmp(have, name) == 0;
}

}  // namespace int8_cache_sdpa_internal

// Whether `op` is an odml.sdpa_transposed whose input 0 is an unquantized
// float and whose inputs 1 and 2 are Int8 with per-tensor quantization: the
// composites the form speaks for, taken or not.
inline bool IsInt8CacheFloatQuerySdpa(const litert::compiler::Op& op) {
  namespace internal = int8_cache_sdpa_internal;
  if (!internal::IsComposite(op, kSdpaTransposedCompositeName)) {
    return false;
  }
  const auto inputs = op.Inputs();
  return inputs.size() >= 3 && internal::IsUnquantizedFloat(inputs[0]) &&
         internal::IsPerTensorInt8(inputs[1]) &&
         internal::IsPerTensorInt8(inputs[2]);
}

// Matches `op`, an odml.sdpa_transposed, against the float-query INT8-cache
// form. First failing condition wins.
inline Int8CacheSdpaMatch MatchInt8CacheSdpa(const litert::compiler::Op& op) {
  namespace internal = int8_cache_sdpa_internal;
  const auto reject = [](const char* reason) {
    return Int8CacheSdpaMatch{std::nullopt, reason};
  };
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (!internal::IsComposite(op, kSdpaTransposedCompositeName) ||
      inputs.size() != 5 || outputs.size() != 1) {
    return reject(kInt8CacheSdpaOperands);
  }

  litert::compiler::CompositeOptions options;
  if (options.InitFromOp(op.ctx(), op.Get()) == kLiteRtStatusOk &&
      options.attributes_map.has_value()) {
    const flexbuffers::Map& map = *options.attributes_map;
    const flexbuffers::Reference k_ts_idx = map["k_ts_idx"];
    const flexbuffers::Reference v_ts_idx = map["v_ts_idx"];
    const flexbuffers::Reference scale = map["scale"];
    const flexbuffers::Reference softcap = map["softcap"];
    const flexbuffers::Reference logit_cap = map["logit_cap"];
    if ((!k_ts_idx.IsNull() &&
         (!k_ts_idx.IsIntOrUint() || k_ts_idx.AsInt32() != 2)) ||
        (!v_ts_idx.IsNull() &&
         (!v_ts_idx.IsIntOrUint() || v_ts_idx.AsInt32() != 3)) ||
        (!scale.IsNull() &&
         (!scale.IsNumeric() || scale.AsFloat() != 1.0f)) ||
        (!softcap.IsNull() &&
         (!softcap.IsNumeric() || softcap.AsFloat() != 0.0f)) ||
        (!logit_cap.IsNull() &&
         (!logit_cap.IsNumeric() || logit_cap.AsFloat() != 0.0f))) {
      return reject(kInt8CacheSdpaAttributes);
    }
  }

  const auto kq = internal::ParseInt8Quant(inputs[1]);
  const auto vq = internal::ParseInt8Quant(inputs[2]);
  const auto kd = internal::StaticRank4Dims(inputs[1]);
  const auto vd = internal::StaticRank4Dims(inputs[2]);
  if (!kq || !vq || !kd || !vd || (*kd)[0] != 1 || (*vd)[0] != 1 ||
      (*vd)[1] != (*kd)[1] || (*vd)[2] != (*kd)[3] || (*vd)[3] != (*kd)[2]) {
    return reject(kInt8CacheSdpaCacheForm);
  }

  const bool both_inputs =
      inputs[1].IsSubgraphInput() && inputs[2].IsSubgraphInput();
  if (!both_inputs) {
    if (inputs[1].IsSubgraphInput() || inputs[2].IsSubgraphInput()) {
      return reject(kInt8CacheSdpaCacheSource);
    }
    const auto k_def = inputs[1].GetDefiningOp();
    const auto v_def = inputs[2].GetDefiningOp();
    if (!k_def || !v_def || k_def->Get() != v_def->Get() ||
        !internal::IsComposite(*k_def, internal::kCacheUpdateCompositeName) ||
        k_def->Inputs().size() != 7 || k_def->Outputs().size() != 2) {
      return reject(kInt8CacheSdpaCacheSource);
    }
    const auto update_outputs = k_def->Outputs();
    if (update_outputs[0].Get() != inputs[1].Get() ||
        update_outputs[1].Get() != inputs[2].Get()) {
      return reject(kInt8CacheSdpaCacheSource);
    }
    const auto update_inputs = k_def->Inputs();
    const auto in_kq = internal::ParseInt8Quant(update_inputs[3]);
    const auto in_vq = internal::ParseInt8Quant(update_inputs[4]);
    if (!in_kq || !in_vq ||
        internal::StaticRank4Dims(update_inputs[3]) != kd ||
        internal::StaticRank4Dims(update_inputs[4]) != vd ||
        in_kq->scale != kq->scale || in_kq->zero_point != kq->zero_point ||
        in_vq->scale != vq->scale || in_vq->zero_point != vq->zero_point) {
      return reject(kInt8CacheSdpaCacheSource);
    }
  }

  const int32_t heads = (*kd)[1];
  const int32_t seq = (*kd)[2];
  const int32_t depth = (*kd)[3];
  const auto qd = internal::StaticRank4Dims(inputs[0]);
  if (!qd || inputs[0].HasWeights() ||
      !internal::IsUnquantizedFloat(inputs[0]) || (*qd)[0] != 1 ||
      (*qd)[1] % heads != 0 || (*qd)[3] != depth ||
      !internal::IsUnquantizedFloat(outputs[0]) ||
      internal::StaticRank4Dims(outputs[0]) != qd) {
    return reject(kInt8CacheSdpaQueryShape);
  }
  const int32_t group = (*qd)[1] / heads;
  const int32_t tokens = (*qd)[2];

  const auto md = internal::StaticRank4Dims(inputs[3]);
  if (!md || inputs[3].HasWeights() ||
      inputs[3].ElementType() != litert::ElementType::Bool || (*md)[0] != 1 ||
      (*md)[1] != 1 || ((*md)[2] != 1 && (*md)[2] != tokens) ||
      (*md)[3] != seq) {
    return reject(kInt8CacheSdpaMask);
  }

  Int8CacheSdpa form;
  form.heads = heads;
  form.seq = seq;
  form.depth = depth;
  form.group = group;
  form.tokens = tokens;
  form.mask_rows = (*md)[2];
  form.k_scale = kq->scale;
  form.v_scale = vq->scale;
  form.k_zero_point = kq->zero_point;
  form.v_zero_point = vq->zero_point;
  return Int8CacheSdpaMatch{form, nullptr};
}

// Whether a matched INT8-cache SDPA runs on the decode kernel and therefore
// needs the graph builder's blind-row uniform-softmax guard (group * tokens <=
// 16). The shared-token kernel (Int8CacheSdpaUsesSharedTokens) and the tiled
// prefill kernel already return the uniform mean over all values for an
// all-false mask row.
inline bool Int8CacheSdpaNeedsBlindRowGuard(const Int8CacheSdpa& form) {
  return form.group > 0 && form.tokens > 0 &&
         static_cast<int64_t>(form.group) * form.tokens <= 16;
}

// Whether a matched INT8-cache SDPA is a few tokens of several query heads
// whose rows pass the decode kernel's 16 (the verify step: 8 query heads x 5
// tokens per KV head): one launch of the tensor-core kernel for the KV heads,
// which reads each cache once per three row tiles
// (LiteRtNvidiaLaunchGlobalAttentionHeadsInt8 in trtllm/global_attention.h).
// More than 16 tokens (prefill) are the tiled kernel's.
inline bool Int8CacheSdpaUsesSharedTokens(const Int8CacheSdpa& form) {
  return form.group > 0 && form.tokens > 0 && form.tokens <= 16 &&
         static_cast<int64_t>(form.group) * form.tokens > 16;
}

// Pure-arithmetic mirror of the INT8 decode, shared-token and tiled attention
// kernel contracts. Returns nullptr when a kernel takes `form`, else a stable
// reject token. `tiled_available` and `shared_available` say whether the
// device runs the tiled and the shared-token kernel.
inline const char* Int8CacheSdpaKernelReject(const Int8CacheSdpa& form,
                                             bool tiled_available,
                                             bool shared_available) {
  namespace internal = int8_cache_sdpa_internal;
  if (form.group <= 0 || form.tokens <= 0) {
    return kInt8CacheSdpaDecodeShape;
  }
  const int64_t rows = static_cast<int64_t>(form.group) * form.tokens;
  if (rows <= 16) {
    if (form.heads <= 0 || form.heads > internal::kMaxCudaGridY ||
        form.seq <= 0 || form.mask_rows <= 0 ||
        (form.mask_rows != 1 && form.mask_rows != form.tokens &&
         form.mask_rows != rows) ||
        (form.depth != 128 && form.depth != 256 && form.depth != 512)) {
      return kInt8CacheSdpaDecodeShape;
    }
    return nullptr;
  }
  if (form.seq <= 0 || form.seq % 16 != 0 ||
      form.seq > internal::kMaxTiledKeys) {
    return kInt8CacheSdpaCacheLength;
  }
  if (Int8CacheSdpaUsesSharedTokens(form)) {
    // 2, 4, 8 or 16 query heads per KV head fill the kernel's 16-row tiles
    // (one head has at most 16 rows here), a mask row per token or one for
    // all, and the KV heads are the launch's grid z.
    if (form.heads <= 0 || form.heads > internal::kMaxCudaGridY ||
        form.depth != 512 ||
        (form.group != 2 && form.group != 4 && form.group != 8 &&
         form.group != 16) ||
        (form.mask_rows != 1 && form.mask_rows != form.tokens)) {
      return kInt8CacheSdpaSharedShape;
    }
    if (!shared_available) {
      return kInt8CacheSdpaSharedUnavailable;
    }
    return nullptr;
  }
  if (form.heads <= 0 || form.depth != 512 ||
      rows > std::numeric_limits<int32_t>::max() || rows % 64 != 0 ||
      form.mask_rows <= 0 || form.mask_rows % 64 != 0 ||
      rows % form.mask_rows != 0 ||
      form.mask_rows > internal::kMaxCudaGridY ||
      static_cast<int64_t>(form.heads) * (rows / 64) >
          internal::kMaxCudaGridY) {
    return kInt8CacheSdpaTiledShape;
  }
  if (!tiled_available) {
    return kInt8CacheSdpaTiledUnavailable;
  }
  return nullptr;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_INT8_CACHE_SDPA_H_
