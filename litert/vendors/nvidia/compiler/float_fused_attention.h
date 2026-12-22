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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_FUSED_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_FUSED_ATTENTION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

// odml.fused_sdpa_cache_update over float ring caches that a prefill keeps in
// place, the form a model has whose decode step updates the same caches with
// odml.cache_update:
//   (q, k_cache [1, H, S, D], v_cache [1, H, D, S], k [1, H, M, D],
//    v [1, H, D, M], mask [1, 1, M, S + M] bool, params int32)
//   -> (attention, k_cache', v_cache')
// The attention of each query row runs over the S cached keys followed by the
// chunk's M keys under the mask; then, with p0 = params[0] (the position of
// the chunk's first token) and p1 = params[1] (the position after its last),
// the chunk's first clamp(p1 - p0, 0, M) tokens go to the ring slots
// (p0 + t) % S, none when p0 < 0. The composite's cache_size attribute, when
// it has one, is S.
//
// The query is [1, H, R, D] with R a multiple of M (the query heads of a KV
// head as its rows, head-major), or [1, Hq, M, D] with Hq a multiple of H.
//
// Plain predicates over the graph, without TensorRT or CUDA, so that a host
// test holds them.
namespace litert::nvidia {

inline constexpr char kFusedSdpaCompositeName[] =
    "odml.fused_sdpa_cache_update";

// Why the float form is not taken: the tokens of the compile log's tracked
// ops (tracked_ops_log.h). The first eight are MatchFloatFusedSdpa's; the
// last three are the graph builder's, whose mode and kernels decide them.
inline constexpr char kFloatFusedSdpaOperands[] = "operands";
inline constexpr char kFloatFusedSdpaCacheForm[] = "cache_form";
inline constexpr char kFloatFusedSdpaCacheReaders[] = "cache_readers";
inline constexpr char kFloatFusedSdpaQueryShape[] = "query_shape";
inline constexpr char kFloatFusedSdpaUpdateShape[] = "update_shape";
inline constexpr char kFloatFusedSdpaMask[] = "mask";
inline constexpr char kFloatFusedSdpaParams[] = "params";
inline constexpr char kFloatFusedSdpaAttributes[] = "attributes";
inline constexpr char kFloatFusedSdpaMode[] = "mode";
inline constexpr char kFloatFusedSdpaTiledShape[] = "tiled_shape";
inline constexpr char kFloatFusedSdpaTiledUnavailable[] = "tiled_unavailable";

// The shapes of a composite of the form.
struct FloatFusedSdpa {
  int32_t heads = 0;   // H, the KV heads
  int32_t seq = 0;     // S, the ring's slots
  int32_t depth = 0;   // D
  int32_t tokens = 0;  // M, the chunk's tokens
  // The query rows of a KV head, a multiple of `tokens`.
  int32_t rows = 0;
  // Hq / H when the query is [1, Hq, M, D] (its heads then become rows of
  // their KV head), 1 when it is [1, H, R, D].
  int32_t group = 1;
};

// The form, or the token of the first condition it fails.
struct FloatFusedSdpaMatch {
  std::optional<FloatFusedSdpa> form;
  const char* reject_reason = nullptr;
};

namespace float_fused_attention_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

inline bool IsUnquantizedFloat(const litert::compiler::Tensor& tensor) {
  return IsFloatLike(tensor.ElementType()) &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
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

// Whether `op` is the only reader of `tensor`, as its operand `operand`.
inline bool IsSoleReader(const litert::compiler::Tensor& tensor,
                         const litert::compiler::Op& op,
                         LiteRtParamIndex operand) {
  const auto uses = tensor.Uses();
  return uses.size() == 1 && uses[0].user.Get() == op.Get() &&
         uses[0].user_arg_ind == operand;
}

}  // namespace float_fused_attention_internal

// Whether `op` is an odml.fused_sdpa_cache_update whose two caches are
// unquantized floats: the composites the form speaks for, taken or not.
inline bool IsFloatCacheFusedSdpa(const litert::compiler::Op& op) {
  namespace internal = float_fused_attention_internal;
  if (!internal::IsComposite(op, kFusedSdpaCompositeName)) {
    return false;
  }
  const auto inputs = op.Inputs();
  return inputs.size() >= 3 && internal::IsUnquantizedFloat(inputs[1]) &&
         internal::IsUnquantizedFloat(inputs[2]);
}

// Matches `op`, an odml.fused_sdpa_cache_update, against the form.
// `float32_caches_stored_fp16`: whether the engines hold a FLOAT32 cache they
// update in place as FP16 (a FLOAT16 cache always is); the form's kernels
// read and write FP16 caches only.
inline FloatFusedSdpaMatch MatchFloatFusedSdpa(
    const litert::compiler::Op& op, bool float32_caches_stored_fp16) {
  namespace internal = float_fused_attention_internal;
  const auto reject = [](const char* reason) {
    return FloatFusedSdpaMatch{std::nullopt, reason};
  };
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (!internal::IsComposite(op, kFusedSdpaCompositeName) ||
      inputs.size() != 7 || outputs.size() != 3) {
    return reject(kFloatFusedSdpaOperands);
  }

  // The attributes: the caches' sequence axes where the form has them, no
  // score scale and no soft cap, and the chunk written. `cache_size`, the
  // ring's modulus, is held against the caches below; any other attribute is
  // not the form's to read.
  std::optional<int64_t> ring_modulus;
  litert::compiler::CompositeOptions options;
  if (options.InitFromOp(op.ctx(), op.Get()) == kLiteRtStatusOk &&
      options.attributes_map.has_value()) {
    const flexbuffers::Map& map = *options.attributes_map;
    const flexbuffers::Reference update = map["update_cache"];
    if (update.IsBool() && !update.AsBool()) {
      return reject(kFloatFusedSdpaOperands);
    }
    const flexbuffers::Reference softcap =
        !map["softcap"].IsNull() ? map["softcap"] : map["logit_cap"];
    const flexbuffers::Reference cache_size = map["cache_size"];
    if ((!map["k_ts_idx"].IsNull() && map["k_ts_idx"].AsInt32() != 2) ||
        (!map["v_ts_idx"].IsNull() && map["v_ts_idx"].AsInt32() != 3) ||
        (!map["scale"].IsNull() && map["scale"].AsFloat() != 1.0f) ||
        (!softcap.IsNull() && softcap.AsFloat() != 0.0f) ||
        (!cache_size.IsNull() && !cache_size.IsIntOrUint())) {
      return reject(kFloatFusedSdpaAttributes);
    }
    if (!cache_size.IsNull()) {
      ring_modulus = cache_size.AsInt64();
    }
  }

  // The caches: keys as rows, values as columns, of one type that the
  // engines hold as FP16.
  const auto kd = internal::StaticRank4Dims(inputs[1]);
  const auto vd = internal::StaticRank4Dims(inputs[2]);
  const litert::ElementType cache_type = inputs[1].ElementType();
  if (!kd || !vd || !internal::IsUnquantizedFloat(inputs[1]) ||
      !internal::IsUnquantizedFloat(inputs[2]) ||
      inputs[2].ElementType() != cache_type ||
      !(cache_type == litert::ElementType::Float16 ||
        (cache_type == litert::ElementType::Float32 &&
         float32_caches_stored_fp16)) ||
      (*kd)[0] != 1 || (*vd)[0] != 1 || (*vd)[1] != (*kd)[1] ||
      (*vd)[2] != (*kd)[3] || (*vd)[3] != (*kd)[2]) {
    return reject(kFloatFusedSdpaCacheForm);
  }
  for (int i = 0; i < 2; ++i) {
    const litert::compiler::Tensor updated = outputs[1 + i];
    if (!internal::IsUnquantizedFloat(updated) ||
        updated.ElementType() != cache_type ||
        internal::StaticRank4Dims(updated) != (i == 0 ? kd : vd)) {
      return reject(kFloatFusedSdpaCacheForm);
    }
  }
  // Inputs of the graph that only this composite reads, and results that
  // leave the graph unread: the engine then owns both ends of the buffer.
  for (int i = 0; i < 2; ++i) {
    const litert::compiler::Tensor updated = outputs[1 + i];
    if (!inputs[1 + i].IsSubgraphInput() ||
        !internal::IsSoleReader(inputs[1 + i], op,
                                static_cast<LiteRtParamIndex>(1 + i)) ||
        !updated.Uses().empty() || !updated.IsSubgraphOutput()) {
      return reject(kFloatFusedSdpaCacheReaders);
    }
  }
  FloatFusedSdpa form;
  form.heads = (*kd)[1];
  form.seq = (*kd)[2];
  form.depth = (*kd)[3];
  // The ring the composite writes is the one the caches hold.
  if (ring_modulus.has_value() && *ring_modulus != form.seq) {
    return reject(kFloatFusedSdpaAttributes);
  }

  // The chunk's keys as rows and its values as columns.
  const auto nkd = internal::StaticRank4Dims(inputs[3]);
  const auto nvd = internal::StaticRank4Dims(inputs[4]);
  if (!nkd || !nvd || !internal::IsUnquantizedFloat(inputs[3]) ||
      !internal::IsUnquantizedFloat(inputs[4]) || (*nkd)[0] != 1 ||
      (*nkd)[1] != form.heads || (*nkd)[3] != form.depth ||
      (*nkd)[2] > form.seq || (*nvd)[0] != 1 || (*nvd)[1] != form.heads ||
      (*nvd)[2] != form.depth || (*nvd)[3] != (*nkd)[2]) {
    return reject(kFloatFusedSdpaUpdateShape);
  }
  form.tokens = (*nkd)[2];

  // The query, and the attention in its shape.
  const auto qd = internal::StaticRank4Dims(inputs[0]);
  if (!qd || !internal::IsUnquantizedFloat(inputs[0]) || (*qd)[0] != 1 ||
      (*qd)[3] != form.depth || !internal::IsUnquantizedFloat(outputs[0]) ||
      internal::StaticRank4Dims(outputs[0]) != qd) {
    return reject(kFloatFusedSdpaQueryShape);
  }
  if ((*qd)[1] == form.heads && (*qd)[2] % form.tokens == 0) {
    form.rows = (*qd)[2];
    form.group = 1;
  } else if ((*qd)[2] == form.tokens && (*qd)[1] % form.heads == 0) {
    form.group = (*qd)[1] / form.heads;
    form.rows = form.group * form.tokens;
  } else {
    return reject(kFloatFusedSdpaQueryShape);
  }

  const auto md = internal::StaticRank4Dims(inputs[5]);
  if (!md || inputs[5].ElementType() != litert::ElementType::Bool ||
      (*md)[0] != 1 || (*md)[1] != 1 || (*md)[2] != form.tokens ||
      (*md)[3] != form.seq + form.tokens) {
    return reject(kFloatFusedSdpaMask);
  }

  const auto params_type = inputs[6].RankedTensorType();
  if (!params_type || inputs[6].ElementType() != litert::ElementType::Int32 ||
      params_type->Layout().HasStrides()) {
    return reject(kFloatFusedSdpaParams);
  }
  int64_t params_count = 1;
  for (const int32_t d : params_type->Layout().Dimensions()) {
    if (d <= 0) {
      return reject(kFloatFusedSdpaParams);
    }
    params_count *= d;
  }
  if (params_count < 2) {
    return reject(kFloatFusedSdpaParams);
  }
  return FloatFusedSdpaMatch{form, nullptr};
}

// What the composite's ring parameters ask of a write of `tokens` rows: the
// ring position of the first row, and how many of the rows are written (the
// rest are padding of the chunk). No row when the position is negative.
struct FusedRingWrite {
  int32_t write = 0;
  int32_t valid = 0;
};

constexpr FusedRingWrite FusedRingWriteOf(int32_t p0, int32_t p1,
                                          int32_t tokens) {
  const int64_t count = static_cast<int64_t>(p1) - static_cast<int64_t>(p0);
  const int64_t clamped =
      count < 0 ? 0 : (count > tokens ? static_cast<int64_t>(tokens) : count);
  return FusedRingWrite{p0, p0 < 0 ? 0 : static_cast<int32_t>(clamped)};
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_FUSED_ATTENTION_H_
