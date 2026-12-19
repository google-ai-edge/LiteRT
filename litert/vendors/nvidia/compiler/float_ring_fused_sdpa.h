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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_RING_FUSED_SDPA_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_RING_FUSED_SDPA_H_

#include <array>
#include <cstdint>
#include <limits>
#include <optional>

namespace litert::nvidia {

// Pure host predicate recognizing odml.fused_sdpa_cache_update over float
// (FP16-stored) ring KV caches at head depth 128:
//   inputs:  q [1, H, R, 128],
//            k_cache [1, H, ring, 128], v_cache [1, H, 128, ring],
//            k_new [1, H, T, 128], v_new [1, H, 128, T],
//            mask [1, 1, T, ring + T] bool,
//            params [1, 1, 1, 7] int32
//   outputs: attn [1, H, R, 128],
//            k_cache_out [1, H, ring, 128], v_cache_out [1, H, 128, ring]
// Lowered by concatenating the ring and new KV rows, running tiled depth-128
// prefill attention, and writing the ring update after attention via the
// cache update plugin with forward_read=true.
inline constexpr int32_t kFloatRingFusedSdpaDepth = 128;
inline constexpr int32_t kFloatRingFusedSdpaNumInputs = 7;
inline constexpr int32_t kFloatRingFusedSdpaNumOutputs = 3;
inline constexpr int32_t kFloatRingFusedSdpaParamsLen = 7;

enum class FloatRingValueType {
  kFloat32,
  kFloat16,
  kBFloat16,
  kBool,
  kInt32,
  kInt8,
  kInt4,
  kOther,
};

struct FloatRingFusedSdpaDesc {
  int32_t num_inputs = 0;
  int32_t num_outputs = 0;

  std::array<int32_t, 4> q_dims = {};
  std::array<int32_t, 4> k_cache_dims = {};
  std::array<int32_t, 4> v_cache_dims = {};
  std::array<int32_t, 4> k_new_dims = {};
  std::array<int32_t, 4> v_new_dims = {};
  std::array<int32_t, 4> mask_dims = {};
  std::array<int32_t, 4> params_dims = {};
  std::array<int32_t, 4> out_dims = {};
  std::array<int32_t, 4> k_out_dims = {};
  std::array<int32_t, 4> v_out_dims = {};

  FloatRingValueType q_type = FloatRingValueType::kOther;
  FloatRingValueType k_cache_type = FloatRingValueType::kOther;
  FloatRingValueType v_cache_type = FloatRingValueType::kOther;
  FloatRingValueType k_new_type = FloatRingValueType::kOther;
  FloatRingValueType v_new_type = FloatRingValueType::kOther;
  FloatRingValueType mask_type = FloatRingValueType::kOther;
  FloatRingValueType params_type = FloatRingValueType::kOther;
  FloatRingValueType out_type = FloatRingValueType::kOther;
  FloatRingValueType k_out_type = FloatRingValueType::kOther;
  FloatRingValueType v_out_type = FloatRingValueType::kOther;

  bool any_tensor_quantized = false;
  bool fp16_cache_storage = true;

  bool k_cache_is_graph_input = false;
  bool v_cache_is_graph_input = false;
  int32_t k_cache_readers = 0;
  int32_t v_cache_readers = 0;
  int32_t k_out_readers = 0;
  int32_t v_out_readers = 0;

  bool has_cache_size = false;
  int64_t cache_size = 0;
  bool update_cache = true;
};

struct FloatRingFusedSdpaMatch {
  int32_t heads = 0;   // H
  int32_t rows = 0;    // R (query rows per KV head)
  int32_t tokens = 0;  // T (chunk length)
  int32_t ring = 0;    // S (ring cache length)
  int32_t depth = 0;   // D (128)
};

inline bool IsFloatRingFloatLike(FloatRingValueType type) {
  return type == FloatRingValueType::kFloat32 ||
         type == FloatRingValueType::kFloat16 ||
         type == FloatRingValueType::kBFloat16;
}

inline bool IsFloatRingFp16StoredCache(FloatRingValueType type,
                                       bool fp16_cache_storage) {
  return type == FloatRingValueType::kFloat16 ||
         (type == FloatRingValueType::kFloat32 && fp16_cache_storage);
}

inline std::optional<FloatRingFusedSdpaMatch> MatchFloatRingFusedSdpa(
    const FloatRingFusedSdpaDesc& desc) {
  if (desc.num_inputs != kFloatRingFusedSdpaNumInputs ||
      desc.num_outputs != kFloatRingFusedSdpaNumOutputs) {
    return std::nullopt;
  }
  if (desc.any_tensor_quantized || !desc.update_cache || !desc.has_cache_size) {
    return std::nullopt;
  }
  if (!desc.k_cache_is_graph_input || !desc.v_cache_is_graph_input ||
      desc.k_cache_readers != 1 || desc.v_cache_readers != 1 ||
      desc.k_out_readers != 0 || desc.v_out_readers != 0) {
    return std::nullopt;
  }
  if (!IsFloatRingFloatLike(desc.q_type) ||
      !IsFloatRingFloatLike(desc.k_new_type) ||
      !IsFloatRingFloatLike(desc.v_new_type) ||
      !IsFloatRingFloatLike(desc.out_type) ||
      !IsFloatRingFp16StoredCache(desc.k_cache_type, desc.fp16_cache_storage) ||
      !IsFloatRingFp16StoredCache(desc.v_cache_type, desc.fp16_cache_storage) ||
      desc.k_out_type != desc.k_cache_type ||
      desc.v_out_type != desc.v_cache_type ||
      desc.mask_type != FloatRingValueType::kBool ||
      desc.params_type != FloatRingValueType::kInt32) {
    return std::nullopt;
  }

  for (const auto* dims :
       {&desc.q_dims, &desc.k_cache_dims, &desc.v_cache_dims, &desc.k_new_dims,
        &desc.v_new_dims, &desc.mask_dims, &desc.params_dims, &desc.out_dims,
        &desc.k_out_dims, &desc.v_out_dims}) {
    for (int32_t d : *dims) {
      if (d <= 0) {
        return std::nullopt;
      }
    }
  }

  const auto& q = desc.q_dims;
  const auto& kc = desc.k_cache_dims;
  const auto& vc = desc.v_cache_dims;
  const auto& kn = desc.k_new_dims;
  const auto& vn = desc.v_new_dims;
  const auto& mask = desc.mask_dims;
  const auto& params = desc.params_dims;

  const int32_t heads = kc[1];
  const int32_t ring = kc[2];
  const int32_t depth = kc[3];
  const int32_t tokens = kn[2];
  const int32_t rows = q[2];

  if (depth != kFloatRingFusedSdpaDepth) {
    return std::nullopt;
  }
  if (desc.cache_size != ring) {
    return std::nullopt;
  }
  if (tokens > ring || ring % tokens != 0) {
    return std::nullopt;
  }
  if (ring > std::numeric_limits<int32_t>::max() - tokens) {
    return std::nullopt;
  }
  if (rows % tokens != 0 || (rows <= 16 && tokens <= 1)) {
    return std::nullopt;
  }

  const std::array<int32_t, 4> expected_q = {1, heads, rows, depth};
  const std::array<int32_t, 4> expected_kc = {1, heads, ring, depth};
  const std::array<int32_t, 4> expected_vc = {1, heads, depth, ring};
  const std::array<int32_t, 4> expected_kn = {1, heads, tokens, depth};
  const std::array<int32_t, 4> expected_vn = {1, heads, depth, tokens};
  const std::array<int32_t, 4> expected_mask = {1, 1, tokens, ring + tokens};
  const std::array<int32_t, 4> expected_params = {1, 1, 1,
                                                  kFloatRingFusedSdpaParamsLen};

  if (q != expected_q || kc != expected_kc || vc != expected_vc ||
      kn != expected_kn || vn != expected_vn || mask != expected_mask ||
      params != expected_params || desc.out_dims != expected_q ||
      desc.k_out_dims != expected_kc || desc.v_out_dims != expected_vc) {
    return std::nullopt;
  }

  return FloatRingFusedSdpaMatch{heads, rows, tokens, ring, depth};
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_RING_FUSED_SDPA_H_
