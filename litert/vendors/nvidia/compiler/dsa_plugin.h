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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DSA_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DSA_PLUGIN_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

#include "litert/vendors/nvidia/compiler/plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/dsa_attention.h"

namespace litert::nvidia {

// odml.dsa_indexer: q_idx, k_idx_new, x, projection, norm weight, norm
// bias, key cache, start_pos -> indices, updated cache.
inline constexpr char kDsaIndexerPluginName[] = "LiteRtNvidiaDsaIndexer";
struct DsaIndexerPluginParams {
  int32_t topk = 2048;
  float norm_eps = 1e-6f;
  float weight_scale = 0.0f;
};
nvinfer1::IPluginV3* CreateDsaIndexerPlugin(
    const DsaIndexerPluginParams& params) noexcept;

// odml.dsa_sparse_attention: q, key cache, value cache, indices, start_pos
// -> out. The write form appends k_new, v_new and returns both updated caches.
inline constexpr char kDsaSparseAttentionPluginName[] =
    "LiteRtNvidiaDsaSparseAttention";
struct DsaSparseAttentionPluginParams {
  float scale = 0.0f;
  bool has_write = false;
  bool cache_token_major = false;
};
nvinfer1::IPluginV3* CreateDsaSparseAttentionPlugin(
    const DsaSparseAttentionPluginParams& params) noexcept;
void EnsureDsaPluginsRegistered() noexcept;

namespace dsa_internal {

inline constexpr std::array<const char*, 3> kIndexerFields = {
    "topk", "norm_eps_bits", "weight_scale_bits"};
inline constexpr std::array<const char*, 3> kAttentionFields = {
    "scale_bits", "has_write", "cache_token_major"};

// Unlike defaulted composite attributes, every required field in an engine
// must appear once; trailing optional fields default to zero when absent.
// Allow reordering, but not duplicates or unknown names.
template <size_t N, size_t Required = N>
inline bool ReadFields(const nvinfer1::PluginFieldCollection* fields,
                       const std::array<const char*, N>& names,
                       std::array<int32_t, N>& values) noexcept {
  static_assert(Required <= N);
  if (!fields || !fields->fields ||
      fields->nbFields < static_cast<int32_t>(Required) ||
      fields->nbFields > static_cast<int32_t>(N)) {
    return false;
  }
  values.fill(0);
  std::array<bool, N> seen{};
  for (int32_t j = 0; j < fields->nbFields; ++j) {
    const auto& f = fields->fields[j];
    if (!f.name || !f.data || f.type != nvinfer1::PluginFieldType::kINT32 ||
        f.length != 1) {
      return false;
    }
    size_t i = 0;
    while (i < N && std::strcmp(f.name, names[i]) != 0) ++i;
    if (i == N || seen[i]) return false;
    std::memcpy(&values[i], f.data, sizeof(int32_t));
    seen[i] = true;
  }
  for (size_t i = 0; i < Required; ++i) {
    if (!seen[i]) return false;
  }
  return true;
}

using Type = nvinfer1::DataType;
inline int32_t KernelType(Type type) noexcept {
  switch (type) {
    case Type::kFLOAT:
      return kLiteRtNvidiaDsaFloat32;
    case Type::kHALF:
      return kLiteRtNvidiaDsaFloat16;
    case Type::kBF16:
      return kLiteRtNvidiaDsaBFloat16;
    case Type::kINT8:
      return kLiteRtNvidiaDsaInt8Rows;
    default:
      return -1;
  }
}

// Check a prefix, since supportsFormatCombination cannot inspect later types.
inline bool InputType(const DsaIndexerPluginParams&, const Type* in,
                      int i) noexcept {
  if (i == 0) return plugin_fields::IsActivationType(in[i]);
  if (i <= 2) return in[i] == in[0];
  if (i <= 5) return in[i] == Type::kFLOAT;
  if (i == 6) return plugin_fields::IsStateType(in[i]) || in[i] == Type::kINT8;
  return in[i] == Type::kINT32;
}

inline bool InputType(const DsaSparseAttentionPluginParams& p, const Type* in,
                      int i) noexcept {
  if (i == 0) return plugin_fields::IsActivationType(in[i]);
  if (i == 1) {
    return plugin_fields::IsStateType(in[i]) || in[i] == Type::kINT8 ||
           (!p.has_write && in[i] == Type::kBF16);
  }
  if (i == 2) return in[i] == in[1];
  if (i <= 4) return in[i] == Type::kINT32;
  return in[i] == in[0];
}

template <typename Params>
inline bool ValidInputs(const Params& p, const nvinfer1::PluginTensorDesc* in,
                        int n) noexcept {
  if (!in) return false;
  Type types[8];
  for (int i = 0; i < n; ++i) {
    types[i] = in[i].type;
    const auto& dims = in[i].dims;
    if (!InputType(p, types, i) ||
        in[i].format != nvinfer1::TensorFormat::kLINEAR ||
        dims.nbDims < 0 || dims.nbDims > nvinfer1::Dims::MAX_DIMS) {
      return false;
    }
    for (int j = 0; j < dims.nbDims; ++j) {
      if (dims.d[j] <= 0 || dims.d[j] > INT32_MAX) return false;
    }
  }
  return true;
}

inline bool Shape(const nvinfer1::Dims& dims,
                  std::initializer_list<int64_t> shape) noexcept {
  if (dims.nbDims != static_cast<int32_t>(shape.size())) return false;
  int i = 0;
  for (int64_t d : shape) {
    if (dims.d[i++] != d) return false;
  }
  return true;
}

inline bool SingleValue(const nvinfer1::Dims& dims) noexcept {
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] != 1) return false;
  }
  return true;
}

}  // namespace dsa_internal

inline std::array<int32_t, 3> DsaIndexerPluginToFields(
    const DsaIndexerPluginParams& p) noexcept {
  return {p.topk, static_cast<int32_t>(plugin_fields::FloatBits(p.norm_eps)),
          static_cast<int32_t>(plugin_fields::FloatBits(p.weight_scale))};
}

inline bool DsaIndexerPluginFromFields(
    const nvinfer1::PluginFieldCollection* fields,
    DsaIndexerPluginParams* p) noexcept {
  std::array<int32_t, 3> values;
  if (!p || !dsa_internal::ReadFields(fields, dsa_internal::kIndexerFields,
                                      values)) {
    return false;
  }
  *p = {values[0], plugin_fields::BitsFloat(values[1]),
        plugin_fields::BitsFloat(values[2])};
  return true;
}

inline int32_t DsaIndexerPluginNumInputs(
    const DsaIndexerPluginParams&) noexcept {
  return 8;
}

inline bool DsaIndexerPluginOutputTypes(
    const DsaIndexerPluginParams& p, const nvinfer1::DataType* in, int32_t n_in,
    nvinfer1::DataType* out, int32_t n_out) noexcept {
  if (!in || !out || n_in != DsaIndexerPluginNumInputs(p) || n_out != 2) {
    return false;
  }
  for (int i = 0; i < n_in; ++i) {
    if (!dsa_internal::InputType(p, in, i)) return false;
  }
  out[0] = nvinfer1::DataType::kINT32;
  out[1] = in[6];
  return true;
}

inline bool DsaIndexerPluginResolve(
    const DsaIndexerPluginParams& p, const nvinfer1::PluginTensorDesc* in,
    int32_t n_in, LiteRtNvidiaDsaIndexerParams* launch) noexcept {
  using dsa_internal::Shape;
  if (!launch || n_in != DsaIndexerPluginNumInputs(p) ||
      !dsa_internal::ValidInputs(p, in, n_in) || in[0].dims.nbDims != 4 ||
      in[2].dims.nbDims != 3 || in[6].dims.nbDims != 3) {
    return false;
  }
  const auto* q = in[0].dims.d;
  const int b = q[0], t = q[1], h = q[2], d = q[3];
  const int m = in[2].dims.d[2], len = in[6].dims.d[1];
  const bool int8 = in[6].type == nvinfer1::DataType::kINT8;
  const int64_t width = int64_t{d} + (int8 ? kLiteRtNvidiaDsaInt8RowPad : 0);
  if (!Shape(in[1].dims, {b, t, d}) || !Shape(in[2].dims, {b, t, m}) ||
      !Shape(in[3].dims, {h, m}) || !Shape(in[4].dims, {d}) ||
      !Shape(in[5].dims, {d}) || !Shape(in[6].dims, {b, len, width}) ||
      !dsa_internal::SingleValue(in[7].dims)) {
    return false;
  }
  *launch = {b, t, h, d, m, len, p.topk, dsa_internal::KernelType(in[0].type),
             dsa_internal::KernelType(in[6].type), p.norm_eps, p.weight_scale};
  return LiteRtNvidiaDsaIndexerSupports(launch);
}

inline std::array<int32_t, 3> DsaSparseAttentionPluginToFields(
    const DsaSparseAttentionPluginParams& p) noexcept {
  return {static_cast<int32_t>(plugin_fields::FloatBits(p.scale)), p.has_write,
          p.cache_token_major};
}

inline bool DsaSparseAttentionPluginFromFields(
    const nvinfer1::PluginFieldCollection* fields,
    DsaSparseAttentionPluginParams* p) noexcept {
  std::array<int32_t, 3> values;
  if (!p || !dsa_internal::ReadFields<3, 2>(
                fields, dsa_internal::kAttentionFields, values) ||
      (values[1] != 0 && values[1] != 1) ||
      (values[2] != 0 && values[2] != 1)) {
    return false;
  }
  *p = {plugin_fields::BitsFloat(values[0]), values[1] != 0, values[2] != 0};
  return true;
}

// The kernel widens selected rows to FP32, so it need not materialize an
// FP32 cache. It takes one type for both caches. Keep model casts for mixed
// inputs and for narrowing conversions, which can change the values read.
inline nvinfer1::DataType DsaSparseAttentionReadType(
    nvinfer1::DataType model, nvinfer1::DataType key,
    nvinfer1::DataType value) noexcept {
  if (model == nvinfer1::DataType::kFLOAT && key == value &&
      plugin_fields::IsActivationType(key)) {
    return key;
  }
  return model;
}

inline int32_t DsaSparseAttentionPluginNumInputs(
    const DsaSparseAttentionPluginParams& p) noexcept {
  return p.has_write ? 7 : 5;
}

inline bool DsaSparseAttentionPluginOutputTypes(
    const DsaSparseAttentionPluginParams& p, const nvinfer1::DataType* in,
    int32_t n_in, nvinfer1::DataType* out, int32_t n_out) noexcept {
  if (!in || !out || n_in != DsaSparseAttentionPluginNumInputs(p) ||
      n_out != (p.has_write ? 3 : 1)) {
    return false;
  }
  for (int i = 0; i < n_in; ++i) {
    if (!dsa_internal::InputType(p, in, i)) return false;
  }
  for (int i = 0; i < n_out; ++i) out[i] = in[i];
  return true;
}

inline bool DsaSparseAttentionPluginResolve(
    const DsaSparseAttentionPluginParams& p,
    const nvinfer1::PluginTensorDesc* in, int32_t n_in,
    LiteRtNvidiaDsaAttentionParams* launch) noexcept {
  using dsa_internal::Shape;
  if (!launch || n_in != DsaSparseAttentionPluginNumInputs(p) ||
      !dsa_internal::ValidInputs(p, in, n_in) || in[0].dims.nbDims != 4 ||
      in[1].dims.nbDims != 4 || in[3].dims.nbDims != 3) {
    return false;
  }
  const auto* q = in[0].dims.d;
  const int b = q[0], t = q[1], h = q[2], d = q[3];
  const int g = p.cache_token_major ? 1 : in[1].dims.d[1];
  const int len = p.cache_token_major ? in[1].dims.d[1] : in[1].dims.d[2];
  const int k = in[3].dims.d[2];
  const int64_t d1 = p.cache_token_major ? len : g;
  const int64_t d2 = p.cache_token_major ? 1 : len;
  const bool int8 = in[1].type == nvinfer1::DataType::kINT8;
  const int64_t width = int64_t{d} + (int8 ? kLiteRtNvidiaDsaInt8RowPad : 0);
  if (!Shape(in[1].dims, {b, d1, d2, width}) ||
      !Shape(in[2].dims, {b, d1, d2, width}) || !Shape(in[3].dims, {b, t, k}) ||
      !dsa_internal::SingleValue(in[4].dims) ||
      (p.has_write && (!Shape(in[5].dims, {b, t, g, d}) ||
                       !Shape(in[6].dims, {b, t, g, d})))) {
    return false;
  }
  *launch = {b, t, h, g, d, len, k, dsa_internal::KernelType(in[0].type),
             dsa_internal::KernelType(in[1].type), p.has_write, p.scale};
  return LiteRtNvidiaDsaAttentionSupports(launch);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DSA_PLUGIN_H_
