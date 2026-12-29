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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GDP3_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GDP3_PLUGIN_H_

#include <array>
#include <cstdint>
#include <cstring>

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/gdp3_block.h"

namespace litert::nvidia {

// The odml.gdp3_block composite as one plugin (trtllm/gdp3_block.h), with A
// one of FP32, FP16 and BF16:
//   inputs  conv_out A [B, T, H * (Dk + R * (Dk + Dv))], alpha A [B, T, H],
//           beta A [B, T, R * H], z_gate A [B, T, H * Dv], a_neg_exp FP32
//           [H], dt_bias FP32 [H], o_norm FP32 [H * Dv], state FP32
//           [B, H, Dv, Dk], then INT32 valid length (one element) when
//           has_valid_len
//   outputs out A [B, T, H * Dv], state' FP32 like state
// The runtime binds the state's input and output to one buffer; the kernel
// reads the whole state before it writes any of it, so both ways work.
struct Gdp3PluginParams {
  int32_t heads = 0, key_dim = 0, value_dim = 0, householder = 0;
  float l2_eps = 1e-6f, rms_eps = 1e-5f, decay_min = 0.0f;
  bool has_valid_len = false;
};

// Null for params the kernel does not support.
nvinfer1::IPluginV3* CreateGdp3BlockPlugin(
    const Gdp3PluginParams& params) noexcept;

// Forces this translation unit to link so its plugin creator registers.
void EnsureGdp3PluginRegistered() noexcept;

// What the plugin decides on the host, free of any TensorRT library call:
// its fields, its types and the launch of its kernel from its tensors.

inline constexpr char kGdp3PluginName[] = "LiteRtNvidiaGdp3Block";

// The fields, all INT32; the floats travel as their bits.
inline constexpr std::array<const char*, 8> kGdp3PluginFieldNames = {
    "heads",       "key_dim",      "value_dim",      "householder",
    "l2_eps_bits", "rms_eps_bits", "decay_min_bits", "has_valid_len"};

namespace gdp3_plugin_internal {

inline int32_t FloatBits(float value) noexcept {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline float BitsFloat(int32_t bits) noexcept {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// Every name once, as one INT32: false otherwise.
template <size_t kCount>
bool ReadFields(const nvinfer1::PluginFieldCollection* fields,
                const std::array<const char*, kCount>& names,
                std::array<int32_t, kCount>* values) noexcept {
  if (fields == nullptr || values == nullptr || fields->nbFields < 0 ||
      (fields->nbFields > 0 && fields->fields == nullptr)) {
    return false;
  }
  std::array<bool, kCount> seen{};
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    const nvinfer1::PluginField& field = fields->fields[i];
    if (field.name == nullptr) continue;
    for (size_t j = 0; j < kCount; ++j) {
      if (std::strcmp(field.name, names[j]) != 0) continue;
      if (seen[j] || field.data == nullptr || field.length != 1 ||
          field.type != nvinfer1::PluginFieldType::kINT32) {
        return false;
      }
      (*values)[j] = *static_cast<const int32_t*>(field.data);
      seen[j] = true;
    }
  }
  for (const bool found : seen) {
    if (!found) return false;
  }
  return true;
}

inline bool IsActivationType(nvinfer1::DataType type) noexcept {
  return type == nvinfer1::DataType::kFLOAT ||
         type == nvinfer1::DataType::kHALF || type == nvinfer1::DataType::kBF16;
}

// Whether `dims` is exactly the `rank` sizes of `sizes`.
inline bool DimsAre(const nvinfer1::Dims& dims, int32_t rank,
                    const int64_t* sizes) noexcept {
  if (dims.nbDims != rank) return false;
  for (int32_t i = 0; i < rank; ++i) {
    if (dims.d[i] != sizes[i]) return false;
  }
  return true;
}

// The elements of static `dims` of rank 1 and up; -1 otherwise.
inline int64_t Elements(const nvinfer1::Dims& dims) noexcept {
  if (dims.nbDims < 1 || dims.nbDims > nvinfer1::Dims::MAX_DIMS) return -1;
  int64_t count = 1;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 1) return -1;
    count *= dims.d[i];
  }
  return count;
}

}  // namespace gdp3_plugin_internal

inline std::array<int32_t, 8> Gdp3PluginToFields(
    const Gdp3PluginParams& params) noexcept {
  using gdp3_plugin_internal::FloatBits;
  return {params.heads,
          params.key_dim,
          params.value_dim,
          params.householder,
          FloatBits(params.l2_eps),
          FloatBits(params.rms_eps),
          FloatBits(params.decay_min),
          params.has_valid_len ? 1 : 0};
}

// False for a null collection or a missing, repeated or mistyped field.
inline bool Gdp3PluginFromFields(const nvinfer1::PluginFieldCollection* fields,
                                 Gdp3PluginParams* params) noexcept {
  using gdp3_plugin_internal::BitsFloat;
  std::array<int32_t, 8> values{};
  if (params == nullptr || !gdp3_plugin_internal::ReadFields(
                               fields, kGdp3PluginFieldNames, &values)) {
    return false;
  }
  params->heads = values[0];
  params->key_dim = values[1];
  params->value_dim = values[2];
  params->householder = values[3];
  params->l2_eps = BitsFloat(values[4]);
  params->rms_eps = BitsFloat(values[5]);
  params->decay_min = BitsFloat(values[6]);
  params->has_valid_len = values[7] != 0;
  return true;
}

inline int32_t Gdp3PluginNumInputs(const Gdp3PluginParams& params) noexcept {
  return params.has_valid_len ? 9 : 8;
}

// The types of the two outputs from the types of the inputs; false for types
// the plugin does not take.
inline bool Gdp3PluginOutputTypes(const Gdp3PluginParams& params,
                                  const nvinfer1::DataType* in, int32_t n_in,
                                  nvinfer1::DataType* out,
                                  int32_t n_out) noexcept {
  if (in == nullptr || out == nullptr || n_out != 2 ||
      n_in != Gdp3PluginNumInputs(params) ||
      !gdp3_plugin_internal::IsActivationType(in[0])) {
    return false;
  }
  for (int32_t i = 1; i < 4; ++i) {
    if (in[i] != in[0]) return false;
  }
  for (int32_t i = 4; i < 8; ++i) {
    if (in[i] != nvinfer1::DataType::kFLOAT) return false;
  }
  if (params.has_valid_len && in[8] != nvinfer1::DataType::kINT32) {
    return false;
  }
  out[0] = in[0];
  out[1] = nvinfer1::DataType::kFLOAT;
  return true;
}

// The kernel's launch params from the inputs' ranks, dims, types and formats;
// false for anything but the contract above or for a launch the kernel does
// not support.
inline bool Gdp3PluginResolve(const Gdp3PluginParams& params,
                              const nvinfer1::PluginTensorDesc* in,
                              int32_t n_in,
                              LiteRtNvidiaGdp3Params* launch) noexcept {
  using gdp3_plugin_internal::DimsAre;
  using gdp3_plugin_internal::Elements;
  if (in == nullptr || launch == nullptr ||
      n_in != Gdp3PluginNumInputs(params)) {
    return false;
  }
  nvinfer1::DataType types[9];
  for (int32_t i = 0; i < n_in; ++i) {
    if (in[i].format != nvinfer1::TensorFormat::kLINEAR) return false;
    types[i] = in[i].type;
  }
  nvinfer1::DataType out_types[2];
  if (!Gdp3PluginOutputTypes(params, types, n_in, out_types, 2)) return false;
  if (params.heads < 1 || params.key_dim < 1 || params.value_dim < 1 ||
      params.householder < 1) {
    return false;
  }
  const nvinfer1::Dims& conv = in[0].dims;
  if (conv.nbDims != 3 || conv.d[0] < 1 || conv.d[1] < 1 ||
      conv.d[0] > INT32_MAX || conv.d[1] > INT32_MAX) {
    return false;
  }
  const int64_t batch = conv.d[0], tokens = conv.d[1];
  const int64_t heads = params.heads, keys = params.key_dim;
  const int64_t values = params.value_dim, updates = params.householder;
  const int64_t conv_dims[3] = {batch, tokens,
                                heads * (keys + updates * (keys + values))};
  const int64_t alpha_dims[3] = {batch, tokens, heads};
  const int64_t beta_dims[3] = {batch, tokens, updates * heads};
  const int64_t z_dims[3] = {batch, tokens, heads * values};
  const int64_t state_dims[4] = {batch, heads, values, keys};
  if (!DimsAre(in[0].dims, 3, conv_dims) ||
      !DimsAre(in[1].dims, 3, alpha_dims) ||
      !DimsAre(in[2].dims, 3, beta_dims) || !DimsAre(in[3].dims, 3, z_dims) ||
      Elements(in[4].dims) != heads || Elements(in[5].dims) != heads ||
      Elements(in[6].dims) != heads * values ||
      !DimsAre(in[7].dims, 4, state_dims)) {
    return false;
  }
  // The valid length: one element, of any rank.
  if (params.has_valid_len && in[8].dims.nbDims != 0 &&
      Elements(in[8].dims) != 1) {
    return false;
  }
  *launch = {};
  launch->batch = static_cast<int32_t>(batch);
  launch->tokens = static_cast<int32_t>(tokens);
  launch->heads = params.heads;
  launch->key_dim = params.key_dim;
  launch->value_dim = params.value_dim;
  launch->householder = params.householder;
  launch->act_type =
      types[0] == nvinfer1::DataType::kFLOAT
          ? kLiteRtNvidiaGdp3Float32
          : (types[0] == nvinfer1::DataType::kHALF ? kLiteRtNvidiaGdp3Float16
                                                   : kLiteRtNvidiaGdp3BFloat16);
  launch->l2_eps = params.l2_eps;
  launch->rms_eps = params.rms_eps;
  launch->decay_min = params.decay_min;
  return LiteRtNvidiaGdp3Supports(launch);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GDP3_PLUGIN_H_
