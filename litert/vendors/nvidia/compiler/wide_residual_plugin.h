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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WIDE_RESIDUAL_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WIDE_RESIDUAL_PLUGIN_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/wide_residual.h"

namespace litert::nvidia {

// The odml.wide_residual_read composite as one plugin
// (trtllm/wide_residual.h), with A one of FP32, FP16 and BF16:
//   inputs  streams A [.., C, D], norm_w FP32 [D]
//   output  out A [.., D]
// Every leading dim of streams counts rows. The read weights of the C
// streams are fields, not a tensor.
struct WideResidualReadPluginParams {
  int32_t streams = 0, dim = 0;
  float eps = 1e-5f;
  std::array<float, 8> read_w{};
};

// The odml.wide_residual_write composite as one plugin:
//   inputs  streams A [.., C, D], update A [.., D]
//   output  streams' A like streams
// The kernel reads every value before it writes it, so the output may be
// bound to the buffer of streams. The retention and write weights of the C
// streams are fields.
struct WideResidualWritePluginParams {
  int32_t streams = 0, dim = 0;
  std::array<float, 8> ret_w{}, write_w{};
};

// Null for params the kernels do not support.
nvinfer1::IPluginV3* CreateWideResidualReadPlugin(
    const WideResidualReadPluginParams& params) noexcept;
nvinfer1::IPluginV3* CreateWideResidualWritePlugin(
    const WideResidualWritePluginParams& params) noexcept;

// Forces this translation unit to link so its plugin creators register.
void EnsureWideResidualPluginsRegistered() noexcept;

// What the plugins decide on the host, free of any TensorRT library call:
// their fields, their types and the launches of their kernels from their
// tensors.

inline constexpr char kWideResidualReadPluginName[] =
    "LiteRtNvidiaWideResidualRead";
inline constexpr char kWideResidualWritePluginName[] =
    "LiteRtNvidiaWideResidualWrite";

// The fields, all INT32; the floats travel as their bits.
inline constexpr std::array<const char*, 11> kWideResidualReadPluginFieldNames =
    {"streams",      "dim",          "eps_bits",     "read_w0_bits",
     "read_w1_bits", "read_w2_bits", "read_w3_bits", "read_w4_bits",
     "read_w5_bits", "read_w6_bits", "read_w7_bits"};
inline constexpr std::array<const char*, 18>
    kWideResidualWritePluginFieldNames = {
        "streams",       "dim",           "ret_w0_bits",   "ret_w1_bits",
        "ret_w2_bits",   "ret_w3_bits",   "ret_w4_bits",   "ret_w5_bits",
        "ret_w6_bits",   "ret_w7_bits",   "write_w0_bits", "write_w1_bits",
        "write_w2_bits", "write_w3_bits", "write_w4_bits", "write_w5_bits",
        "write_w6_bits", "write_w7_bits"};

namespace wide_residual_plugin_internal {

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

// The activation type of `type`, or -1.
inline int32_t ActivationType(nvinfer1::DataType type) noexcept {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
      return kLiteRtNvidiaWideResidualFloat32;
    case nvinfer1::DataType::kHALF:
      return kLiteRtNvidiaWideResidualFloat16;
    case nvinfer1::DataType::kBF16:
      return kLiteRtNvidiaWideResidualBFloat16;
    default:
      return -1;
  }
}

// The rows of static `streams` dims [.., streams, dim]: the product of the
// leading dims, at least one of them; -1 for anything else.
inline int64_t Rows(const nvinfer1::Dims& dims, int32_t streams,
                    int32_t dim) noexcept {
  if (dims.nbDims < 3 || dims.nbDims > nvinfer1::Dims::MAX_DIMS ||
      dims.d[dims.nbDims - 2] != streams || dims.d[dims.nbDims - 1] != dim) {
    return -1;
  }
  int64_t rows = 1;
  for (int32_t i = 0; i < dims.nbDims - 2; ++i) {
    if (dims.d[i] < 1 || dims.d[i] > INT32_MAX) return -1;
    rows *= dims.d[i];
    if (rows > INT32_MAX) return -1;
  }
  return rows;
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

}  // namespace wide_residual_plugin_internal

// --- odml.wide_residual_read ---

inline std::array<int32_t, 11> WideResidualReadPluginToFields(
    const WideResidualReadPluginParams& params) noexcept {
  using wide_residual_plugin_internal::FloatBits;
  std::array<int32_t, 11> values{};
  values[0] = params.streams;
  values[1] = params.dim;
  values[2] = FloatBits(params.eps);
  for (int s = 0; s < 8; ++s) values[3 + s] = FloatBits(params.read_w[s]);
  return values;
}

// False for a null collection or a missing, repeated or mistyped field.
inline bool WideResidualReadPluginFromFields(
    const nvinfer1::PluginFieldCollection* fields,
    WideResidualReadPluginParams* params) noexcept {
  using wide_residual_plugin_internal::BitsFloat;
  std::array<int32_t, 11> values{};
  if (params == nullptr ||
      !wide_residual_plugin_internal::ReadFields(
          fields, kWideResidualReadPluginFieldNames, &values)) {
    return false;
  }
  params->streams = values[0];
  params->dim = values[1];
  params->eps = BitsFloat(values[2]);
  for (int s = 0; s < 8; ++s) params->read_w[s] = BitsFloat(values[3 + s]);
  return true;
}

inline int32_t WideResidualReadPluginNumInputs(
    const WideResidualReadPluginParams& params) noexcept {
  static_cast<void>(params);
  return 2;
}

// The output's type from the types of the inputs; false for types the plugin
// does not take.
inline bool WideResidualReadPluginOutputTypes(
    const WideResidualReadPluginParams& params, const nvinfer1::DataType* in,
    int32_t n_in, nvinfer1::DataType* out, int32_t n_out) noexcept {
  if (in == nullptr || out == nullptr || n_out != 1 ||
      n_in != WideResidualReadPluginNumInputs(params) ||
      wide_residual_plugin_internal::ActivationType(in[0]) < 0 ||
      in[1] != nvinfer1::DataType::kFLOAT) {
    return false;
  }
  out[0] = in[0];
  return true;
}

// The kernel's launch params from the inputs' ranks, dims, types and formats;
// false for anything but the contract above or for a launch the kernel does
// not support.
inline bool WideResidualReadPluginResolve(
    const WideResidualReadPluginParams& params,
    const nvinfer1::PluginTensorDesc* in, int32_t n_in,
    LiteRtNvidiaWideResidualParams* launch) noexcept {
  namespace internal = wide_residual_plugin_internal;
  if (in == nullptr || launch == nullptr ||
      n_in != WideResidualReadPluginNumInputs(params) ||
      in[0].format != nvinfer1::TensorFormat::kLINEAR ||
      in[1].format != nvinfer1::TensorFormat::kLINEAR ||
      internal::ActivationType(in[0].type) < 0 ||
      in[1].type != nvinfer1::DataType::kFLOAT || params.streams < 1 ||
      params.dim < 1) {
    return false;
  }
  const int64_t rows = internal::Rows(in[0].dims, params.streams, params.dim);
  if (rows < 1 || internal::Elements(in[1].dims) != params.dim) return false;
  *launch = {};
  launch->rows = static_cast<int32_t>(rows);
  launch->streams = params.streams;
  launch->dim = params.dim;
  launch->act_type = internal::ActivationType(in[0].type);
  launch->eps = params.eps;
  for (int s = 0; s < 8; ++s) launch->w0[s] = params.read_w[s];
  return LiteRtNvidiaWideResidualSupports(launch);
}

// --- odml.wide_residual_write ---

inline std::array<int32_t, 18> WideResidualWritePluginToFields(
    const WideResidualWritePluginParams& params) noexcept {
  using wide_residual_plugin_internal::FloatBits;
  std::array<int32_t, 18> values{};
  values[0] = params.streams;
  values[1] = params.dim;
  for (int s = 0; s < 8; ++s) {
    values[2 + s] = FloatBits(params.ret_w[s]);
    values[10 + s] = FloatBits(params.write_w[s]);
  }
  return values;
}

// False for a null collection or a missing, repeated or mistyped field.
inline bool WideResidualWritePluginFromFields(
    const nvinfer1::PluginFieldCollection* fields,
    WideResidualWritePluginParams* params) noexcept {
  using wide_residual_plugin_internal::BitsFloat;
  std::array<int32_t, 18> values{};
  if (params == nullptr ||
      !wide_residual_plugin_internal::ReadFields(
          fields, kWideResidualWritePluginFieldNames, &values)) {
    return false;
  }
  params->streams = values[0];
  params->dim = values[1];
  for (int s = 0; s < 8; ++s) {
    params->ret_w[s] = BitsFloat(values[2 + s]);
    params->write_w[s] = BitsFloat(values[10 + s]);
  }
  return true;
}

inline int32_t WideResidualWritePluginNumInputs(
    const WideResidualWritePluginParams& params) noexcept {
  static_cast<void>(params);
  return 2;
}

inline bool WideResidualWritePluginOutputTypes(
    const WideResidualWritePluginParams& params, const nvinfer1::DataType* in,
    int32_t n_in, nvinfer1::DataType* out, int32_t n_out) noexcept {
  if (in == nullptr || out == nullptr || n_out != 1 ||
      n_in != WideResidualWritePluginNumInputs(params) ||
      wide_residual_plugin_internal::ActivationType(in[0]) < 0 ||
      in[1] != in[0]) {
    return false;
  }
  out[0] = in[0];
  return true;
}

inline bool WideResidualWritePluginResolve(
    const WideResidualWritePluginParams& params,
    const nvinfer1::PluginTensorDesc* in, int32_t n_in,
    LiteRtNvidiaWideResidualParams* launch) noexcept {
  namespace internal = wide_residual_plugin_internal;
  if (in == nullptr || launch == nullptr ||
      n_in != WideResidualWritePluginNumInputs(params) ||
      in[0].format != nvinfer1::TensorFormat::kLINEAR ||
      in[1].format != nvinfer1::TensorFormat::kLINEAR ||
      internal::ActivationType(in[0].type) < 0 || in[1].type != in[0].type ||
      params.streams < 1 || params.dim < 1) {
    return false;
  }
  const nvinfer1::Dims& streams = in[0].dims;
  const nvinfer1::Dims& update = in[1].dims;
  const int64_t rows = internal::Rows(streams, params.streams, params.dim);
  // The update: the leading dims of streams, then dim.
  if (rows < 1 || update.nbDims != streams.nbDims - 1 ||
      update.d[update.nbDims - 1] != params.dim) {
    return false;
  }
  for (int32_t i = 0; i < update.nbDims - 1; ++i) {
    if (update.d[i] != streams.d[i]) return false;
  }
  *launch = {};
  launch->rows = static_cast<int32_t>(rows);
  launch->streams = params.streams;
  launch->dim = params.dim;
  launch->act_type = internal::ActivationType(in[0].type);
  for (int s = 0; s < 8; ++s) {
    launch->w0[s] = params.ret_w[s];
    launch->w1[s] = params.write_w[s];
  }
  return LiteRtNvidiaWideResidualSupports(launch);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WIDE_RESIDUAL_PLUGIN_H_
