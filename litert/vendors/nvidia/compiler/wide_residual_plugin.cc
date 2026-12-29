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

#include "litert/vendors/nvidia/compiler/wide_residual_plugin.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/wide_residual.h"

namespace litert::nvidia {
namespace {

constexpr int kReadFields = 11;
constexpr int kWriteFields = 18;
constexpr int kInputs = 2;

template <int kCount>
plugin_fields::IntFields<kCount> MakeFields(
    const std::array<const char*, kCount>& names,
    const std::array<int32_t, kCount>& values) noexcept {
  plugin_fields::IntFields<kCount> fields(names);
  for (int i = 0; i < kCount; ++i) fields[i] = values[i];
  return fields;
}

// `descs` with the largest dims the inputs take: their own when static, else
// the profile's.
void Largest(const nvinfer1::DynamicPluginTensorDesc* inputs,
             nvinfer1::PluginTensorDesc (&descs)[kInputs]) noexcept {
  for (int i = 0; i < kInputs; ++i) {
    descs[i] = inputs[i].desc;
    for (int32_t d = 0; d < inputs[i].desc.dims.nbDims; ++d) {
      if (inputs[i].desc.dims.d[d] < 0) {
        descs[i].dims = inputs[i].max;
        break;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// odml.wide_residual_read
// ---------------------------------------------------------------------------

class WideResidualReadPlugin final
    : public plugin_fields::PluginBase<kReadFields> {
 public:
  explicit WideResidualReadPlugin(
      const WideResidualReadPluginParams& params) noexcept
      : PluginBase(
            MakeFields<kReadFields>(kWideResidualReadPluginFieldNames,
                                    WideResidualReadPluginToFields(params))),
        params_(params) {}

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) WideResidualReadPlugin(params_);
  }
  const char* getPluginName() const noexcept override {
    return kWideResidualReadPluginName;
  }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    return WideResidualReadPluginOutputTypes(params_, input_types, num_inputs,
                                             output_types, num_outputs)
               ? 0
               : 1;
  }

  // The streams and the output share a type; the norm weights are FP32.
  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != kInputs || num_outputs != 1 ||
        position < 0 || position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::PluginTensorDesc& desc = in_out[position].desc;
    if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
    if (position == 0) return plugin_fields::IsActivationType(desc.type);
    if (position == 1) return desc.type == nvinfer1::DataType::kFLOAT;
    return desc.type == in_out[0].desc.type;
  }

  // streams [.., C, D] -> [.., D].
  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != kInputs ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims < 3) {
      return 1;
    }
    const int32_t rank = inputs[0].nbDims;
    outputs[0].nbDims = rank - 1;
    for (int32_t i = 0; i < rank - 2; ++i) outputs[0].d[i] = inputs[0].d[i];
    outputs[0].d[rank - 2] = inputs[0].d[rank - 1];
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != kInputs ||
        num_outputs != 1) {
      return 1;
    }
    nvinfer1::PluginTensorDesc largest[kInputs];
    Largest(inputs, largest);
    LiteRtNvidiaWideResidualParams launch;
    return WideResidualReadPluginResolve(params_, largest, kInputs, &launch)
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (outputs == nullptr || num_outputs != 1) return 1;
    LiteRtNvidiaWideResidualParams launch;
    return WideResidualReadPluginResolve(params_, inputs, num_inputs, &launch)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return 0;
  }

  // One kernel launch, a function of the shapes and the fields alone.
  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    LiteRtNvidiaWideResidualParams launch;
    if (!WideResidualReadPluginResolve(params_, input_desc, kInputs, &launch)) {
      return 1;
    }
    return plugin_fields::Report(
        kWideResidualReadPluginName,
        LiteRtNvidiaLaunchWideResidualRead(&launch, inputs[0],
                                           static_cast<const float*>(inputs[1]),
                                           outputs[0], stream));
  }

 protected:
  int32_t NumInputs() const noexcept override { return kInputs; }

 private:
  WideResidualReadPluginParams params_;
};

class WideResidualReadPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  WideResidualReadPluginCreator() noexcept
      : fields_(kWideResidualReadPluginFieldNames) {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    WideResidualReadPluginParams params;
    if (!WideResidualReadPluginFromFields(fields, &params)) return nullptr;
    return CreateWideResidualReadPlugin(params);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  const char* getPluginName() const noexcept override {
    return kWideResidualReadPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return plugin_fields::kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return plugin_fields::kPluginNamespace;
  }

 private:
  plugin_fields::IntFields<kReadFields> fields_;
};

// ---------------------------------------------------------------------------
// odml.wide_residual_write
// ---------------------------------------------------------------------------

class WideResidualWritePlugin final
    : public plugin_fields::PluginBase<kWriteFields> {
 public:
  explicit WideResidualWritePlugin(
      const WideResidualWritePluginParams& params) noexcept
      : PluginBase(
            MakeFields<kWriteFields>(kWideResidualWritePluginFieldNames,
                                     WideResidualWritePluginToFields(params))),
        params_(params) {}

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) WideResidualWritePlugin(params_);
  }
  const char* getPluginName() const noexcept override {
    return kWideResidualWritePluginName;
  }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    return WideResidualWritePluginOutputTypes(params_, input_types, num_inputs,
                                              output_types, num_outputs)
               ? 0
               : 1;
  }

  // The streams, the update and the output share a type.
  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != kInputs || num_outputs != 1 ||
        position < 0 || position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::PluginTensorDesc& desc = in_out[position].desc;
    if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
    if (position == 0) return plugin_fields::IsActivationType(desc.type);
    return desc.type == in_out[0].desc.type;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != kInputs ||
        num_shape_inputs != 0 || num_outputs != 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != kInputs ||
        num_outputs != 1) {
      return 1;
    }
    nvinfer1::PluginTensorDesc largest[kInputs];
    Largest(inputs, largest);
    LiteRtNvidiaWideResidualParams launch;
    return WideResidualWritePluginResolve(params_, largest, kInputs, &launch)
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (outputs == nullptr || num_outputs != 1) return 1;
    LiteRtNvidiaWideResidualParams launch;
    return WideResidualWritePluginResolve(params_, inputs, num_inputs, &launch)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return 0;
  }

  // One kernel launch, a function of the shapes and the fields alone. The
  // output may be the buffer of streams.
  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    LiteRtNvidiaWideResidualParams launch;
    if (!WideResidualWritePluginResolve(params_, input_desc, kInputs,
                                        &launch)) {
      return 1;
    }
    return plugin_fields::Report(
        kWideResidualWritePluginName,
        LiteRtNvidiaLaunchWideResidualWrite(&launch, inputs[0], inputs[1],
                                            outputs[0], stream));
  }

 protected:
  int32_t NumInputs() const noexcept override { return kInputs; }

 private:
  WideResidualWritePluginParams params_;
};

class WideResidualWritePluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  WideResidualWritePluginCreator() noexcept
      : fields_(kWideResidualWritePluginFieldNames) {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    WideResidualWritePluginParams params;
    if (!WideResidualWritePluginFromFields(fields, &params)) return nullptr;
    return CreateWideResidualWritePlugin(params);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  const char* getPluginName() const noexcept override {
    return kWideResidualWritePluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return plugin_fields::kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return plugin_fields::kPluginNamespace;
  }

 private:
  plugin_fields::IntFields<kWriteFields> fields_;
};

}  // namespace

nvinfer1::IPluginV3* CreateWideResidualReadPlugin(
    const WideResidualReadPluginParams& params) noexcept {
  // The fields alone, over one row of FP32: the shapes come with the tensors.
  LiteRtNvidiaWideResidualParams check{};
  check.rows = 1;
  check.streams = params.streams;
  check.dim = params.dim;
  check.act_type = kLiteRtNvidiaWideResidualFloat32;
  check.eps = params.eps;
  for (int s = 0; s < 8; ++s) check.w0[s] = params.read_w[s];
  if (!LiteRtNvidiaWideResidualSupports(&check)) return nullptr;
  return new (std::nothrow) WideResidualReadPlugin(params);
}

nvinfer1::IPluginV3* CreateWideResidualWritePlugin(
    const WideResidualWritePluginParams& params) noexcept {
  LiteRtNvidiaWideResidualParams check{};
  check.rows = 1;
  check.streams = params.streams;
  check.dim = params.dim;
  check.act_type = kLiteRtNvidiaWideResidualFloat32;
  for (int s = 0; s < 8; ++s) {
    check.w0[s] = params.ret_w[s];
    check.w1[s] = params.write_w[s];
  }
  if (!LiteRtNvidiaWideResidualSupports(&check)) return nullptr;
  return new (std::nothrow) WideResidualWritePlugin(params);
}

void EnsureWideResidualPluginsRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(WideResidualReadPluginCreator);
REGISTER_TENSORRT_PLUGIN(WideResidualWritePluginCreator);

}  // namespace litert::nvidia
