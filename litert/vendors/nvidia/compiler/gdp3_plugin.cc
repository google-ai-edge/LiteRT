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

#include "litert/vendors/nvidia/compiler/gdp3_plugin.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/gdp3_block.h"

namespace litert::nvidia {
namespace {

constexpr int kFields = 8;
constexpr int kMaxInputs = 9;
constexpr int kStateInput = 7;
constexpr int kValidLenInput = 8;
using Fields = plugin_fields::IntFields<kFields>;

// The largest dims a tensor takes: its own when static, else the profile's.
nvinfer1::Dims LargestDims(
    const nvinfer1::DynamicPluginTensorDesc& tensor) noexcept {
  for (int32_t i = 0; i < tensor.desc.dims.nbDims; ++i) {
    if (tensor.desc.dims.d[i] < 0) return tensor.max;
  }
  return tensor.desc.dims;
}

Fields MakeFields(const Gdp3PluginParams& params) noexcept {
  Fields fields(kGdp3PluginFieldNames);
  const std::array<int32_t, kFields> values = Gdp3PluginToFields(params);
  for (int i = 0; i < kFields; ++i) fields[i] = values[i];
  return fields;
}

class Gdp3BlockPlugin final : public plugin_fields::PluginBase<kFields> {
 public:
  explicit Gdp3BlockPlugin(const Gdp3PluginParams& params) noexcept
      : PluginBase(MakeFields(params)), params_(params) {}

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) Gdp3BlockPlugin(params_);
  }
  const char* getPluginName() const noexcept override {
    return kGdp3PluginName;
  }
  int32_t getNbOutputs() const noexcept override { return 2; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    return Gdp3PluginOutputTypes(params_, input_types, num_inputs, output_types,
                                 num_outputs)
               ? 0
               : 1;
  }

  // The activations and `out` share input 0's type; the constants and both
  // states are FP32, the valid length INT32.
  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() || num_outputs != 2 ||
        position < 0 || position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::PluginTensorDesc& desc = in_out[position].desc;
    if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
    if (position == 0) return plugin_fields::IsActivationType(desc.type);
    if (position < 4 || position == num_inputs) {
      return desc.type == in_out[0].desc.type;
    }
    if (params_.has_valid_len && position == kValidLenInput) {
      return desc.type == nvinfer1::DataType::kINT32;
    }
    return desc.type == nvinfer1::DataType::kFLOAT;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != 2 || inputs[0].nbDims != 3) {
      return 1;
    }
    // conv_out's rows, of every head's values; the state as it came.
    outputs[0] = inputs[0];
    outputs[0].d[2] = expr_builder.constant(params_.heads * params_.value_dim);
    outputs[1] = inputs[kStateInput];
    return outputs[0].d[2] != nullptr ? 0 : 1;
  }

  // The largest shapes of the profile must be ones the kernel takes.
  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_outputs != 2) {
      return 1;
    }
    nvinfer1::PluginTensorDesc largest[kMaxInputs];
    for (int32_t i = 0; i < num_inputs; ++i) {
      largest[i] = inputs[i].desc;
      largest[i].dims = LargestDims(inputs[i]);
    }
    LiteRtNvidiaGdp3Params launch;
    return Gdp3PluginResolve(params_, largest, num_inputs, &launch) ? 0 : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (outputs == nullptr || num_outputs != 2) return 1;
    LiteRtNvidiaGdp3Params launch;
    return Gdp3PluginResolve(params_, inputs, num_inputs, &launch) ? 0 : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return LiteRtNvidiaGdp3WorkspaceBytes(nullptr);
  }

  // One kernel launch: nothing here depends on anything but the shapes and
  // the fields, and the valid length is read on the device.
  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    LiteRtNvidiaGdp3Params launch;
    if (!Gdp3PluginResolve(params_, input_desc, NumInputs(), &launch)) {
      return 1;
    }
    return plugin_fields::Report(
        kGdp3PluginName,
        LiteRtNvidiaLaunchGdp3Block(
            &launch, inputs[0], inputs[1], inputs[2], inputs[3],
            static_cast<const float*>(inputs[4]),
            static_cast<const float*>(inputs[5]),
            static_cast<const float*>(inputs[6]),
            static_cast<const float*>(inputs[kStateInput]),
            params_.has_valid_len
                ? static_cast<const int32_t*>(inputs[kValidLenInput])
                : nullptr,
            outputs[0], static_cast<float*>(outputs[1]), stream));
  }

 protected:
  int32_t NumInputs() const noexcept override {
    return Gdp3PluginNumInputs(params_);
  }

 private:
  Gdp3PluginParams params_;
};

class Gdp3BlockPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  Gdp3BlockPluginCreator() noexcept : fields_(kGdp3PluginFieldNames) {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    Gdp3PluginParams params;
    if (!Gdp3PluginFromFields(fields, &params)) return nullptr;
    return CreateGdp3BlockPlugin(params);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  const char* getPluginName() const noexcept override {
    return kGdp3PluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return plugin_fields::kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return plugin_fields::kPluginNamespace;
  }

 private:
  Fields fields_;
};

}  // namespace

nvinfer1::IPluginV3* CreateGdp3BlockPlugin(
    const Gdp3PluginParams& params) noexcept {
  // The fields alone, over one row of FP32: the shapes come with the tensors.
  LiteRtNvidiaGdp3Params check{};
  check.batch = 1;
  check.tokens = 1;
  check.heads = params.heads;
  check.key_dim = params.key_dim;
  check.value_dim = params.value_dim;
  check.householder = params.householder;
  check.act_type = kLiteRtNvidiaGdp3Float32;
  check.l2_eps = params.l2_eps;
  check.rms_eps = params.rms_eps;
  check.decay_min = params.decay_min;
  if (!LiteRtNvidiaGdp3Supports(&check)) return nullptr;
  return new (std::nothrow) Gdp3BlockPlugin(params);
}

void EnsureGdp3PluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(Gdp3BlockPluginCreator);

}  // namespace litert::nvidia
