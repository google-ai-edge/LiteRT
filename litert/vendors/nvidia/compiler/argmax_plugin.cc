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

#include "litert/vendors/nvidia/compiler/argmax_plugin.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/dispatch/greedy_sampler_kernel.h"
#include "NvInferRuntime.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaArgMax";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
// CUDA gridDim.y limit for LiteRtNvidiaLaunchF32ArgMaxRows.
constexpr int64_t kMaxArgMaxRows = 65535;

bool ExtractShape(const nvinfer1::PluginTensorDesc& input_desc,
                  const nvinfer1::PluginTensorDesc& output_desc, size_t* rows,
                  size_t* count) noexcept {
  if (rows == nullptr || count == nullptr ||
      input_desc.type != nvinfer1::DataType::kFLOAT ||
      input_desc.format != nvinfer1::TensorFormat::kLINEAR ||
      output_desc.type != nvinfer1::DataType::kINT32 ||
      output_desc.format != nvinfer1::TensorFormat::kLINEAR ||
      input_desc.dims.nbDims != 2 || output_desc.dims.nbDims != 1) {
    return false;
  }
  const int64_t r = input_desc.dims.d[0];
  const int64_t c = input_desc.dims.d[1];
  if (r < 1 || r > kMaxArgMaxRows || c < 1 ||
      c > std::numeric_limits<int32_t>::max() || output_desc.dims.d[0] != r) {
    return false;
  }
  if (LiteRtNvidiaArgMaxRowsWorkspaceBytes(static_cast<size_t>(r),
                                           static_cast<size_t>(c)) == 0) {
    return false;
  }
  *rows = static_cast<size_t>(r);
  *count = static_cast<size_t>(c);
  return true;
}

class ArgMaxPlugin final : public nvinfer1::IPluginV3,
                           public nvinfer1::IPluginV3OneCore,
                           public nvinfer1::IPluginV3OneBuild,
                           public nvinfer1::IPluginV3OneRuntime {
 public:
  ArgMaxPlugin() noexcept : field_collection_{0, nullptr} {}

  nvinfer1::IPluginCapability* getCapabilityInterface(
      nvinfer1::PluginCapabilityType type) noexcept override {
    switch (type) {
      case nvinfer1::PluginCapabilityType::kCORE:
        return static_cast<nvinfer1::IPluginV3OneCore*>(this);
      case nvinfer1::PluginCapabilityType::kBUILD:
        return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
      case nvinfer1::PluginCapabilityType::kRUNTIME:
        return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) ArgMaxPlugin();
  }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr || num_inputs != 1 ||
        num_outputs != 1 || input_types[0] != nvinfer1::DataType::kFLOAT) {
      return 1;
    }
    output_types[0] = nvinfer1::DataType::kINT32;
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != 1 || num_outputs != 1 ||
        position < 0 || position >= 2) {
      return false;
    }
    const nvinfer1::PluginTensorDesc& desc = in_out[position].desc;
    if (desc.format != nvinfer1::TensorFormat::kLINEAR) {
      return false;
    }
    return position == 0 ? desc.type == nvinfer1::DataType::kFLOAT
                         : desc.type == nvinfer1::DataType::kINT32;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != 1 ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims != 2 ||
        inputs[0].d[0] == nullptr || inputs[0].d[1] == nullptr) {
      return 1;
    }
    outputs[0].nbDims = 1;
    outputs[0].d[0] = inputs[0].d[0];
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != 1 ||
        num_outputs != 1) {
      return 1;
    }
    const nvinfer1::PluginTensorDesc& in_desc = inputs[0].desc;
    const nvinfer1::PluginTensorDesc& out_desc = outputs[0].desc;
    if (in_desc.type != nvinfer1::DataType::kFLOAT ||
        in_desc.format != nvinfer1::TensorFormat::kLINEAR ||
        out_desc.type != nvinfer1::DataType::kINT32 ||
        out_desc.format != nvinfer1::TensorFormat::kLINEAR ||
        in_desc.dims.nbDims != 2 || out_desc.dims.nbDims != 1) {
      return 1;
    }
    const int64_t r = in_desc.dims.d[0];
    if (r >= 0) {
      if (r < 1 || r > kMaxArgMaxRows) {
        return 1;
      }
      if (out_desc.dims.d[0] >= 0 && out_desc.dims.d[0] != r) {
        return 1;
      }
    }
    const int64_t c = in_desc.dims.d[1];
    if (c >= 0 && (c < 1 || c > std::numeric_limits<int32_t>::max())) {
      return 1;
    }
    return 0;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != 1 ||
        num_outputs != 1) {
      return 1;
    }
    size_t rows = 0;
    size_t count = 0;
    return ExtractShape(inputs[0], outputs[0], &rows, &count) ? 0 : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    if (inputs == nullptr || num_inputs != 1 || num_outputs != 1) {
      return 0;
    }
    const nvinfer1::Dims dims =
        (inputs[0].max.nbDims == 2 && inputs[0].max.d[0] > 0 &&
         inputs[0].max.d[1] > 0)
            ? inputs[0].max
            : inputs[0].desc.dims;
    if (dims.nbDims != 2 || dims.d[0] < 1 || dims.d[0] > kMaxArgMaxRows ||
        dims.d[1] < 1 || dims.d[1] > std::numeric_limits<int32_t>::max()) {
      return 0;
    }
    return LiteRtNvidiaArgMaxRowsWorkspaceBytes(static_cast<size_t>(dims.d[0]),
                                                static_cast<size_t>(dims.d[1]));
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    if (input_desc == nullptr || output_desc == nullptr || inputs == nullptr ||
        outputs == nullptr || inputs[0] == nullptr || outputs[0] == nullptr ||
        workspace == nullptr) {
      return 1;
    }
    if (outputs[0] == inputs[0]) {
      std::fprintf(stderr, "[%s] Output aliases input\n", kPluginName);
      return 1;
    }
    size_t rows = 0;
    size_t count = 0;
    if (!ExtractShape(input_desc[0], output_desc[0], &rows, &count)) {
      std::fprintf(stderr, "[%s] Invalid tensor shape\n", kPluginName);
      return 1;
    }
    const size_t workspace_bytes =
        LiteRtNvidiaArgMaxRowsWorkspaceBytes(rows, count);
    const cudaError_t status = LiteRtNvidiaLaunchF32ArgMaxRows(
        static_cast<const float*>(inputs[0]), rows, count, workspace,
        workspace_bytes, static_cast<int32_t*>(outputs[0]), stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "[%s] CUDA launch failed: %s (%d): %s\n",
                   kPluginName, cudaGetErrorName(status),
                   static_cast<int>(status), cudaGetErrorString(status));
      return 1;
    }
    return 0;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override {
    static_cast<void>(context);
    return clone();
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

 private:
  nvinfer1::PluginFieldCollection field_collection_;
};

class ArgMaxPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  ArgMaxPluginCreator() noexcept : field_collection_{0, nullptr} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    if (fields != nullptr && fields->nbFields != 0) {
      return nullptr;
    }
    return new (std::nothrow) ArgMaxPlugin();
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateArgMaxPlugin() noexcept {
  return new (std::nothrow) ArgMaxPlugin();
}

void EnsureArgMaxPluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(ArgMaxPluginCreator);

}  // namespace litert::nvidia
