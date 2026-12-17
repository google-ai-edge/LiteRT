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

#include "litert/vendors/nvidia/compiler/kronecker_rotation_plugin.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaKroneckerRotation";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kDField[] = "d";
constexpr char kTwoStageField[] = "two_stage";
constexpr int kNumFields = 2;

bool ExtractRowsAndDim(const nvinfer1::Dims& dims, int32_t* rows_out,
                       int32_t* dim_out) {
  if (dims.nbDims < 1) return false;
  const int64_t last = dims.d[dims.nbDims - 1];
  if (last <= 0 || last > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  int64_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || dims.d[i] > std::numeric_limits<int32_t>::max() ||
        rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return false;
    }
    rows *= dims.d[i];
  }
  *rows_out = static_cast<int32_t>(rows);
  *dim_out = static_cast<int32_t>(last);
  return true;
}

bool ValidDescriptors(const nvinfer1::PluginTensorDesc* inputs,
                      int32_t num_inputs,
                      const nvinfer1::PluginTensorDesc* output, int32_t d,
                      bool two_stage, int32_t* rows_out, int32_t* dim_out) {
  const int32_t expected_inputs = two_stage ? 3 : 2;
  if (inputs == nullptr || output == nullptr || num_inputs != expected_inputs) {
    return false;
  }
  for (int32_t i = 0; i < expected_inputs; ++i) {
    if (inputs[i].format != nvinfer1::TensorFormat::kLINEAR) return false;
  }
  if (output->format != nvinfer1::TensorFormat::kLINEAR) return false;
  if (inputs[0].type != nvinfer1::DataType::kBF16 ||
      output->type != nvinfer1::DataType::kBF16 ||
      inputs[1].type != nvinfer1::DataType::kFLOAT) {
    return false;
  }
  if (two_stage && inputs[2].type != nvinfer1::DataType::kFLOAT) {
    return false;
  }
  int32_t rows = 0;
  int32_t dim = 0;
  if (!ExtractRowsAndDim(inputs[0].dims, &rows, &dim) ||
      !LiteRtNvidiaMoeHiddenRotationSupports(dim, d)) {
    return false;
  }
  if (output->dims.nbDims != inputs[0].dims.nbDims) return false;
  for (int i = 0; i < inputs[0].dims.nbDims; ++i) {
    if (output->dims.d[i] != inputs[0].dims.d[i]) return false;
  }
  if (inputs[1].dims.nbDims != 2 || inputs[1].dims.d[0] != d ||
      inputs[1].dims.d[1] != d) {
    return false;
  }
  if (two_stage) {
    const int32_t m = dim / d;
    if (inputs[2].dims.nbDims != 2 || inputs[2].dims.d[0] != m ||
        inputs[2].dims.d[1] != m) {
      return false;
    }
  }
  if (rows_out != nullptr) *rows_out = rows;
  if (dim_out != nullptr) *dim_out = dim;
  return true;
}

class KroneckerRotationPlugin final : public nvinfer1::IPluginV3,
                                      public nvinfer1::IPluginV3OneCore,
                                      public nvinfer1::IPluginV3OneBuild,
                                      public nvinfer1::IPluginV3OneRuntime {
 public:
  KroneckerRotationPlugin(int32_t d, bool two_stage) noexcept
      : d_(d),
        two_stage_(two_stage ? 1 : 0),
        fields_{{{kDField, &d_, nvinfer1::PluginFieldType::kINT32, 1},
                 {kTwoStageField, &two_stage_,
                  nvinfer1::PluginFieldType::kINT32, 1}}},
        field_collection_{static_cast<int32_t>(fields_.size()),
                          fields_.data()} {}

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
    return new (std::nothrow) KroneckerRotationPlugin(d_, two_stage_ != 0);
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
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != InputCount() || num_outputs != 1) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    output_types[0] = nvinfer1::DataType::kBF16;
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != InputCount() || num_outputs != 1 ||
        position < 0 || position > num_inputs) {
      return false;
    }
    const nvinfer1::DataType expected =
        position < num_inputs ? InputType(position) : nvinfer1::DataType::kBF16;
    return in_out[position].desc.type == expected &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims < 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == InputCount() && num_outputs == 1
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return num_outputs == 1 &&
                   ValidDescriptors(inputs, num_inputs, outputs, d_,
                                    two_stage_ != 0, nullptr, nullptr)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(inputs);
    static_cast<void>(num_inputs);
    static_cast<void>(outputs);
    static_cast<void>(num_outputs);
    return 0;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(workspace);
    int32_t rows = 0;
    int32_t dim = 0;
    if (!ValidDescriptors(input_desc, InputCount(), output_desc, d_,
                          two_stage_ != 0, &rows, &dim) ||
        inputs == nullptr || outputs == nullptr || inputs[0] == nullptr ||
        inputs[1] == nullptr || (two_stage_ != 0 && inputs[2] == nullptr) ||
        outputs[0] == nullptr) {
      return 1;
    }
    const auto* q2 = static_cast<const float*>(inputs[1]);
    const float* q1 =
        two_stage_ != 0 ? static_cast<const float*>(inputs[2]) : nullptr;
    // From an input to another buffer the rotated-linear prologue kernel,
    // without its quantizer, is the rotation in one launch and no copy: FP32
    // between the stages and one rounding, the bits of
    // LiteRtNvidiaLaunchMoeHiddenRotation's single launch (of either way of
    // launching one stage). In place, for the shapes that kernel does not
    // take, and with the single launch switched off
    // (LiteRtNvidiaMoeHiddenRotationFused), the row is copied and rotated
    // where it is.
    const LiteRtNvidiaRotatedLinearPrologueShape shape = {
        rows,
        dim,
        d_,
        two_stage_ != 0 ? 1 : 0,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    cudaError_t status = cudaSuccess;
    if (outputs[0] != inputs[0] && LiteRtNvidiaMoeHiddenRotationFused() &&
        LiteRtNvidiaRotatedLinearPrologueSupports(&shape)) {
      status = LiteRtNvidiaLaunchRotatedLinearPrologue(
          &shape, inputs[0], q2, q1, outputs[0], /*row_scale=*/nullptr,
          /*row_sum=*/nullptr, stream);
    } else {
      if (outputs[0] != inputs[0]) {
        const size_t bytes = static_cast<size_t>(rows) *
                             static_cast<size_t>(dim) * sizeof(uint16_t);
        status = cudaMemcpyAsync(outputs[0], inputs[0], bytes,
                                 cudaMemcpyDeviceToDevice, stream);
      }
      if (status == cudaSuccess) {
        status = LiteRtNvidiaLaunchMoeHiddenRotation(
            outputs[0], kLiteRtNvidiaMoeHiddenBf16, rows, dim, d_, q2, q1,
            stream);
      }
    }
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaKroneckerRotation] CUDA launch failed: %s "
                   "(%d): %s\n",
                   cudaGetErrorName(status), static_cast<int>(status),
                   cudaGetErrorString(status));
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
  int32_t InputCount() const noexcept { return two_stage_ != 0 ? 3 : 2; }
  nvinfer1::DataType InputType(int32_t position) const noexcept {
    return position == 0 ? nvinfer1::DataType::kBF16
                         : nvinfer1::DataType::kFLOAT;
  }

  int32_t d_;
  int32_t two_stage_;
  std::array<nvinfer1::PluginField, kNumFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class KroneckerRotationPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  KroneckerRotationPluginCreator() noexcept
      : fields_{
            {{kDField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kTwoStageField, nullptr, nvinfer1::PluginFieldType::kINT32, 1}}},
        field_collection_{static_cast<int32_t>(fields_.size()),
                          fields_.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    if (fields == nullptr || fields->fields == nullptr) {
      return nullptr;
    }
    int32_t d = 0;
    int32_t two_stage = 0;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr ||
          field.type != nvinfer1::PluginFieldType::kINT32 ||
          field.length != 1) {
        continue;
      }
      const int32_t value = *static_cast<const int32_t*>(field.data);
      if (std::strcmp(field.name, kDField) == 0) {
        d = value;
      } else if (std::strcmp(field.name, kTwoStageField) == 0) {
        two_stage = value;
      }
    }
    return CreateKroneckerRotationPlugin(d, two_stage != 0);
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
  std::array<nvinfer1::PluginField, kNumFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateKroneckerRotationPlugin(int32_t d,
                                                   bool two_stage) noexcept {
  if (d < 1 || d > kLiteRtNvidiaMoeHiddenRotationMaxDim) {
    return nullptr;
  }
  return new (std::nothrow) KroneckerRotationPlugin(d, two_stage);
}

void EnsureKroneckerRotationPluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(KroneckerRotationPluginCreator);

}  // namespace litert::nvidia
