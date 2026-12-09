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

#include "litert/vendors/nvidia/compiler/concat_last_axis_plugin.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/concat_last_axis.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaConcatLastAxis";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kNumInputsField[] = "num_inputs";
constexpr int32_t kFields = 1;

bool ValidInputCount(int32_t num_inputs) noexcept {
  return num_inputs >= kLiteRtNvidiaConcatLastAxisMinInputs &&
         num_inputs <= kLiteRtNvidiaConcatLastAxisMaxInputs;
}

int32_t ElementBytesForDataType(nvinfer1::DataType type) noexcept {
  switch (type) {
    case nvinfer1::DataType::kBF16:
      return 2;
    case nvinfer1::DataType::kFLOAT:
      return 4;
    default:
      return 0;
  }
}

bool ExtractConcreteShape(const nvinfer1::PluginTensorDesc* input_desc,
                          const nvinfer1::PluginTensorDesc& output_desc,
                          int32_t num_inputs,
                          LiteRtNvidiaConcatLastAxisShape* out) noexcept {
  if (input_desc == nullptr || out == nullptr || !ValidInputCount(num_inputs)) {
    return false;
  }
  const int32_t elem_bytes = ElementBytesForDataType(input_desc[0].type);
  if (elem_bytes == 0 ||
      input_desc[0].format != nvinfer1::TensorFormat::kLINEAR ||
      output_desc.type != input_desc[0].type ||
      output_desc.format != nvinfer1::TensorFormat::kLINEAR) {
    return false;
  }
  const int32_t rank = input_desc[0].dims.nbDims;
  if (rank < 1 || output_desc.dims.nbDims != rank) {
    return false;
  }
  const int32_t last = rank - 1;
  int64_t outer_rows = 1;
  for (int32_t a = 0; a < last; ++a) {
    const int64_t dim = input_desc[0].dims.d[a];
    if (dim < 1 || dim > std::numeric_limits<int32_t>::max() ||
        output_desc.dims.d[a] != dim ||
        outer_rows > std::numeric_limits<int32_t>::max() / dim) {
      return false;
    }
    outer_rows *= dim;
  }

  LiteRtNvidiaConcatLastAxisShape shape{};
  shape.num_inputs = num_inputs;
  shape.outer_rows = static_cast<int32_t>(outer_rows);
  shape.element_bytes = elem_bytes;

  int64_t total_width = 0;
  for (int32_t i = 0; i < num_inputs; ++i) {
    if (input_desc[i].type != input_desc[0].type ||
        input_desc[i].format != nvinfer1::TensorFormat::kLINEAR ||
        input_desc[i].dims.nbDims != rank) {
      return false;
    }
    for (int32_t a = 0; a < last; ++a) {
      if (input_desc[i].dims.d[a] != input_desc[0].dims.d[a]) {
        return false;
      }
    }
    const int64_t w = input_desc[i].dims.d[last];
    if (w < 1 || w > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    total_width += w;
    if (total_width > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    shape.widths[i] = static_cast<int32_t>(w);
  }
  if (output_desc.dims.d[last] != total_width ||
      !LiteRtNvidiaConcatLastAxisSupports(&shape)) {
    return false;
  }
  *out = shape;
  return true;
}

class ConcatLastAxisPlugin final : public nvinfer1::IPluginV3,
                                   public nvinfer1::IPluginV3OneCore,
                                   public nvinfer1::IPluginV3OneBuild,
                                   public nvinfer1::IPluginV3OneRuntime {
 public:
  explicit ConcatLastAxisPlugin(int32_t num_inputs) noexcept
      : num_inputs_(num_inputs),
        fields_{{{kNumInputsField, &num_inputs_,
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
    return new (std::nothrow) ConcatLastAxisPlugin(num_inputs_);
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
        num_inputs != num_inputs_ || num_outputs != 1 ||
        ElementBytesForDataType(input_types[0]) == 0) {
      return 1;
    }
    for (int32_t i = 1; i < num_inputs; ++i) {
      if (input_types[i] != input_types[0]) {
        return 1;
      }
    }
    output_types[0] = input_types[0];
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != num_inputs_ || num_outputs != 1 ||
        position < 0 || position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::PluginTensorDesc& desc = in_out[position].desc;
    if (desc.format != nvinfer1::TensorFormat::kLINEAR ||
        ElementBytesForDataType(desc.type) == 0) {
      return false;
    }
    return position == 0 || desc.type == in_out[0].desc.type;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims < 1) {
      return 1;
    }
    const int32_t rank = inputs[0].nbDims;
    const int32_t last = rank - 1;
    for (int32_t a = 0; a < last; ++a) {
      if (inputs[0].d[a] == nullptr) {
        return 1;
      }
    }
    if (inputs[0].d[last] == nullptr) {
      return 1;
    }
    const nvinfer1::IDimensionExpr* sum = inputs[0].d[last];
    for (int32_t i = 1; i < num_inputs; ++i) {
      if (inputs[i].nbDims != rank || inputs[i].d[last] == nullptr) {
        return 1;
      }
      for (int32_t a = 0; a < last; ++a) {
        if (inputs[i].d[a] == nullptr) {
          return 1;
        }
        if (inputs[0].d[a]->isConstant() && inputs[i].d[a]->isConstant() &&
            inputs[0].d[a]->getConstantValue() !=
                inputs[i].d[a]->getConstantValue()) {
          return 1;
        }
      }
      sum = expr_builder.operation(nvinfer1::DimensionOperation::kSUM, *sum,
                                   *inputs[i].d[last]);
      if (sum == nullptr) {
        return 1;
      }
    }
    outputs[0] = inputs[0];
    outputs[0].d[last] = sum;
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_outputs != 1) {
      return 1;
    }
    const nvinfer1::PluginTensorDesc& out_desc = outputs[0].desc;
    const int32_t elem_bytes = ElementBytesForDataType(inputs[0].desc.type);
    if (elem_bytes == 0 ||
        inputs[0].desc.format != nvinfer1::TensorFormat::kLINEAR ||
        out_desc.type != inputs[0].desc.type ||
        out_desc.format != nvinfer1::TensorFormat::kLINEAR) {
      return 1;
    }
    const int32_t rank = inputs[0].desc.dims.nbDims;
    if (rank < 1 || out_desc.dims.nbDims != rank) {
      return 1;
    }
    const int32_t last = rank - 1;
    int64_t outer_rows = 1;
    bool outer_known = true;
    for (int32_t a = 0; a < last; ++a) {
      const int64_t dim = inputs[0].desc.dims.d[a];
      if (dim >= 0) {
        if (dim < 1 || dim > std::numeric_limits<int32_t>::max() ||
            outer_rows > std::numeric_limits<int32_t>::max() / dim) {
          return 1;
        }
        if (out_desc.dims.d[a] >= 0 && out_desc.dims.d[a] != dim) {
          return 1;
        }
        outer_rows *= dim;
      } else {
        outer_known = false;
      }
    }
    LiteRtNvidiaConcatLastAxisShape probe{};
    probe.num_inputs = num_inputs_;
    probe.outer_rows = outer_known ? static_cast<int32_t>(outer_rows) : 1;
    probe.element_bytes = elem_bytes;
    int64_t total_width = 0;
    bool widths_known = true;
    for (int32_t i = 0; i < num_inputs_; ++i) {
      const nvinfer1::PluginTensorDesc& in_desc = inputs[i].desc;
      if (in_desc.type != inputs[0].desc.type ||
          in_desc.format != nvinfer1::TensorFormat::kLINEAR ||
          in_desc.dims.nbDims != rank) {
        return 1;
      }
      for (int32_t a = 0; a < last; ++a) {
        if (in_desc.dims.d[a] >= 0 &&
            (in_desc.dims.d[a] < 1 ||
             (inputs[0].desc.dims.d[a] >= 0 &&
              in_desc.dims.d[a] != inputs[0].desc.dims.d[a]))) {
          return 1;
        }
      }
      const int64_t w = in_desc.dims.d[last];
      if (w >= 0) {
        if (w < 1 || w > std::numeric_limits<int32_t>::max()) {
          return 1;
        }
        total_width += w;
        if (total_width > std::numeric_limits<int32_t>::max()) {
          return 1;
        }
        probe.widths[i] = static_cast<int32_t>(w);
      } else {
        widths_known = false;
      }
    }
    if (widths_known) {
      if ((out_desc.dims.d[last] >= 0 &&
           out_desc.dims.d[last] != total_width) ||
          !LiteRtNvidiaConcatLastAxisSupports(&probe)) {
        return 1;
      }
    }
    return 0;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_outputs != 1) {
      return 1;
    }
    LiteRtNvidiaConcatLastAxisShape shape{};
    return ExtractConcreteShape(inputs, outputs[0], num_inputs_, &shape) ? 0
                                                                         : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return 0;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(workspace);
    if (input_desc == nullptr || output_desc == nullptr || inputs == nullptr ||
        outputs == nullptr || outputs[0] == nullptr) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i] == nullptr) {
        return 1;
      }
      if (outputs[0] == inputs[i]) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaConcatLastAxis] Output aliases input %d\n",
                     i);
        return 1;
      }
    }
    LiteRtNvidiaConcatLastAxisShape shape{};
    if (!ExtractConcreteShape(input_desc, output_desc[0], num_inputs_,
                              &shape)) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaConcatLastAxis] Invalid tensor shape "
                   "(num_inputs=%d)\n",
                   num_inputs_);
      return 1;
    }
    const cudaError_t status =
        LiteRtNvidiaLaunchConcatLastAxis(&shape, inputs, outputs[0], stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaConcatLastAxis] CUDA launch failed: %s (%d): "
                   "%s\n",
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
  int32_t num_inputs_;
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class ConcatLastAxisPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  ConcatLastAxisPluginCreator() noexcept
      : fields_{
            {{kNumInputsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1}}},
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
    int32_t num_inputs = -1;
    bool have_num_inputs = false;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr) {
        return nullptr;
      }
      if (std::strcmp(field.name, kNumInputsField) != 0) {
        continue;
      }
      if (field.type != nvinfer1::PluginFieldType::kINT32 ||
          field.length != 1) {
        return nullptr;
      }
      num_inputs = *static_cast<const int32_t*>(field.data);
      have_num_inputs = true;
    }
    if (!have_num_inputs || !ValidInputCount(num_inputs)) {
      return nullptr;
    }
    return new (std::nothrow) ConcatLastAxisPlugin(num_inputs);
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
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateConcatLastAxisPlugin(int32_t num_inputs) noexcept {
  if (!ValidInputCount(num_inputs)) {
    return nullptr;
  }
  return new (std::nothrow) ConcatLastAxisPlugin(num_inputs);
}

void EnsureConcatLastAxisPluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(ConcatLastAxisPluginCreator);

}  // namespace litert::nvidia
