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

#include "litert/vendors/nvidia/compiler/rotated_linear_prologue_plugin.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaRotatedLinearPrologue";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kDField[] = "d";
constexpr char kTwoStageField[] = "two_stage";
constexpr char kQuantField[] = "quant";
constexpr char kEmitField[] = "emit";
constexpr int32_t kFields = 4;
constexpr int32_t kOutputCount = 3;
constexpr int32_t kMaxFactor = 256;

bool ValidPluginParams(int32_t d, int32_t two_stage, int32_t quant,
                       int32_t emit) noexcept {
  if ((two_stage != 0 && two_stage != 1) ||
      quant < kLiteRtNvidiaRotatedLinearQuantNone ||
      quant > kLiteRtNvidiaRotatedLinearQuantAll ||
      (emit != kLiteRtNvidiaRotatedLinearEmitDequantized &&
       emit != kLiteRtNvidiaRotatedLinearEmitInteger)) {
    return false;
  }
  if (d == 0) {
    return two_stage == 0;
  }
  return d >= 1 && d <= kMaxFactor;
}

bool ExtractConcreteShape(
    const nvinfer1::PluginTensorDesc* input_desc, int32_t d, int32_t two_stage,
    int32_t quant, int32_t emit,
    LiteRtNvidiaRotatedLinearPrologueShape* out) noexcept {
  if (input_desc == nullptr || out == nullptr) {
    return false;
  }
  const nvinfer1::Dims& x_dims = input_desc[0].dims;
  if (x_dims.nbDims < 1) {
    return false;
  }
  const int64_t width = x_dims.d[x_dims.nbDims - 1];
  if (width < 1 || width > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  int64_t rows = 1;
  for (int32_t i = 0; i + 1 < x_dims.nbDims; ++i) {
    if (x_dims.d[i] <= 0 || x_dims.d[i] > std::numeric_limits<int32_t>::max() ||
        rows > std::numeric_limits<int32_t>::max() / x_dims.d[i]) {
      return false;
    }
    rows *= x_dims.d[i];
  }
  const LiteRtNvidiaRotatedLinearPrologueShape shape = {
      static_cast<int32_t>(rows),
      static_cast<int32_t>(width),
      d,
      two_stage,
      quant,
      emit};
  if (!LiteRtNvidiaRotatedLinearPrologueSupports(&shape)) {
    return false;
  }
  if (d > 0) {
    const nvinfer1::Dims& rd_dims = input_desc[1].dims;
    if (rd_dims.nbDims != 2 || rd_dims.d[0] != d || rd_dims.d[1] != d) {
      return false;
    }
  }
  if (two_stage != 0) {
    const int32_t m = shape.input_size / d;
    const nvinfer1::Dims& rm_dims = input_desc[2].dims;
    if (rm_dims.nbDims != 2 || rm_dims.d[0] != m || rm_dims.d[1] != m) {
      return false;
    }
  }
  *out = shape;
  return true;
}

class RotatedLinearProloguePlugin final : public nvinfer1::IPluginV3,
                                          public nvinfer1::IPluginV3OneCore,
                                          public nvinfer1::IPluginV3OneBuild,
                                          public nvinfer1::IPluginV3OneRuntime {
 public:
  RotatedLinearProloguePlugin(int32_t d, int32_t two_stage, int32_t quant,
                              int32_t emit) noexcept
      : d_(d),
        two_stage_(two_stage),
        quant_(quant),
        emit_(emit),
        fields_{{{kDField, &d_, nvinfer1::PluginFieldType::kINT32, 1},
                 {kTwoStageField, &two_stage_,
                  nvinfer1::PluginFieldType::kINT32, 1},
                 {kQuantField, &quant_, nvinfer1::PluginFieldType::kINT32, 1},
                 {kEmitField, &emit_, nvinfer1::PluginFieldType::kINT32, 1}}},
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
    return new (std::nothrow)
        RotatedLinearProloguePlugin(d_, two_stage_, quant_, emit_);
  }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

  int32_t getNbOutputs() const noexcept override { return kOutputCount; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != InputCount() || num_outputs != kOutputCount) {
      return 1;
    }
    if (input_types[0] != nvinfer1::DataType::kBF16) {
      return 1;
    }
    for (int32_t i = 1; i < num_inputs; ++i) {
      if (input_types[i] != nvinfer1::DataType::kFLOAT) {
        return 1;
      }
    }
    output_types[0] = nvinfer1::DataType::kBF16;   // activation
    output_types[1] = nvinfer1::DataType::kFLOAT;  // row_scale
    output_types[2] = nvinfer1::DataType::kFLOAT;  // row_sum
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != InputCount() ||
        num_outputs != kOutputCount || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType expected_type =
        (position == 0 || position == num_inputs) ? nvinfer1::DataType::kBF16
                                                  : nvinfer1::DataType::kFLOAT;
    return in_out[position].desc.type == expected_type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_shape_inputs != 0 || num_outputs != kOutputCount ||
        inputs[0].nbDims < 1) {
      return 1;
    }
    if (d_ > 0 && inputs[1].nbDims != 2) {
      return 1;
    }
    if (two_stage_ != 0 && inputs[2].nbDims != 2) {
      return 1;
    }
    const nvinfer1::IDimensionExpr* one = expr_builder.constant(1);
    if (one == nullptr) {
      return 1;
    }
    const int32_t last = inputs[0].nbDims - 1;
    outputs[0] = inputs[0];
    outputs[1] = inputs[0];
    outputs[1].d[last] = one;
    outputs[2] = inputs[0];
    outputs[2].d[last] = one;
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_outputs != kOutputCount || inputs[0].desc.dims.nbDims < 1) {
      return 1;
    }
    const nvinfer1::Dims& x_dims = inputs[0].desc.dims;
    const int64_t width = x_dims.d[x_dims.nbDims - 1];
    if (width >= 0) {
      if (width > std::numeric_limits<int32_t>::max()) {
        return 1;
      }
      const LiteRtNvidiaRotatedLinearPrologueShape probe = {
          /*rows=*/1, static_cast<int32_t>(width),
          d_,         two_stage_,
          quant_,     emit_};
      if (!LiteRtNvidiaRotatedLinearPrologueSupports(&probe)) {
        return 1;
      }
      if (d_ > 0) {
        const nvinfer1::Dims& rd_dims = inputs[1].desc.dims;
        if (rd_dims.nbDims != 2 || (rd_dims.d[0] >= 0 && rd_dims.d[0] != d_) ||
            (rd_dims.d[1] >= 0 && rd_dims.d[1] != d_)) {
          return 1;
        }
      }
      if (two_stage_ != 0) {
        const int32_t m = probe.input_size / d_;
        const nvinfer1::Dims& rm_dims = inputs[2].desc.dims;
        if (rm_dims.nbDims != 2 || (rm_dims.d[0] >= 0 && rm_dims.d[0] != m) ||
            (rm_dims.d[1] >= 0 && rm_dims.d[1] != m)) {
          return 1;
        }
      }
    }
    return 0;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_outputs != kOutputCount) {
      return 1;
    }
    LiteRtNvidiaRotatedLinearPrologueShape shape = {};
    return ExtractConcreteShape(inputs, d_, two_stage_, quant_, emit_, &shape)
               ? 0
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
    static_cast<void>(output_desc);
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    LiteRtNvidiaRotatedLinearPrologueShape shape = {};
    if (!ExtractConcreteShape(input_desc, d_, two_stage_, quant_, emit_,
                              &shape)) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearPrologue] Invalid input shape "
                   "(d=%d two_stage=%d quant=%d emit=%d)\n",
                   d_, two_stage_, quant_, emit_);
      return 1;
    }
    const float* rot_d =
        d_ > 0 ? static_cast<const float*>(inputs[1]) : nullptr;
    const float* rot_m =
        two_stage_ != 0 ? static_cast<const float*>(inputs[2]) : nullptr;
    const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrologue(
        &shape, inputs[0], rot_d, rot_m, outputs[0],
        static_cast<float*>(outputs[1]), static_cast<float*>(outputs[2]),
        stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearPrologue] CUDA launch failed: "
                   "%s (%d): %s\n",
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
  int32_t InputCount() const noexcept {
    return 1 + (d_ > 0 ? 1 : 0) + (two_stage_ != 0 ? 1 : 0);
  }

  int32_t d_;
  int32_t two_stage_;
  int32_t quant_;
  int32_t emit_;
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class RotatedLinearProloguePluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  RotatedLinearProloguePluginCreator() noexcept
      : fields_{
            {{kDField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kTwoStageField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kQuantField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kEmitField, nullptr, nvinfer1::PluginFieldType::kINT32, 1}}},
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
    int32_t d = -1;
    int32_t two_stage = -1;
    int32_t quant = -1;
    int32_t emit = kLiteRtNvidiaRotatedLinearEmitDequantized;
    bool have_d = false;
    bool have_two_stage = false;
    bool have_quant = false;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr) {
        return nullptr;
      }
      const bool is_d = std::strcmp(field.name, kDField) == 0;
      const bool is_two_stage = std::strcmp(field.name, kTwoStageField) == 0;
      const bool is_quant = std::strcmp(field.name, kQuantField) == 0;
      const bool is_emit = std::strcmp(field.name, kEmitField) == 0;
      if (!is_d && !is_two_stage && !is_quant && !is_emit) {
        continue;
      }
      if (field.type != nvinfer1::PluginFieldType::kINT32 ||
          field.length != 1) {
        return nullptr;
      }
      const int32_t value = *static_cast<const int32_t*>(field.data);
      if (is_d) {
        d = value;
        have_d = true;
      } else if (is_two_stage) {
        two_stage = value;
        have_two_stage = true;
      } else if (is_quant) {
        quant = value;
        have_quant = true;
      } else if (is_emit) {
        emit = value;
      }
    }
    if (!have_d || !have_two_stage || !have_quant ||
        !ValidPluginParams(d, two_stage, quant, emit)) {
      return nullptr;
    }
    return new (std::nothrow)
        RotatedLinearProloguePlugin(d, two_stage, quant, emit);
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

nvinfer1::IPluginV3* CreateRotatedLinearProloguePlugin(int32_t d,
                                                       bool two_stage,
                                                       int32_t quant,
                                                       int32_t emit) noexcept {
  const int32_t two_stage_int = two_stage ? 1 : 0;
  if (!ValidPluginParams(d, two_stage_int, quant, emit)) {
    return nullptr;
  }
  return new (std::nothrow)
      RotatedLinearProloguePlugin(d, two_stage_int, quant, emit);
}

bool RotatedLinearPrologueEnabled() noexcept {
  static const bool enabled = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_PROLOGUE");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

void EnsureRotatedLinearProloguePluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(RotatedLinearProloguePluginCreator);

}  // namespace litert::nvidia
