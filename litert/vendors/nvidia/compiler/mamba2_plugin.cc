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

#include "litert/vendors/nvidia/compiler/mamba2_plugin.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>

#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/compiler/mamba2_plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/mamba2_block.h"

namespace litert::nvidia {
namespace {

using ::nvinfer1::DataType;
using ::nvinfer1::Dims;
using ::nvinfer1::DynamicPluginTensorDesc;
using ::nvinfer1::PluginTensorDesc;

constexpr char kName[] = "LiteRtNvidiaMamba2Block";
constexpr char kVersion[] = "1";
constexpr char kNamespace[] = "";
constexpr int32_t kMaxInputs = 6;
constexpr int32_t kOutputs = 3;

// Keep both levels of pointers in a collection valid for the lifetime of its
// owner. A creator advertises the same names and types, without any values.
class FieldCollection {
 public:
  explicit FieldCollection(const Mamba2PluginFields* fields = nullptr) noexcept
      : blob_(fields ? fields->Serialize() : Mamba2PluginFields{}.Serialize()) {
    for (int i = 0; i < Mamba2PluginFields::kCount; ++i) {
      entries_[i] = {blob_[i].name, fields ? &blob_[i].value : nullptr,
                     nvinfer1::PluginFieldType::kINT32, 1};
    }
  }
  FieldCollection(const FieldCollection&) = delete;
  FieldCollection& operator=(const FieldCollection&) = delete;

  const nvinfer1::PluginFieldCollection* Get() const noexcept {
    return &collection_;
  }

 private:
  const Mamba2PluginFields::Blob blob_;
  std::array<nvinfer1::PluginField, Mamba2PluginFields::kCount> entries_;
  const nvinfer1::PluginFieldCollection collection_{Mamba2PluginFields::kCount,
                                                    entries_.data()};
};

class Mamba2Plugin final : public nvinfer1::IPluginV3,
                            public nvinfer1::IPluginV3OneCore,
                            public nvinfer1::IPluginV3OneBuild,
                            public nvinfer1::IPluginV3OneRuntime {
 public:
  explicit Mamba2Plugin(const Mamba2PluginFields& fields) noexcept
      : fields_(fields), serialized_(&fields_) {}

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

  const char* getPluginName() const noexcept override { return kName; }
  const char* getPluginVersion() const noexcept override { return kVersion; }
  const char* getPluginNamespace() const noexcept override {
    return kNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return kOutputs; }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) Mamba2Plugin(fields_);
  }
  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext*) noexcept override {
    return clone();
  }
  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return serialized_.Get();
  }

  int32_t getOutputDataTypes(DataType* outputs, int32_t num_outputs,
                             const DataType* inputs,
                             int32_t num_inputs) const noexcept override {
    if (!Counts(num_inputs, num_outputs) || !inputs || !outputs) return 1;
    for (int i = 0; i < num_inputs; ++i) {
      if (inputs[i] != Type(i)) return 1;
    }
    for (int i = 0; i < num_outputs; ++i) outputs[i] = Type(num_inputs + i);
    return 0;
  }

  bool supportsFormatCombination(int32_t position,
                                 const DynamicPluginTensorDesc* in_out,
                                 int32_t num_inputs,
                                 int32_t num_outputs) noexcept override {
    return Counts(num_inputs, num_outputs) && in_out && position >= 0 &&
           position < num_inputs + num_outputs &&
           Format(position, in_out[position].desc);
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
                          const nvinfer1::DimsExprs*, int32_t num_shape_inputs,
                          nvinfer1::DimsExprs* outputs, int32_t num_outputs,
                          nvinfer1::IExprBuilder& builder) noexcept override {
    if (!Counts(num_inputs, num_outputs) || !inputs || !outputs ||
        num_shape_inputs != 0 || inputs[0].nbDims < 2 ||
        inputs[0].nbDims > Dims::MAX_DIMS || inputs[1].nbDims != 3 ||
        inputs[2].nbDims != 4 || inputs[3].nbDims != 2 ||
        inputs[4].nbDims != 1 || (num_inputs == 6 && inputs[5].nbDims != 1)) {
      return 1;
    }
    // Keep symbolic leading extents. Check concrete dimensions at profile
    // configuration and again for each execution shape.
    for (int i = 0; i < num_inputs; ++i) {
      for (int j = 0; j < inputs[i].nbDims; ++j) {
        if (!inputs[i].d[j]) return 1;
      }
    }
    const int last = inputs[0].nbDims - 1;
    outputs[0] = inputs[0];
    outputs[0].d[last] = builder.constant(fields_.Inner());
    outputs[1] = inputs[1];
    outputs[2] = inputs[2];
    return outputs[0].d[last] ? 0 : 1;
  }

  int32_t configurePlugin(const DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (!Counts(num_inputs, num_outputs) || !inputs || !outputs) return 1;
    // Resolve any -1 dimensions against each profile point. For a static
    // tensor the descriptor itself suffices if no bounds were supplied.
    using Dynamic = DynamicPluginTensorDesc;
    for (auto bound : {&Dynamic::min, &Dynamic::opt, &Dynamic::max}) {
      PluginTensorDesc desc[kMaxInputs + kOutputs];
      for (int i = 0; i < num_inputs + num_outputs; ++i) {
        const auto& src = i < num_inputs ? inputs[i] : outputs[i - num_inputs];
        desc[i] = src.desc;
        const Dims& dims = src.*bound;
        if (dims.nbDims == 0) continue;
        if (dims.nbDims != src.desc.dims.nbDims || dims.nbDims < 1 ||
            dims.nbDims > Dims::MAX_DIMS) {
          return 1;
        }
        for (int j = 0; j < dims.nbDims; ++j) {
          const int64_t extent = src.desc.dims.d[j];
          if (extent != -1 && extent != dims.d[j]) return 1;
          if ((src.min.nbDims == dims.nbDims && dims.d[j] < src.min.d[j]) ||
              (src.max.nbDims == dims.nbDims && dims.d[j] > src.max.d[j])) {
            return 1;
          }
        }
        desc[i].dims = dims;
      }
      if (!Check(desc, desc + num_inputs)) return 1;
    }
    return 0;
  }

  size_t getWorkspaceSize(const DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs, const DynamicPluginTensorDesc*,
                          int32_t num_outputs) const noexcept override {
    if (!Counts(num_inputs, num_outputs) || !inputs) return 0;
    const auto& projection = inputs[0];
    const int rows = fields_.Rows(projection.max.nbDims == 0
                                      ? projection.desc.dims
                                      : projection.max);
    if (rows == 0) return 0;
    const auto shape = fields_.Shape(rows);
    return LiteRtNvidiaMamba2BlockWorkspaceBytes(&shape);
  }

  int32_t onShapeChange(const PluginTensorDesc* inputs, int32_t num_inputs,
                        const PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return Counts(num_inputs, num_outputs) && Check(inputs, outputs) ? 0 : 1;
  }

  int32_t enqueue(const PluginTensorDesc* input_desc,
                  const PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    const int32_t rows = Check(input_desc, output_desc);
    if (!rows || !inputs || !outputs || !workspace) return 1;
    for (int i = 0; i < fields_.NumInputs(); ++i) {
      if (!inputs[i]) return 1;
    }
    for (int i = 0; i < kOutputs; ++i) {
      if (!outputs[i]) return 1;
      for (int j = 0; j < i; ++j) {
        if (outputs[i] == outputs[j]) return 1;
      }
      for (int j = 0; j < fields_.NumInputs(); ++j) {
        if (outputs[i] == inputs[j] && !(i == j && i > 0)) return 1;
      }
    }

    const auto shape = fields_.Shape(rows);
    const auto* bias = static_cast<const float*>(inputs[4]);
    const float* dt_bias = bias + fields_.Channels();
    const float* a = dt_bias + shape.heads;
    const float* d = a + shape.heads;
    const LiteRtNvidiaMamba2BlockWeights weights = {
        static_cast<const float*>(inputs[3]), bias, dt_bias, a, d,
        d + shape.heads};
    const LiteRtNvidiaMamba2BlockArgs args = {
        inputs[0], fields_.activation_type,
        fields_.NumInputs() == 6 ? static_cast<const float*>(inputs[5])
                                 : nullptr,
        static_cast<const float*>(inputs[1]), static_cast<float*>(outputs[1]),
        static_cast<const float*>(inputs[2]), static_cast<float*>(outputs[2]),
        outputs[0], fields_.output_type, workspace};
    const cudaError_t status =
        LiteRtNvidiaLaunchMamba2Block(&shape, &weights, &args, stream);
    return status == cudaSuccess ? 0 : 1;
  }

 private:
  bool Counts(int32_t inputs, int32_t outputs) const noexcept {
    return inputs == fields_.NumInputs() && outputs == kOutputs;
  }

  DataType Type(int32_t position) const noexcept {
    const bool bf16 =
        (position == 0 && fields_.activation_type == 1) ||
        (position == fields_.NumInputs() && fields_.output_type == 1);
    return bf16 ? DataType::kBF16 : DataType::kFLOAT;
  }

  bool Format(int32_t position, const PluginTensorDesc& desc) const noexcept {
    return desc.type == Type(position) &&
           desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  // Validate every descriptor, including the state and mask lengths, before
  // deriving device addresses. Zero is not a supported row count.
  int32_t Check(const PluginTensorDesc* inputs,
                const PluginTensorDesc* outputs) const noexcept {
    if (!inputs || !outputs) return 0;
    Dims dims[kMaxInputs];
    Dims expected[kOutputs];
    const int count = fields_.NumInputs();
    for (int i = 0; i < count; ++i) {
      if (!Format(i, inputs[i])) return 0;
      dims[i] = inputs[i].dims;
    }
    const int32_t rows = fields_.Infer(dims, count, expected);
    if (!rows) return 0;
    for (int i = 0; i < kOutputs; ++i) {
      const Dims& actual = outputs[i].dims;
      if (!Format(count + i, outputs[i]) ||
          actual.nbDims != expected[i].nbDims ||
          !std::equal(actual.d, actual.d + actual.nbDims, expected[i].d)) {
        return 0;
      }
    }
    return rows;
  }

  const Mamba2PluginFields fields_;
  const FieldCollection serialized_;
};

class Mamba2PluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  nvinfer1::IPluginV3* createPlugin(
      const char*, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase) noexcept override {
    if (!fields || fields->nbFields != Mamba2PluginFields::kCount ||
        !fields->fields) {
      return nullptr;
    }
    Mamba2PluginFields::Blob blob;
    for (int i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (!field.data || field.type != nvinfer1::PluginFieldType::kINT32 ||
          field.length != 1) {
        return nullptr;
      }
      blob[i].name = field.name;
      std::memcpy(&blob[i].value, field.data, sizeof(int32_t));
    }
    const auto parsed = Mamba2PluginFields::Parse(blob);
    return parsed ? new (std::nothrow) Mamba2Plugin(*parsed) : nullptr;
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return names_.Get();
  }
  const char* getPluginName() const noexcept override { return kName; }
  const char* getPluginVersion() const noexcept override { return kVersion; }
  const char* getPluginNamespace() const noexcept override {
    return kNamespace;
  }

 private:
  const FieldCollection names_{};
};

}  // namespace

nvinfer1::IPluginV3* CreateMamba2Plugin(const LiteRtNvidiaMamba2BlockShape& s,
                                        int32_t activation_type,
                                        int32_t output_type) noexcept {
  const auto fields =
      Mamba2PluginFields::FromShape(s, activation_type, output_type);
  if (!fields.Valid(s.rows)) return nullptr;
  return new (std::nothrow) Mamba2Plugin(fields);
}

void EnsureMamba2PluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(Mamba2PluginCreator);

}  // namespace litert::nvidia
