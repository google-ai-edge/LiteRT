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

#include "litert/vendors/nvidia/compiler/lut_moe_plugin.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_moe.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaLutMoe";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kExpertsField[] = "experts";
constexpr char kTopKField[] = "top_k";
constexpr char kModelDimField[] = "model_dim";
constexpr char kHiddenDimField[] = "hidden_dim";
constexpr char kCodeBitsField[] = "code_bits";
constexpr char kBlockField[] = "block";
constexpr char kActivationFnField[] = "activation_fn";
constexpr char kActivationTypeField[] = "activation_type";
constexpr char kOutputTypeField[] = "output_type";
constexpr char kWeightOffsetField[] = "weight_offset";
constexpr char kHolderGranuleField[] = "holder_granule";
constexpr char kLayoutField[] = "layout";  // INT64 x 5
constexpr char kCodeLutField[] = "code_lut";
constexpr char kScaleLutField[] = "scale_lut";
constexpr int kFields = 14;
constexpr int kInputs = 5;

nvinfer1::DataType FloatType(int32_t type) {
  return type == kLiteRtNvidiaLutBf16 ? nvinfer1::DataType::kBF16
                                      : nvinfer1::DataType::kFLOAT;
}

int64_t Rows(const nvinfer1::Dims& dims, int32_t width) {
  if (dims.nbDims < 1 || dims.d[dims.nbDims - 1] != width) return 0;
  int64_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    rows *= dims.d[i];
  }
  return rows;
}

class LutMoePlugin final : public nvinfer1::IPluginV3,
                           public nvinfer1::IPluginV3OneCore,
                           public nvinfer1::IPluginV3OneBuild,
                           public nvinfer1::IPluginV3OneRuntime {
 public:
  LutMoePlugin(int32_t experts, int32_t top_k, int32_t model_dim,
               int32_t hidden_dim, int32_t code_bits, int32_t block,
               int32_t activation_fn, int32_t activation_type,
               int32_t output_type, const LutMoeLayout& layout,
               const LiteRtNvidiaLutTables& tables, int64_t weight_offset,
               int64_t holder_granule) noexcept
      : experts_(experts),
        top_k_(top_k),
        model_dim_(model_dim),
        hidden_dim_(hidden_dim),
        code_bits_(code_bits),
        block_(block),
        activation_fn_(activation_fn),
        activation_type_(activation_type),
        output_type_(output_type),
        weight_offset_(weight_offset),
        holder_granule_(holder_granule),
        layout_{layout.expert_stride, layout.up_codes, layout.up_scales,
                layout.down_codes, layout.down_scales},
        tables_(tables),
        fields_{{
            {kExpertsField, &experts_, nvinfer1::PluginFieldType::kINT32, 1},
            {kTopKField, &top_k_, nvinfer1::PluginFieldType::kINT32, 1},
            {kModelDimField, &model_dim_, nvinfer1::PluginFieldType::kINT32, 1},
            {kHiddenDimField, &hidden_dim_, nvinfer1::PluginFieldType::kINT32,
             1},
            {kCodeBitsField, &code_bits_, nvinfer1::PluginFieldType::kINT32, 1},
            {kBlockField, &block_, nvinfer1::PluginFieldType::kINT32, 1},
            {kActivationFnField, &activation_fn_,
             nvinfer1::PluginFieldType::kINT32, 1},
            {kActivationTypeField, &activation_type_,
             nvinfer1::PluginFieldType::kINT32, 1},
            {kOutputTypeField, &output_type_, nvinfer1::PluginFieldType::kINT32,
             1},
            {kWeightOffsetField, &weight_offset_,
             nvinfer1::PluginFieldType::kINT64, 1},
            {kHolderGranuleField, &holder_granule_,
             nvinfer1::PluginFieldType::kINT64, 1},
            {kLayoutField, layout_.data(), nvinfer1::PluginFieldType::kINT64,
             5},
            {kCodeLutField, tables_.code, nvinfer1::PluginFieldType::kFLOAT32,
             256},
            {kScaleLutField, tables_.scale, nvinfer1::PluginFieldType::kFLOAT32,
             256},
        }},
        field_collection_{kFields, fields_.data()} {}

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
        LutMoePlugin(experts_, top_k_, model_dim_, hidden_dim_, code_bits_,
                     block_, activation_fn_, activation_type_, output_type_,
                     Layout(), tables_, weight_offset_, holder_granule_);
  }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return 1; }

  nvinfer1::DataType InputType(int32_t i) const noexcept {
    switch (i) {
      case 0: return FloatType(activation_type_);
      case 1: return nvinfer1::DataType::kINT32;
      case 2: return nvinfer1::DataType::kFLOAT;
      case 3: return holder_granule_ != 0 ? nvinfer1::DataType::kINT64
                                          : nvinfer1::DataType::kINT8;
      default: return nvinfer1::DataType::kFLOAT;
    }
  }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != kInputs || num_outputs != 1) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    output_types[0] = FloatType(output_type_);
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != kInputs || num_outputs != 1 ||
        position < 0 || position > kInputs) {
      return false;
    }
    const nvinfer1::DataType type =
        position < kInputs ? InputType(position) : FloatType(output_type_);
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
                          const nvinfer1::DimsExprs* shape_inputs,
                          int32_t num_shape_inputs,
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
    return inputs != nullptr && outputs != nullptr && num_inputs == kInputs &&
                   num_outputs == 1
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr && num_inputs == kInputs &&
                   num_outputs == 1
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    static_cast<void>(num_outputs);
    if (inputs == nullptr || num_inputs != kInputs) return 0;
    const LiteRtNvidiaLutMoeShape shape =
        Shape(Rows(inputs[0].max, model_dim_));
    return LiteRtNvidiaLutMoeWorkspaceBytes(&shape);
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    const int64_t rows = Rows(input_desc[0].dims, model_dim_);
    const uint8_t* arena = Arena(input_desc[3].dims, inputs[3]);
    if (rows <= 0 || arena == nullptr ||
        Rows(input_desc[1].dims, top_k_) != rows ||
        Rows(input_desc[2].dims, top_k_) != rows) {
      std::fprintf(stderr, "[%s] bad inputs (rows %lld)\n", kPluginName,
                   static_cast<long long>(rows));
      return 1;
    }
    const LiteRtNvidiaLutMoeShape shape = Shape(rows);
    const float* tensor_scales = static_cast<const float*>(inputs[4]);
    LiteRtNvidiaLutMoeWeights w{};
    w.up_codes = arena + layout_[1];
    w.up_scales = arena + layout_[2];
    w.down_codes = arena + layout_[3];
    w.down_scales = arena + layout_[4];
    w.expert_stride = static_cast<uint64_t>(layout_[0]);
    w.up_tensor_scale = tensor_scales;
    w.down_tensor_scale = tensor_scales + experts_;
    w.code_bits = code_bits_;
    w.block = block_;
    const cudaError_t status = LiteRtNvidiaLaunchLutMoe(
        &shape, &w, &tables_, inputs[0], activation_type_,
        static_cast<const int32_t*>(inputs[1]),
        static_cast<const float*>(inputs[2]), outputs[0], output_type_,
        workspace, stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "[%s] CUDA launch failed: %s\n", kPluginName,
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
  LutMoeLayout Layout() const noexcept {
    LutMoeLayout l;
    l.expert_stride = layout_[0];
    l.up_codes = layout_[1];
    l.up_scales = layout_[2];
    l.down_codes = layout_[3];
    l.down_scales = layout_[4];
    return l;
  }

  LiteRtNvidiaLutMoeShape Shape(int64_t rows) const noexcept {
    return {static_cast<int32_t>(rows), top_k_, experts_, model_dim_,
            hidden_dim_, activation_fn_};
  }

  uint64_t ArenaBytes() const noexcept {
    return static_cast<uint64_t>(layout_[0]) * experts_;
  }

  const uint8_t* Arena(const nvinfer1::Dims& dims,
                       const void* input) const noexcept {
    if (dims.nbDims != 1 || dims.d[0] <= 0 || input == nullptr) return nullptr;
    if (holder_granule_ == 0) {
      return static_cast<uint64_t>(dims.d[0]) >= ArenaBytes()
                 ? static_cast<const uint8_t*>(input)
                 : nullptr;
    }
    const uint64_t granule = static_cast<uint64_t>(holder_granule_);
    const uint64_t holder_bytes =
        static_cast<uint64_t>(dims.d[0]) * sizeof(int64_t);
    if (holder_bytes < granule ||
        static_cast<uint64_t>(weight_offset_) + ArenaBytes() >
            holder_bytes - granule) {
      return nullptr;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
    return reinterpret_cast<const uint8_t*>(segment) + weight_offset_;
  }

  int32_t experts_;
  int32_t top_k_;
  int32_t model_dim_;
  int32_t hidden_dim_;
  int32_t code_bits_;
  int32_t block_;
  int32_t activation_fn_;
  int32_t activation_type_;
  int32_t output_type_;
  int64_t weight_offset_;
  int64_t holder_granule_;
  std::array<int64_t, 5> layout_;
  LiteRtNvidiaLutTables tables_;
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class LutMoePluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  LutMoePluginCreator() noexcept
      : fields_{{
            {kExpertsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kTopKField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kModelDimField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kHiddenDimField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kCodeBitsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kBlockField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kActivationFnField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kActivationTypeField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kOutputTypeField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kWeightOffsetField, nullptr, nvinfer1::PluginFieldType::kINT64, 1},
            {kHolderGranuleField, nullptr, nvinfer1::PluginFieldType::kINT64,
             1},
            {kLayoutField, nullptr, nvinfer1::PluginFieldType::kINT64, 5},
            {kCodeLutField, nullptr, nvinfer1::PluginFieldType::kFLOAT32, 256},
            {kScaleLutField, nullptr, nvinfer1::PluginFieldType::kFLOAT32, 256},
        }},
        field_collection_{kFields, fields_.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    if (fields == nullptr || fields->fields == nullptr) return nullptr;
    int32_t experts = 0, top_k = 0, model_dim = 0, hidden_dim = 0;
    int32_t code_bits = 0, block = 0, activation_fn = 0;
    int32_t activation_type = 0, output_type = 0;
    int64_t weight_offset = 0, holder_granule = 0;
    LutMoeLayout layout;
    LiteRtNvidiaLutTables tables{};
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& f = fields->fields[i];
      if (f.name == nullptr || f.data == nullptr) continue;
      if (f.type == nvinfer1::PluginFieldType::kFLOAT32 && f.length == 256) {
        const float* v = static_cast<const float*>(f.data);
        if (std::strcmp(f.name, kCodeLutField) == 0) {
          std::memcpy(tables.code, v, sizeof(tables.code));
        } else if (std::strcmp(f.name, kScaleLutField) == 0) {
          std::memcpy(tables.scale, v, sizeof(tables.scale));
        }
      } else if (f.type == nvinfer1::PluginFieldType::kINT64) {
        const int64_t* v = static_cast<const int64_t*>(f.data);
        if (std::strcmp(f.name, kLayoutField) == 0 && f.length == 5) {
          layout.expert_stride = v[0];
          layout.up_codes = v[1];
          layout.up_scales = v[2];
          layout.down_codes = v[3];
          layout.down_scales = v[4];
        } else if (f.length == 1) {
          if (std::strcmp(f.name, kWeightOffsetField) == 0) weight_offset = v[0];
          if (std::strcmp(f.name, kHolderGranuleField) == 0) holder_granule = v[0];
        }
      } else if (f.type == nvinfer1::PluginFieldType::kINT32 && f.length == 1) {
        const int32_t v = *static_cast<const int32_t*>(f.data);
        if (std::strcmp(f.name, kExpertsField) == 0) experts = v;
        if (std::strcmp(f.name, kTopKField) == 0) top_k = v;
        if (std::strcmp(f.name, kModelDimField) == 0) model_dim = v;
        if (std::strcmp(f.name, kHiddenDimField) == 0) hidden_dim = v;
        if (std::strcmp(f.name, kCodeBitsField) == 0) code_bits = v;
        if (std::strcmp(f.name, kBlockField) == 0) block = v;
        if (std::strcmp(f.name, kActivationFnField) == 0) activation_fn = v;
        if (std::strcmp(f.name, kActivationTypeField) == 0) activation_type = v;
        if (std::strcmp(f.name, kOutputTypeField) == 0) output_type = v;
      }
    }
    return CreateLutMoePlugin(experts, top_k, model_dim, hidden_dim, code_bits,
                              block, activation_fn, activation_type,
                              output_type, layout, tables, weight_offset,
                              holder_granule);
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

nvinfer1::IPluginV3* CreateLutMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t code_bits, int32_t block, int32_t activation_fn,
    int32_t activation_type, int32_t output_type, const LutMoeLayout& layout,
    const LiteRtNvidiaLutTables& tables, int64_t weight_offset,
    int64_t holder_granule) noexcept {
  const LiteRtNvidiaLutMoeShape shape{1, top_k, experts, model_dim,
                                      hidden_dim, activation_fn};
  if (!LiteRtNvidiaLutMoeSupports(&shape, code_bits, block) ||
      (activation_type != kLiteRtNvidiaLutFloat32 &&
       activation_type != kLiteRtNvidiaLutBf16) ||
      (output_type != kLiteRtNvidiaLutFloat32 &&
       output_type != kLiteRtNvidiaLutBf16) ||
      layout.expert_stride <= 0 || layout.expert_stride % 16 != 0 ||
      layout.up_codes % 16 != 0 || layout.down_codes % 16 != 0) {
    return nullptr;
  }
  if (holder_granule == 0 ? weight_offset != 0
                          : (holder_granule < 16 ||
                             (holder_granule & (holder_granule - 1)) != 0 ||
                             weight_offset < 0 || weight_offset % 16 != 0)) {
    return nullptr;
  }
  return new (std::nothrow) LutMoePlugin(
      experts, top_k, model_dim, hidden_dim, code_bits, block, activation_fn,
      activation_type, output_type, layout, tables, weight_offset,
      holder_granule);
}

void EnsureLutMoePluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(LutMoePluginCreator);

}  // namespace litert::nvidia
