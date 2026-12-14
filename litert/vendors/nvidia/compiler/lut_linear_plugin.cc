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

#include "litert/vendors/nvidia/compiler/lut_linear_plugin.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaLutLinear";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kRowsField[] = "rows";
constexpr char kColumnsField[] = "columns";
constexpr char kCodeBitsField[] = "code_bits";
constexpr char kBlockField[] = "block";
constexpr char kTensorScaleField[] = "tensor_scale";
constexpr char kActivationFnField[] = "activation_fn";
constexpr char kActivationTypeField[] = "activation_type";
constexpr char kOutputTypeField[] = "output_type";
constexpr char kWeightOffsetField[] = "weight_offset";
constexpr char kHolderGranuleField[] = "holder_granule";
constexpr char kCodeLutField[] = "code_lut";
constexpr char kScaleLutField[] = "scale_lut";
constexpr int kFields = 12;

nvinfer1::DataType FloatType(int32_t type) {
  return type == kLiteRtNvidiaLutBf16 ? nvinfer1::DataType::kBF16
                                      : nvinfer1::DataType::kFLOAT;
}

int64_t ActivationRows(const nvinfer1::Dims& dims, int32_t columns) {
  if (dims.nbDims < 1 || dims.d[dims.nbDims - 1] != columns) return 0;
  int64_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    rows *= dims.d[i];
  }
  return rows;
}

class LutLinearPlugin final : public nvinfer1::IPluginV3,
                              public nvinfer1::IPluginV3OneCore,
                              public nvinfer1::IPluginV3OneBuild,
                              public nvinfer1::IPluginV3OneRuntime {
 public:
  LutLinearPlugin(int32_t rows, int32_t columns, int32_t code_bits,
                  int32_t block, float tensor_scale,
                  const LiteRtNvidiaLutTables& tables, int32_t activation_fn,
                  int32_t activation_type, int32_t output_type,
                  int64_t weight_offset, int64_t holder_granule) noexcept
      : rows_(rows),
        columns_(columns),
        code_bits_(code_bits),
        block_(block),
        tensor_scale_(tensor_scale),
        tables_(tables),
        activation_fn_(activation_fn),
        activation_type_(activation_type),
        output_type_(output_type),
        weight_offset_(weight_offset),
        holder_granule_(holder_granule),
        fields_{{
            {kRowsField, &rows_, nvinfer1::PluginFieldType::kINT32, 1},
            {kColumnsField, &columns_, nvinfer1::PluginFieldType::kINT32, 1},
            {kCodeBitsField, &code_bits_, nvinfer1::PluginFieldType::kINT32, 1},
            {kBlockField, &block_, nvinfer1::PluginFieldType::kINT32, 1},
            {kTensorScaleField, &tensor_scale_,
             nvinfer1::PluginFieldType::kFLOAT32, 1},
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
    return new (std::nothrow) LutLinearPlugin(
        rows_, columns_, code_bits_, block_, tensor_scale_, tables_,
        activation_fn_, activation_type_, output_type_, weight_offset_,
        holder_granule_);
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
    if (output_types == nullptr || input_types == nullptr || num_inputs != 2 ||
        num_outputs != 1 || input_types[0] != FloatType(activation_type_) ||
        input_types[1] != WeightsType()) {
      return 1;
    }
    output_types[0] = FloatType(output_type_);
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != 2 || num_outputs != 1 ||
        position < 0 || position > 2) {
      return false;
    }
    const nvinfer1::DataType type =
        position == 0   ? FloatType(activation_type_)
        : position == 1 ? WeightsType()
                        : FloatType(output_type_);
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
                          const nvinfer1::DimsExprs* shape_inputs,
                          int32_t num_shape_inputs,
                          nvinfer1::DimsExprs* outputs, int32_t num_outputs,
                          nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != 2 ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims < 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    outputs[0].d[outputs[0].nbDims - 1] = expr_builder.constant(rows_);
    return outputs[0].d[outputs[0].nbDims - 1] != nullptr ? 0 : 1;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr && num_inputs == 2 &&
                   num_outputs == 1
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr && num_inputs == 2 &&
                   num_outputs == 1
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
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
    const int64_t rows = ActivationRows(input_desc[0].dims, columns_);
    const uint8_t* weights = Weights(input_desc[1].dims, inputs[1]);
    if (rows <= 0 || weights == nullptr) {
      std::fprintf(stderr, "[%s] bad activation rows or weights input\n",
                   kPluginName);
      return 1;
    }
    LiteRtNvidiaLutLinearArgs args{};
    args.activation = inputs[0];
    args.activation_type = activation_type_;
    args.output = outputs[0];
    args.output_type = output_type_;
    args.rows = static_cast<int32_t>(rows);
    args.input_size = columns_;
    args.output_size = rows_;
    args.activation_fn = activation_fn_;
    args.weights.codes = weights;
    args.weights.scales = block_ != 0 ? weights + CodeBytes() : nullptr;
    args.weights.tensor_scale = tensor_scale_;
    args.weights.code_bits = code_bits_;
    args.weights.block = block_;
    const cudaError_t status =
        LiteRtNvidiaLaunchLutLinear(&args, &tables_, stream);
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
  nvinfer1::DataType WeightsType() const noexcept {
    return holder_granule_ != 0 ? nvinfer1::DataType::kINT64
                                : nvinfer1::DataType::kINT8;
  }

  size_t CodeBytes() const noexcept {
    return static_cast<size_t>(rows_) * columns_ * code_bits_ / 8;
  }

  size_t WeightBytes() const noexcept {
    return static_cast<size_t>(
        LutLinearWeightBytes(rows_, columns_, code_bits_, block_));
  }

  // The packed weights in the weights input: the input itself, or their
  // place in the segment its holder stands for (subbyte_gemv_plugin.cc).
  const uint8_t* Weights(const nvinfer1::Dims& dims,
                         const void* input) const noexcept {
    if (dims.nbDims != 1 || dims.d[0] <= 0 || input == nullptr) {
      return nullptr;
    }
    if (holder_granule_ == 0) {
      return static_cast<size_t>(dims.d[0]) >= WeightBytes()
                 ? static_cast<const uint8_t*>(input)
                 : nullptr;
    }
    const uint64_t granule = static_cast<uint64_t>(holder_granule_);
    const uint64_t holder_bytes =
        static_cast<uint64_t>(dims.d[0]) * sizeof(int64_t);
    if (holder_bytes < granule ||
        static_cast<uint64_t>(weight_offset_) + WeightBytes() >
            holder_bytes - granule) {
      return nullptr;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
    return reinterpret_cast<const uint8_t*>(segment) + weight_offset_;
  }

  int32_t rows_;
  int32_t columns_;
  int32_t code_bits_;
  int32_t block_;
  float tensor_scale_;
  LiteRtNvidiaLutTables tables_;
  int32_t activation_fn_;
  int32_t activation_type_;
  int32_t output_type_;
  int64_t weight_offset_;
  int64_t holder_granule_;
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class LutLinearPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  LutLinearPluginCreator() noexcept
      : fields_{{
            {kRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kColumnsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kCodeBitsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kBlockField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kTensorScaleField, nullptr, nvinfer1::PluginFieldType::kFLOAT32,
             1},
            {kActivationFnField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kActivationTypeField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kOutputTypeField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kWeightOffsetField, nullptr, nvinfer1::PluginFieldType::kINT64, 1},
            {kHolderGranuleField, nullptr, nvinfer1::PluginFieldType::kINT64,
             1},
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
    int32_t rows = 0, columns = 0, code_bits = 0, block = 0;
    int32_t activation_fn = 0, activation_type = 0, output_type = 0;
    float tensor_scale = 1.0f;
    int64_t weight_offset = 0, holder_granule = 0;
    LiteRtNvidiaLutTables tables{};
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& f = fields->fields[i];
      if (f.name == nullptr || f.data == nullptr) continue;
      if (f.type == nvinfer1::PluginFieldType::kFLOAT32) {
        const float* v = static_cast<const float*>(f.data);
        if (std::strcmp(f.name, kTensorScaleField) == 0 && f.length == 1) {
          tensor_scale = v[0];
        } else if (std::strcmp(f.name, kCodeLutField) == 0 && f.length == 256) {
          std::memcpy(tables.code, v, sizeof(tables.code));
        } else if (std::strcmp(f.name, kScaleLutField) == 0 &&
                   f.length == 256) {
          std::memcpy(tables.scale, v, sizeof(tables.scale));
        }
      } else if (f.type == nvinfer1::PluginFieldType::kINT64 && f.length == 1) {
        const int64_t v = *static_cast<const int64_t*>(f.data);
        if (std::strcmp(f.name, kWeightOffsetField) == 0) weight_offset = v;
        if (std::strcmp(f.name, kHolderGranuleField) == 0) holder_granule = v;
      } else if (f.type == nvinfer1::PluginFieldType::kINT32 && f.length == 1) {
        const int32_t v = *static_cast<const int32_t*>(f.data);
        if (std::strcmp(f.name, kRowsField) == 0) rows = v;
        if (std::strcmp(f.name, kColumnsField) == 0) columns = v;
        if (std::strcmp(f.name, kCodeBitsField) == 0) code_bits = v;
        if (std::strcmp(f.name, kBlockField) == 0) block = v;
        if (std::strcmp(f.name, kActivationFnField) == 0) activation_fn = v;
        if (std::strcmp(f.name, kActivationTypeField) == 0) activation_type = v;
        if (std::strcmp(f.name, kOutputTypeField) == 0) output_type = v;
      }
    }
    return CreateLutLinearPlugin(rows, columns, code_bits, block, tensor_scale,
                                 tables, activation_fn, activation_type,
                                 output_type, weight_offset, holder_granule);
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

constexpr char kGatherPluginName[] = "LiteRtNvidiaRowGather";
constexpr char kInt8TableField[] = "int8_table";
constexpr int kBaseGatherFields = 4;
constexpr int kMaxGatherFields = 5;

class RowGatherPlugin final : public nvinfer1::IPluginV3,
                              public nvinfer1::IPluginV3OneCore,
                              public nvinfer1::IPluginV3OneBuild,
                              public nvinfer1::IPluginV3OneRuntime {
 public:
  RowGatherPlugin(int32_t rows, int32_t columns, int64_t weight_offset,
                  int64_t holder_granule, bool int8_table) noexcept
      : rows_(rows),
        columns_(columns),
        weight_offset_(weight_offset),
        holder_granule_(holder_granule),
        int8_table_(int8_table ? 1 : 0),
        fields_{{
            {kRowsField, &rows_, nvinfer1::PluginFieldType::kINT32, 1},
            {kColumnsField, &columns_, nvinfer1::PluginFieldType::kINT32, 1},
            {kWeightOffsetField, &weight_offset_,
             nvinfer1::PluginFieldType::kINT64, 1},
            {kHolderGranuleField, &holder_granule_,
             nvinfer1::PluginFieldType::kINT64, 1},
            {kInt8TableField, &int8_table_, nvinfer1::PluginFieldType::kINT32,
             1},
        }},
        field_collection_{
            int8_table_ != 0 ? kMaxGatherFields : kBaseGatherFields,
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
    return new (std::nothrow) RowGatherPlugin(
        rows_, columns_, weight_offset_, holder_granule_, int8_table_ != 0);
  }

  const char* getPluginName() const noexcept override {
    return kGatherPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t NumInputs() const noexcept { return int8_table_ != 0 ? 3 : 2; }

  nvinfer1::DataType TableType() const noexcept {
    if (holder_granule_ != 0) return nvinfer1::DataType::kINT64;
    return int8_table_ != 0 ? nvinfer1::DataType::kINT8
                            : nvinfer1::DataType::kFLOAT;
  }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != NumInputs() || num_outputs != 1 ||
        input_types[0] != nvinfer1::DataType::kINT32 ||
        input_types[1] != TableType() ||
        (int8_table_ != 0 && input_types[2] != nvinfer1::DataType::kFLOAT)) {
      return 1;
    }
    output_types[0] = nvinfer1::DataType::kFLOAT;
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() || num_outputs != 1 ||
        position < 0 || position > num_inputs) {
      return false;
    }
    nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
    if (position == 0) {
      type = nvinfer1::DataType::kINT32;
    } else if (position == 1) {
      type = TableType();
    }
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
                          const nvinfer1::DimsExprs* shape_inputs,
                          int32_t num_shape_inputs,
                          nvinfer1::DimsExprs* outputs, int32_t num_outputs,
                          nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != 1 ||
        inputs[0].nbDims >= nvinfer1::Dims::MAX_DIMS) {
      return 1;
    }
    outputs[0] = inputs[0];
    outputs[0].nbDims = inputs[0].nbDims + 1;
    outputs[0].d[inputs[0].nbDims] = expr_builder.constant(columns_);
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == 1
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == 1
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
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
    int64_t count = 1;
    for (int i = 0; i < input_desc[0].dims.nbDims; ++i) {
      count *= input_desc[0].dims.d[i];
    }
    const void* table = Table(input_desc[1].dims, inputs[1]);
    if (table == nullptr) {
      std::fprintf(stderr, "[%s] bad table input\n", kGatherPluginName);
      return 1;
    }
    if (int8_table_ != 0 &&
        (inputs[2] == nullptr || input_desc[2].dims.nbDims != 1 ||
         input_desc[2].dims.d[0] != rows_)) {
      std::fprintf(stderr, "[%s] bad scales input\n", kGatherPluginName);
      return 1;
    }
    const cudaError_t status =
        int8_table_ != 0 ? LiteRtNvidiaLaunchRowGatherInt8(
                               static_cast<const int8_t*>(table),
                               static_cast<const float*>(inputs[2]), rows_,
                               columns_, static_cast<const int32_t*>(inputs[0]),
                               static_cast<int32_t>(count),
                               static_cast<float*>(outputs[0]), stream)
                         : LiteRtNvidiaLaunchRowGather(
                               static_cast<const float*>(table), rows_,
                               columns_, static_cast<const int32_t*>(inputs[0]),
                               static_cast<int32_t>(count),
                               static_cast<float*>(outputs[0]), stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "[%s] CUDA launch failed: %s\n", kGatherPluginName,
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
  uint64_t TableBytes() const noexcept {
    const uint64_t element_bytes = int8_table_ != 0 ? 1 : sizeof(float);
    return static_cast<uint64_t>(rows_) * columns_ * element_bytes;
  }

  const void* Table(const nvinfer1::Dims& dims,
                    const void* input) const noexcept {
    if (input == nullptr) return nullptr;
    if (holder_granule_ == 0) return input;
    if (dims.nbDims != 1 || dims.d[0] <= 0) return nullptr;
    const uint64_t granule = static_cast<uint64_t>(holder_granule_);
    const uint64_t holder_bytes =
        static_cast<uint64_t>(dims.d[0]) * sizeof(int64_t);
    if (holder_bytes < granule ||
        static_cast<uint64_t>(weight_offset_) + TableBytes() >
            holder_bytes - granule) {
      return nullptr;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
    return reinterpret_cast<const uint8_t*>(segment) + weight_offset_;
  }

  int32_t rows_;
  int32_t columns_;
  int64_t weight_offset_;
  int64_t holder_granule_;
  int32_t int8_table_;
  std::array<nvinfer1::PluginField, kMaxGatherFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class RowGatherPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  RowGatherPluginCreator() noexcept
      : fields_{{
            {kRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kColumnsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kWeightOffsetField, nullptr, nvinfer1::PluginFieldType::kINT64, 1},
            {kHolderGranuleField, nullptr, nvinfer1::PluginFieldType::kINT64,
             1},
            {kInt8TableField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        }},
        field_collection_{kMaxGatherFields, fields_.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    if (fields == nullptr || fields->fields == nullptr) return nullptr;
    int32_t rows = 0, columns = 0, int8_table = 0;
    int64_t weight_offset = 0, holder_granule = 0;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& f = fields->fields[i];
      if (f.name == nullptr || f.data == nullptr || f.length != 1) continue;
      if (f.type == nvinfer1::PluginFieldType::kINT64) {
        const int64_t v = *static_cast<const int64_t*>(f.data);
        if (std::strcmp(f.name, kWeightOffsetField) == 0) weight_offset = v;
        if (std::strcmp(f.name, kHolderGranuleField) == 0) holder_granule = v;
      } else if (f.type == nvinfer1::PluginFieldType::kINT32) {
        const int32_t v = *static_cast<const int32_t*>(f.data);
        if (std::strcmp(f.name, kRowsField) == 0) rows = v;
        if (std::strcmp(f.name, kColumnsField) == 0) columns = v;
        if (std::strcmp(f.name, kInt8TableField) == 0) int8_table = v;
      }
    }
    return CreateRowGatherPlugin(rows, columns, weight_offset, holder_granule,
                                 int8_table != 0);
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override {
    return kGatherPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  std::array<nvinfer1::PluginField, kMaxGatherFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateRowGatherPlugin(int32_t rows, int32_t columns,
                                           int64_t weight_offset,
                                           int64_t holder_granule,
                                           bool int8_table) noexcept {
  if (rows <= 0 || columns <= 0 || columns % 4 != 0) return nullptr;
  if (holder_granule == 0 ? weight_offset != 0
                          : (holder_granule < 16 ||
                             (holder_granule & (holder_granule - 1)) != 0 ||
                             weight_offset < 0 || weight_offset % 16 != 0)) {
    return nullptr;
  }
  return new (std::nothrow)
      RowGatherPlugin(rows, columns, weight_offset, holder_granule, int8_table);
}

REGISTER_TENSORRT_PLUGIN(RowGatherPluginCreator);

int64_t LutLinearWeightBytes(int32_t rows, int32_t columns, int32_t code_bits,
                             int32_t block) noexcept {
  const int64_t codes = static_cast<int64_t>(rows) * columns * code_bits / 8;
  const int64_t scales =
      block != 0 ? static_cast<int64_t>(rows) * (columns / block) : 0;
  return codes + scales;
}

nvinfer1::IPluginV3* CreateLutLinearPlugin(
    int32_t rows, int32_t columns, int32_t code_bits, int32_t block,
    float tensor_scale, const LiteRtNvidiaLutTables& tables,
    int32_t activation_fn, int32_t activation_type, int32_t output_type,
    int64_t weight_offset, int64_t holder_granule) noexcept {
  if (rows <= 0 ||
      !LiteRtNvidiaLutLinearSupports(code_bits, block, columns, rows) ||
      activation_fn < kLiteRtNvidiaLutActivationNone ||
      activation_fn > kLiteRtNvidiaLutActivationReluSquare ||
      (activation_type != kLiteRtNvidiaLutFloat32 &&
       activation_type != kLiteRtNvidiaLutBf16) ||
      (output_type != kLiteRtNvidiaLutFloat32 &&
       output_type != kLiteRtNvidiaLutBf16) ||
      !(tensor_scale == tensor_scale)) {
    return nullptr;
  }
  // Without a holder the weights input is the packed weights; with one the
  // granule is a power of two and the codes start 16-byte aligned.
  if (holder_granule == 0 ? weight_offset != 0
                          : (holder_granule < 16 ||
                             (holder_granule & (holder_granule - 1)) != 0 ||
                             weight_offset < 0 || weight_offset % 16 != 0)) {
    return nullptr;
  }
  return new (std::nothrow) LutLinearPlugin(
      rows, columns, code_bits, block, tensor_scale, tables, activation_fn,
      activation_type, output_type, weight_offset, holder_granule);
}

void EnsureLutLinearPluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(LutLinearPluginCreator);

}  // namespace litert::nvidia
