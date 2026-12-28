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
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginName[] = "LiteRtNvidiaLutLinear";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kRowsField[] = "rows";
constexpr char kColumnsField[] = "columns";
constexpr char kWeightOffsetField[] = "weight_offset";
constexpr char kHolderGranuleField[] = "holder_granule";
using PackedFields = lut_plugin::PackedFields<nvinfer1::PluginField>;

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
  explicit LutLinearPlugin(const lut_plugin::Linear& params) noexcept
      : params_(params),
        fields_(params_),
        field_collection_{fields_.count, fields_.fields.data()} {}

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
    return new (std::nothrow) LutLinearPlugin(params_);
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
        num_outputs != 1 || input_types[0] != FloatType(params_.activation_type) ||
        input_types[1] != WeightsType()) {
      return 1;
    }
    output_types[0] = FloatType(params_.output_type);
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
        position == 0   ? FloatType(params_.activation_type)
        : position == 1 ? WeightsType()
                        : FloatType(params_.output_type);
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
    outputs[0].d[outputs[0].nbDims - 1] = expr_builder.constant(params_.rows);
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
    const int64_t rows = ActivationRows(input_desc[0].dims, params_.columns);
    const uint8_t* weights = Weights(input_desc[1].dims, inputs[1]);
    if (rows <= 0 || weights == nullptr) {
      std::fprintf(stderr, "[%s] bad activation rows or weights input\n",
                   kPluginName);
      return 1;
    }
    LiteRtNvidiaLutLinearArgs args{};
    args.activation = inputs[0];
    args.activation_type = params_.activation_type;
    args.output = outputs[0];
    args.output_type = params_.output_type;
    args.rows = static_cast<int32_t>(rows);
    args.input_size = params_.columns;
    args.output_size = params_.rows;
    args.activation_fn = params_.activation_fn;
    args.activation_limit = params_.activation_limit;
    args.weights.codes = weights;
    args.weights.scales = params_.block != 0 ? weights + CodeBytes() : nullptr;
    args.weights.tensor_scale = params_.tensor_scale;
    args.weights.code_bits = params_.code_bits;
    args.weights.block = params_.block;
    const cudaError_t status =
        LiteRtNvidiaLaunchLutLinear(&args, &params_.tables, stream);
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
    return params_.holder_granule != 0 ? nvinfer1::DataType::kINT64
                                       : nvinfer1::DataType::kINT8;
  }

  size_t CodeBytes() const noexcept {
    return static_cast<size_t>(params_.rows) * params_.columns /
           (8 / params_.code_bits);
  }

  size_t WeightBytes() const noexcept {
    return static_cast<size_t>(
        LutLinearWeightBytes(params_.rows, params_.columns, params_.code_bits,
                             params_.block));
  }

  // The packed weights in the weights input: the input itself, or their
  // place in the segment its holder stands for (subbyte_gemv_plugin.cc).
  const uint8_t* Weights(const nvinfer1::Dims& dims,
                         const void* input) const noexcept {
    if (dims.nbDims != 1 || dims.d[0] <= 0 || input == nullptr) {
      return nullptr;
    }
    if (params_.holder_granule == 0) {
      return static_cast<size_t>(dims.d[0]) >= WeightBytes()
                 ? static_cast<const uint8_t*>(input)
                 : nullptr;
    }
    const uint64_t granule = static_cast<uint64_t>(params_.holder_granule);
    const uint64_t holder_bytes =
        static_cast<uint64_t>(dims.d[0]) * sizeof(int64_t);
    if (holder_bytes < granule ||
        static_cast<uint64_t>(params_.weight_offset) + WeightBytes() >
            holder_bytes - granule) {
      return nullptr;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
    return reinterpret_cast<const uint8_t*>(segment) + params_.weight_offset;
  }

  lut_plugin::Linear params_;
  PackedFields fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

nvinfer1::IPluginV3* NewLinearPlugin(lut_plugin::Linear params) noexcept {
  if (!lut_plugin::Valid(params) ||
      !LiteRtNvidiaLutLinearSupports(params.code_bits, params.block,
                                     params.columns, params.rows)) {
    return nullptr;
  }
  if (params.code_format != 0) {
    params.tables = lut::MakeLutTables(
        static_cast<lut::LutCodeFormat>(params.code_format),
        static_cast<lut::LutScaleFormat>(params.scale_format));
  }
  return new (std::nothrow) LutLinearPlugin(params);
}

class LutLinearPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  LutLinearPluginCreator() noexcept
      : fields_(PackedFields::Names<lut_plugin::Linear>()),
        field_collection_{fields_.count, fields_.fields.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char*, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase) noexcept override {
    lut_plugin::Linear params;
    if (fields == nullptr ||
        !lut_plugin::Unpack(fields->fields, fields->nbFields, &params)) {
      return nullptr;
    }
    return NewLinearPlugin(params);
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
  PackedFields fields_;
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
  const int64_t codes = static_cast<int64_t>(columns) * code_bits / 8 * rows;
  const int64_t scales =
      block != 0 ? static_cast<int64_t>(rows) * (columns / block) : 0;
  return codes + scales;
}

nvinfer1::IPluginV3* CreateLutLinearPlugin(
    int32_t rows, int32_t columns, int32_t code_bits, int32_t block,
    float tensor_scale, const LiteRtNvidiaLutTables& tables,
    int32_t activation_fn, int32_t activation_type, int32_t output_type,
    int64_t weight_offset, int64_t holder_granule, float activation_limit,
    int32_t code_format, int32_t scale_format) noexcept {
  return NewLinearPlugin({rows, columns, code_bits, block, tensor_scale,
                          activation_fn, activation_type, output_type,
                          weight_offset, holder_granule, tables,
                          activation_limit, code_format, scale_format});
}

void EnsureLutLinearPluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(LutLinearPluginCreator);

}  // namespace litert::nvidia
