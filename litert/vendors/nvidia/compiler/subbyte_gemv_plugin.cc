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

#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/concat_last_axis_plugin.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_prologue_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace litert::nvidia {
namespace {

// Debug: LITERT_NVIDIA_PLUGIN_SKIP, a comma list of plugin families whose
// launches are skipped (the outputs are garbage): measures what each family
// costs a step. Read once per library.
bool SkipPluginFamily(const char* family) {
  static const char* const value = std::getenv("LITERT_NVIDIA_PLUGIN_SKIP");
  if (value == nullptr || value[0] == '\0') return false;
  const char* at = value;
  const size_t length = std::strlen(family);
  while (*at != '\0') {
    const char* end = std::strchr(at, ',');
    const size_t item = end == nullptr ? std::strlen(at) : end - at;
    if (item == length && std::strncmp(at, family, length) == 0) return true;
    if (end == nullptr) break;
    at = end + 1;
  }
  return false;
}

constexpr char kPluginName[] = "LiteRtNvidiaSubbyteGemv";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kBitWidthField[] = "bit_width";
constexpr char kRowsField[] = "rows";
constexpr char kColumnsField[] = "columns";
constexpr char kGateField[] = "gate";
constexpr char kGemmField[] = "gemm";
constexpr char kWeightOffsetField[] = "weight_offset";
constexpr char kHolderGranuleField[] = "holder_granule";
constexpr char kScaleBlockField[] = "scale_block";
constexpr char kScaleOffsetField[] = "scale_offset";
constexpr char kNormEpsField[] = "norm_eps";
constexpr char kNormMultiplierField[] = "norm_multiplier";
constexpr char kRowPositionsField[] = "row_positions";
constexpr char kInt8BlockwiseField[] = "int8_blockwise";
// Written only when set, so that the plugins of every other engine serialize
// as before: a plugin of a batched decode engine (several sequence slots),
// whose rows are separate sequences, each to get the bits it gets alone.
constexpr char kSlotRowsField[] = "slot_rows";
constexpr int kFields = 14;

// The activation rows [..., columns] of a descriptor, or 0.
int64_t ActivationRows(const nvinfer1::Dims& dims, int32_t columns) {
  if (dims.nbDims < 1 || dims.d[dims.nbDims - 1] != columns) {
    return 0;
  }
  int64_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || dims.d[i] > std::numeric_limits<int32_t>::max() ||
        rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    rows *= dims.d[i];
  }
  return rows;
}

class SubbyteGemvPlugin final : public nvinfer1::IPluginV3,
                                public nvinfer1::IPluginV3OneCore,
                                public nvinfer1::IPluginV3OneBuild,
                                public nvinfer1::IPluginV3OneRuntime {
 public:
  SubbyteGemvPlugin(int32_t bit_width, int32_t rows, int32_t columns,
                    int32_t gate, int32_t gemm, int64_t weight_offset,
                    int64_t holder_granule, int32_t scale_block,
                    int64_t scale_offset, float norm_eps, float norm_multiplier,
                    int32_t row_positions, int32_t int8_blockwise,
                    int32_t slot_rows = 0) noexcept
      : bit_width_(bit_width),
        rows_(rows),
        columns_(columns),
        gate_(gate),
        gemm_(gemm),
        weight_offset_(weight_offset),
        holder_granule_(holder_granule),
        scale_block_(scale_block),
        scale_offset_(scale_offset),
        norm_eps_(norm_eps),
        norm_multiplier_(norm_multiplier),
        row_positions_(row_positions),
        int8_blockwise_(int8_blockwise),
        slot_rows_(slot_rows),
        fields_{
            {{kBitWidthField, &bit_width_, nvinfer1::PluginFieldType::kINT32,
              1},
             {kRowsField, &rows_, nvinfer1::PluginFieldType::kINT32, 1},
             {kColumnsField, &columns_, nvinfer1::PluginFieldType::kINT32, 1},
             {kGateField, &gate_, nvinfer1::PluginFieldType::kINT32, 1},
             {kGemmField, &gemm_, nvinfer1::PluginFieldType::kINT32, 1},
             {kWeightOffsetField, &weight_offset_,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kHolderGranuleField, &holder_granule_,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kScaleBlockField, &scale_block_,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kScaleOffsetField, &scale_offset_,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kNormEpsField, &norm_eps_, nvinfer1::PluginFieldType::kFLOAT32,
              1},
             {kNormMultiplierField, &norm_multiplier_,
              nvinfer1::PluginFieldType::kFLOAT32, 1},
             {kRowPositionsField, &row_positions_,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kInt8BlockwiseField, &int8_blockwise_,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kSlotRowsField, &slot_rows_, nvinfer1::PluginFieldType::kINT32,
              1}}},
        field_collection_{
            static_cast<int32_t>(fields_.size()) - (slot_rows != 0 ? 0 : 1),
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

  // This plugin for slot rows (kSlotRowsField), or null when it is not a
  // blockwise GEMV.
  nvinfer1::IPluginV3* SlotRowsTwin() const noexcept {
    if (gemm_ != 0) return nullptr;
    // The per-channel kernel (int2_gemv.cu) keeps every row's sums in the
    // order of a row alone at any row count: the plugin itself.
    if (scale_block_ == 0) {
      return new (std::nothrow) SubbyteGemvPlugin(
          bit_width_, rows_, columns_, gate_, gemm_, weight_offset_,
          holder_granule_, scale_block_, scale_offset_, norm_eps_,
          norm_multiplier_, row_positions_, int8_blockwise_, slot_rows_);
    }
    return new (std::nothrow) SubbyteGemvPlugin(
        bit_width_, rows_, columns_, gate_, gemm_, weight_offset_,
        holder_granule_, scale_block_, scale_offset_, norm_eps_,
        norm_multiplier_, row_positions_, int8_blockwise_, /*slot_rows=*/1);
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) SubbyteGemvPlugin(
        bit_width_, rows_, columns_, gate_, gemm_, weight_offset_,
        holder_granule_, scale_block_, scale_offset_, norm_eps_,
        norm_multiplier_, row_positions_, int8_blockwise_, slot_rows_);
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
    const nvinfer1::DataType type =
        position < num_inputs ? InputType(position) : nvinfer1::DataType::kBF16;
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims < 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    outputs[0].d[outputs[0].nbDims - 1] =
        expr_builder.constant(OutputChannels());
    return outputs[0].d[outputs[0].nbDims - 1] != nullptr ? 0 : 1;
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
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == InputCount() && num_outputs == 1
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    if (inputs == nullptr || num_inputs != InputCount() || num_outputs != 1) {
      return 0;
    }
    if (gemm_ == 0) {
      return 0;
    }
    const LiteRtNvidiaGemmShape shape =
        GemmShape(ActivationRows(inputs[0].max, columns_));
    // Whichever kernel runs at enqueue: the fp16 one, or the int8 one on
    // the weights it takes.
    return std::max(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape),
                    LiteRtNvidiaInt8GemmWorkspaceBytes(&shape));
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    if (SkipPluginFamily("gemv")) return 0;
    // One activation row (decode) or a few (a verify step) are a batched
    // GEMV; many rows (prefill) are a GEMM on the tensor cores. Both read the
    // row-major weights.
    const int64_t rows = ActivationRows(input_desc[0].dims, columns_);
    cudaError_t status = cudaErrorInvalidValue;
    const uint8_t* weights = Weights(input_desc[1].dims, inputs[1]);
    const void* scales = Scales(input_desc[2].dims, inputs[2]);
    const float* norm_scale =
        norm_eps_ >= 0.0f ? static_cast<const float*>(inputs[3]) : nullptr;
    // The rows' positions, one per row, tell the chunk's rows from the
    // padding past them (LITERT_NVIDIA_GEMM_INT8_REAL_ROWS=0: every row
    // chooses the int8 path's outlier dims, as before).
    const int32_t* positions = nullptr;
    if (row_positions_ != 0 && Int8RealRowsEnabled() &&
        Elements(input_desc[InputCount() - 1].dims) == rows) {
      positions = static_cast<const int32_t*>(inputs[InputCount() - 1]);
    }
    if (weights == nullptr || scales == nullptr ||
        (norm_eps_ >= 0.0f && norm_scale == nullptr)) {
      // The weights or scales input does not hold this plugin's.
    } else if (gemm_ == 0) {
      if (rows < 1 || rows > kLiteRtNvidiaSubbyteGemvMaxRows) {
      } else if (scale_block_ != 0 && slot_rows_ != 0) {
        status = LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            inputs[0], weights, scales, norm_scale, norm_eps_, norm_multiplier_,
            outputs[0], static_cast<int>(rows), columns_, OutputChannels(),
            gate_, stream);
      } else if (scale_block_ != 0) {
        status = LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
            inputs[0], weights, scales, norm_scale, norm_eps_, norm_multiplier_,
            outputs[0], static_cast<int>(rows), columns_, OutputChannels(),
            gate_, stream);
      } else if (norm_scale != nullptr) {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            inputs[0], weights, scales, norm_scale, norm_eps_, norm_multiplier_,
            outputs[0], bit_width_, static_cast<int>(rows), columns_, rows_,
            stream);
      } else {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
            inputs[0], weights, scales, outputs[0], bit_width_,
            static_cast<int>(rows), columns_, rows_, stream);
      }
    } else {
      const LiteRtNvidiaGemmShape shape = GemmShape(rows);
      if (LiteRtNvidiaSubbyteGemmWeightBytes(&shape) == WeightBytes()) {
        // Signed INT8 per-channel weights take the FP16 tensor-core kernel
        // (subbyte_gemm_w8.cu). Signed INT4 weights take the int8 tensor cores
        // for per-channel products, and blockwise ones with
        // LITERT_NVIDIA_GEMM_INT8_BLOCKWISE=1 (LITERT_NVIDIA_GEMM_INT8=0 keeps
        // the fp16 kernel for every INT4 product).
        if (bit_width_ == 8) {
          status = LiteRtNvidiaLaunchBf16Int8GemmNormed(
              &shape, inputs[0], norm_scale, norm_eps_, norm_multiplier_,
              weights, scales, outputs[0], workspace, stream);
        } else if (Int8GemmEnabled() && LiteRtNvidiaInt8GemmSupports(&shape) &&
                   (scale_block_ == 0 ||
                    Int8BlockwiseEnabled(int8_blockwise_))) {
          status = LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
              &shape, inputs[0], positions, norm_scale, norm_eps_,
              norm_multiplier_, weights, scales, outputs[0], workspace, stream);
        } else {
          status = LiteRtNvidiaLaunchBf16Int4GemmNormed(
              &shape, inputs[0], norm_scale, norm_eps_, norm_multiplier_,
              weights, scales, outputs[0], workspace, stream);
        }
      }
    }
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaSubbyteGemv] CUDA launch failed: %s (%d): "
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
  // With a gate the weights hold the gate and the up projection.
  int32_t OutputChannels() const noexcept {
    return gate_ != 0 ? rows_ / 2 : rows_;
  }

  static bool Int8GemmEnabled() noexcept {
    static const bool enabled = [] {
      const char* value = std::getenv("LITERT_NVIDIA_GEMM_INT8");
      return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
  }

  // Whether a blockwise product (an fp16 scale per 32 input dims) takes the
  // int8 tensor cores too: as compiled (the int8_blockwise field), unless
  // LITERT_NVIDIA_GEMM_INT8_BLOCKWISE=0 or =1 says otherwise; read once per
  // process.
  static bool Int8BlockwiseEnabled(int32_t compiled) noexcept {
    static const int forced = [] {
      const char* value = std::getenv("LITERT_NVIDIA_GEMM_INT8_BLOCKWISE");
      if (value == nullptr || value[0] == '\0') return -1;
      return std::strcmp(value, "0") == 0 ? 0 : 1;
    }();
    return forced < 0 ? compiled != 0 : forced != 0;
  }

  // Whether the int8 path chooses its outlier dims over the chunk's rows
  // alone when the rows' positions are an input; the padding past them holds
  // what its attention averaged from the cache, a previous conversation's
  // values included. On unless =0; read once per process.
  static bool Int8RealRowsEnabled() noexcept {
    static const bool enabled = [] {
      const char* value = std::getenv("LITERT_NVIDIA_GEMM_INT8_REAL_ROWS");
      return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
  }

  // The element count of static `dims`, or -1.
  static int64_t Elements(const nvinfer1::Dims& dims) noexcept {
    int64_t count = 1;
    for (int32_t i = 0; i < dims.nbDims; ++i) {
      if (dims.d[i] < 0) return -1;
      count *= dims.d[i];
    }
    return count;
  }

  LiteRtNvidiaGemmShape GemmShape(int64_t rows) const noexcept {
    return {static_cast<int32_t>(rows),
            columns_,
            OutputChannels(),
            gate_,
            scale_block_,
            bit_width_};
  }

  nvinfer1::DataType WeightsType() const noexcept {
    return holder_granule_ != 0 ? nvinfer1::DataType::kINT64
                                : nvinfer1::DataType::kINT8;
  }

  // A fused RMS norm (norm_eps >= 0) adds its FP32 scale vector as a
  // fourth input; the rows' positions (row_positions) come last, INT32.
  int32_t InputCount() const noexcept {
    return 3 + (norm_eps_ >= 0.0f ? 1 : 0) + (row_positions_ != 0 ? 1 : 0);
  }

  nvinfer1::DataType InputType(int32_t index) const noexcept {
    switch (index) {
      case 0:
        return nvinfer1::DataType::kBF16;
      case 1:
        return WeightsType();
      case 2:
        return ScalesType();
      default:
        return row_positions_ != 0 && index == InputCount() - 1
                   ? nvinfer1::DataType::kINT32
                   : nvinfer1::DataType::kFLOAT;
    }
  }

  // Per-channel scales are a BF16 input, blockwise scales an FP16 input or
  // the holder.
  nvinfer1::DataType ScalesType() const noexcept {
    if (scale_block_ == 0) {
      return nvinfer1::DataType::kBF16;
    }
    return scale_offset_ >= 0 ? nvinfer1::DataType::kINT64
                              : nvinfer1::DataType::kHALF;
  }

  // The packed bytes of the row-major weights [rows, columns].
  size_t WeightBytes() const noexcept {
    return static_cast<size_t>(rows_) * columns_ * bit_width_ / 8;
  }

  // The bytes of the scales: BF16 per channel or FP16 per block.
  size_t ScaleBytes() const noexcept {
    return scale_block_ == 0 ? static_cast<size_t>(rows_) * sizeof(uint16_t)
                             : static_cast<size_t>(rows_) *
                                   (columns_ / scale_block_) * sizeof(uint16_t);
  }

  // The segment a holder input of `dims` at `input` stands for, if `bytes`
  // at `offset` into it fit; nullptr otherwise. The holder is one granule
  // larger than its segment, which starts at the first granule boundary.
  const uint8_t* InHolder(const nvinfer1::Dims& dims, const void* input,
                          int64_t offset, size_t bytes) const noexcept {
    const uint64_t granule = static_cast<uint64_t>(holder_granule_);
    const uint64_t holder_bytes =
        static_cast<uint64_t>(dims.d[0]) * sizeof(int64_t);
    if (granule == 0 || holder_bytes < granule || offset < 0 ||
        static_cast<uint64_t>(offset) + bytes > holder_bytes - granule) {
      return nullptr;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
    return reinterpret_cast<const uint8_t*>(segment) + offset;
  }

  // The packed weights in the weights input of `dims` at `input`, or nullptr
  // if the input is too small for them.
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
    return InHolder(dims, input, weight_offset_, WeightBytes());
  }

  // The scales in the scales input of `dims` at `input`: the input itself,
  // or their place in the holder.
  const void* Scales(const nvinfer1::Dims& dims,
                     const void* input) const noexcept {
    if (input == nullptr) {
      return nullptr;
    }
    if (scale_block_ == 0 || scale_offset_ < 0) {
      return input;
    }
    if (dims.nbDims != 1 || dims.d[0] <= 0) {
      return nullptr;
    }
    return InHolder(dims, input, scale_offset_, ScaleBytes());
  }

  int32_t bit_width_;
  int32_t rows_;
  int32_t columns_;
  int32_t gate_;
  int32_t gemm_;
  int64_t weight_offset_;
  int64_t holder_granule_;
  int32_t scale_block_;
  int64_t scale_offset_;
  float norm_eps_;  // < 0: no fused norm
  float norm_multiplier_;
  int32_t row_positions_;  // 1: the rows' positions are the last input
  int32_t int8_blockwise_;  // 1: blockwise products take the int8 kernel
  int32_t slot_rows_;       // 1: each row is its own sequence (kSlotRowsField)
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class SubbyteGemvPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  SubbyteGemvPluginCreator() noexcept
      : fields_{
            {{kBitWidthField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kColumnsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kGateField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kGemmField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kWeightOffsetField, nullptr, nvinfer1::PluginFieldType::kINT64,
              1},
             {kHolderGranuleField, nullptr, nvinfer1::PluginFieldType::kINT64,
              1},
             {kScaleBlockField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kScaleOffsetField, nullptr, nvinfer1::PluginFieldType::kINT64, 1},
             {kNormEpsField, nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1},
             {kNormMultiplierField, nullptr,
              nvinfer1::PluginFieldType::kFLOAT32, 1},
             {kRowPositionsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kInt8BlockwiseField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kSlotRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1}}},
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
    int32_t bit_width = 0;
    int32_t rows = 0;
    int32_t columns = 0;
    int32_t gate = 0;
    int32_t gemm = 0;
    int64_t weight_offset = 0;
    int64_t holder_granule = 0;
    int32_t scale_block = 0;
    int64_t scale_offset = -1;
    float norm_eps = -1.0f;
    float norm_multiplier = 1.0f;
    int32_t row_positions = 0;
    int32_t int8_blockwise = 0;
    int32_t slot_rows = 0;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr ||
          field.length != 1) {
        continue;
      }
      if (field.type == nvinfer1::PluginFieldType::kFLOAT32) {
        const float value = *static_cast<const float*>(field.data);
        if (std::strcmp(field.name, kNormEpsField) == 0) {
          norm_eps = value;
        } else if (std::strcmp(field.name, kNormMultiplierField) == 0) {
          norm_multiplier = value;
        }
        continue;
      }
      if (field.type == nvinfer1::PluginFieldType::kINT64) {
        const int64_t wide = *static_cast<const int64_t*>(field.data);
        if (std::strcmp(field.name, kWeightOffsetField) == 0) {
          weight_offset = wide;
        } else if (std::strcmp(field.name, kHolderGranuleField) == 0) {
          holder_granule = wide;
        } else if (std::strcmp(field.name, kScaleOffsetField) == 0) {
          scale_offset = wide;
        }
        continue;
      }
      if (field.type != nvinfer1::PluginFieldType::kINT32) {
        continue;
      }
      const int32_t value = *static_cast<const int32_t*>(field.data);
      if (std::strcmp(field.name, kBitWidthField) == 0) {
        bit_width = value;
      } else if (std::strcmp(field.name, kRowsField) == 0) {
        rows = value;
      } else if (std::strcmp(field.name, kColumnsField) == 0) {
        columns = value;
      } else if (std::strcmp(field.name, kGateField) == 0) {
        gate = value;
      } else if (std::strcmp(field.name, kGemmField) == 0) {
        gemm = value;
      } else if (std::strcmp(field.name, kScaleBlockField) == 0) {
        scale_block = value;
      } else if (std::strcmp(field.name, kRowPositionsField) == 0) {
        row_positions = value;
      } else if (std::strcmp(field.name, kInt8BlockwiseField) == 0) {
        int8_blockwise = value;
      } else if (std::strcmp(field.name, kSlotRowsField) == 0) {
        slot_rows = value;
      }
    }
    if ((gemm != 0 && gemm != 1) ||
        (row_positions != 0 && row_positions != 1) ||
        (int8_blockwise != 0 && int8_blockwise != 1) ||
        (slot_rows != 0 && slot_rows != 1)) {
      return nullptr;
    }
    return CreateSubbyteGemvPlugin(
        bit_width, rows, columns, gate, gemm != 0, weight_offset,
        holder_granule, scale_block, scale_offset, norm_eps, norm_multiplier,
        row_positions != 0, int8_blockwise != 0, slot_rows != 0);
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

nvinfer1::IPluginV3* SubbyteGemvSlotRowsPlugin(
    nvinfer1::IPluginV3& plugin) noexcept {
  auto* core = static_cast<nvinfer1::IPluginV3OneCore*>(
      plugin.getCapabilityInterface(nvinfer1::PluginCapabilityType::kCORE));
  if (core == nullptr || core->getPluginName() == nullptr ||
      std::strcmp(core->getPluginName(), kPluginName) != 0 ||
      core->getPluginNamespace() == nullptr ||
      std::strcmp(core->getPluginNamespace(), kPluginNamespace) != 0) {
    return nullptr;
  }
  return static_cast<const SubbyteGemvPlugin&>(plugin).SlotRowsTwin();
}

nvinfer1::IPluginV3* CreateSubbyteGemvPlugin(
    int32_t bit_width, int32_t rows, int32_t columns, int32_t gate, bool gemm,
    int64_t weight_offset, int64_t holder_granule, int32_t scale_block,
    int64_t scale_offset, float norm_eps, float norm_multiplier,
    bool row_positions, bool int8_blockwise, bool slot_rows) noexcept {
  // Slot rows run the blockwise GEMV only (each row's own bits).
  if (slot_rows && (gemm || scale_block == 0)) {
    return nullptr;
  }
  if ((bit_width != 2 && bit_width != 4 && bit_width != 8) || rows <= 0 ||
      columns <= 0 || columns % 16 != 0) {
    return nullptr;
  }
  // The rows' positions are the INT4 GEMM's (its int8 path's outlier dims).
  if (row_positions && (!gemm || bit_width == 8)) {
    return nullptr;
  }
  // INT8 weights are per-channel and un-gated.
  if (bit_width == 8 && (gate != 0 || scale_block != 0)) {
    return nullptr;
  }
  // A fused norm needs INT4 weights (the blockwise kernels, or the
  // per-channel GEMV and GEMMs) and a finite multiplier.
  if (norm_eps >= 0.0f &&
      (bit_width != 4 || !(norm_multiplier == norm_multiplier))) {
    return nullptr;
  }
  // Blockwise scales: INT4 weights, whole blocks, and scales in the holder
  // only with a holder, at an aligned offset.
  if (scale_block != 0 &&
      (scale_block != 32 || bit_width != 4 || columns % scale_block != 0)) {
    return nullptr;
  }
  if (scale_offset >= 0
          ? (scale_block == 0 || holder_granule == 0 || scale_offset % 16 != 0)
          : scale_offset != -1) {
    return nullptr;
  }
  // Without a holder the weights input is the packed weights. With one, the
  // granule is a power of two and the kernels read aligned vectors.
  if (holder_granule == 0 ? weight_offset != 0
                          : (holder_granule < 16 ||
                             (holder_granule & (holder_granule - 1)) != 0 ||
                             weight_offset < 0 || weight_offset % 16 != 0)) {
    return nullptr;
  }
  // A gate needs the GEMM or the blockwise GEMV, which has a gate mode.
  if (gate != 0 && ((!gemm && scale_block == 0) || rows % 2 != 0 ||
                    (gate != kLiteRtNvidiaGemmGateGeluTanh &&
                     gate != kLiteRtNvidiaGemmGateGeluErf &&
                     gate != kLiteRtNvidiaGemmGateSilu))) {
    return nullptr;
  }
  if (gemm) {
    // Any number of activation rows the GEMM supports.
    const LiteRtNvidiaGemmShape shape = {
        128,  columns,     gate != 0 ? rows / 2 : rows,
        gate, scale_block, bit_width};
    if ((bit_width != 4 && bit_width != 8) ||
        !LiteRtNvidiaSubbyteGemmSupports(&shape)) {
      return nullptr;
    }
  }
  return new (std::nothrow) SubbyteGemvPlugin(
      bit_width, rows, columns, gate, gemm ? 1 : 0, weight_offset,
      holder_granule, scale_block, scale_offset, norm_eps, norm_multiplier,
      row_positions ? 1 : 0, int8_blockwise && gemm && scale_block != 0 ? 1 : 0,
      slot_rows ? 1 : 0);
}

void EnsureSubbyteGemvPluginRegistered() noexcept {
  EnsureRotatedLinearProloguePluginRegistered();
  EnsureConcatLastAxisPluginRegistered();
}

REGISTER_TENSORRT_PLUGIN(SubbyteGemvPluginCreator);

}  // namespace litert::nvidia
