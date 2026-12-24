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
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/concat_last_axis_plugin.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_prologue_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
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

std::atomic<int> g_rotated_group_plugin_fused_for_test{-1};

// Single-launch fused rotation+GEMV is opt-in (default off) because inside a
// captured CUDA graph the two-launch path runs faster on both RTX 4090 and
// RTX 5090 Laptop. Set LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH=1 to opt in.
bool RotatedGroupPluginFusedEnabled() {
  const int forced =
      g_rotated_group_plugin_fused_for_test.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return from_env;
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
// Written only when set (per-channel GEMV only): emit FP32 outputs and/or read
// FP32 per-channel scales.
constexpr char kOutputFp32Field[] = "output_fp32";
constexpr char kScalesFp32Field[] = "scales_fp32";
// Written only when gate_size != 0 (one-row per-channel INT8 SiLU GEMV):
// rows [gate_first, gate_first + 2 * gate_size) feed output 0 as SwiGLU and
// any other rows feed output 1 plain.
constexpr char kGateFirstField[] = "gate_first";
constexpr char kGateSizeField[] = "gate_size";
// Written only when set (blockwise weights): an FP32 zero point per scale
// block is the input after the scales, and with zero_point_offset >= 0 that
// input is the holder, the zero points that many bytes into its segment.
constexpr char kHasZeroPointsField[] = "has_zero_points";
constexpr char kZeroPointOffsetField[] = "zero_point_offset";
// Written only when set (INT8 GEMM only): the engine's workspace reserves room
// for Stream-K parts. Legacy engines omit this field and run without splitting
// so they never write past their workspace.
constexpr char kInt8StreamKWorkspaceField[] = "int8_stream_k_workspace";
constexpr int kFields = 21;
// The scale block of the blockwise kernels before wide blocks: the block the
// launches of existing engines keep.
constexpr int32_t kNarrowScaleBlock = 32;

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
                    int32_t slot_rows = 0, int32_t output_fp32 = 0,
                    int32_t scales_fp32 = 0, int32_t gate_first = 0,
                    int32_t gate_size = 0, int32_t has_zero_points = 0,
                    int64_t zero_point_offset = -1,
                    int32_t int8_stream_k_workspace = 0) noexcept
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
        output_fp32_(output_fp32),
        scales_fp32_(scales_fp32),
        gate_first_(gate_first),
        gate_size_(gate_size),
        has_zero_points_(has_zero_points),
        zero_point_offset_(zero_point_offset),
        int8_stream_k_workspace_(int8_stream_k_workspace),
        fields_{},
        field_collection_{0, fields_.data()} {
    int32_t n = 0;
    fields_[n++] = {kBitWidthField, &bit_width_,
                    nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kRowsField, &rows_, nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kColumnsField, &columns_, nvinfer1::PluginFieldType::kINT32,
                    1};
    fields_[n++] = {kGateField, &gate_, nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kGemmField, &gemm_, nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kWeightOffsetField, &weight_offset_,
                    nvinfer1::PluginFieldType::kINT64, 1};
    fields_[n++] = {kHolderGranuleField, &holder_granule_,
                    nvinfer1::PluginFieldType::kINT64, 1};
    fields_[n++] = {kScaleBlockField, &scale_block_,
                    nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kScaleOffsetField, &scale_offset_,
                    nvinfer1::PluginFieldType::kINT64, 1};
    fields_[n++] = {kNormEpsField, &norm_eps_,
                    nvinfer1::PluginFieldType::kFLOAT32, 1};
    fields_[n++] = {kNormMultiplierField, &norm_multiplier_,
                    nvinfer1::PluginFieldType::kFLOAT32, 1};
    fields_[n++] = {kRowPositionsField, &row_positions_,
                    nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kInt8BlockwiseField, &int8_blockwise_,
                    nvinfer1::PluginFieldType::kINT32, 1};
    if (slot_rows_ != 0) {
      fields_[n++] = {kSlotRowsField, &slot_rows_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (output_fp32_ != 0) {
      fields_[n++] = {kOutputFp32Field, &output_fp32_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (scales_fp32_ != 0) {
      fields_[n++] = {kScalesFp32Field, &scales_fp32_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (gate_size_ != 0) {
      fields_[n++] = {kGateFirstField, &gate_first_,
                      nvinfer1::PluginFieldType::kINT32, 1};
      fields_[n++] = {kGateSizeField, &gate_size_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (has_zero_points_ != 0) {
      fields_[n++] = {kHasZeroPointsField, &has_zero_points_,
                      nvinfer1::PluginFieldType::kINT32, 1};
      if (zero_point_offset_ >= 0) {
        fields_[n++] = {kZeroPointOffsetField, &zero_point_offset_,
                        nvinfer1::PluginFieldType::kINT64, 1};
      }
    }
    if (int8_stream_k_workspace_ != 0) {
      fields_[n++] = {kInt8StreamKWorkspaceField, &int8_stream_k_workspace_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    field_collection_ = {n, fields_.data()};
  }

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
  // blockwise GEMV or takes one row only.
  nvinfer1::IPluginV3* SlotRowsTwin() const noexcept {
    if (gemm_ != 0 || gate_size_ != 0) return nullptr;
    // The per-channel kernel (int2_gemv.cu) keeps every row's sums in the
    // order of a row alone at any row count: the plugin itself.
    if (scale_block_ == 0) {
      return new (std::nothrow) SubbyteGemvPlugin(
          bit_width_, rows_, columns_, gate_, gemm_, weight_offset_,
          holder_granule_, scale_block_, scale_offset_, norm_eps_,
          norm_multiplier_, row_positions_, int8_blockwise_, slot_rows_,
          output_fp32_, scales_fp32_, gate_first_, gate_size_);
    }
    return new (std::nothrow) SubbyteGemvPlugin(
        bit_width_, rows_, columns_, gate_, gemm_, weight_offset_,
        holder_granule_, scale_block_, scale_offset_, norm_eps_,
        norm_multiplier_, row_positions_, int8_blockwise_, /*slot_rows=*/1,
        output_fp32_, scales_fp32_, gate_first_, gate_size_, has_zero_points_,
        zero_point_offset_);
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) SubbyteGemvPlugin(
        bit_width_, rows_, columns_, gate_, gemm_, weight_offset_,
        holder_granule_, scale_block_, scale_offset_, norm_eps_,
        norm_multiplier_, row_positions_, int8_blockwise_, slot_rows_,
        output_fp32_, scales_fp32_, gate_first_, gate_size_, has_zero_points_,
        zero_point_offset_, int8_stream_k_workspace_);
  }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

  int32_t getNbOutputs() const noexcept override { return OutputCount(); }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != InputCount() || num_outputs != OutputCount()) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    for (int32_t o = 0; o < num_outputs; ++o) {
      output_types[o] = OutputType();
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != InputCount() ||
        num_outputs != OutputCount() || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType type =
        position < num_inputs ? InputType(position) : OutputType();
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
        num_shape_inputs != 0 || num_outputs != OutputCount() ||
        inputs[0].nbDims < 1) {
      return 1;
    }
    const int last = inputs[0].nbDims - 1;
    for (int32_t o = 0; o < num_outputs; ++o) {
      outputs[o] = inputs[0];
      outputs[o].d[last] = expr_builder.constant(OutputChannels(o));
      if (outputs[o].d[last] == nullptr) return 1;
    }
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == InputCount() && num_outputs == OutputCount()
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == InputCount() && num_outputs == OutputCount()
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    if (inputs == nullptr || num_inputs != InputCount() ||
        num_outputs != OutputCount()) {
      return 0;
    }
    if (gemm_ == 0) {
      return 0;
    }
    const int64_t max_rows = ActivationRows(inputs[0].max, columns_);
    const LiteRtNvidiaGemmShape shape = GemmShape(max_rows);
    if (bit_width_ == 8) {
      if (int8_stream_k_workspace_ == 0) {
        // Legacy serialized engine: workspace holds row scales and scaled
        // activation rows alone (no Stream-K parts).
        const int64_t max_valid = (max_rows / 128) * 128;
        const LiteRtNvidiaGemmShape legacy_shape = GemmShape(max_valid);
        const size_t total =
            LiteRtNvidiaSubbyteGemmWorkspaceBytes(&legacy_shape);
        const size_t parts = LiteRtNvidiaInt8WeightGemmPartBytes(&legacy_shape);
        return total >= parts ? total - parts : 0;
      }
      // Stream-K part space is not monotonic in rows: bound over all
      // supported row counts in [min, max].
      const int64_t min_rows = ActivationRows(inputs[0].min, columns_);
      return LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(
          static_cast<int32_t>(min_rows), &shape);
    }
    // Zero points and wide scale blocks run the fp16 GEMM kernel, never the
    // int8 one; with zero points the workspace also holds per-row block sums.
    if (has_zero_points_ != 0) {
      return LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&shape);
    }
    if (scale_block_ > kNarrowScaleBlock) {
      return LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
    }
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
    // The zero points, when the weights have them, come after the scales and
    // before the fused norm's scale vector.
    const float* zero_points =
        has_zero_points_ != 0 ? ZeroPoints(input_desc[3].dims, inputs[3])
                              : nullptr;
    const float* norm_scale =
        norm_eps_ >= 0.0f
            ? static_cast<const float*>(inputs[NormScaleInput()])
            : nullptr;
    // The rows' positions, one per row, tell the chunk's rows from the
    // padding past them (LITERT_NVIDIA_GEMM_INT8_REAL_ROWS=0: every row
    // chooses the int8 path's outlier dims, as before).
    const int32_t* positions = nullptr;
    if (row_positions_ != 0 && Int8RealRowsEnabled() &&
        Elements(input_desc[InputCount() - 1].dims) == rows) {
      positions = static_cast<const int32_t*>(inputs[InputCount() - 1]);
    }
    if (weights == nullptr || scales == nullptr ||
        (has_zero_points_ != 0 && zero_points == nullptr) ||
        (norm_eps_ >= 0.0f && norm_scale == nullptr)) {
      // The weights, scales or zero points input does not hold this plugin's.
    } else if (gemm_ == 0) {
      if (rows < 1 || rows > kLiteRtNvidiaSubbyteGemvMaxRows) {
      } else if (gate_size_ != 0) {
        status = rows == 1
                     ? LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                           inputs[0], weights, scales, outputs[0],
                           OutputCount() == 2 ? outputs[1] : nullptr, columns_,
                           rows_, gate_first_, gate_size_, stream)
                     : cudaErrorInvalidValue;
      } else if (WideBlocks()) {
        // A scale block wider than 32 input dims or zero points: the
        // dequantized weight in FP32 inside the kernel, one launch.
        status = LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
            inputs[0], weights, scales, zero_points, scale_block_, norm_scale,
            norm_eps_, norm_multiplier_, outputs[0], static_cast<int>(rows),
            columns_, OutputChannels(), gate_, slot_rows_, stream);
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
      } else if (output_fp32_ != 0 || scales_fp32_ != 0) {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
            inputs[0], weights, scales, norm_scale, norm_eps_, norm_multiplier_,
            outputs[0], bit_width_, static_cast<int>(rows), columns_, rows_,
            output_fp32_, scales_fp32_, stream);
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
          status = int8_stream_k_workspace_ != 0
                       ? LiteRtNvidiaLaunchBf16Int8GemmNormed(
                             &shape, inputs[0], norm_scale, norm_eps_,
                             norm_multiplier_, weights, scales, outputs[0],
                             workspace, stream)
                       : LiteRtNvidiaLaunchBf16Int8GemmNormedNoSplit(
                             &shape, inputs[0], norm_scale, norm_eps_,
                             norm_multiplier_, weights, scales, outputs[0],
                             workspace, stream);
        } else if (has_zero_points_ != 0) {
          // Zero points always take the fp16 kernel (even at scale_block == 32);
          // the int8 GEMM path has no zero-point term.
          status = LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
              &shape, inputs[0], norm_scale, norm_eps_, norm_multiplier_,
              weights, scales, zero_points, outputs[0], workspace, stream);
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
  int32_t OutputCount() const noexcept {
    if (gate_size_ == 0) return 1;
    return rows_ > 2 * gate_size_ ? 2 : 1;
  }

  // With a ranged gate, output 0 is gate_size_ gated channels and output 1 is
  // the remaining plain channels; with a whole-weight gate the weights hold
  // the gate and the up projection.
  int32_t OutputChannels(int32_t output_index = 0) const noexcept {
    if (gate_size_ != 0) {
      return output_index == 0 ? gate_size_ : rows_ - 2 * gate_size_;
    }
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

  // A fused RMS norm (norm_eps >= 0) adds its FP32 scale vector as an input
  // after the scales, or after the zero points when the weights have them
  // (has_zero_points); the rows' positions (row_positions) come last, INT32.
  int32_t InputCount() const noexcept {
    return 3 + (has_zero_points_ != 0 ? 1 : 0) + (norm_eps_ >= 0.0f ? 1 : 0) +
           (row_positions_ != 0 ? 1 : 0);
  }

  // The input of the fused norm's scale vector.
  int32_t NormScaleInput() const noexcept {
    return 3 + (has_zero_points_ != 0 ? 1 : 0);
  }

  // Whether the blockwise weights take the kernels of wide scale blocks and
  // zero points; a scale per 32 input dims without zero points keeps the
  // launches it has always had.
  bool WideBlocks() const noexcept {
    return scale_block_ != 0 &&
           (scale_block_ != kNarrowScaleBlock || has_zero_points_ != 0);
  }

  nvinfer1::DataType InputType(int32_t index) const noexcept {
    if (index == 3 && has_zero_points_ != 0) {
      // FP32 zero points, or the holder they lie in.
      return zero_point_offset_ >= 0 ? nvinfer1::DataType::kINT64
                                     : nvinfer1::DataType::kFLOAT;
    }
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

  nvinfer1::DataType OutputType() const noexcept {
    return output_fp32_ != 0 ? nvinfer1::DataType::kFLOAT
                             : nvinfer1::DataType::kBF16;
  }

  // Per-channel scales are a BF16 or FP32 input, blockwise scales an FP16
  // input or the holder.
  nvinfer1::DataType ScalesType() const noexcept {
    if (scale_block_ == 0) {
      return scales_fp32_ != 0 ? nvinfer1::DataType::kFLOAT
                               : nvinfer1::DataType::kBF16;
    }
    return scale_offset_ >= 0 ? nvinfer1::DataType::kINT64
                              : nvinfer1::DataType::kHALF;
  }

  // The packed bytes of the row-major weights [rows, columns].
  size_t WeightBytes() const noexcept {
    return static_cast<size_t>(rows_) * columns_ * bit_width_ / 8;
  }

  // The bytes of the scales: BF16/FP32 per channel or FP16 per block.
  size_t ScaleBytes() const noexcept {
    return scale_block_ == 0
               ? static_cast<size_t>(rows_) *
                     (scales_fp32_ != 0 ? sizeof(float) : sizeof(uint16_t))
               : static_cast<size_t>(rows_) * (columns_ / scale_block_) *
                     sizeof(uint16_t);
  }

  // The bytes of the zero points: FP32 per scale block.
  size_t ZeroPointBytes() const noexcept {
    return static_cast<size_t>(rows_) * (columns_ / scale_block_) *
           sizeof(float);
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

  // The zero points in the zero points input of `dims` at `input`: the input
  // itself where it holds one per scale block, or their place in the holder;
  // nullptr otherwise.
  const float* ZeroPoints(const nvinfer1::Dims& dims,
                          const void* input) const noexcept {
    if (input == nullptr) {
      return nullptr;
    }
    if (zero_point_offset_ < 0) {
      return Elements(dims) ==
                     static_cast<int64_t>(ZeroPointBytes() / sizeof(float))
                 ? static_cast<const float*>(input)
                 : nullptr;
    }
    if (dims.nbDims != 1 || dims.d[0] <= 0) {
      return nullptr;
    }
    return reinterpret_cast<const float*>(
        InHolder(dims, input, zero_point_offset_, ZeroPointBytes()));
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
  int32_t output_fp32_;     // 1: FP32 output (kOutputFp32Field)
  int32_t scales_fp32_;     // 1: FP32 per-channel scales (kScalesFp32Field)
  int32_t gate_first_;      // ranged gate's first weight row (kGateFirstField)
  int32_t gate_size_;       // 0: no ranged gate (kGateSizeField)
  int32_t has_zero_points_;    // 1: FP32 zero points follow the scales
  int64_t zero_point_offset_;  // >= 0: the zero points' place in the holder
  int32_t int8_stream_k_workspace_;  // 1: workspace reserves Stream-K parts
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
             {kSlotRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kOutputFp32Field, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kScalesFp32Field, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kGateFirstField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kGateSizeField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kHasZeroPointsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kZeroPointOffsetField, nullptr, nvinfer1::PluginFieldType::kINT64,
              1},
             {kInt8StreamKWorkspaceField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1}}},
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
    int32_t output_fp32 = 0;
    int32_t scales_fp32 = 0;
    int32_t gate_first = 0;
    int32_t gate_size = 0;
    int32_t has_zero_points = 0;
    int64_t zero_point_offset = -1;
    int32_t int8_stream_k_workspace = 0;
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
        } else if (std::strcmp(field.name, kZeroPointOffsetField) == 0) {
          zero_point_offset = wide;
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
      } else if (std::strcmp(field.name, kOutputFp32Field) == 0) {
        output_fp32 = value;
      } else if (std::strcmp(field.name, kScalesFp32Field) == 0) {
        scales_fp32 = value;
      } else if (std::strcmp(field.name, kGateFirstField) == 0) {
        gate_first = value;
      } else if (std::strcmp(field.name, kGateSizeField) == 0) {
        gate_size = value;
      } else if (std::strcmp(field.name, kHasZeroPointsField) == 0) {
        has_zero_points = value;
      } else if (std::strcmp(field.name, kInt8StreamKWorkspaceField) == 0) {
        int8_stream_k_workspace = value;
      }
    }
    if ((gemm != 0 && gemm != 1) ||
        (row_positions != 0 && row_positions != 1) ||
        (int8_blockwise != 0 && int8_blockwise != 1) ||
        (slot_rows != 0 && slot_rows != 1) ||
        (output_fp32 != 0 && output_fp32 != 1) ||
        (scales_fp32 != 0 && scales_fp32 != 1) ||
        (has_zero_points != 0 && has_zero_points != 1) ||
        (int8_stream_k_workspace != 0 && int8_stream_k_workspace != 1) ||
        (int8_stream_k_workspace != 0 && (gemm == 0 || bit_width != 8))) {
      return nullptr;
    }
    return CreateSubbyteGemvPlugin(
        bit_width, rows, columns, gate, gemm != 0, weight_offset,
        holder_granule, scale_block, scale_offset, norm_eps, norm_multiplier,
        row_positions != 0, int8_blockwise != 0, slot_rows != 0,
        output_fp32 != 0, scales_fp32 != 0, gate_first, gate_size,
        has_zero_points != 0, zero_point_offset, int8_stream_k_workspace != 0);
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

// ============================================================================
// LiteRtNvidiaRotatedLinearGroup
// ============================================================================

constexpr char kGroupPluginName[] = "LiteRtNvidiaRotatedLinearGroup";
constexpr char kGroupPluginVersion[] = "1";
constexpr char kGroupPluginNamespace[] = "";
constexpr char kGroupColumnsField[] = "columns";
constexpr char kGroupNumInputsField[] = "num_inputs";
constexpr char kGroupNumKeysField[] = "num_keys";
constexpr char kGroupNumMembersField[] = "num_members";
constexpr char kGroupNumOutputsField[] = "num_outputs";
constexpr char kGroupKeyDField[] = "key_d";
constexpr char kGroupKeyTwoStageField[] = "key_two_stage";
constexpr char kGroupKeyRotDInputField[] = "key_rot_d_input";
constexpr char kGroupKeyRotMInputField[] = "key_rot_m_input";
constexpr char kGroupKeyTilesField[] = "key_tiles";
constexpr char kGroupMemberKeyField[] = "member_key";
constexpr char kGroupMemberBitsField[] = "member_bits";
constexpr char kGroupMemberChannelsField[] = "member_channels";
constexpr char kGroupMemberCenteredField[] = "member_centered";
constexpr char kGroupMemberWeightInputField[] = "member_weight_input";
constexpr char kGroupMemberWeightOffsetField[] = "member_weight_offset";
constexpr char kGroupMemberHolderGranuleField[] = "member_holder_granule";
constexpr char kGroupMemberScaleOffsetField[] = "member_scale_offset";
constexpr char kGroupMemberOutputIndexField[] = "member_output_index";
constexpr char kGroupMemberOutputOffsetField[] = "member_output_offset";
constexpr char kGroupOutputWidthsField[] = "output_widths";
// Written only when at least one output is FP32, so default BF16 groups
// serialize unchanged.
constexpr char kGroupOutputFp32Field[] = "output_fp32";
constexpr int32_t kGroupFields = 22;
constexpr int32_t kMaxGroupKeys = 32;
constexpr int32_t kMaxGroupMembers = 64;
constexpr int32_t kMaxGroupInputs = 256;
constexpr size_t kGroupWorkspaceAlign = 256;

size_t AlignUpBytes(size_t bytes, size_t align) noexcept {
  return (bytes + align - 1) & ~(align - 1);
}

int64_t StaticElements(const nvinfer1::Dims& dims) noexcept {
  if (dims.nbDims < 1) return -1;
  int64_t count = 1;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) return -1;
    if (dims.d[i] > 0 &&
        count > std::numeric_limits<int64_t>::max() / dims.d[i]) {
      return -1;
    }
    count *= dims.d[i];
  }
  return count;
}

bool BufferRangesOverlap(const void* a, size_t a_bytes, const void* b,
                         size_t b_bytes) noexcept {
  if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  if (a0 == b0) return true;
  const uintptr_t a1 = a0 + a_bytes;
  const uintptr_t b1 = b0 + b_bytes;
  if (a1 < a0 || b1 < b0) return true;
  return a0 < b1 && b0 < a1;
}

const uint8_t* ResolveMemberWeights(const nvinfer1::Dims& dims,
                                    const void* input, int64_t weight_offset,
                                    int64_t holder_granule,
                                    size_t weight_bytes) noexcept {
  if (dims.nbDims != 1 || dims.d[0] <= 0 || input == nullptr) {
    return nullptr;
  }
  if (holder_granule == 0) {
    return static_cast<uint64_t>(dims.d[0]) >=
                   static_cast<uint64_t>(weight_bytes)
               ? static_cast<const uint8_t*>(input)
               : nullptr;
  }
  const uint64_t words = static_cast<uint64_t>(dims.d[0]);
  if (words > std::numeric_limits<uint64_t>::max() / sizeof(int64_t)) {
    return nullptr;
  }
  const uint64_t granule = static_cast<uint64_t>(holder_granule);
  const uint64_t holder_bytes = words * sizeof(int64_t);
  if (holder_bytes < granule || weight_offset < 0 ||
      static_cast<uint64_t>(weight_bytes) > holder_bytes - granule ||
      static_cast<uint64_t>(weight_offset) >
          holder_bytes - granule - static_cast<uint64_t>(weight_bytes)) {
    return nullptr;
  }
  const uintptr_t address = reinterpret_cast<uintptr_t>(input);
  const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
  return reinterpret_cast<const uint8_t*>(segment) + weight_offset;
}

bool ValidateWeightInputDims(const nvinfer1::Dims& dims, int64_t weight_offset,
                             int64_t holder_granule, size_t weight_bytes,
                             bool allow_dynamic) noexcept {
  if (dims.nbDims != 1) return false;
  if (dims.d[0] < 0) return allow_dynamic;
  if (dims.d[0] == 0) return false;
  if (holder_granule == 0) {
    return static_cast<uint64_t>(dims.d[0]) >=
           static_cast<uint64_t>(weight_bytes);
  }
  const uint64_t words = static_cast<uint64_t>(dims.d[0]);
  if (words > std::numeric_limits<uint64_t>::max() / sizeof(int64_t)) {
    return false;
  }
  const uint64_t granule = static_cast<uint64_t>(holder_granule);
  const uint64_t holder_bytes = words * sizeof(int64_t);
  return holder_bytes >= granule && weight_offset >= 0 &&
         static_cast<uint64_t>(weight_bytes) <= holder_bytes - granule &&
         static_cast<uint64_t>(weight_offset) <=
             holder_bytes - granule - static_cast<uint64_t>(weight_bytes);
}

struct ValidatedGroupConfig {
  RotatedLinearGroupSpec spec;
  std::vector<nvinfer1::DataType> input_types;
  std::vector<size_t> member_weight_bytes;
  int64_t required_scales = 0;
  int32_t num_rotated_keys = 0;
};

bool ValidateRotatedLinearGroupSpec(const RotatedLinearGroupSpec& spec,
                                    ValidatedGroupConfig* out) {
  if (out == nullptr) return false;
  if (spec.columns < 16 || spec.columns % 16 != 0) return false;
  if (spec.keys.empty() ||
      static_cast<int32_t>(spec.keys.size()) > kMaxGroupKeys) {
    return false;
  }
  if (spec.members.empty() ||
      static_cast<int32_t>(spec.members.size()) > kMaxGroupMembers) {
    return false;
  }
  if (spec.output_widths.empty() ||
      spec.output_widths.size() > spec.members.size()) {
    return false;
  }
  if (!spec.output_fp32.empty() &&
      spec.output_fp32.size() != spec.output_widths.size()) {
    return false;
  }
  if (spec.num_inputs < 3 || spec.num_inputs > kMaxGroupInputs) {
    return false;
  }
  for (int32_t w : spec.output_widths) {
    if (w <= 0) return false;
  }

  // Roles: 0=unused, 1=x(BF16), 2=rot(FP32), 3=weights(INT8),
  // 4=holder(INT64), 5=scales(FP32).
  std::vector<int32_t> roles(static_cast<size_t>(spec.num_inputs), 0);
  roles[0] = 1;
  roles[static_cast<size_t>(spec.num_inputs - 1)] = 5;

  RotatedLinearGroupSpec resolved = spec;
  if (!resolved.output_fp32.empty()) {
    bool any_fp32 = false;
    for (bool f : resolved.output_fp32) {
      if (f) {
        any_fp32 = true;
        break;
      }
    }
    if (!any_fp32) {
      resolved.output_fp32.clear();
    }
  }
  int32_t num_rotated_keys = 0;
  for (auto& key : resolved.keys) {
    if (key.d == 0) {
      if (key.two_stage || key.rot_d_input != -1 || key.rot_m_input != -1 ||
          key.tiles != 0) {
        return false;
      }
      continue;
    }
    const LiteRtNvidiaRotatedLinearRotationShape probe = {
        /*rows=*/1, resolved.columns, key.d, key.two_stage ? 1 : 0,
        kLiteRtNvidiaRotatedLinearRotationOutFp32};
    if (!LiteRtNvidiaRotatedLinearRotationSupports(&probe)) {
      return false;
    }
    const int32_t max_tiles = (key.d & 3) == 0 ? (key.d / 4) : key.d;
    if (key.tiles == 0) {
      key.tiles = LiteRtNvidiaRotatedLinearRotationTiles(&probe);
    }
    if (key.tiles < 1 || key.tiles > max_tiles) {
      return false;
    }
    if (key.rot_d_input < 1 || key.rot_d_input >= resolved.num_inputs - 1) {
      return false;
    }
    if (roles[static_cast<size_t>(key.rot_d_input)] != 0 &&
        roles[static_cast<size_t>(key.rot_d_input)] != 2) {
      return false;
    }
    roles[static_cast<size_t>(key.rot_d_input)] = 2;
    if (key.two_stage) {
      if (key.rot_m_input < 1 || key.rot_m_input >= resolved.num_inputs - 1) {
        return false;
      }
      if (roles[static_cast<size_t>(key.rot_m_input)] != 0 &&
          roles[static_cast<size_t>(key.rot_m_input)] != 2) {
        return false;
      }
      roles[static_cast<size_t>(key.rot_m_input)] = 2;
    } else if (key.rot_m_input != -1) {
      return false;
    }
    ++num_rotated_keys;
  }

  std::vector<uint8_t> key_used(spec.keys.size(), 0);
  std::vector<size_t> member_weight_bytes;
  member_weight_bytes.reserve(spec.members.size());
  std::vector<std::vector<std::pair<int32_t, int32_t>>> out_intervals(
      spec.output_widths.size());
  int64_t required_scales = 0;

  for (const auto& member : spec.members) {
    if (member.key < 0 ||
        member.key >= static_cast<int32_t>(spec.keys.size())) {
      return false;
    }
    key_used[static_cast<size_t>(member.key)] = 1;
    if (member.bit_width != 2 && member.bit_width != 4 &&
        member.bit_width != 8) {
      return false;
    }
    if (member.channels <= 0) return false;
    if (member.centered && member.bit_width != 2) return false;
    if (member.weight_input < 1 || member.weight_input >= spec.num_inputs - 1) {
      return false;
    }
    const uint64_t weight_bytes_u64 =
        (static_cast<uint64_t>(member.channels) *
         static_cast<uint64_t>(spec.columns) / 8u) *
        static_cast<uint64_t>(member.bit_width);
    if (weight_bytes_u64 == 0 ||
        weight_bytes_u64 >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        weight_bytes_u64 >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return false;
    }
    const int32_t expected_role = member.holder_granule == 0 ? 3 : 4;
    if (member.holder_granule == 0) {
      if (member.weight_offset != 0) return false;
    } else {
      if (member.holder_granule < 16 ||
          (member.holder_granule & (member.holder_granule - 1)) != 0 ||
          member.weight_offset < 0 || member.weight_offset % 16 != 0 ||
          static_cast<uint64_t>(member.weight_offset) >
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                  weight_bytes_u64) {
        return false;
      }
    }
    if (roles[static_cast<size_t>(member.weight_input)] != 0 &&
        roles[static_cast<size_t>(member.weight_input)] != expected_role) {
      return false;
    }
    roles[static_cast<size_t>(member.weight_input)] = expected_role;
    member_weight_bytes.push_back(static_cast<size_t>(weight_bytes_u64));

    if (member.scale_offset < 0 ||
        member.channels >
            std::numeric_limits<int32_t>::max() - member.scale_offset) {
      return false;
    }
    required_scales = std::max<int64_t>(
        required_scales,
        static_cast<int64_t>(member.scale_offset) + member.channels);

    if (member.output_index < 0 ||
        member.output_index >=
            static_cast<int32_t>(spec.output_widths.size())) {
      return false;
    }
    const int32_t out_w =
        spec.output_widths[static_cast<size_t>(member.output_index)];
    if (member.output_offset < 0 ||
        member.channels > out_w - member.output_offset) {
      return false;
    }
    out_intervals[static_cast<size_t>(member.output_index)].emplace_back(
        member.output_offset, member.channels);
  }

  for (uint8_t used : key_used) {
    if (used == 0) return false;
  }

  std::vector<nvinfer1::DataType> input_types(
      static_cast<size_t>(spec.num_inputs));
  for (int32_t i = 0; i < spec.num_inputs; ++i) {
    switch (roles[static_cast<size_t>(i)]) {
      case 1:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kBF16;
        break;
      case 2:
      case 5:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kFLOAT;
        break;
      case 3:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kINT8;
        break;
      case 4:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kINT64;
        break;
      default:
        return false;
    }
  }

  // Every output tensor must be cleanly partitioned by its members with no
  // overlaps and no uninitialized gaps.
  for (size_t o = 0; o < out_intervals.size(); ++o) {
    auto& spans = out_intervals[o];
    std::sort(spans.begin(), spans.end());
    int32_t covered = 0;
    for (const auto& span : spans) {
      if (span.first != covered) return false;
      covered += span.second;
    }
    if (covered != spec.output_widths[o]) return false;
  }

  out->spec = std::move(resolved);
  out->input_types = std::move(input_types);
  out->member_weight_bytes = std::move(member_weight_bytes);
  out->required_scales = required_scales;
  out->num_rotated_keys = num_rotated_keys;
  return true;
}

class RotatedLinearGroupPlugin final : public nvinfer1::IPluginV3,
                                       public nvinfer1::IPluginV3OneCore,
                                       public nvinfer1::IPluginV3OneBuild,
                                       public nvinfer1::IPluginV3OneRuntime {
 public:
  explicit RotatedLinearGroupPlugin(ValidatedGroupConfig config)
      : spec_(std::move(config.spec)),
        columns_(spec_.columns),
        num_inputs_(spec_.num_inputs),
        num_keys_(static_cast<int32_t>(spec_.keys.size())),
        num_members_(static_cast<int32_t>(spec_.members.size())),
        num_outputs_(static_cast<int32_t>(spec_.output_widths.size())),
        input_types_(std::move(config.input_types)),
        member_weight_bytes_(std::move(config.member_weight_bytes)),
        required_scales_(config.required_scales),
        num_rotated_keys_(config.num_rotated_keys),
        output_widths_(spec_.output_widths),
        output_fp32_(spec_.output_widths.size(), 0),
        any_output_fp32_(false) {
    if (!spec_.output_fp32.empty()) {
      for (size_t o = 0; o < spec_.output_fp32.size(); ++o) {
        output_fp32_[o] = spec_.output_fp32[o] ? 1 : 0;
        any_output_fp32_ = any_output_fp32_ || spec_.output_fp32[o];
      }
    }
    key_d_.reserve(spec_.keys.size());
    key_two_stage_.reserve(spec_.keys.size());
    key_rot_d_input_.reserve(spec_.keys.size());
    key_rot_m_input_.reserve(spec_.keys.size());
    key_tiles_.reserve(spec_.keys.size());
    for (const auto& k : spec_.keys) {
      key_d_.push_back(k.d);
      key_two_stage_.push_back(k.two_stage ? 1 : 0);
      key_rot_d_input_.push_back(k.rot_d_input);
      key_rot_m_input_.push_back(k.rot_m_input);
      key_tiles_.push_back(k.tiles);
    }
    member_key_.reserve(spec_.members.size());
    member_bits_.reserve(spec_.members.size());
    member_channels_.reserve(spec_.members.size());
    member_centered_.reserve(spec_.members.size());
    member_weight_input_.reserve(spec_.members.size());
    member_weight_offset_.reserve(spec_.members.size());
    member_holder_granule_.reserve(spec_.members.size());
    member_scale_offset_.reserve(spec_.members.size());
    member_output_index_.reserve(spec_.members.size());
    member_output_offset_.reserve(spec_.members.size());
    for (const auto& m : spec_.members) {
      member_key_.push_back(m.key);
      member_bits_.push_back(m.bit_width);
      member_channels_.push_back(m.channels);
      member_centered_.push_back(m.centered ? 1 : 0);
      member_weight_input_.push_back(m.weight_input);
      member_weight_offset_.push_back(m.weight_offset);
      member_holder_granule_.push_back(m.holder_granule);
      member_scale_offset_.push_back(m.scale_offset);
      member_output_index_.push_back(m.output_index);
      member_output_offset_.push_back(m.output_offset);
    }
    fields_ = {{
        {kGroupColumnsField, &columns_, nvinfer1::PluginFieldType::kINT32, 1},
        {kGroupNumInputsField, &num_inputs_, nvinfer1::PluginFieldType::kINT32,
         1},
        {kGroupNumKeysField, &num_keys_, nvinfer1::PluginFieldType::kINT32, 1},
        {kGroupNumMembersField, &num_members_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kGroupNumOutputsField, &num_outputs_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kGroupKeyDField, key_d_.data(), nvinfer1::PluginFieldType::kINT32,
         num_keys_},
        {kGroupKeyTwoStageField, key_two_stage_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kGroupKeyRotDInputField, key_rot_d_input_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kGroupKeyRotMInputField, key_rot_m_input_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kGroupKeyTilesField, key_tiles_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kGroupMemberKeyField, member_key_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberBitsField, member_bits_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberChannelsField, member_channels_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberCenteredField, member_centered_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberWeightInputField, member_weight_input_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberWeightOffsetField, member_weight_offset_.data(),
         nvinfer1::PluginFieldType::kINT64, num_members_},
        {kGroupMemberHolderGranuleField, member_holder_granule_.data(),
         nvinfer1::PluginFieldType::kINT64, num_members_},
        {kGroupMemberScaleOffsetField, member_scale_offset_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberOutputIndexField, member_output_index_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupMemberOutputOffsetField, member_output_offset_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kGroupOutputWidthsField, output_widths_.data(),
         nvinfer1::PluginFieldType::kINT32, num_outputs_},
        {kGroupOutputFp32Field, output_fp32_.data(),
         nvinfer1::PluginFieldType::kINT32, num_outputs_},
    }};
    field_collection_ = {
        static_cast<int32_t>(fields_.size()) - (any_output_fp32_ ? 0 : 1),
        fields_.data()};
  }

  RotatedLinearGroupPlugin(const RotatedLinearGroupPlugin&) = delete;
  RotatedLinearGroupPlugin& operator=(const RotatedLinearGroupPlugin&) = delete;

  ~RotatedLinearGroupPlugin() noexcept override {
    if (fused_state_ != nullptr) {
      static const bool log_stats = [] {
        const char* value =
            std::getenv("LITERT_NVIDIA_ROTATED_GROUP_FUSED_STATS");
        return value != nullptr && std::strcmp(value, "0") != 0;
      }();
      if (log_stats) {
        uint32_t words[4] = {};
        const size_t bytes = LiteRtNvidiaRotatedGroupFusedStateBytes();
        if (bytes <= sizeof(words) &&
            cudaMemcpy(words, fused_state_, bytes, cudaMemcpyDeviceToHost) ==
                cudaSuccess) {
          std::fprintf(stderr,
                       "[LiteRtNvidiaRotatedLinearGroup] fused stats: "
                       "columns=%d keys=%d members=%d helped=%u\n",
                       columns_, num_keys_, num_members_, words[2]);
        }
        static_cast<void>(cudaGetLastError());
      }
      cudaFree(fused_state_);
      fused_state_ = nullptr;
      static_cast<void>(cudaGetLastError());
    }
  }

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
    return CreateRotatedLinearGroupPlugin(spec_);
  }

  const char* getPluginName() const noexcept override {
    return kGroupPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kGroupPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kGroupPluginNamespace;
  }

  int32_t getNbOutputs() const noexcept override { return num_outputs_; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != num_inputs_ || num_outputs != num_outputs_) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (input_types[i] != input_types_[static_cast<size_t>(i)]) {
        return 1;
      }
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      output_types[o] = OutputType(o);
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != num_inputs_ ||
        num_outputs != num_outputs_ || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType expected =
        position < num_inputs_ ? input_types_[static_cast<size_t>(position)]
                               : OutputType(position - num_inputs_);
    return in_out[position].desc.type == expected &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_shape_inputs != 0 || num_outputs != num_outputs_ ||
        inputs[0].nbDims < 1) {
      return 1;
    }
    for (int32_t k = 0; k < num_keys_; ++k) {
      if (key_d_[static_cast<size_t>(k)] > 0) {
        if (inputs[key_rot_d_input_[static_cast<size_t>(k)]].nbDims != 2) {
          return 1;
        }
        if (key_two_stage_[static_cast<size_t>(k)] != 0 &&
            inputs[key_rot_m_input_[static_cast<size_t>(k)]].nbDims != 2) {
          return 1;
        }
      }
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      outputs[o] = inputs[0];
      outputs[o].d[outputs[o].nbDims - 1] =
          expr_builder.constant(output_widths_[static_cast<size_t>(o)]);
      if (outputs[o].d[outputs[o].nbDims - 1] == nullptr) {
        return 1;
      }
    }
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_outputs != num_outputs_) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i].desc.type != input_types_[static_cast<size_t>(i)] ||
          inputs[i].desc.format != nvinfer1::TensorFormat::kLINEAR) {
        return 1;
      }
    }
    const nvinfer1::Dims& x_dims = inputs[0].desc.dims;
    if (x_dims.nbDims < 1) return 1;
    const int64_t x_last = x_dims.d[x_dims.nbDims - 1];
    if (x_last >= 0 && x_last != columns_) return 1;

    for (int32_t o = 0; o < num_outputs_; ++o) {
      if (outputs[o].desc.type != OutputType(o) ||
          outputs[o].desc.format != nvinfer1::TensorFormat::kLINEAR ||
          outputs[o].desc.dims.nbDims != x_dims.nbDims) {
        return 1;
      }
      for (int32_t a = 0; a + 1 < x_dims.nbDims; ++a) {
        if (x_dims.d[a] >= 0 && outputs[o].desc.dims.d[a] >= 0 &&
            outputs[o].desc.dims.d[a] != x_dims.d[a]) {
          return 1;
        }
      }
      const int64_t out_last = outputs[o].desc.dims.d[x_dims.nbDims - 1];
      if (out_last >= 0 && out_last != output_widths_[static_cast<size_t>(o)]) {
        return 1;
      }
    }

    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const nvinfer1::Dims& rd =
          inputs[key_rot_d_input_[static_cast<size_t>(k)]].desc.dims;
      if (rd.nbDims != 2 || (rd.d[0] >= 0 && rd.d[0] != d) ||
          (rd.d[1] >= 0 && rd.d[1] != d)) {
        return 1;
      }
      if (key_two_stage_[static_cast<size_t>(k)] != 0) {
        const int32_t m = columns_ / d;
        const nvinfer1::Dims& rm =
            inputs[key_rot_m_input_[static_cast<size_t>(k)]].desc.dims;
        if (rm.nbDims != 2 || (rm.d[0] >= 0 && rm.d[0] != m) ||
            (rm.d[1] >= 0 && rm.d[1] != m)) {
          return 1;
        }
      }
    }

    if (inputs[num_inputs_ - 1].desc.dims.nbDims < 1) {
      return 1;
    }
    const int64_t scales_elems =
        StaticElements(inputs[num_inputs_ - 1].desc.dims);
    if (scales_elems >= 0 && scales_elems < required_scales_) {
      return 1;
    }

    for (int32_t m = 0; m < num_members_; ++m) {
      const size_t idx = static_cast<size_t>(m);
      if (!ValidateWeightInputDims(inputs[member_weight_input_[idx]].desc.dims,
                                   member_weight_offset_[idx],
                                   member_holder_granule_[idx],
                                   member_weight_bytes_[idx],
                                   /*allow_dynamic=*/true)) {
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
        num_outputs != num_outputs_) {
      return 1;
    }
    int32_t rows = 0;
    return ValidateConcreteDescs(inputs, outputs, &rows) ? 0 : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    if (num_rotated_keys_ == 0) {
      return 0;
    }
    int64_t max_rows = kLiteRtNvidiaSubbyteGemvMaxRows;
    if (inputs != nullptr && num_inputs == num_inputs_ &&
        num_outputs == num_outputs_) {
      const int64_t r = ActivationRows(inputs[0].max, columns_);
      if (r >= 1 && r <= kLiteRtNvidiaSubbyteGemvMaxRows) {
        max_rows = r;
      }
    }
    size_t total = 0;
    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const int32_t tiles = key_tiles_[static_cast<size_t>(k)];
      const int32_t padded_tiles =
          (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
          ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);
      total += AlignUpBytes(static_cast<size_t>(max_rows) *
                                static_cast<size_t>(columns_) * sizeof(float),
                            kGroupWorkspaceAlign);
      total += AlignUpBytes(static_cast<size_t>(max_rows) *
                                static_cast<size_t>(padded_tiles) * 2u *
                                sizeof(float),
                            kGroupWorkspaceAlign);
    }
    return total;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    if (input_desc == nullptr || output_desc == nullptr || inputs == nullptr ||
        outputs == nullptr) {
      return 1;
    }
    if (SkipPluginFamily("rotated_linear_group") || SkipPluginFamily("gemv")) {
      return 0;
    }
    int32_t rows = 0;
    if (!ValidateConcreteDescs(input_desc, output_desc, &rows)) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearGroup] Invalid tensor shape "
                   "(columns=%d keys=%d members=%d outputs=%d)\n",
                   columns_, num_keys_, num_members_, num_outputs_);
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i] == nullptr) return 1;
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      if (outputs[o] == nullptr) return 1;
    }
    if (num_rotated_keys_ > 0 && workspace == nullptr) {
      std::fprintf(
          stderr,
          "[LiteRtNvidiaRotatedLinearGroup] Null workspace with rotated key\n");
      return 1;
    }

    // Compute exact runtime workspace footprint and verify non-aliasing.
    float* key_rot_buf[kMaxGroupKeys] = {};
    float* key_range_buf[kMaxGroupKeys] = {};
    size_t ws_offset = 0;
    auto* ws_base = static_cast<uint8_t*>(workspace);
    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const int32_t tiles = key_tiles_[static_cast<size_t>(k)];
      if (tiles <= 0) return 1;
      const int32_t padded_tiles =
          (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
          ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);
      key_rot_buf[k] = reinterpret_cast<float*>(ws_base + ws_offset);
      ws_offset +=
          AlignUpBytes(static_cast<size_t>(rows) *
                           static_cast<size_t>(columns_) * sizeof(float),
                       kGroupWorkspaceAlign);
      key_range_buf[k] = reinterpret_cast<float*>(ws_base + ws_offset);
      ws_offset += AlignUpBytes(static_cast<size_t>(rows) *
                                    static_cast<size_t>(padded_tiles) * 2u *
                                    sizeof(float),
                                kGroupWorkspaceAlign);
    }

    auto input_byte_size = [&](int32_t i) -> size_t {
      const int64_t elems = StaticElements(input_desc[i].dims);
      const size_t elem_bytes =
          InputElementBytes(input_types_[static_cast<size_t>(i)]);
      if (elems > 0 && elem_bytes > 0 &&
          static_cast<uint64_t>(elems) <=
              std::numeric_limits<size_t>::max() / elem_bytes) {
        return static_cast<size_t>(elems) * elem_bytes;
      }
      return 0;
    };
    if (ws_offset > 0) {
      for (int32_t i = 0; i < num_inputs_; ++i) {
        if (BufferRangesOverlap(workspace, ws_offset, inputs[i],
                                input_byte_size(i))) {
          std::fprintf(stderr,
                       "[LiteRtNvidiaRotatedLinearGroup] Workspace aliases "
                       "input %d\n",
                       i);
          return 1;
        }
      }
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      const size_t out_bytes =
          static_cast<size_t>(rows) *
          static_cast<size_t>(output_widths_[static_cast<size_t>(o)]) *
          OutputElementBytes(o);
      for (int32_t p = 0; p < o; ++p) {
        const size_t prev_bytes =
            static_cast<size_t>(rows) *
            static_cast<size_t>(output_widths_[static_cast<size_t>(p)]) *
            OutputElementBytes(p);
        if (BufferRangesOverlap(outputs[o], out_bytes, outputs[p],
                                prev_bytes)) {
          std::fprintf(
              stderr,
              "[LiteRtNvidiaRotatedLinearGroup] Output %d aliases output %d\n",
              o, p);
          return 1;
        }
      }
      if (ws_offset > 0 &&
          BufferRangesOverlap(outputs[o], out_bytes, workspace, ws_offset)) {
        std::fprintf(
            stderr,
            "[LiteRtNvidiaRotatedLinearGroup] Output %d aliases workspace\n",
            o);
        return 1;
      }
      for (int32_t i = 0; i < num_inputs_; ++i) {
        if (BufferRangesOverlap(outputs[o], out_bytes, inputs[i],
                                input_byte_size(i))) {
          std::fprintf(
              stderr,
              "[LiteRtNvidiaRotatedLinearGroup] Output %d aliases input %d\n",
              o, i);
          return 1;
        }
      }
    }

    // Build and validate all group GEMV member descriptors before launching any
    // kernel so invalid weight inputs never leave partial workspace writes.
    const float* all_scales =
        static_cast<const float*>(inputs[num_inputs_ - 1]);
    LiteRtNvidiaSubbyteGemvGroupMember gemv_members[kMaxGroupMembers];
    for (int32_t m = 0; m < num_members_; ++m) {
      const size_t idx = static_cast<size_t>(m);
      const int32_t w_in = member_weight_input_[idx];
      const uint8_t* weights = ResolveMemberWeights(
          input_desc[w_in].dims, inputs[w_in], member_weight_offset_[idx],
          member_holder_granule_[idx], member_weight_bytes_[idx]);
      if (weights == nullptr) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaRotatedLinearGroup] Invalid weight input "
                     "for member %d\n",
                     m);
        return 1;
      }
      const int32_t k = member_key_[idx];
      LiteRtNvidiaSubbyteGemvGroupMember& gm = gemv_members[m];
      if (key_d_[static_cast<size_t>(k)] > 0) {
        gm.activation = key_rot_buf[k];
        gm.tile_ranges = key_range_buf[k];
        gm.num_tiles = key_tiles_[static_cast<size_t>(k)];
        gm.act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
      } else {
        gm.activation = inputs[0];
        gm.tile_ranges = nullptr;
        gm.num_tiles = 0;
        gm.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
      }
      gm.packed_weights = weights;
      gm.scales = all_scales + member_scale_offset_[idx];
      gm.output = outputs[member_output_index_[idx]];
      gm.bit_width = member_bits_[idx];
      gm.output_size = member_channels_[idx];
      gm.output_stride =
          output_widths_[static_cast<size_t>(member_output_index_[idx])];
      gm.output_offset = member_output_offset_[idx];
      gm.centered = member_centered_[idx];
      gm.output_fp32 =
          output_fp32_[static_cast<size_t>(member_output_index_[idx])];
    }

    // Single-launch inline rotation+GEMV fast path for small input widths
    // (I <= 512): each GEMV block computes its key's rotation in shared memory
    // with no global workspace or cross-CTA synchronization. On
    // cudaErrorNotSupported (switch off, I > 512, or unsupported key geometry),
    // nothing was launched and we fall through to the existing path.
    if (rows == 1 && columns_ <= 512 && num_rotated_keys_ > 0 &&
        num_rotated_keys_ == num_keys_) {
      LiteRtNvidiaRotatedGroupInlineKey inline_keys[kMaxGroupKeys];
      for (int32_t k = 0; k < num_keys_; ++k) {
        const size_t kidx = static_cast<size_t>(k);
        inline_keys[k].rot_d =
            static_cast<const float*>(inputs[key_rot_d_input_[kidx]]);
        inline_keys[k].rot_m =
            key_two_stage_[kidx] != 0
                ? static_cast<const float*>(inputs[key_rot_m_input_[kidx]])
                : nullptr;
        inline_keys[k].d = key_d_[kidx];
        inline_keys[k].two_stage = key_two_stage_[kidx];
      }
      const cudaError_t inline_status = LiteRtNvidiaLaunchRotatedGroupInline(
          inputs[0], inline_keys, num_keys_, gemv_members, member_key_.data(),
          num_members_, rows, columns_, stream);
      if (inline_status == cudaSuccess) {
        return 0;
      }
      if (inline_status != cudaErrorNotSupported) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaRotatedLinearGroup] Inline launch failed: "
                     "%s (%d): %s\n",
                     cudaGetErrorName(inline_status),
                     static_cast<int>(inline_status),
                     cudaGetErrorString(inline_status));
        return 1;
      }
    }

    // Single-launch decode fast path: fuse all rotated keys + dynamic-INT8
    // group GEMV when every key is rotated and per-context state is ready.
    // On cudaErrorNotSupported (switch off or unsupported key geometry),
    // nothing was launched and we fall through to Launch A + Launch B.
    if (rows == 1 && fused_state_ != nullptr && num_rotated_keys_ > 0 &&
        num_rotated_keys_ == num_keys_ && RotatedGroupPluginFusedEnabled()) {
      LiteRtNvidiaRotatedGroupKey fused_keys[kMaxGroupKeys];
      for (int32_t k = 0; k < num_keys_; ++k) {
        const size_t kidx = static_cast<size_t>(k);
        fused_keys[k].rot_d =
            static_cast<const float*>(inputs[key_rot_d_input_[kidx]]);
        fused_keys[k].rot_m =
            key_two_stage_[kidx] != 0
                ? static_cast<const float*>(inputs[key_rot_m_input_[kidx]])
                : nullptr;
        fused_keys[k].rotated = key_rot_buf[k];
        fused_keys[k].tile_ranges = key_range_buf[k];
        fused_keys[k].d = key_d_[kidx];
        fused_keys[k].two_stage = key_two_stage_[kidx];
        fused_keys[k].tiles = key_tiles_[kidx];
      }
      const cudaError_t fused_status = LiteRtNvidiaLaunchRotatedGroupFused(
          inputs[0], fused_keys, num_keys_, gemv_members, num_members_, rows,
          columns_, fused_state_, stream);
      if (fused_status == cudaSuccess) {
        return 0;
      }
      if (fused_status != cudaErrorNotSupported) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaRotatedLinearGroup] Fused launch failed: "
                     "%s (%d): %s\n",
                     cudaGetErrorName(fused_status),
                     static_cast<int>(fused_status),
                     cudaGetErrorString(fused_status));
        return 1;
      }
    }

    // Launch A: column-tiled Kronecker rotation into workspace for each
    // rotated key.
    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const LiteRtNvidiaRotatedLinearRotationShape rot_shape = {
          rows, columns_, d, key_two_stage_[static_cast<size_t>(k)],
          kLiteRtNvidiaRotatedLinearRotationOutFp32};
      const float* rot_d = static_cast<const float*>(
          inputs[key_rot_d_input_[static_cast<size_t>(k)]]);
      const float* rot_m =
          key_two_stage_[static_cast<size_t>(k)] != 0
              ? static_cast<const float*>(
                    inputs[key_rot_m_input_[static_cast<size_t>(k)]])
              : nullptr;
      const cudaError_t rot_status = LiteRtNvidiaLaunchRotatedLinearRotation(
          &rot_shape, inputs[0], rot_d, rot_m, key_rot_buf[k], key_range_buf[k],
          key_tiles_[static_cast<size_t>(k)], stream);
      if (rot_status != cudaSuccess) {
        std::fprintf(
            stderr,
            "[LiteRtNvidiaRotatedLinearGroup] Rotation launch failed for key "
            "%d: %s (%d): %s\n",
            k, cudaGetErrorName(rot_status), static_cast<int>(rot_status),
            cudaGetErrorString(rot_status));
        return 1;
      }
    }

    // Launch B: dynamic-INT8 group GEMV across all members.
    const cudaError_t gemv_status = LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
        gemv_members, num_members_, rows, columns_, stream);
    if (gemv_status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearGroup] Group GEMV launch failed: "
                   "%s (%d): %s\n",
                   cudaGetErrorName(gemv_status), static_cast<int>(gemv_status),
                   cudaGetErrorString(gemv_status));
      return 1;
    }
    return 0;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override {
    static_cast<void>(context);
    auto* attached = static_cast<RotatedLinearGroupPlugin*>(
        CreateRotatedLinearGroupPlugin(spec_));
    if (attached != nullptr && num_rotated_keys_ > 0 &&
        num_rotated_keys_ == num_keys_) {
      attached->AllocateFusedState();
    }
    return attached;
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

 private:
  nvinfer1::DataType OutputType(int32_t o) const noexcept {
    return output_fp32_[static_cast<size_t>(o)] != 0
               ? nvinfer1::DataType::kFLOAT
               : nvinfer1::DataType::kBF16;
  }

  size_t OutputElementBytes(int32_t o) const noexcept {
    return output_fp32_[static_cast<size_t>(o)] != 0 ? 4u : 2u;
  }

  static size_t InputElementBytes(nvinfer1::DataType type) noexcept {
    switch (type) {
      case nvinfer1::DataType::kINT8:
        return 1;
      case nvinfer1::DataType::kBF16:
        return 2;
      case nvinfer1::DataType::kFLOAT:
        return 4;
      case nvinfer1::DataType::kINT64:
        return 8;
      default:
        return 0;
    }
  }

  bool ValidateConcreteDescs(const nvinfer1::PluginTensorDesc* inputs,
                             const nvinfer1::PluginTensorDesc* outputs,
                             int32_t* out_rows) const noexcept {
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i].type != input_types_[static_cast<size_t>(i)] ||
          inputs[i].format != nvinfer1::TensorFormat::kLINEAR) {
        return false;
      }
    }
    const int64_t rows = ActivationRows(inputs[0].dims, columns_);
    if (rows < 1 || rows > kLiteRtNvidiaSubbyteGemvMaxRows) {
      return false;
    }
    const nvinfer1::Dims& x_dims = inputs[0].dims;
    for (int32_t o = 0; o < num_outputs_; ++o) {
      if (outputs[o].type != OutputType(o) ||
          outputs[o].format != nvinfer1::TensorFormat::kLINEAR ||
          outputs[o].dims.nbDims != x_dims.nbDims) {
        return false;
      }
      for (int32_t a = 0; a + 1 < x_dims.nbDims; ++a) {
        if (outputs[o].dims.d[a] != x_dims.d[a]) {
          return false;
        }
      }
      if (outputs[o].dims.d[x_dims.nbDims - 1] !=
          output_widths_[static_cast<size_t>(o)]) {
        return false;
      }
    }
    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const nvinfer1::Dims& rd =
          inputs[key_rot_d_input_[static_cast<size_t>(k)]].dims;
      if (rd.nbDims != 2 || rd.d[0] != d || rd.d[1] != d) {
        return false;
      }
      if (key_two_stage_[static_cast<size_t>(k)] != 0) {
        const int32_t m = columns_ / d;
        const nvinfer1::Dims& rm =
            inputs[key_rot_m_input_[static_cast<size_t>(k)]].dims;
        if (rm.nbDims != 2 || rm.d[0] != m || rm.d[1] != m) {
          return false;
        }
      }
    }
    const int64_t scales_elems = StaticElements(inputs[num_inputs_ - 1].dims);
    if (scales_elems < required_scales_) {
      return false;
    }
    for (int32_t m = 0; m < num_members_; ++m) {
      const size_t idx = static_cast<size_t>(m);
      if (!ValidateWeightInputDims(inputs[member_weight_input_[idx]].dims,
                                   member_weight_offset_[idx],
                                   member_holder_granule_[idx],
                                   member_weight_bytes_[idx],
                                   /*allow_dynamic=*/false)) {
        return false;
      }
    }
    *out_rows = static_cast<int32_t>(rows);
    return true;
  }

  // Allocates and zeroes the fused-launch state for this layer instance in one
  // execution context on a dedicated non-blocking stream (so it never touches
  // the default stream while another stream is capturing). If allocation fails
  // (e.g. no active CUDA context), fused_state_ stays null and enqueue falls
  // back to the two-launch path.
  void AllocateFusedState() noexcept {
    void* state = nullptr;
    cudaStream_t stream = nullptr;
    const size_t bytes = LiteRtNvidiaRotatedGroupFusedStateBytes();
    if (cudaMalloc(&state, bytes) == cudaSuccess &&
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess &&
        cudaMemsetAsync(state, 0, bytes, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
      fused_state_ = state;
    } else {
      if (state != nullptr) cudaFree(state);
      static_cast<void>(cudaGetLastError());
    }
    if (stream != nullptr) cudaStreamDestroy(stream);
  }

  RotatedLinearGroupSpec spec_;
  int32_t columns_;
  int32_t num_inputs_;
  int32_t num_keys_;
  int32_t num_members_;
  int32_t num_outputs_;
  std::vector<nvinfer1::DataType> input_types_;
  std::vector<size_t> member_weight_bytes_;
  int64_t required_scales_;
  int32_t num_rotated_keys_;
  std::vector<int32_t> key_d_;
  std::vector<int32_t> key_two_stage_;
  std::vector<int32_t> key_rot_d_input_;
  std::vector<int32_t> key_rot_m_input_;
  std::vector<int32_t> key_tiles_;
  std::vector<int32_t> member_key_;
  std::vector<int32_t> member_bits_;
  std::vector<int32_t> member_channels_;
  std::vector<int32_t> member_centered_;
  std::vector<int32_t> member_weight_input_;
  std::vector<int64_t> member_weight_offset_;
  std::vector<int64_t> member_holder_granule_;
  std::vector<int32_t> member_scale_offset_;
  std::vector<int32_t> member_output_index_;
  std::vector<int32_t> member_output_offset_;
  std::vector<int32_t> output_widths_;
  std::vector<int32_t> output_fp32_;
  bool any_output_fp32_;
  std::array<nvinfer1::PluginField, kGroupFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
  void* fused_state_ = nullptr;
};

class RotatedLinearGroupPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  RotatedLinearGroupPluginCreator() noexcept
      : fields_{
            {{kGroupColumnsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupNumInputsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupNumKeysField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupNumMembersField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupNumOutputsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupKeyDField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupKeyTwoStageField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupKeyRotDInputField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupKeyRotMInputField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupKeyTilesField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupMemberKeyField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupMemberBitsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kGroupMemberChannelsField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupMemberCenteredField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupMemberWeightInputField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupMemberWeightOffsetField, nullptr,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kGroupMemberHolderGranuleField, nullptr,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kGroupMemberScaleOffsetField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupMemberOutputIndexField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupMemberOutputOffsetField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupOutputWidthsField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kGroupOutputFp32Field, nullptr, nvinfer1::PluginFieldType::kINT32,
              1}}},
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
    try {
      int32_t columns = 0;
      int32_t num_inputs = 0;
      int32_t num_keys = 0;
      int32_t num_members = 0;
      int32_t num_outputs = 0;
      bool have_columns = false;
      bool have_num_inputs = false;
      bool have_num_keys = false;
      bool have_num_members = false;
      bool have_num_outputs = false;

      std::vector<int32_t> key_d;
      std::vector<int32_t> key_two_stage;
      std::vector<int32_t> key_rot_d_input;
      std::vector<int32_t> key_rot_m_input;
      std::vector<int32_t> key_tiles;
      std::vector<int32_t> member_key;
      std::vector<int32_t> member_bits;
      std::vector<int32_t> member_channels;
      std::vector<int32_t> member_centered;
      std::vector<int32_t> member_weight_input;
      std::vector<int64_t> member_weight_offset;
      std::vector<int64_t> member_holder_granule;
      std::vector<int32_t> member_scale_offset;
      std::vector<int32_t> member_output_index;
      std::vector<int32_t> member_output_offset;
      std::vector<int32_t> output_widths;
      std::vector<int32_t> output_fp32;

      const auto read_scalar_i32 = [](const nvinfer1::PluginField& f,
                                      int32_t* dst, bool* seen) -> bool {
        if (*seen || f.type != nvinfer1::PluginFieldType::kINT32 ||
            f.length != 1) {
          return false;
        }
        *dst = *static_cast<const int32_t*>(f.data);
        *seen = true;
        return true;
      };
      const auto read_array_i32 = [](const nvinfer1::PluginField& f,
                                     std::vector<int32_t>* dst) -> bool {
        if (!dst->empty() || f.type != nvinfer1::PluginFieldType::kINT32 ||
            f.length <= 0 || f.length > kMaxGroupMembers) {
          return false;
        }
        const auto* ptr = static_cast<const int32_t*>(f.data);
        dst->assign(ptr, ptr + f.length);
        return true;
      };
      const auto read_array_i64 = [](const nvinfer1::PluginField& f,
                                     std::vector<int64_t>* dst) -> bool {
        if (!dst->empty() || f.type != nvinfer1::PluginFieldType::kINT64 ||
            f.length <= 0 || f.length > kMaxGroupMembers) {
          return false;
        }
        const auto* ptr = static_cast<const int64_t*>(f.data);
        dst->assign(ptr, ptr + f.length);
        return true;
      };

      for (int32_t i = 0; i < fields->nbFields; ++i) {
        const auto& f = fields->fields[i];
        if (f.name == nullptr || f.data == nullptr) return nullptr;
        if (std::strcmp(f.name, kGroupColumnsField) == 0) {
          if (!read_scalar_i32(f, &columns, &have_columns)) return nullptr;
        } else if (std::strcmp(f.name, kGroupNumInputsField) == 0) {
          if (!read_scalar_i32(f, &num_inputs, &have_num_inputs)) {
            return nullptr;
          }
        } else if (std::strcmp(f.name, kGroupNumKeysField) == 0) {
          if (!read_scalar_i32(f, &num_keys, &have_num_keys)) return nullptr;
        } else if (std::strcmp(f.name, kGroupNumMembersField) == 0) {
          if (!read_scalar_i32(f, &num_members, &have_num_members)) {
            return nullptr;
          }
        } else if (std::strcmp(f.name, kGroupNumOutputsField) == 0) {
          if (!read_scalar_i32(f, &num_outputs, &have_num_outputs)) {
            return nullptr;
          }
        } else if (std::strcmp(f.name, kGroupKeyDField) == 0) {
          if (!read_array_i32(f, &key_d)) return nullptr;
        } else if (std::strcmp(f.name, kGroupKeyTwoStageField) == 0) {
          if (!read_array_i32(f, &key_two_stage)) return nullptr;
        } else if (std::strcmp(f.name, kGroupKeyRotDInputField) == 0) {
          if (!read_array_i32(f, &key_rot_d_input)) return nullptr;
        } else if (std::strcmp(f.name, kGroupKeyRotMInputField) == 0) {
          if (!read_array_i32(f, &key_rot_m_input)) return nullptr;
        } else if (std::strcmp(f.name, kGroupKeyTilesField) == 0) {
          if (!read_array_i32(f, &key_tiles)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberKeyField) == 0) {
          if (!read_array_i32(f, &member_key)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberBitsField) == 0) {
          if (!read_array_i32(f, &member_bits)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberChannelsField) == 0) {
          if (!read_array_i32(f, &member_channels)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberCenteredField) == 0) {
          if (!read_array_i32(f, &member_centered)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberWeightInputField) == 0) {
          if (!read_array_i32(f, &member_weight_input)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberWeightOffsetField) == 0) {
          if (!read_array_i64(f, &member_weight_offset)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberHolderGranuleField) == 0) {
          if (!read_array_i64(f, &member_holder_granule)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberScaleOffsetField) == 0) {
          if (!read_array_i32(f, &member_scale_offset)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberOutputIndexField) == 0) {
          if (!read_array_i32(f, &member_output_index)) return nullptr;
        } else if (std::strcmp(f.name, kGroupMemberOutputOffsetField) == 0) {
          if (!read_array_i32(f, &member_output_offset)) return nullptr;
        } else if (std::strcmp(f.name, kGroupOutputWidthsField) == 0) {
          if (!read_array_i32(f, &output_widths)) return nullptr;
        } else if (std::strcmp(f.name, kGroupOutputFp32Field) == 0) {
          if (!read_array_i32(f, &output_fp32)) return nullptr;
        }
      }

      if (!have_columns || !have_num_inputs || !have_num_keys ||
          !have_num_members || !have_num_outputs) {
        return nullptr;
      }
      if (num_keys <= 0 || num_keys > kMaxGroupKeys || num_members <= 0 ||
          num_members > kMaxGroupMembers || num_outputs <= 0 ||
          num_outputs > num_members) {
        return nullptr;
      }
      const auto nkeys = static_cast<size_t>(num_keys);
      const auto nmembers = static_cast<size_t>(num_members);
      const auto noutputs = static_cast<size_t>(num_outputs);
      if (key_d.size() != nkeys || key_two_stage.size() != nkeys ||
          key_rot_d_input.size() != nkeys || key_rot_m_input.size() != nkeys ||
          key_tiles.size() != nkeys || member_key.size() != nmembers ||
          member_bits.size() != nmembers ||
          member_channels.size() != nmembers ||
          member_centered.size() != nmembers ||
          member_weight_input.size() != nmembers ||
          member_weight_offset.size() != nmembers ||
          member_holder_granule.size() != nmembers ||
          member_scale_offset.size() != nmembers ||
          member_output_index.size() != nmembers ||
          member_output_offset.size() != nmembers ||
          output_widths.size() != noutputs) {
        return nullptr;
      }

      RotatedLinearGroupSpec spec;
      spec.columns = columns;
      spec.num_inputs = num_inputs;
      spec.keys.resize(nkeys);
      for (size_t k = 0; k < nkeys; ++k) {
        if (key_two_stage[k] != 0 && key_two_stage[k] != 1) return nullptr;
        if (key_d[k] > 0 && key_tiles[k] <= 0) return nullptr;
        spec.keys[k].d = key_d[k];
        spec.keys[k].two_stage = key_two_stage[k] != 0;
        spec.keys[k].rot_d_input = key_rot_d_input[k];
        spec.keys[k].rot_m_input = key_rot_m_input[k];
        spec.keys[k].tiles = key_tiles[k];
      }
      spec.members.resize(nmembers);
      for (size_t m = 0; m < nmembers; ++m) {
        if (member_centered[m] != 0 && member_centered[m] != 1) return nullptr;
        spec.members[m].key = member_key[m];
        spec.members[m].bit_width = member_bits[m];
        spec.members[m].channels = member_channels[m];
        spec.members[m].centered = member_centered[m] != 0;
        spec.members[m].weight_input = member_weight_input[m];
        spec.members[m].weight_offset = member_weight_offset[m];
        spec.members[m].holder_granule = member_holder_granule[m];
        spec.members[m].scale_offset = member_scale_offset[m];
        spec.members[m].output_index = member_output_index[m];
        spec.members[m].output_offset = member_output_offset[m];
      }
      spec.output_widths = std::move(output_widths);
      if (!output_fp32.empty()) {
        if (output_fp32.size() != noutputs) return nullptr;
        spec.output_fp32.resize(noutputs);
        for (size_t o = 0; o < noutputs; ++o) {
          if (output_fp32[o] != 0 && output_fp32[o] != 1) return nullptr;
          spec.output_fp32[o] = output_fp32[o] != 0;
        }
      }
      return CreateRotatedLinearGroupPlugin(spec);
    } catch (...) {
      return nullptr;
    }
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override {
    return kGroupPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kGroupPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kGroupPluginNamespace;
  }

 private:
  std::array<nvinfer1::PluginField, kGroupFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
  void* fused_state_ = nullptr;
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
    bool row_positions, bool int8_blockwise, bool slot_rows, bool output_fp32,
    bool scales_fp32, int32_t gate_first, int32_t gate_size,
    bool has_zero_points, int64_t zero_point_offset,
    bool int8_stream_k_workspace) noexcept {
  if (gate_size < 0 || gate_first < 0 || (gate_size == 0 && gate_first != 0)) {
    return nullptr;
  }
  if (gate_size > 0 &&
      (bit_width != 8 || gemm || scale_block != 0 ||
       gate != kLiteRtNvidiaGemmGateSilu || norm_eps >= 0.0f || row_positions ||
       slot_rows || output_fp32 || scales_fp32 ||
       !LiteRtNvidiaInt8SwigluGemvSupports(columns, rows, gate_first,
                                           gate_size))) {
    return nullptr;
  }
  // Slot rows run the blockwise GEMV only (each row's own bits).
  if (slot_rows && (gemm || scale_block == 0)) {
    return nullptr;
  }
  // FP32 output and FP32 per-channel scales run the per-channel GEMV only.
  if ((output_fp32 || scales_fp32) && (gemm || scale_block != 0)) {
    return nullptr;
  }
  if ((bit_width != 2 && bit_width != 4 && bit_width != 8) || rows <= 0 ||
      columns <= 0 || columns % 16 != 0) {
    return nullptr;
  }
  // The rows' positions are the INT4 GEMM's (its int8 path's outlier dims),
  // which takes neither zero points nor scale blocks wider than 32.
  if (row_positions &&
      (!gemm || bit_width == 8 || has_zero_points ||
       scale_block > kNarrowScaleBlock)) {
    return nullptr;
  }
  // INT8 weights are per-channel and un-gated unless using a ranged SwiGLU.
  if (bit_width == 8 && (scale_block != 0 || (gate != 0 && gate_size == 0))) {
    return nullptr;
  }
  // A fused norm needs INT4 weights (the blockwise kernels, or the
  // per-channel GEMV and GEMMs) and a finite multiplier.
  if (norm_eps >= 0.0f &&
      (bit_width != 4 || !(norm_multiplier == norm_multiplier))) {
    return nullptr;
  }
  // Blockwise scales: INT4 weights, whole blocks of a multiple of 32 input
  // dims, and scales in the holder only with a holder, at an aligned offset.
  if (scale_block != 0 &&
      (scale_block < kNarrowScaleBlock ||
       scale_block % kNarrowScaleBlock != 0 || bit_width != 4 ||
       columns % scale_block != 0)) {
    return nullptr;
  }
  if (scale_offset >= 0
          ? (scale_block == 0 || holder_granule == 0 || scale_offset % 16 != 0)
          : scale_offset != -1) {
    return nullptr;
  }
  // Zero points lie beside blockwise scales (GEMV or FP16 GEMM): in the holder
  // only with a holder, at an offset the FP32 loads are aligned at.
  if (has_zero_points && scale_block == 0) {
    return nullptr;
  }
  if (zero_point_offset >= 0
          ? (!has_zero_points || holder_granule == 0 ||
             zero_point_offset % 4 != 0)
          : zero_point_offset != -1) {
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
  // A whole-weight gate needs the GEMM or the blockwise GEMV.
  if (gate != 0 && gate_size == 0 &&
      ((!gemm && scale_block == 0) || rows % 2 != 0 ||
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
      row_positions ? 1 : 0,
      int8_blockwise && gemm && scale_block == kNarrowScaleBlock &&
              !has_zero_points
          ? 1
          : 0,
      slot_rows ? 1 : 0, output_fp32 ? 1 : 0, scales_fp32 ? 1 : 0, gate_first,
      gate_size, has_zero_points ? 1 : 0, zero_point_offset,
      gemm && bit_width == 8 && int8_stream_k_workspace ? 1 : 0);
}

nvinfer1::IPluginV3* CreateRotatedLinearGroupPlugin(
    const RotatedLinearGroupSpec& spec) noexcept {
  try {
    ValidatedGroupConfig config;
    if (!ValidateRotatedLinearGroupSpec(spec, &config)) {
      return nullptr;
    }
    return new (std::nothrow) RotatedLinearGroupPlugin(std::move(config));
  } catch (...) {
    return nullptr;
  }
}

void SetRotatedGroupPluginFusedForTest(int32_t enabled) noexcept {
  g_rotated_group_plugin_fused_for_test.store(enabled,
                                              std::memory_order_relaxed);
}

void EnsureSubbyteGemvPluginRegistered() noexcept {
  EnsureRotatedLinearProloguePluginRegistered();
  EnsureConcatLastAxisPluginRegistered();
}

REGISTER_TENSORRT_PLUGIN(SubbyteGemvPluginCreator);
REGISTER_TENSORRT_PLUGIN(RotatedLinearGroupPluginCreator);

}  // namespace litert::nvidia
