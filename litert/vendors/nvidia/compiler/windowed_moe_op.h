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

// Pure-host matcher and validator for `odml.windowed_router_select` and
// `odml.windowed_moe` (both `tfl.custom` and `shlo.composite` forms) on the
// NVIDIA TensorRT-RTX backend. Has no CUDA or TensorRT dependency so it runs
// cleanly in CPU, ASan, and Windows tests.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_MOE_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_MOE_OP_H_

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/vendors/nvidia/compiler/moe_ext_encoding.h"
#include "litert/vendors/nvidia/compiler/moe_scale_blocks.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/stream_packing.h"
#include "weight_loader/streaming/windowed_op_schema.h"

namespace litert::nvidia {

inline constexpr char kWindowedMoeSwitchEnvVar[] =
    "LITERT_NVIDIA_TENSORRT_WINDOWED_MOE";
inline constexpr int32_t kWindowedMoeMaxSlots = 256;
inline constexpr int32_t kWindowedMoeMaxRows = 4096;

// Stable reject tokens logged when declining a windowed MoE op.
inline constexpr char kWindowedMoeRejectUnsupportedForm[] = "unsupported_form";
inline constexpr char kWindowedMoeRejectBankNotStreamed[] = "bank_not_streamed";
inline constexpr char kWindowedMoeRejectDims[] = "dims";
inline constexpr char kWindowedMoeRejectRows[] = "rows";
inline constexpr char kWindowedMoeRejectSwitchOff[] = "switch_off";

// Test hook overriding LITERT_NVIDIA_TENSORRT_WINDOWED_MOE in-process:
// < 0 reads the environment variable, 0 forces off, > 0 forces on.
inline std::atomic<int32_t>& WindowedMoeSwitchOverrideForTestStorage() {
  static std::atomic<int32_t> override_val{-1};
  return override_val;
}

inline void SetWindowedMoeSwitchOverrideForTest(int32_t mode) noexcept {
  WindowedMoeSwitchOverrideForTestStorage().store(mode,
                                                  std::memory_order_relaxed);
}

// Compile-time switch: on unless LITERT_NVIDIA_TENSORRT_WINDOWED_MOE=0.
inline bool WindowedMoeSwitchEnabled() {
  const int32_t ov =
      WindowedMoeSwitchOverrideForTestStorage().load(std::memory_order_relaxed);
  if (ov >= 0) return ov != 0;
  const char* value = std::getenv(kWindowedMoeSwitchEnvVar);
  return value == nullptr || std::strcmp(value, "0") != 0;
}

// Compiler-visible entry copied from LiteRtWeightStreamSources.
struct WindowedMoeStreamSourceEntry {
  uint32_t external_buffer_id = 0;
  int32_t model_buffer_id = -1;
  uint64_t length = 0;
  std::string packing;
};

// Map from `model_buffer_id` (LiteRtGetWeightsBufferId) to stream source entry.
using WindowedMoeStreamSourceMap =
    std::unordered_map<int32_t, WindowedMoeStreamSourceEntry>;

inline WindowedMoeStreamSourceMap BuildWindowedMoeStreamSourceMap(
    const LiteRtWeightStreamSources* table) {
  WindowedMoeStreamSourceMap map;
  if (table == nullptr ||
      !LITERT_ABI_IS_COMPATIBLE(table, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                0) ||
      table->abi_header.struct_size < sizeof(LiteRtWeightStreamSources)) {
    return map;
  }
  if (table->num_sources == 0 || table->sources == nullptr ||
      table->source_struct_size < sizeof(LiteRtWeightStreamSource)) {
    return map;
  }
  for (uint32_t i = 0; i < table->num_sources; ++i) {
    const LiteRtWeightStreamSource* src =
        LiteRtGetWeightStreamSource(table, i);
    if (src == nullptr ||
        !LITERT_ABI_IS_COMPATIBLE(src, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                  0) ||
        src->abi_header.struct_size < sizeof(LiteRtWeightStreamSource) ||
        table->source_struct_size < src->abi_header.struct_size ||
        src->model_buffer_id < 0) {
      continue;
    }
    WindowedMoeStreamSourceEntry entry;
    entry.external_buffer_id = src->external_buffer_id;
    entry.model_buffer_id = src->model_buffer_id;
    entry.length = src->length;
    entry.packing = src->packing != nullptr ? src->packing : "";
    map[src->model_buffer_id] = std::move(entry);
  }
  return map;
}

struct ParsedWindowedRouterOp {
  weight_loader::streaming::WindowedRouterParams params;
  int32_t logits_type = 0;  // 0 fp32, 1 fp16, 2 bf16
};

struct ParsedWindowedMoeOp {
  weight_loader::streaming::WindowedMoeParams params;
  int32_t activation_type = 0;  // 0 fp32, 1 fp16, 2 bf16
  uint32_t external_buffer_id = 0;
  uint64_t bank_length = 0;
};

namespace windowed_moe_op_internal {

inline int32_t FloatElementTypeCode(litert::ElementType type) {
  switch (type) {
    case litert::ElementType::Float32:
      return 0;
    case litert::ElementType::Float16:
      return 1;
    case litert::ElementType::BFloat16:
      return 2;
    default:
      return -1;
  }
}

inline bool SetReject(const char** reject_reason, const char* token) {
  if (reject_reason != nullptr) *reject_reason = token;
  return false;
}

inline bool GetWindowedOpName(const litert::compiler::Op& op,
                              std::string* name_out) {
  if (op.Get() == nullptr || op.Context() == nullptr) return false;
  if (op.Is(kLiteRtOpCodeTflCustom)) {
    auto code = op.CustomCode();
    if (!code.HasValue()) return false;
    *name_out = std::string(code.Value());
    return true;
  }
  if (op.Is(kLiteRtOpCodeShloComposite)) {
    const LiteRtCompilerContext* ctx = op.Context();
    if (ctx->get_shlo_composite_op_name == nullptr) return false;
    const char* name = nullptr;
    if (ctx->get_shlo_composite_op_name(op.Get(), &name) != kLiteRtStatusOk ||
        name == nullptr) {
      return false;
    }
    *name_out = name;
    return true;
  }
  return false;
}

inline bool GetWindowedOpAttrs(const litert::compiler::Op& op,
                               const uint8_t** data_out, size_t* size_out) {
  if (op.Is(kLiteRtOpCodeTflCustom)) {
    auto opts = op.CustomOptions();
    if (!opts.HasValue()) return false;
    *data_out = opts.Value().data();
    *size_out = opts.Value().size();
    return true;
  }
  if (op.Is(kLiteRtOpCodeShloComposite)) {
    litert::compiler::CompositeOptions comp;
    if (comp.InitFromOp(op.Context(), op.Get()) != kLiteRtStatusOk) {
      return false;
    }
    *data_out = comp.attributes_data;
    *size_out = static_cast<size_t>(comp.attributes_size);
    return true;
  }
  return false;
}

// Validates a float activation/logits tensor `[..., expected_last_dim]` with
// batch 1 and static row count `T` in [1, kWindowedMoeMaxRows].
inline bool ValidateBatchOneRowsAndLastDim(
    const litert::compiler::Tensor& tensor, int32_t expected_last_dim,
    int32_t* rows_out, std::vector<int32_t>* dims_out,
    const char** reject_reason) {
  auto ranked = tensor.RankedTensorType();
  if (!ranked.HasValue()) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  const auto dims = ranked.Value().Layout().Dimensions();
  if (dims.empty()) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  if (dims.back() != expected_last_dim) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  // Check leading dims (must all be positive static, batch == 1 when rank >= 3).
  if (dims.size() >= 3) {
    for (size_t i = 0; i + 2 < dims.size(); ++i) {
      if (dims[i] != 1) {
        return SetReject(reject_reason, kWindowedMoeRejectRows);
      }
    }
  }
  const int32_t rows = dims.size() == 1 ? 1 : dims[dims.size() - 2];
  if (rows < 1 || rows > kWindowedMoeMaxRows) {
    return SetReject(reject_reason, kWindowedMoeRejectRows);
  }
  *rows_out = rows;
  if (dims_out != nullptr) {
    dims_out->assign(dims.begin(), dims.end());
  }
  return true;
}

inline bool ValidateStateShape(const litert::compiler::Tensor& tensor,
                               int32_t window, const char** reject_reason) {
  auto ranked = tensor.RankedTensorType();
  if (!ranked.HasValue()) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  const auto dims = ranked.Value().Layout().Dimensions();
  if (dims.size() != 2) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  if (dims[1] != window + 1) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  if (dims[0] != 1) {
    return SetReject(reject_reason, kWindowedMoeRejectRows);
  }
  return true;
}

inline bool ValidateRank2RowsAndCols(const litert::compiler::Tensor& tensor,
                                     int32_t expected_rows,
                                     int32_t expected_cols,
                                     const char** reject_reason) {
  auto ranked = tensor.RankedTensorType();
  if (!ranked.HasValue()) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  const auto dims = ranked.Value().Layout().Dimensions();
  if (dims.size() != 2) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  if (dims[1] != expected_cols) {
    return SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  if (dims[0] != expected_rows) {
    return SetReject(reject_reason, kWindowedMoeRejectRows);
  }
  return true;
}

}  // namespace windowed_moe_op_internal

inline bool IsWindowedRouterSelectOp(const litert::compiler::Op& op) {
  std::string name;
  return windowed_moe_op_internal::GetWindowedOpName(op, &name) &&
         name == weight_loader::streaming::kWindowedRouterSelectOp;
}

inline bool IsWindowedMoeOp(const litert::compiler::Op& op) {
  std::string name;
  return windowed_moe_op_internal::GetWindowedOpName(op, &name) &&
         name == weight_loader::streaming::kWindowedMoeOp;
}

inline bool IsWindowedMoeFamilyOp(const litert::compiler::Op& op) {
  std::string name;
  if (!windowed_moe_op_internal::GetWindowedOpName(op, &name)) return false;
  return name == weight_loader::streaming::kWindowedRouterSelectOp ||
         name == weight_loader::streaming::kWindowedMoeOp;
}

// Parses and validates `odml.windowed_router_select` (custom or composite).
// On failure sets `*reject_reason` to one of the stable tokens above.
inline bool ParseNvidiaWindowedRouterSelectOp(
    const litert::compiler::Op& op, ParsedWindowedRouterOp* out,
    const char** reject_reason = nullptr,
    bool switch_enabled = WindowedMoeSwitchEnabled()) {
  namespace wi = windowed_moe_op_internal;
  if (!IsWindowedRouterSelectOp(op)) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  if (!switch_enabled) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectSwitchOff);
  }
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (inputs.size() != 2 || outputs.size() != 3) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  const uint8_t* attrs_data = nullptr;
  size_t attrs_size = 0;
  if (!wi::GetWindowedOpAttrs(op, &attrs_data, &attrs_size)) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }

  weight_loader::streaming::WindowedRouterParams params;
  std::string parse_error;
  if (weight_loader::streaming::ParseWindowedRouterSelect(
          attrs_data, attrs_size, &params, &parse_error) != kLiteRtStatusOk) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  if (params.max_active_experts != 0) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }

  const int32_t logits_type = wi::FloatElementTypeCode(inputs[0].ElementType());
  if (logits_type < 0 || inputs[1].ElementType() != litert::ElementType::Int32 ||
      outputs[0].ElementType() != litert::ElementType::Int32 ||
      outputs[1].ElementType() != litert::ElementType::Int32 ||
      outputs[2].ElementType() != litert::ElementType::Float32) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }

  if (params.num_experts < 2 || params.window_size < 1 ||
      params.window_size > kWindowedMoeMaxSlots ||
      params.window_size >= params.num_experts) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectDims);
  }

  int32_t rows = 0;
  if (!wi::ValidateBatchOneRowsAndLastDim(inputs[0], params.num_experts, &rows,
                                          nullptr, reject_reason)) {
    return false;
  }
  if (!wi::ValidateStateShape(inputs[1], params.window_size, reject_reason) ||
      !wi::ValidateStateShape(outputs[0], params.window_size, reject_reason) ||
      !wi::ValidateRank2RowsAndCols(outputs[1], rows, params.window_size + 1,
                                    reject_reason) ||
      !wi::ValidateRank2RowsAndCols(outputs[2], rows, params.window_size,
                                    reject_reason)) {
    return false;
  }

  params.rows = rows;
  if (out != nullptr) {
    out->params = std::move(params);
    out->logits_type = logits_type;
  }
  if (reject_reason != nullptr) *reject_reason = nullptr;
  return true;
}

// Parses and validates `odml.windowed_moe` (custom or composite).
// Requires `expert_bank` (input 3) to appear in `stream_sources` by
// `model_buffer_id` with packing `"odml.expert_records.v1"` or
// `"odml.expert_records.v2"` matching the op's `record_format`.
inline bool ParseNvidiaWindowedMoeOp(
    const litert::compiler::Op& op,
    const WindowedMoeStreamSourceMap* stream_sources, ParsedWindowedMoeOp* out,
    const char** reject_reason = nullptr,
    bool switch_enabled = WindowedMoeSwitchEnabled()) {
  namespace wi = windowed_moe_op_internal;
  if (!IsWindowedMoeOp(op)) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  if (!switch_enabled) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectSwitchOff);
  }
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (inputs.size() != 4 || outputs.size() != 1) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  const uint8_t* attrs_data = nullptr;
  size_t attrs_size = 0;
  if (!wi::GetWindowedOpAttrs(op, &attrs_data, &attrs_size)) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }

  weight_loader::streaming::WindowedMoeParams params;
  weight_loader::streaming::WindowedMoeParseOptions parse_options;
  parse_options.accept_resident_scales = true;
  std::string parse_error;
  if (weight_loader::streaming::ParseWindowedMoe(
          attrs_data, attrs_size, parse_options, &params, &parse_error) !=
      kLiteRtStatusOk) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  if (params.activation_quant !=
      weight_loader::streaming::WindowedMoeParams::kNone) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }

  const int32_t act_type = wi::FloatElementTypeCode(inputs[0].ElementType());
  if (act_type < 0 || inputs[0].ElementType() != outputs[0].ElementType() ||
      inputs[1].ElementType() != litert::ElementType::Int32 ||
      inputs[2].ElementType() != litert::ElementType::Float32 ||
      inputs[3].ElementType() != litert::ElementType::UInt8) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }

  // expert_bank must be a non-op-produced constant backed by a streamed source.
  // Note: streamed buffers have size-0 model bytes (not mapped for NPU), so
  // we look them up by Weights().BufferId() rather than HasWeights().
  if (inputs[3].DefiningOp().has_value()) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectUnsupportedForm);
  }
  const int32_t model_buffer_id = inputs[3].Weights().BufferId();
  if (stream_sources == nullptr || model_buffer_id < 0) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectBankNotStreamed);
  }
  const auto it = stream_sources->find(model_buffer_id);
  if (it == stream_sources->end() ||
      weight_loader::streaming::ExpertRecordFormatOfPacking(
          it->second.packing.c_str()) != params.layout.record_format) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectBankNotStreamed);
  }
  const WindowedMoeStreamSourceEntry& source_entry = it->second;

  const auto& layout = params.layout;
  constexpr uint32_t kInt32Max =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  if (layout.num_experts < 2 || layout.num_experts > kInt32Max ||
      params.window_size < 1 || params.window_size > kWindowedMoeMaxSlots ||
      static_cast<uint32_t>(params.window_size) >= layout.num_experts ||
      layout.latent_dim < 32 || (layout.latent_dim % 32) != 0 ||
      layout.latent_dim > kInt32Max || layout.ffw_dim < 32 ||
      (layout.ffw_dim % 32) != 0 || layout.ffw_dim > kInt32Max ||
      (layout.weight_bits != 2 && layout.weight_bits != 4) ||
      !std::isfinite(layout.weight_zero_point_offset) ||
      layout.record_stride < 4096 || (layout.record_stride % 4096) != 0 ||
      layout.record_stride > kInt32Max || layout.record_alignment > kInt32Max ||
      layout.gate_packed_offset > kInt32Max ||
      layout.down_packed_offset > kInt32Max ||
      layout.gate_scale_offset > kInt32Max ||
      layout.down_scale_offset > kInt32Max) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectDims);
  }

  if (source_entry.length != layout.bank_bytes() ||
      weight_loader::streaming::ValidateExpertRecordLayout(
          layout, source_entry.length, nullptr) != kLiteRtStatusOk) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectDims);
  }

  // Validate expert_bank tensor shape [E, record_stride].
  auto bank_ranked = inputs[3].RankedTensorType();
  if (!bank_ranked.HasValue()) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  const auto bank_dims = bank_ranked.Value().Layout().Dimensions();
  if (bank_dims.size() != 2 ||
      bank_dims[0] != static_cast<int32_t>(layout.num_experts) ||
      bank_dims[1] != static_cast<int32_t>(layout.record_stride)) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectDims);
  }

  int32_t rows = 0;
  std::vector<int32_t> z_in_dims;
  if (!wi::ValidateBatchOneRowsAndLastDim(
          inputs[0], static_cast<int32_t>(layout.latent_dim), &rows, &z_in_dims,
          reject_reason)) {
    return false;
  }
  int32_t out_rows = 0;
  std::vector<int32_t> z_out_dims;
  if (!wi::ValidateBatchOneRowsAndLastDim(
          outputs[0], static_cast<int32_t>(layout.latent_dim), &out_rows,
          &z_out_dims, reject_reason)) {
    return false;
  }
  if (z_in_dims != z_out_dims) {
    return wi::SetReject(reject_reason, kWindowedMoeRejectDims);
  }
  if (!wi::ValidateRank2RowsAndCols(inputs[1], rows, params.window_size + 1,
                                    reject_reason) ||
      !wi::ValidateRank2RowsAndCols(inputs[2], rows, params.window_size,
                                    reject_reason)) {
    return false;
  }

  params.rows = rows;
  if (out != nullptr) {
    out->params = std::move(params);
    out->activation_type = act_type;
    out->external_buffer_id = source_entry.external_buffer_id;
    out->bank_length = source_entry.length;
  }
  if (reject_reason != nullptr) *reject_reason = nullptr;
  return true;
}

inline const WindowedMoeStreamSourceMap*&
CurrentWindowedMoeStreamSourcesSlot() noexcept {
  static thread_local const WindowedMoeStreamSourceMap* slot = nullptr;
  return slot;
}

inline const WindowedMoeStreamSourceMap*
CurrentTensorRtWeightStreamSources() noexcept {
  return CurrentWindowedMoeStreamSourcesSlot();
}

class ScopedTensorRtWeightStreamSources {
 public:
  explicit ScopedTensorRtWeightStreamSources(
      const WindowedMoeStreamSourceMap* sources) noexcept
      : prev_(CurrentWindowedMoeStreamSourcesSlot()) {
    CurrentWindowedMoeStreamSourcesSlot() = sources;
  }
  ~ScopedTensorRtWeightStreamSources() noexcept {
    CurrentWindowedMoeStreamSourcesSlot() = prev_;
  }
  ScopedTensorRtWeightStreamSources(const ScopedTensorRtWeightStreamSources&) =
      delete;
  ScopedTensorRtWeightStreamSources& operator=(
      const ScopedTensorRtWeightStreamSources&) = delete;

 private:
  const WindowedMoeStreamSourceMap* prev_;
};

inline const char* WindowedMoeRejectReason(const litert::compiler::Op& op) {
  const char* reason = nullptr;
  if (IsWindowedRouterSelectOp(op)) {
    ParseNvidiaWindowedRouterSelectOp(op, nullptr, &reason);
    return reason;
  }
  ParseNvidiaWindowedMoeOp(op, CurrentTensorRtWeightStreamSources(), nullptr,
                           &reason);
  return reason;
}

// --- Dynamic storage-tier validation for `tfl.custom("moe")` (§7) -----------

struct StreamedMoeRecordLayout {
  uint64_t field_offsets[6] = {};  // input order: inputs 3..8 (16-byte padded)
  uint64_t field_sizes[6] = {};
  uint64_t payload_bytes = 0;
  uint64_t min_record_stride = 0;  // payload_bytes rounded up to 4096
};

// Computes the per-expert raw record layout of "odml.moe_expert_records.v1":
// inputs 3..8 concatenated in input order [gate_w, gate_s, up_w, up_s, down_w,
// down_s], each field padded to 16 bytes, rounded up to a multiple of 4096.
inline bool ComputeStreamedMoeRecordLayout(
    int32_t experts, int32_t model_dim, int32_t hidden_dim,
    int32_t weight_encoding, int32_t scale_type,
    const uint32_t scale_repeat[3], StreamedMoeRecordLayout* out) {
  if (out == nullptr || experts < 1 || experts > 1024 || model_dim < 32 ||
      (model_dim % 32) != 0 || hidden_dim < 32 || (hidden_dim % 32) != 0 ||
      (scale_type != 0 && scale_type != 1) ||
      (weight_encoding != kMoeWeightsInt4 &&
       weight_encoding != kMoeWeightsInt2 &&
       weight_encoding != kMoeWeightsCenteredInt2)) {
    return false;
  }
  const uint32_t model_blocks = static_cast<uint32_t>(model_dim / 32);
  const uint32_t hidden_blocks = static_cast<uint32_t>(hidden_dim / 32);
  if (scale_repeat[0] == 0 || (model_blocks % scale_repeat[0]) != 0 ||
      scale_repeat[1] == 0 || (model_blocks % scale_repeat[1]) != 0 ||
      scale_repeat[2] == 0 || (hidden_blocks % scale_repeat[2]) != 0) {
    return false;
  }
  const uint64_t w_bits = IsMoeInt2Encoding(weight_encoding) ? 2u : 4u;
  const uint64_t scale_bytes = scale_type == 0 ? 4u : 2u;
  const uint64_t hidden = static_cast<uint64_t>(hidden_dim);
  const uint64_t model = static_cast<uint64_t>(model_dim);
  StreamedMoeRecordLayout layout;
  layout.field_sizes[0] = hidden * model * w_bits / 8;
  layout.field_sizes[1] =
      hidden * (model_blocks / scale_repeat[0]) * scale_bytes;
  layout.field_sizes[2] = hidden * model * w_bits / 8;
  layout.field_sizes[3] =
      hidden * (model_blocks / scale_repeat[1]) * scale_bytes;
  layout.field_sizes[4] = model * hidden * w_bits / 8;
  layout.field_sizes[5] =
      model * (hidden_blocks / scale_repeat[2]) * scale_bytes;
  uint64_t cursor = 0;
  for (int i = 0; i < 6; ++i) {
    cursor = (cursor + 15u) / 16u * 16u;
    layout.field_offsets[i] = cursor;
    cursor += layout.field_sizes[i];
  }
  layout.payload_bytes = (cursor + 15u) / 16u * 16u;
  layout.min_record_stride = (layout.payload_bytes + 4095u) / 4096u * 4096u;
  *out = layout;
  return true;
}

enum class StreamedMoeSixInputsStatus {
  kNotStreamed,
  kStreamedValid,
  kStreamedInvalid,
};

struct ResolvedStreamedMoeBlock {
  uint32_t external_buffer_id = 0;
  uint32_t record_stride = 0;
  uint64_t bank_length = 0;
  int32_t scale_type = 0;  // 0 FP32, 1 FP16
  // Full-layer logical piece sizes in MoeExpertSource order [3, 5, 7, 4, 6, 8].
  uint64_t piece_sizes[6] = {};
  uint32_t scale_repeat[3] = {1, 1, 1};
};

// Inspects inputs 3..8 of a `tfl.custom("moe")` op against `stream_sources`.
// Returns:
//   - kNotStreamed when none of the six inputs appear in `stream_sources`
//     (ordinary resident op);
//   - kStreamedValid when ALL SIX inputs reference the SAME external_buffer_id
//     with packing "odml.moe_expert_records.v1" and valid record_stride /
//     dtypes / scale shapes;
//   - kStreamedInvalid when 1..5 inputs are streamed, inputs name different
//     external blocks, packing mismatches, or record_stride/length is invalid.
inline StreamedMoeSixInputsStatus ResolveStreamedMoeSixInputs(
    const litert::compiler::Op& op,
    const WindowedMoeStreamSourceMap* stream_sources, int32_t experts,
    int32_t model_dim, int32_t hidden_dim, int32_t weight_encoding,
    ResolvedStreamedMoeBlock* out, const char** reject_reason = nullptr) {
  const auto inputs = op.Inputs();
  if (inputs.size() < 10) {
    if (reject_reason != nullptr) *reject_reason = "input_count";
    return StreamedMoeSixInputsStatus::kNotStreamed;
  }
  if (stream_sources == nullptr || stream_sources->empty()) {
    return StreamedMoeSixInputsStatus::kNotStreamed;
  }

  const WindowedMoeStreamSourceEntry* entries[6] = {};
  int streamed_count = 0;
  for (int k = 0; k < 6; ++k) {
    const litert::compiler::Tensor t = inputs[3 + k];
    if (t.DefiningOp().has_value()) continue;
    const int32_t buf_id = t.Weights().BufferId();
    if (buf_id < 0) continue;
    const auto it = stream_sources->find(buf_id);
    if (it != stream_sources->end()) {
      entries[k] = &it->second;
      ++streamed_count;
    }
  }
  if (streamed_count == 0) {
    return StreamedMoeSixInputsStatus::kNotStreamed;
  }
  const auto invalid = [reject_reason](const char* token) {
    if (reject_reason != nullptr) *reject_reason = token;
    return StreamedMoeSixInputsStatus::kStreamedInvalid;
  };
  if (streamed_count != 6) {
    return invalid("stream_block_mismatch");
  }
  const uint32_t ext_id = entries[0]->external_buffer_id;
  const uint64_t bank_length = entries[0]->length;
  for (int k = 0; k < 6; ++k) {
    if (entries[k]->packing !=
        weight_loader::streaming::kMoeExpertRecordsPackingV1) {
      return invalid("stream_packing_mismatch");
    }
    if (entries[k]->external_buffer_id != ext_id ||
        entries[k]->length != bank_length) {
      return invalid("stream_block_mismatch");
    }
  }
  if (experts < 1 || experts > 1024 || bank_length == 0 ||
      (bank_length % static_cast<uint64_t>(experts)) != 0) {
    return invalid("stream_record_stride");
  }
  const uint64_t stride64 = bank_length / static_cast<uint64_t>(experts);
  if (stride64 < 4096 || (stride64 % 4096) != 0 ||
      stride64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    return invalid("stream_record_stride");
  }

  const litert::ElementType expected_w_dtype =
      IsMoeInt2Encoding(weight_encoding) ? litert::ElementType::Int2
                                         : litert::ElementType::Int4;
  const uint64_t gate_rows =
      static_cast<uint64_t>(hidden_dim) * static_cast<uint64_t>(experts);
  const uint64_t down_rows =
      static_cast<uint64_t>(model_dim) * static_cast<uint64_t>(experts);
  ResolvedStreamedMoeBlock resolved;
  resolved.external_buffer_id = ext_id;
  resolved.record_stride = static_cast<uint32_t>(stride64);
  resolved.bank_length = bank_length;

  for (int p = 0; p < 3; ++p) {
    const litert::compiler::Tensor w = inputs[3 + 2 * p];
    const litert::compiler::Tensor s = inputs[4 + 2 * p];
    if (w.ElementType() != expected_w_dtype) {
      return invalid("weight_dtype_mismatch");
    }
    const uint64_t rows = p == 2 ? down_rows : gate_rows;
    const uint64_t cols =
        static_cast<uint64_t>(p == 2 ? hidden_dim : model_dim);
    const auto w_ranked = w.RankedTensorType();
    if (!w_ranked) return invalid("weight_tensor");
    const auto w_elems = w_ranked->Layout().NumElements();
    if (!w_elems || *w_elems <= 0 ||
        static_cast<uint64_t>(*w_elems) != rows * cols) {
      return invalid("weight_tensor");
    }
    const int32_t stype =
        s.ElementType() == litert::ElementType::Float32
            ? 0
            : (s.ElementType() == litert::ElementType::Float16 ? 1 : -1);
    if (stype < 0 || (p > 0 && stype != resolved.scale_type)) {
      return invalid("scale_tensor");
    }
    resolved.scale_type = stype;

    const auto s_ranked = s.RankedTensorType();
    if (!s_ranked) return invalid("scale_tensor");
    const auto s_elems = s_ranked->Layout().NumElements();
    if (!s_elems || *s_elems <= 0) return invalid("scale_tensor");
    const size_t scale_elem_bytes = stype == 0 ? 4u : 2u;
    const uint64_t scale_bytes =
        static_cast<uint64_t>(*s_elems) * scale_elem_bytes;
    const size_t repeat =
        MoeScaleRepeat(scale_bytes, scale_elem_bytes, rows, cols);
    if (repeat == 0 ||
        repeat > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      return invalid("scale_tensor");
    }
    resolved.scale_repeat[p] = static_cast<uint32_t>(repeat);
    resolved.piece_sizes[p] =
        MoeArenaWeightBytes(p, experts, model_dim, hidden_dim, weight_encoding,
                            /*native_int2=*/IsMoeInt2Encoding(weight_encoding));
    resolved.piece_sizes[3 + p] = scale_bytes;
  }

  StreamedMoeRecordLayout rec_layout;
  if (!ComputeStreamedMoeRecordLayout(experts, model_dim, hidden_dim,
                                      weight_encoding, resolved.scale_type,
                                      resolved.scale_repeat, &rec_layout) ||
      stride64 < rec_layout.min_record_stride) {
    return invalid("stream_record_stride");
  }

  if (out != nullptr) *out = resolved;
  if (reject_reason != nullptr) *reject_reason = nullptr;
  return StreamedMoeSixInputsStatus::kStreamedValid;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_MOE_OP_H_
