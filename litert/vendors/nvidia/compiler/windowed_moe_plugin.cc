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

#include "litert/vendors/nvidia/compiler/windowed_moe_plugin.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "cuda_runtime_api.h"
#include "litert/c/litert_common.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "litert/vendors/nvidia/trtllm/windowed_moe.h"
#include "weight_loader/streaming/expert_record_layout.h"

// NVTX ranges around enqueue(). Not on Windows: the NVTX headers include
// <windows.h> there.
#if !defined(_WIN32)
#include "third_party/gpus/cuda/include/nvtx3/nvToolsExt.h"
#endif

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::InferExpertRecordFormat;
using ::weight_loader::streaming::kExpertRecordFormatV1;
using ::weight_loader::streaming::kExpertRecordFormatV2;
using ::weight_loader::streaming::ValidateExpertRecordLayout;

// The NVTX range that a plugin puts around its enqueue(): whether it does,
// and the name of the range. Decided when the plugin is constructed and
// copied with it; no allocation.
struct EnqueueNvtxRange {
  bool enabled = false;
  char name[64] = {};
};

// The range of a plugin that is constructed now. Only a plugin of the runtime
// phase has one, and only if LITERT_NVIDIA_MOE_STREAM_NVTX is "1" now: the
// environment is read here, once per plugin, and nowhere on the way of an
// enqueue.
EnqueueNvtxRange MakeEnqueueNvtxRange(bool is_runtime, const char* prefix,
                                      uint32_t external_buffer_id) noexcept {
  EnqueueNvtxRange range;
  range.enabled = is_runtime && MoeStreamEnvSwitchIsOn(kMoeStreamEnvNvtx);
  if (range.enabled) {
    std::snprintf(range.name, sizeof(range.name), "%s g=%u", prefix,
                  static_cast<unsigned>(external_buffer_id));
  }
  return range;
}

// Whether a plugin that is constructed now reports its enqueue() to its
// binder, for the trace of the session: a plugin of the runtime phase that
// has a binder, when LITERT_NVIDIA_MOE_STREAM_TRACE_PATH names a file now.
// Read here, once per plugin, as the NVTX switch is.
bool TraceEnqueueIsOn(bool is_runtime, const MoeStreamBinder* binder) noexcept {
  return is_runtime && binder != nullptr &&
         MoeStreamEnvValue(kMoeStreamEnvTracePath)[0] != '\0';
}

// An NVTX range from here to the end of the scope, if `enabled`: one test of
// a flag if not.
class ScopedNvtxRange {
 public:
  ScopedNvtxRange(bool enabled, const char* name) noexcept : enabled_(enabled) {
#if !defined(_WIN32)
    if (enabled_) {
      nvtxRangePushA(name);
    }
#else
    static_cast<void>(name);
#endif
  }
  ~ScopedNvtxRange() {
#if !defined(_WIN32)
    if (enabled_) {
      nvtxRangePop();
    }
#endif
  }
  ScopedNvtxRange(const ScopedNvtxRange&) = delete;
  ScopedNvtxRange& operator=(const ScopedNvtxRange&) = delete;

 private:
  const bool enabled_;
};

// RouterSelect serialized field names (strictly in §6.7 order).
constexpr char kFieldSchema[] = "schema";
constexpr char kFieldExperts[] = "experts";
constexpr char kFieldWindow[] = "window";
constexpr char kFieldRows[] = "rows";
constexpr char kFieldCombine[] = "combine";
constexpr char kFieldLogitsType[] = "logits_type";
constexpr char kFieldInitialIds[] = "initial_ids";
constexpr char kFieldBound[] = "bound";
constexpr char kFieldExternalBufferId[] = "external_buffer_id";
constexpr char kFieldLookaheadDistance[] = "lookahead_distance";

// Additional WindowedMoe serialized field names (strictly in §6.7 order).
constexpr char kFieldLatent[] = "latent";
constexpr char kFieldFfw[] = "ffw";
constexpr char kFieldWeightBits[] = "weight_bits";
constexpr char kFieldZeroPointOffset[] = "zero_point_offset";
constexpr char kFieldRecordStride[] = "record_stride";
constexpr char kFieldRecordAlignment[] = "record_alignment";
constexpr char kFieldGateOffset[] = "gate_offset";
constexpr char kFieldDownOffset[] = "down_offset";
constexpr char kFieldGateScaleOffset[] = "gate_scale_offset";
constexpr char kFieldDownScaleOffset[] = "down_scale_offset";
constexpr char kFieldActivationType[] = "activation_type";
constexpr char kFieldBankLength[] = "bank_length";
constexpr char kFieldRouterBound[] = "router_bound";

nvinfer1::DataType TypeCodeToTrt(int32_t code) noexcept {
  switch (code) {
    case 0:
      return nvinfer1::DataType::kFLOAT;
    case 1:
      return nvinfer1::DataType::kHALF;
    case 2:
      return nvinfer1::DataType::kBF16;
    default:
      return nvinfer1::DataType::kFLOAT;
  }
}

bool ValidateInitialIds(const std::vector<int32_t>& ids, int32_t window,
                        int32_t experts) noexcept {
  if (window < 1 || window > LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS ||
      window >= experts) {
    return false;
  }
  if (static_cast<int32_t>(ids.size()) != window) return false;
  for (int32_t i = 0; i < window; ++i) {
    if (ids[i] < 0 || ids[i] >= experts) return false;
    for (int32_t j = 0; j < i; ++j) {
      if (ids[i] == ids[j]) return false;
    }
  }
  return true;
}

std::vector<int32_t> NormalizeInitialIds(const std::vector<int32_t>& ids,
                                         int32_t window) {
  if (!ids.empty()) return ids;
  std::vector<int32_t> out(window);
  for (int32_t k = 0; k < window; ++k) out[k] = k;
  return out;
}

bool ValidateRouterParams(const WindowedRouterSelectPluginParams& p) noexcept {
  LiteRtNvidiaWindowedMoeShape shape{};
  shape.rows = p.rows;
  shape.experts = p.experts;
  shape.window = p.window;
  shape.combine = p.combine;
  shape.logits_type = p.logits_type;
  if (!LiteRtNvidiaWindowedRouterSupports(&shape)) return false;
  if (p.lookahead_distance < 0) return false;
  return ValidateInitialIds(p.initial_ids, p.window, p.experts);
}

// Builds the ExpertRecordLayout for `p` and infers record_format (1 or 2)
// from `p.bank_length` so serialized engines keep the exact 19 fields.
bool LayoutFromMoeParams(const WindowedMoePluginParams& p,
                         ExpertRecordLayout* out) noexcept {
  if (out == nullptr || p.experts <= 0 || p.ffw <= 0 || p.latent <= 0 ||
      p.weight_bits <= 0 || p.record_stride <= 0 || p.record_alignment <= 0 ||
      p.gate_offset < 0 || p.down_offset < 0 || p.gate_scale_offset < 0 ||
      p.down_scale_offset < 0 || p.bank_length == 0) {
    return false;
  }
  ExpertRecordLayout layout;
  layout.num_experts = static_cast<uint32_t>(p.experts);
  layout.ffw_dim = static_cast<uint32_t>(p.ffw);
  layout.latent_dim = static_cast<uint32_t>(p.latent);
  layout.weight_bits = static_cast<uint32_t>(p.weight_bits);
  layout.weight_zero_point_offset = p.zero_point_offset;
  layout.record_stride = static_cast<uint32_t>(p.record_stride);
  layout.record_alignment = static_cast<uint32_t>(p.record_alignment);
  layout.gate_packed_offset = static_cast<uint32_t>(p.gate_offset);
  layout.down_packed_offset = static_cast<uint32_t>(p.down_offset);
  layout.gate_scale_offset = static_cast<uint32_t>(p.gate_scale_offset);
  layout.down_scale_offset = static_cast<uint32_t>(p.down_scale_offset);
  if (!InferExpertRecordFormat(&layout, p.bank_length)) {
    return false;
  }
  *out = layout;
  return true;
}

LiteRtNvidiaWindowedMoeShape ShapeFromMoeParams(
    const WindowedMoePluginParams& p, bool resident_scales) noexcept {
  LiteRtNvidiaWindowedMoeShape s{};
  s.rows = p.rows;
  s.experts = p.experts;
  s.window = p.window;
  s.latent = p.latent;
  s.ffw = p.ffw;
  s.weight_bits = p.weight_bits;
  s.zero_point_offset = p.zero_point_offset;
  s.record_stride = p.record_stride;
  s.gate_offset = p.gate_offset;
  s.down_offset = p.down_offset;
  s.gate_scale_offset = p.gate_scale_offset;
  s.down_scale_offset = p.down_scale_offset;
  s.combine = 0;
  s.logits_type = 0;
  s.activation_type = p.activation_type;
  for (int32_t k = 0;
       k < p.window && k < static_cast<int32_t>(p.initial_ids.size()) &&
       k < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS;
       ++k) {
    s.initial_ids[k] = p.initial_ids[k];
  }
  s.resident_scales = resident_scales ? 1 : 0;
  return s;
}

bool ValidateMoeParams(const WindowedMoePluginParams& p,
                       uint32_t* record_format_out = nullptr) noexcept {
  ExpertRecordLayout layout;
  if (!LayoutFromMoeParams(p, &layout)) return false;
  const LiteRtNvidiaWindowedMoeShape shape =
      ShapeFromMoeParams(p, layout.resident_scales());
  if (!LiteRtNvidiaWindowedMoeSupports(&shape)) return false;
  if (p.record_alignment < 4096 ||
      (static_cast<uint32_t>(p.record_alignment) &
       (static_cast<uint32_t>(p.record_alignment) - 1u)) != 0u ||
      (p.record_stride % p.record_alignment) != 0) {
    return false;
  }
  if (!ValidateInitialIds(p.initial_ids, p.window, p.experts)) return false;
  if (p.bank_length != layout.bank_bytes()) return false;
  if (ValidateExpertRecordLayout(layout, p.bank_length, nullptr) !=
      kLiteRtStatusOk) {
    return false;
  }
  if (record_format_out != nullptr) {
    *record_format_out = layout.record_format;
  }
  return true;
}

const nvinfer1::PluginField* FindField(
    const nvinfer1::PluginFieldCollection* fc, const char* name) noexcept {
  if (fc == nullptr || fc->fields == nullptr || name == nullptr) return nullptr;
  for (int32_t i = 0; i < fc->nbFields; ++i) {
    if (fc->fields[i].name != nullptr &&
        std::strcmp(fc->fields[i].name, name) == 0) {
      return &fc->fields[i];
    }
  }
  return nullptr;
}

bool ReadInt32Field(const nvinfer1::PluginFieldCollection* fc, const char* name,
                    int32_t* out) noexcept {
  const nvinfer1::PluginField* f = FindField(fc, name);
  if (f == nullptr || f->data == nullptr || f->length != 1 ||
      f->type != nvinfer1::PluginFieldType::kINT32) {
    return false;
  }
  *out = *static_cast<const int32_t*>(f->data);
  return true;
}

bool ReadInt64Field(const nvinfer1::PluginFieldCollection* fc, const char* name,
                    int64_t* out) noexcept {
  const nvinfer1::PluginField* f = FindField(fc, name);
  if (f == nullptr || f->data == nullptr || f->length != 1 ||
      f->type != nvinfer1::PluginFieldType::kINT64) {
    return false;
  }
  *out = *static_cast<const int64_t*>(f->data);
  return true;
}

bool ReadFloat32Field(const nvinfer1::PluginFieldCollection* fc,
                      const char* name, float* out) noexcept {
  const nvinfer1::PluginField* f = FindField(fc, name);
  if (f == nullptr || f->data == nullptr || f->length != 1 ||
      f->type != nvinfer1::PluginFieldType::kFLOAT32) {
    return false;
  }
  *out = *static_cast<const float*>(f->data);
  return true;
}

bool ReadInt32VectorField(const nvinfer1::PluginFieldCollection* fc,
                          const char* name, int32_t expected_length,
                          std::vector<int32_t>* out) {
  const nvinfer1::PluginField* f = FindField(fc, name);
  if (f == nullptr || f->data == nullptr ||
      f->type != nvinfer1::PluginFieldType::kINT32 ||
      f->length != expected_length || expected_length < 1) {
    return false;
  }
  const auto* ptr = static_cast<const int32_t*>(f->data);
  out->assign(ptr, ptr + expected_length);
  return true;
}

bool CheckSchemaFirstField(const nvinfer1::PluginFieldCollection* fc) noexcept {
  if (fc == nullptr || fc->fields == nullptr || fc->nbFields < 1) return false;
  const nvinfer1::PluginField& first = fc->fields[0];
  if (first.name == nullptr || std::strcmp(first.name, kFieldSchema) != 0 ||
      first.type != nvinfer1::PluginFieldType::kINT32 || first.length != 1 ||
      first.data == nullptr) {
    return false;
  }
  return *static_cast<const int32_t*>(first.data) ==
         kWindowedMoePluginSchemaVersion;
}

// ===========================================================================
// LiteRtNvidiaWindowedRouterSelect
// ===========================================================================

class WindowedRouterSelectPlugin final : public nvinfer1::IPluginV3,
                                         public nvinfer1::IPluginV3OneCore,
                                         public nvinfer1::IPluginV3OneBuild,
                                         public nvinfer1::IPluginV3OneRuntime {
 public:
  static constexpr int32_t kNumFields = 10;

  WindowedRouterSelectPlugin(const WindowedRouterSelectPluginParams& params,
                             bool is_runtime, MoeStreamBinder* binder) noexcept
      : schema_(kWindowedMoePluginSchemaVersion),
        experts_(params.experts),
        window_(params.window),
        rows_(params.rows),
        combine_(params.combine),
        logits_type_(params.logits_type),
        bound_(params.bound ? 1 : 0),
        external_buffer_id_(static_cast<int32_t>(params.external_buffer_id)),
        lookahead_distance_(params.lookahead_distance),
        initial_ids_(params.initial_ids),
        is_runtime_(is_runtime),
        binder_(binder),
        nvtx_(MakeEnqueueNvtxRange(is_runtime, "moe_stream::router_enqueue",
                                   params.external_buffer_id)),
        // Read here, once, and only by a plugin of the runtime phase: an
        // engine that is built is the same whatever the environment says.
        freeze_window_(is_runtime &&
                       MoeStreamEnvSwitchIsOn(kMoeStreamEnvFreezeWindow)),
        trace_enqueue_(TraceEnqueueIsOn(is_runtime, binder)) {
    InitFieldCollection();
  }

  WindowedRouterSelectPlugin(const WindowedRouterSelectPlugin& other) noexcept
      : schema_(other.schema_),
        experts_(other.experts_),
        window_(other.window_),
        rows_(other.rows_),
        combine_(other.combine_),
        logits_type_(other.logits_type_),
        bound_(other.bound_),
        external_buffer_id_(other.external_buffer_id_),
        lookahead_distance_(other.lookahead_distance_),
        initial_ids_(other.initial_ids_),
        is_runtime_(other.is_runtime_),
        binder_(other.binder_),
        nvtx_(other.nvtx_),
        freeze_window_(other.freeze_window_),
        trace_enqueue_(other.trace_enqueue_),
        group_(other.group_),
        group_owner_(other.group_owner_) {
    InitFieldCollection();
  }

  // --- IPluginV3 ---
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
    return new (std::nothrow) WindowedRouterSelectPlugin(*this);
  }

  // --- IPluginV3OneCore ---
  const char* getPluginName() const noexcept override {
    return kWindowedRouterSelectPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kWindowedMoePluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kWindowedMoePluginNamespace;
  }

  // --- IPluginV3OneBuild ---
  int32_t getNbOutputs() const noexcept override { return 3; }

  int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs,
                             const nvinfer1::DataType* inputTypes,
                             int32_t nbInputs) const noexcept override {
    if (outputTypes == nullptr || inputTypes == nullptr || nbInputs != 2 ||
        nbOutputs != 3) {
      return 1;
    }
    outputTypes[0] = nvinfer1::DataType::kINT32;  // window_state_out
    outputTypes[1] = nvinfer1::DataType::kINT32;  // window_trace
    outputTypes[2] = nvinfer1::DataType::kFLOAT;  // combine_weights
    return 0;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t nbInputs,
                          const nvinfer1::DimsExprs* shapeInputs,
                          int32_t nbShapeInputs, nvinfer1::DimsExprs* outputs,
                          int32_t nbOutputs,
                          nvinfer1::IExprBuilder& exprBuilder) noexcept
      override {
    static_cast<void>(shapeInputs);
    static_cast<void>(nbShapeInputs);
    if (inputs == nullptr || outputs == nullptr || nbInputs != 2 ||
        nbOutputs != 3) {
      return 1;
    }
    outputs[0] = inputs[1];
    outputs[1].nbDims = 2;
    outputs[1].d[0] = exprBuilder.constant(rows_);
    outputs[1].d[1] = exprBuilder.constant(window_ + 1);
    outputs[2].nbDims = 2;
    outputs[2].d[0] = exprBuilder.constant(rows_);
    outputs[2].d[1] = exprBuilder.constant(window_);
    return 0;
  }

  bool supportsFormatCombination(int32_t pos,
                                 const nvinfer1::DynamicPluginTensorDesc* inOut,
                                 int32_t nbInputs,
                                 int32_t nbOutputs) noexcept override {
    if (inOut == nullptr || nbInputs != 2 || nbOutputs != 3 || pos < 0 ||
        pos >= 5) {
      return false;
    }
    if (inOut[pos].desc.format != nvinfer1::TensorFormat::kLINEAR) {
      return false;
    }
    switch (pos) {
      case 0:
        return inOut[0].desc.type == TypeCodeToTrt(logits_type_);
      case 1:
      case 2:
      case 3:
        return inOut[pos].desc.type == nvinfer1::DataType::kINT32;
      case 4:
        return inOut[pos].desc.type == nvinfer1::DataType::kFLOAT;
      default:
        return false;
    }
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in,
                          int32_t nbInputs,
                          const nvinfer1::DynamicPluginTensorDesc* out,
                          int32_t nbOutputs) noexcept override {
    return (in != nullptr && out != nullptr && nbInputs == 2 && nbOutputs == 3)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t nbInputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t nbOutputs) const noexcept override {
    static_cast<void>(inputs);
    static_cast<void>(nbInputs);
    static_cast<void>(outputs);
    static_cast<void>(nbOutputs);
    return 0;
  }

  // --- IPluginV3OneRuntime ---
  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* in, int32_t nbInputs,
                        const nvinfer1::PluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override {
    return (in != nullptr && out != nullptr && nbInputs == 2 && nbOutputs == 3)
               ? 0
               : 1;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override {
    static_cast<void>(context);
    auto* copy = static_cast<WindowedRouterSelectPlugin*>(clone());
    if (copy == nullptr) return nullptr;
    if (copy->is_runtime_ && copy->bound_ != 0 && copy->binder_ != nullptr &&
        copy->group_owner_ == nullptr) {
      MoeStreamBinder::GroupSpec spec;
      spec.external_buffer_id =
          static_cast<uint32_t>(copy->external_buffer_id_);
      spec.bank_length = 0;  // Lookup already-attached group by buffer id.
      spec.window = copy->window_;
      spec.initial_ids = copy->initial_ids_.data();
      std::string err;
      copy->group_owner_ = copy->binder_->Bind(spec, &copy->group_, &err);
      if (copy->group_owner_ == nullptr) {
        std::fprintf(stderr,
                     "[%s] failed to bind external_buffer_id=%u: %s\n",
                     kWindowedRouterSelectPluginName, spec.external_buffer_id,
                     err.c_str());
        delete copy;
        return nullptr;
      }
    }
    return copy;
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                  const nvinfer1::PluginTensorDesc* outputDesc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(inputDesc);
    static_cast<void>(outputDesc);
    static_cast<void>(workspace);
    if (inputs == nullptr || outputs == nullptr) return 1;
    ScopedNvtxRange nvtx_range(nvtx_.enabled, nvtx_.name);
    const uint64_t trace_begin_ns =
        trace_enqueue_ ? MoeStreamMonotonicRawNs() : 0;

    const LiteRtNvidiaMoeStreamGroup* group_ptr = nullptr;
    if (is_runtime_ && bound_ != 0) {
      if (group_owner_ == nullptr || group_.mailbox == nullptr ||
          group_.shadow == nullptr) {
        std::fprintf(
            stderr,
            "[%s] unbound runtime router plugin cannot enqueue (bound=1, "
            "external_buffer_id=%u)\n",
            kWindowedRouterSelectPluginName,
            static_cast<uint32_t>(external_buffer_id_));
        return 1;
      }
      group_ptr = &group_;
    }

    LiteRtNvidiaWindowedMoeShape shape{};
    shape.rows = rows_;
    shape.experts = experts_;
    shape.window = window_;
    shape.combine = combine_;
    shape.logits_type = logits_type_;
    for (int32_t k = 0; k < window_; ++k) {
      shape.initial_ids[k] = initial_ids_[k];
    }

    const cudaError_t status = LiteRtNvidiaLaunchWindowedRouterSelectEx(
        &shape, group_ptr, freeze_window_ ? 1 : 0, inputs[0],
        static_cast<const int32_t*>(inputs[1]),
        static_cast<int32_t*>(outputs[0]), static_cast<int32_t*>(outputs[1]),
        static_cast<float*>(outputs[2]), stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "[%s] CUDA launch failed: %s (%d): %s\n",
                   kWindowedRouterSelectPluginName, cudaGetErrorName(status),
                   static_cast<int>(status), cudaGetErrorString(status));
      return 1;
    }
    if (trace_enqueue_) {
      binder_->TraceEnqueue(MoeStreamBinder::EnqueueKind::kRouterSelect,
                            static_cast<uint32_t>(external_buffer_id_),
                            trace_begin_ns, MoeStreamMonotonicRawNs());
    }
    return 0;
  }

  // Whether this plugin keeps the window as it is (the frozen-window control
  // of LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW). Not a serialized field.
  bool freeze_window() const noexcept { return freeze_window_; }

 private:
  void InitFieldCollection() noexcept {
    // Exact order required by §6.7:
    // schema, experts, window, rows, combine, logits_type, initial_ids[K],
    // bound, external_buffer_id, lookahead_distance.
    fields_ = {{
        {kFieldSchema, &schema_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExperts, &experts_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldWindow, &window_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldRows, &rows_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldCombine, &combine_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldLogitsType, &logits_type_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldInitialIds, initial_ids_.data(),
         nvinfer1::PluginFieldType::kINT32, window_},
        {kFieldBound, &bound_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExternalBufferId, &external_buffer_id_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldLookaheadDistance, &lookahead_distance_,
         nvinfer1::PluginFieldType::kINT32, 1},
    }};
    field_collection_ = {kNumFields, fields_.data()};
  }

  int32_t schema_;
  int32_t experts_;
  int32_t window_;
  int32_t rows_;
  int32_t combine_;
  int32_t logits_type_;
  int32_t bound_;
  int32_t external_buffer_id_;
  int32_t lookahead_distance_;
  std::vector<int32_t> initial_ids_;

  bool is_runtime_;
  MoeStreamBinder* binder_;
  EnqueueNvtxRange nvtx_;
  bool freeze_window_;
  // Not false only with a binder (TraceEnqueueIsOn()).
  bool trace_enqueue_;
  LiteRtNvidiaMoeStreamGroup group_{};
  std::shared_ptr<void> group_owner_;

  std::array<nvinfer1::PluginField, kNumFields> fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

class WindowedRouterSelectPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  explicit WindowedRouterSelectPluginCreator(
      MoeStreamBinder* binder = nullptr) noexcept
      : binder_(binder) {
    fields_ = {{
        {kFieldSchema, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExperts, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldWindow, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldRows, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldCombine, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldLogitsType, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldInitialIds, nullptr, nvinfer1::PluginFieldType::kINT32, 0},
        {kFieldBound, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExternalBufferId, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldLookaheadDistance, nullptr, nvinfer1::PluginFieldType::kINT32,
         1},
    }};
    field_collection_ = {WindowedRouterSelectPlugin::kNumFields,
                         fields_.data()};
  }

  const char* getPluginName() const noexcept override {
    return kWindowedRouterSelectPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kWindowedMoePluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kWindowedMoePluginNamespace;
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }

  nvinfer1::IPluginV3* createPlugin(const char* name,
                                    const nvinfer1::PluginFieldCollection* fc,
                                    nvinfer1::TensorRTPhase phase) noexcept
      override {
    static_cast<void>(name);
    if (!CheckSchemaFirstField(fc)) return nullptr;

    WindowedRouterSelectPluginParams params;
    int32_t bound_i = 0;
    int32_t ext_buf_i = 0;
    if (!ReadInt32Field(fc, kFieldExperts, &params.experts) ||
        !ReadInt32Field(fc, kFieldWindow, &params.window) ||
        !ReadInt32Field(fc, kFieldRows, &params.rows) ||
        !ReadInt32Field(fc, kFieldCombine, &params.combine) ||
        !ReadInt32Field(fc, kFieldLogitsType, &params.logits_type) ||
        !ReadInt32Field(fc, kFieldBound, &bound_i) ||
        !ReadInt32Field(fc, kFieldExternalBufferId, &ext_buf_i) ||
        !ReadInt32Field(fc, kFieldLookaheadDistance,
                        &params.lookahead_distance)) {
      return nullptr;
    }
    if (bound_i != 0 && bound_i != 1) return nullptr;
    params.bound = bound_i != 0;
    params.external_buffer_id = static_cast<uint32_t>(ext_buf_i);
    if (!ReadInt32VectorField(fc, kFieldInitialIds, params.window,
                              &params.initial_ids)) {
      return nullptr;
    }
    if (!ValidateRouterParams(params)) return nullptr;

    const bool is_runtime = (phase == nvinfer1::TensorRTPhase::kRUNTIME);
    return new (std::nothrow) WindowedRouterSelectPlugin(
        params, is_runtime, is_runtime ? binder_ : nullptr);
  }

 private:
  MoeStreamBinder* binder_;
  std::array<nvinfer1::PluginField, WindowedRouterSelectPlugin::kNumFields>
      fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

// ===========================================================================
// LiteRtNvidiaWindowedMoe
// ===========================================================================

class WindowedMoePlugin final : public nvinfer1::IPluginV3,
                                public nvinfer1::IPluginV3OneCore,
                                public nvinfer1::IPluginV3OneBuild,
                                public nvinfer1::IPluginV3OneRuntime {
 public:
  static constexpr int32_t kNumFields = 19;

  WindowedMoePlugin(const WindowedMoePluginParams& params,
                    uint32_t record_format, bool is_runtime,
                    MoeStreamBinder* binder) noexcept
      : schema_(kWindowedMoePluginSchemaVersion),
        experts_(params.experts),
        window_(params.window),
        rows_(params.rows),
        latent_(params.latent),
        ffw_(params.ffw),
        weight_bits_(params.weight_bits),
        zero_point_offset_(params.zero_point_offset),
        record_stride_(params.record_stride),
        record_alignment_(params.record_alignment),
        gate_offset_(params.gate_offset),
        down_offset_(params.down_offset),
        gate_scale_offset_(params.gate_scale_offset),
        down_scale_offset_(params.down_scale_offset),
        activation_type_(params.activation_type),
        external_buffer_id_(static_cast<int32_t>(params.external_buffer_id)),
        bank_length_(static_cast<int64_t>(params.bank_length)),
        router_bound_(params.router_bound ? 1 : 0),
        initial_ids_(params.initial_ids),
        record_format_(record_format),
        is_runtime_(is_runtime),
        binder_(binder),
        nvtx_(MakeEnqueueNvtxRange(is_runtime, "moe_stream::moe_enqueue",
                                   params.external_buffer_id)),
        trace_enqueue_(TraceEnqueueIsOn(is_runtime, binder)) {
    InitFieldCollection();
  }

  WindowedMoePlugin(const WindowedMoePlugin& other) noexcept
      : schema_(other.schema_),
        experts_(other.experts_),
        window_(other.window_),
        rows_(other.rows_),
        latent_(other.latent_),
        ffw_(other.ffw_),
        weight_bits_(other.weight_bits_),
        zero_point_offset_(other.zero_point_offset_),
        record_stride_(other.record_stride_),
        record_alignment_(other.record_alignment_),
        gate_offset_(other.gate_offset_),
        down_offset_(other.down_offset_),
        gate_scale_offset_(other.gate_scale_offset_),
        down_scale_offset_(other.down_scale_offset_),
        activation_type_(other.activation_type_),
        external_buffer_id_(other.external_buffer_id_),
        bank_length_(other.bank_length_),
        router_bound_(other.router_bound_),
        initial_ids_(other.initial_ids_),
        record_format_(other.record_format_),
        is_runtime_(other.is_runtime_),
        binder_(other.binder_),
        nvtx_(other.nvtx_),
        trace_enqueue_(other.trace_enqueue_),
        group_(other.group_),
        group_owner_(other.group_owner_) {
    InitFieldCollection();
  }

  MoeStreamBinder::GroupSpec BuildGroupSpec() const noexcept {
    MoeStreamBinder::GroupSpec spec;
    spec.external_buffer_id = static_cast<uint32_t>(external_buffer_id_);
    spec.bank_length = static_cast<uint64_t>(bank_length_);
    spec.window = window_;
    spec.layout.num_experts = static_cast<uint32_t>(experts_);
    spec.layout.ffw_dim = static_cast<uint32_t>(ffw_);
    spec.layout.latent_dim = static_cast<uint32_t>(latent_);
    spec.layout.weight_bits = static_cast<uint32_t>(weight_bits_);
    spec.layout.weight_zero_point_offset = zero_point_offset_;
    spec.layout.record_stride = static_cast<uint32_t>(record_stride_);
    spec.layout.record_alignment = static_cast<uint32_t>(record_alignment_);
    spec.layout.gate_packed_offset = static_cast<uint32_t>(gate_offset_);
    spec.layout.down_packed_offset = static_cast<uint32_t>(down_offset_);
    spec.layout.gate_scale_offset = static_cast<uint32_t>(gate_scale_offset_);
    spec.layout.down_scale_offset = static_cast<uint32_t>(down_scale_offset_);
    spec.layout.record_format = record_format_;
    spec.initial_ids = initial_ids_.data();
    return spec;
  }

  // Pure metadata registration at createPlugin() time (§6.1 lazy attach).
  void RegisterSpec() const noexcept {
    if (binder_ == nullptr) return;
    binder_->RegisterGroupSpec(BuildGroupSpec());
  }

  // Binds this plugin to the session via `binder_`. Returns true if bound.
  bool BindNow() noexcept {
    if (group_owner_ != nullptr) return true;
    if (binder_ == nullptr) return false;
    const MoeStreamBinder::GroupSpec spec = BuildGroupSpec();
    std::string err;
    group_owner_ = binder_->Bind(spec, &group_, &err);
    if (group_owner_ == nullptr) {
      std::fprintf(stderr, "[%s] failed to bind external_buffer_id=%u: %s\n",
                   kWindowedMoePluginName, spec.external_buffer_id,
                   err.c_str());
      return false;
    }
    return true;
  }

  // --- IPluginV3 ---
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
    return new (std::nothrow) WindowedMoePlugin(*this);
  }

  // --- IPluginV3OneCore ---
  const char* getPluginName() const noexcept override {
    return kWindowedMoePluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kWindowedMoePluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kWindowedMoePluginNamespace;
  }

  // --- IPluginV3OneBuild ---
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs,
                             const nvinfer1::DataType* inputTypes,
                             int32_t nbInputs) const noexcept override {
    if (outputTypes == nullptr || inputTypes == nullptr || nbInputs != 3 ||
        nbOutputs != 1) {
      return 1;
    }
    outputTypes[0] = TypeCodeToTrt(activation_type_);
    return 0;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t nbInputs,
                          const nvinfer1::DimsExprs* shapeInputs,
                          int32_t nbShapeInputs, nvinfer1::DimsExprs* outputs,
                          int32_t nbOutputs,
                          nvinfer1::IExprBuilder& exprBuilder) noexcept
      override {
    static_cast<void>(shapeInputs);
    static_cast<void>(nbShapeInputs);
    static_cast<void>(exprBuilder);
    if (inputs == nullptr || outputs == nullptr || nbInputs != 3 ||
        nbOutputs != 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    return 0;
  }

  bool supportsFormatCombination(int32_t pos,
                                 const nvinfer1::DynamicPluginTensorDesc* inOut,
                                 int32_t nbInputs,
                                 int32_t nbOutputs) noexcept override {
    if (inOut == nullptr || nbInputs != 3 || nbOutputs != 1 || pos < 0 ||
        pos >= 4) {
      return false;
    }
    if (inOut[pos].desc.format != nvinfer1::TensorFormat::kLINEAR) {
      return false;
    }
    switch (pos) {
      case 0:
      case 3:
        return inOut[pos].desc.type == TypeCodeToTrt(activation_type_);
      case 1:
        return inOut[1].desc.type == nvinfer1::DataType::kINT32;
      case 2:
        return inOut[2].desc.type == nvinfer1::DataType::kFLOAT;
      default:
        return false;
    }
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in,
                          int32_t nbInputs,
                          const nvinfer1::DynamicPluginTensorDesc* out,
                          int32_t nbOutputs) noexcept override {
    return (in != nullptr && out != nullptr && nbInputs == 3 && nbOutputs == 1)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t nbInputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t nbOutputs) const noexcept override {
    static_cast<void>(inputs);
    static_cast<void>(nbInputs);
    static_cast<void>(outputs);
    static_cast<void>(nbOutputs);
    const LiteRtNvidiaWindowedMoeShape shape = BuildKernelShape();
    return LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape);
  }

  // --- IPluginV3OneRuntime ---
  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* in, int32_t nbInputs,
                        const nvinfer1::PluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override {
    return (in != nullptr && out != nullptr && nbInputs == 3 && nbOutputs == 1)
               ? 0
               : 1;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override {
    static_cast<void>(context);
    auto* copy = static_cast<WindowedMoePlugin*>(clone());
    if (copy == nullptr) return nullptr;
    if (copy->is_runtime_ && copy->binder_ != nullptr &&
        copy->group_owner_ == nullptr) {
      if (!copy->BindNow()) {
        delete copy;
        return nullptr;
      }
    }
    return copy;
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                  const nvinfer1::PluginTensorDesc* outputDesc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(inputDesc);
    static_cast<void>(outputDesc);
    if (inputs == nullptr || outputs == nullptr) return 1;
    // Build-time tactic timing runs without an attached expert bank.
    if (!is_runtime_) return 0;
    ScopedNvtxRange nvtx_range(nvtx_.enabled, nvtx_.name);
    const uint64_t trace_begin_ns =
        trace_enqueue_ ? MoeStreamMonotonicRawNs() : 0;

    if (group_owner_ == nullptr || group_.mailbox == nullptr ||
        group_.shadow == nullptr || group_.host_ring == nullptr ||
        (record_format_ == kExpertRecordFormatV2 &&
         group_.resident_scales == nullptr)) {
      std::fprintf(stderr,
                   "[%s] unbound runtime plugin cannot enqueue "
                   "(external_buffer_id=%u)\n",
                   kWindowedMoePluginName,
                   static_cast<uint32_t>(external_buffer_id_));
      return 1;
    }
    if (workspace == nullptr) return 1;

    const LiteRtNvidiaWindowedMoeShape shape = BuildKernelShape();
    const cudaError_t status = LiteRtNvidiaLaunchWindowedMoeEx(
        &shape, &group_, router_bound_, inputs[0],
        static_cast<const int32_t*>(inputs[1]),
        static_cast<const float*>(inputs[2]), workspace, outputs[0], stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "[%s] CUDA launch failed: %s (%d): %s\n",
                   kWindowedMoePluginName, cudaGetErrorName(status),
                   static_cast<int>(status), cudaGetErrorString(status));
      return 1;
    }
    if (trace_enqueue_) {
      binder_->TraceEnqueue(MoeStreamBinder::EnqueueKind::kWindowedMoe,
                            static_cast<uint32_t>(external_buffer_id_),
                            trace_begin_ns, MoeStreamMonotonicRawNs());
    }
    return 0;
  }

 private:
  LiteRtNvidiaWindowedMoeShape BuildKernelShape() const noexcept {
    LiteRtNvidiaWindowedMoeShape s{};
    s.rows = rows_;
    s.experts = experts_;
    s.window = window_;
    s.latent = latent_;
    s.ffw = ffw_;
    s.weight_bits = weight_bits_;
    s.zero_point_offset = zero_point_offset_;
    s.record_stride = record_stride_;
    s.gate_offset = gate_offset_;
    s.down_offset = down_offset_;
    s.gate_scale_offset = gate_scale_offset_;
    s.down_scale_offset = down_scale_offset_;
    s.combine = 0;
    s.logits_type = 0;
    s.activation_type = activation_type_;
    for (int32_t k = 0; k < window_; ++k) {
      s.initial_ids[k] = initial_ids_[k];
    }
    s.resident_scales = (record_format_ == kExpertRecordFormatV2) ? 1 : 0;
    return s;
  }

  void InitFieldCollection() noexcept {
    // Exact order required by §6.7:
    // schema, experts, window, rows, latent, ffw, weight_bits,
    // zero_point_offset, record_stride, record_alignment, gate_offset,
    // down_offset, gate_scale_offset, down_scale_offset, activation_type,
    // external_buffer_id, bank_length, router_bound, initial_ids[K].
    fields_ = {{
        {kFieldSchema, &schema_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExperts, &experts_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldWindow, &window_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldRows, &rows_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldLatent, &latent_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldFfw, &ffw_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldWeightBits, &weight_bits_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldZeroPointOffset, &zero_point_offset_,
         nvinfer1::PluginFieldType::kFLOAT32, 1},
        {kFieldRecordStride, &record_stride_, nvinfer1::PluginFieldType::kINT32,
         1},
        {kFieldRecordAlignment, &record_alignment_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldGateOffset, &gate_offset_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldDownOffset, &down_offset_, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldGateScaleOffset, &gate_scale_offset_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldDownScaleOffset, &down_scale_offset_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldActivationType, &activation_type_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExternalBufferId, &external_buffer_id_,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldBankLength, &bank_length_, nvinfer1::PluginFieldType::kINT64, 1},
        {kFieldRouterBound, &router_bound_, nvinfer1::PluginFieldType::kINT32,
         1},
        {kFieldInitialIds, initial_ids_.data(),
         nvinfer1::PluginFieldType::kINT32, window_},
    }};
    field_collection_ = {kNumFields, fields_.data()};
  }

  int32_t schema_;
  int32_t experts_;
  int32_t window_;
  int32_t rows_;
  int32_t latent_;
  int32_t ffw_;
  int32_t weight_bits_;
  float zero_point_offset_;
  int32_t record_stride_;
  int32_t record_alignment_;
  int32_t gate_offset_;
  int32_t down_offset_;
  int32_t gate_scale_offset_;
  int32_t down_scale_offset_;
  int32_t activation_type_;
  int32_t external_buffer_id_;
  int64_t bank_length_;
  int32_t router_bound_;
  std::vector<int32_t> initial_ids_;

  // Derived from bank_length via InferExpertRecordFormat (not serialized).
  uint32_t record_format_ = kExpertRecordFormatV1;
  bool is_runtime_;
  MoeStreamBinder* binder_;
  EnqueueNvtxRange nvtx_;
  // Not false only with a binder (TraceEnqueueIsOn()).
  bool trace_enqueue_;
  LiteRtNvidiaMoeStreamGroup group_{};
  std::shared_ptr<void> group_owner_;

  std::array<nvinfer1::PluginField, kNumFields> fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

class WindowedMoePluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  explicit WindowedMoePluginCreator(MoeStreamBinder* binder = nullptr) noexcept
      : binder_(binder) {
    fields_ = {{
        {kFieldSchema, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExperts, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldWindow, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldRows, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldLatent, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldFfw, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldWeightBits, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldZeroPointOffset, nullptr, nvinfer1::PluginFieldType::kFLOAT32,
         1},
        {kFieldRecordStride, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldRecordAlignment, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldGateOffset, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldDownOffset, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldGateScaleOffset, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldDownScaleOffset, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldActivationType, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldExternalBufferId, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldBankLength, nullptr, nvinfer1::PluginFieldType::kINT64, 1},
        {kFieldRouterBound, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
        {kFieldInitialIds, nullptr, nvinfer1::PluginFieldType::kINT32, 0},
    }};
    field_collection_ = {WindowedMoePlugin::kNumFields, fields_.data()};
  }

  const char* getPluginName() const noexcept override {
    return kWindowedMoePluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kWindowedMoePluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kWindowedMoePluginNamespace;
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }

  nvinfer1::IPluginV3* createPlugin(const char* name,
                                    const nvinfer1::PluginFieldCollection* fc,
                                    nvinfer1::TensorRTPhase phase) noexcept
      override {
    static_cast<void>(name);
    if (!CheckSchemaFirstField(fc)) return nullptr;

    WindowedMoePluginParams params;
    int32_t ext_buf_i = 0;
    int64_t bank_len_i = 0;
    int32_t router_bound_i = 0;
    if (!ReadInt32Field(fc, kFieldExperts, &params.experts) ||
        !ReadInt32Field(fc, kFieldWindow, &params.window) ||
        !ReadInt32Field(fc, kFieldRows, &params.rows) ||
        !ReadInt32Field(fc, kFieldLatent, &params.latent) ||
        !ReadInt32Field(fc, kFieldFfw, &params.ffw) ||
        !ReadInt32Field(fc, kFieldWeightBits, &params.weight_bits) ||
        !ReadFloat32Field(fc, kFieldZeroPointOffset,
                          &params.zero_point_offset) ||
        !ReadInt32Field(fc, kFieldRecordStride, &params.record_stride) ||
        !ReadInt32Field(fc, kFieldRecordAlignment, &params.record_alignment) ||
        !ReadInt32Field(fc, kFieldGateOffset, &params.gate_offset) ||
        !ReadInt32Field(fc, kFieldDownOffset, &params.down_offset) ||
        !ReadInt32Field(fc, kFieldGateScaleOffset, &params.gate_scale_offset) ||
        !ReadInt32Field(fc, kFieldDownScaleOffset, &params.down_scale_offset) ||
        !ReadInt32Field(fc, kFieldActivationType, &params.activation_type) ||
        !ReadInt32Field(fc, kFieldExternalBufferId, &ext_buf_i) ||
        !ReadInt64Field(fc, kFieldBankLength, &bank_len_i) ||
        !ReadInt32Field(fc, kFieldRouterBound, &router_bound_i)) {
      return nullptr;
    }
    if (bank_len_i <= 0 || (router_bound_i != 0 && router_bound_i != 1)) {
      return nullptr;
    }
    params.external_buffer_id = static_cast<uint32_t>(ext_buf_i);
    params.bank_length = static_cast<uint64_t>(bank_len_i);
    params.router_bound = router_bound_i != 0;
    if (!ReadInt32VectorField(fc, kFieldInitialIds, params.window,
                              &params.initial_ids)) {
      return nullptr;
    }
    uint32_t record_format = kExpertRecordFormatV1;
    if (!ValidateMoeParams(params, &record_format)) return nullptr;

    const bool is_runtime = (phase == nvinfer1::TensorRTPhase::kRUNTIME);
    auto* plugin = new (std::nothrow) WindowedMoePlugin(
        params, record_format, is_runtime, is_runtime ? binder_ : nullptr);
    if (plugin == nullptr) return nullptr;
    // §6.1 Lazy attach: record only pure group metadata during engine
    // deserialization (zero threads, zero allocations, zero I/O); actual
    // session/group attachment happens in attachToContext().
    if (is_runtime && binder_ != nullptr) {
      plugin->RegisterSpec();
    }
    return plugin;
  }

 private:
  MoeStreamBinder* binder_;
  std::array<nvinfer1::PluginField, WindowedMoePlugin::kNumFields> fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

REGISTER_TENSORRT_PLUGIN(WindowedRouterSelectPluginCreator);
REGISTER_TENSORRT_PLUGIN(WindowedMoePluginCreator);

}  // namespace

nvinfer1::IPluginV3* CreateWindowedRouterSelectPlugin(
    const WindowedRouterSelectPluginParams& params) noexcept {
  WindowedRouterSelectPluginParams normalized = params;
  normalized.initial_ids =
      NormalizeInitialIds(params.initial_ids, params.window);
  if (!ValidateRouterParams(normalized)) return nullptr;
  return new (std::nothrow)
      WindowedRouterSelectPlugin(normalized, /*is_runtime=*/false,
                                 /*binder=*/nullptr);
}

nvinfer1::IPluginV3* CreateWindowedMoePlugin(
    const WindowedMoePluginParams& params) noexcept {
  WindowedMoePluginParams normalized = params;
  normalized.initial_ids =
      NormalizeInitialIds(params.initial_ids, params.window);
  uint32_t record_format = kExpertRecordFormatV1;
  if (!ValidateMoeParams(normalized, &record_format)) return nullptr;
  return new (std::nothrow) WindowedMoePlugin(
      normalized, record_format, /*is_runtime=*/false, /*binder=*/nullptr);
}

bool WindowedRouterSelectFreezesWindowForTest(
    nvinfer1::IPluginV3* plugin) noexcept {
  if (plugin == nullptr) return false;
  auto* core = static_cast<nvinfer1::IPluginV3OneCore*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kCORE));
  if (core == nullptr || std::strcmp(core->getPluginName(),
                                     kWindowedRouterSelectPluginName) != 0) {
    return false;
  }
  return static_cast<WindowedRouterSelectPlugin*>(plugin)->freeze_window();
}

std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewWindowedRouterSelectCreator(
    MoeStreamBinder* binder) {
  return std::make_unique<WindowedRouterSelectPluginCreator>(binder);
}

std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewWindowedMoeCreator(
    MoeStreamBinder* binder) {
  return std::make_unique<WindowedMoePluginCreator>(binder);
}

void EnsureWindowedMoePluginsRegistered() noexcept {
  // Referencing the translation unit retains REGISTER_TENSORRT_PLUGIN statics.
}

}  // namespace litert::nvidia
