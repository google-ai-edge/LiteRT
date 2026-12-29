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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <string>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/lut_moe.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia {
namespace {

constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
using PackedFields = lut_plugin::PackedFields<nvinfer1::PluginField>;

enum class Role { kResident, kPrefetch, kStream };

const char* PluginName(Role role) {
  if (role == Role::kPrefetch) return "LiteRtNvidiaLutMoePrefetch";
  if (role == Role::kStream) return "LiteRtNvidiaLutMoeStream";
  return "LiteRtNvidiaLutMoe";
}

nvinfer1::DataType FloatType(int32_t type) {
  return type == kLiteRtNvidiaLutBf16 ? nvinfer1::DataType::kBF16
                                      : nvinfer1::DataType::kFLOAT;
}

int32_t Rows(const nvinfer1::Dims& dims, int32_t width) {
  if (dims.nbDims < 1 || dims.d[dims.nbDims - 1] != width) return 0;
  int32_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    rows *= dims.d[i];
  }
  return rows;
}

LiteRtNvidiaLutMoeShape Shape(const LutMoeCacheSpec& s, int32_t rows) {
  return {rows, s.top_k, s.experts, s.model_dim, s.hidden_dim, s.activation_fn,
          s.activation_limit};
}

std::array<int64_t, 5> Layout(const LutMoeLayout& l) {
  return {l.expert_stride, l.up_codes, l.up_scales, l.down_codes, l.down_scales};
}

size_t PlanBytes(int32_t experts) { return 2 * experts * sizeof(int32_t); }

// The session serializes each prefetch/stream pair. Only fork in capture if
// dispatch guarantees that both ends are in the same graph. Captures record
// the dependency once; graph replays need no host-side fork bookkeeping.
cudaError_t Fill(const LutMoeCacheBinding& b, cudaStream_t stream) {
  auto* f = b.fork;
  if (!f || !f->fill_stream || !f->plan_ready || !f->fills_done) {
    return moe_cache::LaunchFill(b.cache, stream, b.fill_ctas);
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  auto id = 0ULL;
  cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, &id);
  if (err == cudaSuccess && status != cudaStreamCaptureStatusNone &&
      !b.whole_graph_capture) {
    return moe_cache::LaunchFill(b.cache, stream, b.fill_ctas);
  }
  if (err == cudaSuccess) err = cudaEventRecord(f->plan_ready, stream);
  if (err == cudaSuccess) {
    err = cudaStreamWaitEvent(f->fill_stream, f->plan_ready, 0);
  }
  if (err == cudaSuccess) {
    err = moe_cache::LaunchFill(b.cache, f->fill_stream, b.fill_ctas);
  }
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return moe_cache::LaunchFill(b.cache, stream, b.fill_ctas);
  }
  // Once a fill is in flight, never start a second copy to the same slots.
  err = cudaEventRecord(f->fills_done, f->fill_stream);
  if (err != cudaSuccess) return err;
  f->capturing = status == cudaStreamCaptureStatusActive;
  f->capture_id = f->capturing ? id : 0;
  f->issued = true;
  return cudaSuccess;
}

cudaError_t Join(LutMoeCacheFork* f, cudaStream_t stream) {
  if (!f || !f->issued) return cudaSuccess;
  f->issued = false;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  auto id = 0ULL;
  const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, &id);
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return cudaSuccess;
  }
  // Never join an event from an earlier or abandoned capture. The bounded
  // wait on each miss's READY word is still required, even with a join.
  if (f->capturing ? (status != cudaStreamCaptureStatusActive ||
                      id != f->capture_id)
                   : status != cudaStreamCaptureStatusNone) {
    return cudaSuccess;
  }
  return cudaStreamWaitEvent(stream, f->fills_done, 0);
}

// The token is the plugin's ordering output: one INT32 whose value is
// immaterial. The plan (or the wait) writes it, so it costs no launch.
cudaError_t Prefetch(const LutMoeCacheBinding& b,
                     const LiteRtNvidiaLutMoeShape& shape, const int32_t* ids,
                     int32_t* plan, int32_t* token, cudaStream_t stream) {
  if (b.fork) b.fork->issued = false;
  if (shape.rows > moe_cache::kCacheRows) {
    // The tables of a batch are session storage, not the two-row plan, which
    // the same kernel zeroes (no cudaMemsetAsync: no copy-engine node is
    // captured behind a waiting layer, M17).
    return moe_cache::LaunchBankPlan(b.cache, b.layer, ids, shape.rows,
                                     shape.top_k, stream, token, plan);
  }
  cudaError_t err =
      moe_cache::LaunchPlan(b.cache, b.layer, ids, shape.rows, shape.top_k,
                            plan, stream, token, b.inline_fills);
  // Without inline fills the plan left nothing for a fill kernel: no launch,
  // no fork to a side stream and no event.
  if (err != cudaSuccess || !b.inline_fills) return err;
  return Fill(b, stream);
}

cudaError_t Stream(const LutMoeCacheBinding& b,
                   const LiteRtNvidiaLutMoeShape& shape,
                   const lut_plugin::Resident& p, const void* const* inputs,
                   void* output, int32_t* token, void* workspace,
                   cudaStream_t stream) {
  const auto& v = b.cache;
  const auto* ids = static_cast<const int32_t*>(inputs[1]);
  const auto* weights = static_cast<const float*>(inputs[2]);
  LiteRtNvidiaLutMoeSlotArena arena{};
  // Pass addresses of the graph-stable words. Only the kernels load them.
  arena.base = v.control->base;
  arena.slots = v.control->slots;
  arena.slot_stride = v.slot_stride;
  arena.up_codes = b.layout.up_codes;
  arena.up_scales = b.layout.up_scales;
  arena.down_codes = b.layout.down_codes;
  arena.down_scales = b.layout.down_scales;
  arena.up_tensor_scale = b.up_tensor_scale;
  arena.down_tensor_scale = b.down_tensor_scale;
  arena.code_bits = p.code_bits;
  arena.block = p.spec.block;

  auto pass = [&](const int32_t* slots) {
    return LiteRtNvidiaLaunchLutMoePass(
        &shape, &arena, &p.tables, inputs[0], p.spec.activation_type, ids,
        weights, slots, workspace, stream);
  };
  int32_t* tables;
  int32_t count;
  if (shape.rows > moe_cache::kCacheRows) {
    // Table 0: the experts of the batch that the pool already holds. Their
    // pass needs no wait, and overlaps the transfer of wave 0.
    tables = v.wave_tables;
    const int32_t waves = moe_cache::Waves(v.experts, v.bank_width);
    count = 1 + waves;
    cudaError_t err = pass(tables);
    if (err != cudaSuccess) return err;
    for (int32_t wave = 0; wave < waves; ++wave) {
      int32_t* slots = tables + (1 + wave) * v.experts;
      // The first wait of the layer also writes the token.
      err = moe_cache::LaunchWait(v, b.layer, slots, stream,
                                  wave == 0 ? token : nullptr);
      if (err != cudaSuccess) return err;
      // The next wave takes the slots that this one does not use, and those
      // of the wave before, whose pass is done: it arrives during this pass.
      if (wave + 1 < waves) {
        err = moe_cache::LaunchBankPost(v, b.layer, wave + 1, stream);
        if (err != cudaSuccess) return err;
      }
      err = pass(slots);
      if (err != cudaSuccess) return err;
    }
  } else {
    // The wait masks a miss that did not arrive, and a merge moves slots.
    // Neither may overwrite the plan, which is TensorRT's input (also read by
    // a possible prefetch anchor): the wait writes the tables of the miss
    // pass and the combine into the workspace, in the same launch. The hit
    // pass needs no copy. It reads the plan's hits, which no wait changes.
    const auto* plan = static_cast<const int32_t*>(inputs[3]);
    tables = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) +
                                        LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
    count = 2;
    cudaError_t err = cudaSuccess;
    if (b.two_pass) {
      err = pass(plan);
      if (err != cudaSuccess) return err;
    }
    if (b.inline_fills) {
      err = Join(b.fork, stream);
      if (err != cudaSuccess) return err;
    }
    err = moe_cache::LaunchWaitPlan(v, b.layer, plan, tables,
                                    /*merge=*/!b.two_pass, stream, token);
    if (err != cudaSuccess) return err;
    err = pass(b.two_pass ? tables + v.experts : tables);
    if (err != cudaSuccess) return err;
  }
  return LiteRtNvidiaLaunchLutMoeCombine(&shape, ids, tables, count, workspace,
                                        output, p.spec.output_type, stream);
}

class LutMoePlugin final : public nvinfer1::IPluginV3,
                           public nvinfer1::IPluginV3OneCore,
                           public nvinfer1::IPluginV3OneBuild,
                           public nvinfer1::IPluginV3OneRuntime {
 public:
  LutMoePlugin(Role role, const lut_plugin::Resident& params,
               nvinfer1::TensorRTPhase phase, LutMoeCacheBinder* binder) noexcept
      : role_(role),
        params_(params),
        phase_(phase),
        binder_(phase == nvinfer1::TensorRTPhase::kRUNTIME ? binder : nullptr),
        fields_(role == Role::kResident ? PackedFields(params_)
                                        : PackedFields(params_.spec)),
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

  LutMoePlugin* clone() noexcept override {
    auto* plugin =
        new (std::nothrow) LutMoePlugin(role_, params_, phase_, binder_);
    if (plugin != nullptr) {
      plugin->owner_ = owner_;
      plugin->binding_ = binding_;
    }
    return plugin;
  }

  const char* getPluginName() const noexcept override { return PluginName(role_); }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override {
    return role_ == Role::kResident ? 1 : 2;
  }

  int32_t NumInputs() const {
    if (role_ == Role::kPrefetch) return 2;
    return role_ == Role::kResident ? 5 : 4;
  }

  nvinfer1::DataType InputType(int32_t i) const {
    if (role_ == Role::kPrefetch) return nvinfer1::DataType::kINT32;
    switch (i) {
      case 0: return FloatType(params_.spec.activation_type);
      case 1: return nvinfer1::DataType::kINT32;
      case 3:
        if (role_ == Role::kStream) return nvinfer1::DataType::kINT32;
        return params_.holder_granule != 0 ? nvinfer1::DataType::kINT64
                                           : nvinfer1::DataType::kINT8;
      default: return nvinfer1::DataType::kFLOAT;
    }
  }

  nvinfer1::DataType OutputType(int32_t i) const {
    return role_ == Role::kPrefetch || i == 1
               ? nvinfer1::DataType::kINT32
               : FloatType(params_.spec.output_type);
  }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != NumInputs() || num_outputs != getNbOutputs()) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    for (int32_t i = 0; i < num_outputs; ++i) output_types[i] = OutputType(i);
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() ||
        num_outputs != getNbOutputs() || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const auto type = position < num_inputs ? InputType(position)
                                            : OutputType(position - num_inputs);
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
                          const nvinfer1::DimsExprs*, int32_t num_shape_inputs,
                          nvinfer1::DimsExprs* outputs, int32_t num_outputs,
                          nvinfer1::IExprBuilder& expr_builder) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != getNbOutputs()) {
      return 1;
    }
    if (role_ == Role::kPrefetch) {
      outputs[0].nbDims = 2;
      outputs[0].d[0] = expr_builder.constant(2);
      outputs[0].d[1] = expr_builder.constant(params_.spec.experts);
      if (!outputs[0].d[0] || !outputs[0].d[1]) return 1;
    } else {
      outputs[0] = inputs[0];
    }
    if (role_ != Role::kResident) {
      outputs[1].nbDims = 1;
      outputs[1].d[0] = expr_builder.constant(1);
      if (!outputs[1].d[0]) return 1;
    }
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr && num_inputs == NumInputs() &&
                   num_outputs == getNbOutputs()
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr && num_inputs == NumInputs() &&
                   num_outputs == getNbOutputs() && InputRows(inputs) > 0
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    if (!inputs || num_inputs != NumInputs() || role_ == Role::kPrefetch) {
      return 0;
    }
    const auto& s = params_.spec;
    const auto& dims = inputs[0].max.nbDims > 0 ? inputs[0].max
                                                : inputs[0].desc.dims;
    auto shape = Shape(s, Rows(dims, s.model_dim));
    if (shape.rows <= 0 || shape.rows > INT32_MAX / s.top_k) return 0;
    return LiteRtNvidiaLutMoeWorkspaceBytes(&shape) +
           (role_ == Role::kStream ? PlanBytes(s.experts) : 0);
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc*,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    if (!input_desc || !inputs || !outputs || !outputs[0]) return 1;
    const auto& s = params_.spec;
    const int32_t rows = InputRows(input_desc);
    if (rows <= 0 || rows > INT32_MAX / s.top_k) return 1;
    const auto shape = Shape(s, rows);
    // The resident plugin has one output.
    int32_t* token = role_ == Role::kResident
                         ? nullptr
                         : static_cast<int32_t*>(outputs[1]);
    cudaError_t err;
    if (role_ == Role::kResident) {
      err = Resident(shape, input_desc, inputs, outputs[0], workspace, stream);
    } else if (phase_ == nvinfer1::TensorRTPhase::kBUILD) {
      // TensorRT may profile a build-time plugin before a session exists.
      const size_t bytes = role_ == Role::kPrefetch
                               ? PlanBytes(s.experts)
                               : static_cast<size_t>(rows) * s.model_dim *
                                     (s.output_type == kLiteRtNvidiaLutBf16
                                          ? sizeof(uint16_t)
                                          : sizeof(float));
      err = moe_cache::LaunchZeroBytes(outputs[0], bytes, stream);
      if (err == cudaSuccess && token) {
        // Zero with a kernel rather than cudaMemsetAsync (M17).
        err = moe_cache::LaunchZeroBytes(token, sizeof(int32_t), stream);
      }
    } else if (!binding_ || !ValidBinding()) {
      // Dispatch must provision the cache before the first runtime enqueue.
      std::fprintf(stderr, "[%s] %s for external buffer %u\n", getPluginName(),
                   binding_ ? "invalid or uninitialized cache" : "missing binding",
                   s.external_buffer_id);
      return 1;
    } else if (role_ == Role::kPrefetch) {
      // The token's value is immaterial; the dependency orders the next
      // prefetch. The plan writes it here, and the wait in Stream().
      err = Prefetch(*binding_, shape, static_cast<const int32_t*>(inputs[0]),
                     static_cast<int32_t*>(outputs[0]), token, stream);
    } else {
      if (!workspace || !inputs[3]) return 1;
      err = Stream(*binding_, shape, params_, inputs, outputs[0], token,
                   workspace, stream);
    }
    if (err != cudaSuccess) {
      std::fprintf(stderr, "[%s] CUDA launch failed: %s\n", getPluginName(),
                   cudaGetErrorString(err));
      return 1;
    }
    return 0;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext*) noexcept override {
    std::unique_ptr<LutMoePlugin> plugin(clone());
    if (plugin && binder_) {
      std::string error;
      plugin->owner_ = binder_->Bind(params_.spec, &plugin->binding_, &error);
      if (!plugin->owner_ || !plugin->binding_) {
        std::fprintf(stderr, "[%s] cache binding failed: %s\n", getPluginName(),
                     error.c_str());
        return nullptr;
      }
    }
    return plugin.release();
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

 private:
  int32_t InputRows(const nvinfer1::PluginTensorDesc* inputs) const {
    const auto& s = params_.spec;
    if (role_ == Role::kPrefetch) {
      if (inputs[1].dims.nbDims != 1 || inputs[1].dims.d[0] != 1) return 0;
      return Rows(inputs[0].dims, s.top_k);
    }
    const int32_t rows = Rows(inputs[0].dims, s.model_dim);
    if (Rows(inputs[1].dims, s.top_k) != rows ||
        Rows(inputs[2].dims, s.top_k) != rows) {
      return 0;
    }
    const auto& pair = inputs[role_ == Role::kResident ? 4 : 3].dims;
    if (role_ == Role::kResident && pair.nbDims == 1 &&
        pair.d[0] == 2 * s.experts) {
      return rows;
    }
    if (pair.nbDims != 2 || pair.d[0] != 2 || pair.d[1] != s.experts) return 0;
    return rows;
  }

  // The binding is stable at attach, but the cache view is only populated at
  // the first invocation. Never read the region words from the host here.
  bool ValidBinding() const {
    const auto& v = binding_->cache;
    return binding_->layer >= 0 && binding_->layer < v.layers && v.control &&
           v.experts == params_.spec.experts && v.bank_width > 0 &&
           v.bank_width <= v.experts && v.wave_tables &&
           v.slot_stride == static_cast<uint64_t>(binding_->layout.expert_stride) &&
           lut_plugin::ValidLayout(params_.spec, params_.code_bits,
                                   Layout(binding_->layout));
  }

  cudaError_t Resident(const LiteRtNvidiaLutMoeShape& shape,
                       const nvinfer1::PluginTensorDesc* desc,
                       const void* const* inputs, void* output,
                       void* workspace, cudaStream_t stream) const {
    const uint8_t* arena = Arena(desc[3].dims, inputs[3]);
    if (!arena || !inputs[4]) return cudaErrorInvalidValue;
    const auto& l = params_.layout;
    LiteRtNvidiaLutMoeWeights w{};
    w.up_codes = arena + l[1];
    w.up_scales = arena + l[2];
    w.down_codes = arena + l[3];
    w.down_scales = arena + l[4];
    w.expert_stride = static_cast<uint64_t>(l[0]);
    w.up_tensor_scale = static_cast<const float*>(inputs[4]);
    w.down_tensor_scale = w.up_tensor_scale + shape.experts;
    w.code_bits = params_.code_bits;
    w.block = params_.spec.block;
    return LiteRtNvidiaLaunchLutMoe(
        &shape, &w, &params_.tables, inputs[0], params_.spec.activation_type,
        static_cast<const int32_t*>(inputs[1]),
        static_cast<const float*>(inputs[2]), output, params_.spec.output_type,
        workspace, stream);
  }

  const uint8_t* Arena(const nvinfer1::Dims& dims,
                       const void* input) const noexcept {
    if (dims.nbDims != 1 || dims.d[0] <= 0 || input == nullptr) return nullptr;
    const uint64_t bytes = params_.layout[0] * params_.spec.experts;
    if (params_.holder_granule == 0) {
      return static_cast<uint64_t>(dims.d[0]) >= bytes
                 ? static_cast<const uint8_t*>(input)
                 : nullptr;
    }
    const uint64_t granule = static_cast<uint64_t>(params_.holder_granule);
    const uint64_t holder_bytes =
        static_cast<uint64_t>(dims.d[0]) * sizeof(int64_t);
    if (holder_bytes < granule ||
        static_cast<uint64_t>(params_.weight_offset) + bytes >
            holder_bytes - granule) {
      return nullptr;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
    return reinterpret_cast<const uint8_t*>(segment) + params_.weight_offset;
  }

  Role role_;
  lut_plugin::Resident params_;
  nvinfer1::TensorRTPhase phase_;
  LutMoeCacheBinder* binder_;
  std::shared_ptr<void> owner_;
  const LutMoeCacheBinding* binding_ = nullptr;
  PackedFields fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

nvinfer1::IPluginV3* NewPlugin(Role role, lut_plugin::Resident p,
                              nvinfer1::TensorRTPhase phase,
                              LutMoeCacheBinder* binder) {
  if (role == Role::kResident) {
    if (!lut_plugin::Valid(p)) return nullptr;
  } else {
    if (!lut_plugin::Valid(p.spec)) return nullptr;
    p.code_bits = lut_plugin::CodeBits(p.spec.code_format, p.spec.scale_format,
                                       p.spec.block);
    p.tables = lut::MakeLutTables(
        static_cast<lut::LutCodeFormat>(p.spec.code_format),
        static_cast<lut::LutScaleFormat>(p.spec.scale_format));
  }
  const auto shape = Shape(p.spec, 1);
  if (!LiteRtNvidiaLutMoeSupports(&shape, p.code_bits, p.spec.block)) {
    return nullptr;
  }
  return new (std::nothrow) LutMoePlugin(role, p, phase, binder);
}

class LutMoePluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  explicit LutMoePluginCreator(Role role = Role::kResident,
                               LutMoeCacheBinder* binder = nullptr) noexcept
      : role_(role),
        binder_(binder),
        fields_(role == Role::kResident
                    ? PackedFields::Names<lut_plugin::Resident>()
                    : PackedFields::Names<LutMoeCacheSpec>()),
        field_collection_{fields_.count, fields_.fields.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char*, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    if (fields == nullptr) return nullptr;
    lut_plugin::Resident p;
    const bool ok = role_ == Role::kResident
                        ? lut_plugin::Unpack(fields->fields, fields->nbFields, &p)
                        : lut_plugin::Unpack(fields->fields, fields->nbFields,
                                             &p.spec);
    if (!ok) return nullptr;
    return NewPlugin(role_, p, phase, binder_);
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override { return PluginName(role_); }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  Role role_;
  LutMoeCacheBinder* binder_;
  PackedFields fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateLutMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t code_bits, int32_t block, int32_t activation_fn,
    int32_t activation_type, int32_t output_type, const LutMoeLayout& layout,
    const LiteRtNvidiaLutTables& tables, int64_t weight_offset,
    int64_t holder_granule, float activation_limit) noexcept {
  lut_plugin::Resident p;
  p.spec.experts = experts;
  p.spec.top_k = top_k;
  p.spec.model_dim = model_dim;
  p.spec.hidden_dim = hidden_dim;
  p.spec.block = block;
  p.spec.activation_fn = activation_fn;
  p.spec.activation_type = activation_type;
  p.spec.output_type = output_type;
  p.spec.activation_limit = activation_limit;
  p.code_bits = code_bits;
  p.weight_offset = weight_offset;
  p.holder_granule = holder_granule;
  p.layout = Layout(layout);
  p.tables = tables;
  return NewPlugin(Role::kResident, p, nvinfer1::TensorRTPhase::kBUILD, nullptr);
}

nvinfer1::IPluginV3* CreateLutMoePrefetchPlugin(
    const LutMoeCacheSpec& spec) noexcept {
  lut_plugin::Resident p;
  p.spec = spec;
  return NewPlugin(Role::kPrefetch, p, nvinfer1::TensorRTPhase::kBUILD, nullptr);
}

nvinfer1::IPluginV3* CreateLutMoeStreamPlugin(
    const LutMoeCacheSpec& spec) noexcept {
  lut_plugin::Resident p;
  p.spec = spec;
  return NewPlugin(Role::kStream, p, nvinfer1::TensorRTPhase::kBUILD, nullptr);
}

std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewLutMoePrefetchCreator(
    LutMoeCacheBinder* binder) {
  return std::make_unique<LutMoePluginCreator>(Role::kPrefetch, binder);
}

std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewLutMoeStreamCreator(
    LutMoeCacheBinder* binder) {
  return std::make_unique<LutMoePluginCreator>(Role::kStream, binder);
}

void EnsureLutMoePluginRegistered() noexcept {}

// The streamed creators are specific to a runtime and its cache session.
REGISTER_TENSORRT_PLUGIN(LutMoePluginCreator);

}  // namespace litert::nvidia
