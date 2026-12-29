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

// TensorRT-RTX IPluginV3 plugins for sliding-window lookahead MoE:
//   - LiteRtNvidiaWindowedRouterSelect (version "1", namespace "")
//   - LiteRtNvidiaWindowedMoe (version "1", namespace "")
//
// Runtime instances are bound to a model-scoped MoeStreamSession via
// runtime-local plugin creators registered on IRuntime::getPluginRegistry().
// No file path, file offset, or bank bytes are ever serialized into engines.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_MOE_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_MOE_PLUGIN_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/windowed_moe.h"
#include "weight_loader/streaming/expert_record_layout.h"

namespace litert::nvidia {

inline constexpr char kWindowedRouterSelectPluginName[] =
    "LiteRtNvidiaWindowedRouterSelect";
inline constexpr char kWindowedMoePluginName[] = "LiteRtNvidiaWindowedMoe";
inline constexpr char kWindowedMoePluginVersion[] = "1";
inline constexpr char kWindowedMoePluginNamespace[] = "";
inline constexpr int32_t kWindowedMoePluginSchemaVersion = 1;

// Implemented by dispatch over MoeStreamSession; pure virtual so that it is
// safe across shared library copies.
class MoeStreamBinder {
 public:
  virtual ~MoeStreamBinder() = default;

  struct GroupSpec {
    uint32_t external_buffer_id = 0;
    // 0 when called by RouterSelect (which looks up an already-attached group).
    uint64_t bank_length = 0;
    int32_t window = 0;
    weight_loader::streaming::ExpertRecordLayout layout;
    // Points to `window` initial expert ids (never null when window > 0).
    const int32_t* initial_ids = nullptr;
  };

  // Records pure group metadata at plugin creation time (zero threads, zero
  // allocations, zero I/O) so RouterSelect::attachToContext() can lazily attach
  // the group even if TensorRT attaches RouterSelect before WindowedMoe.
  virtual void RegisterGroupSpec(const GroupSpec& spec) noexcept {
    static_cast<void>(spec);
  }

  // Fills `group` and returns an owner that keeps it alive; null on failure.
  virtual std::shared_ptr<void> Bind(const GroupSpec& spec,
                                     LiteRtNvidiaMoeStreamGroup* group,
                                     std::string* error) noexcept = 0;

  // The plugins that report their enqueue().
  enum class EnqueueKind { kRouterSelect, kWindowedMoe };

  // Reports one enqueue() of a runtime plugin: the kernel launches of the
  // plugin of group `external_buffer_id` took from `begin_ns` to `end_ns` on
  // the clock of stream traces (MoeStreamMonotonicRawNs()). Called only by
  // plugins that were created while LITERT_NVIDIA_MOE_STREAM_TRACE_PATH was
  // set, on the thread that enqueues. A binder without a trace ignores it.
  virtual void TraceEnqueue(EnqueueKind kind, uint32_t external_buffer_id,
                            uint64_t begin_ns, uint64_t end_ns) noexcept {
    static_cast<void>(kind);
    static_cast<void>(external_buffer_id);
    static_cast<void>(begin_ns);
    static_cast<void>(end_ns);
  }
};

struct WindowedRouterSelectPluginParams {
  int32_t experts = 0;
  int32_t window = 0;
  int32_t rows = 1;
  int32_t combine = 0;      // 0 sqrt_softmax, 1 softmax, 2 sigmoid
  int32_t logits_type = 0;  // 0 fp32, 1 fp16, 2 bf16
  std::vector<int32_t> initial_ids;
  bool bound = false;
  uint32_t external_buffer_id = 0;
  int32_t lookahead_distance = 0;
};

struct WindowedMoePluginParams {
  int32_t experts = 0;
  int32_t window = 0;
  int32_t rows = 1;
  int32_t latent = 0;
  int32_t ffw = 0;
  int32_t weight_bits = 2;
  float zero_point_offset = 1.5f;
  int32_t record_stride = 0;
  int32_t record_alignment = 4096;
  int32_t gate_offset = 0;
  int32_t down_offset = 0;
  int32_t gate_scale_offset = 0;
  int32_t down_scale_offset = 0;
  int32_t activation_type = 0;  // 0 fp32, 1 fp16, 2 bf16
  uint32_t external_buffer_id = 0;
  uint64_t bank_length = 0;
  bool router_bound = false;
  std::vector<int32_t> initial_ids;
};

// Build-phase constructors (unbound; never touch files or sessions).
nvinfer1::IPluginV3* CreateWindowedRouterSelectPlugin(
    const WindowedRouterSelectPluginParams& params) noexcept;
nvinfer1::IPluginV3* CreateWindowedMoePlugin(
    const WindowedMoePluginParams& params) noexcept;

// Runtime-local creators bound to `binder`, registered on
// IRuntime::getPluginRegistry(). The binder outlives the creators, and the
// creators outlive the runtimes they are registered on.
std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewWindowedRouterSelectCreator(
    MoeStreamBinder* binder);
std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewWindowedMoeCreator(
    MoeStreamBinder* binder);

// Ensures the global unbound creators (build + fail-safe runtime) are retained
// and registered with TensorRT's global plugin registry.
void EnsureWindowedMoePluginsRegistered() noexcept;

// Test hook. Whether `plugin` is a router-select plugin that keeps the window
// as it is: LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW was "1" when it was created
// for the runtime phase, or when the plugin it was copied from was (clone(),
// attachToContext()). The control is not a serialized field: a plugin of the
// build phase never has it, and an engine is the same with and without it.
// False for any other plugin.
bool WindowedRouterSelectFreezesWindowForTest(
    nvinfer1::IPluginV3* plugin) noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_MOE_PLUGIN_H_
