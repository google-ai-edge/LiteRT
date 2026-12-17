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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_TFLITE_PROFILE_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_TFLITE_PROFILE_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "tflite/c/common.h"

namespace ml_drift {

// Lowest kernel ID returned by `AllocateTfLiteProfilerKernelId()`. Offset above
// low TFLite subgraph indices (0, 1, 2, ...) so ML Drift GPU events do not
// collide with CPU delegate events in hybrid CPU/GPU runs.
inline constexpr int64_t kMinTfLiteProfilerKernelId = 1000;

// Prefix for per-dispatch static telemetry tags emitted via
// `TELEMETRY_DELEGATE_EVENT`:
//   "<prefix>|<kernel_id>|<node_index>|<read_bytes>|<write_bytes>|<flops>|"
//   "<wg_x>,<wg_y>,<wg_z>|<out_shapes>|<in_shapes>|<label>"
// Multiple shapes within `<out_shapes>` / `<in_shapes>` are joined with ';'.
// `<kernel_id>` is encoded in the tag because TFLite's `SubgraphAwareProfiler`
// replaces `event_metadata2` with the subgraph index.
inline constexpr absl::string_view kDispatchMetadataEventPrefix =
    "ml_drift_dispatch_meta";

// Prefix for per-kernel GPU memory allocation tags emitted via
// `TELEMETRY_DELEGATE_EVENT` (`-1` marks an unavailable category):
//   "<prefix>|<kernel_id>|<intermediate_bytes>|<constant_bytes>|"
//   "<external_bytes>"
inline constexpr absl::string_view kGpuMemoryEventPrefix = "ml_drift_gpu_mem";

// Options controlling how ML Drift profiling events are recorded in the TFLite
// profiler.
struct TfLiteProfilerEventOptions {
  // Process-unique identifier for a delegate kernel instance. Encoded in
  // `TELEMETRY_DELEGATE_EVENT` tag payloads (surviving `SubgraphAwareProfiler`,
  // which overwrites `event_metadata2` with `subgraph_index`) and also passed
  // as `event_metadata2` for direct profilers.
  int64_t kernel_id = 0;

  // When true, emits one `TELEMETRY_DELEGATE_EVENT` per dispatch carrying
  // static memory traffic, FLOPs, work-group size, and tensor shapes.
  bool include_dispatch_metadata = false;
};

// GPU tensor memory allocation totals for a single delegate kernel instance.
// `std::nullopt` indicates the backend could not report that category.
struct GpuMemoryUsage {
  std::optional<size_t> intermediate_bytes;
  std::optional<size_t> constant_bytes;
  std::optional<size_t> external_bytes;
};

// Returns a process-unique kernel ID >= `kMinTfLiteProfilerKernelId` for
// tagging ML Drift delegate profiler events. Thread-safe.
int64_t AllocateTfLiteProfilerKernelId();

// Returns true if a TFLite profiler is attached to `context`.
bool IsTfLiteProfilerActive(TfLiteContext* context);

// Returns the TFLite profiler attached to `context`, or nullptr if none.
void* GetTfLiteProfiler(TfLiteContext* context);

// Records per-dispatch profiling events from `profiling_info` into `context`'s
// TFLite profiler. Existing 2-argument callers keep `kernel_id = 0` and omit
// static dispatch metadata.
void AddTfLiteProfilerEvents(TfLiteContext* context,
                             const ProfilingInfo* profiling_info,
                             TfLiteProfilerEventOptions options = {});

// Records GPU tensor memory allocation totals for `kernel_id` as a non-op
// `TELEMETRY_DELEGATE_EVENT` entry (`event_metadata1 = -1`).
void AddTfLiteProfilerGpuMemoryEvent(TfLiteContext* context, int64_t kernel_id,
                                     const GpuMemoryUsage& memory_usage);

// Records a single TFLite profiler invoke event with `label` and elapsed time
// in microseconds.
void AddTfLiteProfilerEvent(TfLiteContext* context, const char* label,
                            uint64_t elapsed_time_us);

}  // namespace ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_TFLITE_PROFILE_H_
