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

#include "ml_drift_delegate/delegate/tflite_profile.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "tflite/c/common.h"
#include "tflite/core/api/profiler.h"

namespace ml_drift {
namespace {

constexpr size_t kInitialMetadataTagCapacity = 256;
constexpr size_t kInitialMemoryTagCapacity = 64;

void AppendShapes(absl::Span<const Shape> shapes, std::string& out) {
  for (size_t i = 0; i < shapes.size(); ++i) {
    if (i > 0) {
      out.push_back(';');
    }
    absl::StrAppend(&out, ToString(shapes[i]));
  }
}

void FormatDispatchMetadataTag(int64_t kernel_id, int64_t node_index,
                               const ProfilingInfo::DispatchInfo& dispatch,
                               std::string& out) {
  out.clear();
  absl::StrAppend(&out, kDispatchMetadataEventPrefix, "|", kernel_id, "|",
                  node_index, "|", dispatch.read_mem_size, "|",
                  dispatch.write_mem_size, "|", dispatch.flops, "|",
                  dispatch.work_group_size.x, ",", dispatch.work_group_size.y,
                  ",", dispatch.work_group_size.z, "|");
  AppendShapes(dispatch.outshape, out);
  out.push_back('|');
  AppendShapes(dispatch.inshape, out);
  absl::StrAppend(&out, "|", dispatch.label);
}

void AppendOptionalBytes(std::optional<size_t> bytes, std::string& out) {
  if (bytes.has_value()) {
    absl::StrAppend(&out, *bytes);
  } else {
    absl::StrAppend(&out, "-1");
  }
}

}  // namespace

int64_t AllocateTfLiteProfilerKernelId() {
  static std::atomic<int64_t> next_kernel_id{kMinTfLiteProfilerKernelId};
  return next_kernel_id.fetch_add(1, std::memory_order_relaxed);
}

bool IsTfLiteProfilerActive(TfLiteContext* context) {
  return GetTfLiteProfiler(context) != nullptr;
}

void* GetTfLiteProfiler(TfLiteContext* context) {
  return context != nullptr ? context->profiler : nullptr;
}

void AddTfLiteProfilerEvents(TfLiteContext* context,
                             const ProfilingInfo* profiling_info,
                             TfLiteProfilerEventOptions options) {
  auto* profile = static_cast<tflite::Profiler*>(GetTfLiteProfiler(context));
  if (profile == nullptr || profiling_info == nullptr) {
    return;
  }

  std::string metadata_tag;
  if (options.include_dispatch_metadata) {
    metadata_tag.reserve(kInitialMetadataTagCapacity);
  }

  int64_t node_index = 0;
  for (const ProfilingInfo::DispatchInfo& dispatch :
       profiling_info->dispatches) {
    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::max<int64_t>(0, absl::ToInt64Microseconds(dispatch.duration)));
    profile->AddEvent(
        dispatch.label.c_str(),
        tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
        elapsed_us, node_index, options.kernel_id);
    if (options.include_dispatch_metadata) {
      FormatDispatchMetadataTag(options.kernel_id, node_index, dispatch,
                                metadata_tag);
      profile->AddEvent(metadata_tag.c_str(),
                        tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT,
                        /*metric=*/0, node_index, options.kernel_id);
    }
    ++node_index;
  }
}

void AddTfLiteProfilerGpuMemoryEvent(TfLiteContext* context, int64_t kernel_id,
                                     const GpuMemoryUsage& memory_usage) {
  auto* profile = static_cast<tflite::Profiler*>(GetTfLiteProfiler(context));
  if (profile == nullptr) {
    return;
  }
  std::string tag;
  tag.reserve(kInitialMemoryTagCapacity);
  absl::StrAppend(&tag, kGpuMemoryEventPrefix, "|", kernel_id, "|");
  AppendOptionalBytes(memory_usage.intermediate_bytes, tag);
  tag.push_back('|');
  AppendOptionalBytes(memory_usage.constant_bytes, tag);
  tag.push_back('|');
  AppendOptionalBytes(memory_usage.external_bytes, tag);
  profile->AddEvent(tag.c_str(),
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT,
                    /*metric=*/0, /*event_metadata1=*/-1, kernel_id);
}

void AddTfLiteProfilerEvent(TfLiteContext* context, const char* label,
                            uint64_t elapsed_time_us) {
  auto* profile = static_cast<tflite::Profiler*>(GetTfLiteProfiler(context));
  if (profile == nullptr || label == nullptr) {
    return;
  }
  profile->AddEvent(
      label,
      tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
      elapsed_time_us, 0);
}

}  // namespace ml_drift
