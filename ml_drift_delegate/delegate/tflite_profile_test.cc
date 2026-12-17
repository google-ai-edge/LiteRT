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

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include <gmock/gmock.h>  // copybara:comment_replace(gmock) #include "testing/base/public/gmock.h"
#include <gtest/gtest.h>  // copybara:comment_replace(gunit) #include "testing/base/public/gunit.h"
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tflite/c/common.h"
#include "tflite/core/api/profiler.h"

namespace ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::FieldsAre;
using ::testing::IsEmpty;

struct RecordedEvent {
  std::string tag;
  tflite::Profiler::EventType type;
  uint64_t metric;
  int64_t metadata1;
  int64_t metadata2;
};

void PrintTo(const RecordedEvent& event, std::ostream* os) {
  *os << "RecordedEvent{tag=\"" << event.tag
      << "\", type=" << static_cast<int>(event.type)
      << ", metric=" << event.metric << ", metadata1=" << event.metadata1
      << ", metadata2=" << event.metadata2 << "}";
}

class RecordingProfiler : public tflite::Profiler {
 public:
  uint32_t BeginEvent(const char*, EventType, int64_t, int64_t) override {
    return 0;
  }
  void EndEvent(uint32_t) override {}
  void AddEvent(const char* tag, EventType event_type, uint64_t metric,
                int64_t event_metadata1, int64_t event_metadata2) override {
    events_.push_back(RecordedEvent{
        .tag = tag != nullptr ? tag : "",
        .type = event_type,
        .metric = metric,
        .metadata1 = event_metadata1,
        .metadata2 = event_metadata2,
    });
  }

  const std::vector<RecordedEvent>& events() const { return events_; }

 private:
  std::vector<RecordedEvent> events_;
};

// Mirrors `tflite::Subgraph::SubgraphAwareProfiler`, which overwrites
// `event_metadata2` with the owning subgraph index on every `AddEvent`.
class SubgraphOverridingProfiler : public tflite::Profiler {
 public:
  SubgraphOverridingProfiler(tflite::Profiler* wrapped, int64_t subgraph_index)
      : wrapped_(wrapped), subgraph_index_(subgraph_index) {}

  uint32_t BeginEvent(const char* tag, EventType event_type,
                      int64_t event_metadata1, int64_t) override {
    return wrapped_->BeginEvent(tag, event_type, event_metadata1,
                                subgraph_index_);
  }
  void EndEvent(uint32_t event_handle) override {
    wrapped_->EndEvent(event_handle);
  }
  void AddEvent(const char* tag, EventType event_type, uint64_t metric,
                int64_t event_metadata1, int64_t) override {
    wrapped_->AddEvent(tag, event_type, metric, event_metadata1,
                       subgraph_index_);
  }

 private:
  tflite::Profiler* wrapped_;
  int64_t subgraph_index_;
};

TEST(TfliteProfileTest, AllocateKernelIdReturnsMonotonicIdsAboveMinimum) {
  const int64_t first_id = AllocateTfLiteProfilerKernelId();
  const int64_t second_id = AllocateTfLiteProfilerKernelId();

  EXPECT_GE(first_id, kMinTfLiteProfilerKernelId);
  EXPECT_GE(first_id, 1000);
  EXPECT_EQ(second_id, first_id + 1);
}

TEST(TfliteProfileTest, IsTfLiteProfilerActiveReflectsContextProfiler) {
  EXPECT_FALSE(IsTfLiteProfilerActive(nullptr));

  TfLiteContext context{};
  EXPECT_FALSE(IsTfLiteProfilerActive(&context));

  RecordingProfiler profiler;
  context.profiler = &profiler;
  EXPECT_TRUE(IsTfLiteProfilerActive(&context));
}

TEST(TfliteProfileTest, AddEventsDefaultsToZeroKernelIdAndOmitsMetadata) {
  RecordingProfiler profiler;
  TfLiteContext context{};
  context.profiler = &profiler;

  ProfilingInfo info;
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "fc1x1_int4",
      .duration = absl::Microseconds(125),
  });
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "add",
      .duration = absl::Microseconds(18),
  });

  AddTfLiteProfilerEvents(&context, &info);

  EXPECT_THAT(profiler.events(),
              ElementsAre(FieldsAre("fc1x1_int4",
                                    tflite::Profiler::EventType::
                                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                                    125, 0, 0),
                          FieldsAre("add",
                                    tflite::Profiler::EventType::
                                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                                    18, 1, 0)));
}

TEST(TfliteProfileTest, AddEventsWithKernelIdTagsInvokeEventsOnly) {
  RecordingProfiler profiler;
  TfLiteContext context{};
  context.profiler = &profiler;

  ProfilingInfo info;
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "fc1x1_int4",
      .duration = absl::Microseconds(125),
      .read_mem_size = 4096,
      .write_mem_size = 512,
      .flops = 1024,
  });

  AddTfLiteProfilerEvents(
      &context, &info, {.kernel_id = 1001, .include_dispatch_metadata = false});

  EXPECT_THAT(
      profiler.events(),
      ElementsAre(FieldsAre(
          "fc1x1_int4",
          tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
          125, 0, 1001)));
}

TEST(TfliteProfileTest, AddEventsWithMetadataEmitsDispatchTelemetry) {
  RecordingProfiler profiler;
  TfLiteContext context{};
  context.profiler = &profiler;

  ProfilingInfo info;
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "rms_normalization",
      .duration = absl::Microseconds(42),
      .read_mem_size = 2048,
      .write_mem_size = 1024,
      .flops = 8192,
      .inshape = {BHWC(1, 1, 1, 1024).ToShape(), BHWC(1, 1, 1, 1024).ToShape()},
      .outshape = {BHWC(1, 1, 1, 1024).ToShape()},
      .work_group_size = int3(64, 1, 1),
  });
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "add",
      .duration = absl::Microseconds(7),
      .read_mem_size = 512,
      .write_mem_size = 256,
      .flops = 128,
      .work_group_size = int3(32, 1, 1),
  });

  AddTfLiteProfilerEvents(
      &context, &info, {.kernel_id = 1002, .include_dispatch_metadata = true});

  EXPECT_THAT(
      profiler.events(),
      ElementsAre(
          FieldsAre("rms_normalization",
                    tflite::Profiler::EventType::
                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                    42, 0, 1002),
          FieldsAre("ml_drift_dispatch_meta|1002|0|2048|1024|8192|64,1,1|"
                    "{bhwc, {1, 1, 1, 1024}}|"
                    "{bhwc, {1, 1, 1, 1024}};{bhwc, {1, 1, 1, 1024}}|"
                    "rms_normalization",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, 0,
                    1002),
          FieldsAre("add",
                    tflite::Profiler::EventType::
                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                    7, 1, 1002),
          FieldsAre("ml_drift_dispatch_meta|1002|1|512|256|128|32,1,1|||add",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, 1,
                    1002)));
}

TEST(TfliteProfileTest, AddEventsClampsNegativeDurationToZero) {
  RecordingProfiler profiler;
  TfLiteContext context{};
  context.profiler = &profiler;

  ProfilingInfo info;
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "clock_skew_op",
      .duration = absl::Microseconds(-5),
  });

  AddTfLiteProfilerEvents(&context, &info, {.kernel_id = 1003});

  EXPECT_THAT(
      profiler.events(),
      ElementsAre(FieldsAre(
          "clock_skew_op",
          tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
          0, 0, 1003)));
}

TEST(TfliteProfileTest, AddEventsNoOpsWhenInputsMissing) {
  RecordingProfiler profiler;
  TfLiteContext context_with_profiler{};
  context_with_profiler.profiler = &profiler;
  TfLiteContext context_without_profiler{};
  ProfilingInfo info;
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{.label = "op"});

  AddTfLiteProfilerEvents(nullptr, &info);
  AddTfLiteProfilerEvents(&context_without_profiler, &info);
  AddTfLiteProfilerEvents(&context_with_profiler, nullptr);

  EXPECT_THAT(profiler.events(), IsEmpty());
}

TEST(TfliteProfileTest, AddGpuMemoryEventFormatsPresentAndMissingCategories) {
  RecordingProfiler profiler;
  TfLiteContext context{};
  context.profiler = &profiler;

  AddTfLiteProfilerGpuMemoryEvent(&context, /*kernel_id=*/1005,
                                  {.intermediate_bytes = 1000,
                                   .constant_bytes = 2000,
                                   .external_bytes = std::nullopt});
  AddTfLiteProfilerGpuMemoryEvent(&context, /*kernel_id=*/1006, {});

  EXPECT_THAT(
      profiler.events(),
      ElementsAre(
          FieldsAre("ml_drift_gpu_mem|1005|1000|2000|-1",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0,
                    -1, 1005),
          FieldsAre("ml_drift_gpu_mem|1006|-1|-1|-1",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0,
                    -1, 1006)));
}

TEST(TfliteProfileTest, SubgraphAwareProfilerPreservesKernelIdInTelemetryTags) {
  RecordingProfiler underlying;
  SubgraphOverridingProfiler subgraph_profiler(&underlying,
                                               /*subgraph_index=*/0);
  TfLiteContext context{};
  context.profiler = &subgraph_profiler;

  ProfilingInfo info;
  info.dispatches.push_back(ProfilingInfo::DispatchInfo{
      .label = "matmul",
      .duration = absl::Microseconds(30),
      .read_mem_size = 1024,
      .write_mem_size = 256,
      .flops = 4096,
      .work_group_size = int3(16, 1, 1),
  });

  AddTfLiteProfilerEvents(
      &context, &info, {.kernel_id = 1010, .include_dispatch_metadata = true});
  AddTfLiteProfilerGpuMemoryEvent(&context, /*kernel_id=*/1010,
                                  {.intermediate_bytes = 512});
  AddTfLiteProfilerEvents(
      &context, &info, {.kernel_id = 1011, .include_dispatch_metadata = true});
  AddTfLiteProfilerGpuMemoryEvent(&context, /*kernel_id=*/1011,
                                  {.intermediate_bytes = 1024});

  EXPECT_THAT(
      underlying.events(),
      ElementsAre(
          FieldsAre("matmul",
                    tflite::Profiler::EventType::
                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                    30, 0, 0),
          FieldsAre("ml_drift_dispatch_meta|1010|0|1024|256|4096|16,1,1|||matmul",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, 0,
                    0),
          FieldsAre("ml_drift_gpu_mem|1010|512|-1|-1",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0,
                    -1, 0),
          FieldsAre("matmul",
                    tflite::Profiler::EventType::
                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                    30, 0, 0),
          FieldsAre("ml_drift_dispatch_meta|1011|0|1024|256|4096|16,1,1|||matmul",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, 0,
                    0),
          FieldsAre("ml_drift_gpu_mem|1011|1024|-1|-1",
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0,
                    -1, 0)));
}

TEST(TfliteProfileTest, AddSingleEventRecordsElapsedTimeAndIgnoresNullInputs) {
  RecordingProfiler profiler;
  TfLiteContext context{};
  context.profiler = &profiler;
  TfLiteContext context_without_profiler{};

  AddTfLiteProfilerEvent(nullptr, "UploadOrBindTensorBuffer", 15);
  AddTfLiteProfilerEvent(&context_without_profiler, "UploadOrBindTensorBuffer",
                         15);
  AddTfLiteProfilerEvent(&context, nullptr, 15);
  AddTfLiteProfilerEvent(&context, "UploadOrBindTensorBuffer", 15);

  EXPECT_THAT(
      profiler.events(),
      ElementsAre(FieldsAre(
          "UploadOrBindTensorBuffer",
          tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
          15, 0, 0)));
}

TEST(TfliteProfileTest, AddGpuMemoryEventNoOpsWithoutProfiler) {
  TfLiteContext context_without_profiler{};

  AddTfLiteProfilerGpuMemoryEvent(nullptr, /*kernel_id=*/1007, {});
  AddTfLiteProfilerGpuMemoryEvent(&context_without_profiler, /*kernel_id=*/1007,
                                  {});
}

}  // namespace
}  // namespace ml_drift
