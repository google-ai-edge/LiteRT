/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/ml_drift_profile.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "tensor/models/common/decoder_forward_pass.h"

namespace litert::tensor::models::common::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

DecoderLayout MakeHybridLayout() {
  DecoderLayout layout;
  layout.layers = {
      LayerStateSpec{.kind = LayerStateKind::kKvCache},
      LayerStateSpec{.kind = LayerStateKind::kKvCache},
      LayerStateSpec{.kind = LayerStateKind::kConv},
      LayerStateSpec{.kind = LayerStateKind::kConvRecurrent},
      LayerStateSpec{.kind = LayerStateKind::kNone},
  };
  return layout;
}

TEST(MlDriftProfileTest, ParsesProfileMode) {
  EXPECT_EQ(ParseProfileMode(nullptr), ProfileMode::kOff);
  EXPECT_EQ(ParseProfileMode(""), ProfileMode::kOff);
  EXPECT_EQ(ParseProfileMode("0"), ProfileMode::kOff);
  EXPECT_EQ(ParseProfileMode("3"), ProfileMode::kOff);
  EXPECT_EQ(ParseProfileMode("1"), ProfileMode::kDetailed);
  EXPECT_EQ(ParseProfileMode("2"), ProfileMode::kCompact);
}

TEST(MlDriftProfileTest, CollectsMutableStatesForUncachedPrefill) {
  const DecoderLayout layout = MakeHybridLayout();
  const MutableProfileStates targets =
      CollectMutableProfileStates(layout, /*cache_len=*/0,
                                  {true, true, false, false, false});
  EXPECT_THAT(targets.kv_layers, IsEmpty());
  EXPECT_THAT(targets.conv_layers, ElementsAre(2, 3));
  EXPECT_THAT(targets.recurrent_layers, ElementsAre(3));
}

TEST(MlDriftProfileTest, CollectsMutableStatesForCachedPass) {
  const DecoderLayout layout = MakeHybridLayout();
  const MutableProfileStates targets = CollectMutableProfileStates(
      layout, /*cache_len=*/512, {true, false, false, false, false});
  // Layer 0 has in-graph KV writes; layer 1 is read-only during Profile().
  EXPECT_THAT(targets.kv_layers, ElementsAre(0));
  // With cache_len > 0, conv_state output is scratch across all three backends
  // (even when seq_len == 1), while recurrent_state still aliases in-place.
  EXPECT_THAT(targets.conv_layers, IsEmpty());
  EXPECT_THAT(targets.recurrent_layers, ElementsAre(3));
}

TEST(MlDriftProfileTest, SkipsProfilingWhenSnapshotFails) {
  bool profiled = false;
  bool restored = false;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, _, HasSubstr("LRT_PROF_SKIPPED")));
  log.StartCapturingLogs();

  EXPECT_THAT(
      RunProfileWithStateRestore(
          ProfileMode::kCompact, "ML Drift", /*seq_len=*/1, /*cache_len=*/512,
          []() { return absl::ResourceExhaustedError("oom"); },
          [&]() {
            restored = true;
            return absl::OkStatus();
          },
          [&]() -> absl::StatusOr<ml_drift::ProfilingInfo> {
            profiled = true;
            return ml_drift::ProfilingInfo{};
          }),
      IsOk());
  EXPECT_FALSE(profiled);
  EXPECT_FALSE(restored);
}

TEST(MlDriftProfileTest, RestoresStateEvenWhenProfileFails) {
  std::vector<std::string> events;
  EXPECT_THAT(
      RunProfileWithStateRestore(
          ProfileMode::kCompact, "ML Drift", /*seq_len=*/1, /*cache_len=*/512,
          [&]() {
            events.push_back("snapshot");
            return absl::OkStatus();
          },
          [&]() {
            events.push_back("restore");
            return absl::OkStatus();
          },
          [&]() -> absl::StatusOr<ml_drift::ProfilingInfo> {
            events.push_back("profile");
            return absl::InternalError("profiler error");
          }),
      IsOk());
  EXPECT_THAT(events, ElementsAre("snapshot", "profile", "restore"));
}

TEST(MlDriftProfileTest, PropagatesRestoreFailure) {
  EXPECT_THAT(RunProfileWithStateRestore(
                  ProfileMode::kCompact, "ML Drift", /*seq_len=*/1,
                  /*cache_len=*/512, []() { return absl::OkStatus(); },
                  []() { return absl::InternalError("restore failed"); },
                  []() -> absl::StatusOr<ml_drift::ProfilingInfo> {
                    return ml_drift::ProfilingInfo{};
                  }),
              StatusIs(absl::StatusCode::kInternal, "restore failed"));
}

TEST(MlDriftProfileTest, LogsProfileFailureWhenRestoreAlsoFails) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, _, HasSubstr("profiler error")));
  log.StartCapturingLogs();
  EXPECT_THAT(RunProfileWithStateRestore(
                  ProfileMode::kCompact, "ML Drift", /*seq_len=*/1,
                  /*cache_len=*/512, []() { return absl::OkStatus(); },
                  []() { return absl::InternalError("restore failed"); },
                  []() -> absl::StatusOr<ml_drift::ProfilingInfo> {
                    return absl::InternalError("profiler error");
                  }),
              StatusIs(absl::StatusCode::kInternal, "restore failed"));
}

TEST(MlDriftProfileTest, NoOpWhenModeIsOff) {
  bool called = false;
  EXPECT_THAT(
      RunProfileWithStateRestore(
          ProfileMode::kOff, "ML Drift", /*seq_len=*/1, /*cache_len=*/512,
          [&]() {
            called = true;
            return absl::OkStatus();
          },
          [&]() {
            called = true;
            return absl::OkStatus();
          },
          [&]() -> absl::StatusOr<ml_drift::ProfilingInfo> {
            called = true;
            return ml_drift::ProfilingInfo{};
          }),
      IsOk());
  EXPECT_FALSE(called);
}

}  // namespace
}  // namespace litert::tensor::models::common::internal
