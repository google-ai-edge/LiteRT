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

#include "litert/vendors/nvidia/dispatch/capture_fallback.h"

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(CaptureFallbackTest, FailsWhenWholeGraphCaptureOrFallbackDisabled) {
  // Even with strong capture evidence and at the capture point, fallback is
  // skipped when whole-graph capture is off or the switch disables fallback.
  CaptureFailureFacts base;
  base.whole_graph_capture = false;
  base.fallback_enabled = true;
  base.stream_capture_status = kStreamCaptureStatusInvalidated;
  base.last_cuda_error = 901;
  base.completed_enqueues = 1;
  base.updates_state_in_place = false;
  EXPECT_EQ(DecideCaptureFailure(base), CaptureFailureAction::kFail);

  base.whole_graph_capture = true;
  base.fallback_enabled = false;
  EXPECT_EQ(DecideCaptureFailure(base), CaptureFailureAction::kFail);

  base.whole_graph_capture = false;
  base.fallback_enabled = false;
  EXPECT_EQ(DecideCaptureFailure(base), CaptureFailureAction::kFail);
}

TEST(CaptureFallbackTest, DisablesCaptureWhenStreamIsCapturing) {
  for (const int status :
       {kStreamCaptureStatusActive, kStreamCaptureStatusInvalidated}) {
    EXPECT_TRUE(IsStreamCapturing(status)) << status;
    for (const uint64_t enqueues : {uint64_t{0}, uint64_t{1}, uint64_t{5}}) {
      for (const bool in_place : {false, true}) {
        CaptureFailureFacts facts;
        facts.whole_graph_capture = true;
        facts.fallback_enabled = true;
        facts.stream_capture_status = status;
        facts.last_cuda_error = 0;
        facts.completed_enqueues = enqueues;
        facts.updates_state_in_place = in_place;
        EXPECT_EQ(DecideCaptureFailure(facts),
                  CaptureFailureAction::kDisableCapture)
            << "status=" << status << " enqueues=" << enqueues
            << " in_place=" << in_place;
      }
    }
  }
  EXPECT_FALSE(IsStreamCapturing(kStreamCaptureStatusNone));
  EXPECT_FALSE(IsStreamCapturing(-1));
  EXPECT_FALSE(IsStreamCapturing(3));
}

TEST(CaptureFallbackTest, DisablesCaptureForAllCudaCaptureErrorCodes) {
  for (int err = kMinCudaCaptureError; err <= kMaxCudaCaptureError; ++err) {
    EXPECT_TRUE(IsCudaCaptureError(err)) << err;
    for (const uint64_t enqueues : {uint64_t{0}, uint64_t{1}, uint64_t{7}}) {
      for (const bool in_place : {false, true}) {
        CaptureFailureFacts facts;
        facts.whole_graph_capture = true;
        facts.fallback_enabled = true;
        facts.stream_capture_status = kStreamCaptureStatusNone;
        facts.last_cuda_error = err;
        facts.completed_enqueues = enqueues;
        facts.updates_state_in_place = in_place;
        EXPECT_EQ(DecideCaptureFailure(facts),
                  CaptureFailureAction::kDisableCapture)
            << "err=" << err << " enqueues=" << enqueues
            << " in_place=" << in_place;
      }
    }
  }
  // Boundaries outside [900, 908] are not capture errors.
  for (const int non_capture_err : {-1, 0, 2, 700, 899, 909, 1000}) {
    EXPECT_FALSE(IsCudaCaptureError(non_capture_err)) << non_capture_err;
  }
}

TEST(CaptureFallbackTest,
     WithoutCaptureEvidenceDisablesOnlyAtCapturePointWhenNotInPlace) {
  CaptureFailureFacts facts;
  facts.whole_graph_capture = true;
  facts.fallback_enabled = true;
  facts.stream_capture_status = kStreamCaptureStatusNone;
  facts.last_cuda_error = 0;
  facts.completed_enqueues = 1;
  facts.updates_state_in_place = false;
  EXPECT_EQ(DecideCaptureFailure(facts), CaptureFailureAction::kDisableCapture);

  // Unknown/out-of-range capture status is treated as no capture evidence;
  // still falls back at completed_enqueues == 1 when not in place.
  facts.stream_capture_status = 3;
  facts.last_cuda_error = 899;
  EXPECT_EQ(DecideCaptureFailure(facts), CaptureFailureAction::kDisableCapture);

  // Non-capture error at completed_enqueues == 1 when in-place must fail.
  facts.stream_capture_status = kStreamCaptureStatusNone;
  facts.last_cuda_error = 0;
  facts.updates_state_in_place = true;
  EXPECT_EQ(DecideCaptureFailure(facts), CaptureFailureAction::kFail);

  // Without capture evidence, any other enqueue count must fail even when not
  // updating state in place.
  facts.updates_state_in_place = false;
  for (const uint64_t enqueues :
       {uint64_t{0}, uint64_t{2}, uint64_t{3},
        std::numeric_limits<uint64_t>::max()}) {
    facts.completed_enqueues = enqueues;
    for (const int err : {0, 2, 700, 899, 909}) {
      facts.last_cuda_error = err;
      EXPECT_EQ(DecideCaptureFailure(facts), CaptureFailureAction::kFail)
          << "enqueues=" << enqueues << " err=" << err;
    }
  }
}

TEST(CaptureFallbackTest, ParsesFallbackEnvSwitch) {
  EXPECT_TRUE(CudaGraphFallbackEnabledFromEnv(nullptr));
  EXPECT_TRUE(CudaGraphFallbackEnabledFromEnv(""));
  EXPECT_TRUE(CudaGraphFallbackEnabledFromEnv("1"));
  EXPECT_TRUE(CudaGraphFallbackEnabledFromEnv("true"));
  EXPECT_TRUE(CudaGraphFallbackEnabledFromEnv("00"));
  EXPECT_FALSE(CudaGraphFallbackEnabledFromEnv("0"));
}

}  // namespace
}  // namespace litert::nvidia
