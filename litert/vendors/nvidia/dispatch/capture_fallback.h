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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_CAPTURE_FALLBACK_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_CAPTURE_FALLBACK_H_

#include <cstdint>

namespace litert::nvidia {

// Mirrors CUDA's cudaStreamCaptureStatus values so the fallback decision stays
// pure-host and builds without CUDA headers.
inline constexpr int kStreamCaptureStatusNone = 0;
inline constexpr int kStreamCaptureStatusActive = 1;
inline constexpr int kStreamCaptureStatusInvalidated = 2;

// Mirrors CUDA's stream-capture error range
// [cudaErrorStreamCaptureUnsupported (900),
//  cudaErrorStreamCaptureWrongThread (908)].
inline constexpr int kMinCudaCaptureError = 900;
inline constexpr int kMaxCudaCaptureError = 908;

// Facts collected when TensorRT-RTX enqueueV3 fails on an execution context.
struct CaptureFailureFacts {
  bool whole_graph_capture = false;
  bool fallback_enabled = true;
  int stream_capture_status = kStreamCaptureStatusNone;
  int last_cuda_error = 0;
  uint64_t completed_enqueues = 0;
  bool updates_state_in_place = false;
};

// Action dispatch takes after an enqueueV3 failure.
enum class CaptureFailureAction {
  // Propagate the original enqueue error without modifying the context.
  kFail,
  // End any active/invalidated capture, recreate the context with
  // CudaGraphStrategy::kDISABLED, and continue without whole-graph capture.
  kDisableCapture,
};

// Parses LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_FALLBACK: enabled unless set to "0".
inline bool CudaGraphFallbackEnabledFromEnv(const char* value) {
  return value == nullptr || value[0] == '\0' ||
         !(value[0] == '0' && value[1] == '\0');
}

// Whether `stream_capture_status` indicates an active or invalidated capture.
inline bool IsStreamCapturing(int stream_capture_status) {
  return stream_capture_status == kStreamCaptureStatusActive ||
         stream_capture_status == kStreamCaptureStatusInvalidated;
}

// Whether `cuda_error` falls in CUDA's stream-capture error range [900, 908].
inline bool IsCudaCaptureError(int cuda_error) {
  return cuda_error >= kMinCudaCaptureError &&
         cuda_error <= kMaxCudaCaptureError;
}

// Decides whether an enqueueV3 failure should disable whole-graph capture and
// fall back to direct execution, or fail immediately.
inline CaptureFailureAction DecideCaptureFailure(
    const CaptureFailureFacts& facts) {
  if (!facts.whole_graph_capture || !facts.fallback_enabled) {
    return CaptureFailureAction::kFail;
  }
  if (IsStreamCapturing(facts.stream_capture_status) ||
      IsCudaCaptureError(facts.last_cuda_error)) {
    return CaptureFailureAction::kDisableCapture;
  }
  if (facts.completed_enqueues == 1 && !facts.updates_state_in_place) {
    return CaptureFailureAction::kDisableCapture;
  }
  return CaptureFailureAction::kFail;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_CAPTURE_FALLBACK_H_
