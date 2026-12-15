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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_CUSTOM_EVENT_METAL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_CUSTOM_EVENT_METAL_H_

#ifdef __cplusplus
#import <Metal/Metal.h>

#include "litert/c/litert_event.h"

namespace litert::ml_drift {

// Custom event for Metal wrapping a MTLSharedEvent for asynchronous execution.
// It's reference counted. Don't destroy it, but call Release() instead.
//
// A GPU-only MTLEvent is signaled together with the MTLSharedEvent. GPU waits
// (EncodeWait) use the MTLEvent, which the GPU resolves within microseconds,
// while a GPU wait on an MTLSharedEvent takes ~0.1 ms more. CPU waits use the
// MTLSharedEvent.
//
// Waiting semantics:
// - Calling EncodeSignal increments the signal value and schedules a GPU
//   signal.
// - Waiting on the event (via LiteRtWaitEvent or the Wait callback) accepts a
//   timeout_in_ms parameter:
//   - timeout_in_ms < 0: waits indefinitely until the signal value is reached.
//   - timeout_in_ms >= 0: waits up to timeout_in_ms milliseconds.
// - If the wait times out before the GPU signals the required value, the event
//   remains unsignaled (IsSignaled returns 0) and the wait can be retried.
class CustomEventMetal : public LiteRtCustomEventT {
 public:
  explicit CustomEventMetal(id<MTLDevice> device);
  // Wraps caller-supplied persistent `(shared_event, metal_event)` kernel
  // objects starting from `base_value` (the next `EncodeSignal()` will signal
  // `base_value + 1`).
  CustomEventMetal(id<MTLSharedEvent> shared_event, id<MTLEvent> metal_event,
                   uint64_t base_value);
  ~CustomEventMetal() = default;

  // Encodes the signal command in the command buffer.
  void EncodeSignal(id<MTLCommandBuffer> command_buffer);
  // Encodes the wait command in the command buffer.
  void EncodeWait(id<MTLCommandBuffer> command_buffer);

  // Returns the MTLSharedEvent owned by the custom event.
  // However, it's possible for the client may to retain the MTLSharedEvent out
  // of the custom event for further use even after the custom event is
  // released.
  id<MTLSharedEvent> metal_shared_event() const { return metal_shared_event_; }

 private:
  // Callbacks of litert_custom_event_t.
  static void RetainStatic(LiteRtCustomEvent event);
  static void ReleaseStatic(LiteRtCustomEvent event);
  // Waits for the underlying MTLSharedEvent to reach the signaled threshold.
  // Pass -1 for timeout_in_ms to wait indefinitely.
  static void WaitStatic(LiteRtCustomEvent event, int64_t timeout_in_ms);
  static int IsSignaledStatic(LiteRtCustomEvent event);
  static void* GetNativeStatic(LiteRtCustomEvent event);

  int ref_count_;
  id<MTLSharedEvent> metal_shared_event_;
  // GPU-only event signaled together with metal_shared_event_. GPU waits use it
  // since they are resolved much faster than GPU waits on an MTLSharedEvent.
  id<MTLEvent> metal_event_;
  uint64_t value_to_wait_ = 0;
};

}  // namespace litert::ml_drift
#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_CUSTOM_EVENT_METAL_H_
