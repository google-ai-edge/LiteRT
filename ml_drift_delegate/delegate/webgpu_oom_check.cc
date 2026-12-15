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

#include "ml_drift_delegate/delegate/webgpu_oom_check.h"

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

#if !defined(__EMSCRIPTEN__)
#include <algorithm>
#include <memory>
#include <string>
#include <string_view>

#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/webgpu/instance.h"  // from @ml_drift
#endif

namespace litert::ml_drift {
namespace {

#if !defined(__EMSCRIPTEN__)
struct PopState {
  wgpu::PopErrorScopeStatus pop_status = wgpu::PopErrorScopeStatus::Error;
  wgpu::ErrorType error_type = wgpu::ErrorType::NoError;
  std::string error_message;
};

absl::Status StatusFromPopState(const PopState& state,
                                absl::string_view context) {
  if (state.pop_status != wgpu::PopErrorScopeStatus::Success) {
    return absl::UnavailableError(absl::StrCat(
        context, ": PopErrorScope failed (device may be lost)."));
  }
  if (state.error_type == wgpu::ErrorType::OutOfMemory) {
    return absl::ResourceExhaustedError(
        absl::StrCat(context, ": WebGPU out of memory",
                     state.error_message.empty()
                         ? ""
                         : absl::StrCat(": ", state.error_message)));
  }
  if (state.error_type == wgpu::ErrorType::Validation) {
    return absl::InvalidArgumentError(
        absl::StrCat(context, ": WebGPU validation error",
                     state.error_message.empty()
                         ? ""
                         : absl::StrCat(": ", state.error_message)));
  }
  if (state.error_type != wgpu::ErrorType::NoError) {
    return absl::InternalError(
        absl::StrCat(context, ": WebGPU error",
                     state.error_message.empty()
                         ? ""
                         : absl::StrCat(": ", state.error_message)));
  }
  return absl::OkStatus();
}
#endif

}  // namespace

#if !defined(__EMSCRIPTEN__)
bool IsWebGpuDeviceLost(const wgpu::Device& device) {
  if (!device) {
    return false;
  }
  wgpu::Future lost_future = device.GetLostFuture();
  if (lost_future.id == 0) {
    return false;
  }
  wgpu::Instance instance = ::ml_drift::webgpu::Instance::Get(device);
  if (!instance) {
    return false;
  }
  wgpu::FutureWaitInfo lost_info = {.future = lost_future};
  return instance.WaitAny(1u, &lost_info, 0) == wgpu::WaitStatus::Success;
}
#endif

ScopedWebGpuOomCheck::ScopedWebGpuOomCheck(const wgpu::Device& device)
#if !defined(__EMSCRIPTEN__)
    : device_(device) {
  if (device_) {
    device_.PushErrorScope(wgpu::ErrorFilter::Validation);
    device_.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
    pushed_ = true;
  }
}
#else
{
  (void)device;
}
#endif

ScopedWebGpuOomCheck::~ScopedWebGpuOomCheck() {
#if !defined(__EMSCRIPTEN__)
  if (pushed_) {
    auto noop = [](wgpu::PopErrorScopeStatus, wgpu::ErrorType,
                   wgpu::StringView) {};
    device_.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous, noop);
    device_.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous, noop);
  }
#endif
}

absl::Status ScopedWebGpuOomCheck::Check(absl::string_view context) {
#if defined(__EMSCRIPTEN__)
  (void)context;
  return absl::OkStatus();
#else
  if (!pushed_) {
    return absl::OkStatus();
  }
  pushed_ = false;

  // Issue both PopErrorScope calls up front in LIFO order (OutOfMemory then
  // Validation) so native Dawn resolves both in a single WaitAny and Dawn Wire
  // flushes both commands in a single IPC round trip under one deadline.
  std::shared_ptr<PopState> states[2];
  wgpu::FutureWaitInfo wait_infos[2];
  for (int i = 0; i < 2; ++i) {
    // Heap-allocate callback state so a timed-out WaitAnyOnly callback invoked
    // later at instance shutdown cannot write to destroyed stack locals.
    auto state = std::make_shared<PopState>();
    states[i] = state;
    wait_infos[i] = {
        .future = device_.PopErrorScope(
            wgpu::CallbackMode::WaitAnyOnly,
            [state](wgpu::PopErrorScopeStatus status, wgpu::ErrorType type,
                    wgpu::StringView message) {
              state->pop_status = status;
              state->error_type = type;
              if (message.data != nullptr) {
                std::string_view sv(message);
                if (!sv.empty()) {
                  state->error_message.assign(sv.data(), sv.size());
                }
              }
            }),
    };
  }

  wgpu::Instance instance = ::ml_drift::webgpu::Instance::Get(device_);
  if (!instance || wait_infos[0].future.id == 0 ||
      wait_infos[1].future.id == 0) {
    return absl::UnavailableError(absl::StrCat(
        context, ": unavailable WebGPU instance or PopErrorScope future."));
  }
  wgpu::WaitStatus wait_status = instance.WaitAny(2u, wait_infos, 0);
  if (wait_status != wgpu::WaitStatus::Success &&
      wait_status != wgpu::WaitStatus::TimedOut) {
    return absl::UnavailableError(absl::StrCat(
        context, ": WaitAny failed while popping WebGPU error scope."));
  }

  if (!wait_infos[0].completed || !wait_infos[1].completed) {
    const absl::Time deadline = absl::Now() + absl::Seconds(10);
    for (int i = 0; i < 2; ++i) {
      if (wait_infos[i].completed) {
        continue;
      }
      // On Dawn Wire, waiting on the first future flushes both PopErrorScope
      // commands, so re-check non-blocking before waiting on the second.
      if (i > 0) {
        wgpu::FutureWaitInfo recheck = {.future = wait_infos[i].future};
        wgpu::WaitStatus recheck_status = instance.WaitAny(1u, &recheck, 0);
        if (recheck_status == wgpu::WaitStatus::Success) {
          continue;
        }
        if (recheck_status != wgpu::WaitStatus::TimedOut) {
          return absl::UnavailableError(absl::StrCat(
              context, ": WaitAny failed while popping WebGPU error scope."));
        }
      }
      const absl::Duration remaining =
          std::max(absl::ZeroDuration(), deadline - absl::Now());
      if (absl::Status s = ::ml_drift::webgpu::Instance::Wait(
              device_, wait_infos[i].future, remaining);
          !s.ok()) {
        return absl::IsDeadlineExceeded(s)
                   ? absl::DeadlineExceededError(absl::StrCat(
                         context, ": timed out popping WebGPU error scope: ",
                         s.message()))
                   : absl::UnavailableError(absl::StrCat(
                         context, ": failed to pop WebGPU error scope: ",
                         s.message()));
      }
    }
  }

  absl::Status oom_status = StatusFromPopState(*states[0], context);
  absl::Status validation_status = StatusFromPopState(*states[1], context);
  if (!oom_status.ok()) {
    return oom_status;
  }
  if (!validation_status.ok()) {
    return validation_status;
  }
  if (IsWebGpuDeviceLost(device_)) {
    return absl::UnavailableError(
        absl::StrCat(context, ": WebGPU device is lost."));
  }
  return absl::OkStatus();
#endif
}

namespace webgpu_oom_internal {

absl::Status MakeNullAllocationError(absl::string_view context) {
  return absl::ResourceExhaustedError(
      absl::StrCat(context, ": WebGPU allocation returned null."));
}

}  // namespace webgpu_oom_internal

}  // namespace litert::ml_drift
