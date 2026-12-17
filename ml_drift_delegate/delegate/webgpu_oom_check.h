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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_OOM_CHECK_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_OOM_CHECK_H_

#include <cstddef>
#include <type_traits>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

namespace litert::ml_drift {

#if !defined(__EMSCRIPTEN__)
// Returns true if `device` has already transitioned to the lost state.
// Safe even when dynamic libdawn_proc loading pairs with an older Dawn library
// lacking wgpuDeviceGetLostFuture (in which case GetLostFuture() returns {0}).
// Note: polling GetLostFuture() via WaitAny(..., 0) synchronously invokes the
// device's registered DeviceLostCallback on the calling thread if the device
// has already been lost (including when called from background upload threads).
bool IsWebGpuDeviceLost(const wgpu::Device& device);
#endif

// RAII WebGPU OutOfMemory + Validation error scope around synchronous
// allocation calls.
//
// Dawn reports allocation and descriptor validation failures (such as
// VK_ERROR_OUT_OF_DEVICE_MEMORY or size > maxBufferSize) via the error scope
// while still returning a non-null ErrorBuffer/ErrorTexture. Call Check() after
// the allocation; if an early return skips Check(), the destructor pops both
// scopes without blocking so the stack stays balanced.
//
// Threading: Dawn Native maintains a per-thread error scope stack, whereas Dawn
// Wire executes all serialized commands on a single server thread (so callers
// using Dawn Wire must not overlap ScopedWebGpuOomCheck across threads).
//
// Device loss: Dawn converts unallowed Internal/Unrecoverable errors (including
// Vulkan/Metal host-mapped allocation failures) into device loss and, per the
// WebGPU spec, resolves PopErrorScope with Success + NoError once lost. Check()
// therefore also polls GetLostFuture() after popping both scopes.
class ScopedWebGpuOomCheck {
 public:
  explicit ScopedWebGpuOomCheck(const wgpu::Device& device);

  ScopedWebGpuOomCheck(const ScopedWebGpuOomCheck&) = delete;
  ScopedWebGpuOomCheck& operator=(const ScopedWebGpuOomCheck&) = delete;

  ~ScopedWebGpuOomCheck();

  // Pops both error scopes and returns ResourceExhaustedError on OutOfMemory,
  // InvalidArgumentError on Validation error, or InternalError on unexpected
  // error types.
  absl::Status Check(absl::string_view context);

 private:
#if !defined(__EMSCRIPTEN__)
  wgpu::Device device_;
  bool pushed_ = false;
#endif
};

namespace webgpu_oom_internal {

absl::Status MakeNullAllocationError(absl::string_view context);

template <typename T, typename = void>
struct HasGetMemoryHandle : std::false_type {};

template <typename T>
struct HasGetMemoryHandle<
    T, std::void_t<decltype(std::declval<const T&>().GetMemoryHandle())>>
    : std::true_type {};

template <typename T, typename = void>
struct HasDestroy : std::false_type {};

template <typename T>
struct HasDestroy<T, std::void_t<decltype(std::declval<T&>().Destroy())>>
    : std::true_type {};

template <typename T>
bool IsValidHandle(const T& handle) {
  if constexpr (HasGetMemoryHandle<T>::value) {
    return static_cast<bool>(handle.GetMemoryHandle());
  } else {
    return static_cast<bool>(handle);
  }
}

template <typename T>
void DestroyHandleIfPresent(T& handle) {
  if constexpr (HasGetMemoryHandle<T>::value) {
    if (auto mem = handle.GetMemoryHandle(); mem) {
      mem.Destroy();
    }
  } else if constexpr (HasDestroy<T>::value) {
    if (handle) {
      handle.Destroy();
      handle = nullptr;
    }
  }
}

struct NoopOnError {
  void operator()(const absl::Status&) const {}
};

template <typename OnErrorFn>
void InvokeOnError(OnErrorFn&& on_error, const absl::Status& status) {
  if constexpr (std::is_same_v<std::decay_t<OnErrorFn>, std::nullptr_t>) {
    return;
  } else {
    if constexpr (std::is_constructible_v<bool,
                                          const std::decay_t<OnErrorFn>&>) {
      if (!on_error) {
        return;
      }
    }
    if constexpr (std::is_invocable_v<OnErrorFn, const absl::Status&>) {
      std::forward<OnErrorFn>(on_error)(status);
    } else {
      static_assert(
          std::is_invocable_v<OnErrorFn>,
          "on_error must be invocable with () or (const absl::Status&).");
      std::forward<OnErrorFn>(on_error)();
    }
  }
}

template <typename Fn, typename OnErrorFn = NoopOnError>
auto RunWithOomCheck(const wgpu::Device& device, absl::string_view context,
                     Fn&& fn, OnErrorFn&& on_error = {}) {
  using Result = std::decay_t<decltype(fn())>;
  if constexpr (std::is_same_v<Result, absl::Status>) {
    absl::Status status;
    {
      ScopedWebGpuOomCheck oom_check(device);
      status = fn();
      if (status.ok()) {
        status = oom_check.Check(context);
      }
    }
    if (!status.ok()) {
      InvokeOnError(std::forward<OnErrorFn>(on_error), status);
    }
    return status;
  } else {
    absl::StatusOr<Result> result = [&]() -> absl::StatusOr<Result> {
      ScopedWebGpuOomCheck oom_check(device);
      Result value = fn();
      if (absl::Status oom_status = oom_check.Check(context);
          !oom_status.ok()) {
        DestroyHandleIfPresent(value);
        return oom_status;
      }
      if (!IsValidHandle(value)) {
        return MakeNullAllocationError(context);
      }
      return std::move(value);
    }();
    if (!result.ok()) {
      InvokeOnError(std::forward<OnErrorFn>(on_error), result.status());
    }
    return result;
  }
}

}  // namespace webgpu_oom_internal

}  // namespace litert::ml_drift

#define LITERT_WEBGPU_CHECK_OOM_EXPAND(x) x
#define LITERT_WEBGPU_CHECK_OOM_SELECT(_1, _2, _3, NAME, ...) NAME
#define LITERT_WEBGPU_CHECK_OOM_2(device, expr)             \
  ::litert::ml_drift::webgpu_oom_internal::RunWithOomCheck( \
      (device), __func__, [&]() { return (expr); })
#define LITERT_WEBGPU_CHECK_OOM_3(device, expr, on_error)   \
  ::litert::ml_drift::webgpu_oom_internal::RunWithOomCheck( \
      (device), __func__, [&]() { return (expr); }, (on_error))

// Evaluates a WebGPU allocation expression inside a ScopedWebGpuOomCheck.
//
// Usage:
//   LITERT_WEBGPU_CHECK_OOM(device, expr)
//   LITERT_WEBGPU_CHECK_OOM(device, expr, on_error)
//
// - For absl::Status expressions, returns absl::Status (propagating the
//   expression's error or any captured OutOfMemory/Validation/device-loss
//   error).
// - For handle-returning expressions (e.g., wgpu::Buffer or
//   ml_drift::webgpu::Buffer), returns absl::StatusOr<T> and destroys any
//   handle returned alongside a WebGPU error.
// - When provided, `on_error` (a lambda, absl::AnyInvocable, or other callable
//   taking () or (const absl::Status&)) is invoked on failure after the error
//   scope is popped and any error handle is destroyed. Parenthesize callables
//   containing unparenthesized commas (e.g., `([&a, &b] { ... })`) so the
//   variadic macro does not split them across arguments.
#define LITERT_WEBGPU_CHECK_OOM(...)                                      \
  LITERT_WEBGPU_CHECK_OOM_EXPAND(                                         \
      LITERT_WEBGPU_CHECK_OOM_EXPAND(LITERT_WEBGPU_CHECK_OOM_SELECT(      \
          __VA_ARGS__, LITERT_WEBGPU_CHECK_OOM_3,                         \
          LITERT_WEBGPU_CHECK_OOM_2, /*unused=*/0))(__VA_ARGS__))

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_OOM_CHECK_H_
