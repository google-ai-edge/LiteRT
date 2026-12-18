// Copyright 2024 Google LLC.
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
//
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_QNN_MANAGER_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_QNN_MANAGER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "QnnCommon.h"  // from @qairt
#include "QnnContext.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "System/QnnSystemContext.h"  // from @qairt
#include "System/QnnSystemInterface.h"  // from @qairt
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_shared_library.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"  // IWYU pragma: keep
#include "litert/vendors/qualcomm/common.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"

//===----------------------------------------------------------------------===//
//
//                                                                   QnnManger
//
// Syntactic sugar for various Qnn Sdk routines.
//
// Provides various utilities for linking shared libraries at runtime
// against Qnn symbols as well as convenience getters and storage of handles
// (pointers). Provides simple wrappers for freeing handles and returning
// LiteRtStatus rather than Qnn ones. Additionally exposes hooks for dumping
// api and shared library details.
//
// Does not own any memory and will always have trivial cstor/dstor. The
// user is responsible for freeing any Qnn handles explicitly. Note,
// Qnn handles will be automatically freed when the library is unloaded
// if they have been already.
//
//===----------------------------------------------------------------------===//

namespace litert::qnn {

class QnnManager;

namespace internal {

std::string Dump(const QnnManager& qnn);

}  // namespace internal

struct RuntimePerformanceOptions {
  ::qnn::HtpPerformanceMode htp_performance_mode =
      ::qnn::HtpPerformanceMode::kDefault;
  ::qnn::HtpPerfCtrlMode htp_perf_ctrl_mode = ::qnn::HtpPerfCtrlMode::kManual;
  ::qnn::DspPerformanceMode dsp_performance_mode =
      ::qnn::DspPerformanceMode::kDefault;
  ::qnn::DspPerfCtrlMode dsp_perf_ctrl_mode = ::qnn::DspPerfCtrlMode::kManual;

  friend constexpr bool operator==(
      const RuntimePerformanceOptions& lhs,
      const RuntimePerformanceOptions& rhs) noexcept {
    return lhs.htp_performance_mode == rhs.htp_performance_mode &&
           lhs.htp_perf_ctrl_mode == rhs.htp_perf_ctrl_mode &&
           lhs.dsp_performance_mode == rhs.dsp_performance_mode &&
           lhs.dsp_perf_ctrl_mode == rhs.dsp_perf_ctrl_mode;
  }
  friend constexpr bool operator!=(
      const RuntimePerformanceOptions& lhs,
      const RuntimePerformanceOptions& rhs) noexcept {
    return !(lhs == rhs);
  }
};

// Returns explicit performance tier rank (0 = kDefault, 9 = kBurst).
// Raw enum values are not monotonic by performance (e.g. kBalanced > kBurst).
int GetPerformanceModeTier(::qnn::HtpPerformanceMode mode);
int GetPerformanceModeTier(::qnn::DspPerformanceMode mode);

// Merges `requested` into `current` without downgrading an active higher
// performance tier. Only updates `perf_ctrl_mode` when upgrading that
// backend's mode or keeping the same non-default mode while upgrading
// `kAuto` -> `kManual`.
RuntimePerformanceOptions MergeRuntimePerformanceOptions(
    const RuntimePerformanceOptions& current,
    const RuntimePerformanceOptions& requested);

RuntimePerformanceOptions ExtractRuntimePerformanceOptions(
    const ::qnn::Options& options);

void ApplyRuntimePerformanceOptions(
    const RuntimePerformanceOptions& perf_options, ::qnn::Options& options);

class QnnManager {
  friend std::string internal::Dump(const QnnManager& qnn);

 public:
  using Ptr = std::unique_ptr<QnnManager>;
  using SystemContextHandle =
      std::unique_ptr<std::remove_pointer_t<QnnSystemContext_Handle_t>,
                      ::qnn::QnnHandleDeleter<QnnSystemContext_FreeFn_t>>;
  class ContextHandle;

  static Expected<Ptr> Create(
      const ::qnn::Options& options,
      std::optional<std::string> shared_library_dir = std::nullopt);

  // Get resolved function pointers for qnn sdk calls. Nullptr if functions
  // have not been resolved yet.
  const QnnApi* Api() const;

  // Get resolved function pointers for qnn sdk calls. Nullptr if functions
  // have not been resolved yet.
  const QnnSystemApi* SystemApi() const;

  //
  // QNN SDK Objects.
  //

  // Create system context handle.
  Expected<SystemContextHandle> CreateSystemContextHandle();

  // Create a context handle for compilation.
  Expected<ContextHandle> CreateContextHandle(
      ::qnn::QnnBackend& qnn_backend,
      absl::Span<const QnnContext_Config_t* const> configs,
      ::qnn::Profiling profiling_level);

  // Create a context handle for inference, from a given bytecode.
  Expected<ContextHandle> CreateContextHandle(
      ::qnn::QnnBackend& qnn_backend,
      absl::Span<const QnnContext_Config_t* const> configs,
      absl::Span<const uint8_t> bytecode, Qnn_ProfileHandle_t profile_handle);

  //
  // Context Binary
  //

  // Generates QNN context binary from current context. Writes to given
  // buffer.
  LiteRtStatus GenerateContextBinary(Qnn_ContextHandle_t context_handle,
                                     std::vector<char>& buffer);

  LiteRtStatus ValidateOp(::qnn::QnnBackend& qnn_backend, ::qnn::OpWrapper& op);

  const ::qnn::Options& GetOptions() const { return options_; }

  RuntimePerformanceOptions GetRuntimePerformanceOptions() const;

  void SetRuntimePerformanceOptions(
      const RuntimePerformanceOptions& runtime_perf_options);

  ::qnn::SdkVersion GetSdkVersion() const { return sdk_version_; }

 private:
  QnnManager() = default;

  LiteRtStatus Init(std::optional<std::string> shared_library_dir,
                    const ::qnn::Options& options);

  //
  // Manage libQnn*.so Loading
  //

  // Loads the libQnn*.so at given path.
  LiteRtStatus LoadLib(absl::string_view path);

  // Loads the libQnnSystem.so at given path.
  LiteRtStatus LoadSystemLib(absl::string_view path);

  // Helper to load shared library searching qnn_lib_dir, shared_library_dir,
  // and plain path.
  LiteRtStatus LoadSharedLibHelper(absl::string_view path,
                                   bool needs_global_symbols,
                                   SharedLibrary& out_lib);

  //
  // Resolve and Access QNN SDK Functions
  //

  // Resolve all available QNN SDK functions from (already) loaded so. If
  // multiple providers are found, selects the first one with a suitable
  // version. Fails if none can be found.
  LiteRtStatus ResolveApi(Qnn_Version_t expected_qnn_version);

  // Resolve all available QNN SDK functions from (already) loaded so. If
  // multiple providers are found, selects the first one with a suitable
  // version. Fails if none can be found.
  LiteRtStatus ResolveSystemApi();

  // Handle to the shared library that implements the API. The library is
  // released when the manager is destroyed.
  SharedLibrary lib_;

  // Handle to the system shared library that implements the API. The library is
  // released when the manager is destroyed.
  SharedLibrary lib_system_;

  const QnnInterface_t* interface_ = nullptr;
  const QnnSystemInterface_t* system_interface_ = nullptr;

  ::qnn::Options options_;
  mutable absl::Mutex runtime_perf_options_mutex_;
  RuntimePerformanceOptions runtime_perf_options_
      ABSL_GUARDED_BY(runtime_perf_options_mutex_);
  std::optional<std::string> shared_library_dir_;
  ::qnn::SdkVersion sdk_version_{};
};

// Unfortunately we can't use std::unique_ptr with a deleter because
// QnnContext_FreeFn_t takes a profile handle as a second argument.
class QnnManager::ContextHandle {
 public:
  ContextHandle(Qnn_ContextHandle_t context_handle, Qnn_ProfileHandle_t profile,
                QnnContext_FreeFn_t free_fn,
                QnnProfile_FreeFn_t profile_free_fn)
      : context_handle_(context_handle),
        profile_(profile),
        free_fn_(free_fn),
        profile_free_fn_(profile_free_fn) {}

  ContextHandle() = default;

  ~ContextHandle() {
    if (profile_ && profile_free_fn_) {
      if (auto status = profile_free_fn_(profile_); status != QNN_SUCCESS) {
        LITERT_LOG(LITERT_ERROR, "%s", "Failed to free profile handle\n");
      }
      profile_ = nullptr;
    }
    if (context_handle_ && free_fn_) {
      if (auto status = free_fn_(context_handle_, profile_);
          status != QNN_SUCCESS) {
        LITERT_LOG(LITERT_ERROR, "%s", "Failed to free context handle\n");
      }
      context_handle_ = nullptr;
    }
  }

  ContextHandle(ContextHandle&& other) { *this = std::move(other); }

  ContextHandle(const ContextHandle& other) = delete;

  ContextHandle& operator=(ContextHandle&& other) {
    std::swap(context_handle_, other.context_handle_);
    std::swap(profile_, other.profile_);
    std::swap(free_fn_, other.free_fn_);
    std::swap(profile_free_fn_, other.profile_free_fn_);
    return *this;
  }

  ContextHandle& operator=(const ContextHandle& other) = delete;

  Qnn_ContextHandle_t Get() const noexcept { return context_handle_; }
  Qnn_ProfileHandle_t get_profile_handle() const noexcept { return profile_; }
  explicit operator bool() const noexcept { return context_handle_ != nullptr; }

 private:
  Qnn_ContextHandle_t context_handle_ = nullptr;
  Qnn_ProfileHandle_t profile_ = nullptr;
  QnnContext_FreeFn_t free_fn_ = nullptr;
  QnnProfile_FreeFn_t profile_free_fn_ = nullptr;
};

}  // namespace litert::qnn

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_QNN_MANAGER_H_
