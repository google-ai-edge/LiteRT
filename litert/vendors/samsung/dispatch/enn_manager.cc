// Copyright (C) 2026 Samsung Electronics Co. LTD.
// SPDX-License-Identifier: Apache-2.0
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

#include "litert/vendors/samsung/dispatch/enn_manager.h"
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_samsung_options.h"
#include "litert/cc/internal/litert_shared_library.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/samsung/dispatch/enn_type.h"

// system library in mobile phone with exynos chip
static const char kEnnApiLibName[] = "libenn_public_api_cpp.so";

#define ENN_LOAD_API(LIB, SYM)                                              \
  if (auto symbol = LIB.LookupSymbol<void*>(#SYM); symbol.HasValue()) {     \
    api_->SYM =                                                             \
        reinterpret_cast<decltype(api_->SYM)>(std::move(symbol.Value())); \
  } else {                                                                  \
    LITERT_LOG(LITERT_WARNING, "Failed to load symbol %s: %s", #SYM,        \
               LIB.DlError());                                              \
    return kLiteRtStatusErrorDynamicLoading;                                \
  }

#define ENN_LOAD_API_OPTIONAL(LIB, SYM)                                     \
  if (auto symbol = LIB.LookupSymbol<void*>(#SYM); symbol.HasValue()) {     \
    api_->SYM =                                                             \
        reinterpret_cast<decltype(api_->SYM)>(std::move(symbol.Value())); \
  } else {                                                                  \
    LITERT_LOG(LITERT_INFO, "Optional symbol %s not found: %s", #SYM,       \
               LIB.DlError());                                              \
    api_->SYM = nullptr;                                                    \
  }

namespace litert::samsung {
EnnManager::EnnManager() : api_(std::make_unique<EnnManager::PublicApi>()) {}

Expected<EnnManager::UniquePtr> EnnManager::Create() {
#if !defined(__ANDROID__)
  return Error(kLiteRtStatusErrorRuntimeFailure,
               "Only support android platform");
#else
  auto enn_manager = std::unique_ptr<EnnManager>(new EnnManager());
  if (auto status = enn_manager->LoadEnnRuntimeLibrary(kEnnApiLibName);
      status != kLiteRtStatusOk) {
    return Error(status, "Fail to load enn runtime.");
  }

  return enn_manager;
#endif
}

const EnnManager::PublicApi& EnnManager::Api() const { return *api_.get(); }

EnnManager::~EnnManager() {
  if (!_enn_deinitialized_ && api_->EnnDeinitialize != nullptr) {
    _enn_deinitialized_ = true;
    Api().EnnDeinitialize();
  }
}

LiteRtStatus EnnManager::LoadEnnRuntimeLibrary(absl::string_view path) {
  auto loading_lib = SharedLibrary::Load(path, RtldFlags::Default());
  LITERT_LOG(LITERT_INFO, "Loading from: %s", path.data());
  if (!loading_lib.HasValue() || !loading_lib->Loaded()) {
    LITERT_LOG(LITERT_INFO, "Failed to load enn runtime.");
    return kLiteRtStatusErrorDynamicLoading;
  }
  enn_runtime_lib_ = std::move(loading_lib.Value());

  ENN_LOAD_API(enn_runtime_lib_, EnnInitialize);
  ENN_LOAD_API_OPTIONAL(enn_runtime_lib_, EnnOpenModelFromMemory);
  ENN_LOAD_API_OPTIONAL(enn_runtime_lib_, EnnOpenModelFromMemoryWithWeight);
  ENN_LOAD_API(enn_runtime_lib_, EnnCreateBufferFromFdWithOffset);
  ENN_LOAD_API(enn_runtime_lib_, EnnCreateBufferCache);
  ENN_LOAD_API_OPTIONAL(enn_runtime_lib_, EnnOpenModelFromFdWithWeight);
  ENN_LOAD_API_OPTIONAL(enn_runtime_lib_, EnnOpenModelWithFileOpenFdWeight);
  ENN_LOAD_API_OPTIONAL(enn_runtime_lib_, EnnOpenModelWithFileOpenFd);
  ENN_LOAD_API(enn_runtime_lib_, EnnBufferCommit);
  ENN_LOAD_API(enn_runtime_lib_, EnnGetBuffersInfo);
  ENN_LOAD_API(enn_runtime_lib_, EnnSetBufferByIndex);
  ENN_LOAD_API(enn_runtime_lib_, EnnReleaseBuffer);
  ENN_LOAD_API(enn_runtime_lib_, EnnExecuteModel);
  ENN_LOAD_API(enn_runtime_lib_, EnnBufferUncommit);
  ENN_LOAD_API(enn_runtime_lib_, EnnUnsetBuffers);
  ENN_LOAD_API(enn_runtime_lib_, EnnCloseModel);
  ENN_LOAD_API(enn_runtime_lib_, EnnDeinitialize);
  ENN_LOAD_API(enn_runtime_lib_, EnnAllocateAllBuffers);
  ENN_LOAD_API(enn_runtime_lib_, EnnSetPreferencePerfMode);
  ENN_LOAD_API(enn_runtime_lib_, EnnSetPreferencePerfConfigId);

  if (api_->EnnInitialize() != ENN_RET_SUCCESS) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  return kLiteRtStatusOk;
}

const SocPerfConfig& GetSocPerfConfig() {
  static const SocPerfConfig& row = []() -> const SocPerfConfig& {
    std::string value = GetHwName();
    if (value.empty() || !GetTrimNumber(value)) {
      value = GetSocName();
      GetTrimNumber(value);
    }
    const int soc_id = std::atoi(value.c_str());
    for (const auto& r : kSocPerfConfigs) {
      if (soc_id != 0 && r.soc_id == soc_id) return r;
    }
    LITERT_LOG(LITERT_WARNING, "SoC '%s' not in perf table; using default",
               value.c_str());
    return kSocPerfConfigs[0];
  }();
  return row;
}

LiteRtStatus SetPerfConfigFromSoc(
    const EnnManager::PublicApi& api,
    LrtSamsungOptionsPerformanceMode performance_mode) {
  const SocPerfConfig& soc = GetSocPerfConfig();
  const PerfConfig& cfg =
      performance_mode == kLiteRtSamsungPerformanceModeLowPower ? soc.low_power
      : performance_mode == kLiteRtSamsungPerformanceModeBalanced
          ? soc.balanced
          : soc.performance;
  LITERT_LOG(LITERT_INFO, "SetPerfConfigFromSoc: soc=%d performance_mode=%d",
             soc.soc_id, static_cast<int>(performance_mode));

  if (api.EnnSetPreferencePerfMode(cfg.mode) != ENN_RET_SUCCESS) {
    LITERT_LOG(LITERT_ERROR,
               "SetPerfConfigFromSoc: EnnSetPreferencePerfMode failed");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (cfg.mode != ENN_PREF_MODE_CUSTOM ||
      api.EnnSetPreferencePerfConfigId(cfg.config_id) == ENN_RET_SUCCESS) {
    return kLiteRtStatusOk;
  }
  LITERT_LOG(LITERT_WARNING,
             "SetPerfConfigFromSoc: EnnSetPreferencePerfConfigId failed; "
             "fallback to PERFORMANCE");
  return api.EnnSetPreferencePerfMode(ENN_PREF_MODE_PERFORMANCE) ==
                 ENN_RET_SUCCESS
             ? kLiteRtStatusOk
             : kLiteRtStatusErrorRuntimeFailure;
}

}  // namespace litert::samsung
