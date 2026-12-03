// Copyright 2025 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_CPU_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_CPU_OPTIONS_H_

#include <cstdint>
#include <memory>

#include "litert/c/litert_common.h"
#include "litert/c/options/litert_cpu_options.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_concrete_options_base.h"

struct LrtCpuOptions;

namespace litert {

/// @brief Defines the C++ wrapper for LiteRT CPU options.
class CpuOptions : public ConcreteOptionsBase {
 public:
  /// @brief Creates a new CPU options instance.
  static Expected<CpuOptions> Create() {
    LrtCpuOptions* options = nullptr;
    LITERT_RETURN_IF_ERROR(LrtCreateCpuOptions(&options));
    return CpuOptions(options);
  }

  /// @brief Sets the number of threads for the CPU backend.
  Expected<void> SetNumThreads(int num_threads) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCpuOptionsNumThread(options_.get(), num_threads));
    return {};
  }

  /// @brief Gets the number of threads for the CPU backend that was set.
  Expected<int> GetNumThreads() const {
    int num_threads;
    auto s = LrtGetCpuOptionsNumThread(options_.get(), &num_threads);
    if (s == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    LITERT_RETURN_IF_ERROR(s);
    return num_threads;
  }

  /// @brief Selects which CPU kernel mode LiteRT should use.
  Expected<void> SetKernelMode(LiteRtCpuKernelMode mode) {
    LITERT_RETURN_IF_ERROR(LrtSetCpuOptionsKernelMode(options_.get(), mode));
    return {};
  }

  /// @brief Gets the configured CPU kernel mode.
  Expected<LiteRtCpuKernelMode> GetKernelMode() const {
    LiteRtCpuKernelMode mode;
    auto s = LrtGetCpuOptionsKernelMode(options_.get(), &mode);
    if (s == kLiteRtStatusErrorNotFound) {
      return kLiteRtCpuKernelModeDelegate;
    }
    LITERT_RETURN_IF_ERROR(s);
    return mode;
  }

  /// @brief Enables YNNPACK to delegate supported ops before XNNPACK.
  /// Requires a build with `--define litert_enable_ynnpack=true`; otherwise
  /// XNNPACK is used.
  Expected<void> SetEnableYNNPack(bool enabled) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCpuOptionsEnableYNNPack(options_.get(), enabled));
    return {};
  }

  /// @brief Gets whether YNNPACK delegation is enabled.
  Expected<bool> GetEnableYNNPack() const {
    bool enabled;
    auto s = LrtGetCpuOptionsEnableYNNPack(options_.get(), &enabled);
    if (s == kLiteRtStatusErrorNotFound) {
      return false;
    }
    LITERT_RETURN_IF_ERROR(s);
    return enabled;
  }

  /// @brief Sets whether YNNPACK builds statically shaped subgraphs. Disable
  /// for models with dynamic input shapes; with static shapes every input
  /// shape change rebuilds the affected YNNPACK subgraphs.
  Expected<void> SetYNNPackStaticShape(bool static_shape) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCpuOptionsYNNPackStaticShape(options_.get(), static_shape));
    return {};
  }

  /// @brief Gets whether YNNPACK builds statically shaped subgraphs.
  Expected<bool> GetYNNPackStaticShape() const {
    bool static_shape;
    auto s = LrtGetCpuOptionsYNNPackStaticShape(options_.get(), &static_shape);
    if (s == kLiteRtStatusErrorNotFound) {
      return true;
    }
    LITERT_RETURN_IF_ERROR(s);
    return static_shape;
  }

  /// @brief Sets the XNNPack flags.
  Expected<void> SetXNNPackFlags(uint32_t flags) {
    LITERT_RETURN_IF_ERROR(LrtSetCpuOptionsXNNPackFlags(options_.get(), flags));
    return {};
  }

  /// @brief Gets the XNNPack flags that were set.
  ///
  /// To get a default XNNPack flags, use `TfLiteXNNPackDelegateOptionsDefault`.
  Expected<uint32_t> GetXNNPackFlags() const {
    uint32_t flags;
    auto s = LrtGetCpuOptionsXNNPackFlags(options_.get(), &flags);
    if (s == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    LITERT_RETURN_IF_ERROR(s);
    return flags;
  }

  /// @brief Sets whether to hint at fully delegating to a single delegate so
  /// certain allocations can be skipped.
  /// Bypassing early graph validation on operations missing reference kernel
  /// support (e.g. float16) requires that the graph be fully delegated or
  /// loading will fail.
  Expected<void> SetHintFullyDelegatedToSingleDelegate(bool enabled) {
    LITERT_RETURN_IF_ERROR(LrtSetCpuOptionsHintFullyDelegatedToSingleDelegate(
        options_.get(), enabled));
    return {};
  }

  /// @brief Sets the XNNPack weight cache file path.
  Expected<void> SetXNNPackWeightCachePath(const char* path) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCpuOptionsXnnPackWeightCachePath(options_.get(), path));
    return {};
  }

  /// @brief Gets the XNNPack weight cache file path.
  Expected<StringView> GetXNNPackWeightCachePath() const {
    const char* path;
    auto s = LrtGetCpuOptionsXnnPackWeightCachePath(options_.get(), &path);
    if (s == kLiteRtStatusErrorNotFound) {
      return StringView();
    }
    LITERT_RETURN_IF_ERROR(s);
    return internal::NullSafeStringView(path);
  }

  /// @brief Sets the XNNPack weight cache file descriptor.
  Expected<void> SetXNNPackWeightCacheFileDescriptor(int fd) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCpuOptionsXnnPackWeightCacheFileDescriptor(options_.get(), fd));
    return {};
  }

  /// @brief Gets the XNNPack weight cache file descriptor.
  Expected<int> GetXNNPackWeightCacheFileDescriptor() const {
    int fd;
    auto s =
        LrtGetCpuOptionsXnnPackWeightCacheFileDescriptor(options_.get(), &fd);
    if (s == kLiteRtStatusErrorNotFound) {
      return -1;
    }
    LITERT_RETURN_IF_ERROR(s);
    return fd;
  }

  LrtCpuOptions* Get() { return options_.get(); }
  const LrtCpuOptions* Get() const { return options_.get(); }

  static const char* Discriminator() { return LrtGetCpuOptionsIdentifier(); }

  LiteRtStatus GetOpaqueOptionsData(
      const char** identifier, void** payload,
      void (**payload_deleter)(void*)) const override {
    return LrtGetOpaqueCpuOptionsData(Get(), identifier, payload,
                                      payload_deleter);
  }

 private:
  explicit CpuOptions(LrtCpuOptions* options) : options_(options) {}

  struct Deleter {
    void operator()(LrtCpuOptions* ptr) const { LrtDestroyCpuOptions(ptr); }
  };
  std::unique_ptr<LrtCpuOptions, Deleter> options_;
};

}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_CPU_OPTIONS_H_
