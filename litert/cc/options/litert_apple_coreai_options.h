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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_APPLE_COREAI_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_APPLE_COREAI_OPTIONS_H_

#include <memory>
#include <string>

#include "litert/c/litert_common.h"
#include "litert/c/options/litert_apple_coreai_options.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_concrete_options_base.h"

namespace litert::apple_coreai {

/// @brief C++ wrapper over the Apple CoreAI opaque options
/// (`LrtAppleCoreAiOptions`).
///
/// Obtain an instance through
/// `litert::Options::GetOptions<AppleCoreAiOptions>()` to attach it to a
/// `litert::Options` chain, or through `Create()` to build a standalone
/// instance. The wrapper owns the underlying C handle; it is move-only and not
/// thread-safe.
///
/// See the C header for the payload format and the full ownership / status
/// code contract: every accessor forwards to the corresponding C function and
/// surfaces its `LiteRtStatus` through `Expected`.
class AppleCoreAiOptions : public ConcreteOptionsBase {
 public:
  /// @brief Compute unit the CoreAI runtime should prefer when it specializes
  /// a model. Mirrors `LiteRtAppleCoreAiComputeUnit` value for value.
  enum class ComputeUnit : int {
    kAuto = kLiteRtAppleCoreAiComputeUnitAuto,
    kCpu = kLiteRtAppleCoreAiComputeUnitCpu,
    kGpu = kLiteRtAppleCoreAiComputeUnitGpu,
    kNeuralEngine = kLiteRtAppleCoreAiComputeUnitNeuralEngine,
  };

  AppleCoreAiOptions() = delete;
  /// @brief Takes ownership of `options`.
  explicit AppleCoreAiOptions(LrtAppleCoreAiOptions options)
      : options_(options, LrtDestroyAppleCoreAiOptions) {}

  // Delete copy constructor and assignment, keep move constructor.
  AppleCoreAiOptions(const AppleCoreAiOptions&) = delete;
  AppleCoreAiOptions& operator=(const AppleCoreAiOptions&) = delete;
  AppleCoreAiOptions(AppleCoreAiOptions&&) = default;
  AppleCoreAiOptions& operator=(AppleCoreAiOptions&&) = default;

  ~AppleCoreAiOptions() override = default;

  /// @brief The identifier of this options type in an opaque options chain.
  static const char* Discriminator() {
    return LrtAppleCoreAiOptionsGetIdentifier();
  }

  /// @brief Creates an options object with every field unset.
  static Expected<AppleCoreAiOptions> Create() {
    LrtAppleCoreAiOptions options = nullptr;
    LITERT_RETURN_IF_ERROR(LrtCreateAppleCoreAiOptions(&options));
    return AppleCoreAiOptions(options);
  }

  /// @brief Releases ownership of the C handle to the caller.
  LrtAppleCoreAiOptions Release() { return options_.release(); }
  /// @brief Borrows the C handle; it stays owned by this object.
  LrtAppleCoreAiOptions Get() const { return options_.get(); }

  LiteRtStatus GetOpaqueOptionsData(
      const char** identifier, void** payload,
      void (**payload_deleter)(void*)) const override {
    return LrtGetOpaqueAppleCoreAiOptionsData(Get(), identifier, payload,
                                              payload_deleter);
  }

  // RUNTIME OPTIONS ///////////////////////////////////////////////////////////

  /// @brief Sets the compute unit the CoreAI runtime should prefer when it
  /// specializes the model. Defaults to `ComputeUnit::kAuto`, which leaves the
  /// decision to the runtime (`SpecializationOptions.default`). Values that do
  /// not name an enumerator are rejected with
  /// `kLiteRtStatusErrorInvalidArgument`.
  Expected<void> SetComputeUnit(ComputeUnit compute_unit) {
    // `ComputeUnit` can hold any `int`, but the C enum cannot: converting an
    // unknown value to it would be undefined behaviour, so validate first.
    const int value = static_cast<int>(compute_unit);
    if (value < kLiteRtAppleCoreAiComputeUnitAuto ||
        value > kLiteRtAppleCoreAiComputeUnitNeuralEngine) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Unknown Apple CoreAI compute unit");
    }
    LITERT_RETURN_IF_ERROR(LrtAppleCoreAiOptionsSetComputeUnit(
        Get(), static_cast<LiteRtAppleCoreAiComputeUnit>(value)));
    return {};
  }
  Expected<ComputeUnit> GetComputeUnit() const {
    LiteRtAppleCoreAiComputeUnit compute_unit;
    LITERT_RETURN_IF_ERROR(
        LrtAppleCoreAiOptionsGetComputeUnit(Get(), &compute_unit));
    return static_cast<ComputeUnit>(compute_unit);
  }

  /// @brief Sets the scratch directory under which the runtime extracts the
  /// CoreAI model bundles; every model load writes a full copy of its bundle
  /// there (see the C header for the lifetime of the extracted files). The
  /// value is copied. An empty string restores the default (the system
  /// temporary directory). Values containing line breaks are rejected with
  /// `kLiteRtStatusErrorInvalidArgument`.
  Expected<void> SetModelCacheDirectory(StringView directory) {
    // The C API expects a NUL-terminated string.
    const std::string directory_str(directory);
    LITERT_RETURN_IF_ERROR(LrtAppleCoreAiOptionsSetModelCacheDirectory(
        Get(), directory_str.c_str()));
    return {};
  }
  /// @brief Returns the model cache directory, or an empty view when unset.
  /// The view is owned by this object and stays valid until the directory is
  /// set again or this object is destroyed.
  Expected<StringView> GetModelCacheDirectory() const {
    const char* directory = nullptr;
    LITERT_RETURN_IF_ERROR(
        LrtAppleCoreAiOptionsGetModelCacheDirectory(Get(), &directory));
    return internal::NullSafeStringView(directory);
  }

  /// @brief Sets whether the runtime retains the extracted `.aimodel` bundle on
  /// disk and keeps its specialized `.aimodelx` entry in `AIModelCache.default`
  /// after the model is destroyed. Defaults to false (evict on destroy). See
  /// `LrtAppleCoreAiOptionsSetKeepModelCache` for who cleans up kept bundles.
  Expected<void> SetKeepModelCache(bool keep_model_cache) {
    LITERT_RETURN_IF_ERROR(
        LrtAppleCoreAiOptionsSetKeepModelCache(Get(), keep_model_cache));
    return {};
  }
  Expected<bool> GetKeepModelCache() const {
    bool keep_model_cache = false;
    LITERT_RETURN_IF_ERROR(
        LrtAppleCoreAiOptionsGetKeepModelCache(Get(), &keep_model_cache));
    return keep_model_cache;
  }

  /// @brief Sets whether the runtime advertises its `IOSurface`-backed tensor
  /// buffer type ahead of host memory in the buffer requirements of its
  /// dispatch ops. Defaults to true.
  Expected<void> SetUseRuntimeOwnedBuffers(bool use_runtime_owned_buffers) {
    LITERT_RETURN_IF_ERROR(LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(
        Get(), use_runtime_owned_buffers));
    return {};
  }
  Expected<bool> GetUseRuntimeOwnedBuffers() const {
    bool use_runtime_owned_buffers = true;
    LITERT_RETURN_IF_ERROR(LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(
        Get(), &use_runtime_owned_buffers));
    return use_runtime_owned_buffers;
  }

  /// @brief Sets whether the runtime binds input and output buffers directly
  /// instead of copying them around every inference. Defaults to true.
  Expected<void> SetUseBorrowedIo(bool use_borrowed_io) {
    LITERT_RETURN_IF_ERROR(
        LrtAppleCoreAiOptionsSetUseBorrowedIo(Get(), use_borrowed_io));
    return {};
  }
  Expected<bool> GetUseBorrowedIo() const {
    bool use_borrowed_io = true;
    LITERT_RETURN_IF_ERROR(
        LrtAppleCoreAiOptionsGetUseBorrowedIo(Get(), &use_borrowed_io));
    return use_borrowed_io;
  }

 private:
  std::unique_ptr<LrtAppleCoreAiOptionsT, void (*)(LrtAppleCoreAiOptions)>
      options_;
};

}  // namespace litert::apple_coreai

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_APPLE_COREAI_OPTIONS_H_
