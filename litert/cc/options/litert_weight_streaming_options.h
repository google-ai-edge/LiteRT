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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_WEIGHT_STREAMING_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_WEIGHT_STREAMING_OPTIONS_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_concrete_options_base.h"

namespace litert {

/// @brief The C++ wrapper for the weight streaming options: how a compiled
/// model streams the weights that it does not keep resident (banks of expert
/// records that a backend reads from storage while the model runs).
///
/// Configure them through `litert::Options`:
///
/// @code
///   LITERT_ASSIGN_OR_RETURN(
///       auto& streaming,
///       options.GetOptions<litert::WeightStreamingOptions>());
///   LITERT_RETURN_IF_ERROR(streaming.SetIoThreads(2));
/// @endcode
///
/// A getter returns `kLiteRtStatusErrorNotFound` for a field that was never
/// set; what a backend does then is described at the setter of the C API
/// (litert/c/options/litert_weight_streaming_options.h).
///
/// These are runtime settings: they do not change what a model compiles to.
class WeightStreamingOptions : public ConcreteOptionsBase {
 public:
  /// @brief Whether streamed weights are read with direct I/O.
  enum class DirectIo : int {
    /// Direct I/O when the file and its offsets allow, buffered otherwise.
    kAuto = kLrtWeightStreamingDirectIoAuto,
    /// Fail model creation if direct I/O is not available.
    kRequired = kLrtWeightStreamingDirectIoRequired,
    /// Always buffered positional reads.
    kOff = kLrtWeightStreamingDirectIoOff,
  };

  /// @brief Where the external buffer group `group_name` is: bytes
  /// [offset, offset + length) of the file `path`; length 0 means to the end
  /// of the file.
  struct Bank {
    std::string group_name;
    std::string path;
    uint64_t offset = 0;
    uint64_t length = 0;
  };

  /// @brief Creates options with every field unset.
  static Expected<WeightStreamingOptions> Create() {
    LrtWeightStreamingOptions* options = nullptr;
    LITERT_RETURN_IF_ERROR(LrtCreateWeightStreamingOptions(&options));
    return WeightStreamingOptions(options);
  }

  /// @brief Creates options from a serialized payload, as a consumer of the
  /// opaque options does. Null and "" give options with every field unset.
  static Expected<WeightStreamingOptions> CreateFromToml(
      const char* toml_payload) {
    LrtWeightStreamingOptions* options = nullptr;
    LITERT_RETURN_IF_ERROR(
        LrtCreateWeightStreamingOptionsFromToml(toml_payload, &options));
    return WeightStreamingOptions(options);
  }

  /// @brief Device memory for resident experts, in bytes. 0: none.
  Expected<void> SetDeviceCacheBytes(int64_t device_cache_bytes) {
    LITERT_RETURN_IF_ERROR(LrtSetWeightStreamingOptionsDeviceCacheBytes(
        options_.get(), device_cache_bytes));
    return {};
  }
  Expected<int64_t> GetDeviceCacheBytes() const {
    int64_t device_cache_bytes = 0;
    LITERT_RETURN_IF_ERROR(LrtGetWeightStreamingOptionsDeviceCacheBytes(
        options_.get(), &device_cache_bytes));
    return device_cache_bytes;
  }

  /// @brief Host memory in which records are staged for the device, in bytes.
  Expected<void> SetHostStagingBytes(int64_t host_staging_bytes) {
    LITERT_RETURN_IF_ERROR(LrtSetWeightStreamingOptionsHostStagingBytes(
        options_.get(), host_staging_bytes));
    return {};
  }
  Expected<int64_t> GetHostStagingBytes() const {
    int64_t host_staging_bytes = 0;
    LITERT_RETURN_IF_ERROR(LrtGetWeightStreamingOptionsHostStagingBytes(
        options_.get(), &host_staging_bytes));
    return host_staging_bytes;
  }

  /// @brief Threads that read from storage, 1 to 64.
  Expected<void> SetIoThreads(int32_t io_threads) {
    LITERT_RETURN_IF_ERROR(
        LrtSetWeightStreamingOptionsIoThreads(options_.get(), io_threads));
    return {};
  }
  Expected<int32_t> GetIoThreads() const {
    int32_t io_threads = 0;
    LITERT_RETURN_IF_ERROR(
        LrtGetWeightStreamingOptionsIoThreads(options_.get(), &io_threads));
    return io_threads;
  }

  /// @brief Direct I/O.
  Expected<void> SetDirectIo(DirectIo direct_io) {
    LITERT_RETURN_IF_ERROR(LrtSetWeightStreamingOptionsDirectIo(
        options_.get(), static_cast<LrtWeightStreamingDirectIo>(direct_io)));
    return {};
  }
  Expected<DirectIo> GetDirectIo() const {
    LrtWeightStreamingDirectIo direct_io = kLrtWeightStreamingDirectIoAuto;
    LITERT_RETURN_IF_ERROR(
        LrtGetWeightStreamingOptionsDirectIo(options_.get(), &direct_io));
    return static_cast<DirectIo>(direct_io);
  }

  /// @brief The longest that a device may wait for a record before the step
  /// fails, in milliseconds.
  Expected<void> SetWatchdogTimeoutMs(int32_t watchdog_timeout_ms) {
    LITERT_RETURN_IF_ERROR(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(
        options_.get(), watchdog_timeout_ms));
    return {};
  }
  Expected<int32_t> GetWatchdogTimeoutMs() const {
    int32_t watchdog_timeout_ms = 0;
    LITERT_RETURN_IF_ERROR(LrtGetWeightStreamingOptionsWatchdogTimeoutMs(
        options_.get(), &watchdog_timeout_ms));
    return watchdog_timeout_ms;
  }

  /// @brief The period of the host's liveness heartbeat, in microseconds.
  Expected<void> SetHeartbeatPeriodUs(int32_t heartbeat_period_us) {
    LITERT_RETURN_IF_ERROR(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(
        options_.get(), heartbeat_period_us));
    return {};
  }
  Expected<int32_t> GetHeartbeatPeriodUs() const {
    int32_t heartbeat_period_us = 0;
    LITERT_RETURN_IF_ERROR(LrtGetWeightStreamingOptionsHeartbeatPeriodUs(
        options_.get(), &heartbeat_period_us));
    return heartbeat_period_us;
  }

  /// @brief Whether the initial window of every routed group is loaded when
  /// the model is created.
  Expected<void> SetPrefetchInitialWindow(bool prefetch_initial_window) {
    LITERT_RETURN_IF_ERROR(LrtSetWeightStreamingOptionsPrefetchInitialWindow(
        options_.get(), prefetch_initial_window));
    return {};
  }
  Expected<bool> GetPrefetchInitialWindow() const {
    bool prefetch_initial_window = false;
    LITERT_RETURN_IF_ERROR(LrtGetWeightStreamingOptionsPrefetchInitialWindow(
        options_.get(), &prefetch_initial_window));
    return prefetch_initial_window;
  }

  /// @brief Tells where an external buffer group is, for a bank that the
  /// model's weight loader cannot locate, or to override it. Adding a group
  /// again replaces its descriptor.
  Expected<void> AddBank(const std::string& group_name, const std::string& path,
                         uint64_t offset = 0, uint64_t length = 0) {
    LITERT_RETURN_IF_ERROR(LrtAddWeightStreamingOptionsBank(
        options_.get(), group_name.c_str(), path.c_str(), offset, length));
    return {};
  }

  /// @brief The bank descriptors, in the order the groups were first added.
  Expected<std::vector<Bank>> GetBanks() const {
    int num_banks = 0;
    LITERT_RETURN_IF_ERROR(
        LrtGetNumWeightStreamingOptionsBanks(options_.get(), &num_banks));
    std::vector<Bank> banks;
    banks.reserve(num_banks);
    for (int i = 0; i < num_banks; ++i) {
      const char* group_name = nullptr;
      const char* path = nullptr;
      Bank bank;
      LITERT_RETURN_IF_ERROR(LrtGetWeightStreamingOptionsBank(
          options_.get(), i, &group_name, &path, &bank.offset, &bank.length));
      bank.group_name = group_name;
      bank.path = path;
      banks.push_back(std::move(bank));
    }
    return banks;
  }

  /// @brief Gets the underlying C options object.
  LrtWeightStreamingOptions* Get() { return options_.get(); }

  /// @brief Gets the underlying C options object.
  const LrtWeightStreamingOptions* Get() const { return options_.get(); }

  static const char* Discriminator() {
    return LrtGetWeightStreamingOptionsIdentifier();
  }

  LiteRtStatus GetOpaqueOptionsData(
      const char** identifier, void** payload,
      void (**payload_deleter)(void*)) const override {
    return LrtGetOpaqueWeightStreamingOptionsData(Get(), identifier, payload,
                                                  payload_deleter);
  }

 private:
  explicit WeightStreamingOptions(LrtWeightStreamingOptions* options)
      : options_(options) {}

  struct Deleter {
    void operator()(LrtWeightStreamingOptions* ptr) const {
      LrtDestroyWeightStreamingOptions(ptr);
    }
  };
  std::unique_ptr<LrtWeightStreamingOptions, Deleter> options_;
};

}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_WEIGHT_STREAMING_OPTIONS_H_
