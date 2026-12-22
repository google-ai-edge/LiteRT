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

#include "litert/c/options/litert_weight_streaming_options.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/internal/litert_toml_parser.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

struct LrtWeightStreamingOptions {
  struct Bank {
    std::string group_name;
    std::string path;
    uint64_t offset = 0;
    uint64_t length = 0;
  };

  std::optional<int64_t> device_cache_bytes;
  std::optional<int64_t> host_staging_bytes;
  std::optional<int32_t> io_threads;
  std::optional<LrtWeightStreamingDirectIo> direct_io;
  std::optional<int32_t> watchdog_timeout_ms;
  std::optional<int32_t> heartbeat_period_us;
  std::optional<bool> prefetch_initial_window;
  // In the order the groups were first added.
  std::vector<Bank> banks;
};

namespace {

// The keys of the serialized options: the names of the fields.
constexpr char kDeviceCacheBytes[] = "device_cache_bytes";
constexpr char kHostStagingBytes[] = "host_staging_bytes";
constexpr char kIoThreads[] = "io_threads";
constexpr char kDirectIo[] = "direct_io";
constexpr char kWatchdogTimeoutMs[] = "watchdog_timeout_ms";
constexpr char kHeartbeatPeriodUs[] = "heartbeat_period_us";
constexpr char kPrefetchInitialWindow[] = "prefetch_initial_window";
constexpr char kBankGroupNames[] = "bank_group_names";
constexpr char kBankPaths[] = "bank_paths";
constexpr char kBankOffsets[] = "bank_offsets";
constexpr char kBankLengths[] = "bank_lengths";

constexpr int32_t kMaxIoThreads = 64;

// Whether `text` can be written as a string of the serialized options, which
// have no escape sequences.
bool IsSerializable(absl::string_view text) {
  return text.find_first_of("\"\n\r") == absl::string_view::npos;
}

bool IsValidDirectIo(int64_t value) {
  return value == kLrtWeightStreamingDirectIoAuto ||
         value == kLrtWeightStreamingDirectIoRequired ||
         value == kLrtWeightStreamingDirectIoOff;
}

// Parses a value that must fit `int32_t`.
LiteRtStatus ParseInt32(absl::string_view value, int32_t* out) {
  LITERT_ASSIGN_OR_RETURN(const int64_t parsed,
                          litert::internal::ParseTomlInt(value));
  if (parsed < std::numeric_limits<int32_t>::min() ||
      parsed > std::numeric_limits<int32_t>::max()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *out = static_cast<int32_t>(parsed);
  return kLiteRtStatusOk;
}

// Parses an array of unsigned 64-bit values written as decimal strings.
LiteRtStatus ParseUint64Array(absl::string_view value,
                              std::vector<uint64_t>* out) {
  LITERT_ASSIGN_OR_RETURN(const std::vector<std::string> strings,
                          litert::internal::ParseTomlStringArray(value));
  out->clear();
  out->reserve(strings.size());
  for (const std::string& string : strings) {
    uint64_t parsed = 0;
    if (!absl::SimpleAtoi(string, &parsed)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    out->push_back(parsed);
  }
  return kLiteRtStatusOk;
}

// The bank descriptors as the four parallel arrays that are serialized.
struct BankArrays {
  std::optional<std::vector<std::string>> group_names;
  std::optional<std::vector<std::string>> paths;
  std::optional<std::vector<uint64_t>> offsets;
  std::optional<std::vector<uint64_t>> lengths;
};

// Applies one `key = value` of a payload. Keys that this version does not
// know are ignored, so that a payload of a newer client still parses.
LiteRtStatus ApplyKeyValue(absl::string_view key, absl::string_view value,
                           LrtWeightStreamingOptions* options,
                           BankArrays* banks) {
  if (key == kDeviceCacheBytes) {
    LITERT_ASSIGN_OR_RETURN(const int64_t bytes,
                            litert::internal::ParseTomlInt(value));
    return LrtSetWeightStreamingOptionsDeviceCacheBytes(options, bytes);
  }
  if (key == kHostStagingBytes) {
    LITERT_ASSIGN_OR_RETURN(const int64_t bytes,
                            litert::internal::ParseTomlInt(value));
    return LrtSetWeightStreamingOptionsHostStagingBytes(options, bytes);
  }
  if (key == kIoThreads) {
    int32_t threads = 0;
    LITERT_RETURN_IF_ERROR(ParseInt32(value, &threads));
    return LrtSetWeightStreamingOptionsIoThreads(options, threads);
  }
  if (key == kDirectIo) {
    LITERT_ASSIGN_OR_RETURN(const int64_t mode,
                            litert::internal::ParseTomlInt(value));
    if (!IsValidDirectIo(mode)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    return LrtSetWeightStreamingOptionsDirectIo(
        options, static_cast<LrtWeightStreamingDirectIo>(mode));
  }
  if (key == kWatchdogTimeoutMs) {
    int32_t timeout_ms = 0;
    LITERT_RETURN_IF_ERROR(ParseInt32(value, &timeout_ms));
    return LrtSetWeightStreamingOptionsWatchdogTimeoutMs(options, timeout_ms);
  }
  if (key == kHeartbeatPeriodUs) {
    int32_t period_us = 0;
    LITERT_RETURN_IF_ERROR(ParseInt32(value, &period_us));
    return LrtSetWeightStreamingOptionsHeartbeatPeriodUs(options, period_us);
  }
  if (key == kPrefetchInitialWindow) {
    LITERT_ASSIGN_OR_RETURN(const bool prefetch,
                            litert::internal::ParseTomlBool(value));
    return LrtSetWeightStreamingOptionsPrefetchInitialWindow(options, prefetch);
  }
  if (key == kBankGroupNames) {
    LITERT_ASSIGN_OR_RETURN(banks->group_names,
                            litert::internal::ParseTomlStringArray(value));
    return kLiteRtStatusOk;
  }
  if (key == kBankPaths) {
    LITERT_ASSIGN_OR_RETURN(banks->paths,
                            litert::internal::ParseTomlStringArray(value));
    return kLiteRtStatusOk;
  }
  if (key == kBankOffsets) {
    banks->offsets.emplace();
    return ParseUint64Array(value, &*banks->offsets);
  }
  if (key == kBankLengths) {
    banks->lengths.emplace();
    return ParseUint64Array(value, &*banks->lengths);
  }
  return kLiteRtStatusOk;
}

// Adds the banks of a payload: the four arrays must all be there, or none,
// and have one element per bank.
LiteRtStatus ApplyBanks(const BankArrays& banks,
                        LrtWeightStreamingOptions* options) {
  const bool any = banks.group_names.has_value() || banks.paths.has_value() ||
                   banks.offsets.has_value() || banks.lengths.has_value();
  if (!any) {
    return kLiteRtStatusOk;
  }
  if (!banks.group_names.has_value() || !banks.paths.has_value() ||
      !banks.offsets.has_value() || !banks.lengths.has_value()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t count = banks.group_names->size();
  if (banks.paths->size() != count || banks.offsets->size() != count ||
      banks.lengths->size() != count) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t i = 0; i < count; ++i) {
    LITERT_RETURN_IF_ERROR(LrtAddWeightStreamingOptionsBank(
        options, (*banks.group_names)[i].c_str(), (*banks.paths)[i].c_str(),
        (*banks.offsets)[i], (*banks.lengths)[i]));
  }
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus LrtCreateWeightStreamingOptions(
    LrtWeightStreamingOptions** options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *options = new LrtWeightStreamingOptions();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtCreateWeightStreamingOptionsFromToml(
    const char* toml_payload, LrtWeightStreamingOptions** options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *options = nullptr;
  auto parsed = std::make_unique<LrtWeightStreamingOptions>();
  if (toml_payload != nullptr && toml_payload[0] != '\0') {
    BankArrays banks;
    LITERT_RETURN_IF_ERROR(litert::internal::ParseToml(
        toml_payload,
        [&](absl::string_view key, absl::string_view value) -> LiteRtStatus {
          return ApplyKeyValue(key, value, parsed.get(), &banks);
        }));
    LITERT_RETURN_IF_ERROR(ApplyBanks(banks, parsed.get()));
  }
  *options = parsed.release();
  return kLiteRtStatusOk;
}

void LrtDestroyWeightStreamingOptions(LrtWeightStreamingOptions* options) {
  delete options;
}

LiteRtStatus LrtGetOpaqueWeightStreamingOptionsData(
    const LrtWeightStreamingOptions* options, const char** identifier,
    void** payload, void (**payload_deleter)(void*)) {
  if (options == nullptr || identifier == nullptr || payload == nullptr ||
      payload_deleter == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  litert::internal::OptionsEncoder encoder;
  // 64-bit values are written as decimal strings.
  if (options->device_cache_bytes.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        kDeviceCacheBytes, absl::StrCat(*options->device_cache_bytes)));
  }
  if (options->host_staging_bytes.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        kHostStagingBytes, absl::StrCat(*options->host_staging_bytes)));
  }
  if (options->io_threads.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(kIoThreads, *options->io_threads));
  }
  if (options->direct_io.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt(kDirectIo, static_cast<int>(*options->direct_io)));
  }
  if (options->watchdog_timeout_ms.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt(kWatchdogTimeoutMs, *options->watchdog_timeout_ms));
  }
  if (options->heartbeat_period_us.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt(kHeartbeatPeriodUs, *options->heartbeat_period_us));
  }
  if (options->prefetch_initial_window.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool(
        kPrefetchInitialWindow, *options->prefetch_initial_window));
  }
  if (!options->banks.empty()) {
    std::vector<std::string> group_names;
    std::vector<std::string> paths;
    std::vector<std::string> offsets;
    std::vector<std::string> lengths;
    for (const LrtWeightStreamingOptions::Bank& bank : options->banks) {
      group_names.push_back(bank.group_name);
      paths.push_back(bank.path);
      offsets.push_back(absl::StrCat(bank.offset));
      lengths.push_back(absl::StrCat(bank.length));
    }
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeStringArray(kBankGroupNames, group_names));
    LITERT_RETURN_IF_ERROR(encoder.EncodeStringArray(kBankPaths, paths));
    LITERT_RETURN_IF_ERROR(encoder.EncodeStringArray(kBankOffsets, offsets));
    LITERT_RETURN_IF_ERROR(encoder.EncodeStringArray(kBankLengths, lengths));
  }

  *identifier = LrtGetWeightStreamingOptionsIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);
  return kLiteRtStatusOk;
}

const char* LrtGetWeightStreamingOptionsIdentifier() {
  return "weight_streaming_options_string";
}

LiteRtStatus LrtSetWeightStreamingOptionsDeviceCacheBytes(
    LrtWeightStreamingOptions* options, int64_t device_cache_bytes) {
  if (options == nullptr || device_cache_bytes < 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->device_cache_bytes = device_cache_bytes;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsDeviceCacheBytes(
    const LrtWeightStreamingOptions* options, int64_t* device_cache_bytes) {
  if (options == nullptr || device_cache_bytes == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->device_cache_bytes.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *device_cache_bytes = *options->device_cache_bytes;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetWeightStreamingOptionsHostStagingBytes(
    LrtWeightStreamingOptions* options, int64_t host_staging_bytes) {
  if (options == nullptr || host_staging_bytes < 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->host_staging_bytes = host_staging_bytes;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsHostStagingBytes(
    const LrtWeightStreamingOptions* options, int64_t* host_staging_bytes) {
  if (options == nullptr || host_staging_bytes == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->host_staging_bytes.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *host_staging_bytes = *options->host_staging_bytes;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetWeightStreamingOptionsIoThreads(
    LrtWeightStreamingOptions* options, int32_t io_threads) {
  if (options == nullptr || io_threads < 1 || io_threads > kMaxIoThreads) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->io_threads = io_threads;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsIoThreads(
    const LrtWeightStreamingOptions* options, int32_t* io_threads) {
  if (options == nullptr || io_threads == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->io_threads.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *io_threads = *options->io_threads;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetWeightStreamingOptionsDirectIo(
    LrtWeightStreamingOptions* options, LrtWeightStreamingDirectIo direct_io) {
  if (options == nullptr || !IsValidDirectIo(static_cast<int64_t>(direct_io))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->direct_io = direct_io;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsDirectIo(
    const LrtWeightStreamingOptions* options,
    LrtWeightStreamingDirectIo* direct_io) {
  if (options == nullptr || direct_io == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->direct_io.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *direct_io = *options->direct_io;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetWeightStreamingOptionsWatchdogTimeoutMs(
    LrtWeightStreamingOptions* options, int32_t watchdog_timeout_ms) {
  if (options == nullptr || watchdog_timeout_ms <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->watchdog_timeout_ms = watchdog_timeout_ms;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsWatchdogTimeoutMs(
    const LrtWeightStreamingOptions* options, int32_t* watchdog_timeout_ms) {
  if (options == nullptr || watchdog_timeout_ms == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->watchdog_timeout_ms.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *watchdog_timeout_ms = *options->watchdog_timeout_ms;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetWeightStreamingOptionsHeartbeatPeriodUs(
    LrtWeightStreamingOptions* options, int32_t heartbeat_period_us) {
  if (options == nullptr || heartbeat_period_us <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->heartbeat_period_us = heartbeat_period_us;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsHeartbeatPeriodUs(
    const LrtWeightStreamingOptions* options, int32_t* heartbeat_period_us) {
  if (options == nullptr || heartbeat_period_us == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->heartbeat_period_us.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *heartbeat_period_us = *options->heartbeat_period_us;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetWeightStreamingOptionsPrefetchInitialWindow(
    LrtWeightStreamingOptions* options, bool prefetch_initial_window) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->prefetch_initial_window = prefetch_initial_window;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsPrefetchInitialWindow(
    const LrtWeightStreamingOptions* options, bool* prefetch_initial_window) {
  if (options == nullptr || prefetch_initial_window == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->prefetch_initial_window.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *prefetch_initial_window = *options->prefetch_initial_window;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtAddWeightStreamingOptionsBank(
    LrtWeightStreamingOptions* options, const char* group_name,
    const char* path, uint64_t offset, uint64_t length) {
  if (options == nullptr || group_name == nullptr || path == nullptr ||
      group_name[0] == '\0' || path[0] == '\0') {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!IsSerializable(group_name) || !IsSerializable(path)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // The end of the bank must be an offset as well.
  if (length > std::numeric_limits<uint64_t>::max() - offset) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (LrtWeightStreamingOptions::Bank& bank : options->banks) {
    if (bank.group_name == group_name) {
      bank.path = path;
      bank.offset = offset;
      bank.length = length;
      return kLiteRtStatusOk;
    }
  }
  LrtWeightStreamingOptions::Bank bank;
  bank.group_name = group_name;
  bank.path = path;
  bank.offset = offset;
  bank.length = length;
  options->banks.push_back(std::move(bank));
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetNumWeightStreamingOptionsBanks(
    const LrtWeightStreamingOptions* options, int* num_banks) {
  if (options == nullptr || num_banks == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_banks = static_cast<int>(options->banks.size());
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetWeightStreamingOptionsBank(
    const LrtWeightStreamingOptions* options, int index,
    const char** group_name, const char** path, uint64_t* offset,
    uint64_t* length) {
  if (options == nullptr || group_name == nullptr || path == nullptr ||
      offset == nullptr || length == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (index < 0 || static_cast<size_t>(index) >= options->banks.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  const LrtWeightStreamingOptions::Bank& bank = options->banks[index];
  *group_name = bank.group_name.c_str();
  *path = bank.path.c_str();
  *offset = bank.offset;
  *length = bank.length;
  return kLiteRtStatusOk;
}
