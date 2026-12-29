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

#include "litert/vendors/nvidia/dispatch/moe_stream_options.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/stream_packing.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::DirectIoMode;

constexpr char kEnvDeviceCacheMb[] = "LITERT_NVIDIA_MOE_STREAM_DEVICE_CACHE_MB";
constexpr char kEnvHostStagingMb[] = "LITERT_NVIDIA_MOE_STREAM_HOST_STAGING_MB";
constexpr char kEnvIoThreads[] = "LITERT_NVIDIA_MOE_STREAM_IO_THREADS";
constexpr char kEnvDirectIo[] = "LITERT_NVIDIA_MOE_STREAM_DIRECT_IO";
constexpr char kEnvWatchdogMs[] = "LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS";
constexpr char kEnvHostRingOnly[] = "LITERT_NVIDIA_MOE_STREAM_HOST_RING_ONLY";

constexpr int32_t kMinIoThreads = 1;
constexpr int32_t kMaxIoThreads = 64;

struct ScopedWeightStreamingOptions {
  LrtWeightStreamingOptions* ptr = nullptr;
  ~ScopedWeightStreamingOptions() {
    if (ptr != nullptr) {
      LrtDestroyWeightStreamingOptions(ptr);
    }
  }
};

Expected<DirectIoMode> ConvertDirectIo(LrtWeightStreamingDirectIo mode) {
  switch (mode) {
    case kLrtWeightStreamingDirectIoAuto:
      return DirectIoMode::kAuto;
    case kLrtWeightStreamingDirectIoRequired:
      return DirectIoMode::kRequired;
    case kLrtWeightStreamingDirectIoOff:
      return DirectIoMode::kOff;
  }
  return Error(kLiteRtStatusErrorInvalidArgument,
               "Invalid LrtWeightStreamingDirectIo value");
}

Expected<int64_t> ParseStrictInt64(const char* name, const char* value) {
  if (value == nullptr || value[0] == '\0') {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 std::string("Empty integer value for ") + name);
  }
  errno = 0;
  char* end = nullptr;
  const long long parsed = std::strtoll(value, &end, 10);
  if (errno == ERANGE || end == value || end == nullptr || *end != '\0') {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 std::string("Invalid integer value for ") + name + ": '" +
                     value + "'");
  }
  return static_cast<int64_t>(parsed);
}

Expected<LiteRtOpaqueOptions> GetOpaqueOptionsChain(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  if (options == nullptr || runtime_context == nullptr ||
      runtime_context->get_opaque_options == nullptr ||
      runtime_context->find_opaque_options_data == nullptr) {
    return static_cast<LiteRtOpaqueOptions>(nullptr);
  }
  LiteRtOpaqueOptions opaque = nullptr;
  const LiteRtStatus status =
      runtime_context->get_opaque_options(options, &opaque);
  if (status != kLiteRtStatusOk) {
    return Error(status, "Failed to read opaque options from LiteRtOptions");
  }
  return opaque;
}

Expected<bool> ParseWeightStreamingOptionsNode(
    const LiteRtRuntimeContext* runtime_context, LiteRtOpaqueOptions opaque,
    ScopedWeightStreamingOptions* out) {
  if (opaque == nullptr) return false;
  void* payload = nullptr;
  const LiteRtStatus find_status = runtime_context->find_opaque_options_data(
      opaque, LrtGetWeightStreamingOptionsIdentifier(), &payload);
  if (find_status == kLiteRtStatusErrorNotFound) return false;
  if (find_status != kLiteRtStatusOk) {
    return Error(find_status, "Failed to query weight streaming opaque node");
  }
  if (payload == nullptr) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Weight streaming opaque options payload is null");
  }
  const LiteRtStatus parse_status = LrtCreateWeightStreamingOptionsFromToml(
      static_cast<const char*>(payload), &out->ptr);
  if (parse_status != kLiteRtStatusOk || out->ptr == nullptr) {
    return Error(parse_status != kLiteRtStatusOk
                     ? parse_status
                     : kLiteRtStatusErrorInvalidArgument,
                 "Failed to parse weight streaming options TOML");
  }
  return true;
}

Expected<void> ApplyWeightStreamingOptions(
    const LrtWeightStreamingOptions* opts, MoeStreamParsedConfig* out) {
  int64_t device_cache_bytes = 0;
  LiteRtStatus st = LrtGetWeightStreamingOptionsDeviceCacheBytes(
      opts, &device_cache_bytes);
  if (st == kLiteRtStatusOk) {
    if (device_cache_bytes < 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "device_cache_bytes must be >= 0");
    }
    out->session_config.device_cache_bytes = device_cache_bytes;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read device_cache_bytes");
  }

  int64_t host_staging_bytes = 0;
  st = LrtGetWeightStreamingOptionsHostStagingBytes(opts, &host_staging_bytes);
  if (st == kLiteRtStatusOk) {
    if (host_staging_bytes < 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "host_staging_bytes must be >= 0");
    }
    out->session_config.host_staging_bytes = host_staging_bytes;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read host_staging_bytes");
  }

  int32_t io_threads = 0;
  st = LrtGetWeightStreamingOptionsIoThreads(opts, &io_threads);
  if (st == kLiteRtStatusOk) {
    if (io_threads < kMinIoThreads || io_threads > kMaxIoThreads) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "io_threads must be in [1, 64]");
    }
    out->session_config.io_threads = io_threads;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read io_threads");
  }

  LrtWeightStreamingDirectIo direct_io = kLrtWeightStreamingDirectIoAuto;
  st = LrtGetWeightStreamingOptionsDirectIo(opts, &direct_io);
  if (st == kLiteRtStatusOk) {
    LITERT_ASSIGN_OR_RETURN(out->direct_io, ConvertDirectIo(direct_io));
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read direct_io");
  }

  int32_t watchdog_ms = 0;
  st = LrtGetWeightStreamingOptionsWatchdogTimeoutMs(opts, &watchdog_ms);
  if (st == kLiteRtStatusOk) {
    if (watchdog_ms <= 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "watchdog_timeout_ms must be > 0");
    }
    out->session_config.watchdog_timeout_ms = watchdog_ms;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read watchdog_timeout_ms");
  }

  int32_t heartbeat_us = 0;
  st = LrtGetWeightStreamingOptionsHeartbeatPeriodUs(opts, &heartbeat_us);
  if (st == kLiteRtStatusOk) {
    if (heartbeat_us <= 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "heartbeat_period_us must be > 0");
    }
    out->session_config.heartbeat_period_us = heartbeat_us;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read heartbeat_period_us");
  }

  bool prefetch_initial = true;
  st = LrtGetWeightStreamingOptionsPrefetchInitialWindow(opts,
                                                         &prefetch_initial);
  if (st == kLiteRtStatusOk) {
    out->session_config.prefetch_initial_window = prefetch_initial;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read prefetch_initial_window");
  }

  int num_banks = 0;
  st = LrtGetNumWeightStreamingOptionsBanks(opts, &num_banks);
  if (st != kLiteRtStatusOk) {
    return Error(st, "Failed to read weight streaming bank count");
  }
  out->option_banks.reserve(static_cast<size_t>(num_banks));
  for (int i = 0; i < num_banks; ++i) {
    const char* group_name = nullptr;
    const char* path = nullptr;
    uint64_t offset = 0;
    uint64_t length = 0;
    st = LrtGetWeightStreamingOptionsBank(opts, i, &group_name, &path, &offset,
                                          &length);
    if (st != kLiteRtStatusOk || group_name == nullptr || path == nullptr) {
      return Error(st != kLiteRtStatusOk ? st : kLiteRtStatusErrorInvalidArgument,
                   "Failed to read weight streaming bank descriptor");
    }
    out->option_banks.push_back(
        MoeStreamOptionBank{group_name, path, offset, length});
  }
  return {};
}

Expected<void> ParseStreamSourcesNode(
    const LiteRtRuntimeContext* runtime_context, LiteRtOpaqueOptions opaque,
    MoeStreamParsedConfig* out) {
  if (opaque == nullptr) return {};
  void* payload = nullptr;
  const LiteRtStatus find_status = runtime_context->find_opaque_options_data(
      opaque, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &payload);
  if (find_status == kLiteRtStatusErrorNotFound) return {};
  if (find_status != kLiteRtStatusOk) {
    return Error(find_status, "Failed to query weight stream sources node");
  }
  if (payload == nullptr) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Weight stream sources payload is null");
  }

  const auto* table = static_cast<const LiteRtWeightStreamSources*>(payload);
  if (!LITERT_ABI_IS_COMPATIBLE(table, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                0) ||
      table->abi_header.struct_size < sizeof(LiteRtWeightStreamSources)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Incompatible LiteRtWeightStreamSources ABI header");
  }
  if (table->num_sources > 0 &&
      (table->sources == nullptr ||
       table->source_struct_size < sizeof(LiteRtWeightStreamSource))) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Malformed LiteRtWeightStreamSources array or struct size");
  }

  out->has_stream_sources = true;
  for (uint32_t i = 0; i < table->num_sources; ++i) {
    const LiteRtWeightStreamSource* src = LiteRtGetWeightStreamSource(table, i);
    if (src == nullptr ||
        !LITERT_ABI_IS_COMPATIBLE(src, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                  0) ||
        src->abi_header.struct_size < sizeof(LiteRtWeightStreamSource) ||
        table->source_struct_size < src->abi_header.struct_size) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Incompatible LiteRtWeightStreamSource entry ABI header");
    }
    if (src->packing == nullptr || src->group_name == nullptr ||
        src->path == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null string field in LiteRtWeightStreamSource");
    }
    if (src->length == 0 ||
        src->file_offset >
            std::numeric_limits<uint64_t>::max() - src->length) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid range in LiteRtWeightStreamSource for group " +
                       std::string(src->group_name));
    }

    MoeStreamBankSource entry;
    entry.external_buffer_id = src->external_buffer_id;
    entry.packing = src->packing;
    entry.group_name = src->group_name;
    entry.group_offset = src->group_offset;
    entry.length = src->length;
    entry.file_offset = src->file_offset;
    entry.flags = src->flags;
    entry.path = src->path;

#ifdef _WIN32
    if (src->os_file_handle != nullptr) {
      HANDLE dup = nullptr;
      if (!DuplicateHandle(GetCurrentProcess(),
                           static_cast<HANDLE>(src->os_file_handle),
                           GetCurrentProcess(), &dup, 0, FALSE,
                           DUPLICATE_SAME_ACCESS)) {
        return Error(
            kLiteRtStatusErrorFileIO,
            "DuplicateHandle failed for weight stream source group " +
                entry.group_name);
      }
      entry.os_file_handle = static_cast<void*>(dup);
    }
    if (entry.os_file_handle == nullptr && entry.path.empty()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Weight stream source has neither handle nor path for group " +
                       entry.group_name);
    }
#else
    if (src->fd >= 0) {
      const int dup_fd = fcntl(src->fd, F_DUPFD_CLOEXEC, 0);
      if (dup_fd < 0) {
        return Error(kLiteRtStatusErrorFileIO,
                     "Failed to duplicate fd for weight stream source group " +
                         entry.group_name + ": " + std::strerror(errno));
      }
      entry.fd = dup_fd;
    }
    if (entry.fd < 0 && entry.path.empty()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Weight stream source has neither fd nor path for group " +
                       entry.group_name);
    }
#endif

    auto [it, inserted] =
        out->sources.emplace(entry.external_buffer_id, std::move(entry));
    if (!inserted) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Duplicate external_buffer_id " +
                       std::to_string(src->external_buffer_id) +
                       " in LiteRtWeightStreamSources");
    }
  }
  return {};
}

Expected<void> ApplyEnvOverrides(const MoeStreamEnvLookup& env_lookup,
                                 MoeStreamParsedConfig* out) {
  auto lookup = [&](const char* name) -> const char* {
    const char* v = env_lookup ? env_lookup(name) : std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? v : nullptr;
  };

  constexpr int64_t kMaxMb = std::numeric_limits<int64_t>::max() >> 20;

  if (const char* v = lookup(kEnvDeviceCacheMb)) {
    LITERT_ASSIGN_OR_RETURN(const int64_t mb,
                            ParseStrictInt64(kEnvDeviceCacheMb, v));
    if (mb < 0 || mb > kMaxMb) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kEnvDeviceCacheMb) + " out of range: " + v);
    }
    out->session_config.device_cache_bytes = mb << 20;
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kEnvDeviceCacheMb, v);
  }

  if (const char* v = lookup(kEnvHostStagingMb)) {
    LITERT_ASSIGN_OR_RETURN(const int64_t mb,
                            ParseStrictInt64(kEnvHostStagingMb, v));
    if (mb < 0 || mb > kMaxMb) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kEnvHostStagingMb) + " out of range: " + v);
    }
    out->session_config.host_staging_bytes = mb << 20;
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kEnvHostStagingMb, v);
  }

  if (const char* v = lookup(kEnvIoThreads)) {
    LITERT_ASSIGN_OR_RETURN(const int64_t threads,
                            ParseStrictInt64(kEnvIoThreads, v));
    if (threads < kMinIoThreads || threads > kMaxIoThreads) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kEnvIoThreads) +
                       " must be in [1, 64], got: " + v);
    }
    out->session_config.io_threads = static_cast<int32_t>(threads);
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kEnvIoThreads, v);
  }

  if (const char* v = lookup(kEnvDirectIo)) {
    if (std::strcmp(v, "0") == 0) {
      out->direct_io = DirectIoMode::kOff;
    } else if (std::strcmp(v, "1") == 0) {
      out->direct_io = DirectIoMode::kRequired;
    } else if (std::strcmp(v, "auto") == 0) {
      out->direct_io = DirectIoMode::kAuto;
    } else {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kEnvDirectIo) +
                       " must be 0, 1, or auto, got: " + v);
    }
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kEnvDirectIo, v);
  }

  if (const char* v = lookup(kEnvWatchdogMs)) {
    LITERT_ASSIGN_OR_RETURN(const int64_t ms,
                            ParseStrictInt64(kEnvWatchdogMs, v));
    if (ms <= 0 || ms > std::numeric_limits<int32_t>::max()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kEnvWatchdogMs) + " must be > 0, got: " + v);
    }
    out->session_config.watchdog_timeout_ms = static_cast<int32_t>(ms);
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kEnvWatchdogMs, v);
  }

  if (const char* v = lookup(kEnvHostRingOnly)) {
    if (std::strcmp(v, "1") == 0) {
      out->session_config.host_ring_only = true;
    } else if (std::strcmp(v, "0") == 0) {
      out->session_config.host_ring_only = false;
    } else {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kEnvHostRingOnly) + " must be 0 or 1, got: " +
                       v);
    }
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kEnvHostRingOnly, v);
  }

  if (const char* v = lookup(kMoeStreamEnvSkipScaleCheck)) {
    if (std::strcmp(v, "1") == 0) {
      out->skip_scale_check = true;
    } else if (std::strcmp(v, "0") == 0) {
      out->skip_scale_check = false;
    } else {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kMoeStreamEnvSkipScaleCheck) +
                       " must be 0 or 1, got: " + v);
    }
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kMoeStreamEnvSkipScaleCheck, v);
  }

  if (const char* v = lookup(kMoeStreamEnvHostVictimSlots)) {
    LITERT_ASSIGN_OR_RETURN(
        const int64_t slots,
        ParseStrictInt64(kMoeStreamEnvHostVictimSlots, v));
    if (slots < 0 || slots > std::numeric_limits<int32_t>::max()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kMoeStreamEnvHostVictimSlots) +
                       " must be >= 0, got: " + v);
    }
    out->session_config.host_victim_slots = static_cast<int32_t>(slots);
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kMoeStreamEnvHostVictimSlots, v);
  }

  if (const char* v = lookup(kMoeStreamEnvDeviceVictimSlots)) {
    LITERT_ASSIGN_OR_RETURN(
        const int64_t slots,
        ParseStrictInt64(kMoeStreamEnvDeviceVictimSlots, v));
    if (slots < 0 || slots > std::numeric_limits<int32_t>::max()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kMoeStreamEnvDeviceVictimSlots) +
                       " must be >= 0, got: " + v);
    }
    out->session_config.device_victim_slots = static_cast<int32_t>(slots);
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kMoeStreamEnvDeviceVictimSlots, v);
  }

  if (const char* v = lookup(kMoeStreamEnvInlineFills)) {
    LITERT_ASSIGN_OR_RETURN(const int64_t limit,
                            ParseStrictInt64(kMoeStreamEnvInlineFills, v));
    if (limit < 0 || limit > moe_cache::kMaxFills) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kMoeStreamEnvInlineFills) + " must be in [0, " +
                       std::to_string(moe_cache::kMaxFills) + "], got: " + v);
    }
    out->inline_fill_max = static_cast<int32_t>(limit);
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kMoeStreamEnvInlineFills, v);
  }

  auto parse_bool_env = [&](const char* name, bool* target) -> Expected<void> {
    if (const char* v = lookup(name)) {
      if (std::strcmp(v, "1") == 0) {
        *target = true;
      } else if (std::strcmp(v, "0") == 0) {
        *target = false;
      } else {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     std::string(name) + " must be 0 or 1, got: " + v);
      }
      out->env_override_applied = true;
      LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
                 name, v);
    }
    return {};
  };
  LITERT_RETURN_IF_ERROR(parse_bool_env(kMoeStreamEnvTwoPass, &out->two_pass));
  LITERT_RETURN_IF_ERROR(
      parse_bool_env(kMoeStreamEnvBorrow, &out->borrow_activation_arena));
  LITERT_RETURN_IF_ERROR(
      parse_bool_env(kMoeStreamEnvPinInPlace, &out->pin_in_place));
  LITERT_RETURN_IF_ERROR(
      parse_bool_env(kMoeStreamEnvLogMetrics, &out->log_metrics));

  // An integer in [low, high], or an error that names the variable.
  auto parse_int_env = [&](const char* name, int64_t low, int64_t high,
                           int64_t* target) -> Expected<bool> {
    const char* v = lookup(name);
    if (v == nullptr) return false;
    LITERT_ASSIGN_OR_RETURN(const int64_t value, ParseStrictInt64(name, v));
    if (value < low || value > high) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(name) + " must be in [" + std::to_string(low) +
                       ", " + std::to_string(high) + "], got: " + v);
    }
    *target = value;
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               name, v);
    return true;
  };
  int64_t ring_mb = 0, granule_kb = 0, chunk_mb = 0;
  LITERT_ASSIGN_OR_RETURN(
      const bool has_ring,
      parse_int_env(kMoeStreamEnvRingMb, 1, 4096, &ring_mb));
  if (has_ring) out->session_config.cache_ring_bytes = ring_mb << 20;
  LITERT_ASSIGN_OR_RETURN(
      const bool has_granule,
      parse_int_env(kMoeStreamEnvRingGranuleKb,
                    kMoeStreamMinCacheRingGranuleBytes >> 10,
                    kMoeStreamMaxCacheRingGranuleBytes >> 10, &granule_kb));
  if (has_granule) {
    if ((granule_kb & (granule_kb - 1)) != 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kMoeStreamEnvRingGranuleKb) +
                       " must be a power of two, got: " +
                       std::to_string(granule_kb));
    }
    out->session_config.cache_ring_granule_bytes =
        static_cast<int32_t>(granule_kb << 10);
  }
  LITERT_ASSIGN_OR_RETURN(
      const bool has_chunk,
      parse_int_env(kMoeStreamEnvHostChunkMb, 1, 4096, &chunk_mb));
  if (has_chunk) out->session_config.cache_host_chunk_bytes = chunk_mb << 20;
  int64_t duty_pct = 0;
  LITERT_ASSIGN_OR_RETURN(
      const bool has_duty,
      parse_int_env(kMoeStreamEnvHostGrowDutyPct, 1, 100, &duty_pct));
  if (has_duty) {
    out->session_config.cache_host_grow_duty_pct =
        static_cast<int32_t>(duty_pct);
  }
  int64_t fill_ctas = 0;
  LITERT_ASSIGN_OR_RETURN(
      const bool has_fill_ctas,
      parse_int_env(kMoeStreamEnvFillCtas, 1, moe_cache::kMaxFillCtas,
                    &fill_ctas));
  if (has_fill_ctas) {
    out->fill_ctas = static_cast<int32_t>(fill_ctas);
  }

  if (const char* v = lookup(kMoeStreamEnvDeviceReserveMb)) {
    LITERT_ASSIGN_OR_RETURN(const int64_t mb,
                            ParseStrictInt64(kMoeStreamEnvDeviceReserveMb, v));
    if (mb < 0 || mb > kMaxMb) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(kMoeStreamEnvDeviceReserveMb) +
                       " out of range: " + v);
    }
    const uint64_t bytes = static_cast<uint64_t>(mb) << 20;
    out->device_reserve_bytes = std::max<uint64_t>(512ull << 20, bytes);
    out->env_override_applied = true;
    LITERT_LOG(LITERT_INFO, "NVIDIA MoE stream env override %s=%s applied",
               kMoeStreamEnvDeviceReserveMb, v);
  }

  return {};
}

}  // namespace

bool MoeStreamValidatesScales(const MoeStreamParsedConfig& config,
                              const MoeStreamBankSource& source) {
  return !config.skip_scale_check &&
         source.packing != weight_loader::streaming::kMoeExpertRecordsPackingV1;
}

MoeStreamBankSource::~MoeStreamBankSource() { CloseOwnedHandle(); }

MoeStreamBankSource::MoeStreamBankSource(MoeStreamBankSource&& other) noexcept
    : external_buffer_id(other.external_buffer_id),
      packing(std::move(other.packing)),
      group_name(std::move(other.group_name)),
      group_offset(other.group_offset),
      length(other.length),
      file_offset(other.file_offset),
      flags(other.flags),
      path(std::move(other.path)),
      fd(other.fd),
      os_file_handle(other.os_file_handle) {
  other.fd = -1;
  other.os_file_handle = nullptr;
}

MoeStreamBankSource& MoeStreamBankSource::operator=(
    MoeStreamBankSource&& other) noexcept {
  if (this != &other) {
    CloseOwnedHandle();
    external_buffer_id = other.external_buffer_id;
    packing = std::move(other.packing);
    group_name = std::move(other.group_name);
    group_offset = other.group_offset;
    length = other.length;
    file_offset = other.file_offset;
    flags = other.flags;
    path = std::move(other.path);
    fd = other.fd;
    os_file_handle = other.os_file_handle;
    other.fd = -1;
    other.os_file_handle = nullptr;
  }
  return *this;
}

void MoeStreamBankSource::CloseOwnedHandle() noexcept {
#ifdef _WIN32
  if (os_file_handle != nullptr) {
    CloseHandle(static_cast<HANDLE>(os_file_handle));
    os_file_handle = nullptr;
  }
#else
  if (fd >= 0) {
    close(fd);
    fd = -1;
  }
#endif
}

Expected<MoeStreamParsedConfig> ParseMoeStreamConfigWithEnvForTest(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    MoeStreamEnvLookup env_lookup) {
  MoeStreamParsedConfig config;
  LITERT_ASSIGN_OR_RETURN(LiteRtOpaqueOptions opaque,
                          GetOpaqueOptionsChain(runtime_context, options));
  if (opaque != nullptr) {
    ScopedWeightStreamingOptions parsed_opts;
    LITERT_ASSIGN_OR_RETURN(
        const bool has_opts,
        ParseWeightStreamingOptionsNode(runtime_context, opaque, &parsed_opts));
    if (has_opts) {
      config.has_streaming_options = true;
      LITERT_RETURN_IF_ERROR(
          ApplyWeightStreamingOptions(parsed_opts.ptr, &config));
    }
    LITERT_RETURN_IF_ERROR(
        ParseStreamSourcesNode(runtime_context, opaque, &config));
  }
  LITERT_RETURN_IF_ERROR(ApplyEnvOverrides(env_lookup, &config));
  return config;
}

Expected<MoeStreamParsedConfig> ParseMoeStreamConfig(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  return ParseMoeStreamConfigWithEnvForTest(runtime_context, options, nullptr);
}

Expected<MoeStreamDynamicOptions> ParseMoeStreamDynamicOptions(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  MoeStreamDynamicOptions out;
  LITERT_ASSIGN_OR_RETURN(LiteRtOpaqueOptions opaque,
                          GetOpaqueOptionsChain(runtime_context, options));
  if (opaque == nullptr) return out;

  ScopedWeightStreamingOptions parsed_opts;
  LITERT_ASSIGN_OR_RETURN(
      const bool has_opts,
      ParseWeightStreamingOptionsNode(runtime_context, opaque, &parsed_opts));
  if (!has_opts) return out;

  int32_t watchdog_ms = 0;
  LiteRtStatus st = LrtGetWeightStreamingOptionsWatchdogTimeoutMs(
      parsed_opts.ptr, &watchdog_ms);
  if (st == kLiteRtStatusOk) {
    if (watchdog_ms <= 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "watchdog_timeout_ms must be > 0");
    }
    out.has_watchdog_timeout_ms = true;
    out.watchdog_timeout_ms = watchdog_ms;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read dynamic watchdog_timeout_ms");
  }

  int32_t heartbeat_us = 0;
  st = LrtGetWeightStreamingOptionsHeartbeatPeriodUs(parsed_opts.ptr,
                                                     &heartbeat_us);
  if (st == kLiteRtStatusOk) {
    if (heartbeat_us <= 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "heartbeat_period_us must be > 0");
    }
    out.has_heartbeat_period_us = true;
    out.heartbeat_period_us = heartbeat_us;
  } else if (st != kLiteRtStatusErrorNotFound) {
    return Error(st, "Failed to read dynamic heartbeat_period_us");
  }

  // Detect any static fields so the caller can log once and ignore them.
  int64_t unused_i64 = 0;
  int32_t unused_i32 = 0;
  bool unused_bool = false;
  LrtWeightStreamingDirectIo unused_dio = kLrtWeightStreamingDirectIoAuto;
  int num_banks = 0;
  if (LrtGetWeightStreamingOptionsDeviceCacheBytes(parsed_opts.ptr,
                                                   &unused_i64) ==
          kLiteRtStatusOk ||
      LrtGetWeightStreamingOptionsHostStagingBytes(parsed_opts.ptr,
                                                   &unused_i64) ==
          kLiteRtStatusOk ||
      LrtGetWeightStreamingOptionsIoThreads(parsed_opts.ptr, &unused_i32) ==
          kLiteRtStatusOk ||
      LrtGetWeightStreamingOptionsDirectIo(parsed_opts.ptr, &unused_dio) ==
          kLiteRtStatusOk ||
      LrtGetWeightStreamingOptionsPrefetchInitialWindow(parsed_opts.ptr,
                                                        &unused_bool) ==
          kLiteRtStatusOk ||
      (LrtGetNumWeightStreamingOptionsBanks(parsed_opts.ptr, &num_banks) ==
           kLiteRtStatusOk &&
       num_banks > 0)) {
    out.has_ignored_static_fields = true;
  }

  return out;
}

}  // namespace litert::nvidia
