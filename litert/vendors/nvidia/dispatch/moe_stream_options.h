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

// Parsing of LrtWeightStreamingOptions, LiteRtWeightStreamSources, and
// debug environment overrides for the NVIDIA TensorRT-RTX streaming MoE
// session. Pure host code (no CUDA or TensorRT dependencies).

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_OPTIONS_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

struct LiteRtDispatchDeviceContextT;

namespace litert::nvidia {

// Owned copy of one LiteRtWeightStreamSource entry. Duplicates any POSIX file
// descriptor (with FD_CLOEXEC) or Windows file HANDLE during construction and
// closes its own duplicate on destruction, leaving the caller's descriptor or
// handle untouched.
struct MoeStreamBankSource {
  MoeStreamBankSource() = default;
  ~MoeStreamBankSource();

  MoeStreamBankSource(const MoeStreamBankSource&) = delete;
  MoeStreamBankSource& operator=(const MoeStreamBankSource&) = delete;

  MoeStreamBankSource(MoeStreamBankSource&& other) noexcept;
  MoeStreamBankSource& operator=(MoeStreamBankSource&& other) noexcept;

  uint32_t external_buffer_id = 0;
  std::string packing;
  std::string group_name;
  uint64_t group_offset = 0;
  uint64_t length = 0;
  uint64_t file_offset = 0;
  uint32_t flags = 0;
  std::string path;
  int fd = -1;
  void* os_file_handle = nullptr;

  weight_loader::WeightFileRange AsWeightFileRange() const noexcept {
    weight_loader::WeightFileRange range;
    range.struct_size = sizeof(weight_loader::WeightFileRange);
    range.fd = fd;
    range.os_file_handle = os_file_handle;
    range.path = path.c_str();
    range.offset = file_offset;
    range.length = length;
    return range;
  }

 private:
  void CloseOwnedHandle() noexcept;
};

// Bank descriptor carried in LrtWeightStreamingOptions.
struct MoeStreamOptionBank {
  std::string group_name;
  std::string path;
  uint64_t offset = 0;
  uint64_t length = 0;
};

// Complete configuration parsed once in DeviceContextCreate.
struct MoeStreamParsedConfig {
  MoeStreamSessionConfig session_config;
  weight_loader::streaming::DirectIoMode direct_io =
      weight_loader::streaming::DirectIoMode::kAuto;
  std::unordered_map<uint32_t, MoeStreamBankSource> sources;
  std::vector<MoeStreamOptionBank> option_banks;
  bool has_streaming_options = false;
  bool has_stream_sources = false;
  bool env_override_applied = false;
  // LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK=1: the scales of a streamed
  // record are not checked when it is read. See MoeStreamValidatesScales().
  bool skip_scale_check = false;
  // LUT MoE cache-group switches (arch §4.9, §4.13).
  int32_t inline_fill_max = 8;
  bool two_pass = true;
  bool borrow_activation_arena = true;
  uint64_t device_reserve_bytes = 512ull << 20;
#ifdef _WIN32
  bool pin_in_place = true;
#else
  bool pin_in_place = false;
#endif
};

// Whether the file source of `source` checks, at every read, that the scales
// of the record are finite. Records of the pool packing
// ("odml.moe_expert_records.v1") are checked when they are converted, not by
// the source; the others are checked unless `config.skip_scale_check`.
bool MoeStreamValidatesScales(const MoeStreamParsedConfig& config,
                              const MoeStreamBankSource& source);

// Dynamic fields parsed from per-run options in SetOptions().
struct MoeStreamDynamicOptions {
  bool has_watchdog_timeout_ms = false;
  int32_t watchdog_timeout_ms = 0;
  bool has_heartbeat_period_us = false;
  int32_t heartbeat_period_us = 0;
  bool has_ignored_static_fields = false;
};

using MoeStreamEnvLookup = std::function<const char*(const char* name)>;

// Parses LrtWeightStreamingOptions and LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID
// from `options` (if present), duplicates any file descriptors/handles, and
// applies the §6.9 debug environment overrides (logging each applied override
// at LITERT_INFO). Returns an error on malformed TOML, out-of-range values,
// incompatible ABI headers, or descriptor duplication failure.
Expected<MoeStreamParsedConfig> ParseMoeStreamConfig(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options);

// Same as ParseMoeStreamConfig with an injected environment lookup (for tests).
Expected<MoeStreamParsedConfig> ParseMoeStreamConfigWithEnvForTest(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    MoeStreamEnvLookup env_lookup);

// Parses dynamic weight-streaming options from per-run `options` for
// InvocationContext::SetOptions(). Dynamic fields are watchdog_timeout_ms and
// heartbeat_period_us; static fields set `has_ignored_static_fields = true`.
Expected<MoeStreamDynamicOptions> ParseMoeStreamDynamicOptions(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options);

// Dispatch test hooks (implemented in dispatch_api.cc).
void SetMoeStreamServerPausedForTest(
    LiteRtDispatchDeviceContextT* device_context, bool paused);
std::shared_ptr<MoeStreamSession> GetMoeStreamSessionForTest(
    LiteRtDispatchDeviceContextT* device_context);

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_OPTIONS_H_
