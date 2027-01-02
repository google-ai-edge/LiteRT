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

#include "litert/vendors/nvidia/compiler/moe_plugin.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/kronecker_rotation_plugin.h"
#include "litert/vendors/nvidia/compiler/moe_ext_encoding.h"
#include "litert/vendors/nvidia/compiler/moe_placement.h"
#include "litert/vendors/nvidia/compiler/moe_scale_blocks.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"
#include "litert/vendors/nvidia/trtllm/moe_int8.h"
#include "litert/vendors/nvidia/upload_buffer.h"
#include "litert/vendors/nvidia/windows_compat.h"

#ifdef _WIN32
#define fstat NvidiaFstat
#define open NvidiaOpen
#define close _close
#define unlink NvidiaUnlink
#define fsync _commit
#define getpid _getpid
#define fdopen _fdopen
#endif

namespace litert::nvidia {
namespace {

// Debug: LITERT_NVIDIA_PLUGIN_SKIP, a comma list of plugin families whose
// launches are skipped (the outputs are garbage): measures what each family
// costs a step. Read once per library.
bool SkipPluginFamily(const char* family) {
  static const char* const value = std::getenv("LITERT_NVIDIA_PLUGIN_SKIP");
  if (value == nullptr || value[0] == '\0') return false;
  const char* at = value;
  const size_t length = std::strlen(family);
  while (*at != '\0') {
    const char* end = std::strchr(at, ',');
    const size_t item = end == nullptr ? std::strlen(at) : end - at;
    if (item == length && std::strncmp(at, family, length) == 0) return true;
    if (end == nullptr) break;
    at = end + 1;
  }
  return false;
}

constexpr char kPluginName[] = "LiteRtNvidiaMoe";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kExpertsField[] = "experts";
constexpr char kTopKField[] = "top_k";
constexpr char kModelDimField[] = "model_dim";
constexpr char kHiddenDimField[] = "hidden_dim";
constexpr char kGateField[] = "gate";
constexpr char kScaleTypeField[] = "scale_type";
constexpr char kModelSizeField[] = "model_size";
constexpr char kOffsetsField[] = "offsets";
constexpr char kSizesField[] = "sizes";
constexpr char kModelPathField[] = "model_path";
constexpr char kRouterScaleTypeField[] = "router_scale_type";
constexpr char kRoutedField[] = "routed";
constexpr char kNormEpsField[] = "norm_eps";
constexpr char kRouterMultiplierField[] = "router_multiplier";
constexpr char kDenseScaleTypeField[] = "dense_scale_type";
constexpr char kDenseHiddenField[] = "dense_hidden";
constexpr char kBlockField[] = "block";
constexpr char kDenseGateField[] = "dense_gate";
constexpr char kResidualMultiplierField[] = "residual_multiplier";
// How prefill's tokens reach the experts' GEMM (LiteRtNvidiaMoeShape's
// unique_rows), fixed when the engine is built: its workspace is sized for
// it. An engine serialized without the field has the rows gathered ahead of
// the GEMM, as every engine did before the field.
constexpr char kUniqueRowsField[] = "unique_rows";
constexpr int kFields = 20;
// After the fields of every plugin, and serialized only when set, so that
// the plugins without it serialize as they did.
constexpr char kSlotRowsField[] = "slot_rows";
constexpr char kLogitsRoutedField[] = "logits_routed";
constexpr char kLogitsOffsetField[] = "logits_offset";
constexpr char kLogitsRenormalizeField[] = "logits_renormalize";
constexpr char kSelectBf16ProbField[] = "select_bf16_prob";
constexpr char kLogitsFp32Field[] = "logits_fp32";
constexpr char kWeightEncodingField[] = "weight_encoding";
constexpr char kHiddenRotDField[] = "hidden_rot_d";
constexpr char kHiddenRotQ1Field[] = "hidden_rot_q1";
constexpr char kPostAllocBytesField[] = "post_alloc_bytes";
// Set (1) when `post_alloc_bytes` counts the static inputs as the engine
// holds them on the device, and serialized only then.
constexpr char kPostAllocDeviceField[] = "post_alloc_device";
constexpr char kGateSoftcapField[] = "gate_softcap";
constexpr char kUpSoftcapField[] = "up_softcap";
// Optional trailing field serialized ONLY for streamed sources (§7):
// 2 x int64 = {external_buffer_id, record_stride}. Resident models omit it and
// serialize byte-identically to before.
constexpr char kStreamBlockField[] = "stream_block";
constexpr int kMaxExtraFields = 13;
constexpr int kCreatorFields = kFields + 14;
constexpr int kPieces = 14;
static_assert(kMoeHiddenRotationMaxDim == kLiteRtNvidiaMoeHiddenRotationMaxDim);
static_assert(kMoeStageMaxSlots == kLiteRtNvidiaMoeStageMaxSlots);
static_assert(kMoeStageMaxRows == kLiteRtNvidiaInt4BlockGemvMaxRows);

constexpr size_t kArenaAlignment = 256;
constexpr uint64_t kMoeDeviceGranuleBytes = uint64_t{2} << 20;
#ifdef _WIN32
constexpr int64_t kDefaultFinalFreeMb = -128;
#else
constexpr int64_t kDefaultFinalFreeMb = 64;
#endif
// A loading thread's two page-locked buffers, and the block scales it reads
// to convert at a time. Small on purpose: every thread holds them while the
// arenas load, which is when a process with the drafter is at its largest.
// With 32 MiB buffers and whole pieces of scales, four threads held 0.35 GiB
// and the peak resident set of such a run grew by as much; with these they
// hold 70 MiB (Gemma 4 26B-A4B: 8 MiB of buffers, a piece's 7.9 MB of
// compact scales and 1 MiB of scales to convert, each).
constexpr size_t kStagingBytes = 4u << 20;
constexpr size_t kScaleChunkBytes = 1u << 20;

std::atomic<bool> g_loading_enabled{false};
std::atomic<bool> g_fail_device_alloc_for_test{false};
std::atomic<uint64_t> g_foreign_pending_device_bytes{0};
std::atomic<bool> g_foreign_pending_shared_arena_plans{false};
std::atomic<int64_t> g_device_free_bytes_for_test{-1};
std::atomic<int32_t> g_promote_override_for_test{-1};
std::atomic<bool> g_final_free_override_enabled{false};
std::atomic<int64_t> g_final_free_override_mb{0};
std::atomic<int64_t> g_post_alloc_mb_override{-1};
std::atomic<int32_t> g_host_staging_override{-1};
std::atomic<int32_t> g_stage_slots_override{-1};
std::atomic<int32_t> g_stage_sticky_override{-1};
std::atomic<int32_t> g_prefill_prefetch_override{-1};
std::atomic<int32_t> g_safe_promote_override{-1};
std::atomic<bool> g_fail_host_alloc_for_test{false};
std::atomic<int32_t> g_pin_dense_override{-1};
std::atomic<int32_t> g_block_staging_override{-1};
std::atomic<int32_t> g_stage_rows_override{-1};
std::atomic<int32_t> g_host_spread_override{-1};
std::atomic<int64_t> g_host_pinned_budget_for_test{-1};
std::atomic<int64_t> g_fail_host_alloc_after_bytes_for_test{-1};
std::atomic<int64_t> g_promote_headroom_mb_override{-1};
std::atomic<int64_t> g_all_device_free_mb_override{-1};
std::atomic<int32_t> g_prefetch_min_hosted_override{-1};
constexpr int32_t kMoePrefetchMinHostedMax = 30;
thread_local uint64_t g_post_arena_hint_for_build = 0;
thread_local bool g_post_arena_hint_device_for_build = false;

// Round-to-nearest-even FP32 -> FP16.
float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = (bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1f;
  const uint32_t mantissa = bits & 0x3ff;
  uint32_t word;
  if (exponent == 0) {
    if (mantissa == 0) {
      word = sign;
    } else {
      // Subnormal: normalize.
      int shift = 0;
      uint32_t m = mantissa;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        ++shift;
      }
      word = sign | ((127 - 15 - shift + 1) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exponent == 0x1f) {
    word = sign | 0x7f800000u | (mantissa << 13);
  } else {
    word = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 112;
  uint32_t mantissa = bits & 0x7fffffu;
  if (((bits >> 23) & 0xff) == 0xff) {  // inf or nan
    return static_cast<uint16_t>(sign | 0x7c00u | (mantissa != 0 ? 0x200u : 0));
  }
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    const int shift = 14 - exponent;
    uint32_t half = mantissa >> shift;
    const uint32_t remainder = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half & 1u))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (half & 1u))) {
    ++half;
  }
  return static_cast<uint16_t>(sign | half);
}

size_t RoundUp(size_t bytes, size_t alignment) {
  return (bytes + alignment - 1) / alignment * alignment;
}

bool ParseEnvInt64(const char* name, int64_t* value_out) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return false;
  char* end = nullptr;
  errno = 0;
  const long long parsed = std::strtoll(value, &end, 10);
  if (errno != 0 || end == value || end == nullptr || *end != '\0') {
    return false;
  }
  *value_out = static_cast<int64_t>(parsed);
  return true;
}

int64_t EnvInt64(const char* name, int64_t default_value) {
  int64_t parsed = default_value;
  return ParseEnvInt64(name, &parsed) ? parsed : default_value;
}

class RelaxedCaptureScope {
 public:
  RelaxedCaptureScope() noexcept
      : mode_(cudaStreamCaptureModeRelaxed),
        active_(cudaThreadExchangeStreamCaptureMode(&mode_) == cudaSuccess) {
    if (!active_) static_cast<void>(cudaGetLastError());
  }
  ~RelaxedCaptureScope() {
    if (active_) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode_));
    }
  }
  RelaxedCaptureScope(const RelaxedCaptureScope&) = delete;
  RelaxedCaptureScope& operator=(const RelaxedCaptureScope&) = delete;

 private:
  cudaStreamCaptureMode mode_;
  bool active_;
};

bool MoePromoteEnabled() {
  const int32_t forced =
      g_promote_override_for_test.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_PROMOTE");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// Whether the first run keeps LITERT_NVIDIA_MOE_PROMOTE_HEADROOM_MB of the
// device free: the default margin of its promotions, and a look at the free
// memory before each of them. A device left without free memory pages (WDDM)
// or fails its next allocation. LITERT_NVIDIA_MOE_SAFE_PROMOTE=0 restores the
// first run of before: the margin kDefaultFinalFreeMb and no such look.
bool MoeSafePromoteEnabled() {
  const int32_t forced =
      g_safe_promote_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_SAFE_PROMOTE");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

int64_t MoePromoteHeadroomMb() {
  const int64_t forced =
      g_promote_headroom_mb_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int64_t from_env =
      std::max<int64_t>(EnvInt64("LITERT_NVIDIA_MOE_PROMOTE_HEADROOM_MB",
                                 kMoeDefaultPromoteHeadroomMb),
                        0);
  return from_env;
}

// The MiB the first run keeps free when promoting every hosted arena leaves
// none hosted (LITERT_NVIDIA_MOE_ALL_DEVICE_FREE_MB, 96 by default; 0
// disables all-device completion).
int64_t MoeAllDeviceFreeMb() {
  const int64_t forced =
      g_all_device_free_mb_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int64_t from_env =
      std::max<int64_t>(EnvInt64("LITERT_NVIDIA_MOE_ALL_DEVICE_FREE_MB",
                                 kMoeDefaultAllDeviceFreeMb),
                        0);
  return from_env;
}

// The hosted prefetchable arenas it takes for the first run to give them the
// shared prefill prefetch buffer (LITERT_NVIDIA_MOE_PREFETCH_MIN_HOSTED, 1 to
// 30, default 1; 3 restores Drop 1.1's first run).
int32_t MoePrefetchMinHosted() {
  const int32_t forced =
      g_prefetch_min_hosted_override.load(std::memory_order_relaxed);
  if (forced > 0) return std::min(forced, kMoePrefetchMinHostedMax);
  static const int32_t from_env = static_cast<int32_t>(std::clamp<int64_t>(
      EnvInt64("LITERT_NVIDIA_MOE_PREFETCH_MIN_HOSTED", kMoePrefetchMinHosted),
      1, kMoePrefetchMinHostedMax));
  return from_env;
}

// The MiB the first run's promotions leave free. An explicit
// LITERT_NVIDIA_MOE_FINAL_FREE_MB (or its test override) is taken as it is,
// negative values included.
int64_t MoeFinalFreeMb() {
  if (g_final_free_override_enabled.load(std::memory_order_acquire)) {
    return g_final_free_override_mb.load(std::memory_order_relaxed);
  }
  struct Explicit {
    bool set = false;
    int64_t mb = 0;
  };
  static const Explicit from_env = [] {
    Explicit result;
    result.set = ParseEnvInt64("LITERT_NVIDIA_MOE_FINAL_FREE_MB", &result.mb);
    return result;
  }();
  if (from_env.set) return from_env.mb;
  return MoeSafePromoteEnabled() ? MoePromoteHeadroomMb() : kDefaultFinalFreeMb;
}

int64_t MoeFinalFreeBytes() {
  const int64_t mb = MoeFinalFreeMb();
  constexpr int64_t kMaxAbsMb = std::numeric_limits<int64_t>::max() >> 20;
  if (mb >= kMaxAbsMb) return std::numeric_limits<int64_t>::max();
  if (mb <= -kMaxAbsMb) return std::numeric_limits<int64_t>::min();
  return mb * (int64_t{1} << 20);
}

int64_t MoePostAllocMbOverride() {
  const int64_t forced =
      g_post_alloc_mb_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int64_t from_env =
      EnvInt64("LITERT_NVIDIA_MOE_POST_ALLOC_MB", -1);
  return from_env;
}

bool MoeHostStagingEnabled() {
  const int32_t forced =
      g_host_staging_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_HOST_STAGING");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

int32_t MoeStageSlotsConfig() {
  const int32_t forced = g_stage_slots_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int32_t from_env = static_cast<int32_t>(
      std::clamp<int64_t>(EnvInt64("LITERT_NVIDIA_MOE_STAGE_SLOTS", 0), 0,
                          kLiteRtNvidiaMoeStageMaxSlots));
  return from_env;
}

bool MoeStageStickyEnabled() {
  const int32_t forced =
      g_stage_sticky_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_STAGE_STICKY");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

bool MoePrefillPrefetchEnabled() {
  const int32_t forced =
      g_prefill_prefetch_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_PREFILL_PREFETCH");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// Whether a hosted arena keeps its router and dense feed-forward pieces in
// device memory. Every token reads all of them (the experts it reads are the
// few it is routed to), so in host memory they cross the bus whole at every
// step, for a few MiB of the device. LITERT_NVIDIA_MOE_PIN_DENSE=0 leaves
// them in host memory with the experts, as before.
bool MoePinDenseEnabled() {
  const int32_t forced = g_pin_dense_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_PIN_DENSE");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// Whether a hosted layer block's arena (router and dense pieces with the
// experts) gets a decode stage and the prefill prefetch buffer, as the arenas
// of plain experts do: the staged layer-block launch reads the experts a
// step routes to from the stage, for the rows of the step together.
// LITERT_NVIDIA_MOE_BLOCK_STAGING=0 gives such an arena neither, as before.
bool MoeBlockStagingEnabled() {
  const int32_t forced =
      g_block_staging_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_BLOCK_STAGING");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// The rows of a step a layer block's stage is sized to take in one wave
// (rows * top_k slots, at most 64 and the experts):
// LITERT_NVIDIA_MOE_STAGE_ROWS, 1 to 8. A larger stage keeps more experts
// between steps and takes the rows of a verify step at once; it costs device
// memory the arenas could have.
int32_t MoeStageRows() {
  const int32_t forced = g_stage_rows_override.load(std::memory_order_relaxed);
  if (forced > 0) return std::min(forced, kMoeStageMaxRows);
  static const int32_t from_env = static_cast<int32_t>(std::clamp<int64_t>(
      EnvInt64("LITERT_NVIDIA_MOE_STAGE_ROWS", kMoeDefaultStageRows), 1,
      kMoeStageMaxRows));
  return from_env;
}

// Whether the hosted arenas of an offload plan are spaced evenly among the
// layers instead of being the last ones: the copy of a hosted layer's experts
// to the prefill prefetch buffer then runs under the device layers before it.
// LITERT_NVIDIA_MOE_HOST_SPREAD=0 hosts the last layers, as before.
bool MoeHostSpreadEnabled() {
  const int32_t forced = g_host_spread_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_HOST_SPREAD");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// Whether an arena whose page-locked host allocation fails is loaded into
// device memory instead, where the device has room for it, rather than
// dropped with its layer. LITERT_NVIDIA_MOE_HOST_ALLOC_FALLBACK=0 drops it,
// as before.
bool MoeHostAllocFallbackEnabled() {
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_HOST_ALLOC_FALLBACK");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// Mode for subtracting other models' unallocated activation-arena bytes
// reported via SetMoeForeignPendingDeviceBytes() (auto / 0 / 1).
MoeForeignPendingMode MoeForeignPendingModeConfig() {
  static const MoeForeignPendingMode from_env = ParseMoeForeignPendingMode(
      std::getenv("LITERT_NVIDIA_MOE_FOREIGN_PENDING"));
  return from_env;
}

uint64_t ActiveMoeForeignPendingDeviceBytes(bool manual_reserve) {
  const bool shared_arena_plans =
      g_foreign_pending_shared_arena_plans.load(std::memory_order_acquire);
  const uint64_t pending =
      g_foreign_pending_device_bytes.load(std::memory_order_relaxed);
  return MoeForeignPendingToSubtract(MoeForeignPendingModeConfig(),
                                     shared_arena_plans, manual_reserve,
                                     pending);
}

// The page-locked host bytes the arenas may take in all; 0: unlimited.
// LITERT_NVIDIA_MOE_HOST_PINNED_MAX_MB, or by default on Windows, where the
// driver stops page-locking at a fraction of the physical memory and the
// arenas must leave some of that to the rest of the process, what
// MoeHostPinnedAutoBudgetBytes makes of the physical memory. Unlimited
// elsewhere.
uint64_t MoeHostPinnedBudgetBytes() {
  const int64_t forced =
      g_host_pinned_budget_for_test.load(std::memory_order_relaxed);
  if (forced >= 0) return static_cast<uint64_t>(forced);
  static const uint64_t from_env = []() -> uint64_t {
    int64_t megabytes = 0;
    if (ParseEnvInt64("LITERT_NVIDIA_MOE_HOST_PINNED_MAX_MB", &megabytes)) {
      return MoePlacementMbToBytes(megabytes);
    }
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
      return MoeHostPinnedAutoBudgetBytes(
          static_cast<uint64_t>(status.ullTotalPhys));
    }
#endif
    return 0;
  }();
  return from_env;
}

// The page-locked host bytes of the arenas past which an arena is refused
// page-locked memory as if the driver had none left, in bytes; negative: no
// such limit. LITERT_NVIDIA_MOE_FAIL_HOST_ALLOC_AFTER_MB (megabytes; unset or
// negative: none), or what a test set. A rehearsal, on a device, of a driver
// that stops page-locking partway through a load: the arenas up to the limit
// are hosted, the ones after it take the device fallback.
int64_t MoeFailHostAllocAfterBytes() {
  const int64_t forced =
      g_fail_host_alloc_after_bytes_for_test.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int64_t from_env = MoeHostAllocLimitBytes(
      EnvInt64("LITERT_NVIDIA_MOE_FAIL_HOST_ALLOC_AFTER_MB", -1));
  return from_env;
}

// What the host has left, for the warnings about page-locked memory the
// driver refused: the physical memory and the commit that are available, and
// their totals. Empty where the system does not tell (other than Windows).
std::string HostMemoryNote() {
#ifdef _WIN32
  MEMORYSTATUSEX status;
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    char note[192];
    std::snprintf(note, sizeof(note),
                  "; host memory: %.1f of %.1f MiB physical available, %.1f "
                  "of %.1f MiB commit available",
                  static_cast<uint64_t>(status.ullAvailPhys) / 1048576.0,
                  static_cast<uint64_t>(status.ullTotalPhys) / 1048576.0,
                  static_cast<uint64_t>(status.ullAvailPageFile) / 1048576.0,
                  static_cast<uint64_t>(status.ullTotalPageFile) / 1048576.0);
    return note;
  }
#endif
  return std::string();
}

cudaError_t CudaMallocForArena(void** ptr, size_t bytes) {
  if (g_fail_device_alloc_for_test.load(std::memory_order_relaxed)) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return cudaMalloc(ptr, bytes);
}

// What a hint that counts device bytes does not show (the engines'
// activations and workspaces), in MiB: LITERT_NVIDIA_MOE_POST_ALLOC_EXTRA_MB.
int64_t MoePostAllocExtraMb() {
  static const int64_t from_env =
      std::max<int64_t>(EnvInt64("LITERT_NVIDIA_MOE_POST_ALLOC_EXTRA_MB",
                                 kMoeDefaultPostAllocExtraMb),
                        0);
  return from_env;
}

// The device memory expected to be allocated after the arenas, from a hint:
// biased high on purpose (MoePostAllocEstimateBytes). `device_bytes` tells
// what the hint counts: the static inputs as the model declares them, or as
// the engine holds them on the device.
uint64_t ComputePostAllocBytes(uint64_t hint_bytes, bool device_bytes) {
  const int64_t override_mb = MoePostAllocMbOverride();
  if (override_mb >= 0) {
    return MoePlacementMbToBytes(override_mb);
  }
  return MoePostAllocEstimateBytes(
      hint_bytes, device_bytes, MoePlacementMbToBytes(MoePostAllocExtraMb()));
}

cudaError_t QueryDeviceMemInfo(size_t* free_bytes, size_t* total_bytes) {
  const cudaError_t status = cudaMemGetInfo(free_bytes, total_bytes);
  const int64_t forced =
      g_device_free_bytes_for_test.load(std::memory_order_relaxed);
  if (forced >= 0) {
    if (status != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      *total_bytes = static_cast<size_t>(forced);
    }
    *free_bytes = static_cast<size_t>(forced);
    return cudaSuccess;
  }
  return status;
}

// Queries free and total device bytes for placement decisions, subtracting
// other models' unallocated activation-arena bytes per
// MoeForeignPendingToSubtract unless free bytes are injected for tests.
cudaError_t QueryPlacementDeviceMemInfo(
    size_t* free_bytes, size_t* total_bytes, bool manual_reserve,
    uint64_t* raw_free_out = nullptr,
    uint64_t* foreign_pending_out = nullptr) {
  size_t raw_free = 0;
  size_t total = 0;
  const cudaError_t status = QueryDeviceMemInfo(&raw_free, &total);
  if (status != cudaSuccess) return status;
  const bool injected =
      g_device_free_bytes_for_test.load(std::memory_order_relaxed) >= 0;
  const uint64_t pending =
      injected ? 0u : ActiveMoeForeignPendingDeviceBytes(manual_reserve);
  const uint64_t adjusted =
      MoeFreeAfterPending(static_cast<uint64_t>(raw_free), pending);
  *free_bytes = static_cast<size_t>(adjusted);
  *total_bytes = total;
  if (raw_free_out != nullptr) {
    *raw_free_out = static_cast<uint64_t>(raw_free);
  }
  if (foreign_pending_out != nullptr) {
    *foreign_pending_out = pending;
  }
  return cudaSuccess;
}

// The arena layout of a layer: the three INT4 pieces then the three FP16
// scale pieces, each 256-byte aligned.
struct ArenaLayout {
  std::array<size_t, kPieces> offsets{};
  std::array<size_t, kPieces> bytes{};
  // Compact expert scales: pieces 3-5 hold a byte per block, then the rows'
  // FP16 maxima at max_offsets[piece - 3].
  bool compact = false;
  std::array<size_t, 3> max_offsets{};
  // The blocks of the arena, the kernels' 32 columns each, that one scale of
  // the model file covers in pieces 3-5 (MoeScaleRepeat): the arena holds
  // the scale for each of them.
  std::array<size_t, 3> scale_repeat = {1, 1, 1};
  // The rows of the experts' pieces (0-5) expert by expert instead of in the
  // model's order, which interleaves the experts.
  bool expert_major = false;
  // Native INT2 weight pieces (0-2) kept at 2 bits per weight instead of
  // widened to INT4.
  bool native_int2 = false;
  size_t total = 0;
};

// An expert arena: the six pieces of a layer, contiguous, in device or
// pinned host memory.
struct Arena {
  ~Arena() {
    if (stage_memory != nullptr) {
      cudaFree(stage_memory);
    }
    if (pinned_memory != nullptr) {
      cudaFree(pinned_memory);
    }
    if (memory == nullptr) return;
    if (on_device) {
      cudaFree(memory);
    } else {
      cudaFreeHost(memory);
    }
  }
  void* memory = nullptr;
  size_t bytes = 0;
  bool on_device = false;
  // True when placed on host by the planner under automatic hint-biased spill.
  bool promotable = false;
  // Set to true for all arenas in a newly loaded batch until the first
  // enqueue or LoadMoeArena closes that batch.
  std::atomic<bool> promotion_pending{false};
  uint64_t batch_id = 0;
  int32_t arena_id = 0;
  LiteRtNvidiaMoeArena pointers{};
  // Host-offload decode stage buffer (device memory owned by this arena).
  void* stage_memory = nullptr;
  size_t stage_bytes = 0;
  int32_t stage_slots = 0;
  bool stage_sticky = true;
  // Shared device prefill prefetch buffer (owned by Registry, non-owning here).
  bool use_prefetch_buffer = false;
  void* prefetch_buffer = nullptr;
  size_t prefetch_buffer_bytes = 0;
  // Retained so a hosted arena can be promoted to device memory on first run
  // without re-reading the model file, or rebased into the prefetch buffer.
  MoeExpertSource source;
  ArenaLayout layout;
  bool group_rows = false;
  // The router and dense pieces of a hosted arena (the arena's bytes from
  // layout.offsets[6] on) in device memory owned by this arena: the kernels
  // read them there instead of in host memory. Null for a device arena, an
  // arena without those pieces, or where the device had no room.
  void* pinned_memory = nullptr;
  size_t pinned_bytes = 0;
  // The bytes of the experts' pieces, which lead the arena: the whole arena
  // where it has no router.
  size_t expert_bytes = 0;
  // A hosted arena with router and dense pieces whose decode stage the
  // layer-block launch reads, for the rows of a step together.
  bool multi_row_stage = false;
  // The layer's shape, to size its stage again at the first run.
  int32_t experts = 0;
  int32_t top_k = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  // Non-owning registry tracking for automatic release when the last plugin
  // owning this arena is destroyed.
  std::string registry_key;
  bool registered_in_registry = false;
};

std::string ArenaKey(const MoeExpertSource& source) {
  std::string key = source.model_path;
  key += '\0';
  key += std::to_string(source.model_size);
  key += ':';
  key += std::to_string(source.router_scale_type);
  key += ':';
  key += std::to_string(source.dense_scale_type);
  key += ':';
  key += std::to_string(source.dense_hidden);
  for (int i = 0; i < kPieces; ++i) {
    key += ':';
    key += std::to_string(source.offsets[i]);
    key += '+';
    key += std::to_string(source.sizes[i]);
  }
  if (source.weight_encoding != kMoeWeightsInt4) {
    key += ":enc=";
    key += std::to_string(source.weight_encoding);
  }
  return key;
}

// The row of an arena piece that holds row `row` of the model's order
// (channel * experts + expert).
size_t ArenaRow(const ArenaLayout& layout, size_t row, size_t experts,
                size_t channels) {
  return layout.expert_major ? row % experts * channels + row / experts : row;
}

// Whether piece i holds FP32 scales to convert to FP16; INT4/INT8 weights,
// INT8 per-row FP32 scales, and the router's rows are copied directly.
bool ConvertsPiece(const MoeExpertSource& source, int i) {
  if (i >= 3 && i < 6) {
    return source.weight_encoding != kMoeWeightsInt8 && source.scale_type == 0;
  }
  if (i == 7) return source.router_scale_type == 0;
  if (i == 10 || i == 11 || i == 13) return source.dense_scale_type == 0;
  return false;
}

bool LayoutArena(const MoeExpertSource& source, int32_t experts,
                 int32_t model_dim, int32_t hidden_dim, bool compact,
                 bool native_int2, ArenaLayout* layout) {
  const size_t gate_rows = static_cast<size_t>(hidden_dim) * experts;
  const size_t down_rows = static_cast<size_t>(model_dim) * experts;
  const bool routed = source.router_scale_type >= 0;
  const bool dense = source.dense_scale_type >= 0;
  if (source.weight_encoding == kMoeWeightsInt8) {
    if (source.scale_type != 0 || routed || dense || native_int2) return false;
    const std::array<size_t, kPieces> expected = {
        static_cast<size_t>(MoeArenaWeightBytes(
            0, experts, model_dim, hidden_dim, source.weight_encoding, false)),
        static_cast<size_t>(MoeArenaWeightBytes(
            1, experts, model_dim, hidden_dim, source.weight_encoding, false)),
        static_cast<size_t>(MoeArenaWeightBytes(
            2, experts, model_dim, hidden_dim, source.weight_encoding, false)),
        gate_rows * sizeof(float),
        gate_rows * sizeof(float),
        down_rows * sizeof(float),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    };
    layout->compact = false;
    layout->expert_major = false;
    layout->native_int2 = false;
    layout->scale_repeat = {1, 1, 1};
    layout->max_offsets = {};
    size_t total = 0;
    for (int i = 0; i < kPieces; ++i) {
      if (source.sizes[i] != expected[i]) return false;
      layout->bytes[i] = expected[i];
      total = RoundUp(total, kArenaAlignment);
      layout->offsets[i] = total;
      total += layout->bytes[i];
    }
    layout->total = RoundUp(total, kArenaAlignment);
    return true;
  }
  const bool is_int2 = IsMoeInt2Encoding(source.weight_encoding);
  if (native_int2 && (!is_int2 || !compact || routed || dense)) {
    return false;
  }
  const size_t scale_in = source.scale_type == 0 ? 4 : 2;
  const size_t router_scale_in = source.router_scale_type == 0 ? 4 : 2;
  const size_t dense_rows =
      dense ? static_cast<size_t>(source.dense_hidden) : 0;
  const size_t dense_scale_in = source.dense_scale_type == 0 ? 4 : 2;
  const std::array<size_t, kPieces> expected = {
      static_cast<size_t>(MoeArenaWeightBytes(0, experts, model_dim, hidden_dim,
                                              source.weight_encoding,
                                              native_int2)),
      static_cast<size_t>(MoeArenaWeightBytes(1, experts, model_dim, hidden_dim,
                                              source.weight_encoding,
                                              native_int2)),
      static_cast<size_t>(MoeArenaWeightBytes(2, experts, model_dim, hidden_dim,
                                              source.weight_encoding,
                                              native_int2)),
      gate_rows * (model_dim / 32) * scale_in,
      gate_rows * (model_dim / 32) * scale_in,
      down_rows * (hidden_dim / 32) * scale_in,
      routed ? static_cast<size_t>(experts) * model_dim / 2 : 0,
      routed ? static_cast<size_t>(experts) * (model_dim / 32) * router_scale_in
             : 0,
      dense_rows * model_dim / 2,
      dense_rows * model_dim / 2,
      dense_rows * (model_dim / 32) * dense_scale_in,
      dense_rows * (model_dim / 32) * dense_scale_in,
      dense ? static_cast<size_t>(model_dim) * dense_rows / 2 : 0,
      dense
          ? static_cast<size_t>(model_dim) * (dense_rows / 32) * dense_scale_in
          : 0,
  };
  layout->compact = compact;
  layout->native_int2 = native_int2;
  size_t total = 0;
  for (int i = 0; i < kPieces; ++i) {
    if (i >= 3 && i < 6) {
      // The experts' scales may cover wider blocks than the arena's, which
      // then holds each of them several times: `expected` is the arena's.
      layout->scale_repeat[i - 3] = MoeScaleRepeat(
          source.sizes[i], scale_in, i < 5 ? gate_rows : down_rows,
          i < 5 ? model_dim : hidden_dim);
      if (layout->scale_repeat[i - 3] == 0) {
        return false;
      }
    } else {
      const size_t expected_in =
          i < 3 ? static_cast<size_t>(MoeArenaWeightBytes(
                      i, experts, model_dim, hidden_dim, source.weight_encoding,
                      /*native_int2=*/is_int2))
                : expected[i];
      if (source.sizes[i] != expected_in) {
        return false;
      }
    }
    // Scales land as FP16, or compact for the experts' (a byte per block
    // and the rows' maxima after).
    layout->bytes[i] = ConvertsPiece(source, i) ? expected[i] / 2 : expected[i];
    if (layout->compact && i >= 3 && i < 6) {
      const size_t rows = i < 5 ? gate_rows : down_rows;
      const size_t blocks = expected[i] / scale_in / rows;
      const size_t fractions = RoundUp(rows * blocks, kArenaAlignment);
      layout->bytes[i] = fractions + rows * sizeof(uint16_t);
    }
    if (i == 9 || i == 11) {
      // The dense up rows follow the gate rows without a gap, and their
      // scales the gate scales: the gated GEMV and GEMM read them stacked.
      layout->offsets[i] = layout->offsets[i - 1] + layout->bytes[i - 1];
      total = layout->offsets[i] + layout->bytes[i];
    } else {
      total = RoundUp(total, kArenaAlignment);
      layout->offsets[i] = total;
      total += layout->bytes[i];
    }
    if (layout->compact && i >= 3 && i < 6) {
      const size_t rows = i < 5 ? gate_rows : down_rows;
      layout->max_offsets[i - 3] =
          layout->offsets[i] + layout->bytes[i] - rows * sizeof(uint16_t);
    }
  }
  layout->total = RoundUp(total, kArenaAlignment);
  return true;
}

// Debug: LITERT_NVIDIA_MOE_ARENA_CHECKSUM=1 logs a checksum of what each
// arena holds once it is loaded, read back from where it lives: the pieces'
// bytes in the order of the layout, their rows in the model's order whatever
// the arena's, without the alignment gaps between them (which nothing
// writes). Two loaders that log the same checksums put the same weights and
// scales in front of the kernels.
bool ArenaChecksumEnabled() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_ARENA_CHECKSUM");
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// FNV-1a over the 8-byte words of `data`, then over its last bytes.
uint64_t HashBytes(uint64_t hash, const uint8_t* data, size_t bytes) {
  constexpr uint64_t kPrime = 0x100000001b3ull;
  size_t at = 0;
  for (; at + sizeof(uint64_t) <= bytes; at += sizeof(uint64_t)) {
    uint64_t word = 0;
    std::memcpy(&word, data + at, sizeof(word));
    hash = (hash ^ word) * kPrime;
  }
  for (; at < bytes; ++at) {
    hash = (hash ^ data[at]) * kPrime;
  }
  return hash;
}

bool ArenaChecksum(const void* memory, bool on_device,
                   const MoeExpertSource& source, const ArenaLayout& layout,
                   int32_t experts, int32_t model_dim, int32_t hidden_dim,
                   uint64_t* checksum) {
  std::vector<uint8_t> copy;
  const auto* bytes = static_cast<const uint8_t*>(memory);
  if (on_device) {
    copy.resize(layout.total);
    if (cudaMemcpy(copy.data(), memory, layout.total, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      return false;
    }
    bytes = copy.data();
  }
  uint64_t hash = 0xcbf29ce484222325ull;
  std::vector<uint8_t> ordered;
  // `count` bytes of the rows of an expert piece, in the model's order.
  const auto hash_rows = [&](const uint8_t* piece, size_t count, int i) {
    const size_t channels = i == 2 || i == 5 ? model_dim : hidden_dim;
    const size_t rows = channels * experts;
    const size_t row_bytes = count / rows;
    if (layout.expert_major) {
      ordered.resize(count);
      for (size_t row = 0; row < rows; ++row) {
        std::memcpy(
            ordered.data() + row * row_bytes,
            piece + ArenaRow(layout, row, experts, channels) * row_bytes,
            row_bytes);
      }
      piece = ordered.data();
    }
    hash = HashBytes(hash, piece, count);
  };
  for (int i = 0; i < kPieces; ++i) {
    if (source.sizes[i] == 0) continue;
    if (layout.compact && i >= 3 && i < 6) {
      // A byte per block, a gap, then the rows' maxima.
      const size_t rows = i < 5 ? static_cast<size_t>(hidden_dim) * experts
                                : static_cast<size_t>(model_dim) * experts;
      hash_rows(bytes + layout.offsets[i],
                source.sizes[i] / (source.scale_type == 0 ? 4 : 2) *
                    layout.scale_repeat[i - 3],
                i);
      hash_rows(bytes + layout.max_offsets[i - 3], rows * sizeof(uint16_t), i);
      continue;
    }
    if (i < 6) {
      hash_rows(bytes + layout.offsets[i], layout.bytes[i], i);
      continue;
    }
    hash = HashBytes(hash, bytes + layout.offsets[i], layout.bytes[i]);
  }
  *checksum = hash;
  return true;
}

// The FP32 value of every FP16 bit pattern. A layer's experts carry 24
// million FP16 block scales (Gemma 4 26B-A4B), and converting them one by
// one with HalfBitsToFloat took a quarter of the time a layer took to load.
std::vector<float> HalfFloats() {
  std::vector<float> table(size_t{1} << 16);
  for (size_t bits = 0; bits < table.size(); ++bits) {
    table[bits] = HalfBitsToFloat(static_cast<uint16_t>(bits));
  }
  return table;
}

bool CudaOk(cudaError_t status, const char* call, std::string* error) {
  if (status == cudaSuccess) return true;
  *error = std::string(call) + " failed: " + cudaGetErrorString(status);
  return false;
}

// The model file as one loading thread reads it.
class FileReader {
 public:
  ~FileReader() {
    if (fd_ >= 0) close(fd_);
  }
  bool Open(const MoeExpertSource& source, std::string* error) {
    fd_ = open(source.model_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
      *error = "cannot open " + source.model_path + ": " + std::strerror(errno);
      return false;
    }
    NvidiaFileStat info{};
    if (fstat(fd_, &info) != 0 || !S_ISREG(info.st_mode)) {
      *error = "cannot inspect " + source.model_path;
      return false;
    }
    if (static_cast<uint64_t>(info.st_size) != source.model_size) {
      *error = "the model file changed size since its plan was built: " +
               source.model_path;
      return false;
    }
    return true;
  }
  bool Read(uint64_t offset, void* buffer, size_t bytes, std::string* error) {
    auto* out = static_cast<uint8_t*>(buffer);
#ifdef _WIN32
    // pread() of windows_compat.h opens the file again for every call, to
    // leave the position of the caller's descriptor alone. This descriptor
    // has one reader, which seeks it instead and reads on through the one
    // open file.
    if (_lseeki64(fd_, static_cast<int64_t>(offset), SEEK_SET) < 0) {
      *error = std::string("seek failed: ") + std::strerror(errno);
      return false;
    }
#endif
    for (size_t done = 0; done < bytes;) {
#ifdef _WIN32
      const ssize_t result = _read(
          fd_, out + done,
          static_cast<unsigned>(std::min<size_t>(bytes - done, 1u << 30)));
#else
      const ssize_t result = pread(fd_, out + done, bytes - done,
                                   static_cast<int64_t>(offset + done));
#endif
      if (result < 0 && errno == EINTR) continue;
      if (result <= 0) {
        *error =
            std::string("read failed: ") +
            (result == 0 ? "unexpected end of file" : std::strerror(errno));
        return false;
      }
      done += static_cast<size_t>(result);
    }
    return true;
  }

 private:
  int fd_ = -1;
};

static_assert(kCudaSuccess == cudaSuccess);
static_assert(kCudaErrorMemoryAllocation == cudaErrorMemoryAllocation);
static_assert(kCudaErrorAlreadyMapped == cudaErrorAlreadyMapped);

// Host memory for a buffer of a loading thread: page-locked when `page_lock`
// is set and the driver gives it, pageable when the driver refuses to page-lock
// (upload_buffer.h). The driver is asked once: after a refusal the buffers of
// this library are pageable, the refusal being remembered per library and not
// per process. Non-refusal CUDA errors are propagated without falling back or
// latching a refusal. Empty, with `error` set, when a non-refusal CUDA error
// occurred or neither kind of host memory is available.
UploadBuffer AllocateLoaderBuffer(size_t bytes, bool page_lock,
                                  std::string* error) {
  cudaError_t lock_status = cudaSuccess;
  const UploadBuffer buffer = AllocateUploadBuffer(
      bytes, page_lock, &PinnedUploadBuffersRefused(),
      [&lock_status](size_t size) -> PageLockAttempt {
        int status = kCudaSuccess;
        const PageLockAttempt attempt = CudaPageLock(
            size,
            [](void** data, size_t n) {
              return static_cast<int>(cudaMallocHost(data, n));
            },
            // A refusal is not an error of the load: none is left behind for
            // the calls after it.
            [] { static_cast<void>(cudaGetLastError()); }, &status);
        lock_status = static_cast<cudaError_t>(status);
        return attempt;
      },
      AllocatePageableUploadMemory);
  if (lock_status != cudaSuccess &&
      IsCudaPageLockRefusal(static_cast<int>(lock_status))) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] WARNING: cudaMallocHost of %zu bytes "
                   "for a buffer of the loader failed (%s); the loader's "
                   "buffers are pageable host memory from here on, which "
                   "makes loading slower\n",
                   bytes, cudaGetErrorString(lock_status));
    }
  }
  if (buffer.data == nullptr) {
    if (lock_status != cudaSuccess &&
        !IsCudaPageLockRefusal(static_cast<int>(lock_status))) {
      *error = std::string("cudaMallocHost failed: ") +
               cudaGetErrorString(lock_status);
    } else {
      *error = "allocating " + std::to_string(bytes) +
               " bytes of host memory for a buffer of the loader failed";
      if (lock_status != cudaSuccess) {
        *error += std::string(" (cudaMallocHost failed: ") +
                  cudaGetErrorString(lock_status) + ")";
      }
    }
  }
  return buffer;
}

void FreeLoaderBuffer(UploadBuffer* buffer) {
  FreeUploadBuffer(
      buffer, [](void* data) { cudaFreeHost(data); }, FreePageableUploadMemory);
}

// The host-to-device copies of one loading thread, as the weight store
// uploads (dispatch/weight_store.cc): two page-locked buffers take turns on
// the thread's own stream, so the next chunk is read or converted while the
// device copies the last one out. A buffer the driver does not page-lock is
// pageable (AllocateLoaderBuffer): its copies may synchronize or stage through
// driver memory. The destructor waits for the copies.
class Staging {
 public:
  explicit Staging(bool page_lock) : page_lock_(page_lock) {}

  ~Staging() {
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    for (Buffer& buffer : buffers_) {
      if (buffer.copied != nullptr) cudaEventDestroy(buffer.copied);
      FreeLoaderBuffer(&buffer.memory);
    }
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

  // The buffer for the next chunk, kStagingBytes of it, once the device has
  // copied what it held.
  uint8_t* Next(std::string* error) {
    next_ ^= 1;
    Buffer& buffer = buffers_[next_];
    if (stream_ == nullptr &&
        !CudaOk(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                "cudaStreamCreateWithFlags", error)) {
      stream_ = nullptr;
      return nullptr;
    }
    if (buffer.memory.data == nullptr) {
      buffer.memory = AllocateLoaderBuffer(kStagingBytes, page_lock_, error);
      if (buffer.memory.data == nullptr) return nullptr;
    }
    if (buffer.copied == nullptr &&
        !CudaOk(
            cudaEventCreateWithFlags(&buffer.copied, cudaEventDisableTiming),
            "cudaEventCreateWithFlags", error)) {
      buffer.copied = nullptr;
      return nullptr;
    }
    if (buffer.pending) {
      buffer.pending = false;
      if (!CudaOk(cudaEventSynchronize(buffer.copied), "cudaEventSynchronize",
                  error)) {
        return nullptr;
      }
    }
    return static_cast<uint8_t*>(buffer.memory.data);
  }

  // Copies `bytes` of the buffer Next() returned to `target` on the device.
  bool Send(void* target, size_t bytes, std::string* error) {
    return Copy(target, bytes, error) && Mark(error);
  }

  // The two halves of Send, for a kernel on stream() between them that
  // reads what was copied: the buffer is free once Mark's event has passed.
  bool Copy(void* target, size_t bytes, std::string* error) {
    return CudaOk(cudaMemcpyAsync(target, buffers_[next_].memory.data, bytes,
                                  cudaMemcpyHostToDevice, stream_),
                  "cudaMemcpyAsync", error);
  }
  bool Mark(std::string* error) {
    Buffer& buffer = buffers_[next_];
    if (!CudaOk(cudaEventRecord(buffer.copied, stream_), "cudaEventRecord",
                error)) {
      return false;
    }
    buffer.pending = true;
    return true;
  }
  cudaStream_t stream() const { return stream_; }

  // Waits for every copy sent.
  bool Wait(std::string* error) {
    for (Buffer& buffer : buffers_) buffer.pending = false;
    return stream_ == nullptr || CudaOk(cudaStreamSynchronize(stream_),
                                        "cudaStreamSynchronize", error);
  }

 private:
  struct Buffer {
    UploadBuffer memory;
    cudaEvent_t copied = nullptr;
    bool pending = false;
  };

  const bool page_lock_;
  cudaStream_t stream_ = nullptr;
  std::array<Buffer, 2> buffers_;
  int next_ = 1;
};

// Host memory a loading thread works in, given back to the system when the
// thread is done. From the heap it would not go back: the C library keeps a
// heap per thread and does not trim what a thread has freed, so the megabytes
// each loading thread converts in stayed resident for the rest of the
// process, on top of what it holds at its largest. Where the driver gives
// out no page-locked memory it is from the heap all the same
// (AllocateLoaderBuffer): the load goes on.
class Scratch {
 public:
  explicit Scratch(bool page_lock) : page_lock_(page_lock) {}

  ~Scratch() { FreeLoaderBuffer(&buffer_); }

  // At least `bytes` of memory; what an earlier call returned is gone.
  uint8_t* Get(size_t bytes, std::string* error) {
    if (bytes > bytes_) {
      // Freed the way it was obtained: the block before may be of the other
      // kind than the one that replaces it.
      FreeLoaderBuffer(&buffer_);
      bytes_ = 0;
      buffer_ = AllocateLoaderBuffer(bytes, page_lock_, error);
      if (buffer_.data == nullptr) return nullptr;
      bytes_ = bytes;
    }
    return static_cast<uint8_t*>(buffer_.data);
  }

 private:
  const bool page_lock_;
  UploadBuffer buffer_;
  size_t bytes_ = 0;
};

// What a loading thread keeps from one arena to the next. `page_lock`: its
// buffers are asked for as page-locked memory (upload_buffer.h).
struct LoadContext {
  explicit LoadContext(bool page_lock)
      : staging(page_lock),
        file_bytes(page_lock),
        fractions(page_lock),
        maxima(page_lock) {}

  Staging staging;
  Scratch file_bytes;                  // rows as the file holds them
  Scratch fractions;                   // a piece's compact scales
  Scratch maxima;                      // and its rows' maxima
  const float* half_floats = nullptr;  // HalfFloats()
};

// Allocates the arena: device memory, or page-locked host memory the device
// maps.
bool AllocateArena(Arena* arena, std::string* error) {
  if (arena->on_device &&
      g_fail_device_alloc_for_test.load(std::memory_order_relaxed)) {
    arena->memory = nullptr;
    *error = "cudaMalloc failed: simulated out of memory";
    return false;
  }
  if (!arena->on_device &&
      g_fail_host_alloc_for_test.load(std::memory_order_relaxed)) {
    arena->memory = nullptr;
    *error = "cudaHostAlloc failed: simulated out of memory";
    return false;
  }
  const cudaError_t status =
      arena->on_device
          ? cudaMalloc(&arena->memory, arena->bytes)
          : cudaHostAlloc(&arena->memory, arena->bytes,
                          cudaHostAllocMapped | cudaHostAllocPortable);
  if (status != cudaSuccess) {
    arena->memory = nullptr;
    *error = std::string(arena->on_device ? "cudaMalloc" : "cudaHostAlloc") +
             " failed: " + cudaGetErrorString(status);
    return false;
  }
  return true;
}

// Fills the arena with the pieces of `source`: a host arena in place, a
// device arena through the staging buffers.
bool FillArena(const MoeExpertSource& source, const ArenaLayout& layout,
               int32_t experts, int32_t model_dim, int32_t hidden_dim,
               LoadContext* context, Arena* arena, std::string* error) {
  FileReader file;
  if (!file.Open(source, error)) return false;
  const bool on_device = arena->on_device;
  const bool is_int2 = IsMoeInt2Encoding(source.weight_encoding);
  const bool widen_int2 = is_int2 && !layout.native_int2;
  const bool centered_int2 = source.weight_encoding == kMoeWeightsCenteredInt2;
  Staging& staging = context->staging;
  // Reads `arena_bytes` of expert weights into `dst`: directly from the file
  // for INT4 or native INT2, or reading half as many INT2 bytes into scratch
  // and expanding through the lookup table when widening to INT4.
  const auto read_weights = [&](uint64_t offset, uint8_t* dst,
                                size_t arena_bytes) -> bool {
    if (!widen_int2) {
      return file.Read(offset, dst, arena_bytes, error);
    }
    const size_t raw_bytes = arena_bytes / 2;
    uint8_t* raw = context->file_bytes.Get(raw_bytes, error);
    if (raw == nullptr || !file.Read(offset, raw, raw_bytes, error)) {
      return false;
    }
    MoeExpandInt2ToInt4(raw, raw_bytes, centered_int2, dst);
    return true;
  };
  // Host memory into the arena.
  const auto put = [&](uint8_t* target, const void* data, size_t bytes) {
    if (!on_device) {
      std::memcpy(target, data, bytes);
      return true;
    }
    for (size_t done = 0; done < bytes;) {
      const size_t chunk = std::min(bytes - done, kStagingBytes);
      uint8_t* staged = staging.Next(error);
      if (staged == nullptr) return false;
      std::memcpy(staged, static_cast<const uint8_t*>(data) + done, chunk);
      if (!staging.Send(target + done, chunk, error)) return false;
      done += chunk;
    }
    return true;
  };
  auto* base = static_cast<uint8_t*>(arena->memory);
  for (int i = 0; i < kPieces; ++i) {
    if (source.sizes[i] == 0) continue;
    uint8_t* target = base + layout.offsets[i];
    const size_t in_bytes = source.sizes[i];
    if (layout.compact && i >= 3 && i < 6) {
      // Row by row: the maximum as FP16, the blocks as fractions of it.
      const size_t rows = i < 5 ? static_cast<size_t>(hidden_dim) * experts
                                : static_cast<size_t>(model_dim) * experts;
      const size_t scale_in = source.scale_type == 0 ? 4 : 2;
      // A scale of the file is the scale of `repeat` blocks of the arena.
      const size_t repeat = layout.scale_repeat[i - 3];
      const size_t file_blocks = in_bytes / scale_in / rows;
      const size_t blocks = file_blocks * repeat;
      const size_t row_in = file_blocks * scale_in;
      const size_t rows_per_chunk =
          std::max<size_t>(1, kScaleChunkBytes / row_in);
      std::vector<float> row(blocks);
      // A device arena's fractions are made in host memory, each row in its
      // place, and copied once the piece is whole.
      uint8_t* fractions = target;
      if (on_device) {
        fractions = context->fractions.Get(rows * blocks, error);
        if (fractions == nullptr) return false;
      }
      auto* maxima = reinterpret_cast<uint16_t*>(
          context->maxima.Get(rows * sizeof(uint16_t), error));
      uint8_t* file_bytes =
          context->file_bytes.Get(rows_per_chunk * row_in, error);
      if (maxima == nullptr || file_bytes == nullptr) return false;
      for (size_t r0 = 0; r0 < rows; r0 += rows_per_chunk) {
        const size_t n = std::min(rows_per_chunk, rows - r0);
        if (!file.Read(source.offsets[i] + r0 * row_in, file_bytes, n * row_in,
                       error)) {
          return false;
        }
        for (size_t r = 0; r < n; ++r) {
          const uint8_t* in = file_bytes + r * row_in;
          if (scale_in == 4) {
            std::memcpy(row.data(), in, row_in);
          } else {
            for (size_t b = 0; b < file_blocks; ++b) {
              uint16_t bits = 0;
              std::memcpy(&bits, in + b * sizeof(bits), sizeof(bits));
              row[b] = context->half_floats[bits];
            }
          }
          if (centered_int2) {
            MoeHalveScales(row.data(), file_blocks);
          }
          if (repeat > 1) {
            // Each scale to the blocks it covers, in place: from the last
            // scale back, as its blocks lie at or behind it.
            for (size_t b = file_blocks; b-- > 0;) {
              const float scale = row[b];
              std::fill_n(row.data() + b * repeat, repeat, scale);
            }
          }
          const size_t at = ArenaRow(layout, r0 + r, experts, rows / experts);
          LiteRtNvidiaCompactScaleRow(row.data(), static_cast<int32_t>(blocks),
                                      fractions + at * blocks, maxima + at);
        }
      }
      if ((on_device && !put(target, fractions, rows * blocks)) ||
          !put(base + layout.max_offsets[i - 3], maxima,
               rows * sizeof(uint16_t))) {
        return false;
      }
      continue;
    }
    if (layout.expert_major && i < 3) {
      // The file holds the rows of an output channel together, one per
      // expert; each goes to its expert's rows. A device arena gets them
      // through its own memory: the place of the piece's block scales,
      // which are loaded after the weights, takes a chunk's rows as the
      // file has them, and a kernel carries them from there to their
      // experts. Nothing else on the device is needed for it.
      const size_t channels = i < 2 ? hidden_dim : model_dim;
      const size_t arena_row_bytes = layout.bytes[i] / channels / experts;
      const size_t arena_channel_bytes = arena_row_bytes * experts;
      const size_t file_row_bytes = in_bytes / channels / experts;
      const size_t file_channel_bytes = file_row_bytes * experts;
      uint8_t* model_rows = base + layout.offsets[i + 3];
      const size_t chunk_bytes =
          on_device ? std::min<size_t>(kStagingBytes,
                                       source.sizes[i + 3] /
                                           (source.scale_type == 0 ? 4 : 2) *
                                           layout.scale_repeat[i])
                    : kStagingBytes;
      const size_t channels_per_chunk = chunk_bytes / arena_channel_bytes;
      if (channels_per_chunk == 0) {
        *error = "the rows of a channel do not fit the staging buffer";
        return false;
      }
      for (size_t c0 = 0; c0 < channels; c0 += channels_per_chunk) {
        const size_t n = std::min(channels_per_chunk, channels - c0);
        const uint64_t offset = source.offsets[i] + c0 * file_channel_bytes;
        if (on_device) {
          uint8_t* staged = staging.Next(error);
          if (staged == nullptr ||
              !read_weights(offset, staged, n * arena_channel_bytes) ||
              !staging.Copy(model_rows, n * arena_channel_bytes, error) ||
              !CudaOk(
                  LiteRtNvidiaLaunchMoeExpertRows(
                      model_rows, target, static_cast<int32_t>(c0),
                      static_cast<int32_t>(n), experts,
                      static_cast<int32_t>(channels),
                      static_cast<int32_t>(arena_row_bytes), staging.stream()),
                  "LiteRtNvidiaLaunchMoeExpertRows", error) ||
              !staging.Mark(error)) {
            return false;
          }
          continue;
        }
        uint8_t* file_bytes =
            context->file_bytes.Get(n * file_channel_bytes, error);
        if (file_bytes == nullptr ||
            !file.Read(offset, file_bytes, n * file_channel_bytes, error)) {
          return false;
        }
        for (size_t row = 0; row < n * experts; ++row) {
          uint8_t* dst =
              target + ArenaRow(layout, c0 * experts + row, experts, channels) *
                           arena_row_bytes;
          const uint8_t* src = file_bytes + row * file_row_bytes;
          if (widen_int2) {
            MoeExpandInt2ToInt4(src, file_row_bytes, centered_int2, dst);
          } else {
            std::memcpy(dst, src, arena_row_bytes);
          }
        }
      }
      continue;
    }
    if (i < 3 && widen_int2) {
      const size_t arena_bytes = layout.bytes[i];
      for (size_t done = 0; done < arena_bytes;) {
        const size_t chunk = std::min(arena_bytes - done, kStagingBytes);
        uint8_t* out = target + done;
        if (on_device && (out = staging.Next(error)) == nullptr) return false;
        if (!read_weights(source.offsets[i] + done / 2, out, chunk)) {
          return false;
        }
        if (on_device && !staging.Send(target + done, chunk, error)) {
          return false;
        }
        done += chunk;
      }
      continue;
    }
    const bool convert = ConvertsPiece(source, i);
    if (i >= 3 && i < 6 && IsMoeInt2Encoding(source.weight_encoding)) {
      *error = "INT2 expert encodings require compact scales";
      return false;
    }
    if (i >= 3 && i < 6 && layout.scale_repeat[i - 3] != 1) {
      // Scales as the file holds them are not the arena's.
      *error = "expert scales of blocks wider than the kernels' load compact";
      return false;
    }
    for (size_t done = 0; done < in_bytes;) {
      const size_t chunk = std::min(in_bytes - done, kStagingBytes);
      const size_t out_done = convert ? done / 2 : done;
      uint8_t* out = target + out_done;
      if (on_device && (out = staging.Next(error)) == nullptr) return false;
      if (!convert) {
        if (!file.Read(source.offsets[i] + done, out, chunk, error)) {
          return false;
        }
      } else {
        uint8_t* file_bytes = context->file_bytes.Get(chunk, error);
        if (file_bytes == nullptr ||
            !file.Read(source.offsets[i] + done, file_bytes, chunk, error)) {
          return false;
        }
        for (size_t v = 0; v < chunk / sizeof(float); ++v) {
          float value = 0.0f;
          std::memcpy(&value, file_bytes + v * sizeof(float), sizeof(float));
          const uint16_t half = FloatToHalfBits(value);
          std::memcpy(out + v * sizeof(half), &half, sizeof(half));
        }
      }
      if (on_device && !staging.Send(target + out_done,
                                     convert ? chunk / 2 : chunk, error)) {
        return false;
      }
      done += chunk;
    }
  }
  return !on_device || staging.Wait(error);
}

// Builds kernel piece pointers for an arena at `device_base`.
LiteRtNvidiaMoeArena MakeArenaPointers(const MoeExpertSource& source,
                                       const ArenaLayout& layout,
                                       bool group_rows, void* device_base,
                                       bool on_device) {
  auto* device_bytes = static_cast<uint8_t*>(device_base);
  const bool routed = source.router_scale_type >= 0;
  const bool dense = source.dense_scale_type >= 0;
  LiteRtNvidiaMoeArena pointers = {
      device_bytes + layout.offsets[0],
      device_bytes + layout.offsets[1],
      device_bytes + layout.offsets[2],
      device_bytes + layout.offsets[3],
      device_bytes + layout.offsets[4],
      device_bytes + layout.offsets[5],
      routed ? device_bytes + layout.offsets[6] : nullptr,
      routed ? device_bytes + layout.offsets[7] : nullptr,
      dense ? device_bytes + layout.offsets[8] : nullptr,
      dense ? device_bytes + layout.offsets[10] : nullptr,
      dense ? device_bytes + layout.offsets[12] : nullptr,
      dense ? device_bytes + layout.offsets[13] : nullptr,
      layout.compact ? device_bytes + layout.max_offsets[0] : nullptr,
      layout.compact ? device_bytes + layout.max_offsets[1] : nullptr,
      layout.compact ? device_bytes + layout.max_offsets[2] : nullptr,
      layout.compact ? 1 : 0,
      layout.expert_major ? 1 : 0,
      (group_rows && source.weight_encoding != kMoeWeightsInt8) ? 1 : 0,
      on_device ? 0 : 1};
  pointers.weight_bits = layout.native_int2 ? 2 : 4;
  pointers.centered =
      (layout.native_int2 && source.weight_encoding == kMoeWeightsCenteredInt2)
          ? 1
          : 0;
  return pointers;
}

// Points the router and dense pieces of `pointers` at the hosted arena's
// copy of them in device memory, where it has one: the same bytes at the same
// offsets from the first of them.
void UsePinnedPieces(const Arena& arena, const ArenaLayout& layout,
                     LiteRtNvidiaMoeArena* pointers) {
  if (arena.on_device || arena.pinned_memory == nullptr) return;
  const auto* pinned = static_cast<const uint8_t*>(arena.pinned_memory);
  const auto piece = [&layout, pinned](int i) {
    return pinned + (layout.offsets[i] - layout.offsets[6]);
  };
  if (pointers->router != nullptr) {
    pointers->router = piece(6);
    pointers->router_scales = piece(7);
  }
  if (pointers->dense_gate_up != nullptr) {
    pointers->dense_gate_up = piece(8);
    pointers->dense_gate_up_scales = piece(10);
    pointers->dense_down = piece(12);
    pointers->dense_down_scales = piece(13);
  }
}

// Copies the router and dense pieces of a filled host arena to its device
// memory for them, and waits for the copy: a small one may still be under way
// when cudaMemcpy returns, and the streams that read the pieces do not wait
// for the default stream. A failed copy frees that memory: the kernels then
// read the pieces in host memory.
void FillPinnedPieces(const ArenaLayout& layout, Arena* arena) {
  if (arena->pinned_memory == nullptr) return;
  if (!arena->on_device && arena->memory != nullptr &&
      cudaMemcpy(arena->pinned_memory,
                 static_cast<const uint8_t*>(arena->memory) + layout.offsets[6],
                 arena->pinned_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
      cudaStreamSynchronize(nullptr) == cudaSuccess) {
    return;
  }
  static_cast<void>(cudaGetLastError());
  cudaFree(arena->pinned_memory);
  arena->pinned_memory = nullptr;
  arena->pinned_bytes = 0;
}

// Where the kernels find the pieces, and how they are to read them.
bool SetArenaPointers(const MoeExpertSource& source, const ArenaLayout& layout,
                      bool group_rows, Arena* arena, std::string* error) {
  void* device_base = arena->memory;
  if (!arena->on_device &&
      cudaHostGetDevicePointer(&device_base, arena->memory, 0) != cudaSuccess) {
    *error = "cudaHostGetDevicePointer failed";
    return false;
  }
  arena->pointers = MakeArenaPointers(source, layout, group_rows, device_base,
                                      arena->on_device);
  UsePinnedPieces(*arena, layout, &arena->pointers);
  return true;
}

// Shared box held by an unattached deserialized MoePlugin so that when the
// first plugin of an engine attaches and triggers a parallel batch load of all
// announced layers, the other plugins of the engine take ownership of their
// preloaded arenas without the global registry holding strong references.
struct AnnouncedArenaBox {
  std::mutex mutex;
  std::shared_ptr<Arena> arena;
};

// An arena to load, and what became of it.
struct ArenaLoad {
  MoeExpertSource source;
  int32_t experts = 0;
  int32_t top_k = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  ArenaLayout layout;
  std::shared_ptr<Arena> arena;  // null once the load has failed
  std::string error;
  double seconds = 0.0;
  // How many plugins announced the arena (a looped layer's arena is read
  // several times a token) and its place in the order of the announcements.
  size_t use_count = 1;
  size_t announce_order = 0;
  std::vector<std::weak_ptr<AnnouncedArenaBox>> boxes;
};

// The threads that load a batch of arenas, a layer each at a time:
// LITERT_NVIDIA_MOE_LOAD_THREADS, four by default. A thread reads the page
// cache at about the rate one stream copies to the device, so the device's
// link is the limit from three or four threads on.
int LoadThreads() {
  return static_cast<int>(std::clamp<int64_t>(
      EnvInt64("LITERT_NVIDIA_MOE_LOAD_THREADS", 4), 1, 16));
}

// The order of the experts' rows in an arena: expert by expert, so that the
// rows a routed expert reads follow each other. In the model's order they
// lie among the rows of the 127 other experts, 1.4 kB every 180 kB for
// Gemma 4 26B-A4B's gate projection, and the device fetches part of the
// neighbours with every one of them. LITERT_NVIDIA_MOE_EXPERT_MAJOR=0 keeps
// the model's order, to compare the two.
bool ExpertMajorArenas() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_EXPERT_MAJOR");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// Whether the kernels group a verify step's rows by expert
// (LiteRtNvidiaMoeArena::group_rows), so that an expert's weights are read
// once for the rows routed to it: on an integrated GPU, which reads its
// weights at the host's memory bandwidth (the RTX Spark), and on a discrete
// one, where the grouped launch made Gemma 4 26B's verify step 13% faster
// than the rows' own launches (the RTX 5080 at 8k tokens, 2026-11-16).
// LITERT_NVIDIA_MOE_GROUP_ROWS=0 gives each row its own launches instead, to
// compare.
bool GroupRows() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_GROUP_ROWS");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// Whether eligible INT2 expert arenas on the device keep the model file's
// 2-bit weights instead of widening to INT4. LITERT_NVIDIA_MOE_NATIVE_INT2=0
// restores widening for comparison.
bool NativeInt2Arenas() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_NATIVE_INT2");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// How the plugins of an engine being built have prefill's tokens reach the
// experts' GEMM (LiteRtNvidiaMoeShape::unique_rows): each token's row scaled
// once and gathered by the GEMM, where it used to be scaled and written once
// per expert the token routes to, with the rows that pad the experts' blocks,
// and read back by the GEMM: the same output bit for bit.
// LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS=0 builds the engine the old way. Read
// when a plugin is created for a build; a deserialized engine keeps what it
// was built with (kUniqueRowsField).
bool PrefillUniqueRows() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// CreateMoePlugin with the plugin's way for prefill's rows given.
nvinfer1::IPluginV3* NewMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t gate, const MoeExpertSource& source, bool routed, float norm_eps,
    float router_multiplier, bool block, int32_t dense_gate,
    float residual_multiplier, bool slot_rows, bool unique_rows,
    bool logits_routed = false, int32_t logits_offset = 0,
    bool logits_renormalize = true, bool select_bf16_prob = false,
    bool logits_fp32 = false, int64_t post_alloc_bytes = 0,
    bool post_alloc_device = false, float gate_softcap = 0.0f,
    float up_softcap = 0.0f) noexcept;

// Per-execution-context group owning one MoePrefillPassTracker, one side
// stream, and its fork/done events (Amendment A2). Keyed by the identity of
// IPluginResourceContext* (never dereferenced) and held weakly in Registry so
// the group dies with its last attached MoePlugin instance.
struct PrefillPrefetchGroup {
  explicit PrefillPrefetchGroup(const void* key) : context_key(key) {}
  ~PrefillPrefetchGroup() {
    if (done_event != nullptr) cudaEventDestroy(done_event);
    if (fork_event != nullptr) cudaEventDestroy(fork_event);
    if (prefetch_stream != nullptr) cudaStreamDestroy(prefetch_stream);
  }

  const void* context_key = nullptr;  // identity only, never dereferenced
  std::mutex mutex;
  bool disabled = false;
  bool has_stream = false;
  cudaStream_t bound_stream = nullptr;
  bool has_anchor = false;
  int32_t anchor_arena_id = -1;
  bool last_capturing = false;
  bool issued = false;
  uint64_t issued_capture_id = 0;
  MoePrefillPassTracker tracker;
  std::map<int32_t, std::shared_ptr<Arena>> member_arenas;
  cudaStream_t prefetch_stream = nullptr;
  cudaEvent_t fork_event = nullptr;
  cudaEvent_t done_event = nullptr;
};

struct PrefillPrefetchPlan {
  bool join_before = false;
  bool copy_inline = false;
  bool use_prefetch_ptrs = false;
  cudaEvent_t done_event = nullptr;
  std::shared_ptr<Arena> prefetch_next;
  cudaStream_t prefetch_stream = nullptr;
  cudaEvent_t fork_event = nullptr;
};

struct PendingPromotionBatch {
  std::vector<std::weak_ptr<Arena>> arenas;
  uint64_t planned_free_after = 0;
  uint64_t post_alloc_hint = 0;
  bool manual_mode = false;
  bool has_hint = false;
};

struct Registry {
  std::mutex mutex;
  // Non-owning index: arenas are owned by the plugins attached to them and are
  // freed automatically when the last engine/plugin referencing them dies.
  std::map<std::string, std::weak_ptr<Arena>> arenas;
  // The arenas the plugins of deserialized engines will ask for, with their
  // cumulative use counts and announcement order, until the first of them is
  // asked for.
  std::vector<std::pair<std::string, ArenaLoad>> announced;
  size_t next_announce_order = 0;
  // The largest hints of the announced plugins: of those that count the
  // static inputs as the model declares them, and of those that count them
  // as the engine holds them on the device.
  uint64_t announced_post_alloc_hint = 0;
  uint64_t announced_post_alloc_device_hint = 0;
  uint64_t next_batch_id = 1;
  int32_t next_arena_id = 1;
  std::map<uint64_t, PendingPromotionBatch> pending_batches;
  std::map<const void*, std::weak_ptr<PrefillPrefetchGroup>> prefetch_groups;
  // Shared device prefill prefetch buffer sized to the largest hosted arena.
  void* prefetch_buffer = nullptr;
  size_t prefetch_buffer_bytes = 0;
  size_t device_bytes = 0;
  size_t host_bytes = 0;
  // Test-only retention for standalone LoadMoeArena() calls without a plugin.
  std::vector<std::shared_ptr<Arena>> test_loaded_arenas;
};

Registry& GetRegistry() {
  static auto* const registry = new Registry();
  return *registry;
}

void DestroyRegisteredArena(Arena* arena) {
  if (arena == nullptr) return;
  void* prefetch_to_free = nullptr;
  if (arena->registered_in_registry) {
    // Declare keep_alive outside the lock so no other Arena can drop to zero
    // refcount while registry.mutex is held.
    std::vector<std::shared_ptr<Arena>> keep_alive;
    Registry& registry = GetRegistry();
    {
      std::lock_guard<std::mutex> lock(registry.mutex);
      if (arena->on_device) {
        registry.device_bytes = registry.device_bytes >= arena->bytes
                                    ? registry.device_bytes - arena->bytes
                                    : 0;
      } else {
        registry.host_bytes = registry.host_bytes >= arena->bytes
                                  ? registry.host_bytes - arena->bytes
                                  : 0;
      }
      if (!arena->registry_key.empty()) {
        auto it = registry.arenas.find(arena->registry_key);
        if (it != registry.arenas.end() && it->second.expired()) {
          registry.arenas.erase(it);
        }
      }
      for (auto it = registry.pending_batches.begin();
           it != registry.pending_batches.end();) {
        const bool any_live = std::any_of(
            it->second.arenas.begin(), it->second.arenas.end(),
            [](const std::weak_ptr<Arena>& w) { return !w.expired(); });
        if (!any_live) {
          it = registry.pending_batches.erase(it);
        } else {
          ++it;
        }
      }
      if (registry.prefetch_buffer != nullptr) {
        bool any_prefetch = false;
        for (auto it = registry.arenas.begin(); it != registry.arenas.end();) {
          if (auto live = it->second.lock()) {
            if (!live->on_device && live->use_prefetch_buffer) {
              any_prefetch = true;
            }
            keep_alive.push_back(std::move(live));
            ++it;
          } else {
            it = registry.arenas.erase(it);
          }
        }
        if (!any_prefetch) {
          prefetch_to_free = registry.prefetch_buffer;
          registry.prefetch_buffer = nullptr;
          registry.prefetch_buffer_bytes = 0;
        }
      }
    }
  }
  RelaxedCaptureScope relaxed;
  if (prefetch_to_free != nullptr) {
    cudaFree(prefetch_to_free);
  }
  delete arena;
}

void DisablePrefetchGroupLocked(PrefillPrefetchGroup* group,
                                const char* reason) {
  if (group == nullptr) return;
  if (!group->disabled) {
    group->disabled = true;
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] async prefill prefetch disabled for "
                 "context %p (%s); using inline copy\n",
                 group->context_key, reason);
  }
  group->issued = false;
  group->issued_capture_id = 0;
}

std::shared_ptr<PrefillPrefetchGroup> GetOrCreatePrefetchGroup(
    const void* context_key) {
  if (context_key == nullptr) {
    // Null resource context gives this instance a group of its own that stays
    // on inline copy (Amendment A2.1).
    auto standalone = std::make_shared<PrefillPrefetchGroup>(nullptr);
    standalone->disabled = true;
    return standalone;
  }
  Registry& registry = GetRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (auto it = registry.prefetch_groups.begin();
       it != registry.prefetch_groups.end();) {
    if (it->second.expired()) {
      it = registry.prefetch_groups.erase(it);
    } else {
      ++it;
    }
  }
  const auto found = registry.prefetch_groups.find(context_key);
  if (found != registry.prefetch_groups.end()) {
    if (auto existing = found->second.lock()) {
      return existing;
    }
  }
  auto created = std::make_shared<PrefillPrefetchGroup>(context_key);
  registry.prefetch_groups[context_key] = created;
  return created;
}

void RegisterArenaInPrefetchGroup(
    const std::shared_ptr<PrefillPrefetchGroup>& group,
    const std::shared_ptr<Arena>& arena) {
  if (group == nullptr || arena == nullptr || arena->arena_id <= 0) return;
  std::lock_guard<std::mutex> lock(group->mutex);
  if (group->context_key == nullptr) return;
  if (group->member_arenas.count(arena->arena_id) != 0) {
    DisablePrefetchGroupLocked(group.get(), "two members share the same arena");
    return;
  }
  group->member_arenas.emplace(arena->arena_id, arena);
}

PrefillPrefetchPlan PreparePrefillPrefetch(PrefillPrefetchGroup* group,
                                           const Arena* arena,
                                           bool is_hosted_prefetchable,
                                           cudaStream_t stream) {
  PrefillPrefetchPlan plan;
  plan.copy_inline = is_hosted_prefetchable;
  plan.use_prefetch_ptrs = is_hosted_prefetchable;
  if (!MoePrefillPrefetchEnabled() || group == nullptr || arena == nullptr ||
      arena->arena_id <= 0) {
    return plan;
  }

  std::lock_guard<std::mutex> lock(group->mutex);
  if (group->disabled) {
    return plan;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  unsigned long long cap_id_raw = 0;
  const cudaError_t cap_err =
      cudaStreamGetCaptureInfo(stream, &cap_status, &cap_id_raw);
  if (cap_err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    DisablePrefetchGroupLocked(group, "cudaStreamGetCaptureInfo failed");
    return plan;
  }
  const bool capturing = (cap_status != cudaStreamCaptureStatusNone);
  const uint64_t capture_id = capturing ? static_cast<uint64_t>(cap_id_raw) : 0;

  // A2.2: single bound stream per context group.
  if (!group->has_stream) {
    group->has_stream = true;
    group->bound_stream = stream;
  } else if (group->bound_stream != stream) {
    DisablePrefetchGroupLocked(group,
                               "prefill enqueue arrived on a different stream");
    return plan;
  }

  // A2.2 / A2.3: anchor on first prefill enqueue; capture status may only
  // change at the pass anchor.
  if (!group->has_anchor) {
    group->has_anchor = true;
    group->anchor_arena_id = arena->arena_id;
    group->last_capturing = capturing;
  } else if (capturing != group->last_capturing) {
    if (arena->arena_id != group->anchor_arena_id) {
      DisablePrefetchGroupLocked(
          group, "stream capture status changed away from pass anchor");
      return plan;
    }
    if (group->last_capturing && !capturing) {
      // A2.4: capture ended unjoined/failed; clear issued without joining.
      group->issued = false;
      group->issued_capture_id = 0;
    }
    group->last_capturing = capturing;
  }

  // Never join an event recorded in a previous (ended/failed) capture.
  if (group->issued && (!capturing || capture_id != group->issued_capture_id)) {
    group->issued = false;
    group->issued_capture_id = 0;
  }

  // Create side stream and events lazily outside capture only.
  if (!capturing && group->prefetch_stream == nullptr) {
    RelaxedCaptureScope relaxed;
    if (cudaStreamCreateWithFlags(&group->prefetch_stream,
                                  cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&group->fork_event, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&group->done_event, cudaEventDisableTiming) !=
            cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      if (group->done_event != nullptr) {
        cudaEventDestroy(group->done_event);
        group->done_event = nullptr;
      }
      if (group->fork_event != nullptr) {
        cudaEventDestroy(group->fork_event);
        group->fork_event = nullptr;
      }
      if (group->prefetch_stream != nullptr) {
        cudaStreamDestroy(group->prefetch_stream);
        group->prefetch_stream = nullptr;
      }
      DisablePrefetchGroupLocked(group,
                                 "failed to create prefetch stream/events");
      return plan;
    }
  }

  const MoePrefillStep step =
      group->tracker.OnEnqueue(arena->arena_id, is_hosted_prefetchable);

  if (step.join_stale && group->issued) {
    plan.join_before = true;
    plan.done_event = group->done_event;
    group->issued = false;
    group->issued_capture_id = 0;
  }

  if (step.arena_action == MoePrefetchAction::kJoinPrefetched) {
    if (group->issued) {
      plan.join_before = true;
      plan.done_event = group->done_event;
      plan.copy_inline = false;
      plan.use_prefetch_ptrs = is_hosted_prefetchable;
      group->issued = false;
      group->issued_capture_id = 0;
    } else {
      // A2.4: tracker suggestion was not forked (uncaptured pass) -> inline.
      plan.copy_inline = is_hosted_prefetchable;
      plan.use_prefetch_ptrs = is_hosted_prefetchable;
    }
  } else if (step.arena_action == MoePrefetchAction::kCopyInline) {
    plan.copy_inline = is_hosted_prefetchable;
    plan.use_prefetch_ptrs = is_hosted_prefetchable;
  } else {
    plan.copy_inline = false;
    plan.use_prefetch_ptrs = false;
  }

  // A2.4: fork next prefetch only while capturing.
  if (step.prefetch_next >= 0 && capturing &&
      group->prefetch_stream != nullptr) {
    const auto next_it = group->member_arenas.find(step.prefetch_next);
    if (next_it != group->member_arenas.end()) {
      const std::shared_ptr<Arena>& next_arena = next_it->second;
      if (next_arena != nullptr && !next_arena->on_device &&
          next_arena->use_prefetch_buffer &&
          next_arena->prefetch_buffer != nullptr &&
          next_arena->prefetch_buffer_bytes >= next_arena->bytes) {
        plan.prefetch_next = next_arena;
        plan.prefetch_stream = group->prefetch_stream;
        plan.fork_event = group->fork_event;
        plan.done_event = group->done_event;
        group->issued = true;
        group->issued_capture_id = capture_id;
      }
    }
  }
  return plan;
}

// The bytes of a hosted arena that prefill reads from the prefetch buffer:
// the experts' only where the router and dense pieces are on the device.
size_t PrefetchCopyBytes(const Arena& arena) {
  return arena.pinned_memory != nullptr ? arena.expert_bytes : arena.bytes;
}

void ForkNextPrefillPrefetch(PrefillPrefetchGroup* group,
                             const PrefillPrefetchPlan& plan, bool launch_ok,
                             cudaStream_t stream) {
  if (plan.prefetch_next == nullptr || group == nullptr) return;
  if (!launch_ok) {
    std::lock_guard<std::mutex> lock(group->mutex);
    group->issued = false;
    group->issued_capture_id = 0;
    return;
  }
  const cudaError_t fork_err = cudaEventRecord(plan.fork_event, stream);
  const cudaError_t wait_err =
      fork_err == cudaSuccess
          ? cudaStreamWaitEvent(plan.prefetch_stream, plan.fork_event, 0)
          : fork_err;
  const cudaError_t copy_err =
      wait_err == cudaSuccess
          ? cudaMemcpyAsync(plan.prefetch_next->prefetch_buffer,
                            plan.prefetch_next->memory,
                            PrefetchCopyBytes(*plan.prefetch_next),
                            cudaMemcpyHostToDevice, plan.prefetch_stream)
          : wait_err;
  const cudaError_t done_err =
      copy_err == cudaSuccess
          ? cudaEventRecord(plan.done_event, plan.prefetch_stream)
          : copy_err;
  if (done_err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    std::lock_guard<std::mutex> lock(group->mutex);
    DisablePrefetchGroupLocked(group, "async prefetch CUDA operation failed");
  }
}

void SyncHostedPrefetchPointers(
    Registry* registry,
    std::vector<std::shared_ptr<Arena>>* keep_alive = nullptr) {
  for (auto it = registry->arenas.begin(); it != registry->arenas.end();) {
    auto a = it->second.lock();
    if (!a) {
      it = registry->arenas.erase(it);
      continue;
    }
    if (!a->on_device && a->use_prefetch_buffer) {
      a->prefetch_buffer = registry->prefetch_buffer;
      a->prefetch_buffer_bytes = registry->prefetch_buffer_bytes;
    }
    if (keep_alive != nullptr) {
      keep_alive->push_back(std::move(a));
    }
    ++it;
  }
}

bool EnsurePrefetchBuffer(
    Registry* registry, size_t needed_bytes,
    std::vector<std::shared_ptr<Arena>>* keep_alive = nullptr) {
  if (needed_bytes == 0) return true;
  if (g_fail_device_alloc_for_test.load(std::memory_order_relaxed)) {
    return false;
  }
  if (registry->prefetch_buffer != nullptr &&
      registry->prefetch_buffer_bytes >= needed_bytes) {
    return true;
  }
  void* new_buf = nullptr;
  if (CudaMallocForArena(&new_buf, needed_bytes) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (registry->prefetch_buffer != nullptr) {
    static_cast<void>(cudaDeviceSynchronize());
    cudaFree(registry->prefetch_buffer);
  }
  registry->prefetch_buffer = new_buf;
  registry->prefetch_buffer_bytes = needed_bytes;
  SyncHostedPrefetchPointers(registry, keep_alive);
  return true;
}

size_t StageBytesForLoad(const ArenaLoad& load, bool native_int2,
                         int32_t slots) {
  const LiteRtNvidiaMoeShape shape = {
      1,          load.top_k, load.experts, load.model_dim, load.hidden_dim,
      /*gate=*/1, 0};
  LiteRtNvidiaMoeArena arena{};
  arena.compact_scales =
      (load.source.weight_encoding != kMoeWeightsInt8) ? 1 : 0;
  arena.weight_bits = native_int2 ? 2 : 4;
  arena.centered =
      (native_int2 && load.source.weight_encoding == kMoeWeightsCenteredInt2)
          ? 1
          : 0;
  return LiteRtNvidiaMoeStageBytes(&shape, &arena, slots);
}

// StageBytesForLoad for a loaded arena.
size_t StageBytesForArena(const Arena& arena, int32_t slots) {
  const LiteRtNvidiaMoeShape shape = {1,
                                      arena.top_k,
                                      arena.experts,
                                      arena.model_dim,
                                      arena.hidden_dim,
                                      /*gate=*/1,
                                      0};
  LiteRtNvidiaMoeArena pieces{};
  pieces.compact_scales = arena.layout.compact ? 1 : 0;
  pieces.weight_bits = arena.layout.native_int2 ? 2 : 4;
  pieces.centered = (arena.layout.native_int2 &&
                     arena.source.weight_encoding == kMoeWeightsCenteredInt2)
                        ? 1
                        : 0;
  return LiteRtNvidiaMoeStageBytes(&shape, &pieces, slots);
}

struct LoadArenasSummary {
  int threads = 0;
  uint64_t planned_free_after = 0;
  MoePlacementForce force = MoePlacementForce::kNone;
  bool manual_mode = false;
  bool has_hint = false;
};

// Loads the arenas of `loads`, several at a time, and returns loading metadata.
LoadArenasSummary LoadArenas(std::vector<ArenaLoad>& loads,
                             uint64_t post_alloc_model_hint,
                             uint64_t post_alloc_device_hint,
                             Registry* registry) {
  // The hint the log shows: the larger of the batch's.
  const uint64_t post_alloc_hint =
      std::max(post_alloc_model_hint, post_alloc_device_hint);
  // The arenas load before the engines' activations and the KV caches, so
  // "free" here overstates what stays free. When placement is automatic with
  // no explicit reserve and a post-arena hint exists (serialized field or
  // LITERT_NVIDIA_MOE_POST_ALLOC_MB), we plan conservatively with
  // PlanMoePlacementV2 and a 2 MiB granule, then promote planner-hosted arenas
  // that fit on the first uncaptured enqueue. Setting
  // LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB explicitly selects manual reserve mode
  // (ignoring the hint, result final), and
  // LITERT_NVIDIA_MOE_PLACEMENT=host|host_staged|device forces a side.
  int64_t parsed_reserve_mb = kMoeDefaultDeviceReserveMb;
  const bool explicit_reserve =
      ParseEnvInt64("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", &parsed_reserve_mb);
  const int64_t reserve_mb =
      explicit_reserve ? parsed_reserve_mb : kMoeDefaultDeviceReserveMb;
  const char* placement_env = std::getenv("LITERT_NVIDIA_MOE_PLACEMENT");
  const bool forced_host_staged =
      placement_env != nullptr &&
      std::strcmp(placement_env, "host_staged") == 0;
  const MoePlacementForce force = forced_host_staged
                                      ? MoePlacementForce::kHost
                                      : ParseMoePlacementForce(placement_env);
  const bool manual_mode =
      force != MoePlacementForce::kNone || explicit_reserve;
  const bool expert_major = ExpertMajorArenas();
  const bool group_rows = GroupRows();
  const bool native_int2_enabled = NativeInt2Arenas();
  const bool host_staging_enabled = MoeHostStagingEnabled();
  const int32_t stage_slots_cfg = MoeStageSlotsConfig();
  const bool stage_sticky = MoeStageStickyEnabled();
  const bool staging_wanted =
      host_staging_enabled &&
      (force == MoePlacementForce::kNone || forced_host_staged);
  const bool block_staging = MoeBlockStagingEnabled();
  const bool pin_dense = MoePinDenseEnabled();

  // Lay out every arena first so PlanMoePlacementV2 can decide cost-aware
  // placement (including decode stage buffers and the shared prefill prefetch
  // buffer) with one initial cudaMemGetInfo query; a per-arena cudaMemGetInfo
  // guard still checks fresh free memory before each device allocation (unless
  // free bytes are injected for tests), and a failed device cudaMalloc falls
  // back to host memory instead of dropping the layer.
  std::vector<size_t> valid_indices;
  std::vector<MoeArenaCost> arena_costs;
  std::vector<uint8_t> arena_expert_major;
  std::vector<uint8_t> stage_eligible;
  std::vector<uint8_t> native_int2_host_eligible;
  std::vector<uint64_t> widened_totals;
  // The arenas of layer blocks that the staged layer-block launch can read:
  // a batch with one is planned by PlanMoeOffload.
  std::vector<uint8_t> multi_row_flags;
  valid_indices.reserve(loads.size());
  arena_costs.reserve(loads.size());
  arena_expert_major.reserve(loads.size());
  stage_eligible.reserve(loads.size());
  native_int2_host_eligible.reserve(loads.size());
  widened_totals.reserve(loads.size());
  for (size_t i = 0; i < loads.size(); ++i) {
    ArenaLoad& load = loads[i];
    // The experts' block scales are stored compact for INT4/INT2: a byte per
    // block as the fraction of the row's FP16 maximum, half the bytes of FP16
    // scales (the 26B: 1.43 GB to 0.72, reproduced to 0.3% at the 99th
    // percentile) at the same decode speed, the format being a compile-time
    // choice of the kernels. INT8 experts keep raw weights and FP32 per-row
    // scales in the model's row order.
    const bool is_int8 = load.source.weight_encoding == kMoeWeightsInt8;
    const bool routed = load.source.router_scale_type >= 0;
    const bool dense = load.source.dense_scale_type >= 0;
    const bool try_native_int2 =
        (force != MoePlacementForce::kHost || forced_host_staged) && !routed &&
        !dense &&
        MoeNativeInt2Arena(load.source.weight_encoding, load.model_dim,
                           load.hidden_dim, /*on_device=*/true,
                           native_int2_enabled);
    if (!LayoutArena(load.source, load.experts, load.model_dim, load.hidden_dim,
                     /*compact=*/!is_int8, /*native_int2=*/try_native_int2,
                     &load.layout)) {
      load.error = "the expert pieces do not match the layer's shape";
      continue;
    }
    bool em = false;
    if (!is_int8) {
      const size_t channel_bytes = static_cast<size_t>(load.experts) *
                                   std::max(load.model_dim, load.hidden_dim) /
                                   2;
      em = expert_major && channel_bytes <= kStagingBytes;
    }
    uint64_t widened_total = static_cast<uint64_t>(load.layout.total);
    if (load.layout.native_int2) {
      ArenaLayout host_layout;
      if (LayoutArena(load.source, load.experts, load.model_dim,
                      load.hidden_dim, /*compact=*/!is_int8,
                      /*native_int2=*/false, &host_layout)) {
        widened_total = static_cast<uint64_t>(host_layout.total);
      }
    }
    // The experts of a layer block (router and dense pieces) are staged by
    // the layer-block launch; an arena with a router only is not staged.
    const bool multi_row = routed && dense && block_staging;
    bool can_stage = staging_wanted && !is_int8 &&
                     ((!routed && !dense) || multi_row) && load.top_k > 0 &&
                     load.top_k <= load.experts &&
                     load.top_k <= kLiteRtNvidiaMoeStageMaxSlots;
    bool can_native_host = can_stage && load.layout.native_int2 && em;
    uint64_t base_stage_bytes = 0;
    if (can_stage) {
      const int32_t max_slots =
          std::min<int32_t>(load.experts, kLiteRtNvidiaMoeStageMaxSlots);
      const int32_t plan_slots =
          stage_slots_cfg > 0
              ? std::clamp(stage_slots_cfg, load.top_k, max_slots)
              : load.top_k;
      base_stage_bytes = static_cast<uint64_t>(
          StageBytesForLoad(load, can_native_host, plan_slots));
      if (base_stage_bytes == 0) {
        can_stage = false;
        can_native_host = false;
      }
    }
    const uint64_t host_cost = can_native_host
                                   ? static_cast<uint64_t>(load.layout.total)
                                   : widened_total;
    const uint64_t host_prefetch_bytes = can_stage ? host_cost : 0;

    valid_indices.push_back(i);
    arena_expert_major.push_back(em ? 1 : 0);
    stage_eligible.push_back(can_stage ? 1 : 0);
    native_int2_host_eligible.push_back(can_native_host ? 1 : 0);
    widened_totals.push_back(widened_total);
    multi_row_flags.push_back(can_stage && multi_row ? 1 : 0);
    arena_costs.push_back(MoeArenaCost{static_cast<uint64_t>(load.layout.total),
                                       host_cost, base_stage_bytes,
                                       host_prefetch_bytes,
                                       /*pinned_device=*/0});
  }

  size_t initial_free = 0;
  size_t initial_total = 0;
  uint64_t initial_raw_free = 0;
  uint64_t initial_foreign_pending = 0;
  const bool injected_free =
      g_device_free_bytes_for_test.load(std::memory_order_relaxed) >= 0;
  if (!valid_indices.empty() &&
      QueryPlacementDeviceMemInfo(&initial_free, &initial_total,
                                  /*manual_reserve=*/manual_mode,
                                  &initial_raw_free,
                                  &initial_foreign_pending) != cudaSuccess) {
    cudaGetLastError();
    if (force == MoePlacementForce::kNone) {
      for (const size_t i : valid_indices) {
        loads[i].error = "cudaMemGetInfo failed";
      }
      valid_indices.clear();
      arena_costs.clear();
      arena_expert_major.clear();
      stage_eligible.clear();
      native_int2_host_eligible.clear();
      widened_totals.clear();
      multi_row_flags.clear();
    }
  }
  if (initial_foreign_pending > 0) {
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] foreign pending %.1f MiB at load "
                 "(raw free %.1f MiB, effective free %.1f MiB)\n",
                 initial_foreign_pending / 1048576.0,
                 initial_raw_free / 1048576.0,
                 static_cast<uint64_t>(initial_free) / 1048576.0);
  }

  // The largest estimate of the batch's hints, of either kind.
  const uint64_t raw_post_alloc_bytes = std::max(
      ComputePostAllocBytes(post_alloc_model_hint, /*device_bytes=*/false),
      ComputePostAllocBytes(post_alloc_device_hint, /*device_bytes=*/true));
  const bool has_hint = raw_post_alloc_bytes > 0;
  // Explicit LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB is manual mode: ignore the
  // hint and treat the load-time plan as final.
  const uint64_t post_alloc_bytes = explicit_reserve ? 0 : raw_post_alloc_bytes;
  const bool batch_promotable = !manual_mode && has_hint;
  const MoePlacementBudgetV2 budget{
      static_cast<uint64_t>(initial_free),
      MoePlacementMbToBytes(reserve_mb),
      post_alloc_bytes,
      /*slack_bytes=*/0,
      kMoeDeviceGranuleBytes,
  };
  MoePlacementResult plan = PlanMoePlacementV2(budget, force, arena_costs);
  uint64_t effective_reserve =
      std::max(budget.headroom_bytes, budget.post_alloc_bytes);
  const uint64_t capacity = budget.free_bytes > effective_reserve
                                ? budget.free_bytes - effective_reserve
                                : 0;
  // A batch with layer blocks is planned whole by PlanMoeOffload instead: the
  // arenas' places together with the stages (sized for the rows of a step),
  // the router and dense pieces of the hosted ones and the prefetch buffer,
  // within the reserve and the pinned host budget.
  const bool offload = std::find(multi_row_flags.begin(), multi_row_flags.end(),
                                 uint8_t{1}) != multi_row_flags.end();
  MoeOffloadPlan offload_plan;
  std::vector<int32_t> offload_min_slots(valid_indices.size(), 0);
  const uint64_t host_budget_bytes = MoeHostPinnedBudgetBytes();
  if (offload) {
    const int32_t stage_rows = MoeStageRows();
    std::vector<MoeOffloadArena> offload_arenas(valid_indices.size());
    for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
      const ArenaLoad& load = loads[valid_indices[idx]];
      MoeOffloadArena& arena = offload_arenas[idx];
      arena.device_bytes = arena_costs[idx].device_bytes;
      arena.host_bytes = arena_costs[idx].host_cost;
      if (pin_dense && load.source.sizes[6] != 0 &&
          load.layout.offsets[6] < load.layout.total) {
        arena.pinned_bytes = load.layout.total - load.layout.offsets[6];
      }
      if (stage_eligible[idx] == 0) continue;
      const int32_t max_slots =
          std::min<int32_t>(load.experts, kLiteRtNvidiaMoeStageMaxSlots);
      arena.min_slots = load.top_k;
      arena.pref_slots =
          multi_row_flags[idx] != 0
              ? MoeStageSingleWaveSlots(stage_rows, load.top_k, load.experts)
              : load.top_k;
      arena.max_slots = max_slots;
      if (stage_slots_cfg > 0) {
        arena.min_slots = arena.pref_slots = arena.max_slots =
            std::clamp(stage_slots_cfg, load.top_k, max_slots);
      }
      arena.stage_bytes.assign(static_cast<size_t>(arena.max_slots) + 1, 0);
      bool sized = true;
      for (int32_t slots = 1; slots <= arena.max_slots; ++slots) {
        arena.stage_bytes[slots] = static_cast<uint64_t>(StageBytesForLoad(
            load, native_int2_host_eligible[idx] != 0, slots));
        if (slots >= arena.min_slots && arena.stage_bytes[slots] == 0) {
          sized = false;
        }
      }
      if (!sized) {
        arena.stage_bytes.clear();
        continue;
      }
      arena.prefetch_bytes = arena_costs[idx].host_prefetch_bytes;
    }
    uint64_t hint_floor = 0;
    if (!manual_mode && MoePostAllocMbOverride() < 0 &&
        (post_alloc_model_hint > 0 || post_alloc_device_hint > 0)) {
      hint_floor = std::max(
          ComputePostAllocBytes(post_alloc_device_hint, /*device_bytes=*/true),
          ComputePostAllocBytes(post_alloc_model_hint / 2,
                                /*device_bytes=*/true));
    }
    MoeOffloadBudget offload_budget;
    offload_budget.free_bytes = budget.free_bytes;
    offload_budget.reserve_bytes = effective_reserve;
    offload_budget.floor_reserve_bytes = std::min(
        effective_reserve, std::max(budget.headroom_bytes, hint_floor));
    offload_budget.granule_bytes = kMoeDeviceGranuleBytes;
    offload_budget.host_budget_bytes = host_budget_bytes;
    offload_budget.host_used_bytes = registry->host_bytes;
    offload_budget.prefetch_floor_bytes = registry->prefetch_buffer_bytes;
    offload_budget.prefetch_min_hosted = 1;
    offload_budget.spread = MoeHostSpreadEnabled();
    offload_plan = PlanMoeOffload(offload_budget, force, offload_arenas);
    for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
      if (offload_plan.tier >= 1 && !offload_arenas[idx].stage_bytes.empty()) {
        offload_min_slots[idx] = offload_arenas[idx].min_slots;
      }
    }
    plan.on_device = offload_plan.on_device;
    plan.device_bytes = offload_plan.device_bytes;
    plan.stage_bytes = offload_plan.buffer_bytes;
    plan.host_cost = offload_plan.host_bytes;
    plan.free_after = offload_plan.free_after;
    plan.exact = offload_plan.exact;
    effective_reserve = offload_plan.reserve_used;
  }
  bool use_staging = staging_wanted;
  if (!offload && force == MoePlacementForce::kNone && use_staging &&
      plan.stage_bytes > 0 &&
      MoePlacementSatAdd(plan.device_bytes, plan.stage_bytes) > capacity) {
    // Device budget cannot cover even host staging + prefetch buffers (e.g.,
    // huge reserve); fall back to un-staged host placement (widening INT2).
    use_staging = false;
    for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
      stage_eligible[idx] = 0;
      native_int2_host_eligible[idx] = 0;
      arena_costs[idx].host_stage_bytes = 0;
      arena_costs[idx].host_prefetch_bytes = 0;
      arena_costs[idx].host_cost = widened_totals[idx];
    }
    plan = PlanMoePlacementV2(budget, force, arena_costs);
  }

  // Pass 1: place and allocate device arenas.
  std::vector<std::shared_ptr<Arena>> arenas(valid_indices.size());
  std::vector<uint8_t> planned_on_device_flags(valid_indices.size(), 0);
  std::vector<uint8_t> on_device_flags(valid_indices.size(), 0);
  bool any_device_fallback = false;
  for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
    ArenaLoad& load = loads[valid_indices[idx]];
    const bool planned_on_device = plan.on_device[idx] != 0;
    planned_on_device_flags[idx] = planned_on_device ? 1 : 0;
    bool on_device = planned_on_device;
    if (force == MoePlacementForce::kNone && on_device && !injected_free) {
      size_t cur_free = 0;
      size_t cur_total = 0;
      if (QueryPlacementDeviceMemInfo(&cur_free, &cur_total,
                                      /*manual_reserve=*/explicit_reserve) !=
          cudaSuccess) {
        cudaGetLastError();
        load.error = "cudaMemGetInfo failed";
        continue;
      }
      const uint64_t rounded_arena = MoePlacementRoundUp(
          static_cast<uint64_t>(load.layout.total), kMoeDeviceGranuleBytes);
      if (!MoeArenaFitsOnDevice(static_cast<uint64_t>(cur_free), rounded_arena,
                                effective_reserve, /*need_after_bytes=*/0)) {
        on_device = false;
        any_device_fallback = true;
      }
    }
    std::shared_ptr<Arena> arena(new (std::nothrow) Arena(),
                                 DestroyRegisteredArena);
    if (arena == nullptr) {
      load.error = "failed to allocate Arena object";
      continue;
    }
    if (on_device) {
      arena->bytes = load.layout.total;
      arena->on_device = true;
      std::string alloc_error;
      if (!AllocateArena(arena.get(), &alloc_error)) {
        cudaGetLastError();
        std::fprintf(stderr,
                     "[LiteRtNvidiaMoe] experts at offset %llu: device "
                     "allocation (%.1f MB) failed (%s); falling back to host "
                     "memory\n",
                     static_cast<unsigned long long>(load.source.offsets[0]),
                     arena->bytes / 1048576.0, alloc_error.c_str());
        on_device = false;
        arena->on_device = false;
        any_device_fallback = true;
      }
    }
    arenas[idx] = std::move(arena);
    on_device_flags[idx] = on_device ? 1 : 0;
  }

  // Pass 2: allocate shared prefetch buffer and per-hosted-arena stage buffers.
  bool prefetch_ok = false;
  size_t total_stage_bytes = 0;
  size_t staged_arenas = 0;
  if (offload) {
    // The plan's buffers. A buffer is checked against the free memory only
    // once an arena planned for the device has gone to host memory instead:
    // the plan no longer tells what is free then.
    const auto fits_fresh = [&](size_t need_bytes) {
      if (force != MoePlacementForce::kNone || injected_free ||
          !any_device_fallback) {
        return true;
      }
      size_t cur_free = 0;
      size_t cur_total = 0;
      if (QueryPlacementDeviceMemInfo(&cur_free, &cur_total,
                                      /*manual_reserve=*/explicit_reserve) !=
          cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return false;
      }
      return MoeArenaFitsOnDevice(
          static_cast<uint64_t>(cur_free),
          MoePlacementRoundUp(static_cast<uint64_t>(need_bytes),
                              kMoeDeviceGranuleBytes),
          effective_reserve, /*need_after_bytes=*/0);
    };
    if (offload_plan.prefetch_bytes > 0 &&
        fits_fresh(static_cast<size_t>(offload_plan.prefetch_bytes))) {
      prefetch_ok = EnsurePrefetchBuffer(
          registry, static_cast<size_t>(offload_plan.prefetch_bytes));
    }
    bool any_stage_memset = false;
    for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
      if (arenas[idx] == nullptr || on_device_flags[idx] != 0 ||
          stage_eligible[idx] == 0) {
        continue;
      }
      const ArenaLoad& load = loads[valid_indices[idx]];
      const bool keep_native_int2 =
          native_int2_host_eligible[idx] != 0 && prefetch_ok;
      // The planned slots, else the minimum (also for an arena the plan had
      // on the device), else no stage.
      const int32_t candidates[2] = {offload_plan.stage_slots[idx],
                                     offload_min_slots[idx]};
      for (const int32_t slots : candidates) {
        if (slots <= 0) continue;
        const size_t s_bytes = StageBytesForLoad(load, keep_native_int2, slots);
        void* stage_buf = nullptr;
        if (s_bytes == 0 || !fits_fresh(s_bytes) ||
            CudaMallocForArena(&stage_buf, s_bytes) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          continue;
        }
        if (cudaMemset(stage_buf, 0, s_bytes) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          cudaFree(stage_buf);
          continue;
        }
        any_stage_memset = true;
        arenas[idx]->stage_memory = stage_buf;
        arenas[idx]->stage_bytes = s_bytes;
        arenas[idx]->stage_slots = slots;
        arenas[idx]->stage_sticky = stage_sticky;
        total_stage_bytes += s_bytes;
        ++staged_arenas;
        break;
      }
    }
    if (any_stage_memset) {
      // As below: the zeroed headers are visible to every stream.
      static_cast<void>(cudaStreamSynchronize(nullptr));
    }
  } else if (use_staging) {
    size_t max_hosted_prefetch = 0;
    size_t num_hosted_stageable = 0;
    for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
      if (arenas[idx] == nullptr || on_device_flags[idx] != 0 ||
          stage_eligible[idx] == 0) {
        continue;
      }
      const ArenaLoad& load = loads[valid_indices[idx]];
      const size_t pref = native_int2_host_eligible[idx] != 0
                              ? load.layout.total
                              : static_cast<size_t>(widened_totals[idx]);
      if (pref > max_hosted_prefetch) max_hosted_prefetch = pref;
      ++num_hosted_stageable;
    }
    if (num_hosted_stageable > 0) {
      auto fits_fresh_reserve = [&](size_t need_bytes) -> bool {
        if (force != MoePlacementForce::kNone || injected_free ||
            !any_device_fallback) {
          return true;
        }
        size_t cur_free = 0;
        size_t cur_total = 0;
        if (QueryPlacementDeviceMemInfo(&cur_free, &cur_total,
                                        /*manual_reserve=*/explicit_reserve) !=
            cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          return false;
        }
        const uint64_t rounded = MoePlacementRoundUp(
            static_cast<uint64_t>(need_bytes), kMoeDeviceGranuleBytes);
        return MoeArenaFitsOnDevice(static_cast<uint64_t>(cur_free), rounded,
                                    effective_reserve, /*need_after_bytes=*/0);
      };
      if (fits_fresh_reserve(max_hosted_prefetch)) {
        prefetch_ok = EnsurePrefetchBuffer(registry, max_hosted_prefetch);
      }
      const uint64_t plan_used =
          MoePlacementSatAdd(plan.device_bytes, plan.stage_bytes);
      const uint64_t surplus =
          (!any_device_fallback && force == MoePlacementForce::kNone &&
           capacity > plan_used)
              ? (capacity - plan_used)
              : 0;
      const uint64_t per_arena_extra = surplus / num_hosted_stageable;
      bool any_stage_memset = false;
      for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
        if (arenas[idx] == nullptr || on_device_flags[idx] != 0 ||
            stage_eligible[idx] == 0) {
          continue;
        }
        const ArenaLoad& load = loads[valid_indices[idx]];
        const bool keep_native_int2 =
            native_int2_host_eligible[idx] != 0 && prefetch_ok;
        const int32_t max_slots =
            std::min<int32_t>(load.experts, kLiteRtNvidiaMoeStageMaxSlots);
        int32_t slots = load.top_k;
        if (stage_slots_cfg > 0) {
          slots = std::clamp(stage_slots_cfg, load.top_k, max_slots);
        } else if (per_arena_extra > 0 && max_slots > load.top_k) {
          const uint64_t base_rounded =
              MoePlacementRoundUp(static_cast<uint64_t>(StageBytesForLoad(
                                      load, keep_native_int2, load.top_k)),
                                  kMoeDeviceGranuleBytes);
          for (int32_t s = max_slots; s > load.top_k; --s) {
            const uint64_t cand_rounded =
                MoePlacementRoundUp(static_cast<uint64_t>(StageBytesForLoad(
                                        load, keep_native_int2, s)),
                                    kMoeDeviceGranuleBytes);
            if (cand_rounded >= base_rounded &&
                cand_rounded - base_rounded <= per_arena_extra) {
              slots = s;
              break;
            }
          }
        }
        size_t s_bytes = StageBytesForLoad(load, keep_native_int2, slots);
        void* stage_buf = nullptr;
        if (s_bytes > 0 && fits_fresh_reserve(s_bytes) &&
            CudaMallocForArena(&stage_buf, s_bytes) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          stage_buf = nullptr;
          if (slots > load.top_k) {
            slots = load.top_k;
            s_bytes = StageBytesForLoad(load, keep_native_int2, slots);
            if (s_bytes > 0 && fits_fresh_reserve(s_bytes) &&
                CudaMallocForArena(&stage_buf, s_bytes) != cudaSuccess) {
              static_cast<void>(cudaGetLastError());
              stage_buf = nullptr;
            }
          }
        }
        if (stage_buf != nullptr) {
          if (cudaMemset(stage_buf, 0, s_bytes) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            cudaFree(stage_buf);
            stage_buf = nullptr;
          } else {
            any_stage_memset = true;
            arenas[idx]->stage_memory = stage_buf;
            arenas[idx]->stage_bytes = s_bytes;
            arenas[idx]->stage_slots = slots;
            arenas[idx]->stage_sticky = stage_sticky;
            total_stage_bytes += s_bytes;
            ++staged_arenas;
          }
        }
      }
      if (any_stage_memset) {
        // Ensure zero-filled stage headers are visible to non-blocking streams
        // and captured graphs.
        static_cast<void>(cudaStreamSynchronize(nullptr));
      }
    }
  }

  // The router and dense pieces of a hosted arena go to device memory where
  // the reserve leaves room for them, after the stages and the prefetch
  // buffer: an offload plan counts them, the placement plan does not.
  size_t pinned_arenas = 0;
  size_t total_pinned_bytes = 0;
  const auto pinned_fits = [&](size_t bytes) {
    // An offload plan without room for the pieces gives them none, whatever
    // the free memory is said to be.
    if (offload && force == MoePlacementForce::kNone &&
        !offload_plan.pinned_ok) {
      return false;
    }
    if (force != MoePlacementForce::kNone || injected_free) return true;
    if (offload && !any_device_fallback) return true;
    size_t cur_free = 0;
    size_t cur_total = 0;
    if (QueryPlacementDeviceMemInfo(&cur_free, &cur_total,
                                    /*manual_reserve=*/explicit_reserve) !=
        cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    return MoeArenaFitsOnDevice(
        static_cast<uint64_t>(cur_free),
        MoePlacementRoundUp(static_cast<uint64_t>(bytes),
                            kMoeDeviceGranuleBytes),
        effective_reserve, /*need_after_bytes=*/0);
  };

  // Pass 3: finalize INT2 native-vs-widened layouts and arena metadata.
  size_t placed = 0;
  size_t device_arenas = 0;
  size_t host_arenas = 0;
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
  for (size_t idx = 0; idx < valid_indices.size(); ++idx) {
    if (arenas[idx] == nullptr) continue;
    ArenaLoad& load = loads[valid_indices[idx]];
    const bool is_int8 = load.source.weight_encoding == kMoeWeightsInt8;
    const bool on_device = on_device_flags[idx] != 0;
    std::shared_ptr<Arena>& arena = arenas[idx];
    if (!on_device && load.layout.native_int2) {
      const bool keep_native = arena_expert_major[idx] != 0 &&
                               arena->stage_memory != nullptr && prefetch_ok;
      if (!keep_native) {
        if (!LayoutArena(load.source, load.experts, load.model_dim,
                         load.hidden_dim, /*compact=*/!is_int8,
                         /*native_int2=*/false, &load.layout)) {
          load.error = "the expert pieces do not match the layer's shape";
          continue;
        }
      }
    }
    if (is_int8) {
      load.layout.expert_major = false;
    } else {
      load.layout.expert_major = arena_expert_major[idx] != 0;
      if (expert_major && !load.layout.expert_major) {
        const size_t channel_bytes = static_cast<size_t>(load.experts) *
                                     std::max(load.model_dim, load.hidden_dim) /
                                     2;
        std::fprintf(stderr,
                     "[LiteRtNvidiaMoe] experts at offset %llu: the rows of a "
                     "channel (%.1f MB) do not fit the loader's staging "
                     "buffers; the arena keeps the model's row order\n",
                     static_cast<unsigned long long>(load.source.offsets[0]),
                     channel_bytes / 1048576.0);
      }
    }
    // A host arena is allocated by the thread that fills it: page-locking it
    // takes time, and the placement of the arenas after it does not depend
    // on it (where host memory is the device's, the arenas after a host
    // arena are host arenas with or without it).
    arena->bytes = load.layout.total;
    arena->on_device = on_device;
    // Only arenas the planner itself placed on host under automatic hint-biased
    // spill are eligible for first-run promotion; fallen-back arenas are never
    // promoted.
    arena->promotable = batch_promotable && (planned_on_device_flags[idx] == 0);
    arena->use_prefetch_buffer =
        !on_device && stage_eligible[idx] != 0 && prefetch_ok &&
        registry->prefetch_buffer_bytes >= arena->bytes;
    if (arena->use_prefetch_buffer) {
      arena->prefetch_buffer = registry->prefetch_buffer;
      arena->prefetch_buffer_bytes = registry->prefetch_buffer_bytes;
    }
    arena->source = load.source;
    arena->layout = load.layout;
    arena->group_rows = group_rows;
    arena->multi_row_stage = multi_row_flags[idx] != 0;
    arena->experts = load.experts;
    arena->top_k = load.top_k;
    arena->model_dim = load.model_dim;
    arena->hidden_dim = load.hidden_dim;
    const bool has_tail =
        load.source.sizes[6] != 0 && load.layout.offsets[6] < load.layout.total;
    arena->expert_bytes = has_tail ? load.layout.offsets[6] : arena->bytes;
    if (!on_device && pin_dense && has_tail) {
      const size_t tail_bytes = load.layout.total - load.layout.offsets[6];
      void* pinned = nullptr;
      if (pinned_fits(tail_bytes) &&
          CudaMallocForArena(&pinned, tail_bytes) == cudaSuccess) {
        arena->pinned_memory = pinned;
        arena->pinned_bytes = tail_bytes;
        ++pinned_arenas;
        total_pinned_bytes += tail_bytes;
      } else {
        static_cast<void>(cudaGetLastError());
      }
    }
    if (on_device) {
      ++device_arenas;
      device_bytes =
          MoePlacementSatAdd(device_bytes, static_cast<uint64_t>(arena->bytes));
    } else {
      ++host_arenas;
      host_bytes =
          MoePlacementSatAdd(host_bytes, static_cast<uint64_t>(arena->bytes));
    }
    load.arena = std::move(arena);
    ++placed;
  }
  if (!valid_indices.empty()) {
    size_t after_free = 0;
    size_t after_total = 0;
    uint64_t free_after = plan.free_after;
    if (!injected_free &&
        cudaMemGetInfo(&after_free, &after_total) == cudaSuccess) {
      free_after = static_cast<uint64_t>(after_free);
    } else if (!injected_free) {
      cudaGetLastError();
    }
    const uint64_t total_placed_bytes =
        MoePlacementSatAdd(device_bytes, host_bytes);
    const char* force_note =
        forced_host_staged
            ? " [forced host_staged]"
            : (force == MoePlacementForce::kHost
                   ? " [forced host]"
                   : (force == MoePlacementForce::kDevice
                          ? " [forced device]"
                          : (explicit_reserve ? " [manual reserve]" : "")));
    std::fprintf(
        stderr,
        "[LiteRtNvidiaMoe] placement%s: device total %.1f MiB, free %.1f MiB; "
        "reserve %.1f MiB (max(headroom %.1f, post_alloc %.1f), hint %.1f, "
        "granule %.1f, %s); %zu arenas, %.1f MiB: %zu on the device "
        "(%.1f MiB), %zu in host memory (%.1f MiB, %zu staged %.1f MiB, "
        "prefetch %.1f MiB, %zu with router and dense pieces on the device "
        "%.1f MiB); %.1f MiB free after\n",
        force_note, static_cast<uint64_t>(initial_total) / 1048576.0,
        budget.free_bytes / 1048576.0, effective_reserve / 1048576.0,
        budget.headroom_bytes / 1048576.0, budget.post_alloc_bytes / 1048576.0,
        post_alloc_hint / 1048576.0, kMoeDeviceGranuleBytes / 1048576.0,
        plan.exact ? "exact" : "greedy", device_arenas + host_arenas,
        total_placed_bytes / 1048576.0, device_arenas, device_bytes / 1048576.0,
        host_arenas, host_bytes / 1048576.0, staged_arenas,
        total_stage_bytes / 1048576.0,
        (prefetch_ok ? registry->prefetch_buffer_bytes : 0u) / 1048576.0,
        pinned_arenas, total_pinned_bytes / 1048576.0, free_after / 1048576.0);
    if (offload) {
      int32_t slots_low = 0;
      int32_t slots_high = 0;
      // The placed arenas are the loads' by now.
      for (const ArenaLoad& load : loads) {
        if (load.arena == nullptr || load.arena->stage_memory == nullptr) {
          continue;
        }
        const int32_t slots = load.arena->stage_slots;
        slots_low = slots_low == 0 ? slots : std::min(slots_low, slots);
        slots_high = std::max(slots_high, slots);
      }
      std::fprintf(
          stderr,
          "[LiteRtNvidiaMoe] offload plan: tier %d (3 stages for %d rows, 2 "
          "minimum stages, 1 no prefetch buffer, 0 unstaged), stages of %d to "
          "%d slots; reserve %.1f of %.1f MiB; pinned host budget %.1f MiB "
          "(0: unlimited), %.1f MiB planned%s\n",
          offload_plan.tier, MoeStageRows(), slots_low, slots_high,
          offload_plan.reserve_used / 1048576.0,
          std::max(budget.headroom_bytes, budget.post_alloc_bytes) / 1048576.0,
          host_budget_bytes / 1048576.0, offload_plan.host_bytes / 1048576.0,
          offload_plan.host_budget_met ? "" : " (over the budget)");
      if (!offload_plan.host_budget_met) {
        std::fprintf(
            stderr,
            "[LiteRtNvidiaMoe] WARNING: the hosted arenas (%.1f MiB) exceed "
            "the pinned host budget (%.1f MiB); the reserve of %.1f MiB is "
            "kept\n",
            offload_plan.host_bytes / 1048576.0, host_budget_bytes / 1048576.0,
            offload_plan.reserve_used / 1048576.0);
      }
    }
  }
  const int threads = static_cast<int>(
      std::min<size_t>(LoadThreads(), std::max<size_t>(placed, 1)));
  const std::vector<float> half_floats = HalfFloats();
  int device = 0;
  const bool device_known = cudaGetDevice(&device) == cudaSuccess;
  // Read once for the buffers of the batch's loading threads.
  const bool pinned_upload_buffers = PinnedUploadBuffersEnabled();
  // A host arena whose page-locked allocation fails (the driver gives out a
  // part of the physical memory only) is loaded into device memory instead,
  // where the device has its bytes free over the headroom: the load-time plan
  // reserves the device for what is allocated after the arenas, which a layer
  // that is not loaded would not need. One arena at a time, so that each
  // sees the free memory the one before left.
  const bool host_alloc_fallback = MoeHostAllocFallbackEnabled();
  const uint64_t fallback_headroom = MoePlacementMbToBytes(reserve_mb);
  const uint64_t host_budget = MoeHostPinnedBudgetBytes();
  const uint64_t host_bytes_before = registry->host_bytes;
  std::atomic<uint64_t> host_bytes_loaded{0};
  // The arenas of the batch that took the device fallback and were loaded.
  // One that fell back and then failed to load is not among them: it gave
  // the device its bytes back.
  std::atomic<size_t> device_fallbacks{0};
  // Page-locks the arena of `load`. Under a simulated limit
  // (MoeFailHostAllocAfterBytes) one arena at a time, so that the limit is
  // held against the bytes the arenas before it took; without one, the
  // allocations are not serialized.
  const int64_t fail_host_alloc_after = MoeFailHostAllocAfterBytes();
  std::mutex host_alloc_mutex;
  const auto allocate_host = [&](ArenaLoad& load) {
    Arena* arena = load.arena.get();
    if (fail_host_alloc_after < 0) {
      if (!AllocateArena(arena, &load.error)) return false;
      host_bytes_loaded.fetch_add(arena->bytes, std::memory_order_relaxed);
      return true;
    }
    std::lock_guard<std::mutex> lock(host_alloc_mutex);
    if (MoeHostAllocOverLimit(
            fail_host_alloc_after,
            MoePlacementSatAdd(
                host_bytes_before,
                host_bytes_loaded.load(std::memory_order_relaxed)),
            static_cast<uint64_t>(arena->bytes))) {
      arena->memory = nullptr;
      load.error = "cudaHostAlloc failed: simulated out of memory";
      return false;
    }
    if (!AllocateArena(arena, &load.error)) return false;
    host_bytes_loaded.fetch_add(arena->bytes, std::memory_order_relaxed);
    return true;
  };
  // Frees the arena of `load`, which allocate_host page-locked and which
  // failed to load, and takes its bytes off host_bytes_loaded, both under the
  // lock of the limit: the arena that is page-locked next is held against
  // the page-locked memory that is left, and the warnings count that.
  const auto release_host = [&](ArenaLoad& load) {
    std::lock_guard<std::mutex> lock(host_alloc_mutex);
    const uint64_t bytes = load.arena->bytes;
    load.arena.reset();
    // Not below zero: nothing else subtracts, and this does under the lock.
    host_bytes_loaded.fetch_sub(
        std::min(bytes, host_bytes_loaded.load(std::memory_order_relaxed)),
        std::memory_order_relaxed);
  };
  std::mutex fallback_mutex;
  const auto fall_back_to_device = [&](ArenaLoad& load) {
    Arena* arena = load.arena.get();
    std::lock_guard<std::mutex> lock(fallback_mutex);
    size_t free_now = 0;
    size_t total_now = 0;
    if (QueryDeviceMemInfo(&free_now, &total_now) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    if (!MoeArenaFitsOnDevice(
            static_cast<uint64_t>(free_now),
            MoePlacementRoundUp(static_cast<uint64_t>(arena->bytes),
                                kMoeDeviceGranuleBytes),
            fallback_headroom, /*need_after_bytes=*/0)) {
      return false;
    }
    // A device arena has no device buffers of a hosted one, and is final.
    if (arena->stage_memory != nullptr) {
      cudaFree(arena->stage_memory);
      arena->stage_memory = nullptr;
      arena->stage_bytes = 0;
      arena->stage_slots = 0;
    }
    if (arena->pinned_memory != nullptr) {
      cudaFree(arena->pinned_memory);
      arena->pinned_memory = nullptr;
      arena->pinned_bytes = 0;
    }
    arena->use_prefetch_buffer = false;
    arena->prefetch_buffer = nullptr;
    arena->prefetch_buffer_bytes = 0;
    arena->promotable = false;
    arena->on_device = true;
    std::string device_error;
    if (!AllocateArena(arena, &device_error)) {
      static_cast<void>(cudaGetLastError());
      arena->on_device = false;
      return false;
    }
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] WARNING: experts at offset %llu: %s; "
                 "loading the arena (%.1f MiB) into device memory instead "
                 "(%.1f MiB of the device free before it; %.1f MiB of arenas "
                 "in pinned host memory, budget %.1f MiB)%s\n",
                 static_cast<unsigned long long>(load.source.offsets[0]),
                 load.error.c_str(), arena->bytes / 1048576.0,
                 free_now / 1048576.0,
                 (host_bytes_before +
                  host_bytes_loaded.load(std::memory_order_relaxed)) /
                     1048576.0,
                 host_budget / 1048576.0, HostMemoryNote().c_str());
    return true;
  };
  std::atomic<size_t> next{0};
  const auto work = [&](bool helper) {
    // A new thread would otherwise use device 0.
    if (helper && device_known) cudaSetDevice(device);
    LoadContext context(pinned_upload_buffers);
    context.half_floats = half_floats.data();
    for (;;) {
      const size_t i = next.fetch_add(1);
      if (i >= loads.size()) break;
      ArenaLoad& load = loads[i];
      if (load.arena == nullptr) continue;
      const auto start = std::chrono::steady_clock::now();
      bool allocated = load.arena->on_device;
      // Whether allocate_host page-locked the arena and counted its bytes in
      // host_bytes_loaded: not for an arena in device memory, by the plan or
      // by the fallback, nor for one that got no memory.
      bool host_charged = false;
      // Whether the arena took the device fallback: counted in
      // device_fallbacks once it is loaded.
      bool device_fallback = false;
      if (!allocated) {
        if (allocate_host(load)) {
          allocated = true;
          host_charged = true;
        } else if (host_alloc_fallback) {
          static_cast<void>(cudaGetLastError());
          if (fall_back_to_device(load)) {
            allocated = true;
            device_fallback = true;
            load.error.clear();
          } else {
            load.error += " (pinned host memory exhausted; no device room)";
          }
        }
      }
      const bool filled =
          allocated &&
          FillArena(load.source, load.layout, load.experts, load.model_dim,
                    load.hidden_dim, &context, load.arena.get(), &load.error);
      if (filled) FillPinnedPieces(load.layout, load.arena.get());
      if (!filled || !SetArenaPointers(load.source, load.layout, group_rows,
                                       load.arena.get(), &load.error)) {
        // The copies under way still write the arena.
        std::string ignored;
        context.staging.Wait(&ignored);
        if (host_charged) {
          release_host(load);
        } else {
          load.arena.reset();
        }
      } else if (device_fallback) {
        device_fallbacks.fetch_add(1, std::memory_order_relaxed);
      }
      load.seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count();
    }
  };
  std::vector<std::thread> helpers;
  for (int t = 1; t < threads; ++t) helpers.emplace_back(work, true);
  work(false);
  for (std::thread& helper : helpers) helper.join();
  if (const size_t fallbacks = device_fallbacks.load(std::memory_order_relaxed);
      fallbacks > 0) {
    // What the arenas that fell back hold of the device was reserved for what
    // is allocated after the arenas: say how much of the reserve is gone.
    size_t free_now = 0;
    size_t total_now = 0;
    if (QueryDeviceMemInfo(&free_now, &total_now) == cudaSuccess) {
      std::fprintf(
          stderr,
          "[LiteRtNvidiaMoe] WARNING: %zu of the batch's arenas went to "
          "device memory after the driver refused page-locked host memory; "
          "the device has %.1f MiB free, %.1f MiB below the %.1f MiB "
          "reserved for what is allocated after the arenas%s\n",
          fallbacks, free_now / 1048576.0,
          MoeReserveShortfallBytes(static_cast<uint64_t>(free_now),
                                   effective_reserve) /
              1048576.0,
          effective_reserve / 1048576.0, HostMemoryNote().c_str());
    } else {
      static_cast<void>(cudaGetLastError());
      std::fprintf(
          stderr,
          "[LiteRtNvidiaMoe] WARNING: %zu of the batch's arenas went to "
          "device memory after the driver refused page-locked host "
          "memory%s\n",
          fallbacks, HostMemoryNote().c_str());
    }
  }
  return LoadArenasSummary{threads, plan.free_after, force, manual_mode,
                           has_hint};
}

// A plugin of a deserialized engine will ask for the arena of `source` when
// its execution context is created: the first arena that is asked for brings
// the announced ones in with it, several at a time (AcquireArena). Repeated
// announcements (shared or looped layers, several signatures) raise
// `use_count`, so the arenas read most often take device memory first.
std::shared_ptr<AnnouncedArenaBox> AnnounceArena(
    const MoeExpertSource& source, int32_t experts, int32_t top_k,
    int32_t model_dim, int32_t hidden_dim, uint64_t post_alloc_hint = 0,
    bool post_alloc_device = false) {
  auto box = std::make_shared<AnnouncedArenaBox>();
  std::shared_ptr<Arena> existing;
  {
    Registry& registry = GetRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    std::string key = ArenaKey(source);
    if (const auto found = registry.arenas.find(key);
        found != registry.arenas.end()) {
      existing = found->second.lock();
      if (existing != nullptr) {
        box->arena = existing;
        return box;
      }
      registry.arenas.erase(found);
    }
    uint64_t& announced_hint = post_alloc_device
                                   ? registry.announced_post_alloc_device_hint
                                   : registry.announced_post_alloc_hint;
    if (post_alloc_hint > announced_hint) announced_hint = post_alloc_hint;
    for (auto& announced : registry.announced) {
      if (announced.first == key) {
        if (top_k > announced.second.top_k) {
          announced.second.top_k = top_k;
        }
        ++announced.second.use_count;
        announced.second.boxes.push_back(box);
        return box;
      }
    }
    ArenaLoad load{source, experts, top_k, model_dim, hidden_dim};
    load.announce_order = registry.next_announce_order++;
    load.boxes.push_back(box);
    registry.announced.emplace_back(std::move(key), std::move(load));
  }
  return box;
}

// Closes a pending promotion batch without promoting any arena. Requires
// `registry->mutex` to be held.
void CloseBatchUnpromotedLocked(
    Registry* registry, Arena* arena,
    std::vector<std::shared_ptr<Arena>>* keep_alive) {
  if (arena == nullptr ||
      !arena->promotion_pending.load(std::memory_order_relaxed)) {
    return;
  }
  const auto batch_it = registry->pending_batches.find(arena->batch_id);
  if (batch_it != registry->pending_batches.end()) {
    PendingPromotionBatch batch = std::move(batch_it->second);
    registry->pending_batches.erase(batch_it);
    for (const std::weak_ptr<Arena>& weak_a : batch.arenas) {
      if (auto a = weak_a.lock()) {
        a->promotion_pending.store(false, std::memory_order_release);
        keep_alive->push_back(std::move(a));
      }
    }
  } else {
    arena->promotion_pending.store(false, std::memory_order_release);
  }
}

// The first run of a batch with layer blocks: plans its hosted promotable
// arenas again from the free memory measured now (PlanMoeOffload), keeping
// `headroom_bytes` free. The plan decides which of them are promoted and, for
// those that stay hosted, the slots of their stages and whether they get the
// prefetch buffer: what the load-time plan gave them, when the device still
// had what is allocated after the arenas to give, is freed and given again.
// Requires `registry->mutex`, a stream that is not capturing, and the batch's
// arenas still pending promotion.
void ReplanBatchAtFirstRun(Registry* registry,
                           const std::vector<std::shared_ptr<Arena>>& batch_arenas,
                           uint64_t batch_id, cudaStream_t stream,
                           uint64_t cur_free, uint64_t headroom_bytes,
                           std::vector<std::shared_ptr<Arena>>* keep_alive) {
  const size_t n = batch_arenas.size();
  const auto round_up = [](uint64_t bytes) {
    return MoePlacementRoundUp(bytes, kMoeDeviceGranuleBytes);
  };
  const auto is_movable = [](const Arena& a) {
    return !a.on_device && a.promotable;
  };
  // Whether an arena the plan does not move keeps the shared prefetch buffer
  // in use: it is then free to share and never released.
  bool others_use_prefetch = false;
  for (auto it = registry->arenas.begin(); it != registry->arenas.end();) {
    auto a = it->second.lock();
    if (!a) {
      it = registry->arenas.erase(it);
      continue;
    }
    if (!a->on_device && a->use_prefetch_buffer &&
        (a->batch_id != batch_id || !is_movable(*a))) {
      others_use_prefetch = true;
    }
    keep_alive->push_back(std::move(a));
    ++it;
  }

  const int32_t stage_slots_cfg = MoeStageSlotsConfig();
  const int32_t stage_rows = MoeStageRows();
  std::vector<MoeOffloadArena> plan_arenas(n);
  uint64_t released = 0;
  bool any_movable = false;
  bool movable_use_prefetch = false;
  for (size_t i = 0; i < n; ++i) {
    const Arena& a = *batch_arenas[i];
    MoeOffloadArena& planned = plan_arenas[i];
    planned.device_bytes = a.bytes;
    planned.host_bytes = a.bytes;
    planned.on_device = a.on_device ? 1 : 0;
    planned.movable = is_movable(a) ? 1 : 0;
    if (planned.movable == 0) continue;
    any_movable = true;
    if (a.pinned_memory != nullptr) {
      planned.pinned_bytes = a.pinned_bytes;
      released = MoePlacementSatAdd(released, round_up(a.pinned_bytes));
    }
    if (a.stage_memory != nullptr) {
      released = MoePlacementSatAdd(released, round_up(a.stage_bytes));
    }
    if (a.use_prefetch_buffer) movable_use_prefetch = true;
    const int32_t max_slots =
        std::min<int32_t>(a.experts, kLiteRtNvidiaMoeStageMaxSlots);
    const bool stageable = (a.multi_row_stage || a.stage_memory != nullptr) &&
                           a.top_k >= 1 && a.top_k <= max_slots;
    if (!stageable) continue;
    planned.min_slots = a.top_k;
    planned.pref_slots = a.multi_row_stage ? MoeStageSingleWaveSlots(
                                                 stage_rows, a.top_k, a.experts)
                                           : a.top_k;
    planned.max_slots = max_slots;
    if (stage_slots_cfg > 0) {
      planned.min_slots = planned.pref_slots = planned.max_slots =
          std::clamp(stage_slots_cfg, a.top_k, max_slots);
    }
    planned.stage_bytes.assign(static_cast<size_t>(planned.max_slots) + 1, 0);
    bool sized = true;
    for (int32_t slots = 1; slots <= planned.max_slots; ++slots) {
      planned.stage_bytes[slots] =
          static_cast<uint64_t>(StageBytesForArena(a, slots));
      if (slots >= planned.min_slots && planned.stage_bytes[slots] == 0) {
        sized = false;
      }
    }
    if (!sized) {
      planned.stage_bytes.clear();
      continue;
    }
    planned.prefetch_bytes = a.bytes;
  }
  if (!any_movable) return;
  const bool release_prefetch = movable_use_prefetch && !others_use_prefetch &&
                                registry->prefetch_buffer != nullptr;
  if (release_prefetch) {
    released =
        MoePlacementSatAdd(released, round_up(registry->prefetch_buffer_bytes));
  }

  MoeOffloadBudget budget;
  budget.free_bytes = cur_free;
  budget.reserve_bytes = headroom_bytes;
  budget.floor_reserve_bytes = headroom_bytes;
  budget.all_device_floor_bytes = MoePlacementMbToBytes(MoeAllDeviceFreeMb());
  budget.released_bytes = released;
  budget.granule_bytes = kMoeDeviceGranuleBytes;
  budget.prefetch_floor_bytes =
      others_use_prefetch ? registry->prefetch_buffer_bytes : 0;
  budget.prefetch_min_hosted = MoePrefetchMinHosted();
  budget.spread = MoeHostSpreadEnabled();
  const MoeOffloadPlan plan =
      PlanMoeOffload(budget, MoePlacementForce::kNone, plan_arenas);
  const bool all_device_completion =
      budget.all_device_floor_bytes > 0 &&
      budget.all_device_floor_bytes <= headroom_bytes &&
      plan.reserve_used == budget.all_device_floor_bytes &&
      std::all_of(plan.on_device.begin(), plan.on_device.end(),
                  [](uint8_t d) { return d != 0; });
  const uint64_t promote_headroom =
      all_device_completion ? budget.all_device_floor_bytes : headroom_bytes;

  // With real free memory, every allocation is checked against it first: the
  // plan is from one reading, and the device gives memory out in its own
  // units.
  const bool check_free =
      g_device_free_bytes_for_test.load(std::memory_order_relaxed) < 0;
  const auto fits = [&](uint64_t bytes, uint64_t min_free) {
    if (!check_free) return true;
    size_t now_free = 0;
    size_t now_total = 0;
    if (QueryPlacementDeviceMemInfo(&now_free, &now_total,
                                    /*manual_reserve=*/false) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    return MoeArenaFitsOnDevice(static_cast<uint64_t>(now_free),
                                round_up(bytes), min_free,
                                /*need_after_bytes=*/0);
  };

  // 1. Free what the plan gives again: the stages of the movable arenas and,
  // if only they use it, the prefetch buffer.
  static_cast<void>(cudaStreamSynchronize(stream));
  for (size_t i = 0; i < n; ++i) {
    Arena* a = batch_arenas[i].get();
    if (plan_arenas[i].movable == 0) continue;
    if (a->stage_memory != nullptr) {
      cudaFree(a->stage_memory);
      a->stage_memory = nullptr;
      a->stage_bytes = 0;
      a->stage_slots = 0;
    }
    a->use_prefetch_buffer = false;
    a->prefetch_buffer = nullptr;
    a->prefetch_buffer_bytes = 0;
  }
  if (release_prefetch) {
    cudaFree(registry->prefetch_buffer);
    registry->prefetch_buffer = nullptr;
    registry->prefetch_buffer_bytes = 0;
  }

  // 2. Promote, in load order, until an arena does not fit.
  size_t promoted_count = 0;
  uint64_t promoted_bytes = 0;
  bool stopped = false;
  for (size_t i = 0; i < n && !stopped; ++i) {
    Arena* a = batch_arenas[i].get();
    if (plan_arenas[i].movable == 0 || plan.on_device[i] == 0) continue;
    if (!fits(a->bytes, promote_headroom)) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] promotion stopped: an arena (%.1f MiB) "
                   "would leave less than %.1f MiB of the device free; keeping "
                   "remaining arenas on host\n",
                   a->bytes / 1048576.0, promote_headroom / 1048576.0);
      stopped = true;
      break;
    }
    void* dev_mem = nullptr;
    const cudaError_t alloc_err = CudaMallocForArena(&dev_mem, a->bytes);
    if (alloc_err != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] promotion cudaMalloc(%.1f MiB) failed "
                   "(%s); keeping remaining arenas on host\n",
                   a->bytes / 1048576.0, cudaGetErrorString(alloc_err));
      stopped = true;
      break;
    }
    const cudaError_t copy_err =
        cudaMemcpy(dev_mem, a->memory, a->bytes, cudaMemcpyHostToDevice);
    if (copy_err != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      cudaFree(dev_mem);
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] promotion cudaMemcpy(%.1f MiB) failed "
                   "(%s); keeping arena on host\n",
                   a->bytes / 1048576.0, cudaGetErrorString(copy_err));
      continue;
    }
    void* old_host_mem = a->memory;
    a->memory = dev_mem;
    a->on_device = true;
    std::string ptr_error;
    if (!SetArenaPointers(a->source, a->layout, a->group_rows, a, &ptr_error)) {
      a->memory = old_host_mem;
      a->on_device = false;
      cudaFree(dev_mem);
      continue;
    }
    cudaFreeHost(old_host_mem);
    // The promoted arena holds its router and dense pieces itself.
    if (a->pinned_memory != nullptr) {
      cudaFree(a->pinned_memory);
      a->pinned_memory = nullptr;
      a->pinned_bytes = 0;
    }
    registry->host_bytes =
        registry->host_bytes >= a->bytes ? registry->host_bytes - a->bytes : 0;
    registry->device_bytes += a->bytes;
    ++promoted_count;
    promoted_bytes =
        MoePlacementSatAdd(promoted_bytes, static_cast<uint64_t>(a->bytes));
  }

  // 3. The buffers of the arenas that stay hosted: the prefetch buffer, then
  // a stage each of the planned slots, else of the minimum (also for an arena
  // whose promotion did not happen), else none.
  bool prefetch_ok = false;
  if (plan.prefetch_bytes > 0) {
    const size_t need = static_cast<size_t>(plan.prefetch_bytes);
    if (registry->prefetch_buffer_bytes >= need || fits(need, headroom_bytes)) {
      prefetch_ok = EnsurePrefetchBuffer(registry, need, keep_alive);
    }
  }
  const bool stage_sticky = MoeStageStickyEnabled();
  size_t hosted_count = 0;
  int32_t slots_low = 0;
  int32_t slots_high = 0;
  uint64_t stage_total = 0;
  uint64_t pinned_total = 0;
  bool any_stage = false;
  for (size_t i = 0; i < n; ++i) {
    Arena* a = batch_arenas[i].get();
    const MoeOffloadArena& planned = plan_arenas[i];
    if (planned.movable == 0 || a->on_device) continue;
    ++hosted_count;
    pinned_total += a->pinned_bytes;
    if (planned.stage_bytes.empty()) continue;
    const int32_t candidates[2] = {plan.stage_slots[i],
                                   plan.tier >= 1 ? planned.min_slots : 0};
    for (const int32_t slots : candidates) {
      if (slots <= 0) continue;
      const size_t bytes = static_cast<size_t>(planned.stage_bytes[slots]);
      void* stage_buf = nullptr;
      if (bytes == 0 || !fits(bytes, headroom_bytes) ||
          CudaMallocForArena(&stage_buf, bytes) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        continue;
      }
      if (cudaMemset(stage_buf, 0, bytes) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        cudaFree(stage_buf);
        continue;
      }
      a->stage_memory = stage_buf;
      a->stage_bytes = bytes;
      a->stage_slots = slots;
      a->stage_sticky = stage_sticky;
      any_stage = true;
      stage_total += bytes;
      slots_low = slots_low == 0 ? slots : std::min(slots_low, slots);
      slots_high = std::max(slots_high, slots);
      break;
    }
    a->use_prefetch_buffer =
        prefetch_ok && registry->prefetch_buffer_bytes >= a->bytes;
  }
  // 4. The zeroed stages are visible to every stream, and the hosted arenas
  // point at the prefetch buffer there is now.
  if (any_stage) static_cast<void>(cudaStreamSynchronize(nullptr));
  SyncHostedPrefetchPointers(registry, keep_alive);

  size_t after_free = 0;
  size_t after_total = 0;
  uint64_t free_after = plan.free_after;
  if (check_free) {
    if (cudaMemGetInfo(&after_free, &after_total) == cudaSuccess) {
      free_after = static_cast<uint64_t>(after_free);
    } else {
      static_cast<void>(cudaGetLastError());
    }
  }
  if (all_device_completion && hosted_count == 0) {
    std::fprintf(
        stderr,
        "[LiteRtNvidiaMoe] first run: all arenas promoted, %.1f MiB free after "
        "(all-device floor %.1f MiB)\n",
        free_after / 1048576.0, budget.all_device_floor_bytes / 1048576.0);
  } else {
    std::fprintf(
        stderr,
        "[LiteRtNvidiaMoe] first run: plan tier %d with %.1f MiB headroom: "
        "promoted %zu arenas (%.1f MiB) to device, %zu stay in host memory "
        "(stages of %d to %d slots %.1f MiB, router and dense pieces %.1f MiB, "
        "prefetch %.1f MiB) (arenas now %.2f GB device, %.2f GB host; %.1f MiB "
        "free after)\n",
        plan.tier, headroom_bytes / 1048576.0, promoted_count,
        promoted_bytes / 1048576.0, hosted_count, slots_low, slots_high,
        stage_total / 1048576.0, pinned_total / 1048576.0,
        (prefetch_ok ? registry->prefetch_buffer_bytes : 0u) / 1048576.0,
        registry->device_bytes / 1073741824.0,
        registry->host_bytes / 1073741824.0, free_after / 1048576.0);
  }
}

// Closes the batch on the first MoE enqueue after it loaded, optionally
// promoting hint-spilled host arenas when the stream is not capturing. Runs
// under the registry mutex and keeps `promotion_pending` true until all
// pointer swaps complete so concurrent enqueues wait on the mutex and never
// observe half-swapped pointers. Once closed, `Arena::memory`, `on_device`,
// and `pointers` never change for the life of the arena.
void MaybePromoteBatch(Arena* trigger_arena, cudaStream_t stream) {
  if (trigger_arena == nullptr) return;
  // Declared before registry.mutex so Arenas never destruct while locked.
  std::vector<std::shared_ptr<Arena>> keep_alive;
  std::vector<std::shared_ptr<Arena>> live_arenas;
  Registry& registry = GetRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  if (!trigger_arena->promotion_pending.load(std::memory_order_relaxed)) {
    return;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
  if (cap_err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    cap_status = cudaStreamCaptureStatusActive;
  }
  if (cap_status != cudaStreamCaptureStatusNone) {
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] first run: closing batch unpromoted (%s)\n",
                 cap_err != cudaSuccess ? "cudaStreamIsCapturing failed"
                                        : "stream is capturing");
    CloseBatchUnpromotedLocked(&registry, trigger_arena, &keep_alive);
    return;
  }

  const uint64_t batch_id = trigger_arena->batch_id;
  const auto batch_it = registry.pending_batches.find(batch_id);
  if (batch_it == registry.pending_batches.end()) {
    trigger_arena->promotion_pending.store(false, std::memory_order_release);
    return;
  }

  PendingPromotionBatch batch = std::move(batch_it->second);
  registry.pending_batches.erase(batch_it);
  live_arenas.reserve(batch.arenas.size());
  for (const std::weak_ptr<Arena>& weak_a : batch.arenas) {
    if (auto a = weak_a.lock()) {
      live_arenas.push_back(std::move(a));
    }
  }
  if (live_arenas.empty()) {
    trigger_arena->promotion_pending.store(false, std::memory_order_release);
    return;
  }

  // Another thread may be capturing globally; keep promotion's CUDA calls in
  // relaxed capture mode for the duration of this scope.
  RelaxedCaptureScope relaxed_capture;

  size_t cur_free_sz = 0;
  size_t cur_total_sz = 0;
  uint64_t cur_raw_free = 0;
  uint64_t cur_foreign_pending = 0;
  const bool mem_ok =
      QueryPlacementDeviceMemInfo(&cur_free_sz, &cur_total_sz,
                                  /*manual_reserve=*/batch.manual_mode,
                                  &cur_raw_free,
                                  &cur_foreign_pending) == cudaSuccess;
  if (!mem_ok) {
    static_cast<void>(cudaGetLastError());
  }
  const uint64_t cur_free = static_cast<uint64_t>(cur_free_sz);

  if (mem_ok) {
    if (cur_foreign_pending > 0) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] foreign pending %.1f MiB at first run "
                   "(raw free %.1f MiB, effective free %.1f MiB)\n",
                   cur_foreign_pending / 1048576.0, cur_raw_free / 1048576.0,
                   cur_free / 1048576.0);
    }
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] first run: device free %.1f MiB "
                 "(planned %.1f MiB, hint %.1f MiB)\n",
                 cur_free / 1048576.0, batch.planned_free_after / 1048576.0,
                 batch.post_alloc_hint / 1048576.0);
#ifdef _WIN32
    if (cur_free < (uint64_t{64} << 20) &&
        (batch.manual_mode || !batch.has_hint)) {
      std::fprintf(
          stderr,
          "[LiteRtNvidiaMoe] WARNING: device free memory %.1f MiB (< 64 MiB) "
          "at first run (%s); rebuild the engine or adjust "
          "LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB to avoid WDDM "
          "oversubscription\n",
          cur_free / 1048576.0,
          batch.manual_mode ? "manual placement/reserve"
                            : "no post-allocation hint");
    }
#endif
  }

  // A batch with layer blocks is planned again as a whole, buffers included,
  // by the safe first run; other batches, and this one with the safe first
  // run off or an explicit negative margin, are promoted as before.
  bool replanned = false;
  if (mem_ok && MoePromoteEnabled() && !batch.manual_mode && batch.has_hint &&
      MoeSafePromoteEnabled() && MoeFinalFreeBytes() >= 0 &&
      !g_fail_device_alloc_for_test.load(std::memory_order_relaxed) &&
      std::any_of(
          live_arenas.begin(), live_arenas.end(),
          [](const std::shared_ptr<Arena>& a) { return a->multi_row_stage; })) {
    ReplanBatchAtFirstRun(&registry, live_arenas, batch_id, stream, cur_free,
                          static_cast<uint64_t>(MoeFinalFreeBytes()),
                          &keep_alive);
    replanned = true;
  }

  if (!replanned && mem_ok && MoePromoteEnabled() && !batch.manual_mode &&
      batch.has_hint && !live_arenas.empty()) {
    std::vector<uint8_t> current_on_device(live_arenas.size(), 1);
    std::vector<MoeArenaCost> costs(live_arenas.size());
    bool any_host_promotable = false;
    for (size_t i = 0; i < live_arenas.size(); ++i) {
      const Arena& a = *live_arenas[i];
      const bool keep_pinned = a.on_device || !a.promotable;
      current_on_device[i] = keep_pinned ? 1 : 0;
      if (!keep_pinned) any_host_promotable = true;
      const uint64_t stage_bytes = (!a.on_device && a.stage_memory != nullptr)
                                       ? static_cast<uint64_t>(a.stage_bytes)
                                       : 0;
      const uint64_t prefetch_bytes = (!a.on_device && a.use_prefetch_buffer)
                                          ? static_cast<uint64_t>(a.bytes)
                                          : 0;
      costs[i] = MoeArenaCost{
          static_cast<uint64_t>(a.bytes), static_cast<uint64_t>(a.bytes),
          stage_bytes, prefetch_bytes,
          /*pinned_device=*/keep_pinned ? uint8_t{1} : uint8_t{0}};
    }

    if (any_host_promotable) {
      const int64_t final_free_bytes = MoeFinalFreeBytes();
      const MoePlacementResult promo =
          PlanMoePromotion(cur_free, final_free_bytes, kMoeDeviceGranuleBytes,
                           current_on_device, costs);

      std::vector<Arena*> to_promote;
      for (size_t i = 0; i < live_arenas.size(); ++i) {
        Arena* a = live_arenas[i].get();
        if (!a->on_device && a->promotable && promo.on_device[i] != 0) {
          to_promote.push_back(a);
        }
      }

      size_t promoted_count = 0;
      uint64_t promoted_bytes = 0;
      if (!to_promote.empty() &&
          !g_fail_device_alloc_for_test.load(std::memory_order_relaxed)) {
        static_cast<void>(cudaStreamSynchronize(stream));
        // Free (or shrink, if no other batch references it) the shared
        // prefetch buffer before allocating promoted arenas so reclaimed VRAM
        // is actually available to cudaMalloc.
        auto is_promoting = [&](const Arena* ptr) {
          return std::find(to_promote.begin(), to_promote.end(), ptr) !=
                 to_promote.end();
        };
        size_t max_remaining_prefetch = 0;
        bool other_batch_uses_prefetch = false;
        for (auto it = registry.arenas.begin(); it != registry.arenas.end();) {
          auto a = it->second.lock();
          if (!a) {
            it = registry.arenas.erase(it);
            continue;
          }
          if (!a->on_device && a->use_prefetch_buffer &&
              !is_promoting(a.get())) {
            if (a->batch_id != batch_id) {
              other_batch_uses_prefetch = true;
            }
            if (a->bytes > max_remaining_prefetch) {
              max_remaining_prefetch = a->bytes;
            }
          }
          keep_alive.push_back(std::move(a));
          ++it;
        }
        if (max_remaining_prefetch == 0 &&
            registry.prefetch_buffer != nullptr) {
          cudaFree(registry.prefetch_buffer);
          registry.prefetch_buffer = nullptr;
          registry.prefetch_buffer_bytes = 0;
          SyncHostedPrefetchPointers(&registry, &keep_alive);
        } else if (!other_batch_uses_prefetch && max_remaining_prefetch > 0 &&
                   max_remaining_prefetch < registry.prefetch_buffer_bytes) {
          cudaFree(registry.prefetch_buffer);
          registry.prefetch_buffer = nullptr;
          registry.prefetch_buffer_bytes = 0;
          if (!EnsurePrefetchBuffer(&registry, max_remaining_prefetch,
                                    &keep_alive)) {
            SyncHostedPrefetchPointers(&registry, &keep_alive);
          }
        }

        // The plan is from the free memory at its start. With a margin to
        // keep, look again before every arena: what the freed buffers gave
        // back, or what another allocation took since, may differ from it.
        const bool guard_promotions =
            MoeSafePromoteEnabled() && final_free_bytes >= 0 &&
            g_device_free_bytes_for_test.load(std::memory_order_relaxed) < 0;
        for (Arena* a : to_promote) {
          const size_t prev_stage_bytes = a->stage_bytes;
          const int32_t prev_stage_slots = a->stage_slots;
          if (a->stage_memory != nullptr) {
            cudaFree(a->stage_memory);
            a->stage_memory = nullptr;
            a->stage_bytes = 0;
            a->stage_slots = 0;
          }
          bool fits = true;
          if (guard_promotions) {
            size_t now_free = 0;
            size_t now_total = 0;
            if (QueryPlacementDeviceMemInfo(&now_free, &now_total,
                                            /*manual_reserve=*/false) !=
                cudaSuccess) {
              static_cast<void>(cudaGetLastError());
              fits = false;
            } else {
              fits = MoeArenaFitsOnDevice(
                  static_cast<uint64_t>(now_free),
                  MoePlacementRoundUp(static_cast<uint64_t>(a->bytes),
                                      kMoeDeviceGranuleBytes),
                  static_cast<uint64_t>(final_free_bytes),
                  /*need_after_bytes=*/0);
            }
          }
          void* dev_mem = nullptr;
          const cudaError_t alloc_err =
              fits ? CudaMallocForArena(&dev_mem, a->bytes)
                   : cudaErrorMemoryAllocation;
          if (alloc_err != cudaSuccess) {
            if (fits) {
              static_cast<void>(cudaGetLastError());
              std::fprintf(stderr,
                           "[LiteRtNvidiaMoe] promotion cudaMalloc(%.1f MiB) "
                           "failed (%s); keeping remaining arenas on host\n",
                           a->bytes / 1048576.0, cudaGetErrorString(alloc_err));
            } else {
              std::fprintf(stderr,
                           "[LiteRtNvidiaMoe] promotion stopped: an arena "
                           "(%.1f MiB) would leave less than %.1f MiB of the "
                           "device free; keeping remaining arenas on host\n",
                           a->bytes / 1048576.0, final_free_bytes / 1048576.0);
            }
            if (prev_stage_bytes > 0) {
              void* restored_stage = nullptr;
              if (CudaMallocForArena(&restored_stage, prev_stage_bytes) ==
                      cudaSuccess &&
                  cudaMemset(restored_stage, 0, prev_stage_bytes) ==
                      cudaSuccess) {
                static_cast<void>(cudaStreamSynchronize(nullptr));
                a->stage_memory = restored_stage;
                a->stage_bytes = prev_stage_bytes;
                a->stage_slots = prev_stage_slots;
              } else {
                static_cast<void>(cudaGetLastError());
                if (restored_stage != nullptr) cudaFree(restored_stage);
              }
            }
            if (a->use_prefetch_buffer) {
              static_cast<void>(EnsurePrefetchBuffer(&registry, a->bytes));
              SyncHostedPrefetchPointers(&registry);
            }
            break;
          }
          const cudaError_t copy_err =
              cudaMemcpy(dev_mem, a->memory, a->bytes, cudaMemcpyHostToDevice);
          if (copy_err != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            cudaFree(dev_mem);
            std::fprintf(stderr,
                         "[LiteRtNvidiaMoe] promotion cudaMemcpy(%.1f MiB) "
                         "failed (%s); keeping arena on host\n",
                         a->bytes / 1048576.0, cudaGetErrorString(copy_err));
            if (prev_stage_bytes > 0) {
              void* restored_stage = nullptr;
              if (CudaMallocForArena(&restored_stage, prev_stage_bytes) ==
                      cudaSuccess &&
                  cudaMemset(restored_stage, 0, prev_stage_bytes) ==
                      cudaSuccess) {
                static_cast<void>(cudaStreamSynchronize(nullptr));
                a->stage_memory = restored_stage;
                a->stage_bytes = prev_stage_bytes;
                a->stage_slots = prev_stage_slots;
              } else {
                static_cast<void>(cudaGetLastError());
                if (restored_stage != nullptr) cudaFree(restored_stage);
              }
            }
            if (a->use_prefetch_buffer) {
              static_cast<void>(EnsurePrefetchBuffer(&registry, a->bytes));
              SyncHostedPrefetchPointers(&registry);
            }
            continue;
          }
          void* old_host_mem = a->memory;
          const bool prev_use_prefetch = a->use_prefetch_buffer;
          a->memory = dev_mem;
          a->on_device = true;
          a->use_prefetch_buffer = false;
          a->prefetch_buffer = nullptr;
          a->prefetch_buffer_bytes = 0;
          std::string ptr_error;
          if (!SetArenaPointers(a->source, a->layout, a->group_rows, a,
                                &ptr_error)) {
            a->memory = old_host_mem;
            a->on_device = false;
            a->use_prefetch_buffer = prev_use_prefetch;
            cudaFree(dev_mem);
            continue;
          }
          cudaFreeHost(old_host_mem);
          // The promoted arena holds its router and dense pieces itself.
          if (a->pinned_memory != nullptr) {
            cudaFree(a->pinned_memory);
            a->pinned_memory = nullptr;
            a->pinned_bytes = 0;
          }
          if (registry.host_bytes >= a->bytes) {
            registry.host_bytes -= a->bytes;
          } else {
            registry.host_bytes = 0;
          }
          registry.device_bytes += a->bytes;
          ++promoted_count;
          promoted_bytes = MoePlacementSatAdd(promoted_bytes,
                                              static_cast<uint64_t>(a->bytes));
        }
        // If any arena planned for promotion stayed on host after a failure,
        // ensure the shared prefetch buffer covers it.
        size_t need_pref = 0;
        for (Arena* a : to_promote) {
          if (!a->on_device && a->use_prefetch_buffer && a->bytes > need_pref) {
            need_pref = a->bytes;
          }
        }
        if (need_pref > registry.prefetch_buffer_bytes) {
          static_cast<void>(EnsurePrefetchBuffer(&registry, need_pref));
        }
        SyncHostedPrefetchPointers(&registry);
      }
      if (promoted_count > 0) {
        size_t after_free = 0;
        size_t after_total = 0;
        uint64_t free_after = promo.free_after;
        if (g_device_free_bytes_for_test.load(std::memory_order_relaxed) < 0 &&
            cudaMemGetInfo(&after_free, &after_total) == cudaSuccess) {
          free_after = static_cast<uint64_t>(after_free);
        }
        std::fprintf(
            stderr,
            "[LiteRtNvidiaMoe] promoted %zu arenas (%.1f MiB) to device "
            "(arenas now %.2f GB device, %.2f GB host, prefetch %.1f MiB; "
            "%.1f MiB free after)\n",
            promoted_count, promoted_bytes / 1048576.0,
            registry.device_bytes / 1073741824.0,
            registry.host_bytes / 1073741824.0,
            registry.prefetch_buffer_bytes / 1048576.0, free_after / 1048576.0);
      }
    }
  }

  for (const std::shared_ptr<Arena>& a : live_arenas) {
    a->promotion_pending.store(false, std::memory_order_release);
  }
}

std::shared_ptr<Arena> AcquireArena(const MoeExpertSource& source,
                                    int32_t experts, int32_t top_k,
                                    int32_t model_dim, int32_t hidden_dim,
                                    uint64_t post_alloc_hint = 0,
                                    bool post_alloc_device = false) {
  // Keep any temporary loads alive until after registry.mutex unlocks so
  // DestroyRegisteredArena cannot re-enter registry.mutex.
  std::vector<ArenaLoad> loads;
  std::shared_ptr<Arena> result;
  Registry& registry = GetRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const std::string key = ArenaKey(source);
  if (const auto found = registry.arenas.find(key);
      found != registry.arenas.end()) {
    if (auto existing = found->second.lock()) {
      return existing;
    }
    registry.arenas.erase(found);
  }
  // The announced arenas and this one, the ones read most often first, and
  // among equally used ones this arena, then the others as announced: the
  // order in which the device's memory is given out.
  std::vector<std::string> raw_keys;
  std::vector<ArenaLoad> raw_loads;
  raw_keys.reserve(registry.announced.size() + 1);
  raw_loads.reserve(registry.announced.size() + 1);
  bool has_requested = false;
  for (auto& announced : registry.announced) {
    const bool is_requested = (announced.first == key);
    const bool any_live_box = std::any_of(
        announced.second.boxes.begin(), announced.second.boxes.end(),
        [](const std::weak_ptr<AnnouncedArenaBox>& b) { return !b.expired(); });
    if (!is_requested && !any_live_box) {
      continue;
    }
    if (is_requested) {
      has_requested = true;
      if (top_k > announced.second.top_k) {
        announced.second.top_k = top_k;
      }
    }
    raw_keys.push_back(std::move(announced.first));
    raw_loads.push_back(std::move(announced.second));
  }
  if (!has_requested) {
    raw_keys.push_back(key);
    raw_loads.push_back({source, experts, top_k, model_dim, hidden_dim});
  }
  registry.announced.clear();
  registry.next_announce_order = 0;
  std::vector<MoeArenaPriorityEntry> priorities;
  priorities.reserve(raw_loads.size());
  for (size_t i = 0; i < raw_loads.size(); ++i) {
    const ArenaLoad& load = raw_loads[i];
    priorities.push_back({load.source.offsets[0], load.use_count,
                          raw_keys[i] == key ? 0 : load.announce_order + 1});
  }
  std::vector<std::string> keys;
  keys.reserve(raw_loads.size());
  loads.reserve(raw_loads.size());
  for (const size_t idx : OrderMoeArenaPlacement(priorities)) {
    keys.push_back(std::move(raw_keys[idx]));
    loads.push_back(std::move(raw_loads[idx]));
  }
  const uint64_t batch_model_hint =
      std::max(post_alloc_device ? uint64_t{0} : post_alloc_hint,
               registry.announced_post_alloc_hint);
  const uint64_t batch_device_hint =
      std::max(post_alloc_device ? post_alloc_hint : uint64_t{0},
               registry.announced_post_alloc_device_hint);
  const uint64_t batch_hint = std::max(batch_model_hint, batch_device_hint);
  registry.announced_post_alloc_hint = 0;
  registry.announced_post_alloc_device_hint = 0;
  const auto start = std::chrono::steady_clock::now();
  const LoadArenasSummary summary =
      LoadArenas(loads, batch_model_hint, batch_device_hint, &registry);
  const int threads = summary.threads;
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  const uint64_t batch_id = registry.next_batch_id++;
  PendingPromotionBatch pending_batch;
  pending_batch.planned_free_after = summary.planned_free_after;
  pending_batch.post_alloc_hint = batch_hint;
  pending_batch.manual_mode = summary.manual_mode;
  pending_batch.has_hint = summary.has_hint;
  size_t loaded_bytes = 0;
  for (size_t i = 0; i < loads.size(); ++i) {
    const ArenaLoad& load = loads[i];
    const auto offset = static_cast<unsigned long long>(load.source.offsets[0]);
    if (load.arena == nullptr) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] loading the experts at offset %llu of %s "
                   "failed: %s\n",
                   offset, load.source.model_path.c_str(), load.error.c_str());
      continue;
    }
    const Arena& arena = *load.arena;
    loaded_bytes += arena.bytes;
    (arena.on_device ? registry.device_bytes : registry.host_bytes) +=
        arena.bytes;
    const char* encoding_note =
        IsMoeInt2Encoding(load.source.weight_encoding)
            ? (load.layout.native_int2 ? " (INT2 native)"
                                       : " (INT2 re-encoded)")
            : (load.source.weight_encoding == kMoeWeightsInt8 ? " (INT8)" : "");
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] experts at offset %llu: %.1f MB in %s "
                 "memory, %.2f s (uses=%zu, arenas now %.2f GB device, %.2f GB "
                 "host)%s\n",
                 offset, arena.bytes / 1048576.0,
                 arena.on_device ? "device" : "host", load.seconds,
                 load.use_count, registry.device_bytes / 1073741824.0,
                 registry.host_bytes / 1073741824.0, encoding_note);
    if (ArenaChecksumEnabled()) {
      uint64_t checksum = 0;
      if (ArenaChecksum(arena.memory, arena.on_device, load.source, load.layout,
                        load.experts, load.model_dim, load.hidden_dim,
                        &checksum)) {
        std::fprintf(
            stderr,
            "[LiteRtNvidiaMoe] experts at offset %llu: checksum %016llx\n",
            offset, static_cast<unsigned long long>(checksum));
      }
    }
    load.arena->batch_id = batch_id;
    load.arena->arena_id = registry.next_arena_id++;
    load.arena->registry_key = keys[i];
    load.arena->registered_in_registry = true;
    load.arena->promotion_pending.store(true, std::memory_order_release);
    pending_batch.arenas.push_back(load.arena);
    registry.arenas[keys[i]] = load.arena;
    // Hand ownership of preloaded sibling arenas to their deserialized plugins.
    for (const std::weak_ptr<AnnouncedArenaBox>& wb : load.boxes) {
      if (auto box = wb.lock()) {
        std::lock_guard<std::mutex> box_lock(box->mutex);
        box->arena = load.arena;
      }
    }
    if (keys[i] == key) {
      result = load.arena;
    }
  }
  if (!pending_batch.arenas.empty()) {
    registry.pending_batches.emplace(batch_id, std::move(pending_batch));
  }
  if (loads.size() > 1) {
    std::fprintf(stderr,
                 "[LiteRtNvidiaMoe] %zu arenas, %.2f GB, loaded in %.2f s by "
                 "%d threads\n",
                 loads.size(), loaded_bytes / 1073741824.0, seconds, threads);
  }
  return result;
}

int64_t ActivationRows(const nvinfer1::Dims& dims, int32_t model_dim) {
  if (dims.nbDims < 1 || dims.d[dims.nbDims - 1] != model_dim) {
    return 0;
  }
  int64_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || dims.d[i] > std::numeric_limits<int32_t>::max() ||
        rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    rows *= dims.d[i];
  }
  return rows;
}

struct StreamedStage {
  void* buffer = nullptr;
  int32_t slots = 0;
  size_t bytes = 0;
  ~StreamedStage() {
    if (buffer != nullptr) {
      cudaFree(buffer);
      buffer = nullptr;
    }
  }
};

class MoePlugin final : public nvinfer1::IPluginV3,
                        public nvinfer1::IPluginV3OneCore,
                        public nvinfer1::IPluginV3OneBuild,
                        public nvinfer1::IPluginV3OneRuntime {
 public:
  MoePlugin(int32_t experts, int32_t top_k, int32_t model_dim,
            int32_t hidden_dim, int32_t gate, MoeExpertSource source,
            int32_t routed, float norm_eps, float router_multiplier,
            int32_t block, int32_t dense_gate, float residual_multiplier,
            int32_t slot_rows, int32_t unique_rows, int32_t logits_routed,
            int32_t logits_offset, int32_t logits_renormalize,
            int32_t select_bf16_prob, int32_t logits_fp32,
            int64_t post_alloc_bytes, int32_t post_alloc_device,
            float gate_softcap, float up_softcap) noexcept
      : experts_(experts),
        top_k_(top_k),
        model_dim_(model_dim),
        hidden_dim_(hidden_dim),
        gate_(gate),
        source_(std::move(source)),
        routed_(routed),
        norm_eps_(norm_eps),
        router_multiplier_(router_multiplier),
        block_(block),
        dense_gate_(dense_gate),
        residual_multiplier_(residual_multiplier),
        slot_rows_(slot_rows),
        unique_rows_(unique_rows),
        logits_routed_(logits_routed),
        logits_offset_(logits_offset),
        logits_renormalize_(logits_renormalize),
        select_bf16_prob_(select_bf16_prob),
        logits_fp32_(logits_fp32),
        post_alloc_bytes_(post_alloc_bytes),
        post_alloc_device_(post_alloc_bytes > 0 && post_alloc_device != 0 ? 1
                                                                          : 0),
        gate_softcap_(gate_softcap),
        up_softcap_(up_softcap),
        model_size_(static_cast<int64_t>(source_.model_size)) {
    for (int i = 0; i < kPieces; ++i) {
      offsets_[i] = static_cast<int64_t>(source_.offsets[i]);
      sizes_[i] = static_cast<int64_t>(source_.sizes[i]);
    }
    fields_ = {{
        {kExpertsField, &experts_, nvinfer1::PluginFieldType::kINT32, 1},
        {kTopKField, &top_k_, nvinfer1::PluginFieldType::kINT32, 1},
        {kModelDimField, &model_dim_, nvinfer1::PluginFieldType::kINT32, 1},
        {kHiddenDimField, &hidden_dim_, nvinfer1::PluginFieldType::kINT32, 1},
        {kGateField, &gate_, nvinfer1::PluginFieldType::kINT32, 1},
        {kScaleTypeField, &source_.scale_type,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kModelSizeField, &model_size_, nvinfer1::PluginFieldType::kINT64, 1},
        {kOffsetsField, offsets_.data(), nvinfer1::PluginFieldType::kINT64,
         kPieces},
        {kSizesField, sizes_.data(), nvinfer1::PluginFieldType::kINT64,
         kPieces},
        {kModelPathField, source_.model_path.c_str(),
         nvinfer1::PluginFieldType::kCHAR,
         static_cast<int32_t>(source_.model_path.size())},
        {kRouterScaleTypeField, &source_.router_scale_type,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kRoutedField, &routed_, nvinfer1::PluginFieldType::kINT32, 1},
        {kNormEpsField, &norm_eps_, nvinfer1::PluginFieldType::kFLOAT32, 1},
        {kRouterMultiplierField, &router_multiplier_,
         nvinfer1::PluginFieldType::kFLOAT32, 1},
        {kDenseScaleTypeField, &source_.dense_scale_type,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kDenseHiddenField, &source_.dense_hidden,
         nvinfer1::PluginFieldType::kINT32, 1},
        {kBlockField, &block_, nvinfer1::PluginFieldType::kINT32, 1},
        {kDenseGateField, &dense_gate_, nvinfer1::PluginFieldType::kINT32, 1},
        {kResidualMultiplierField, &residual_multiplier_,
         nvinfer1::PluginFieldType::kFLOAT32, 1},
        {kUniqueRowsField, &unique_rows_, nvinfer1::PluginFieldType::kINT32, 1},
    }};
    int32_t field_count = kFields;
    if (slot_rows_ != 0) {
      fields_[field_count++] = {kSlotRowsField, &slot_rows_,
                                nvinfer1::PluginFieldType::kINT32, 1};
    } else if (logits_routed_ != 0) {
      fields_[field_count++] = {kLogitsRoutedField, &logits_routed_,
                                nvinfer1::PluginFieldType::kINT32, 1};
      fields_[field_count++] = {kLogitsOffsetField, &logits_offset_,
                                nvinfer1::PluginFieldType::kINT32, 1};
      fields_[field_count++] = {kLogitsRenormalizeField, &logits_renormalize_,
                                nvinfer1::PluginFieldType::kINT32, 1};
      fields_[field_count++] = {kSelectBf16ProbField, &select_bf16_prob_,
                                nvinfer1::PluginFieldType::kINT32, 1};
      if (logits_fp32_ != 0) {
        fields_[field_count++] = {kLogitsFp32Field, &logits_fp32_,
                                  nvinfer1::PluginFieldType::kINT32, 1};
      }
    }
    if (source_.weight_encoding != kMoeWeightsInt4) {
      fields_[field_count++] = {kWeightEncodingField, &source_.weight_encoding,
                                nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (source_.hidden_rot_d != 0) {
      fields_[field_count++] = {kHiddenRotDField, &source_.hidden_rot_d,
                                nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (source_.hidden_rot_q1 != 0) {
      fields_[field_count++] = {kHiddenRotQ1Field, &source_.hidden_rot_q1,
                                nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (post_alloc_bytes_ > 0) {
      fields_[field_count++] = {kPostAllocBytesField, &post_alloc_bytes_,
                                nvinfer1::PluginFieldType::kINT64, 1};
    }
    if (post_alloc_device_ != 0) {
      fields_[field_count++] = {kPostAllocDeviceField, &post_alloc_device_,
                                nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (gate_softcap_ > 0.0f) {
      fields_[field_count++] = {kGateSoftcapField, &gate_softcap_,
                                nvinfer1::PluginFieldType::kFLOAT32, 1};
    }
    if (up_softcap_ > 0.0f) {
      fields_[field_count++] = {kUpSoftcapField, &up_softcap_,
                                nvinfer1::PluginFieldType::kFLOAT32, 1};
    }
    if (source_.IsStreamed()) {
      stream_block_[0] = static_cast<int64_t>(source_.stream_external_buffer_id);
      stream_block_[1] = static_cast<int64_t>(source_.stream_record_stride);
      fields_[field_count++] = {kStreamBlockField, stream_block_.data(),
                                nvinfer1::PluginFieldType::kINT64, 2};
    }
    field_collection_ = {field_count, fields_.data()};
  }

  nvinfer1::IPluginCapability* getCapabilityInterface(
      nvinfer1::PluginCapabilityType type) noexcept override {
    switch (type) {
      case nvinfer1::PluginCapabilityType::kCORE:
        return static_cast<nvinfer1::IPluginV3OneCore*>(this);
      case nvinfer1::PluginCapabilityType::kBUILD:
        return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
      case nvinfer1::PluginCapabilityType::kRUNTIME:
        return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    auto* copy = new (std::nothrow) MoePlugin(
        experts_, top_k_, model_dim_, hidden_dim_, gate_, source_, routed_,
        norm_eps_, router_multiplier_, block_, dense_gate_,
        residual_multiplier_, slot_rows_, unique_rows_, logits_routed_,
        logits_offset_, logits_renormalize_, select_bf16_prob_, logits_fp32_,
        post_alloc_bytes_, post_alloc_device_, gate_softcap_, up_softcap_);
    if (copy != nullptr) {
      copy->arena_ = arena_;
      copy->loading_enabled_ = loading_enabled_;
      copy->runtime_phase_ = runtime_phase_;
      copy->announced_box_ = announced_box_;
      copy->pool_binder_ = pool_binder_;
      copy->pool_binding_ = pool_binding_;
      copy->pool_binding_valid_ = pool_binding_valid_;
      copy->streamed_stage_ = streamed_stage_;
    }
    return copy;
  }

  void SetLoadingEnabled(bool enabled) noexcept { loading_enabled_ = enabled; }
  void SetAnnouncedBox(std::shared_ptr<AnnouncedArenaBox> box) noexcept {
    announced_box_ = std::move(box);
  }
  void SetPoolBinder(MoePoolBinder* binder) noexcept { pool_binder_ = binder; }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != InputCount() || num_outputs != 1) {
      return 1;
    }
    for (int i = 0; i < InputCount(); ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    output_types[0] = nvinfer1::DataType::kBF16;
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != InputCount() || num_outputs != 1 ||
        position < 0 || position > InputCount()) {
      return false;
    }
    const nvinfer1::DataType type = position < InputCount()
                                        ? InputType(position)
                                        : nvinfer1::DataType::kBF16;
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_shape_inputs != 0 || num_outputs != 1 || inputs[0].nbDims < 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == InputCount() && num_outputs == 1 &&
                   (block_ == 0 || EnsureSideResources())
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != InputCount() ||
        num_outputs != 1) {
      return 1;
    }
    if (logits_routed_ != 0) {
      int32_t stride = 0;
      const int64_t rows = ActivationRows(inputs[0].dims, model_dim_);
      if (rows < 1 || !LogitsStride(inputs[1].dims, rows, &stride)) {
        return 1;
      }
    }
    if (source_.hidden_rot_d != 0) {
      const int32_t rot_base = BaseInputCount();
      const int32_t d = source_.hidden_rot_d;
      const nvinfer1::Dims& q2_dims = inputs[rot_base].dims;
      if (q2_dims.nbDims != 2 || q2_dims.d[0] != d || q2_dims.d[1] != d) {
        return 1;
      }
      if (source_.hidden_rot_q1 != 0) {
        const int32_t m = hidden_dim_ / d;
        const nvinfer1::Dims& q1_dims = inputs[rot_base + 1].dims;
        if (q1_dims.nbDims != 2 || q1_dims.d[0] != m || q1_dims.d[1] != m) {
          return 1;
        }
      }
    }
    return 0;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    if (inputs == nullptr || num_inputs != InputCount() || num_outputs != 1) {
      return 0;
    }
    const LiteRtNvidiaMoeShape shape =
        Shape(ActivationRows(inputs[0].max, model_dim_));
    if (source_.IsStreamed()) {
      return LiteRtNvidiaMoeStreamedWorkspaceBytes(&shape);
    }
    if (source_.weight_encoding == kMoeWeightsInt8) {
      return LiteRtNvidiaMoeInt8WorkspaceBytes(&shape);
    }
    return block_ != 0 ? LiteRtNvidiaMoeBlockWorkspaceBytes(
                             &shape, source_.dense_hidden, dense_gate_)
                       : LiteRtNvidiaMoeWorkspaceBytes(&shape);
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    if (SkipPluginFamily("moe")) return 0;
    if (source_.IsStreamed()) {
      if (!runtime_phase_) {
        // Engine build tactic timing without a runtime streaming session.
        return 0;
      }
      if (!pool_binding_valid_ || streamed_stage_ == nullptr ||
          streamed_stage_->buffer == nullptr) {
        return 1;
      }
      const int64_t rows = ActivationRows(input_desc[0].dims, model_dim_);
      const LiteRtNvidiaMoeShape shape = Shape(rows);
      if (rows < 1 || !LiteRtNvidiaMoeSupports(&shape) ||
          workspace == nullptr) {
        return 1;
      }
      LiteRtNvidiaMoePool pool = {};
      pool.mailbox = pool_binding_.device_mailbox;
      pool.pool_slot = pool_binding_.device_pool_slot;
      pool.pool_records = pool_binding_.device_pool_records;
      pool.pool_slots = pool_binding_.pool_slots;
      pool.pool_slot_stride = pool_binding_.pool_slot_stride;
      for (int p = 0; p < 9; ++p) {
        pool.piece_offsets[p] = pool_binding_.piece_offsets[p];
      }
      pool.compact_scales = pool_binding_.compact_scales;
      pool.group_rows = GroupRows() ? 1 : 0;
      pool.weight_bits = pool_binding_.weight_bits;
      pool.centered = pool_binding_.centered;
      if (source_.hidden_rot_d != 0) {
        const int32_t rot_base = BaseInputCount();
        pool.hidden_rot_q2 = static_cast<const float*>(inputs[rot_base]);
        pool.hidden_rot_q1 =
            source_.hidden_rot_q1 != 0
                ? static_cast<const float*>(inputs[rot_base + 1])
                : nullptr;
        pool.hidden_rot_d = source_.hidden_rot_d;
      }
      const LiteRtNvidiaMoeStage stage = {streamed_stage_->buffer,
                                          streamed_stage_->slots,
                                          /*sticky=*/1};
      cudaError_t status = cudaSuccess;
      if (logits_routed_ != 0) {
        int32_t logits_stride = 0;
        if (!LogitsStride(input_desc[1].dims, rows, &logits_stride)) {
          return 1;
        }
        status = LiteRtNvidiaLaunchMoeInt4BlockLogitsStreamed(
            &shape, &pool, &stage, inputs[0], inputs[1], logits_offset_,
            logits_stride, logits_renormalize_, select_bf16_prob_, logits_fp32_,
            static_cast<const float*>(inputs[2]), workspace, outputs[0],
            stream);
      } else {
        status = LiteRtNvidiaLaunchMoeInt4BlockStreamed(
            &shape, &pool, &stage, inputs[0],
            static_cast<const int32_t*>(inputs[2]),
            static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[3]), workspace, outputs[0],
            stream);
      }
      if (status != cudaSuccess) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaMoe] streamed CUDA launch failed: %s (%d): "
                     "%s\n",
                     cudaGetErrorName(status), static_cast<int>(status),
                     cudaGetErrorString(status));
        return 1;
      }
      return 0;
    }
    if (arena_ == nullptr) {
      if (!ArenaLoadingAllowed()) {
        // An engine build times the plugin without experts: nothing to do.
        return 0;
      }
      arena_ = AcquireOrTakeAnnouncedArena();
      if (arena_ == nullptr) {
        return 1;
      }
    }
    if (prefetch_group_ != nullptr && !arena_registered_in_group_) {
      RegisterArenaInPrefetchGroup(prefetch_group_, arena_);
      arena_registered_in_group_ = true;
    }
    if (arena_->promotion_pending.load(std::memory_order_acquire)) {
      MaybePromoteBatch(arena_.get(), stream);
    }
    const int64_t rows = ActivationRows(input_desc[0].dims, model_dim_);
    const LiteRtNvidiaMoeShape shape = Shape(rows);
    if (source_.weight_encoding == kMoeWeightsInt8) {
      if (rows < 1 || !LiteRtNvidiaMoeInt8Supports(&shape) ||
          workspace == nullptr) {
        return 1;
      }
      PrefillPrefetchPlan prefetch_plan;
      if (rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
        prefetch_plan =
            PreparePrefillPrefetch(prefetch_group_.get(), arena_.get(),
                                   /*is_hosted_prefetchable=*/false, stream);
        if (prefetch_plan.join_before) {
          const cudaError_t wait_err =
              cudaStreamWaitEvent(stream, prefetch_plan.done_event, 0);
          if (wait_err != cudaSuccess) {
            ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                                    /*launch_ok=*/false, stream);
            std::fprintf(stderr,
                         "[LiteRtNvidiaMoe] prefetch join failed: %s (%d): "
                         "%s\n",
                         cudaGetErrorName(wait_err), static_cast<int>(wait_err),
                         cudaGetErrorString(wait_err));
            return 1;
          }
        }
      }
      const LiteRtNvidiaMoeInt8Weights weights = {
          reinterpret_cast<const int8_t*>(arena_->pointers.gate),
          reinterpret_cast<const int8_t*>(arena_->pointers.up),
          reinterpret_cast<const int8_t*>(arena_->pointers.down),
          static_cast<const float*>(arena_->pointers.gate_scales),
          static_cast<const float*>(arena_->pointers.up_scales),
          static_cast<const float*>(arena_->pointers.down_scales),
      };
      cudaError_t status = LiteRtNvidiaLaunchMoeInt8Hidden(
          &shape, &weights, inputs[0], static_cast<const int32_t*>(inputs[2]),
          workspace, stream);
      if (status == cudaSuccess && source_.hidden_rot_d != 0) {
        const int32_t rot_base = BaseInputCount();
        const auto* q2 = static_cast<const float*>(inputs[rot_base]);
        const auto* q1 = source_.hidden_rot_q1 != 0
                             ? static_cast<const float*>(inputs[rot_base + 1])
                             : nullptr;
        status = LiteRtNvidiaLaunchMoeHiddenRotation(
            workspace, kLiteRtNvidiaMoeHiddenFp32, shape.rows * shape.top_k,
            shape.hidden_dim, source_.hidden_rot_d, q2, q1, stream);
      }
      if (status == cudaSuccess) {
        status = LiteRtNvidiaLaunchMoeInt8Down(
            &shape, &weights, workspace, static_cast<const int32_t*>(inputs[2]),
            static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[3]), outputs[0], stream);
      }
      ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                              status == cudaSuccess, stream);
      if (status != cudaSuccess) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaMoe] CUDA launch failed: %s (%d): %s\n",
                     cudaGetErrorName(status), static_cast<int>(status),
                     cudaGetErrorString(status));
        return 1;
      }
      return 0;
    }
    if (rows < 1 || !LiteRtNvidiaMoeSupports(&shape) || workspace == nullptr) {
      return 1;
    }
    LiteRtNvidiaMoeArena arena_ptrs = arena_->pointers;
    PrefillPrefetchPlan prefetch_plan;
    if (rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
      // The experts of a hosted arena are read from the prefetch buffer,
      // where it has it: an arena gets it only where its launch can read
      // the experts there (plain experts, or a layer block's with
      // LITERT_NVIDIA_MOE_BLOCK_STAGING).
      const size_t copy_bytes = PrefetchCopyBytes(*arena_);
      const bool is_hosted_prefetchable =
          !arena_->on_device && arena_->use_prefetch_buffer &&
          arena_->prefetch_buffer != nullptr &&
          arena_->prefetch_buffer_bytes >= copy_bytes;
      prefetch_plan = PreparePrefillPrefetch(
          prefetch_group_.get(), arena_.get(), is_hosted_prefetchable, stream);
      if (prefetch_plan.join_before) {
        const cudaError_t wait_err =
            cudaStreamWaitEvent(stream, prefetch_plan.done_event, 0);
        if (wait_err != cudaSuccess) {
          ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                                  /*launch_ok=*/false, stream);
          std::fprintf(stderr,
                       "[LiteRtNvidiaMoe] prefetch join failed: %s (%d): %s\n",
                       cudaGetErrorName(wait_err), static_cast<int>(wait_err),
                       cudaGetErrorString(wait_err));
          return 1;
        }
      }
      if (prefetch_plan.copy_inline) {
        const cudaError_t copy_status =
            cudaMemcpyAsync(arena_->prefetch_buffer, arena_->memory, copy_bytes,
                            cudaMemcpyHostToDevice, stream);
        if (copy_status != cudaSuccess) {
          ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                                  /*launch_ok=*/false, stream);
          std::fprintf(stderr,
                       "[LiteRtNvidiaMoe] prefetch cudaMemcpyAsync failed: %s "
                       "(%d): %s\n",
                       cudaGetErrorName(copy_status),
                       static_cast<int>(copy_status),
                       cudaGetErrorString(copy_status));
          return 1;
        }
      }
      if (prefetch_plan.use_prefetch_ptrs) {
        arena_ptrs =
            MakeArenaPointers(arena_->source, arena_->layout,
                              arena_->group_rows, arena_->prefetch_buffer,
                              /*on_device=*/true);
        // The router and dense pieces stay where the arena keeps them on
        // the device: the buffer holds the experts only then.
        UsePinnedPieces(*arena_, arena_->layout, &arena_ptrs);
      }
    }
    if (source_.hidden_rot_d != 0) {
      const int32_t rot_base = BaseInputCount();
      arena_ptrs.hidden_rot_q2 = static_cast<const float*>(inputs[rot_base]);
      arena_ptrs.hidden_rot_q1 =
          source_.hidden_rot_q1 != 0
              ? static_cast<const float*>(inputs[rot_base + 1])
              : nullptr;
      arena_ptrs.hidden_rot_d = source_.hidden_rot_d;
    }
    cudaError_t status;
    if (!arena_->on_device && block_ != 0 &&
        rows <= kLiteRtNvidiaInt4BlockGemvMaxRows &&
        arena_->stage_memory != nullptr) {
      // A hosted layer block: the experts the rows of the step route to are
      // read from the arena's stage, the router and dense pieces where the
      // arena has them.
      const LiteRtNvidiaMoeStage stage = {arena_->stage_memory,
                                          arena_->stage_slots,
                                          arena_->stage_sticky ? 1 : 0};
      if (LiteRtNvidiaMoeBlockStagedSupports(&shape, &arena_ptrs, &stage)) {
        if (!EnsureSideResources()) return 1;
        const LiteRtNvidiaMoeBlockParams block = {
            source_.dense_hidden,
            dense_gate_,
            residual_multiplier_,
            static_cast<const float*>(inputs[4]),
            static_cast<const float*>(inputs[5]),
            static_cast<const float*>(inputs[6]),
            static_cast<const float*>(inputs[7]),
            side_stream_,
            fork_,
            join_};
        status = LiteRtNvidiaLaunchMoeLayerBlockStaged(
            &shape, &arena_ptrs, &stage, inputs[0],
            static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[2]), router_multiplier_,
            static_cast<const float*>(inputs[3]), norm_eps_, /*renormalize=*/1,
            &block, slot_rows_ != 0 ? 1 : 0, workspace, outputs[0], stream);
        if (status != cudaSuccess) {
          std::fprintf(stderr,
                       "[LiteRtNvidiaMoe] CUDA launch failed: %s (%d): %s\n",
                       cudaGetErrorName(status), static_cast<int>(status),
                       cudaGetErrorString(status));
          return 1;
        }
        return 0;
      }
    }
    if (!arena_->on_device && block_ == 0 && routed_ == 0 &&
        rows <= kLiteRtNvidiaInt4BlockGemvMaxRows &&
        arena_->stage_memory != nullptr) {
      const LiteRtNvidiaMoeStage stage = {arena_->stage_memory,
                                          arena_->stage_slots,
                                          arena_->stage_sticky ? 1 : 0};
      if (LiteRtNvidiaMoeStagedSupports(&shape, &arena_ptrs, &stage)) {
        if (logits_routed_ != 0) {
          int32_t logits_stride = 0;
          if (!LogitsStride(input_desc[1].dims, rows, &logits_stride)) {
            return 1;
          }
          status = LiteRtNvidiaLaunchMoeInt4BlockLogitsStaged(
              &shape, &arena_ptrs, &stage, inputs[0], inputs[1], logits_offset_,
              logits_stride, logits_renormalize_, select_bf16_prob_,
              logits_fp32_, static_cast<const float*>(inputs[2]), workspace,
              outputs[0], stream);
        } else {
          status = LiteRtNvidiaLaunchMoeInt4BlockStaged(
              &shape, &arena_ptrs, &stage, inputs[0],
              static_cast<const int32_t*>(inputs[2]),
              static_cast<const float*>(inputs[1]),
              static_cast<const float*>(inputs[3]), workspace, outputs[0],
              stream);
        }
        if (status != cudaSuccess) {
          std::fprintf(stderr,
                       "[LiteRtNvidiaMoe] CUDA launch failed: %s (%d): %s\n",
                       cudaGetErrorName(status), static_cast<int>(status),
                       cudaGetErrorString(status));
          return 1;
        }
        return 0;
      }
    }
    if (block_ != 0) {
      if (!EnsureSideResources()) {
        ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                                /*launch_ok=*/false, stream);
        return 1;
      }
      const LiteRtNvidiaMoeBlockParams block = {
          source_.dense_hidden,
          dense_gate_,
          residual_multiplier_,
          static_cast<const float*>(inputs[4]),
          static_cast<const float*>(inputs[5]),
          static_cast<const float*>(inputs[6]),
          static_cast<const float*>(inputs[7]),
          side_stream_,
          fork_,
          join_};
      status = (slot_rows_ != 0 ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows
                                : LiteRtNvidiaLaunchMoeLayerBlock)(
          &shape, &arena_ptrs, inputs[0], static_cast<const float*>(inputs[1]),
          static_cast<const float*>(inputs[2]), router_multiplier_,
          static_cast<const float*>(inputs[3]), norm_eps_, /*renormalize=*/1,
          &block, workspace, outputs[0], stream);
    } else if (routed_ != 0) {
      status = LiteRtNvidiaLaunchMoeInt4BlockFused(
          &shape, &arena_ptrs, inputs[0], static_cast<const float*>(inputs[1]),
          static_cast<const float*>(inputs[2]), router_multiplier_,
          static_cast<const float*>(inputs[3]), norm_eps_, /*renormalize=*/1,
          workspace, outputs[0], stream);
    } else if (logits_routed_ != 0) {
      int32_t logits_stride = 0;
      if (!LogitsStride(input_desc[1].dims, rows, &logits_stride)) {
        ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                                /*launch_ok=*/false, stream);
        return 1;
      }
      status =
          logits_fp32_ != 0
              ? LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
                    &shape, &arena_ptrs, inputs[0],
                    static_cast<const float*>(inputs[1]), logits_offset_,
                    logits_stride, logits_renormalize_, select_bf16_prob_,
                    static_cast<const float*>(inputs[2]), workspace, outputs[0],
                    stream)
              : LiteRtNvidiaLaunchMoeInt4BlockLogits(
                    &shape, &arena_ptrs, inputs[0], inputs[1], logits_offset_,
                    logits_stride, logits_renormalize_, select_bf16_prob_,
                    static_cast<const float*>(inputs[2]), workspace, outputs[0],
                    stream);
    } else {
      status = LiteRtNvidiaLaunchMoeInt4Block(
          &shape, &arena_ptrs, inputs[0],
          static_cast<const int32_t*>(inputs[2]),
          static_cast<const float*>(inputs[1]),
          static_cast<const float*>(inputs[3]), workspace, outputs[0], stream);
    }
    ForkNextPrefillPrefetch(prefetch_group_.get(), prefetch_plan,
                            status == cudaSuccess, stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaMoe] CUDA launch failed: %s (%d): %s\n",
                   cudaGetErrorName(status), static_cast<int>(status),
                   cudaGetErrorString(status));
      return 1;
    }
    return 0;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override {
    auto* copy = static_cast<MoePlugin*>(clone());
    if (copy == nullptr) return nullptr;
    if (source_.IsStreamed()) {
      if (copy->runtime_phase_ && copy->pool_binder_ != nullptr &&
          !copy->pool_binding_valid_) {
        ArenaLayout layout;
        if (!LayoutArena(source_, experts_, model_dim_, hidden_dim_,
                         /*compact=*/true, /*native_int2=*/false, &layout)) {
          delete copy;
          return nullptr;
        }
        MoePoolBindSpec spec;
        spec.external_buffer_id = source_.stream_external_buffer_id;
        spec.bank_length = static_cast<uint64_t>(experts_) *
                           static_cast<uint64_t>(source_.stream_record_stride);
        spec.experts = experts_;
        spec.top_k = top_k_;
        spec.model_dim = model_dim_;
        spec.hidden_dim = hidden_dim_;
        spec.scale_type = source_.scale_type;
        spec.weight_encoding = source_.weight_encoding;
        for (int i = 0; i < 3; ++i) {
          spec.scale_repeat[i] =
              static_cast<uint32_t>(layout.scale_repeat[i]);
        }
        spec.record_stride = source_.stream_record_stride;

        MoePoolBinding binding;
        if (!copy->pool_binder_->BindPool(spec, &binding) ||
            binding.device_mailbox == nullptr ||
            binding.device_pool_slot == nullptr ||
            binding.device_pool_records == nullptr ||
            binding.pool_slots < top_k_ || binding.pool_slots > experts_) {
          delete copy;
          return nullptr;
        }

        const int32_t max_stage =
            std::min<int32_t>(experts_, kLiteRtNvidiaMoeStageMaxSlots);
        const int32_t requested_stage =
            binding.stage_slots > 0
                ? binding.stage_slots
                : std::min<int32_t>(experts_, std::max<int32_t>(top_k_, 32));
        const int32_t stage_slots =
            std::clamp(requested_stage, top_k_, max_stage);

        LiteRtNvidiaMoeShape probe_shape = Shape(1);
        LiteRtNvidiaMoeArena probe_arena = {};
        probe_arena.compact_scales = binding.compact_scales;
        probe_arena.expert_major = 1;
        probe_arena.weight_bits = binding.weight_bits;
        probe_arena.centered = binding.centered;
        const size_t stage_bytes =
            LiteRtNvidiaMoeStageBytes(&probe_shape, &probe_arena, stage_slots);
        if (stage_bytes == 0) {
          delete copy;
          return nullptr;
        }

        auto stage = std::make_shared<StreamedStage>();
        stage->slots = stage_slots;
        stage->bytes = stage_bytes;
        {
          RelaxedCaptureScope relaxed;
          if (cudaMalloc(&stage->buffer, stage_bytes) != cudaSuccess ||
              cudaMemset(stage->buffer, 0, stage_bytes) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            delete copy;
            return nullptr;
          }
        }
        copy->pool_binding_ = std::move(binding);
        copy->pool_binding_valid_ = true;
        copy->streamed_stage_ = std::move(stage);
      }
      return copy;
    }
    if (copy->arena_ == nullptr && copy->ArenaLoadingAllowed()) {
      copy->arena_ = copy->AcquireOrTakeAnnouncedArena();
      arena_ = copy->arena_;
    }
    copy->prefetch_group_ =
        GetOrCreatePrefetchGroup(static_cast<const void*>(context));
    if (copy->arena_ != nullptr) {
      RegisterArenaInPrefetchGroup(copy->prefetch_group_, copy->arena_);
      copy->arena_registered_in_group_ = true;
    }
    if (block_ != 0) {
      // Made here, outside any graph capture of the context's stream.
      copy->EnsureSideResources();
    }
    return copy;
  }

  ~MoePlugin() override { ReleaseSideResources(); }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

  void SetRuntimePhase(bool runtime_phase) noexcept {
    runtime_phase_ = runtime_phase;
  }

 private:
  // Plain: x, top_weights, top_indices, per_expert_scale. Logits-routed: x,
  // logits, per_expert_scale. Routed: x, per_expert_scale, router norm scale,
  // expert norm scale; a layer block adds the dense input norm's, dense output
  // norm's, experts' output norm's and the sum's norm's scales. Optional
  // hidden rotation appends q2 (FP32 [d, d]) and optionally q1 (FP32 [m, m]).
  int32_t BaseInputCount() const noexcept {
    return block_ != 0 ? 8 : logits_routed_ != 0 ? 3 : 4;
  }

  int32_t RotationInputCount() const noexcept {
    return source_.hidden_rot_d != 0 ? (source_.hidden_rot_q1 != 0 ? 2 : 1) : 0;
  }

  int32_t InputCount() const noexcept {
    return BaseInputCount() + RotationInputCount();
  }

  nvinfer1::DataType InputType(int position) const noexcept {
    if (position >= BaseInputCount()) return nvinfer1::DataType::kFLOAT;
    if (position == 0) return nvinfer1::DataType::kBF16;
    if (logits_routed_ != 0) {
      if (position == 1) {
        return logits_fp32_ != 0 ? nvinfer1::DataType::kFLOAT
                                 : nvinfer1::DataType::kBF16;
      }
      return nvinfer1::DataType::kFLOAT;
    }
    if (position == 2 && routed_ == 0) return nvinfer1::DataType::kINT32;
    return nvinfer1::DataType::kFLOAT;
  }

  bool LogitsStride(const nvinfer1::Dims& dims, int64_t rows,
                    int32_t* stride_out) const noexcept {
    if (dims.nbDims < 1) return false;
    const int64_t raw_stride = dims.d[dims.nbDims - 1];
    if (raw_stride < experts_ ||
        raw_stride > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    const int32_t stride = static_cast<int32_t>(raw_stride);
    if (logits_offset_ < 0 || logits_offset_ > stride - experts_ ||
        ActivationRows(dims, stride) != rows) {
      return false;
    }
    *stride_out = stride;
    return true;
  }

  // The side stream and events of a layer block's dense feed-forward.
  bool EnsureSideResources() noexcept {
    if (side_stream_ != nullptr) return true;
    if (cudaStreamCreateWithFlags(&side_stream_, cudaStreamNonBlocking) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&join_, cudaEventDisableTiming) !=
            cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      ReleaseSideResources();
      return false;
    }
    return true;
  }

  void ReleaseSideResources() noexcept {
    if (join_ != nullptr) cudaEventDestroy(join_);
    if (fork_ != nullptr) cudaEventDestroy(fork_);
    if (side_stream_ != nullptr) cudaStreamDestroy(side_stream_);
    join_ = nullptr;
    fork_ = nullptr;
    side_stream_ = nullptr;
  }

  LiteRtNvidiaMoeShape Shape(int64_t rows) const noexcept {
    return {static_cast<int32_t>(
                std::min<int64_t>(rows, std::numeric_limits<int32_t>::max())),
            top_k_,
            experts_,
            model_dim_,
            hidden_dim_,
            gate_,
            unique_rows_,
            gate_softcap_,
            up_softcap_};
  }

  int32_t experts_;
  int32_t top_k_;
  int32_t model_dim_;
  int32_t hidden_dim_;
  int32_t gate_;
  MoeExpertSource source_;
  int32_t routed_;
  float norm_eps_;
  float router_multiplier_;
  int32_t block_;
  int32_t dense_gate_;
  float residual_multiplier_;
  int32_t slot_rows_;
  int32_t unique_rows_;
  int32_t logits_routed_;
  int32_t logits_offset_;
  int32_t logits_renormalize_;
  int32_t select_bf16_prob_;
  int32_t logits_fp32_;
  int64_t post_alloc_bytes_;
  int32_t post_alloc_device_;
  float gate_softcap_;
  float up_softcap_;
  cudaStream_t side_stream_ = nullptr;
  cudaEvent_t fork_ = nullptr;
  cudaEvent_t join_ = nullptr;
  int64_t model_size_;
  std::array<int64_t, kPieces> offsets_{};
  std::array<int64_t, kPieces> sizes_{};
  bool ArenaLoadingAllowed() const noexcept {
    return loading_enabled_ || MoeArenaLoadingEnabled();
  }

  std::shared_ptr<Arena> AcquireOrTakeAnnouncedArena() noexcept {
    if (announced_box_ != nullptr) {
      std::lock_guard<std::mutex> box_lock(announced_box_->mutex);
      if (announced_box_->arena != nullptr) {
        return announced_box_->arena;
      }
    }
    return AcquireArena(
        source_, experts_, top_k_, model_dim_, hidden_dim_,
        post_alloc_bytes_ > 0 ? static_cast<uint64_t>(post_alloc_bytes_) : 0,
        post_alloc_device_ != 0);
  }

  std::shared_ptr<Arena> arena_;
  std::shared_ptr<AnnouncedArenaBox> announced_box_;
  bool loading_enabled_ = false;
  bool runtime_phase_ = false;
  MoePoolBinder* pool_binder_ = nullptr;
  MoePoolBinding pool_binding_;
  bool pool_binding_valid_ = false;
  std::shared_ptr<StreamedStage> streamed_stage_;
  std::array<int64_t, 2> stream_block_{};
  std::shared_ptr<PrefillPrefetchGroup> prefetch_group_;
  bool arena_registered_in_group_ = false;
  std::array<nvinfer1::PluginField, kFields + kMaxExtraFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class MoePluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  explicit MoePluginCreator(bool loading_enabled = false,
                            MoePoolBinder* pool_binder = nullptr) noexcept
      : loading_enabled_(loading_enabled),
        pool_binder_(pool_binder),
        fields_{{
            {kExpertsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kTopKField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kModelDimField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kHiddenDimField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kGateField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kScaleTypeField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kModelSizeField, nullptr, nvinfer1::PluginFieldType::kINT64, 1},
            {kOffsetsField, nullptr, nvinfer1::PluginFieldType::kINT64,
             kPieces},
            {kSizesField, nullptr, nvinfer1::PluginFieldType::kINT64, kPieces},
            {kModelPathField, nullptr, nvinfer1::PluginFieldType::kCHAR, 1},
            {kRouterScaleTypeField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kRoutedField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kNormEpsField, nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1},
            {kRouterMultiplierField, nullptr,
             nvinfer1::PluginFieldType::kFLOAT32, 1},
            {kDenseScaleTypeField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kDenseHiddenField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kBlockField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kDenseGateField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kResidualMultiplierField, nullptr,
             nvinfer1::PluginFieldType::kFLOAT32, 1},
            {kUniqueRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kSlotRowsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kLogitsRoutedField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kLogitsOffsetField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kLogitsRenormalizeField, nullptr,
             nvinfer1::PluginFieldType::kINT32, 1},
            {kSelectBf16ProbField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kLogitsFp32Field, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kWeightEncodingField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kHiddenRotDField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kHiddenRotQ1Field, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
            {kPostAllocBytesField, nullptr, nvinfer1::PluginFieldType::kINT64,
             1},
            {kPostAllocDeviceField, nullptr, nvinfer1::PluginFieldType::kINT32,
             1},
            {kGateSoftcapField, nullptr, nvinfer1::PluginFieldType::kFLOAT32,
             1},
            {kUpSoftcapField, nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1},
            {kStreamBlockField, nullptr, nvinfer1::PluginFieldType::kINT64, 2},
        }},
        field_collection_{static_cast<int32_t>(fields_.size()),
                          fields_.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    if (fields == nullptr || fields->fields == nullptr) {
      return nullptr;
    }
    int32_t experts = 0;
    int32_t top_k = 0;
    int32_t model_dim = 0;
    int32_t hidden_dim = 0;
    int32_t gate = 0;
    int32_t routed = 0;
    float norm_eps = -1.0f;
    float router_multiplier = 1.0f;
    int32_t block = 0;
    int32_t dense_gate = 0;
    float residual_multiplier = 1.0f;
    int32_t slot_rows = 0;
    int32_t unique_rows = 0;
    int32_t logits_routed = 0;
    int32_t logits_offset = 0;
    int32_t logits_renormalize = 1;
    int32_t select_bf16_prob = 0;
    int32_t logits_fp32 = 0;
    int64_t post_alloc_bytes = 0;
    int32_t post_alloc_device = 0;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    MoeExpertSource source;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr) {
        continue;
      }
      if (field.type == nvinfer1::PluginFieldType::kFLOAT32 &&
          field.length == 1) {
        const float value = *static_cast<const float*>(field.data);
        if (std::strcmp(field.name, kNormEpsField) == 0) {
          norm_eps = value;
        } else if (std::strcmp(field.name, kRouterMultiplierField) == 0) {
          router_multiplier = value;
        } else if (std::strcmp(field.name, kResidualMultiplierField) == 0) {
          residual_multiplier = value;
        } else if (std::strcmp(field.name, kGateSoftcapField) == 0) {
          gate_softcap = value;
        } else if (std::strcmp(field.name, kUpSoftcapField) == 0) {
          up_softcap = value;
        }
        continue;
      }
      if (field.type == nvinfer1::PluginFieldType::kCHAR) {
        if (std::strcmp(field.name, kModelPathField) == 0 && field.length > 0) {
          source.model_path.assign(static_cast<const char*>(field.data),
                                   static_cast<size_t>(field.length));
        }
        continue;
      }
      if (field.type == nvinfer1::PluginFieldType::kINT64) {
        const auto* wide = static_cast<const int64_t*>(field.data);
        if (std::strcmp(field.name, kModelSizeField) == 0 &&
            field.length == 1) {
          source.model_size = static_cast<uint64_t>(wide[0]);
        } else if (std::strcmp(field.name, kOffsetsField) == 0 &&
                   field.length == kPieces) {
          for (int p = 0; p < kPieces; ++p) {
            source.offsets[p] = static_cast<uint64_t>(wide[p]);
          }
        } else if (std::strcmp(field.name, kSizesField) == 0 &&
                   field.length == kPieces) {
          for (int p = 0; p < kPieces; ++p) {
            source.sizes[p] = static_cast<uint64_t>(wide[p]);
          }
        } else if (std::strcmp(field.name, kPostAllocBytesField) == 0 &&
                   field.length == 1) {
          post_alloc_bytes = wide[0] > 0 ? wide[0] : 0;
        } else if (std::strcmp(field.name, kStreamBlockField) == 0) {
          if (field.length != 2 || wide[0] < 0 ||
              wide[0] > static_cast<int64_t>(
                            std::numeric_limits<uint32_t>::max()) ||
              wide[1] <= 0 ||
              wide[1] > static_cast<int64_t>(
                            std::numeric_limits<uint32_t>::max())) {
            return nullptr;
          }
          source.stream_external_buffer_id = static_cast<uint32_t>(wide[0]);
          source.stream_record_stride = static_cast<uint32_t>(wide[1]);
        }
        continue;
      }
      if (field.type != nvinfer1::PluginFieldType::kINT32 ||
          field.length != 1) {
        continue;
      }
      const int32_t value = *static_cast<const int32_t*>(field.data);
      if (std::strcmp(field.name, kExpertsField) == 0) {
        experts = value;
      } else if (std::strcmp(field.name, kTopKField) == 0) {
        top_k = value;
      } else if (std::strcmp(field.name, kModelDimField) == 0) {
        model_dim = value;
      } else if (std::strcmp(field.name, kHiddenDimField) == 0) {
        hidden_dim = value;
      } else if (std::strcmp(field.name, kGateField) == 0) {
        gate = value;
      } else if (std::strcmp(field.name, kScaleTypeField) == 0) {
        source.scale_type = value;
      } else if (std::strcmp(field.name, kRouterScaleTypeField) == 0) {
        source.router_scale_type = value;
      } else if (std::strcmp(field.name, kRoutedField) == 0) {
        routed = value;
      } else if (std::strcmp(field.name, kDenseScaleTypeField) == 0) {
        source.dense_scale_type = value;
      } else if (std::strcmp(field.name, kDenseHiddenField) == 0) {
        source.dense_hidden = value;
      } else if (std::strcmp(field.name, kBlockField) == 0) {
        block = value;
      } else if (std::strcmp(field.name, kDenseGateField) == 0) {
        dense_gate = value;
      } else if (std::strcmp(field.name, kSlotRowsField) == 0) {
        slot_rows = value;
      } else if (std::strcmp(field.name, kUniqueRowsField) == 0) {
        unique_rows = value;
      } else if (std::strcmp(field.name, kLogitsRoutedField) == 0) {
        logits_routed = value;
      } else if (std::strcmp(field.name, kLogitsOffsetField) == 0) {
        logits_offset = value;
      } else if (std::strcmp(field.name, kLogitsRenormalizeField) == 0) {
        logits_renormalize = value;
      } else if (std::strcmp(field.name, kSelectBf16ProbField) == 0) {
        select_bf16_prob = value;
      } else if (std::strcmp(field.name, kLogitsFp32Field) == 0) {
        logits_fp32 = value;
      } else if (std::strcmp(field.name, kWeightEncodingField) == 0) {
        source.weight_encoding = value;
      } else if (std::strcmp(field.name, kHiddenRotDField) == 0) {
        source.hidden_rot_d = value;
      } else if (std::strcmp(field.name, kHiddenRotQ1Field) == 0) {
        source.hidden_rot_q1 = value;
      } else if (std::strcmp(field.name, kPostAllocDeviceField) == 0) {
        post_alloc_device = value;
      }
    }
    nvinfer1::IPluginV3* plugin = NewMoePlugin(
        experts, top_k, model_dim, hidden_dim, gate, source, routed != 0,
        norm_eps, router_multiplier, block != 0, dense_gate,
        residual_multiplier, slot_rows != 0, unique_rows != 0,
        logits_routed != 0, logits_offset, logits_renormalize != 0,
        select_bf16_prob != 0, logits_fp32 != 0, post_alloc_bytes,
        post_alloc_device != 0, gate_softcap, up_softcap);
    if (plugin != nullptr) {
      auto* moe_plugin = static_cast<MoePlugin*>(plugin);
      const bool is_runtime = (phase == nvinfer1::TensorRTPhase::kRUNTIME);
      moe_plugin->SetRuntimePhase(is_runtime);
      if (source.IsStreamed()) {
        // §6.1 Lazy attach: record binder only; defer BindPool + stage alloc
        // to attachToContext() so AOT metadata probes start no threads.
        moe_plugin->SetPoolBinder(pool_binder_);
      } else if (is_runtime && (loading_enabled_ || MoeArenaLoadingEnabled())) {
        moe_plugin->SetLoadingEnabled(loading_enabled_);
        // An engine being deserialized: its layers' arenas are wanted together
        // when its execution context is created.
        moe_plugin->SetAnnouncedBox(AnnounceArena(
            source, experts, top_k, model_dim, hidden_dim,
            post_alloc_bytes > 0 ? static_cast<uint64_t>(post_alloc_bytes) : 0,
            post_alloc_device != 0));
      }
    }
    return plugin;
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  bool loading_enabled_ = false;
  MoePoolBinder* pool_binder_ = nullptr;
  std::array<nvinfer1::PluginField, kCreatorFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t gate, const MoeExpertSource& source, bool routed, float norm_eps,
    float router_multiplier, bool block, int32_t dense_gate,
    float residual_multiplier, bool slot_rows, bool logits_routed,
    int32_t logits_offset, bool logits_renormalize, bool select_bf16_prob,
    bool logits_fp32, float gate_softcap, float up_softcap) noexcept {
  const uint64_t hint = MoePostArenaHintForBuild();
  const int64_t post_alloc_bytes = static_cast<int64_t>(std::min<uint64_t>(
      hint, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
  return NewMoePlugin(
      experts, top_k, model_dim, hidden_dim, gate, source, routed, norm_eps,
      router_multiplier, block, dense_gate, residual_multiplier, slot_rows,
      PrefillUniqueRows(), logits_routed, logits_offset, logits_renormalize,
      select_bf16_prob, logits_fp32, post_alloc_bytes,
      g_post_arena_hint_device_for_build, gate_softcap, up_softcap);
}

namespace {

nvinfer1::IPluginV3* NewMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t gate, const MoeExpertSource& source, bool routed, float norm_eps,
    float router_multiplier, bool block, int32_t dense_gate,
    float residual_multiplier, bool slot_rows, bool unique_rows,
    bool logits_routed, int32_t logits_offset, bool logits_renormalize,
    bool select_bf16_prob, bool logits_fp32, int64_t post_alloc_bytes,
    bool post_alloc_device, float gate_softcap, float up_softcap) noexcept {
  if (gate_softcap == 0.0f) gate_softcap = 0.0f;
  if (up_softcap == 0.0f) up_softcap = 0.0f;
  const LiteRtNvidiaMoeShape shape = {1,
                                      top_k,
                                      experts,
                                      model_dim,
                                      hidden_dim,
                                      gate,
                                      unique_rows ? 1 : 0,
                                      gate_softcap,
                                      up_softcap};
  const bool is_int8 = source.weight_encoding == kMoeWeightsInt8;
  const bool shape_supported = is_int8 ? LiteRtNvidiaMoeInt8Supports(&shape)
                                       : LiteRtNvidiaMoeSupports(&shape);
  const bool has_extensions =
      source.weight_encoding != kMoeWeightsInt4 || source.hidden_rot_d != 0;
  // The softcaps exist in the plain INT4 expert kernels only.
  const bool has_softcaps = gate_softcap > 0.0f || up_softcap > 0.0f;
  const bool is_streamed = source.IsStreamed();
  if (!shape_supported ||
      (!is_streamed && (source.model_path.empty() || source.model_size == 0)) ||
      (is_streamed &&
       (source.stream_record_stride < 4096 ||
        (source.stream_record_stride % 4096) != 0 || routed || block ||
        slot_rows || is_int8)) ||
      (source.weight_encoding != kMoeWeightsInt4 &&
       source.weight_encoding != kMoeWeightsInt2 &&
       source.weight_encoding != kMoeWeightsCenteredInt2 &&
       source.weight_encoding != kMoeWeightsInt8) ||
      (source.hidden_rot_d != 0 &&
       (!LiteRtNvidiaMoeHiddenRotationSupports(hidden_dim,
                                               source.hidden_rot_d) ||
        (source.hidden_rot_q1 != 0 && source.hidden_rot_q1 != 1))) ||
      (source.hidden_rot_d == 0 && source.hidden_rot_q1 != 0) ||
      (has_extensions && (routed || block || slot_rows || has_softcaps)) ||
      (is_int8 && (logits_routed || source.scale_type != 0)) ||
      (source.scale_type != 0 && source.scale_type != 1) ||
      source.router_scale_type < -1 || source.router_scale_type > 1 ||
      routed != (source.router_scale_type >= 0) ||
      (routed && (norm_eps < 0.0f || model_dim > 4096 ||
                  !(router_multiplier == router_multiplier))) ||
      source.dense_scale_type < -1 || source.dense_scale_type > 1 ||
      block != (source.dense_scale_type >= 0) || (slot_rows && !block) ||
      (logits_routed && (routed || block || slot_rows || logits_offset < 0)) ||
      (!logits_routed &&
       (logits_offset != 0 || select_bf16_prob || logits_fp32)) ||
      (block &&
       (!routed || source.dense_hidden < 32 || source.dense_hidden % 32 != 0 ||
        (dense_gate != 1 && dense_gate != 2) ||
        !(residual_multiplier == residual_multiplier) ||
        LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, source.dense_hidden,
                                           dense_gate) == 0))) {
    return nullptr;
  }
  ArenaLayout layout;
  if (!LayoutArena(source, experts, model_dim, hidden_dim, false, false,
                   &layout)) {
    return nullptr;
  }
  if (!is_streamed) {
    for (int i = 0; i < kPieces; ++i) {
      if (source.offsets[i] > source.model_size ||
          source.sizes[i] > source.model_size - source.offsets[i]) {
        return nullptr;
      }
    }
  }
  return new (std::nothrow) MoePlugin(
      experts, top_k, model_dim, hidden_dim, gate, source, routed ? 1 : 0,
      norm_eps, router_multiplier, block ? 1 : 0, dense_gate,
      residual_multiplier, slot_rows ? 1 : 0, unique_rows ? 1 : 0,
      logits_routed ? 1 : 0, logits_offset, logits_renormalize ? 1 : 0,
      select_bf16_prob ? 1 : 0, logits_fp32 ? 1 : 0,
      post_alloc_bytes > 0 ? post_alloc_bytes : 0, post_alloc_device ? 1 : 0,
      gate_softcap, up_softcap);
}

}  // namespace

nvinfer1::IPluginV3* MoeSlotRowsPlugin(nvinfer1::IPluginV3& plugin) noexcept {
  auto* core = static_cast<nvinfer1::IPluginV3OneCore*>(
      plugin.getCapabilityInterface(nvinfer1::PluginCapabilityType::kCORE));
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin.getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  if (core == nullptr || runtime == nullptr ||
      core->getPluginName() == nullptr ||
      std::strcmp(core->getPluginName(), kPluginName) != 0) {
    return nullptr;
  }
  // The plugin's own fields and the slot rows after them, through the
  // creator: the plugin may be another library's copy of the class.
  const nvinfer1::PluginFieldCollection* fields =
      runtime->getFieldsToSerialize();
  if (fields == nullptr || fields->fields == nullptr || fields->nbFields < 1 ||
      fields->nbFields > kFields + kMaxExtraFields) {
    return nullptr;
  }
  std::array<nvinfer1::PluginField, kFields + kMaxExtraFields + 1> with;
  std::copy_n(fields->fields, fields->nbFields, with.begin());
  const int32_t slot_rows = 1;
  with[fields->nbFields] = {kSlotRowsField, &slot_rows,
                            nvinfer1::PluginFieldType::kINT32, 1};
  const nvinfer1::PluginFieldCollection collection = {fields->nbFields + 1,
                                                      with.data()};
  // The build phase: the arena is the plugin's, asked for when a context
  // attaches the form.
  return MoePluginCreator().createPlugin(kPluginName, &collection,
                                         nvinfer1::TensorRTPhase::kBUILD);
}

void EnsureMoePluginRegistered() noexcept {
  EnsureKroneckerRotationPluginRegistered();
}

std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewMoePluginCreator(
    bool loading_enabled, MoePoolBinder* pool_binder) {
  return std::make_unique<MoePluginCreator>(loading_enabled, pool_binder);
}

void SetMoeArenaLoadingEnabled(bool enabled) noexcept {
  g_loading_enabled.store(enabled, std::memory_order_release);
}

bool MoeArenaLoadingEnabled() noexcept {
  return g_loading_enabled.load(std::memory_order_acquire);
}

std::vector<size_t> OrderMoeArenaPlacement(
    const std::vector<MoeArenaPriorityEntry>& entries) {
  std::vector<size_t> order(entries.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&entries](size_t a, size_t b) {
    const MoeArenaPriorityEntry& lhs = entries[a];
    const MoeArenaPriorityEntry& rhs = entries[b];
    if (lhs.use_count != rhs.use_count) {
      return lhs.use_count > rhs.use_count;
    }
    if (lhs.announce_order != rhs.announce_order) {
      return lhs.announce_order < rhs.announce_order;
    }
    if (lhs.file_offset != rhs.file_offset) {
      return lhs.file_offset < rhs.file_offset;
    }
    return a < b;
  });
  return order;
}

std::vector<MoeArenaPriorityEntry> AnnouncedMoeArenasForTest() {
  Registry& registry = GetRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  std::vector<MoeArenaPriorityEntry> result;
  result.reserve(registry.announced.size());
  for (const auto& announced : registry.announced) {
    result.push_back({announced.second.source.offsets[0],
                      announced.second.use_count,
                      announced.second.announce_order});
  }
  return result;
}

void ClearAnnouncedMoeArenasForTest() noexcept {
  std::vector<std::shared_ptr<Arena>> old_test_arenas;
  Registry& registry = GetRegistry();
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.announced.clear();
    registry.next_announce_order = 0;
    old_test_arenas.swap(registry.test_loaded_arenas);
  }
}

bool LoadMoeArena(const MoeExpertSource& source, int32_t experts,
                  int32_t model_dim, int32_t hidden_dim,
                  LiteRtNvidiaMoeArena* pieces, bool* on_device) noexcept {
  const std::shared_ptr<Arena> arena =
      AcquireArena(source, experts, /*top_k=*/0, model_dim, hidden_dim);
  if (arena == nullptr) return false;
  std::vector<std::shared_ptr<Arena>> keep_alive;
  Registry& registry = GetRegistry();
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    CloseBatchUnpromotedLocked(&registry, arena.get(), &keep_alive);
    const bool already_retained = std::any_of(
        registry.test_loaded_arenas.begin(), registry.test_loaded_arenas.end(),
        [&](const std::shared_ptr<Arena>& retained) {
          return retained.get() == arena.get();
        });
    if (!already_retained) {
      registry.test_loaded_arenas.push_back(arena);
    }
    if (pieces != nullptr) *pieces = arena->pointers;
    if (on_device != nullptr) *on_device = arena->on_device;
  }
  return true;
}

void SetMoeFailDeviceAllocForTest(bool fail) noexcept {
  g_fail_device_alloc_for_test.store(fail, std::memory_order_relaxed);
}

void SetMoePostArenaHintForBuild(uint64_t bytes) noexcept {
  g_post_arena_hint_for_build = bytes;
  g_post_arena_hint_device_for_build = false;
}

void SetMoePostArenaDeviceBytesForBuild(uint64_t bytes) noexcept {
  g_post_arena_hint_for_build = bytes;
  g_post_arena_hint_device_for_build = bytes > 0;
}

uint64_t MoePostArenaHintForBuild() noexcept {
  return g_post_arena_hint_for_build;
}

void SetMoeForeignPendingDeviceBytes(uint64_t bytes,
                                     bool has_shared_arena_plans) noexcept {
  g_foreign_pending_device_bytes.store(bytes, std::memory_order_relaxed);
  g_foreign_pending_shared_arena_plans.store(has_shared_arena_plans,
                                             std::memory_order_release);
}

uint64_t MoeForeignPendingDeviceBytes() noexcept {
  return g_foreign_pending_device_bytes.load(std::memory_order_relaxed);
}

void SetMoeDeviceFreeBytesForTest(int64_t free_bytes) noexcept {
  g_device_free_bytes_for_test.store(free_bytes, std::memory_order_relaxed);
}

void SetMoePromoteOverrideForTest(int32_t mode) noexcept {
  g_promote_override_for_test.store(mode, std::memory_order_relaxed);
}

void SetMoeFinalFreeMbOverrideForTest(bool enabled, int64_t mb) noexcept {
  g_final_free_override_mb.store(mb, std::memory_order_relaxed);
  g_final_free_override_enabled.store(enabled, std::memory_order_release);
}

void SetMoeFailHostAllocForTest(bool fail) noexcept {
  g_fail_host_alloc_for_test.store(fail, std::memory_order_relaxed);
}

void SetMoeHostPinnedBudgetBytesForTest(int64_t bytes) noexcept {
  g_host_pinned_budget_for_test.store(bytes, std::memory_order_relaxed);
}

void SetMoeFailHostAllocAfterBytesForTest(int64_t bytes) noexcept {
  g_fail_host_alloc_after_bytes_for_test.store(bytes,
                                               std::memory_order_relaxed);
}

int32_t MoeStageWavesForTest(int32_t rows, int32_t top_k, int32_t experts,
                             int32_t slots, bool grouped) noexcept {
  return MoeStageWaves(rows, top_k, experts, slots, grouped);
}

void SetMoeBlockStagingOverrideForTest(int32_t mode) noexcept {
  g_block_staging_override.store(mode, std::memory_order_relaxed);
}

void SetMoeStageRowsOverrideForTest(int32_t rows) noexcept {
  g_stage_rows_override.store(rows, std::memory_order_relaxed);
}

void SetMoeHostSpreadOverrideForTest(int32_t mode) noexcept {
  g_host_spread_override.store(mode, std::memory_order_relaxed);
}

void SetMoePinDenseOverrideForTest(int32_t mode) noexcept {
  g_pin_dense_override.store(mode, std::memory_order_relaxed);
}

void SetMoeSafePromoteOverrideForTest(int32_t mode) noexcept {
  g_safe_promote_override.store(mode, std::memory_order_relaxed);
}

void SetMoePromoteHeadroomMbOverrideForTest(int64_t mb) noexcept {
  g_promote_headroom_mb_override.store(mb, std::memory_order_relaxed);
}

void SetMoeAllDeviceFreeMbOverrideForTest(int64_t mb) noexcept {
  g_all_device_free_mb_override.store(mb, std::memory_order_relaxed);
}

void SetMoePrefetchMinHostedOverrideForTest(int32_t count) noexcept {
  g_prefetch_min_hosted_override.store(count, std::memory_order_relaxed);
}

void SetMoePostAllocMbOverrideForTest(int64_t mb) noexcept {
  g_post_alloc_mb_override.store(mb, std::memory_order_relaxed);
}

void SetMoeHostStagingOverrideForTest(int32_t mode) noexcept {
  g_host_staging_override.store(mode, std::memory_order_relaxed);
}

void SetMoeStageSlotsOverrideForTest(int32_t slots) noexcept {
  g_stage_slots_override.store(slots, std::memory_order_relaxed);
}

void SetMoeStageStickyOverrideForTest(int32_t mode) noexcept {
  g_stage_sticky_override.store(mode, std::memory_order_relaxed);
}

void SetMoePrefillPrefetchOverrideForTest(int32_t mode) noexcept {
  g_prefill_prefetch_override.store(mode, std::memory_order_relaxed);
}

bool GetMoeArenaOffloadForTest(const MoeExpertSource& source,
                               LiteRtNvidiaMoeStage* stage, size_t* stage_bytes,
                               size_t* prefetch_bytes) noexcept {
  std::shared_ptr<Arena> arena;
  Registry& registry = GetRegistry();
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.arenas.find(ArenaKey(source));
    if (found == registry.arenas.end()) {
      return false;
    }
    arena = found->second.lock();
    if (arena == nullptr) {
      return false;
    }
    const Arena& a = *arena;
    if (stage != nullptr) {
      stage->buffer = a.stage_memory;
      stage->slots = a.stage_slots;
      stage->sticky = a.stage_sticky ? 1 : 0;
    }
    if (stage_bytes != nullptr) *stage_bytes = a.stage_bytes;
    if (prefetch_bytes != nullptr) {
      *prefetch_bytes = a.use_prefetch_buffer ? a.prefetch_buffer_bytes : 0;
    }
  }
  return true;
}

bool GetMoeArenaOffloadInfoForTest(const MoeExpertSource& source,
                                   MoeArenaOffloadInfo* info) noexcept {
  if (info == nullptr) return false;
  std::shared_ptr<Arena> arena;
  Registry& registry = GetRegistry();
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.arenas.find(ArenaKey(source));
    if (found == registry.arenas.end()) {
      return false;
    }
    arena = found->second.lock();
    if (arena == nullptr) {
      return false;
    }
    const Arena& a = *arena;
    info->on_device = a.on_device;
    info->promotable = a.promotable;
    info->multi_row_stage = a.multi_row_stage;
    info->stage_buffer = a.stage_memory;
    info->stage_slots = a.stage_slots;
    info->stage_sticky = a.stage_sticky ? 1 : 0;
    info->stage_bytes = a.stage_bytes;
    info->prefetch_bytes = a.use_prefetch_buffer ? a.prefetch_buffer_bytes : 0;
    info->pinned_memory = a.pinned_memory;
    info->pinned_bytes = a.pinned_bytes;
  }
  return true;
}

void MoeArenaBytes(size_t* device_bytes, size_t* host_bytes) noexcept {
  Registry& registry = GetRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  if (device_bytes != nullptr) *device_bytes = registry.device_bytes;
  if (host_bytes != nullptr) *host_bytes = registry.host_bytes;
}

REGISTER_TENSORRT_PLUGIN(MoePluginCreator);

}  // namespace litert::nvidia
