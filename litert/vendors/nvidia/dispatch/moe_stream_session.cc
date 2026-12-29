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

#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/compiler/moe_ext_encoding.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_trace.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/async_expert_bank_reader.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/io_uring_expert_record_source.h"
#include "weight_loader/streaming/window_slot_table.h"

// What CpuRelax() is made of.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#include <immintrin.h>
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM))
#include <intrin.h>
#endif

#ifdef LITERT_NVIDIA_MOE_STREAM_HAS_CUDA
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "absl/base/attributes.h"  // from @com_google_absl
#include <cuda.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/lut_moe.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#endif

// NVTX ranges are compiled in where the session is built with CUDA. Not on
// Windows: the NVTX headers include <windows.h> there.
#if defined(LITERT_NVIDIA_MOE_STREAM_HAS_CUDA) && !defined(_WIN32)
#include <nvtx3/nvToolsExt.h>
#endif

namespace litert::nvidia {
namespace {

using std::chrono::duration_cast;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::steady_clock;
using weight_loader::streaming::ExpertRecordLayout;
using weight_loader::streaming::ExpertRecordSource;
using weight_loader::streaming::IoExecutor;
using weight_loader::streaming::StreamCounters;
using weight_loader::streaming::ValidateExpertRecordLayout;
using weight_loader::streaming::WindowSlotTable;

constexpr uint32_t kDefaultStalePollLimit = 1u << 24;
constexpr uint64_t kMinStalePollLimit = 1ull << 12;
constexpr uint64_t kMaxStalePollLimit = 1ull << 26;
constexpr uint32_t kCalibrationTargetTicks = 4u;
constexpr uint32_t kCalibrationMaxPolls = 1u << 24;
constexpr uint64_t kStalePollMultiplierTicks = 200ull;

// The transfer thread with the fast poll: for this long after a copy started
// or completed it looks at the copies in flight again at once; after that it
// sleeps between looks, for kH2dPollMinSleep at first and twice as long each
// time, up to kH2dPollMaxSleep, which is also what it sleeps without the
// fast poll.
constexpr microseconds kH2dPollSpin(200);
constexpr microseconds kH2dPollMinSleep(10);
constexpr microseconds kH2dPollMaxSleep(50);

// Tells the processor that the thread spins on a value that another thread
// or a device writes: no system call, and the sibling hyperthread gets the
// core for a moment.
inline void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
  _mm_pause();
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM))
  __yield();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::this_thread::yield();
#endif
}

bool IsPowerOfTwo(size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

void* AlignUpPtr(void* raw_ptr, size_t alignment) {
  const uintptr_t raw = reinterpret_cast<uintptr_t>(raw_ptr);
  const uintptr_t mask = static_cast<uintptr_t>(alignment - 1);
  return reinterpret_cast<void*>((raw + mask) & ~mask);
}

uint32_t ComputeWaitTimeoutTicks(int32_t watchdog_timeout_ms,
                                 int32_t heartbeat_period_us) {
  const uint64_t timeout_us = static_cast<uint64_t>(watchdog_timeout_ms) * 1000;
  const uint64_t period_us = static_cast<uint64_t>(heartbeat_period_us);
  const uint64_t ticks = (timeout_us + period_us - 1) / period_us;
  if (ticks == 0) return 1u;
  if (ticks > std::numeric_limits<uint32_t>::max()) {
    return std::numeric_limits<uint32_t>::max();
  }
  return static_cast<uint32_t>(ticks);
}

int ResolveIoThreads(int32_t requested) {
  return ResolveMoeStreamIoThreadsForHardware(
      requested, std::thread::hardware_concurrency());
}

// The debug options of a session that is created now with `configured`: what
// the configuration asks for and what the environment asks for.
MoeStreamDebugOptions EffectiveDebugOptions(
    const MoeStreamDebugOptions& configured) {
  MoeStreamDebugOptions effective = configured;
  effective.nvtx = configured.nvtx || MoeStreamEnvSwitchIsOn(kMoeStreamEnvNvtx);
  // A switch with a default: the environment decides if it says "0" or "1".
  if (const int env = MoeStreamEnvTristate(kMoeStreamEnvH2dPayloadOnly);
      env >= 0) {
    effective.h2d_payload_only = env == 1;
  }
  if (const int env = MoeStreamEnvTristate(kMoeStreamEnvFastH2dPoll);
      env >= 0) {
    effective.fast_h2d_poll = env == 1;
  }
  if (const int env = MoeStreamEnvTristate(kMoeStreamEnvVramReadyTable);
      env >= 0) {
    effective.vram_ready_table = env == 1;
  }
  effective.use_io_uring = ResolveMoeStreamUseIoUring(configured.use_io_uring);
  if (effective.trace_path.empty()) {
    effective.trace_path = MoeStreamEnvValue(kMoeStreamEnvTracePath);
  }
  return effective;
}

// The server spin of a session that is created now with `configured`
// microseconds: the number in the environment, if there is one. An error if
// either is not a number of microseconds in [0, kMoeStreamMaxServerSpinUs].
Expected<int32_t> EffectiveServerSpinUs(int32_t configured) {
  if (configured < 0 || configured > kMoeStreamMaxServerSpinUs) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession server_spin_us must be in [0, " +
                     std::to_string(kMoeStreamMaxServerSpinUs) + "]");
  }
  const char* value = std::getenv(kMoeStreamEnvServerSpinUs);
  if (value == nullptr) {
    return configured;
  }
  // Decimal digits and nothing else: no sign, no space, no unit.
  int64_t parsed = 0;
  bool valid = value[0] != '\0';
  for (const char* c = value; valid && *c != '\0'; ++c) {
    valid = *c >= '0' && *c <= '9';
    if (valid) {
      parsed = parsed * 10 + (*c - '0');
      valid = parsed <= kMoeStreamMaxServerSpinUs;
    }
  }
  if (!valid) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 std::string(kMoeStreamEnvServerSpinUs) +
                     " must be a number of microseconds in [0, " +
                     std::to_string(kMoeStreamMaxServerSpinUs) + "], got: " +
                     value);
  }
  return static_cast<int32_t>(parsed);
}

// Whether this build can emit NVTX ranges.
#if defined(LITERT_NVIDIA_MOE_STREAM_HAS_CUDA) && !defined(_WIN32)
constexpr bool kNvtxCompiledIn = true;
#else
constexpr bool kNvtxCompiledIn = false;
#endif

// Whether a session with `debug` emits NVTX ranges.
bool NvtxRangesOn(const MoeStreamDebugOptions& debug) {
  return kNvtxCompiledIn && debug.nvtx;
}

// An NVTX range from here to the end of the scope, if `enabled`: one test of
// a flag if not. Ranges nest per thread, so a range is pushed and popped by
// the same thread.
class ScopedNvtxRange {
 public:
  ScopedNvtxRange(bool enabled, const char* name) : enabled_(enabled) {
    if (enabled_) {
      Push(name);
    }
  }
  ~ScopedNvtxRange() {
    if (enabled_) {
      Pop();
    }
  }
  ScopedNvtxRange(const ScopedNvtxRange&) = delete;
  ScopedNvtxRange& operator=(const ScopedNvtxRange&) = delete;

  // Loads the tool that collects the ranges, if one is attached to the
  // process: on the thread that sets a session up, not on one that serves.
  static void Initialize() {
#if defined(LITERT_NVIDIA_MOE_STREAM_HAS_CUDA) && !defined(_WIN32)
    nvtxInitialize(nullptr);
#endif
  }

  static void Push(const char* name) {
#if defined(LITERT_NVIDIA_MOE_STREAM_HAS_CUDA) && !defined(_WIN32)
    nvtxRangePushA(name);
#else
    static_cast<void>(name);
#endif
  }

  static void Pop() {
#if defined(LITERT_NVIDIA_MOE_STREAM_HAS_CUDA) && !defined(_WIN32)
    nvtxRangePop();
#endif
  }

 private:
  const bool enabled_;
};

// Follows one record read on its reader thread: times its phases for the
// trace of the session and, with `nvtx`, puts an NVTX range around each.
class SessionReadObserver final
    : public weight_loader::streaming::ReadObserver {
 public:
  SessionReadObserver(bool nvtx, uint32_t group, int slot, int32_t expert)
      : nvtx_(nvtx), group_(group), slot_(slot), expert_(expert) {}

  void OnStorageReadBegin() override {
    if (nvtx_) {
      char name[96];
      std::snprintf(name, sizeof(name), "moe_stream::pread g=%u s=%d e=%d",
                    static_cast<unsigned>(group_), slot_,
                    static_cast<int>(expert_));
      ScopedNvtxRange::Push(name);
    }
    begin_ns_ = MoeStreamMonotonicRawNs();
  }
  void OnStorageReadEnd(const weight_loader::streaming::OsReadStats& stats,
                        LiteRtStatus /*status*/) override {
    pread_ns_ = MoeStreamMonotonicRawNs() - begin_ns_;
    stats_ = stats;
    if (nvtx_) {
      ScopedNvtxRange::Pop();
    }
  }
  void OnValidateScalesBegin() override {
    if (nvtx_) {
      ScopedNvtxRange::Push("moe_stream::validate_scales");
    }
    begin_ns_ = MoeStreamMonotonicRawNs();
  }
  void OnValidateScalesEnd(bool /*finite*/) override {
    validate_scales_ns_ = MoeStreamMonotonicRawNs() - begin_ns_;
    if (nvtx_) {
      ScopedNvtxRange::Pop();
    }
  }

  // Zeros for a source that reports nothing.
  uint64_t pread_ns() const { return pread_ns_; }
  uint64_t validate_scales_ns() const { return validate_scales_ns_; }
  const weight_loader::streaming::OsReadStats& stats() const { return stats_; }

 private:
  const bool nvtx_;
  const uint32_t group_;
  const int slot_;
  const int32_t expert_;
  uint64_t begin_ns_ = 0;
  uint64_t pread_ns_ = 0;
  uint64_t validate_scales_ns_ = 0;
  weight_loader::streaming::OsReadStats stats_;
};

bool LayoutsEqual(const ExpertRecordLayout& a, const ExpertRecordLayout& b) {
  return a.num_experts == b.num_experts && a.ffw_dim == b.ffw_dim &&
         a.latent_dim == b.latent_dim && a.weight_bits == b.weight_bits &&
         a.weight_zero_point_offset == b.weight_zero_point_offset &&
         a.record_stride == b.record_stride &&
         a.record_alignment == b.record_alignment &&
         a.gate_packed_offset == b.gate_packed_offset &&
         a.down_packed_offset == b.down_packed_offset &&
         a.gate_scale_offset == b.gate_scale_offset &&
         a.down_scale_offset == b.down_scale_offset &&
         a.record_format == b.record_format;
}

const char* StreamErrorName(uint32_t error) {
  switch (error) {
    case kLiteRtNvidiaMoeStreamIoError:
      return "io_error";
    case kLiteRtNvidiaMoeStreamBadRecord:
      return "bad_record";
    case kLiteRtNvidiaMoeStreamHostStopped:
      return "host_stopped";
    case kLiteRtNvidiaMoeStreamTimeout:
      return "watchdog_timeout";
    case kLiteRtNvidiaMoeStreamHostDead:
      return "host_heartbeat_stopped";
    case kLiteRtNvidiaMoeStreamHostFailed:
      return "host_failed";
    case kLiteRtNvidiaMoeStreamProtocol:
      return "protocol_error";
    default:
      return "unknown_error";
  }
}

uint64_t RoundUpU64(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// IEEE-754 round-to-nearest-even FP32 -> FP16, bit-identical to
// LiteRtNvidiaCompactScaleRow's __float2half_rn and moe_plugin.cc.
uint16_t PoolFloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 112;
  uint32_t mantissa = bits & 0x7fffffu;
  if (((bits >> 23) & 0xff) == 0xff) {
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

void CompactScaleRowHost(const float* scales, int32_t blocks,
                         uint8_t* fractions, uint16_t* max_half) {
  float largest = 0.0f;
  for (int32_t b = 0; b < blocks; ++b) {
    largest = std::fmax(largest, scales[b]);
  }
  const uint16_t raw_max = PoolFloatToHalfBits(largest);
  *max_half = raw_max;
  const float stored = MoeHalfBitsToFloat(raw_max);
  for (int32_t b = 0; b < blocks; ++b) {
    const float fraction =
        stored > 0.0f ? scales[b] / stored * 255.0f + 0.5f : 0.0f;
    const int value = static_cast<int>(fraction);
    fractions[b] =
        static_cast<uint8_t>(value < 0 ? 0 : value > 255 ? 255 : value);
  }
}

// Layout of one raw "odml.moe_expert_records.v1" record on disk and the
// converted kernel-layout pieces inside one aligned host pool slot.
struct PoolRecordFormat {
  // Raw input-order fields [3..8] = [gate_w, gate_s, up_w, up_s, down_w, down_s]
  std::array<uint64_t, 6> raw_offsets{};
  std::array<uint64_t, 6> raw_sizes{};
  uint64_t raw_payload_bytes = 0;

  // Kernel-layout pieces [0..8] =
  //   0..2: gate, up, down weights (INT4, expert-major)
  //   3..5: gate, up, down compact scale fractions (uint8_t per 32-dim block)
  //   6..8: gate, up, down compact scale row maxima (FP16 per row)
  std::array<uint64_t, 9> piece_offsets{};
  uint64_t pool_slot_stride = 0;
  int32_t weight_bits = 4;
  int32_t centered = 0;
  bool widen_int2 = false;
  bool centered_int2 = false;
};

bool ComputePoolRecordFormat(const MoeStreamSession::PoolGroupSpec& spec,
                             PoolRecordFormat* fmt, std::string* error) {
  const auto fail = [error](std::string msg) {
    if (error != nullptr) *error = std::move(msg);
    return false;
  };
  if (spec.experts < 1 || spec.experts > LITERT_NVIDIA_MOE_POOL_MAX_IDS) {
    return fail("pool group experts must be in [1, 1024]");
  }
  if (spec.top_k < 1 || spec.top_k > 32 || spec.top_k > spec.experts) {
    return fail("pool group top_k must be in [1, min(32, experts)]");
  }
  if (spec.model_dim < 32 || (spec.model_dim % 32) != 0 ||
      spec.hidden_dim < 32 || (spec.hidden_dim % 32) != 0) {
    return fail("pool group model_dim and hidden_dim must be multiples of 32");
  }
  if (spec.scale_type != 0 && spec.scale_type != 1) {
    return fail("pool group scale_type must be 0 (FP32) or 1 (FP16)");
  }
  if (spec.weight_encoding != kMoeWeightsInt4 &&
      spec.weight_encoding != kMoeWeightsInt2 &&
      spec.weight_encoding != kMoeWeightsCenteredInt2) {
    return fail("pool group weight_encoding must be INT4 or INT2");
  }
  if (!weight_loader::streaming::IsValidRecordAlignment(
          spec.record_alignment)) {
    return fail("pool group record_alignment must be power-of-two >= 4096");
  }
  const uint32_t model_blocks = static_cast<uint32_t>(spec.model_dim / 32);
  const uint32_t hidden_blocks = static_cast<uint32_t>(spec.hidden_dim / 32);
  if (spec.scale_repeat[0] == 0 || (model_blocks % spec.scale_repeat[0]) != 0 ||
      spec.scale_repeat[1] == 0 || (model_blocks % spec.scale_repeat[1]) != 0 ||
      spec.scale_repeat[2] == 0 ||
      (hidden_blocks % spec.scale_repeat[2]) != 0) {
    return fail("pool group scale_repeat must divide block counts");
  }

  const bool is_int2 = IsMoeInt2Encoding(spec.weight_encoding);
  const uint64_t raw_w_bits = is_int2 ? 2 : 4;
  const uint64_t scale_elem_bytes = spec.scale_type == 0 ? 4 : 2;
  const uint64_t hidden = static_cast<uint64_t>(spec.hidden_dim);
  const uint64_t model = static_cast<uint64_t>(spec.model_dim);

  PoolRecordFormat out;
  out.raw_sizes[0] = hidden * model * raw_w_bits / 8;
  out.raw_sizes[1] =
      hidden * (model_blocks / spec.scale_repeat[0]) * scale_elem_bytes;
  out.raw_sizes[2] = hidden * model * raw_w_bits / 8;
  out.raw_sizes[3] =
      hidden * (model_blocks / spec.scale_repeat[1]) * scale_elem_bytes;
  out.raw_sizes[4] = model * hidden * raw_w_bits / 8;
  out.raw_sizes[5] =
      model * (hidden_blocks / spec.scale_repeat[2]) * scale_elem_bytes;

  uint64_t cursor = 0;
  for (int i = 0; i < 6; ++i) {
    cursor = RoundUpU64(cursor, 16);
    out.raw_offsets[i] = cursor;
    cursor += out.raw_sizes[i];
  }
  out.raw_payload_bytes = RoundUpU64(cursor, 16);
  if (spec.record_stride == 0 ||
      (spec.record_stride % spec.record_alignment) != 0 ||
      spec.record_stride < out.raw_payload_bytes) {
    return fail("pool group record_stride is misaligned or smaller than record");
  }
  if (spec.bank_length !=
      static_cast<uint64_t>(spec.experts) * spec.record_stride) {
    return fail("pool group bank_length must equal experts * record_stride");
  }

  // Converted kernel pieces live disjointly after raw_payload_bytes so direct
  // I/O lands straight into the pool slot and INT4 weights need zero copy.
  out.widen_int2 = is_int2;
  out.centered_int2 = (spec.weight_encoding == kMoeWeightsCenteredInt2);
  out.weight_bits = 4;
  out.centered = 0;
  uint64_t conv_cursor = out.raw_payload_bytes;
  if (!is_int2) {
    out.piece_offsets[0] = out.raw_offsets[0];
    out.piece_offsets[1] = out.raw_offsets[2];
    out.piece_offsets[2] = out.raw_offsets[4];
  } else {
    const uint64_t int4_gate_bytes = hidden * model / 2;
    const uint64_t int4_down_bytes = model * hidden / 2;
    conv_cursor = RoundUpU64(conv_cursor, 16);
    out.piece_offsets[0] = conv_cursor;
    conv_cursor += int4_gate_bytes;
    conv_cursor = RoundUpU64(conv_cursor, 16);
    out.piece_offsets[1] = conv_cursor;
    conv_cursor += int4_gate_bytes;
    conv_cursor = RoundUpU64(conv_cursor, 16);
    out.piece_offsets[2] = conv_cursor;
    conv_cursor += int4_down_bytes;
  }
  const uint64_t frac_bytes[3] = {
      hidden * model_blocks,
      hidden * model_blocks,
      model * hidden_blocks,
  };
  const uint64_t max_bytes[3] = {
      hidden * sizeof(uint16_t),
      hidden * sizeof(uint16_t),
      model * sizeof(uint16_t),
  };
  for (int i = 0; i < 3; ++i) {
    conv_cursor = RoundUpU64(conv_cursor, 16);
    out.piece_offsets[3 + i] = conv_cursor;
    conv_cursor += frac_bytes[i];
  }
  for (int i = 0; i < 3; ++i) {
    conv_cursor = RoundUpU64(conv_cursor, 16);
    out.piece_offsets[6 + i] = conv_cursor;
    conv_cursor += max_bytes[i];
  }
  out.pool_slot_stride = RoundUpU64(
      std::max<uint64_t>(spec.record_stride, conv_cursor),
      spec.record_alignment);
  *fmt = out;
  return true;
}

bool ConvertPoolRecordInPlace(const MoeStreamSession::PoolGroupSpec& spec,
                              const PoolRecordFormat& fmt, uint8_t* slot_base) {
  if (fmt.widen_int2) {
    const int raw_w_idx[3] = {0, 2, 4};
    for (int p = 0; p < 3; ++p) {
      MoeExpandInt2ToInt4(slot_base + fmt.raw_offsets[raw_w_idx[p]],
                          static_cast<size_t>(fmt.raw_sizes[raw_w_idx[p]]),
                          fmt.centered_int2, slot_base + fmt.piece_offsets[p]);
    }
  }
  const int raw_s_idx[3] = {1, 3, 5};
  const size_t piece_rows[3] = {static_cast<size_t>(spec.hidden_dim),
                                static_cast<size_t>(spec.hidden_dim),
                                static_cast<size_t>(spec.model_dim)};
  const size_t piece_blocks[3] = {static_cast<size_t>(spec.model_dim / 32),
                                  static_cast<size_t>(spec.model_dim / 32),
                                  static_cast<size_t>(spec.hidden_dim / 32)};
  const size_t scale_elem = spec.scale_type == 0 ? 4u : 2u;
  std::vector<float> row_scales;
  for (int p = 0; p < 3; ++p) {
    const size_t rows = piece_rows[p];
    const size_t blocks = piece_blocks[p];
    const size_t repeat = spec.scale_repeat[p];
    const size_t file_blocks = blocks / repeat;
    const size_t row_in_bytes = file_blocks * scale_elem;
    row_scales.resize(blocks);
    const uint8_t* src = slot_base + fmt.raw_offsets[raw_s_idx[p]];
    uint8_t* dst_frac = slot_base + fmt.piece_offsets[3 + p];
    auto* dst_max = reinterpret_cast<uint16_t*>(
        slot_base + fmt.piece_offsets[6 + p]);
    for (size_t r = 0; r < rows; ++r) {
      const uint8_t* in_row = src + r * row_in_bytes;
      if (spec.scale_type == 0) {
        std::memcpy(row_scales.data(), in_row, row_in_bytes);
      } else {
        for (size_t b = 0; b < file_blocks; ++b) {
          uint16_t bits = 0;
          std::memcpy(&bits, in_row + b * sizeof(bits), sizeof(bits));
          row_scales[b] = MoeHalfBitsToFloat(bits);
        }
      }
      for (size_t b = 0; b < file_blocks; ++b) {
        if (!std::isfinite(row_scales[b])) {
          return false;
        }
      }
      if (fmt.centered_int2) {
        MoeHalveScales(row_scales.data(), file_blocks);
      }
      if (repeat > 1) {
        for (size_t b = file_blocks; b-- > 0;) {
          const float s = row_scales[b];
          std::fill_n(row_scales.data() + b * repeat, repeat, s);
        }
      }
      CompactScaleRowHost(row_scales.data(), static_cast<int32_t>(blocks),
                          dst_frac + r * blocks, dst_max + r);
    }
  }
  return true;
}

bool PoolSpecsCompatible(const MoeStreamSession::PoolGroupSpec& a,
                         const MoeStreamSession::PoolGroupSpec& b,
                         int32_t resolved_pool_slots) {
  return a.bank_length == b.bank_length && a.experts == b.experts &&
         a.top_k == b.top_k && a.model_dim == b.model_dim &&
         a.hidden_dim == b.hidden_dim && a.scale_type == b.scale_type &&
         a.weight_encoding == b.weight_encoding &&
         a.scale_repeat[0] == b.scale_repeat[0] &&
         a.scale_repeat[1] == b.scale_repeat[1] &&
         a.scale_repeat[2] == b.scale_repeat[2] &&
         a.record_stride == b.record_stride &&
         a.record_alignment == b.record_alignment &&
         (b.pool_slots == 0 || b.pool_slots == resolved_pool_slots);
}

// --- Heap-backed backend for CPU tests --------------------------------------

void UpdateMaxAtomic(std::atomic<uint64_t>& target, uint64_t value) {
  uint64_t cur = target.load(std::memory_order_relaxed);
  while (value > cur &&
         !target.compare_exchange_weak(cur, value, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
  }
}

class HostMoeStreamDeviceBackend final : public MoeStreamDeviceBackend {
 public:
  explicit HostMoeStreamDeviceBackend(bool supports_device_tier)
      : supports_device_tier_(supports_device_tier) {}

  Expected<void> InitTransferThread() override { return {}; }
  void ShutdownTransferThread() override {}
  bool SupportsDeviceTier() const override { return supports_device_tier_; }

  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    if (size == 0 || !IsPowerOfTwo(alignment) ||
        size > std::numeric_limits<size_t>::max() - alignment) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid mapped allocation size or alignment");
    }
    const auto t0 = steady_clock::now();
    const size_t raw_bytes = size + alignment;
    auto* raw = new uint8_t[raw_bytes];
    std::memset(raw, 0, raw_bytes);
    void* aligned = AlignUpPtr(raw, alignment);
    const uint64_t us = static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now() - t0).count());
    UpdateMaxAtomic(max_alloc_mapped_us_, us);
    return MoeStreamMappedAllocation{aligned, aligned, raw, raw_bytes};
  }

  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    delete[] static_cast<uint8_t*>(alloc.raw_alloc);
  }

  Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) override {
    if (size == 0 || !IsPowerOfTwo(alignment) ||
        size > std::numeric_limits<size_t>::max() - alignment) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid device allocation size or alignment");
    }
    const size_t raw_bytes = size + alignment;
    auto* raw = new uint8_t[raw_bytes];
    std::memset(raw, 0, raw_bytes);
    void* aligned = AlignUpPtr(raw, alignment);
    return MoeStreamDeviceAllocation{aligned, raw, raw_bytes};
  }

  void FreeDevice(const MoeStreamDeviceAllocation& alloc) override {
    delete[] static_cast<uint8_t*>(alloc.raw_alloc);
  }

  Expected<void> UploadInitial(void* dst_device, const void* src_host,
                               size_t bytes) override {
    if (dst_device == nullptr || src_host == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null pointer in UploadInitial");
    }
    std::memcpy(dst_device, src_host, bytes);
    return {};
  }

  Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                              const void* src_host,
                                              size_t bytes) override {
    if (dst_device == nullptr || src_host == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null pointer in StartH2D");
    }
    std::memcpy(dst_device, src_host, bytes);
    copies_started_.fetch_add(1, std::memory_order_relaxed);
    return MoeStreamAsyncCopyHandle{next_token_++};
  }

  bool ReadCacheControl(const moe_cache::Control* device,
                        moe_cache::Control* host) override {
    *host = *device;
    return true;
  }

  // The device memory of this backend is host memory: the table is published
  // to with the compare-and-swap of a host.
  bool SupportsReadyTable() const override { return true; }

  Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes, void* ready_table,
      uint32_t index, uint64_t expected, uint64_t desired) override {
    const auto t0 = steady_clock::now();
    if (ready_table == nullptr || index >= moe_cache::kMaxKeys ||
        (bytes != 0 && (dst_device == nullptr || src_host == nullptr))) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid StartH2DAndPublish arguments");
    }
    if (bytes != 0) {
      std::memcpy(dst_device, src_host, bytes);
    }
    // After the copy, as a device does it on the stream of the copy.
    static_cast<void>(MoeStreamReadyCas(
        static_cast<uint64_t*>(ready_table) + index, expected, desired));
    copies_started_.fetch_add(1, std::memory_order_relaxed);
    ready_publishes_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t us = static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now() - t0).count());
    UpdateMaxAtomic(max_start_publish_us_, us);
    return MoeStreamAsyncCopyHandle{next_token_++};
  }

  Expected<MoeStreamAsyncCopyHandle> StartCachePush(
      const moe_cache::View& view, const moe_cache::Fill& fill,
      void* dst_device, const void* src_host, const void* /*src_mapped_device*/,
      size_t bytes, bool /*bank*/) override {
    copy_engine_pushes_.fetch_add(1, std::memory_order_relaxed);
    return StartH2DAndPublish(dst_device, src_host, bytes, view.ready,
                              static_cast<uint32_t>(fill.slot), fill.ready_word,
                              moe_cache::Published(fill.ready_word));
  }

  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle) override {
    const auto t0 = steady_clock::now();
    copies_completed_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t us = static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now() - t0).count());
    UpdateMaxAtomic(max_poll_copy_us_, us);
    return true;
  }

  MoeStreamDeviceBackendStats DebugStats() const override {
    MoeStreamDeviceBackendStats stats;
    stats.copies_started = copies_started_.load(std::memory_order_relaxed);
    stats.copies_completed = copies_completed_.load(std::memory_order_relaxed);
    stats.ready_publishes = ready_publishes_.load(std::memory_order_relaxed);
    stats.copy_engine_pushes =
        copy_engine_pushes_.load(std::memory_order_relaxed);
    stats.max_start_publish_us =
        max_start_publish_us_.load(std::memory_order_relaxed);
    stats.max_poll_copy_us = max_poll_copy_us_.load(std::memory_order_relaxed);
    stats.max_alloc_mapped_us =
        max_alloc_mapped_us_.load(std::memory_order_relaxed);
    return stats;
  }

  Expected<uint32_t> CalibrateHeartbeatPolls(const void*, uint32_t, uint32_t,
                                             uint32_t* measured_ticks) override {
    if (measured_ticks != nullptr) *measured_ticks = 0u;
    return 0u;
  }

 private:
  const bool supports_device_tier_;
  uint64_t next_token_ = 1;
  std::atomic<uint64_t> copies_started_{0};
  std::atomic<uint64_t> copies_completed_{0};
  std::atomic<uint64_t> ready_publishes_{0};
  std::atomic<uint64_t> copy_engine_pushes_{0};
  std::atomic<uint64_t> max_start_publish_us_{0};
  std::atomic<uint64_t> max_poll_copy_us_{0};
  std::atomic<uint64_t> max_alloc_mapped_us_{0};
};

#ifdef LITERT_NVIDIA_MOE_STREAM_HAS_CUDA

// --- CUDA-backed backend (GPU tests & dispatch) -----------------------------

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

// The PTX 7.0 kernels that the backend launches on its stream.
//
// litert_nvidia_moe_calibrate_poll: the calibration kernel, matching the
// volatile poll loop of MoeStreamAcquireReady(), with the pause that a poll of
// that loop ends with (MoeStreamNanosleep()). Writes out[0] = polls,
// out[1] = actual_ticks. Exits early if host_status (at hb + 4 bytes) becomes
// non-zero.
//
// litert_nvidia_moe_publish_ready: the publication of a copy in a device
// ready table (moe_stream_mailbox.h). Word p_slot of the table becomes
// p_desired if it is p_expected, as one atomic step, and the result is made
// visible to every thread of the device before the kernel ends.
constexpr char kTransferStreamPtx[] = R"(
.version 7.0
.target sm_70
.address_size 64

.visible .entry litert_nvidia_moe_calibrate_poll(
    .param .u64 p_hb,
    .param .u64 p_out,
    .param .u32 p_ticks,
    .param .u32 p_max) {
  .reg .u64 %hb, %out;
  .reg .u32 %target, %maxp, %beat0, %beat, %diff, %polls, %hstat;
  .reg .pred %p0, %p1, %p2;
  ld.param.u64 %hb, [p_hb];
  ld.param.u64 %out, [p_out];
  ld.param.u32 %target, [p_ticks];
  ld.param.u32 %maxp, [p_max];
  ld.volatile.global.u32 %beat0, [%hb];
  mov.u32 %polls, 0;
  mov.u32 %diff, 0;
LOOP:
  add.u32 %polls, %polls, 1;
  ld.volatile.global.u32 %hstat, [%hb+4];
  setp.ne.u32 %p2, %hstat, 0;
  @%p2 bra DONE;
  ld.volatile.global.u32 %beat, [%hb];
  sub.u32 %diff, %beat, %beat0;
  setp.ge.u32 %p0, %diff, %target;
  @%p0 bra DONE;
  setp.ge.u32 %p1, %polls, %maxp;
  @%p1 bra DONE;
  nanosleep.u32 500;
  bra LOOP;
DONE:
  st.volatile.global.u32 [%out], %polls;
  st.volatile.global.u32 [%out+4], %diff;
  membar.sys;
  ret;
}

.visible .entry litert_nvidia_moe_publish_ready(
    .param .u64 p_table,
    .param .u32 p_slot,
    .param .u64 p_expected,
    .param .u64 p_desired) {
  .reg .u64 %tab, %off, %exp, %des, %old;
  .reg .u32 %slot;
  ld.param.u64 %tab, [p_table];
  ld.param.u32 %slot, [p_slot];
  ld.param.u64 %exp, [p_expected];
  ld.param.u64 %des, [p_desired];
  cvt.u64.u32 %off, %slot;
  shl.b64 %off, %off, 3;
  add.u64 %tab, %tab, %off;
  membar.sys;
  atom.global.cas.b64 %old, [%tab], %exp, %des;
  membar.gl;
  ret;
}
)";

struct CudaDriverCalibApi {
  decltype(&cuModuleLoadData) module_load_data = nullptr;
  decltype(&cuModuleUnload) module_unload = nullptr;
  decltype(&cuModuleGetFunction) module_get_function = nullptr;
  decltype(&cuLaunchKernel) launch_kernel = nullptr;
};

const CudaDriverCalibApi* GetCudaDriverCalibApi() {
  static const CudaDriverCalibApi* const api =
      []() -> const CudaDriverCalibApi* {
#ifdef _WIN32
    HMODULE library =
        LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
      library = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    }
#endif
    if (library == nullptr) return nullptr;
    auto* loaded = new CudaDriverCalibApi();
    const auto resolve = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(
#ifdef _WIN32
          GetProcAddress(library, name));
#else
          dlsym(library, name));
#endif
      return fn != nullptr;
    };
    if (!resolve(loaded->module_load_data, "cuModuleLoadData") ||
        !resolve(loaded->module_unload, "cuModuleUnload") ||
        !resolve(loaded->module_get_function, "cuModuleGetFunction") ||
        !resolve(loaded->launch_kernel, "cuLaunchKernel")) {
      delete loaded;
      return nullptr;
    }
    return loaded;
  }();
  return api;
}

template <typename Fn, typename... Args>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI decltype(auto) CallCudaDriver(Fn fn,
                                                             Args&&... args) {
  return fn(std::forward<Args>(args)...);
}

Error CudaError(const char* call, cudaError_t err) {
  return Error(kLiteRtStatusErrorRuntimeFailure,
               std::string(call) + " failed: " + cudaGetErrorString(err));
}

class CudaMoeStreamDeviceBackend final : public MoeStreamDeviceBackend {
 public:
  explicit CudaMoeStreamDeviceBackend(int device_id) : device_id_(device_id) {}

  Expected<void> InitTransferThread() override {
    transfer_thread_id_ = std::this_thread::get_id();
    int dev = device_id_;
    if (dev < 0) {
      const cudaError_t err = cudaGetDevice(&dev);
      if (err != cudaSuccess) return CudaError("cudaGetDevice", err);
    } else {
      const cudaError_t err = cudaSetDevice(dev);
      if (err != cudaSuccess) return CudaError("cudaSetDevice", err);
    }
    active_device_ = dev;
    // Enter relaxed capture mode once for the lifetime of the transfer thread
    // so H2D copies and calibration never interact with another thread's
    // cudaStreamCaptureModeGlobal capture (Invariant I3).
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
      prev_capture_mode_ = mode;
      capture_mode_set_ = true;
    } else {
      static_cast<void>(cudaGetLastError());
    }
    // Ensure primary CUDA context is active on this thread.
    const cudaError_t init_err = cudaFree(nullptr);
    if (init_err != cudaSuccess) return CudaError("cudaFree(0)", init_err);
    int least_prio = 0;
    int greatest_prio = 0;
    cudaError_t stream_err = cudaErrorUnknown;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) ==
        cudaSuccess) {
      stream_err = cudaStreamCreateWithPriority(
          &h2d_stream_, cudaStreamNonBlocking, greatest_prio);
    } else {
      static_cast<void>(cudaGetLastError());
    }
    if (stream_err != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      stream_err =
          cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking);
    }
    if (stream_err != cudaSuccess) {
      return CudaError("cudaStreamCreateWithFlags", stream_err);
    }
    // The mover of cache records, per session (M17): see MoeStreamPushMode.
    auto push = ParseMoeStreamPushMode(std::getenv(kMoeStreamEnvPush));
    if (!push) return push.Error();
    push_mode_ = *push;
    // Preload all cache and LUT MoE kernels before any concurrent wait can
    // block CUDA lazy loading (M14).
    if (const cudaError_t err = moe_cache::Preload(); err != cudaSuccess) {
      return CudaError("moe_cache::Preload", err);
    }
    if (const cudaError_t err = LiteRtNvidiaLutMoePreload();
        err != cudaSuccess) {
      return CudaError("LiteRtNvidiaLutMoePreload", err);
    }
    kernels_preloaded_.store(true, std::memory_order_release);
    // Best-effort load of the PTX kernels: without the one, no calibration;
    // without the other, no device ready table.
    if (const CudaDriverCalibApi* api = GetCudaDriverCalibApi();
        api != nullptr) {
      CUmodule mod = nullptr;
      if (CallCudaDriver(api->module_load_data, &mod, kTransferStreamPtx) ==
          CUDA_SUCCESS) {
        CUfunction calib = nullptr;
        if (CallCudaDriver(api->module_get_function, &calib, mod,
                           "litert_nvidia_moe_calibrate_poll") ==
            CUDA_SUCCESS) {
          calib_func_ = calib;
        }
        CUfunction publish = nullptr;
        if (CallCudaDriver(api->module_get_function, &publish, mod,
                           "litert_nvidia_moe_publish_ready") ==
            CUDA_SUCCESS) {
          publish_func_ = publish;
        }
      }
      if (calib_func_ != nullptr || publish_func_ != nullptr) {
        calib_module_ = mod;
      } else if (mod != nullptr) {
        CallCudaDriver(api->module_unload, mod);
      }
      // The publication is trusted with the records that the kernels read
      // only if it does on this device what it is for.
      if (publish_func_ != nullptr && !PublishKernelWorks(*api)) {
        publish_func_ = nullptr;
      }
    }
    const bool ready_ok = publish_func_ != nullptr;
    publish_self_tested_.store(ready_ok, std::memory_order_release);
    supports_ready_table_.store(ready_ok, std::memory_order_release);
    return {};
  }

  void ShutdownTransferThread() override {
    if (h2d_stream_ != nullptr) {
      // Synchronize only the transfer thread's own stream inside relaxed mode.
      static_cast<void>(cudaStreamSynchronize(h2d_stream_));
    }
    if (calib_out_host_ != nullptr) {
      static_cast<void>(cudaFreeHost(calib_out_host_));
      calib_out_host_ = nullptr;
      calib_out_dev_ = nullptr;
    }
    // The stream is idle now: no event is pending. The events of copies that
    // were never polled to their end, and the ones kept for reuse.
    for (auto& [token, ev] : events_) {
      static_cast<void>(cudaEventDestroy(ev));
    }
    events_.clear();
    for (const cudaEvent_t ev : free_events_) {
      static_cast<void>(cudaEventDestroy(ev));
    }
    free_events_.clear();
    events_pooled_.store(0, std::memory_order_relaxed);
    if (calib_module_ != nullptr) {
      if (const CudaDriverCalibApi* api = GetCudaDriverCalibApi();
          api != nullptr) {
        CallCudaDriver(api->module_unload, calib_module_);
      }
      calib_module_ = nullptr;
      calib_func_ = nullptr;
      publish_func_ = nullptr;
    }
    if (h2d_stream_ != nullptr) {
      static_cast<void>(cudaStreamDestroy(h2d_stream_));
      h2d_stream_ = nullptr;
    }
    if (capture_mode_set_) {
      cudaStreamCaptureMode mode = prev_capture_mode_;
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
      capture_mode_set_ = false;
    }
  }

  bool SupportsDeviceTier() const override { return true; }

  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    if (size == 0 || !IsPowerOfTwo(alignment) ||
        size > std::numeric_limits<size_t>::max() - alignment) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid CUDA mapped allocation size or alignment");
    }
    const auto t0 = steady_clock::now();
    const auto record_alloc_time = [&]() {
      const uint64_t us = static_cast<uint64_t>(
          duration_cast<microseconds>(steady_clock::now() - t0).count());
      UpdateMaxAtomic(max_alloc_mapped_us_, us);
    };
    RelaxedCaptureScope relaxed;
    const size_t raw_bytes = size + alignment;
    void* raw_host = nullptr;
    const cudaError_t alloc_err = cudaHostAlloc(
        &raw_host, raw_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (alloc_err != cudaSuccess) {
      record_alloc_time();
      return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                   std::string("cudaHostAlloc failed: ") +
                       cudaGetErrorString(alloc_err));
    }
    std::memset(raw_host, 0, raw_bytes);
    void* aligned_host = AlignUpPtr(raw_host, alignment);
    void* aligned_dev = nullptr;
    const cudaError_t ptr_err =
        cudaHostGetDevicePointer(&aligned_dev, aligned_host, 0);
    if (ptr_err != cudaSuccess) {
      cudaFreeHost(raw_host);
      record_alloc_time();
      return CudaError("cudaHostGetDevicePointer", ptr_err);
    }
    if ((reinterpret_cast<uintptr_t>(aligned_dev) & (alignment - 1)) != 0) {
      cudaFreeHost(raw_host);
      record_alloc_time();
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Mapped device pointer is not aligned to record_alignment");
    }
    record_alloc_time();
    return MoeStreamMappedAllocation{aligned_host, aligned_dev, raw_host,
                                     raw_bytes};
  }

  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    if (alloc.raw_alloc != nullptr) {
      RelaxedCaptureScope relaxed;
      static_cast<void>(cudaFreeHost(alloc.raw_alloc));
    }
  }

  Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) override {
    if (size == 0 || !IsPowerOfTwo(alignment) ||
        size > std::numeric_limits<size_t>::max() - alignment) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid CUDA device allocation size or alignment");
    }
    RelaxedCaptureScope relaxed;
    const size_t raw_bytes = size + alignment;
    void* raw_dev = nullptr;
    const cudaError_t err = cudaMalloc(&raw_dev, raw_bytes);
    if (err != cudaSuccess) {
      return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                   std::string("cudaMalloc failed: ") +
                       cudaGetErrorString(err));
    }
    void* aligned_dev = AlignUpPtr(raw_dev, alignment);
    return MoeStreamDeviceAllocation{aligned_dev, raw_dev, raw_bytes};
  }

  void FreeDevice(const MoeStreamDeviceAllocation& alloc) override {
    if (alloc.raw_alloc != nullptr) {
      RelaxedCaptureScope relaxed;
      static_cast<void>(cudaFree(alloc.raw_alloc));
    }
  }

  Expected<void> UploadInitial(void* dst_device, const void* src_host,
                               size_t bytes) override {
    if (dst_device == nullptr || src_host == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null pointer in CUDA UploadInitial");
    }
    if (bytes == 0) return {};
    RelaxedCaptureScope relaxed;
    // Copy on a dedicated non-blocking stream and synchronize it before
    // returning: pageable cudaMemcpy(..., H2D) returns after staging, before
    // legacy stream 0's DMA reaches device memory, which would race with
    // non-blocking h2d_stream_ / compute streams.
    cudaStream_t upload_stream = nullptr;
    const cudaError_t create_err =
        cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking);
    if (create_err != cudaSuccess) {
      return CudaError("cudaStreamCreateWithFlags UploadInitial", create_err);
    }
    const cudaError_t copy_err = cudaMemcpyAsync(
        dst_device, src_host, bytes, cudaMemcpyHostToDevice, upload_stream);
    const cudaError_t sync_err =
        copy_err == cudaSuccess ? cudaStreamSynchronize(upload_stream)
                                : copy_err;
    static_cast<void>(cudaStreamDestroy(upload_stream));
    if (copy_err != cudaSuccess) {
      return CudaError("cudaMemcpyAsync H2D UploadInitial", copy_err);
    }
    if (sync_err != cudaSuccess) {
      return CudaError("cudaStreamSynchronize UploadInitial", sync_err);
    }
    return {};
  }

  Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                              const void* src_host,
                                              size_t bytes) override {
    if (h2d_stream_ == nullptr || dst_device == nullptr ||
        src_host == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid CUDA StartH2D arguments");
    }
    return StartCopy(dst_device, src_host, bytes, /*publication=*/nullptr);
  }

  bool SupportsReadyTable() const override {
    return supports_ready_table_.load(std::memory_order_acquire);
  }

  Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes, void* ready_table,
      uint32_t index, uint64_t expected, uint64_t desired) override {
    const auto t0 = steady_clock::now();
    if (h2d_stream_ == nullptr || publish_func_ == nullptr ||
        ready_table == nullptr || index >= moe_cache::kMaxKeys ||
        (bytes != 0 && (dst_device == nullptr || src_host == nullptr))) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid CUDA StartH2DAndPublish arguments");
    }
    const Publication publication{ready_table, index, expected, desired};
    auto res = StartCopy(dst_device, src_host, bytes, &publication);
    const uint64_t us = static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now() - t0).count());
    UpdateMaxAtomic(max_start_publish_us_, us);
    return res;
  }

  Expected<MoeStreamAsyncCopyHandle> StartCachePush(
      const moe_cache::View& view, const moe_cache::Fill& fill,
      void* dst_device, const void* src_host, const void* src_mapped_device,
      size_t bytes, bool bank) override {
    // The copy engine runs on this thread's transfer stream only: never in a
    // layer's stream, where a captured graph could not hold it.
    const bool copy_engine =
        push_mode_ == MoeStreamPushMode::kCopyEngine ||
        (push_mode_ == MoeStreamPushMode::kAuto && bank) ||
        src_mapped_device == nullptr;
    if (copy_engine) {
      copy_engine_pushes_.fetch_add(1, std::memory_order_relaxed);
      return StartH2DAndPublish(dst_device, src_host, bytes, view.ready,
                                static_cast<uint32_t>(fill.slot),
                                fill.ready_word,
                                moe_cache::Published(fill.ready_word));
    }
    const auto t0 = steady_clock::now();
    if (h2d_stream_ == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid CUDA StartCachePush stream");
    }
    cudaEvent_t ev = nullptr;
    const cudaError_t ev_err = AcquireEvent(&ev);
    if (ev_err != cudaSuccess) {
      return CudaError("cudaEventCreateWithFlags", ev_err);
    }
    const cudaError_t push_err =
        moe_cache::LaunchPush(view, fill, src_mapped_device, h2d_stream_);
    if (push_err != cudaSuccess) {
      ReleaseEvent(ev);
      return CudaError("moe_cache::LaunchPush", push_err);
    }
    kernel_pushes_.fetch_add(1, std::memory_order_relaxed);
    ready_publishes_.fetch_add(1, std::memory_order_relaxed);
    const cudaError_t rec_err = cudaEventRecord(ev, h2d_stream_);
    if (rec_err != cudaSuccess) {
      static_cast<void>(cudaEventDestroy(ev));
      return CudaError("cudaEventRecord", rec_err);
    }
    const uint64_t token = next_token_++;
    events_[token] = ev;
    copies_started_.fetch_add(1, std::memory_order_relaxed);
    if (events_.size() >
        peak_copies_in_flight_.load(std::memory_order_relaxed)) {
      peak_copies_in_flight_.store(events_.size(), std::memory_order_relaxed);
    }
    const uint64_t us = static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now() - t0).count());
    UpdateMaxAtomic(max_start_publish_us_, us);
    return MoeStreamAsyncCopyHandle{token};
  }

  bool ReadCacheControl(const moe_cache::Control* device,
                        moe_cache::Control* host) override {
    if (device == nullptr || host == nullptr) return false;
    RelaxedCaptureScope relaxed;
    // Off-run-path metrics read-back: event-polled async D2H copy on a
    // dedicated non-blocking stream (no cudaStreamSynchronize, M8).
    cudaStream_t read_stream = nullptr;
    if (cudaStreamCreateWithFlags(&read_stream, cudaStreamNonBlocking) !=
        cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    void* staged = nullptr;
    cudaEvent_t done = nullptr;
    bool copy_started = false;
    bool ok = false;
    if (cudaHostAlloc(&staged, sizeof(moe_cache::Control),
                      cudaHostAllocDefault) == cudaSuccess &&
        cudaEventCreateWithFlags(&done, cudaEventDisableTiming) ==
            cudaSuccess &&
        cudaMemcpyAsync(staged, device, sizeof(moe_cache::Control),
                        cudaMemcpyDeviceToHost, read_stream) == cudaSuccess) {
      copy_started = true;
      if (cudaEventRecord(done, read_stream) == cudaSuccess) {
        const auto deadline = steady_clock::now() + milliseconds(5000);
        cudaError_t q = cudaErrorNotReady;
        while ((q = cudaEventQuery(done)) == cudaErrorNotReady) {
          if (steady_clock::now() >= deadline) break;
          std::this_thread::sleep_for(microseconds(50));
        }
        if (q == cudaSuccess) {
          std::memcpy(host, staged, sizeof(moe_cache::Control));
          ok = true;
        }
      }
    }
    if (!ok) {
      if (copy_started) static_cast<void>(cudaStreamSynchronize(read_stream));
      static_cast<void>(cudaGetLastError());
    }
    if (done != nullptr) static_cast<void>(cudaEventDestroy(done));
    if (staged != nullptr) static_cast<void>(cudaFreeHost(staged));
    static_cast<void>(cudaStreamDestroy(read_stream));
    return ok;
  }

  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    const auto t0 = steady_clock::now();
    const auto record_poll_time = [&]() {
      const uint64_t us = static_cast<uint64_t>(
          duration_cast<microseconds>(steady_clock::now() - t0).count());
      UpdateMaxAtomic(max_poll_copy_us_, us);
    };
    auto it = events_.find(handle.token);
    if (it == events_.end()) {
      record_poll_time();
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown CUDA copy handle");
    }
    const cudaError_t q = cudaEventQuery(it->second);
    if (q == cudaErrorNotReady) {
      record_poll_time();
      return false;
    }
    const cudaEvent_t ev = it->second;
    events_.erase(it);
    if (q != cudaSuccess) {
      // Not an event to trust with another copy.
      static_cast<void>(cudaEventDestroy(ev));
      record_poll_time();
      return CudaError("cudaEventQuery", q);
    }
    ReleaseEvent(ev);
    copies_completed_.fetch_add(1, std::memory_order_relaxed);
    record_poll_time();
    return true;
  }

  MoeStreamDeviceBackendStats DebugStats() const override {
    MoeStreamDeviceBackendStats stats;
    stats.events_created = events_created_.load(std::memory_order_relaxed);
    stats.events_pooled = events_pooled_.load(std::memory_order_relaxed);
    stats.copies_started = copies_started_.load(std::memory_order_relaxed);
    stats.copies_completed = copies_completed_.load(std::memory_order_relaxed);
    stats.peak_copies_in_flight =
        peak_copies_in_flight_.load(std::memory_order_relaxed);
    stats.ready_publishes = ready_publishes_.load(std::memory_order_relaxed);
    stats.max_start_publish_us =
        max_start_publish_us_.load(std::memory_order_relaxed);
    stats.max_poll_copy_us = max_poll_copy_us_.load(std::memory_order_relaxed);
    stats.max_alloc_mapped_us =
        max_alloc_mapped_us_.load(std::memory_order_relaxed);
    stats.push_mode = push_mode_;
    stats.kernel_pushes = kernel_pushes_.load(std::memory_order_relaxed);
    stats.copy_engine_pushes =
        copy_engine_pushes_.load(std::memory_order_relaxed);
    stats.kernels_preloaded =
        kernels_preloaded_.load(std::memory_order_acquire);
    stats.publish_self_tested =
        publish_self_tested_.load(std::memory_order_acquire);
    return stats;
  }

  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void* mailbox_heartbeat_dev, uint32_t target_ticks,
      uint32_t max_polls, uint32_t* measured_ticks) override {
    if (measured_ticks != nullptr) *measured_ticks = 0u;
    if (calib_func_ == nullptr || h2d_stream_ == nullptr ||
        mailbox_heartbeat_dev == nullptr || target_ticks == 0) {
      return 0u;
    }
    const CudaDriverCalibApi* api = GetCudaDriverCalibApi();
    if (api == nullptr) return 0u;

    if (calib_out_host_ == nullptr) {
      void* out_host = nullptr;
      const cudaError_t alloc_err = cudaHostAlloc(
          &out_host, 64, cudaHostAllocMapped | cudaHostAllocPortable);
      if (alloc_err != cudaSuccess) {
        return CudaError("cudaHostAlloc calibration", alloc_err);
      }
      void* out_dev = nullptr;
      const cudaError_t ptr_err =
          cudaHostGetDevicePointer(&out_dev, out_host, 0);
      if (ptr_err != cudaSuccess) {
        static_cast<void>(cudaFreeHost(out_host));
        return CudaError("cudaHostGetDevicePointer calibration", ptr_err);
      }
      calib_out_host_ = out_host;
      calib_out_dev_ = out_dev;
    }
    std::memset(calib_out_host_, 0, 64);

    uint64_t hb_addr = reinterpret_cast<uint64_t>(mailbox_heartbeat_dev);
    uint64_t out_addr = reinterpret_cast<uint64_t>(calib_out_dev_);
    void* params[4] = {&hb_addr, &out_addr, &target_ticks, &max_polls};
    const CUresult launch_res = CallCudaDriver(
        api->launch_kernel, calib_func_, 1u, 1u, 1u, 1u, 1u, 1u, 0u,
        reinterpret_cast<CUstream>(h2d_stream_), params, nullptr);
    if (launch_res != CUDA_SUCCESS) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "cuLaunchKernel calibration failed");
    }

    cudaEvent_t done_ev = nullptr;
    const cudaError_t ev_err = AcquireEvent(&done_ev);
    if (ev_err != cudaSuccess) {
      return CudaError("cudaEventCreateWithFlags calibration", ev_err);
    }
    const cudaError_t rec_err = cudaEventRecord(done_ev, h2d_stream_);
    if (rec_err != cudaSuccess) {
      static_cast<void>(cudaEventDestroy(done_ev));
      return CudaError("cudaEventRecord calibration", rec_err);
    }

    // Poll with cudaEventQuery (never blocking synchronize while serving, I3).
    // calib_out_host_ stays owned by this backend and is freed only in
    // ShutdownTransferThread() after cudaStreamSynchronize(h2d_stream_).
    const auto deadline = steady_clock::now() + milliseconds(5000);
    cudaError_t q = cudaErrorNotReady;
    while ((q = cudaEventQuery(done_ev)) == cudaErrorNotReady) {
      if (steady_clock::now() >= deadline) break;
      std::this_thread::sleep_for(microseconds(100));
    }
    if (q == cudaSuccess) {
      ReleaseEvent(done_ev);
    } else {
      // Still pending, or failed: not an event to reuse.
      static_cast<void>(cudaEventDestroy(done_ev));
    }
    uint32_t polls = 0u;
    uint32_t ticks = 0u;
    if (q == cudaSuccess) {
      const auto* words = static_cast<const uint32_t*>(calib_out_host_);
      polls = MoeStreamLoadAcquireU32(&words[0]);
      ticks = MoeStreamLoadAcquireU32(&words[1]);
    }
    if (q != cudaSuccess) {
      return Error(kLiteRtStatusErrorTimeoutExpired,
                   "Calibration launch did not complete in time");
    }
    if (measured_ticks != nullptr) *measured_ticks = ticks;
    return polls;
  }

 private:
  // The publication that follows a copy: word `index` of `table` becomes
  // `desired` if it is `expected`.
  struct Publication {
    void* table;
    uint32_t index;
    uint64_t expected;
    uint64_t desired;
  };

  // Puts the publication on the stream.
  CUresult LaunchPublication(const CudaDriverCalibApi& api,
                             const Publication& publication) {
    uint64_t table_addr = reinterpret_cast<uint64_t>(publication.table);
    uint32_t index = publication.index;
    uint64_t expected = publication.expected;
    uint64_t desired = publication.desired;
    void* params[4] = {&table_addr, &index, &expected, &desired};
    return CallCudaDriver(api.launch_kernel, publish_func_, 1u, 1u, 1u, 1u, 1u,
                          1u, 0u, reinterpret_cast<CUstream>(h2d_stream_),
                          params, nullptr);
  }

  // Whether the publication kernel does on this device what it is for: on a
  // table of two words, it replaces the word that is the expected one, and
  // only that word, and leaves a word that is not. Called once, before the
  // stream carries anything else; it waits for the stream.
  bool PublishKernelWorks(const CudaDriverCalibApi& api) {
    constexpr uint64_t kBefore = 0x0123456789ab0000ull;
    constexpr uint64_t kAfter = 0x0123456789ab0002ull;
    constexpr uint64_t kOther = 0xfedcba9876540000ull;
    void* table = nullptr;
    if (cudaMalloc(&table, 2 * sizeof(uint64_t)) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    const uint64_t initial[2] = {kBefore, kBefore};
    uint64_t result[2] = {0, 0};
    // Word 1: expected, so replaced. Then word 0: not expected, so kept.
    // All transfers and launches run on h2d_stream_ so the H2D DMA is ordered
    // strictly before both CAS kernels (no legacy stream 0 race).
    const bool ran =
        cudaMemcpyAsync(table, initial, sizeof(initial), cudaMemcpyHostToDevice,
                        h2d_stream_) == cudaSuccess &&
        LaunchPublication(api, Publication{table, 1u, kBefore, kAfter}) ==
            CUDA_SUCCESS &&
        LaunchPublication(api, Publication{table, 0u, kOther, kAfter}) ==
            CUDA_SUCCESS &&
        cudaMemcpyAsync(result, table, sizeof(result), cudaMemcpyDeviceToHost,
                        h2d_stream_) == cudaSuccess &&
        cudaStreamSynchronize(h2d_stream_) == cudaSuccess;
    if (!ran) {
      // Whatever was put on the stream is done before the table goes.
      static_cast<void>(cudaStreamSynchronize(h2d_stream_));
      static_cast<void>(cudaGetLastError());
    }
    static_cast<void>(cudaFree(table));
    return ran && result[0] == kBefore && result[1] == kAfter;
  }

  // Puts on the stream the copy of `bytes` bytes (if any), the publication
  // (if any) and the event that tells when they are done.
  Expected<MoeStreamAsyncCopyHandle> StartCopy(
      void* dst_device, const void* src_host, size_t bytes,
      const Publication* publication) {
    // The event before the copy: if there is none to be had, nothing was put
    // on the stream.
    cudaEvent_t ev = nullptr;
    const cudaError_t ev_err = AcquireEvent(&ev);
    if (ev_err != cudaSuccess) {
      return CudaError("cudaEventCreateWithFlags", ev_err);
    }
    if (bytes != 0) {
      const cudaError_t copy_err = cudaMemcpyAsync(
          dst_device, src_host, bytes, cudaMemcpyHostToDevice, h2d_stream_);
      if (copy_err != cudaSuccess) {
        ReleaseEvent(ev);
        return CudaError("cudaMemcpyAsync H2D", copy_err);
      }
    }
    if (publication != nullptr) {
      // After the copy on the stream of the copy: the word says that the
      // record is there only once it is.
      const CudaDriverCalibApi* api = GetCudaDriverCalibApi();
      if (api == nullptr ||
          LaunchPublication(*api, *publication) != CUDA_SUCCESS) {
        ReleaseEvent(ev);
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "cuLaunchKernel ready table publication failed");
      }
      ready_publishes_.fetch_add(1, std::memory_order_relaxed);
    }
    const cudaError_t rec_err = cudaEventRecord(ev, h2d_stream_);
    if (rec_err != cudaSuccess) {
      static_cast<void>(cudaEventDestroy(ev));
      return CudaError("cudaEventRecord", rec_err);
    }
    const uint64_t token = next_token_++;
    events_[token] = ev;
    copies_started_.fetch_add(1, std::memory_order_relaxed);
    if (events_.size() >
        peak_copies_in_flight_.load(std::memory_order_relaxed)) {
      peak_copies_in_flight_.store(events_.size(), std::memory_order_relaxed);
    }
    return MoeStreamAsyncCopyHandle{token};
  }

  const int device_id_;
  int active_device_ = 0;
  cudaStreamCaptureMode prev_capture_mode_ = cudaStreamCaptureModeGlobal;
  bool capture_mode_set_ = false;
  MoeStreamPushMode push_mode_ = MoeStreamPushMode::kAuto;
  std::atomic<uint64_t> kernel_pushes_{0};
  std::atomic<uint64_t> copy_engine_pushes_{0};
  cudaStream_t h2d_stream_ = nullptr;
  // The module of kTransferStreamPtx and its two kernels; a kernel that
  // could not be had is null.
  CUmodule calib_module_ = nullptr;
  CUfunction calib_func_ = nullptr;
  CUfunction publish_func_ = nullptr;
  // Whether there is a publication kernel: written once, by
  // InitTransferThread(), and read by any thread.
  std::atomic<bool> supports_ready_table_{false};
  std::atomic<bool> kernels_preloaded_{false};
  std::atomic<bool> publish_self_tested_{false};
  void* calib_out_host_ = nullptr;
  void* calib_out_dev_ = nullptr;
  uint64_t next_token_ = 1;
  // The events of the copies in flight, by the token of their handle.
  std::unordered_map<uint64_t, cudaEvent_t> events_;

  // --- Completion events ---------------------------------------------------
  //
  // A copy needs an event to tell when it is complete. Creating and
  // destroying one per copy costs two driver calls on the path of every
  // record; an event can be recorded again once it was found complete, so
  // the events of completed copies are kept and reused. No lock: the events
  // are touched by InitTransferThread(), StartH2D(), StartH2DAndPublish(),
  // PollCopyComplete(), CalibrateHeartbeatPolls() and
  // ShutdownTransferThread() only, which the session calls on its transfer
  // thread.

  // The most events kept for reuse. A group has at most one copy in flight
  // per slot of its window, so more than this are in flight only in a burst;
  // what a burst leaves beyond it is destroyed.
  static constexpr size_t kMaxPooledEvents = 64;

  // An event to record: one that was kept, or a new one.
  cudaError_t AcquireEvent(cudaEvent_t* ev) {
    assert(std::this_thread::get_id() == transfer_thread_id_);
    if (!free_events_.empty()) {
      *ev = free_events_.back();
      free_events_.pop_back();
      events_pooled_.store(free_events_.size(), std::memory_order_relaxed);
      return cudaSuccess;
    }
    const cudaError_t err =
        cudaEventCreateWithFlags(ev, cudaEventDisableTiming);
    if (err == cudaSuccess) {
      events_created_.fetch_add(1, std::memory_order_relaxed);
    }
    return err;
  }

  // Keeps an event that is not pending on the stream (it was found complete,
  // or was never recorded) for the next copy.
  void ReleaseEvent(cudaEvent_t ev) {
    assert(std::this_thread::get_id() == transfer_thread_id_);
    if (free_events_.size() >= kMaxPooledEvents) {
      static_cast<void>(cudaEventDestroy(ev));
      return;
    }
    free_events_.push_back(ev);
    events_pooled_.store(free_events_.size(), std::memory_order_relaxed);
  }

  std::thread::id transfer_thread_id_;
  std::vector<cudaEvent_t> free_events_;
  // DebugStats(): written by the transfer thread, read by any thread.
  std::atomic<uint64_t> events_created_{0};
  std::atomic<uint64_t> events_pooled_{0};
  std::atomic<uint64_t> copies_started_{0};
  std::atomic<uint64_t> copies_completed_{0};
  std::atomic<uint64_t> peak_copies_in_flight_{0};
  std::atomic<uint64_t> ready_publishes_{0};
  std::atomic<uint64_t> max_start_publish_us_{0};
  std::atomic<uint64_t> max_poll_copy_us_{0};
  std::atomic<uint64_t> max_alloc_mapped_us_{0};
};

#endif  // LITERT_NVIDIA_MOE_STREAM_HAS_CUDA

}  // namespace

// --- GroupState & GroupHandle -----------------------------------------------

struct MoeStreamSession::GroupState {
  // Server-thread-only LRU victim pool for one memory tier (host or device).
  // Physical slots [0..K+M-1] hold either a currently-mapped window slot
  // (kMapped), an in-flight load target (kBusy), a recently evicted reusable
  // record (kVictim, kept in intrusive MRU..LRU list), or nothing (kFree).
  struct VictimPool {
    enum class State : uint8_t { kFree, kBusy, kMapped, kVictim };
    struct PhysSlot {
      State state = State::kFree;
      int32_t expert = -1;
      int32_t logical = -1;
      uint64_t gen = 0;
      bool complete = true;
      uint32_t h2d_readers = 0;
      int32_t lru_prev = -1;
      int32_t lru_next = -1;
    };

    VictimPool() = default;
    VictimPool(int32_t k, int32_t m)
        : window(k),
          capacity(k + m),
          phys(static_cast<size_t>(k + m)),
          map(static_cast<size_t>(k), -1) {
      free_list.reserve(static_cast<size_t>(capacity));
      // Push in reverse so initial K allocations land on slots 0..K-1.
      for (int32_t p = capacity - 1; p >= 0; --p) {
        free_list.push_back(p);
      }
    }

    void LruPushFront(int32_t p) {
      phys[p].lru_prev = -1;
      phys[p].lru_next = lru_head;
      if (lru_head >= 0) {
        phys[lru_head].lru_prev = p;
      } else {
        lru_tail = p;
      }
      lru_head = p;
    }

    void LruRemove(int32_t p) {
      const int32_t prev = phys[p].lru_prev;
      const int32_t next = phys[p].lru_next;
      if (prev >= 0) {
        phys[prev].lru_next = next;
      } else {
        lru_head = next;
      }
      if (next >= 0) {
        phys[next].lru_prev = prev;
      } else {
        lru_tail = prev;
      }
      phys[p].lru_prev = -1;
      phys[p].lru_next = -1;
    }

    void AddToFree(int32_t p) {
      phys[p].state = State::kFree;
      phys[p].expert = -1;
      phys[p].logical = -1;
      phys[p].complete = true;
      free_list.push_back(p);
    }

    bool HasMappedExpert(int32_t expert, int32_t exclude_phys = -1) const {
      for (int32_t s = 0; s < window; ++s) {
        const int32_t p = map[s];
        if (p >= 0 && p != exclude_phys && phys[p].expert == expert) {
          return true;
        }
      }
      return false;
    }

    // Moves a detached physical slot into kVictim(expert) at MRU if V1 holds
    // (expert not already mapped or a victim in this tier), else kFree.
    void InsertVictimOrFree(int32_t p, int32_t expert) {
      if (expert >= 0 &&
          victim_by_expert.find(expert) == victim_by_expert.end() &&
          !HasMappedExpert(expert, p)) {
        phys[p].state = State::kVictim;
        phys[p].expert = expert;
        phys[p].logical = -1;
        phys[p].complete = true;
        victim_by_expert.emplace(expert, p);
        LruPushFront(p);
      } else {
        AddToFree(p);
      }
    }

    // Releases logical slot `logical`'s currently mapped physical slot to
    // kVictim (if complete) or kFree (if incomplete / duplicate).
    void ReleaseMapped(int32_t logical) {
      const int32_t p = map[logical];
      if (p < 0) return;
      assert(phys[p].state == State::kMapped && phys[p].logical == logical);
      map[logical] = -1;
      phys[p].logical = -1;
      if (phys[p].complete) {
        InsertVictimOrFree(p, phys[p].expert);
      } else {
        AddToFree(p);
      }
    }

    // Removes `expert` from the victim list and returns its physical index,
    // detached, or -1 on miss.
    int32_t TakeVictim(int32_t expert) {
      auto it = victim_by_expert.find(expert);
      if (it == victim_by_expert.end()) return -1;
      const int32_t p = it->second;
      victim_by_expert.erase(it);
      LruRemove(p);
      return p;
    }

    // Transitions a detached (from TakeVictim or kBusy) slot into kMapped.
    // Evicts any duplicate victim entry for `expert` to kFree to uphold V1.
    void FinishToMapped(int32_t p, int32_t logical, int32_t expert,
                        bool complete) {
      if (auto dup = victim_by_expert.find(expert);
          dup != victim_by_expert.end()) {
        const int32_t old_v = dup->second;
        victim_by_expert.erase(dup);
        LruRemove(old_v);
        if (old_v != p) AddToFree(old_v);
      }
      phys[p].state = State::kMapped;
      phys[p].expert = expert;
      phys[p].logical = logical;
      phys[p].complete = complete;
      map[logical] = p;
    }

    // Allocates a physical slot for a new in-flight load (V2: kFree first,
    // else LRU kVictim preferring h2d_readers == 0 when requested), bumps gen,
    // and marks it kBusy.
    int32_t AllocateBusy(int32_t logical, int32_t expert,
                         bool prefer_no_h2d_readers) {
      int32_t chosen = -1;
      if (!free_list.empty()) {
        if (prefer_no_h2d_readers) {
          for (size_t i = free_list.size(); i-- > 0;) {
            if (phys[free_list[i]].h2d_readers == 0u) {
              chosen = free_list[i];
              free_list[i] = free_list.back();
              free_list.pop_back();
              break;
            }
          }
        }
        if (chosen < 0) {
          chosen = free_list.back();
          free_list.pop_back();
        }
      } else {
        if (prefer_no_h2d_readers) {
          for (int32_t p = lru_tail; p >= 0; p = phys[p].lru_prev) {
            if (phys[p].h2d_readers == 0u) {
              chosen = p;
              break;
            }
          }
        }
        if (chosen < 0) {
          chosen = lru_tail;
        }
        assert(chosen >= 0);
        victim_by_expert.erase(phys[chosen].expert);
        LruRemove(chosen);
      }
      phys[chosen].state = State::kBusy;
      phys[chosen].expert = expert;
      phys[chosen].logical = logical;
      phys[chosen].complete = false;
      ++phys[chosen].gen;
      return chosen;
    }

    // Attempts to claim exact physical slot `p` for a kBusy load (used only
    // for coalesced-doorbell non-ready-table device promotion into `p==slot`).
    bool TakeSpecificForBusy(int32_t p, int32_t logical, int32_t expert) {
      if (p < 0 || p >= capacity) return false;
      if (phys[p].state == State::kFree) {
        auto it = std::find(free_list.begin(), free_list.end(), p);
        assert(it != free_list.end());
        *it = free_list.back();
        free_list.pop_back();
      } else if (phys[p].state == State::kVictim) {
        victim_by_expert.erase(phys[p].expert);
        LruRemove(p);
      } else {
        return false;
      }
      phys[p].state = State::kBusy;
      phys[p].expert = expert;
      phys[p].logical = logical;
      phys[p].complete = false;
      ++phys[p].gen;
      return true;
    }

    int32_t window = 0;
    int32_t capacity = 0;
    std::vector<PhysSlot> phys;
    std::vector<int32_t> map;
    std::vector<int32_t> free_list;
    std::unordered_map<int32_t, int32_t> victim_by_expert;
    int32_t lru_head = -1;
    int32_t lru_tail = -1;
  };

  struct GroupVictimState {
    GroupVictimState(int32_t k, int32_t m_host, int32_t m_dev)
        : host_pool(k, m_host),
          has_dev_pool(m_dev > 0),
          dev_pool(m_dev > 0 ? VictimPool(k, m_dev) : VictimPool()) {}

    VictimPool host_pool;
    const bool has_dev_pool;
    VictimPool dev_pool;
  };

  GroupState(uint32_t id, uint64_t len, int32_t k,
             const ExpertRecordLayout& rec_layout, std::vector<int32_t> init,
             bool has_dev_ring, uint32_t record_bytes, int32_t host_victims,
             int32_t dev_victims, uint64_t h_ring_bytes, uint64_t d_ring_bytes,
             std::shared_ptr<MoeStreamDeviceBackend> be)
      : external_buffer_id(id),
        bank_length(len),
        window(k),
        layout(rec_layout),
        initial_ids(std::move(init)),
        has_device_ring(has_dev_ring),
        h2d_bytes(record_bytes),
        read_bytes(record_bytes),
        host_victim_slots(host_victims),
        device_victim_slots(dev_victims),
        host_ring_bytes(h_ring_bytes),
        device_ring_bytes(d_ring_bytes),
        backend(std::move(be)),
        // Invariant I10: WindowSlotTable is always host-tier-only so reads
        // never wait on device-ring promotions or calibration.
        slot_table(k, /*has_device_tier=*/false),
        slot_generation(
            std::make_unique<std::atomic<uint64_t>[]>(static_cast<size_t>(k))),
        slot_promoting(static_cast<size_t>(k), false),
        scratch_want(static_cast<size_t>(k), -1),
        observed_want(static_cast<size_t>(k), -1),
        slot_tag(static_cast<size_t>(k), 0u),
        slot_tag_exact(static_cast<size_t>(k), true),
        read_tag(static_cast<size_t>(k), 0u),
        read_tag_exact(static_cast<size_t>(k), false),
        victims(host_victims > 0
                    ? std::make_unique<GroupVictimState>(k, host_victims,
                                                         dev_victims)
                    : nullptr) {}

  ~GroupState() {
    source.reset();
    if (device_scales_alloc.raw_alloc != nullptr) {
      backend->FreeDevice(device_scales_alloc);
    }
    if (host_scales_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(host_scales_alloc);
    }
    if (ready_alloc.raw_alloc != nullptr) {
      backend->FreeDevice(ready_alloc);
    }
    if (device_ring_alloc.raw_alloc != nullptr) {
      backend->FreeDevice(device_ring_alloc);
    }
    if (shadow_alloc.raw_alloc != nullptr) {
      backend->FreeDevice(shadow_alloc);
    }
    if (host_ready_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(host_ready_alloc);
    }
    if (host_ring_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(host_ring_alloc);
    }
    if (mailbox_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(mailbox_alloc);
    }
  }

  const uint32_t external_buffer_id;
  const uint64_t bank_length;
  const int32_t window;
  const ExpertRecordLayout layout;
  const std::vector<int32_t> initial_ids;
  const bool has_device_ring;
  // The bytes of one host-to-device copy of a record: all of record_stride,
  // or the aligned payload of the layout (MoeStreamDebugOptions).
  const uint32_t h2d_bytes;
  // The bytes of one read of a record from the source: those of a copy, so
  // that a copy carries what was read and nothing else.
  const uint32_t read_bytes;
  // Actual victim slots allocated for this group (0 = disabled / floor).
  const int32_t host_victim_slots;
  const int32_t device_victim_slots;
  const uint64_t host_ring_bytes;
  const uint64_t device_ring_bytes;

  std::shared_ptr<MoeStreamDeviceBackend> backend;
  std::unique_ptr<ExpertRecordSource> source;

  MoeStreamMappedAllocation mailbox_alloc;
  MoeStreamDeviceAllocation shadow_alloc;
  MoeStreamMappedAllocation host_ring_alloc;
  MoeStreamMappedAllocation host_ready_alloc;
  MoeStreamDeviceAllocation device_ring_alloc;
  MoeStreamDeviceAllocation ready_alloc;
  MoeStreamDeviceAllocation device_scales_alloc;
  MoeStreamMappedAllocation host_scales_alloc;

  LiteRtNvidiaMoeStreamMailbox* mailbox_host = nullptr;
  LiteRtNvidiaMoeStreamMailbox* mailbox_dev = nullptr;
  LiteRtNvidiaMoeStreamShadow* shadow_dev = nullptr;
  uint8_t* host_ring_host = nullptr;
  const uint8_t* host_ring_dev = nullptr;
  uint64_t* host_ready_host = nullptr;
  const uint64_t* host_ready_dev = nullptr;
  uint8_t* device_ring_dev = nullptr;
  // The device ready table of the group (moe_stream_mailbox.h), or null if
  // it has none. Set before the group is handed to the server thread.
  uint64_t* ready_dev = nullptr;
  // Format-2 resident scale table (device-visible, null/0 for format 1).
  const uint8_t* resident_scales_dev = nullptr;
  uint32_t scale_entry_bytes = 0;
  uint64_t device_scales_bytes = 0;
  uint64_t host_scales_bytes = 0;

  // Server-thread-only state (never touched by other threads after hand-off).
  WindowSlotTable slot_table;
  // The generation of each slot: the server thread adds one when it starts
  // to load another record into the slot, which makes every promotion of the
  // slot that was queued or started before then stale. Written by the server
  // thread only. The transfer thread reads it, to drop a queued promotion
  // that is stale already instead of copying bytes that nobody will use.
  const std::unique_ptr<std::atomic<uint64_t>[]> slot_generation;
  std::vector<bool> slot_promoting;
  std::vector<int32_t> scratch_want;
  uint32_t last_request_seq = 0;

  // --- The requests that the device ready table is published for ----------
  //
  // A word of the table names a request: the doorbell that announced what
  // the slot wants, and the wanted id. The server thread learns the request
  // of a slot when it sees the wanted id change, and a copy is published in
  // the table for the request that its record was read for. Only for a
  // request that the server knows exactly: one that it does not is not
  // published in the table at all (the mailbox still tells the device), and
  // one that it has wrong finds another word than it expects and changes
  // nothing. So what these hold decides only whether the table is used,
  // never whether what it says is right.
  //
  // What the server last saw each slot want.
  std::vector<int32_t> observed_want;
  // The doorbell at which it saw that, and whether that doorbell is known to
  // be the one that announced it: it was the only doorbell since the look
  // before. The window that a group is attached with is request 0.
  std::vector<uint32_t> slot_tag;
  std::vector<bool> slot_tag_exact;
  // slot_tag and slot_tag_exact of a slot as they were when the read of the
  // record that is in the slot (or on its way there) was started.
  std::vector<uint32_t> read_tag;
  std::vector<bool> read_tag_exact;

  // The server saw, at doorbell `req`, that `slot` wants scratch_want[slot].
  // `exact`: `req` was the only doorbell since the server looked before.
  void ObserveWant(int slot, uint32_t req, bool exact) {
    if (scratch_want[slot] == observed_want[slot]) return;
    observed_want[slot] = scratch_want[slot];
    slot_tag[slot] = req;
    slot_tag_exact[slot] = exact;
  }

  // Server-thread-only LRU victim pool state (null when host_victim_slots==0).
  std::unique_ptr<GroupVictimState> victims;

  // Atomic mirrors of WindowSlotTable counters for thread-safe SnapshotMetrics.
  std::atomic<uint64_t> table_hits{0};
  std::atomic<uint64_t> table_misses{0};
  std::atomic<uint64_t> table_reselect_hits{0};
  std::atomic<bool> ingested{false};
};

uint32_t MoeStreamSession::GroupHandle::external_buffer_id() const {
  return state_ ? state_->external_buffer_id : 0u;
}
int32_t MoeStreamSession::GroupHandle::window() const {
  return state_ ? state_->window : 0;
}
uint32_t MoeStreamSession::GroupHandle::record_stride() const {
  return state_ ? state_->layout.record_stride : 0u;
}
uint32_t MoeStreamSession::GroupHandle::record_alignment() const {
  return state_ ? state_->layout.record_alignment : 0u;
}
bool MoeStreamSession::GroupHandle::has_device_ring() const {
  return state_ != nullptr && state_->has_device_ring;
}
uint32_t MoeStreamSession::GroupHandle::h2d_bytes_per_copy() const {
  return state_ ? state_->h2d_bytes : 0u;
}
uint32_t MoeStreamSession::GroupHandle::read_bytes_per_record() const {
  return state_ ? state_->read_bytes : 0u;
}
uint32_t MoeStreamSession::GroupHandle::active_payload_bytes() const {
  return state_ ? state_->layout.active_payload_bytes() : 0u;
}
LiteRtNvidiaMoeStreamMailbox* MoeStreamSession::GroupHandle::host_mailbox()
    const {
  return state_ ? state_->mailbox_host : nullptr;
}
const uint8_t* MoeStreamSession::GroupHandle::host_ring() const {
  return state_ ? state_->host_ring_host : nullptr;
}
LiteRtNvidiaMoeStreamMailbox* MoeStreamSession::GroupHandle::device_mailbox()
    const {
  return state_ ? state_->mailbox_dev : nullptr;
}
LiteRtNvidiaMoeStreamShadow* MoeStreamSession::GroupHandle::device_shadow()
    const {
  return state_ ? state_->shadow_dev : nullptr;
}
const uint8_t* MoeStreamSession::GroupHandle::device_host_ring() const {
  return state_ ? state_->host_ring_dev : nullptr;
}
const uint8_t* MoeStreamSession::GroupHandle::device_ring() const {
  return state_ ? state_->device_ring_dev : nullptr;
}
uint64_t* MoeStreamSession::GroupHandle::device_ready() const {
  return state_ ? state_->ready_dev : nullptr;
}
const uint64_t* MoeStreamSession::GroupHandle::host_ready() const {
  return state_ ? state_->host_ready_host : nullptr;
}
const uint64_t* MoeStreamSession::GroupHandle::device_host_ready() const {
  return state_ ? state_->host_ready_dev : nullptr;
}
int32_t MoeStreamSession::GroupHandle::host_victim_slots() const {
  return state_ ? state_->host_victim_slots : 0;
}
int32_t MoeStreamSession::GroupHandle::device_victim_slots() const {
  return state_ ? state_->device_victim_slots : 0;
}
const uint8_t* MoeStreamSession::GroupHandle::resident_scales() const {
  return state_ ? state_->resident_scales_dev : nullptr;
}
uint32_t MoeStreamSession::GroupHandle::scale_entry_bytes() const {
  return state_ ? state_->scale_entry_bytes : 0u;
}

// --- Dynamic pool group state & handle (§7) ---------------------------------

struct MoeStreamSession::PoolGroupState {
  PoolGroupState(const PoolGroupSpec& s, const PoolRecordFormat& f,
                 int32_t slots, std::shared_ptr<MoeStreamDeviceBackend> be)
      : spec(s),
        format(f),
        pool_slots(slots),
        backend(std::move(be)),
        slot_owner(static_cast<size_t>(slots), -1),
        slot_age(static_cast<size_t>(slots), 0u),
        host_pool_slot(static_cast<size_t>(s.experts), -1),
        protected_mask(static_cast<size_t>(s.experts), 0u) {}

  ~PoolGroupState() {
    source.reset();
    if (pool_records_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(pool_records_alloc);
    }
    if (pool_slot_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(pool_slot_alloc);
    }
    if (mailbox_alloc.raw_alloc != nullptr) {
      backend->FreeMapped(mailbox_alloc);
    }
  }

  const PoolGroupSpec spec;
  const PoolRecordFormat format;
  const int32_t pool_slots;

  std::shared_ptr<MoeStreamDeviceBackend> backend;
  std::unique_ptr<ExpertRecordSource> source;

  MoeStreamMappedAllocation mailbox_alloc;
  MoeStreamMappedAllocation pool_slot_alloc;
  MoeStreamMappedAllocation pool_records_alloc;

  LiteRtNvidiaMoePoolMailbox* mailbox_host = nullptr;
  LiteRtNvidiaMoePoolMailbox* mailbox_dev = nullptr;
  int32_t* pool_slot_host = nullptr;
  const int32_t* pool_slot_dev = nullptr;
  uint8_t* pool_records_host = nullptr;
  const uint8_t* pool_records_dev = nullptr;

  // Server-thread-only state (never touched by other threads after hand-off).
  std::vector<int32_t> slot_owner;
  std::vector<uint64_t> slot_age;
  std::vector<int32_t> host_pool_slot;
  std::vector<uint8_t> protected_mask;
  uint64_t lru_clock = 0;
  uint32_t last_request_seq = 0;
  bool serving_doorbell = false;
  uint32_t active_request_seq = 0;
  uint32_t pending_reads = 0;

  // Atomic mirrors for thread-safe SnapshotMetrics.
  std::atomic<uint64_t> pool_hits{0};
  std::atomic<uint64_t> pool_misses{0};
  std::atomic<bool> ingested{false};
};

uint32_t MoeStreamSession::PoolGroupHandle::external_buffer_id() const {
  return state_ ? state_->spec.external_buffer_id : 0u;
}
int32_t MoeStreamSession::PoolGroupHandle::experts() const {
  return state_ ? state_->spec.experts : 0;
}
int32_t MoeStreamSession::PoolGroupHandle::pool_slots() const {
  return state_ ? state_->pool_slots : 0;
}
uint32_t MoeStreamSession::PoolGroupHandle::record_stride() const {
  return state_ ? state_->spec.record_stride : 0u;
}
uint64_t MoeStreamSession::PoolGroupHandle::pool_slot_stride() const {
  return state_ ? state_->format.pool_slot_stride : 0u;
}
int32_t MoeStreamSession::PoolGroupHandle::compact_scales() const {
  return state_ ? 1 : 0;
}
int32_t MoeStreamSession::PoolGroupHandle::weight_bits() const {
  return state_ ? state_->format.weight_bits : 0;
}
int32_t MoeStreamSession::PoolGroupHandle::centered() const {
  return state_ ? state_->format.centered : 0;
}
uint64_t MoeStreamSession::PoolGroupHandle::piece_offset(int piece) const {
  if (!state_ || piece < 0 || piece >= 9) return 0u;
  return state_->format.piece_offsets[static_cast<size_t>(piece)];
}
LiteRtNvidiaMoePoolMailbox* MoeStreamSession::PoolGroupHandle::host_mailbox()
    const {
  return state_ ? state_->mailbox_host : nullptr;
}
const int32_t* MoeStreamSession::PoolGroupHandle::host_pool_slot() const {
  return state_ ? state_->pool_slot_host : nullptr;
}
const uint8_t* MoeStreamSession::PoolGroupHandle::host_pool_records() const {
  return state_ ? state_->pool_records_host : nullptr;
}
LiteRtNvidiaMoePoolMailbox* MoeStreamSession::PoolGroupHandle::device_mailbox()
    const {
  return state_ ? state_->mailbox_dev : nullptr;
}
const int32_t* MoeStreamSession::PoolGroupHandle::device_pool_slot() const {
  return state_ ? state_->pool_slot_dev : nullptr;
}
const uint8_t* MoeStreamSession::PoolGroupHandle::device_pool_records() const {
  return state_ ? state_->pool_records_dev : nullptr;
}

// --- Factory functions ------------------------------------------------------

std::unique_ptr<MoeStreamDeviceBackend> CreateHostMoeStreamDeviceBackend(
    bool supports_device_tier) {
  return std::make_unique<HostMoeStreamDeviceBackend>(supports_device_tier);
}

std::unique_ptr<MoeStreamDeviceBackend> CreateCudaMoeStreamDeviceBackend(
    int device_id) {
#ifdef LITERT_NVIDIA_MOE_STREAM_HAS_CUDA
  if (device_id < 0) {
    int current = 0;
    if (cudaGetDevice(&current) == cudaSuccess) {
      device_id = current;
    } else {
      static_cast<void>(cudaGetLastError());
    }
  }
  return std::make_unique<CudaMoeStreamDeviceBackend>(device_id);
#else
  (void)device_id;
  return nullptr;
#endif
}

Expected<MoeStreamPushMode> ParseMoeStreamPushMode(const char* value) {
  if (value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0) {
    return MoeStreamPushMode::kAuto;
  }
  if (std::strcmp(value, "kernel") == 0 || std::strcmp(value, "1") == 0) {
    return MoeStreamPushMode::kKernel;
  }
  if (std::strcmp(value, "copy") == 0 || std::strcmp(value, "0") == 0) {
    return MoeStreamPushMode::kCopyEngine;
  }
  return Error(kLiteRtStatusErrorInvalidArgument,
               std::string(kMoeStreamEnvPush) +
                   " must be auto, kernel, 1, copy or 0, got: " + value);
}

const char* MoeStreamPushModeName(MoeStreamPushMode mode) {
  switch (mode) {
    case MoeStreamPushMode::kKernel:
      return "kernel";
    case MoeStreamPushMode::kCopyEngine:
      return "copy";
    case MoeStreamPushMode::kAuto:
      return "auto";
  }
  return "?";
}

// --- MoeStreamSession -------------------------------------------------------

Expected<std::shared_ptr<MoeStreamSession>> MoeStreamSession::Create(
    const MoeStreamSessionConfig& config, SourceFactory source_factory,
    std::unique_ptr<MoeStreamDeviceBackend> backend,
    CacheSourceFactory cache_source_factory) {
  if (!source_factory && !cache_source_factory) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession requires a source factory");
  }
  if (!backend) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession requires a device backend");
  }
  if (config.device_cache_bytes < -1 || config.host_staging_bytes < -1) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession memory budget must be >= 0 or -1 (unset)");
  }
  if (config.io_threads < 0 || config.io_threads > 64) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession io_threads must be in [0, 64]");
  }
  if (config.watchdog_timeout_ms <= 0 || config.heartbeat_period_us <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession watchdog_timeout_ms and "
                 "heartbeat_period_us must be positive");
  }
  if (config.host_victim_slots < 0 || config.device_victim_slots < 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession victim slot counts must be >= 0");
  }
  const int64_t granule = config.cache_ring_granule_bytes;
  if (granule < kMoeStreamMinCacheRingGranuleBytes ||
      granule > kMoeStreamMaxCacheRingGranuleBytes ||
      (granule & (granule - 1)) != 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession cache_ring_granule_bytes must be a power "
                 "of two in [4096, 2097152]");
  }
  if (config.cache_ring_bytes < 0 ||
      (config.cache_ring_bytes > 0 && config.cache_ring_bytes < granule)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession cache_ring_bytes must be 0 (default) or "
                 "at least one granule");
  }
  if (config.cache_host_chunk_bytes < 1) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession cache_host_chunk_bytes must be positive");
  }
  if (config.cache_host_grow_duty_pct < 1 ||
      config.cache_host_grow_duty_pct > 100) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession cache_host_grow_duty_pct must be in "
                 "[1, 100]");
  }
  if (config.cache_host_grow_idle_us < 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession cache_host_grow_idle_us must be >= 0");
  }
  if (config.cache_host_grow_retry_ms < 1) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession cache_host_grow_retry_ms must be positive");
  }

  std::shared_ptr<MoeStreamDeviceBackend> shared_backend(std::move(backend));
  // The environment is read here, once for the session.
  MoeStreamDebugOptions debug = EffectiveDebugOptions(config.debug);
  auto server_spin_us = EffectiveServerSpinUs(config.debug.server_spin_us);
  if (!server_spin_us) {
    return server_spin_us.Error();
  }
  debug.server_spin_us = *server_spin_us;
  // A CUDA backend reads the push mover when its transfer thread starts. Fail
  // here, for every backend, on a value that selects none.
  if (auto push = ParseMoeStreamPushMode(std::getenv(kMoeStreamEnvPush));
      !push) {
    return push.Error();
  }
  if (NvtxRangesOn(debug)) {
    ScopedNvtxRange::Initialize();
  }
  std::string trace_output_path;
  if (!debug.trace_path.empty()) {
    trace_output_path = MoeStreamNextTraceOutputPath(debug.trace_path);
  }
  std::shared_ptr<MoeStreamSession> session(new MoeStreamSession(
      config, debug, std::move(trace_output_path), std::move(source_factory),
      std::move(shared_backend)));
  session->cache_source_factory_ = std::move(cache_source_factory);
  auto started = session->StartThreads();
  if (!started) {
    session->Stop();
    return started.Error();
  }
  return session;
}

MoeStreamSession::MoeStreamSession(
    const MoeStreamSessionConfig& config, const MoeStreamDebugOptions& debug,
    std::string trace_output_path, SourceFactory source_factory,
    std::shared_ptr<MoeStreamDeviceBackend> backend)
    : start_time_(steady_clock::now()),
      config_(config),
      debug_(debug),
      trace_output_path_(std::move(trace_output_path)),
      // The start of the trace, and the origin of its times.
      trace_(trace_output_path_.empty()
                 ? nullptr
                 : std::make_unique<MoeStreamTraceRecorder>()),
      source_factory_(std::move(source_factory)),
      backend_(std::move(backend)),
      watchdog_timeout_ms_(config.watchdog_timeout_ms),
      heartbeat_period_us_(config.heartbeat_period_us),
      wait_timeout_ticks_(ComputeWaitTimeoutTicks(config.watchdog_timeout_ms,
                                                  config.heartbeat_period_us)),
      stale_poll_limit_(kDefaultStalePollLimit) {}

MoeStreamSession::~MoeStreamSession() { Stop(); }

Expected<void> MoeStreamSession::StartThreads() {
  io_executor_ =
      std::make_unique<IoExecutor>(ResolveIoThreads(config_.io_threads));
  transfer_thread_ = std::thread([this] { TransferLoop(); });
  {
    std::unique_lock<std::mutex> lock(transfer_mutex_);
    transfer_init_cv_.wait(lock, [this] { return transfer_init_done_; });
    if (transfer_init_status_ != kLiteRtStatusOk) {
      return Error(transfer_init_status_, transfer_init_error_);
    }
  }
  server_thread_ = std::thread([this] { ServerLoop(); });
  {
    std::unique_lock<std::mutex> lock(server_id_mutex_);
    server_id_cv_.wait(lock, [this] { return server_started_; });
  }
  return {};
}

Expected<MoeStreamSession::GroupHandle> MoeStreamSession::AttachGroup(
    const GroupSpec& spec) {
  if (spec.window < 1 || spec.window > LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession: window size must be in [1, 256]");
  }
  std::string layout_err;
  if (ValidateExpertRecordLayout(spec.layout, spec.bank_length, &layout_err) !=
      kLiteRtStatusOk) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession: " + layout_err);
  }
  if (spec.bank_length != spec.layout.bank_bytes()) {
    return Error(
        kLiteRtStatusErrorInvalidArgument,
        "MoeStreamSession: bank_length must equal layout.bank_bytes()");
  }
  if (static_cast<uint32_t>(spec.window) >= spec.layout.num_experts) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession: window size must be below num_experts");
  }

  std::vector<int32_t> initial_ids = spec.initial_ids;
  if (initial_ids.empty()) {
    initial_ids.resize(static_cast<size_t>(spec.window));
    for (int32_t k = 0; k < spec.window; ++k) initial_ids[k] = k;
  } else {
    if (initial_ids.size() != static_cast<size_t>(spec.window)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "MoeStreamSession: initial_ids length must match window");
    }
    std::vector<int32_t> sorted = initial_ids;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i) {
      if (sorted[i] < 0 ||
          static_cast<uint32_t>(sorted[i]) >= spec.layout.num_experts) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MoeStreamSession: initial_ids entry out of range");
      }
      if (i > 0 && sorted[i] == sorted[i - 1]) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MoeStreamSession: initial_ids must be distinct");
      }
    }
  }

  // Compute ring size with overflow check.
  const uint64_t ring_bytes_u64 =
      uint64_t{static_cast<uint32_t>(spec.window)} * spec.layout.record_stride;
  const uint64_t align_u64 = spec.layout.record_alignment;
  if (ring_bytes_u64 == 0 ||
      ring_bytes_u64 > std::numeric_limits<size_t>::max() - align_u64) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession: ring size overflows address space");
  }
  const size_t ring_bytes = static_cast<size_t>(ring_bytes_u64);
  const size_t alignment = static_cast<size_t>(align_u64);

  std::shared_ptr<GroupState> group;
  bool trigger_calibration = false;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    if (stop_called_.load(std::memory_order_acquire)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "MoeStreamSession is stopped");
    }
    if (!source_factory_ || cache_groups_by_id_.count(spec.external_buffer_id)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "No windowed source or bank already attached as cache");
    }
    if (pool_groups_by_id_.count(spec.external_buffer_id) != 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "MoeStreamSession: external_buffer_id already attached as "
                   "pool group: " +
                       std::to_string(spec.external_buffer_id));
    }
    if (auto it = groups_by_id_.find(spec.external_buffer_id);
        it != groups_by_id_.end()) {
      const GroupState& existing = *it->second;
      if (existing.window != spec.window ||
          existing.bank_length != spec.bank_length ||
          !LayoutsEqual(existing.layout, spec.layout) ||
          existing.initial_ids != initial_ids) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MoeStreamSession: conflicting group spec for "
                     "external_buffer_id " +
                         std::to_string(spec.external_buffer_id));
      }
      return GroupHandle(it->second);
    }

    // Check host staging budget for the active window before allocating.
    if (config_.host_staging_bytes >= 0) {
      const uint64_t raw_limit =
          static_cast<uint64_t>(config_.host_staging_bytes);
      const uint64_t limit = raw_limit > reserved_cache_host_bytes_
                                 ? raw_limit - reserved_cache_host_bytes_
                                 : 0u;
      if (ring_bytes_u64 > limit ||
          allocated_host_ring_bytes_ > limit - ring_bytes_u64) {
        return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                     "MoeStreamSession: host_staging_bytes budget exceeded");
      }
    }

    // Open and validate the expert record source (fails on truncated bank).
    auto source_or = source_factory_(spec.external_buffer_id, spec.layout,
                                     spec.bank_length, io_executor_.get());
    if (!source_or) return source_or.Error();
    if (!*source_or) {
      return Error(kLiteRtStatusErrorFileIO,
                   "MoeStreamSession: source factory returned null");
    }

    // Compute host victim slots: clamped to min(E - K, 4096) and shrunk so
    // (K + M_host) * record_stride fits host_staging_bytes without failing.
    const int32_t max_victims = static_cast<int32_t>(std::min<uint64_t>(
        spec.layout.num_experts - static_cast<uint32_t>(spec.window), 4096u));
    const auto cap_victims_for_size_t = [&](int32_t m) -> int32_t {
      const uint64_t max_bytes =
          std::numeric_limits<size_t>::max() - align_u64;
      const uint64_t max_slots = max_bytes / spec.layout.record_stride;
      if (max_slots <= static_cast<uint64_t>(spec.window)) return 0;
      return static_cast<int32_t>(std::min<uint64_t>(
          static_cast<uint64_t>(m),
          max_slots - static_cast<uint64_t>(spec.window)));
    };
    int32_t host_victims =
        std::min<int32_t>(config_.host_victim_slots, max_victims);
    if (host_victims > 0 && config_.host_staging_bytes >= 0) {
      const uint64_t raw_limit =
          static_cast<uint64_t>(config_.host_staging_bytes);
      const uint64_t limit = raw_limit > reserved_cache_host_bytes_
                                 ? raw_limit - reserved_cache_host_bytes_
                                 : 0u;
      const uint64_t remaining =
          limit - allocated_host_ring_bytes_ - ring_bytes_u64;
      host_victims = static_cast<int32_t>(std::min<uint64_t>(
          static_cast<uint64_t>(host_victims),
          remaining / spec.layout.record_stride));
    }
    host_victims = cap_victims_for_size_t(host_victims);

    // Decide whether this group gets a device ring (for the base window K).
    bool want_device_ring =
        backend_->SupportsDeviceTier() && !config_.host_ring_only;
    if (want_device_ring && config_.device_cache_bytes == 0) {
      want_device_ring = false;
    } else if (want_device_ring && config_.device_cache_bytes > 0) {
      const uint64_t limit = static_cast<uint64_t>(config_.device_cache_bytes);
      if (ring_bytes_u64 > limit ||
          allocated_device_ring_bytes_ > limit - ring_bytes_u64) {
        want_device_ring = false;
      }
    }

    auto mailbox_or =
        backend_->AllocateMapped(sizeof(LiteRtNvidiaMoeStreamMailbox), 4096);
    if (!mailbox_or) return mailbox_or.Error();

    auto shadow_or =
        backend_->AllocateDevice(sizeof(LiteRtNvidiaMoeStreamShadow), 64);
    if (!shadow_or) {
      backend_->FreeMapped(*mailbox_or);
      return shadow_or.Error();
    }

    uint64_t host_ring_bytes_u64 =
        uint64_t{static_cast<uint32_t>(spec.window + host_victims)} *
        spec.layout.record_stride;
    auto host_ring_or = backend_->AllocateMapped(
        static_cast<size_t>(host_ring_bytes_u64), alignment);
    if (!host_ring_or && host_victims > 0) {
      // Victim slots must never cause an attach failure: fall back to floor.
      host_victims = 0;
      host_ring_bytes_u64 = ring_bytes_u64;
      host_ring_or = backend_->AllocateMapped(ring_bytes, alignment);
    }
    if (!host_ring_or) {
      backend_->FreeDevice(*shadow_or);
      backend_->FreeMapped(*mailbox_or);
      return host_ring_or.Error();
    }

    MoeStreamMappedAllocation host_ready_alloc{};
    if (host_victims > 0) {
      auto hr_or = backend_->AllocateMapped(
          LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS * sizeof(uint64_t), 64);
      if (!hr_or) {
        backend_->FreeMapped(*host_ring_or);
        backend_->FreeDevice(*shadow_or);
        backend_->FreeMapped(*mailbox_or);
        return hr_or.Error();
      }
      host_ready_alloc = *hr_or;
    }

    const int32_t* seed_ids =
        config_.prefetch_initial_window ? initial_ids.data() : nullptr;

    // Allocate the device ready table before sizing the device ring so we know
    // whether M_dev > 0 is allowed (device victims require the ready table).
    MoeStreamDeviceAllocation ready_alloc{};
    if (want_device_ring && debug_.vram_ready_table &&
        backend_->SupportsReadyTable() &&
        spec.layout.num_experts <= 0xffffu) {
      auto ready_or = backend_->AllocateDevice(
          LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS * sizeof(uint64_t), 64);
      if (ready_or) {
        std::vector<uint64_t> image(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS);
        for (size_t s = 0; s < image.size(); ++s) {
          const int32_t seed =
              seed_ids != nullptr && s < static_cast<size_t>(spec.window)
                  ? seed_ids[s]
                  : -1;
          image[s] = MoeStreamReadyPack(0u, seed, 0u);
        }
        if (backend_->UploadInitial(ready_or->device_ptr, image.data(),
                                    image.size() * sizeof(uint64_t))) {
          ready_alloc = *ready_or;
        } else {
          backend_->FreeDevice(*ready_or);
        }
      }
    }

    int32_t dev_victims = 0;
    if (want_device_ring && ready_alloc.raw_alloc != nullptr &&
        config_.device_victim_slots > 0) {
      dev_victims =
          std::min<int32_t>(config_.device_victim_slots, max_victims);
      if (dev_victims > host_victims) {
        std::fprintf(stderr,
                     "MoeStreamSession: clamping device_victim_slots (%d) to "
                     "host_victim_slots (%d) for group %u\n",
                     dev_victims, host_victims,
                     static_cast<unsigned>(spec.external_buffer_id));
        dev_victims = host_victims;
      }
      if (dev_victims > 0 && config_.device_cache_bytes > 0) {
        const uint64_t limit =
            static_cast<uint64_t>(config_.device_cache_bytes);
        const uint64_t remaining =
            limit - allocated_device_ring_bytes_ - ring_bytes_u64;
        dev_victims = static_cast<int32_t>(std::min<uint64_t>(
            static_cast<uint64_t>(dev_victims),
            remaining / spec.layout.record_stride));
      }
      dev_victims = cap_victims_for_size_t(dev_victims);
    }

    MoeStreamDeviceAllocation device_ring_alloc{};
    bool has_device_ring = false;
    uint64_t device_ring_bytes_u64 = 0;
    if (want_device_ring) {
      const uint64_t try_bytes =
          uint64_t{static_cast<uint32_t>(spec.window + dev_victims)} *
          spec.layout.record_stride;
      auto dev_ring_or =
          backend_->AllocateDevice(static_cast<size_t>(try_bytes), alignment);
      if (!dev_ring_or && dev_victims > 0) {
        dev_victims = 0;
        dev_ring_or = backend_->AllocateDevice(ring_bytes, alignment);
      }
      if (dev_ring_or) {
        device_ring_alloc = *dev_ring_or;
        has_device_ring = true;
        device_ring_bytes_u64 =
            uint64_t{static_cast<uint32_t>(spec.window + dev_victims)} *
            spec.layout.record_stride;
      } else if (ready_alloc.raw_alloc != nullptr) {
        backend_->FreeDevice(ready_alloc);
        ready_alloc = {};
      }
    }

    group = std::make_shared<GroupState>(
        spec.external_buffer_id, spec.bank_length, spec.window, spec.layout,
        initial_ids, has_device_ring,
        debug_.h2d_payload_only ? spec.layout.aligned_payload_bytes()
                                : spec.layout.record_stride,
        host_victims, dev_victims, host_ring_bytes_u64, device_ring_bytes_u64,
        backend_);
    group->source = std::move(*source_or);
    group->mailbox_alloc = *mailbox_or;
    group->shadow_alloc = *shadow_or;
    group->host_ring_alloc = *host_ring_or;
    group->host_ready_alloc = host_ready_alloc;
    group->device_ring_alloc = device_ring_alloc;
    group->ready_alloc = ready_alloc;
    group->mailbox_host =
        static_cast<LiteRtNvidiaMoeStreamMailbox*>(mailbox_or->host_ptr);
    group->mailbox_dev =
        static_cast<LiteRtNvidiaMoeStreamMailbox*>(mailbox_or->device_ptr);
    group->shadow_dev =
        static_cast<LiteRtNvidiaMoeStreamShadow*>(shadow_or->device_ptr);
    group->host_ring_host = static_cast<uint8_t*>(host_ring_or->host_ptr);
    group->host_ring_dev = static_cast<const uint8_t*>(host_ring_or->device_ptr);
    // Register the pinned host ring with polling sources (e.g. io_uring
    // IORING_REGISTER_BUFFERS); ~GroupState resets `source` before freeing it.
    group->source->HintDestinationRange(
        group->host_ring_host, static_cast<size_t>(group->host_ring_bytes));
    group->host_ready_host =
        static_cast<uint64_t*>(host_ready_alloc.host_ptr);
    group->host_ready_dev =
        static_cast<const uint64_t*>(host_ready_alloc.device_ptr);
    group->device_ring_dev =
        has_device_ring ? static_cast<uint8_t*>(device_ring_alloc.device_ptr)
                        : nullptr;
    group->ready_dev = static_cast<uint64_t*>(ready_alloc.device_ptr);

    // Initialize mailbox & shadow to match (§6.4): when prefetching initial
    // window, seed want_id[] so the first step of a fresh session bypasses.
    const int32_t* group_seed_ids =
        config_.prefetch_initial_window ? group->initial_ids.data() : nullptr;
    MoeStreamInitMailbox(
        group->mailbox_host, static_cast<uint32_t>(spec.window),
        spec.layout.record_stride,
        wait_timeout_ticks_.load(std::memory_order_acquire),
        stale_poll_limit_.load(std::memory_order_acquire), group_seed_ids);

    LiteRtNvidiaMoeStreamShadow host_shadow{};
    MoeStreamInitShadow(&host_shadow, static_cast<uint32_t>(spec.window),
                        group_seed_ids, /*initial_request_seq=*/0u);
    auto upload_status = backend_->UploadInitial(
        group->shadow_dev, &host_shadow, sizeof(host_shadow));
    if (!upload_status) {
      return upload_status.Error();
    }

    // Format 2: read, validate, and place region 0 (the resident scale table)
    // before handing the group to the server thread. Any failure (I/O, short
    // bank, non-finite scale) fails AttachGroup here and ~GroupState frees
    // every allocation made above.
    if (spec.layout.resident_scales()) {
      const uint64_t table_bytes = spec.layout.scale_table_bytes();
      const uint64_t region_bytes = spec.layout.weights_base_offset();
      if (table_bytes == 0 || region_bytes < table_bytes ||
          region_bytes > std::numeric_limits<size_t>::max() - 4096u) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MoeStreamSession: invalid resident scale table size");
      }
      const uint64_t dev_alloc_u64 = (table_bytes + 63u) & ~uint64_t{63u};
      if (dev_alloc_u64 < table_bytes || dev_alloc_u64 > region_bytes) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MoeStreamSession: resident scale table size overflow");
      }
      constexpr uint64_t kScaleChunkBytes = uint64_t{1} << 20;  // 1 MiB
      if (has_device_ring) {
        auto dev_scales_or =
            backend_->AllocateDevice(static_cast<size_t>(dev_alloc_u64), 64);
        if (!dev_scales_or) return dev_scales_or.Error();
        group->device_scales_alloc = *dev_scales_or;
        group->resident_scales_dev =
            static_cast<const uint8_t*>(dev_scales_or->device_ptr);
        group->scale_entry_bytes = spec.layout.scale_entry_bytes();
        group->device_scales_bytes = dev_alloc_u64;

        // 4 KiB-aligned bounce buffer for sequential chunked reads (<= 1 MiB).
        const size_t bounce_bytes = static_cast<size_t>(
            std::min<uint64_t>(kScaleChunkBytes, region_bytes));
        std::unique_ptr<uint8_t[]> bounce_raw(
            new uint8_t[bounce_bytes + 4096u]);
        uint8_t* bounce =
            static_cast<uint8_t*>(AlignUpPtr(bounce_raw.get(), 4096u));
        auto* dev_dst = static_cast<uint8_t*>(dev_scales_or->device_ptr);
        for (uint64_t off = 0; off < region_bytes;) {
          const uint64_t chunk =
              std::min<uint64_t>(kScaleChunkBytes, region_bytes - off);
          const LiteRtStatus st = group->source->ReadScaleTable(
              off, bounce, static_cast<size_t>(chunk));
          if (st != kLiteRtStatusOk) {
            return Error(st,
                         "MoeStreamSession: failed to read resident scale "
                         "table for external_buffer_id=" +
                             std::to_string(spec.external_buffer_id));
          }
          if (off < dev_alloc_u64) {
            const size_t upload_bytes = static_cast<size_t>(
                std::min<uint64_t>(chunk, dev_alloc_u64 - off));
            auto up =
                backend_->UploadInitial(dev_dst + off, bounce, upload_bytes);
            if (!up) return up.Error();
          }
          off += chunk;
        }
      } else {
        auto host_scales_or =
            backend_->AllocateMapped(static_cast<size_t>(region_bytes), 4096);
        if (!host_scales_or) return host_scales_or.Error();
        group->host_scales_alloc = *host_scales_or;
        group->resident_scales_dev =
            static_cast<const uint8_t*>(host_scales_or->device_ptr);
        group->scale_entry_bytes = spec.layout.scale_entry_bytes();
        group->host_scales_bytes = region_bytes;

        auto* host_dst = static_cast<uint8_t*>(host_scales_or->host_ptr);
        for (uint64_t off = 0; off < region_bytes;) {
          const uint64_t chunk =
              std::min<uint64_t>(kScaleChunkBytes, region_bytes - off);
          const LiteRtStatus st = group->source->ReadScaleTable(
              off, host_dst + off, static_cast<size_t>(chunk));
          if (st != kLiteRtStatusOk) {
            return Error(st,
                         "MoeStreamSession: failed to read resident scale "
                         "table for external_buffer_id=" +
                             std::to_string(spec.external_buffer_id));
          }
          off += chunk;
        }
      }
    }

    groups_by_id_.emplace(spec.external_buffer_id, group);
    allocated_host_ring_bytes_ += group->host_ring_bytes;
    if (has_device_ring) {
      allocated_device_ring_bytes_ += group->device_ring_bytes;
    }
    allocated_device_scale_bytes_ += group->device_scales_bytes;
    allocated_host_scale_bytes_ += group->host_scales_bytes;
    trigger_calibration = config_.enable_calibration;
  }

  // Hand group to the server thread and wait until ingested (microseconds).
  bool stopped_before_push = false;
  {
    std::unique_lock<std::mutex> lock(new_groups_mutex_);
    if (stop_server_.load(std::memory_order_acquire)) {
      stopped_before_push = true;
    } else {
      pending_new_groups_.push_back(group);
      has_new_groups_.store(true, std::memory_order_release);
      attach_cv_.wait(lock, [this, &group] {
        return group->ingested.load(std::memory_order_acquire) ||
               stop_server_.load(std::memory_order_acquire) ||
               paused_.load(std::memory_order_acquire);
      });
    }
  }
  if (stopped_before_push) {
    std::lock_guard<std::mutex> glock(groups_mutex_);
    if (auto it = groups_by_id_.find(spec.external_buffer_id);
        it != groups_by_id_.end() && it->second == group) {
      if (allocated_host_ring_bytes_ >= group->host_ring_bytes) {
        allocated_host_ring_bytes_ -= group->host_ring_bytes;
      }
      if (group->has_device_ring &&
          allocated_device_ring_bytes_ >= group->device_ring_bytes) {
        allocated_device_ring_bytes_ -= group->device_ring_bytes;
      }
      if (allocated_device_scale_bytes_ >= group->device_scales_bytes) {
        allocated_device_scale_bytes_ -= group->device_scales_bytes;
      }
      if (allocated_host_scale_bytes_ >= group->host_scales_bytes) {
        allocated_host_scale_bytes_ -= group->host_scales_bytes;
      }
      groups_by_id_.erase(it);
    }
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "MoeStreamSession is stopped");
  }

  // Trigger one-time GPU stale_poll_limit calibration on the transfer thread.
  if (trigger_calibration) {
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    if (!stop_transfer_.load(std::memory_order_acquire) &&
        !calibration_requested_) {
      calibration_requested_ = true;
      calibration_owner_ = group;
      calibration_heartbeat_dev_ = &group->mailbox_dev->heartbeat;
      calibration_host_status_host_ = &group->mailbox_host->host_status;
      calibration_stale_limit_host_ = &group->mailbox_host->stale_poll_limit;
      transfer_cv_.notify_one();
    }
  }

  return GroupHandle(std::move(group));
}

Expected<MoeStreamSession::GroupHandle> MoeStreamSession::FindGroup(
    uint32_t external_buffer_id) const {
  std::lock_guard<std::mutex> lock(groups_mutex_);
  auto it = groups_by_id_.find(external_buffer_id);
  if (it == groups_by_id_.end()) {
    return Error(kLiteRtStatusErrorNotFound,
                 "MoeStreamSession group not attached for external_buffer_id=" +
                     std::to_string(external_buffer_id));
  }
  return GroupHandle(it->second);
}

Expected<MoeStreamSession::PoolGroupHandle> MoeStreamSession::AttachPoolGroup(
    const PoolGroupSpec& spec) {
  PoolRecordFormat fmt;
  std::string fmt_err;
  if (!ComputePoolRecordFormat(spec, &fmt, &fmt_err)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession: " + fmt_err);
  }
  if (spec.pool_slots < 0 ||
      (spec.pool_slots > 0 &&
       (spec.pool_slots < spec.top_k || spec.pool_slots > spec.experts))) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "MoeStreamSession: pool_slots must be 0 or in [top_k, E]");
  }

  // Construct an ExpertRecordLayout whose num_experts, record_stride,
  // record_alignment, and bank_bytes match the pool bank for source_factory_.
  ExpertRecordLayout reader_layout;
  reader_layout.num_experts = static_cast<uint32_t>(spec.experts);
  reader_layout.ffw_dim = 4;
  reader_layout.latent_dim = 4;
  reader_layout.weight_bits = 4;
  reader_layout.weight_zero_point_offset = 8.0f;
  reader_layout.record_alignment = spec.record_alignment;
  reader_layout.record_stride = spec.record_stride;
  reader_layout.SetCanonicalOffsets();

  std::shared_ptr<PoolGroupState> pool;
  bool trigger_calibration = false;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    if (stop_called_.load(std::memory_order_acquire)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "MoeStreamSession is stopped");
    }
    if (!source_factory_ || cache_groups_by_id_.count(spec.external_buffer_id)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "No pool source or bank already attached as cache");
    }
    if (groups_by_id_.count(spec.external_buffer_id) != 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "MoeStreamSession: external_buffer_id already attached as "
                   "windowed group: " +
                       std::to_string(spec.external_buffer_id));
    }
    if (auto it = pool_groups_by_id_.find(spec.external_buffer_id);
        it != pool_groups_by_id_.end()) {
      const PoolGroupState& existing = *it->second;
      if (!PoolSpecsCompatible(existing.spec, spec, existing.pool_slots)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MoeStreamSession: conflicting pool group spec for "
                     "external_buffer_id " +
                         std::to_string(spec.external_buffer_id));
      }
      return PoolGroupHandle(it->second);
    }

    int32_t pool_slots = spec.pool_slots;
    if (pool_slots == 0) {
      if (config_.host_staging_bytes >= 0) {
        const uint64_t raw_limit =
          static_cast<uint64_t>(config_.host_staging_bytes);
      const uint64_t limit = raw_limit > reserved_cache_host_bytes_
                                 ? raw_limit - reserved_cache_host_bytes_
                                 : 0u;
        const uint64_t remaining = limit > allocated_host_ring_bytes_
                                       ? limit - allocated_host_ring_bytes_
                                       : 0u;
        const int32_t total_expected =
            std::max<int32_t>(1, config_.expected_pool_groups);
        const int32_t remaining_groups = std::max<int32_t>(
            1, total_expected - static_cast<int32_t>(pool_groups_by_id_.size()));
        const uint64_t per_group_budget =
            remaining / static_cast<uint64_t>(remaining_groups);
        const uint64_t affordable = per_group_budget / fmt.pool_slot_stride;
        if (affordable < static_cast<uint64_t>(spec.top_k)) {
          return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                       "MoeStreamSession: host_staging_bytes cannot hold "
                       "minimum pool size (top_k records)");
        }
        pool_slots = static_cast<int32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(spec.experts), affordable));
      } else {
        pool_slots = std::min<int32_t>(spec.experts,
                                       std::max<int32_t>(spec.top_k, 64));
      }
    }

    const uint64_t pool_bytes_u64 =
        uint64_t{static_cast<uint32_t>(pool_slots)} * fmt.pool_slot_stride;
    const uint64_t align_u64 = spec.record_alignment;
    if (pool_bytes_u64 == 0 ||
        pool_bytes_u64 > std::numeric_limits<size_t>::max() - align_u64) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "MoeStreamSession: pool size overflows address space");
    }
    if (config_.host_staging_bytes >= 0) {
      const uint64_t raw_limit =
          static_cast<uint64_t>(config_.host_staging_bytes);
      const uint64_t limit = raw_limit > reserved_cache_host_bytes_
                                 ? raw_limit - reserved_cache_host_bytes_
                                 : 0u;
      if (pool_bytes_u64 > limit ||
          allocated_host_ring_bytes_ > limit - pool_bytes_u64) {
        return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                     "MoeStreamSession: host_staging_bytes budget exceeded "
                     "for pool group");
      }
    }

    auto source_or = source_factory_(spec.external_buffer_id, reader_layout,
                                     spec.bank_length, io_executor_.get());
    if (!source_or) return source_or.Error();
    if (!*source_or) {
      return Error(kLiteRtStatusErrorFileIO,
                   "MoeStreamSession: source factory returned null");
    }

    auto mailbox_or =
        backend_->AllocateMapped(sizeof(LiteRtNvidiaMoePoolMailbox), 4096);
    if (!mailbox_or) return mailbox_or.Error();

    const size_t slot_table_bytes =
        static_cast<size_t>(spec.experts) * sizeof(int32_t);
    auto pool_slot_or = backend_->AllocateMapped(slot_table_bytes, 4096);
    if (!pool_slot_or) {
      backend_->FreeMapped(*mailbox_or);
      return pool_slot_or.Error();
    }

    auto pool_records_or = backend_->AllocateMapped(
        static_cast<size_t>(pool_bytes_u64), static_cast<size_t>(align_u64));
    if (!pool_records_or) {
      backend_->FreeMapped(*pool_slot_or);
      backend_->FreeMapped(*mailbox_or);
      return pool_records_or.Error();
    }

    pool = std::make_shared<PoolGroupState>(spec, fmt, pool_slots, backend_);
    pool->source = std::move(*source_or);
    pool->mailbox_alloc = *mailbox_or;
    pool->pool_slot_alloc = *pool_slot_or;
    pool->pool_records_alloc = *pool_records_or;
    pool->mailbox_host =
        static_cast<LiteRtNvidiaMoePoolMailbox*>(mailbox_or->host_ptr);
    pool->mailbox_dev =
        static_cast<LiteRtNvidiaMoePoolMailbox*>(mailbox_or->device_ptr);
    pool->pool_slot_host = static_cast<int32_t*>(pool_slot_or->host_ptr);
    pool->pool_slot_dev = static_cast<const int32_t*>(pool_slot_or->device_ptr);
    pool->pool_records_host = static_cast<uint8_t*>(pool_records_or->host_ptr);
    pool->pool_records_dev =
        static_cast<const uint8_t*>(pool_records_or->device_ptr);

    MoePoolInitMailbox(
        pool->mailbox_host, static_cast<uint32_t>(spec.experts),
        static_cast<uint32_t>(pool_slots), spec.record_stride,
        wait_timeout_ticks_.load(std::memory_order_acquire),
        stale_poll_limit_.load(std::memory_order_acquire));
    for (int32_t e = 0; e < spec.experts; ++e) {
      pool->pool_slot_host[e] = -1;
    }

    pool_groups_by_id_.emplace(spec.external_buffer_id, pool);
    allocated_host_ring_bytes_ += pool_bytes_u64;
    trigger_calibration = config_.enable_calibration;
  }

  bool stopped_before_push = false;
  {
    std::unique_lock<std::mutex> lock(new_groups_mutex_);
    if (stop_server_.load(std::memory_order_acquire)) {
      stopped_before_push = true;
    } else {
      pending_new_pool_groups_.push_back(pool);
      has_new_groups_.store(true, std::memory_order_release);
      attach_cv_.wait(lock, [this, &pool] {
        return pool->ingested.load(std::memory_order_acquire) ||
               stop_server_.load(std::memory_order_acquire) ||
               paused_.load(std::memory_order_acquire);
      });
    }
  }
  if (stopped_before_push) {
    std::lock_guard<std::mutex> glock(groups_mutex_);
    if (auto it = pool_groups_by_id_.find(spec.external_buffer_id);
        it != pool_groups_by_id_.end() && it->second == pool) {
      const uint64_t pool_bytes_u64 =
          uint64_t{static_cast<uint32_t>(pool->pool_slots)} *
          pool->format.pool_slot_stride;
      if (allocated_host_ring_bytes_ >= pool_bytes_u64) {
        allocated_host_ring_bytes_ -= pool_bytes_u64;
      }
      pool_groups_by_id_.erase(it);
    }
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "MoeStreamSession is stopped");
  }

  if (trigger_calibration) {
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    if (!stop_transfer_.load(std::memory_order_acquire) &&
        !calibration_requested_) {
      calibration_requested_ = true;
      calibration_owner_ = pool;
      calibration_heartbeat_dev_ = &pool->mailbox_dev->heartbeat;
      calibration_host_status_host_ = &pool->mailbox_host->host_status;
      calibration_stale_limit_host_ = &pool->mailbox_host->stale_poll_limit;
      transfer_cv_.notify_one();
    }
  }

  return PoolGroupHandle(std::move(pool));
}

Expected<MoeStreamSession::PoolGroupHandle> MoeStreamSession::FindPoolGroup(
    uint32_t external_buffer_id) const {
  std::lock_guard<std::mutex> lock(groups_mutex_);
  auto it = pool_groups_by_id_.find(external_buffer_id);
  if (it == pool_groups_by_id_.end()) {
    return Error(kLiteRtStatusErrorNotFound,
                 "MoeStreamSession pool group not attached for "
                 "external_buffer_id=" +
                     std::to_string(external_buffer_id));
  }
  return PoolGroupHandle(it->second);
}

Expected<void> MoeStreamSession::UpdateDynamicConfig(
    int32_t watchdog_timeout_ms, int32_t heartbeat_period_us) {
  if (watchdog_timeout_ms <= 0 || heartbeat_period_us <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "watchdog_timeout_ms and heartbeat_period_us must be > 0");
  }
  const uint32_t ticks =
      ComputeWaitTimeoutTicks(watchdog_timeout_ms, heartbeat_period_us);
  watchdog_timeout_ms_.store(watchdog_timeout_ms, std::memory_order_release);
  heartbeat_period_us_.store(heartbeat_period_us, std::memory_order_release);
  wait_timeout_ticks_.store(ticks, std::memory_order_release);
  timing_dirty_.store(true, std::memory_order_release);
  return {};
}

Expected<void> MoeStreamSession::CheckStatus() {
  {
    std::lock_guard<std::mutex> lock(error_mutex_);
    if (sticky_status_ != kLiteRtStatusOk) {
      return Error(sticky_status_, sticky_message_);
    }
  }

  std::vector<std::shared_ptr<GroupState>> snapshot;
  std::vector<std::shared_ptr<PoolGroupState>> pool_snapshot;
  std::vector<CacheGroupHandle> cache_snapshot;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    cache_snapshot = cache_groups_;
    snapshot.reserve(groups_by_id_.size());
    for (const auto& [id, g] : groups_by_id_) {
      snapshot.push_back(g);
    }
    pool_snapshot.reserve(pool_groups_by_id_.size());
    for (const auto& [id, p] : pool_groups_by_id_) {
      pool_snapshot.push_back(p);
    }
  }

  for (const auto& cache : cache_snapshot) {
    const auto* mailbox = cache.host_mailbox();
    const uint32_t host = MoeStreamLoadAcquireU32(&mailbox->host_status);
    const uint32_t device = MoeStreamLoadAcquireU32(&mailbox->device_status);
    if (!host && !device) continue;
    const uint32_t word = host ? host : device;
    const uint32_t err = MoeStreamStatusError(word);
    LiteRtStatus status = kLiteRtStatusErrorRuntimeFailure;
    if (err == moe_cache::kTimeout) status = kLiteRtStatusErrorTimeoutExpired;
    if (err == moe_cache::kIoError || err == moe_cache::kBadRecord) {
      status = kLiteRtStatusErrorFileIO;
    }
    if (LatchError(status, std::string("MoeStreamSession cache error: ") +
                               StreamErrorName(err) + " slot=" +
                               std::to_string(MoeStreamStatusSlot(word)))) {
      errors_.fetch_add(1, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lock(error_mutex_);  // NOLINT(build/c++11)
    return Error(sticky_status_, sticky_message_);
  }

  for (const auto& g : snapshot) {
    const uint32_t hstat = MoeStreamHostLoadHostStatus(g->mailbox_host);
    const uint32_t dstat = MoeStreamHostLoadDeviceStatus(g->mailbox_host);
    if (hstat != 0u) {
      const uint32_t err = MoeStreamStatusError(hstat);
      const uint32_t slot = MoeStreamStatusSlot(hstat);
      const int32_t expert =
          slot < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS
              ? MoeStreamHostLoadWantId(g->mailbox_host, slot)
              : -1;
      const LiteRtStatus status =
          (err == kLiteRtNvidiaMoeStreamIoError ||
           err == kLiteRtNvidiaMoeStreamBadRecord)
              ? kLiteRtStatusErrorFileIO
              : kLiteRtStatusErrorRuntimeFailure;
      const std::string msg =
          "MoeStreamSession error (" + std::string(StreamErrorName(err)) +
          ") on group=" + std::to_string(g->external_buffer_id) +
          " slot=" + std::to_string(slot) +
          " expert=" + std::to_string(expert);
      LatchError(status, msg);
      return Error(status, msg);
    }
    if (dstat != 0u) {
      const uint32_t err = MoeStreamStatusError(dstat);
      const uint32_t slot = MoeStreamStatusSlot(dstat);
      const int32_t expert =
          slot < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS
              ? MoeStreamHostLoadWantId(g->mailbox_host, slot)
              : -1;
      const LiteRtStatus status = (err == kLiteRtNvidiaMoeStreamTimeout)
                                      ? kLiteRtStatusErrorTimeoutExpired
                                      : kLiteRtStatusErrorRuntimeFailure;
      const std::string msg =
          "MoeStreamSession device error (" +
          std::string(StreamErrorName(err)) +
          ") on group=" + std::to_string(g->external_buffer_id) +
          " slot=" + std::to_string(slot) +
          " expert=" + std::to_string(expert);
      if (LatchError(status, msg)) {
        errors_.fetch_add(1, std::memory_order_relaxed);
      }
      return Error(status, msg);
    }
  }

  for (const auto& p : pool_snapshot) {
    const uint32_t hstat = MoePoolHostLoadHostStatus(p->mailbox_host);
    const uint32_t dstat = MoePoolHostLoadDeviceStatus(p->mailbox_host);
    if (hstat != 0u) {
      const uint32_t err = MoeStreamStatusError(hstat);
      const uint32_t expert = MoeStreamStatusSlot(hstat);
      const LiteRtStatus status =
          (err == kLiteRtNvidiaMoeStreamIoError ||
           err == kLiteRtNvidiaMoeStreamBadRecord)
              ? kLiteRtStatusErrorFileIO
              : kLiteRtStatusErrorRuntimeFailure;
      const std::string msg =
          "MoeStreamSession pool error (" + std::string(StreamErrorName(err)) +
          ") on group=" + std::to_string(p->spec.external_buffer_id) +
          " expert=" + std::to_string(expert);
      LatchError(status, msg);
      return Error(status, msg);
    }
    if (dstat != 0u) {
      const uint32_t err = MoeStreamStatusError(dstat);
      const uint32_t expert = MoeStreamStatusSlot(dstat);
      const LiteRtStatus status = (err == kLiteRtNvidiaMoeStreamTimeout)
                                      ? kLiteRtStatusErrorTimeoutExpired
                                      : kLiteRtStatusErrorRuntimeFailure;
      const std::string msg =
          "MoeStreamSession pool device error (" +
          std::string(StreamErrorName(err)) +
          ") on group=" + std::to_string(p->spec.external_buffer_id) +
          " expert=" + std::to_string(expert);
      if (LatchError(status, msg)) {
        errors_.fetch_add(1, std::memory_order_relaxed);
      }
      return Error(status, msg);
    }
  }
  return {};
}

MoeStreamMetricsSnapshot MoeStreamSession::SnapshotMetrics() const {
  MoeStreamMetricsSnapshot out;
  out.prefetches = static_cast<int64_t>(prefetches_.load(std::memory_order_relaxed));
  out.h2d_copies = static_cast<int64_t>(h2d_copies_.load(std::memory_order_relaxed));
  out.h2d_bytes =
      static_cast<int64_t>(h2d_bytes_.load(std::memory_order_relaxed));
  out.victim_vram_hits =
      static_cast<int64_t>(victim_vram_hits_.load(std::memory_order_relaxed));
  out.victim_host_hits =
      static_cast<int64_t>(victim_host_hits_.load(std::memory_order_relaxed));
  out.hinted_doorbells = static_cast<int64_t>(
      hinted_doorbells_.load(std::memory_order_relaxed));
  out.errors = static_cast<int64_t>(errors_.load(std::memory_order_relaxed));

  std::vector<std::shared_ptr<GroupState>> snapshot;
  std::vector<std::shared_ptr<PoolGroupState>> pool_snapshot;
  std::vector<CacheGroupHandle> cache_snapshot;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    cache_snapshot = cache_groups_;
    out.device_bytes = static_cast<int64_t>(allocated_device_ring_bytes_ +
                                            allocated_device_scale_bytes_);
    out.pinned_host_bytes = static_cast<int64_t>(allocated_host_ring_bytes_ +
                                                 allocated_host_scale_bytes_ +
                                                 cache_ring_bytes_);
    snapshot.reserve(groups_by_id_.size());
    for (const auto& [id, g] : groups_by_id_) {
      snapshot.push_back(g);
    }
    pool_snapshot.reserve(pool_groups_by_id_.size());
    for (const auto& [id, p] : pool_groups_by_id_) {
      pool_snapshot.push_back(p);
    }
  }

  const int64_t hb_us = heartbeat_period_us_.load(std::memory_order_relaxed);
  bool all_direct_io = !snapshot.empty() || !pool_snapshot.empty() ||
                       !cache_snapshot.empty();
  for (const auto& cache : cache_snapshot) {
    if (!cache.AddMetrics(out, hb_us)) all_direct_io = false;
  }
  for (const auto& g : snapshot) {
    const StreamCounters sc = g->source->counters();
    out.reads += static_cast<int64_t>(sc.reads);
    out.bytes_read += static_cast<int64_t>(sc.bytes_read);
    out.io_wait_us += static_cast<int64_t>(sc.io_wait_us);
    out.os_read_syscalls += static_cast<int64_t>(sc.os_read_syscalls);
    out.short_reads += static_cast<int64_t>(sc.short_reads);
    if (!g->source->direct_io()) all_direct_io = false;

    const uint32_t doorbells =
        MoeStreamLoadRelaxedU32(&g->mailbox_host->stat_doorbells);
    const uint32_t bypassed =
        MoeStreamLoadRelaxedU32(&g->mailbox_host->stat_bypassed);
    const uint32_t stalls =
        MoeStreamLoadRelaxedU32(&g->mailbox_host->stat_stalls);
    const uint32_t stall_ticks =
        MoeStreamLoadRelaxedU32(&g->mailbox_host->stat_stall_ticks);
    const uint32_t host_reads =
        MoeStreamLoadRelaxedU32(&g->mailbox_host->stat_host_reads);

    out.doorbells += static_cast<int64_t>(doorbells);
    out.bypassed_doorbells += static_cast<int64_t>(bypassed);
    out.stalls += static_cast<int64_t>(stalls);
    out.stall_us += static_cast<int64_t>(stall_ticks) * hb_us;
    out.host_reads += static_cast<int64_t>(host_reads);

    const uint64_t t_hits = g->table_hits.load(std::memory_order_relaxed);
    const uint64_t t_misses = g->table_misses.load(std::memory_order_relaxed);
    const uint64_t t_reselect =
        g->table_reselect_hits.load(std::memory_order_relaxed);
    out.cache_hits +=
        static_cast<int64_t>(t_hits + uint64_t{bypassed} * g->window);
    out.cache_misses += static_cast<int64_t>(t_misses);
    out.reselect_hits += static_cast<int64_t>(t_reselect + bypassed);
  }
  for (const auto& p : pool_snapshot) {
    const StreamCounters sc = p->source->counters();
    out.reads += static_cast<int64_t>(sc.reads);
    out.bytes_read += static_cast<int64_t>(sc.bytes_read);
    out.io_wait_us += static_cast<int64_t>(sc.io_wait_us);
    out.os_read_syscalls += static_cast<int64_t>(sc.os_read_syscalls);
    out.short_reads += static_cast<int64_t>(sc.short_reads);
    if (!p->source->direct_io()) all_direct_io = false;

    const uint32_t doorbells =
        MoeStreamLoadRelaxedU32(&p->mailbox_host->stat_doorbells);
    const uint32_t bypassed =
        MoeStreamLoadRelaxedU32(&p->mailbox_host->stat_bypassed);
    const uint32_t stalls =
        MoeStreamLoadRelaxedU32(&p->mailbox_host->stat_stalls);
    const uint32_t stall_ticks =
        MoeStreamLoadRelaxedU32(&p->mailbox_host->stat_stall_ticks);

    out.doorbells += static_cast<int64_t>(doorbells);
    out.bypassed_doorbells += static_cast<int64_t>(bypassed);
    out.stalls += static_cast<int64_t>(stalls);
    out.stall_us += static_cast<int64_t>(stall_ticks) * hb_us;
    out.cache_hits += static_cast<int64_t>(
        p->pool_hits.load(std::memory_order_relaxed) + bypassed);
    out.cache_misses +=
        static_cast<int64_t>(p->pool_misses.load(std::memory_order_relaxed));
  }
  out.direct_io = all_direct_io ? 1 : 0;
  return out;
}

void MoeStreamSession::Stop() {
  if (stop_called_.exchange(true, std::memory_order_acq_rel)) return;

  // 1. Publish HostStopped in every attached mailbox so active waits wake fast.
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    for (const auto& cache : cache_groups_) cache.PublishStopped();
    for (const auto& [id, g] : groups_by_id_) {
      MoeStreamHostSetHostStatus(g->mailbox_host,
                                 kLiteRtNvidiaMoeStreamHostStopped, /*slot=*/0);
    }
    for (const auto& [id, p] : pool_groups_by_id_) {
      MoePoolHostSetHostStatus(p->mailbox_host,
                               kLiteRtNvidiaMoeStreamHostStopped,
                               /*expert=*/0);
    }
  }

  // 2. Stop and join the server thread (unpause if paused).
  {
    std::lock_guard<std::mutex> lock(new_groups_mutex_);
    stop_server_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    paused_.store(false, std::memory_order_release);
  }
  pause_cv_.notify_all();
  attach_cv_.notify_all();
  if (server_thread_.joinable()) {
    server_thread_.join();
  }

  // 3a. Drain polling sources (e.g. io_uring) before destroying IoExecutor,
  //     since short-read fallbacks may submit work to IoExecutor.
  {
    std::vector<std::shared_ptr<GroupState>> groups_to_drain;
    std::vector<CacheGroupHandle> caches_to_drain;
    {
      std::lock_guard<std::mutex> lock(groups_mutex_);
      groups_to_drain.reserve(groups_by_id_.size());
      for (const auto& [id, g] : groups_by_id_) {
        groups_to_drain.push_back(g);
      }
      caches_to_drain = cache_groups_;
    }
    for (const auto& g : groups_to_drain) {
      if (g->source == nullptr) continue;
      while (g->source->in_flight() > 0u) {
        if (g->source->PollCompletions() == 0u) {
          std::this_thread::sleep_for(microseconds(50));
        }
      }
    }
    for (const auto& cache : caches_to_drain) {
      cache.Drain();
    }
  }

  // 3b. Destroy IoExecutor: running reads finish into still-valid host rings,
  //     queued reads complete with kLiteRtStatusCancelled.
  io_executor_.reset();

  // 4. Stop and join the transfer thread (syncs & destroys its H2D stream).
  {
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    stop_transfer_.store(true, std::memory_order_release);
    pending_migrations_.clear();
    calibration_owner_.reset();
    calibration_heartbeat_dev_ = nullptr;
    calibration_host_status_host_ = nullptr;
    calibration_stale_limit_host_ = nullptr;
  }
  transfer_cv_.notify_all();
  if (transfer_thread_.joinable()) {
    transfer_thread_.join();
  }

  // 4b. Write the trace. No thread of the session runs any more, so nothing
  //     waits for the file; the groups are still attached, for the totals.
  if (trace_ != nullptr) {
    WriteTrace();
  }

  // 5. Release any remaining calibration/new-group/session group references.
  {
    std::lock_guard<std::mutex> lock(new_groups_mutex_);
    pending_new_groups_.clear();
    pending_new_pool_groups_.clear();
    pending_new_cache_groups_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    groups_by_id_.clear();
    pool_groups_by_id_.clear();
    cache_groups_by_id_.clear();
    cache_groups_.clear();
    cache_ring_.reset();
    reserved_cache_host_bytes_ = cache_ring_bytes_ = 0;
    allocated_host_ring_bytes_ = 0;
    allocated_device_ring_bytes_ = 0;
  }
  {
    std::lock_guard<std::mutex> lock(calibration_mutex_);
    calibration_done_ = true;
  }
  calibration_cv_.notify_all();
}

void MoeStreamSession::PauseServerForTest(bool pause) {
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    paused_.store(pause, std::memory_order_release);
  }
  {
    // Acquire new_groups_mutex_ separately (never nested with pause_mutex_) so
    // any concurrent AttachGroup checking paused_ under new_groups_mutex_
    // cannot miss attach_cv_.notify_all().
    std::lock_guard<std::mutex> lock(new_groups_mutex_);
  }
  pause_cv_.notify_all();
  attach_cv_.notify_all();
}

std::thread::id MoeStreamSession::server_thread_id_for_test() const {
  return server_thread_id_;
}

bool MoeStreamSession::WaitForCalibrationForTest(
    std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(calibration_mutex_);
  return calibration_cv_.wait_for(lock, timeout,
                                  [this] { return calibration_done_; });
}

MoeStreamDeviceBackendStats MoeStreamSession::backend_stats_for_test() const {
  return backend_ != nullptr ? backend_->DebugStats()
                             : MoeStreamDeviceBackendStats{};
}

std::string MoeStreamSession::DebugMetricsLine() const {
  const MoeStreamMetricsSnapshot m = SnapshotMetrics();
  const MoeStreamDeviceBackendStats bs = backend_stats_for_test();
  const CacheRingStats rs = cache_ring_stats_for_test();
  // The per-group switches, in attach order.
  std::string inline_fill_max, n0, bank_width;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    for (const CacheGroupHandle& cache : cache_groups_) {
      const char* comma = inline_fill_max.empty() ? "" : ",";
      inline_fill_max += comma + std::to_string(cache.inline_fill_max());
      n0 += comma + std::to_string(cache.n0());
      bank_width += comma + std::to_string(cache.bank_width());
    }
  }
  if (inline_fill_max.empty()) inline_fill_max = n0 = bank_width = "-";
  const auto ll = [](int64_t v) { return static_cast<long long>(v); };
  const auto ull = [](uint64_t v) {
    return static_cast<unsigned long long>(v);
  };
  char text[2048];
  std::snprintf(
      text, sizeof(text),
      "reads=%lld bytes_read=%lld io_wait_us=%lld h2d_copies=%lld "
      "h2d_bytes=%lld doorbells=%lld stalls=%lld stall_us=%lld hits=%lld "
      "misses=%lld evictions=%lld bank_hits=%lld bank_fills=%lld "
      "inline_fills=%lld "
      "direct_io=%lld dev_bytes=%lld host_bytes=%lld | "
      "backend: started=%llu completed=%llu peak=%llu pub=%llu "
      "max_start_us=%llu max_poll_us=%llu max_alloc_us=%llu "
      "push_kernel=%llu push_copy=%llu | "
      "ring: cap=%llu granule=%llu inflight=%llu peak=%llu acq=%llu "
      "fail=%llu rel=%llu | "
      "cfg: push=%s server_spin_us=%d host_chunk=%lld grow_duty=%d",
      ll(m.reads), ll(m.bytes_read), ll(m.io_wait_us), ll(m.h2d_copies),
      ll(m.h2d_bytes), ll(m.doorbells), ll(m.stalls), ll(m.stall_us),
      ll(m.cache_hits), ll(m.cache_misses), ll(m.evictions), ll(m.bank_hits),
      ll(m.bank_fills), ll(m.inline_fills), ll(m.direct_io),
      ll(m.device_bytes),
      ll(m.pinned_host_bytes), ull(bs.copies_started),
      ull(bs.copies_completed), ull(bs.peak_copies_in_flight),
      ull(bs.ready_publishes), ull(bs.max_start_publish_us),
      ull(bs.max_poll_copy_us), ull(bs.max_alloc_mapped_us),
      ull(bs.kernel_pushes), ull(bs.copy_engine_pushes),
      ull(rs.capacity_bytes), ull(rs.granule_bytes), ull(rs.bytes_in_flight),
      ull(rs.peak_bytes_in_flight), ull(rs.acquisitions),
      ull(rs.failed_acquisitions), ull(rs.releases),
      MoeStreamPushModeName(bs.push_mode), debug_.server_spin_us,
      ll(config_.cache_host_chunk_bytes), config_.cache_host_grow_duty_pct);
  return std::string(text) + " inline_fill_max=" + inline_fill_max +
         " n0=" + n0 + " bank_width=" + bank_width;
}

uint64_t MoeStreamSession::ElapsedUs() const {
  const auto elapsed =
      duration_cast<microseconds>(steady_clock::now() - start_time_).count();
  return elapsed > 0 ? static_cast<uint64_t>(elapsed) : 0u;
}

SlowestCacheFillTiming MoeStreamSession::SnapshotCacheFillTiming(
    const CacheFillTiming& timing, uint64_t now_us) {
  SlowestCacheFillTiming snap;
  snap.request_seq = timing.request_seq;
  snap.key = timing.key;
  snap.slot = timing.slot;
  snap.seen_us = timing.seen_us;
  snap.seen_hb = timing.seen_hb;
  snap.has_read_done = timing.has_read_done.load(std::memory_order_acquire);
  if (snap.has_read_done) {
    snap.read_done_us = timing.read_done_us.load(std::memory_order_relaxed);
    snap.read_done_hb = timing.read_done_hb.load(std::memory_order_relaxed);
  }
  snap.has_publish_call =
      timing.has_publish_call.load(std::memory_order_acquire);
  if (snap.has_publish_call) {
    snap.publish_call_us =
        timing.publish_call_us.load(std::memory_order_relaxed);
    snap.publish_call_hb =
        timing.publish_call_hb.load(std::memory_order_relaxed);
  }
  snap.completed = timing.completed.load(std::memory_order_acquire);
  if (snap.completed) {
    snap.copy_done_us = timing.copy_done_us.load(std::memory_order_relaxed);
    snap.copy_done_hb = timing.copy_done_hb.load(std::memory_order_relaxed);
    snap.total_us =
        snap.copy_done_us >= snap.seen_us ? snap.copy_done_us - snap.seen_us : 0;
  } else {
    snap.total_us = now_us >= snap.seen_us ? now_us - snap.seen_us : 0;
  }
  return snap;
}

void MoeStreamSession::NoteCacheFillSeen(
    const std::shared_ptr<CacheFillTiming>& timing) {
  if (!timing) return;
  std::lock_guard<std::mutex> lock(timing_mutex_);
  in_flight_cache_fills_.erase(
      std::remove_if(in_flight_cache_fills_.begin(),
                     in_flight_cache_fills_.end(),
                     [](const std::weak_ptr<CacheFillTiming>& w) {
                       auto sp = w.lock();
                       return !sp ||
                              sp->completed.load(std::memory_order_acquire);
                     }),
      in_flight_cache_fills_.end());
  in_flight_cache_fills_.push_back(timing);
  if (timing->request_seq > latest_seq_cache_fill_.request_seq) {
    latest_seq_cache_fill_ = SnapshotCacheFillTiming(*timing, timing->seen_us);
  }
}

void MoeStreamSession::RecordCacheFillDone(const CacheFillTiming& timing) {
  const SlowestCacheFillTiming snap = SnapshotCacheFillTiming(timing, 0u);
  std::lock_guard<std::mutex> lock(timing_mutex_);
  if (!slowest_cache_fill_.completed ||
      snap.total_us >= slowest_cache_fill_.total_us) {
    slowest_cache_fill_ = snap;
  }
  if (snap.request_seq > latest_seq_cache_fill_.request_seq ||
      (snap.request_seq == latest_seq_cache_fill_.request_seq &&
       (!latest_seq_cache_fill_.completed ||
        snap.total_us >= latest_seq_cache_fill_.total_us))) {
    latest_seq_cache_fill_ = snap;
  }
  in_flight_cache_fills_.erase(
      std::remove_if(in_flight_cache_fills_.begin(),
                     in_flight_cache_fills_.end(),
                     [](const std::weak_ptr<CacheFillTiming>& w) {
                       auto sp = w.lock();
                       return !sp ||
                              sp->completed.load(std::memory_order_acquire);
                     }),
      in_flight_cache_fills_.end());
}

SlowestCacheFillTiming MoeStreamSession::slowest_cache_fill_for_test() const {
  const uint64_t now_us = ElapsedUs();
  std::lock_guard<std::mutex> lock(timing_mutex_);
  SlowestCacheFillTiming best = slowest_cache_fill_;
  for (const auto& weak : in_flight_cache_fills_) {
    auto sp = weak.lock();
    if (!sp || sp->completed.load(std::memory_order_acquire)) continue;
    const SlowestCacheFillTiming cur = SnapshotCacheFillTiming(*sp, now_us);
    if (best.request_seq == 0 || cur.total_us > best.total_us) {
      best = cur;
    }
  }
  return best;
}

SlowestCacheFillTiming MoeStreamSession::latest_cache_fill_for_test() const {
  const uint64_t now_us = ElapsedUs();
  std::lock_guard<std::mutex> lock(timing_mutex_);
  SlowestCacheFillTiming best = latest_seq_cache_fill_;
  for (const auto& weak : in_flight_cache_fills_) {
    auto sp = weak.lock();
    if (!sp || sp->completed.load(std::memory_order_acquire)) continue;
    const SlowestCacheFillTiming cur = SnapshotCacheFillTiming(*sp, now_us);
    if (cur.request_seq > best.request_seq ||
        (cur.request_seq == best.request_seq &&
         (!best.completed || cur.total_us > best.total_us))) {
      best = cur;
    }
  }
  return best;
}

void MoeStreamSession::PushCompletion(Completion completion) {
  std::lock_guard<std::mutex> lock(completion_mutex_);
  completion_queue_.push_back(std::move(completion));
  has_completions_.store(true, std::memory_order_release);
}

void MoeStreamSession::StartRecordRead(ExpertRecordSource* source,
                                       uint32_t group, int slot, int32_t expert,
                                       void* dst, uint32_t read_bytes,
                                       std::function<void(LiteRtStatus)> done) {
  const uint32_t record_stride = source->layout().record_stride;
  // The read of a prefix of the record, if the caller asks for less than it.
  const bool prefix = read_bytes != 0 && read_bytes < record_stride;
  const bool nvtx = NvtxRangesOn(debug_);
  if (trace_ == nullptr && !nvtx) {
    if (prefix) {
      source->ReadRecordPrefixAsync(static_cast<uint32_t>(expert), dst,
                                    read_bytes, std::move(done));
    } else {
      source->ReadRecordAsync(static_cast<uint32_t>(expert), dst,
                              std::move(done));
    }
    return;
  }
  if (source->is_polling()) {
    // Keep the async polling path (e.g. io_uring) even when traced/NVTX:
    // kIoRead spans submit -> completion on the server thread.
    const uint64_t begin_ns =
        trace_ != nullptr ? MoeStreamMonotonicRawNs() : 0u;
    const uint32_t bytes = prefix ? read_bytes : record_stride;
    const int direct_io_flag = source->direct_io() ? 1 : 0;
    auto wrapped_done = [this, group, slot, expert, begin_ns, bytes,
                         record_stride, direct_io_flag,
                         done = std::move(done)](LiteRtStatus status) {
      if (trace_ != nullptr) {
        MoeStreamTraceEvent event;
        event.type = MoeStreamTraceEventType::kIoRead;
        event.ts_ns = begin_ns;
        event.dur_ns = MoeStreamMonotonicRawNs() - begin_ns;
        event.group = group;
        event.slot = slot;
        event.expert = expert;
        event.bytes = bytes;
        event.record_stride = record_stride;
        event.direct_io = direct_io_flag;
        event.status = static_cast<int32_t>(status);
        trace_->Record(event);
      }
      done(status);
    };
    ScopedNvtxRange submit_range(nvtx, "moe_stream::io_submit");
    if (prefix) {
      source->ReadRecordPrefixAsync(static_cast<uint32_t>(expert), dst,
                                    read_bytes, std::move(wrapped_done));
    } else {
      source->ReadRecordAsync(static_cast<uint32_t>(expert), dst,
                              std::move(wrapped_done));
    }
    return;
  }
  // Followed: the read runs on the executor of the session, as the read of a
  // source that was given this executor does, and reports its phases.
  io_executor_->Submit([this, source, group, slot, expert, dst, nvtx, prefix,
                        read_bytes, record_stride,
                        done = std::move(done)](bool cancelled) {
    if (cancelled) {
      done(kLiteRtStatusCancelled);
      return;
    }
    SessionReadObserver observer(nvtx, group, slot, expert);
    const uint64_t begin_ns = MoeStreamMonotonicRawNs();
    const LiteRtStatus status =
        prefix ? source->ReadRecordPrefix(static_cast<uint32_t>(expert), dst,
                                          read_bytes, &observer)
               : source->ReadRecordObserved(static_cast<uint32_t>(expert), dst,
                                            &observer);
    if (trace_ == nullptr) {
      done(status);
      return;
    }
    MoeStreamTraceEvent event;
    event.type = MoeStreamTraceEventType::kIoRead;
    event.ts_ns = begin_ns;
    event.dur_ns = MoeStreamMonotonicRawNs() - begin_ns;
    event.group = group;
    event.slot = slot;
    event.expert = expert;
    // The bytes that the read asked of the source.
    event.bytes = prefix ? read_bytes : record_stride;
    event.record_stride = record_stride;
    event.syscalls = observer.stats().syscalls;
    event.short_reads = observer.stats().short_reads;
    event.direct_io = source->direct_io() ? 1 : 0;
    event.pread_ns = observer.pread_ns();
    event.validate_scales_ns = observer.validate_scales_ns();
    event.status = static_cast<int32_t>(status);
    trace_->Record(event);
    done(status);
  });
}

void MoeStreamSession::RecordPluginEnqueue(EnqueuedPlugin plugin,
                                           uint32_t external_buffer_id,
                                           uint64_t begin_ns,
                                           uint64_t end_ns) noexcept {
  if (trace_ == nullptr) {
    return;
  }
  MoeStreamTraceEvent event;
  event.type = plugin == EnqueuedPlugin::kRouterSelect
                   ? MoeStreamTraceEventType::kRouterEnqueue
                   : MoeStreamTraceEventType::kMoeEnqueue;
  event.ts_ns = begin_ns;
  event.dur_ns = end_ns > begin_ns ? end_ns - begin_ns : 0;
  event.group = external_buffer_id;
  trace_->Record(event);
}

void MoeStreamSession::WriteTrace() {
  const MoeStreamMetricsSnapshot totals = SnapshotMetrics();
  MoeStreamTraceSummary summary;
  summary.total_reads = totals.reads;
  summary.total_os_read_syscalls = totals.os_read_syscalls;
  summary.total_short_reads = totals.short_reads;
  summary.total_bytes_read = totals.bytes_read;
  summary.total_h2d_copies = totals.h2d_copies;
  summary.total_h2d_bytes = totals.h2d_bytes;
  summary.direct_io = totals.direct_io != 0;
  summary.trace_path = true;
  summary.nvtx = debug_.nvtx;
  summary.h2d_payload_only = debug_.h2d_payload_only;
  summary.fast_h2d_poll = debug_.fast_h2d_poll;
  summary.vram_ready_table = debug_.vram_ready_table;
  summary.use_io_uring = debug_.use_io_uring;
  summary.server_spin_us = debug_.server_spin_us;
  summary.host_victim_slots = config_.host_victim_slots;
  summary.device_victim_slots = config_.device_victim_slots;
  summary.total_hinted_doorbells = totals.hinted_doorbells;
  // The two switches that are not the session's are reported as the
  // environment has them.
  summary.freeze_window = MoeStreamEnvSwitchIsOn(kMoeStreamEnvFreezeWindow);
  summary.skip_scale_check =
      MoeStreamEnvSwitchIsOn(kMoeStreamEnvSkipScaleCheck);
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);
    for (const auto& [id, g] : groups_by_id_) {
      MoeStreamTraceGroupSummary group;
      group.group = g->external_buffer_id;
      group.window = g->window;
      group.num_experts = g->layout.num_experts;
      group.record_stride = g->layout.record_stride;
      group.active_payload_bytes = g->layout.active_payload_bytes();
      group.h2d_bytes_per_copy = g->h2d_bytes;
      group.read_bytes_per_record = g->read_bytes;
      group.direct_io = g->source->direct_io();
      group.device_ring = g->has_device_ring;
      group.device_ready_table = g->ready_dev != nullptr;
      summary.groups.push_back(group);
      summary.record_stride =
          std::max(summary.record_stride, group.record_stride);
      summary.active_payload_bytes =
          std::max(summary.active_payload_bytes, group.active_payload_bytes);
    }
  }
  std::sort(
      summary.groups.begin(), summary.groups.end(),
      [](const MoeStreamTraceGroupSummary& a,
         const MoeStreamTraceGroupSummary& b) { return a.group < b.group; });
  if (!trace_->WriteJson(trace_output_path_, summary)) {
    // The trace is a diagnostic: a file that cannot be written is reported
    // and does not make stopping the session fail.
    std::fprintf(stderr,
                 "MoeStreamSession: cannot write the stream trace to '%s'\n",
                 trace_output_path_.c_str());
  }
}

bool MoeStreamSession::LatchError(LiteRtStatus status, std::string message) {
  std::lock_guard<std::mutex> lock(error_mutex_);
  if (sticky_status_ == kLiteRtStatusOk) {
    sticky_status_ = status;
    sticky_message_ = std::move(message);
    return true;
  }
  return false;
}

void MoeStreamSession::CheckVictimInvariants(const GroupState& group) {
  if (!check_victim_invariants_.load(std::memory_order_relaxed) ||
      group.victims == nullptr) {
    return;
  }
  using Pool = GroupState::VictimPool;
  bool ok = true;
  const auto check_pool = [&](const Pool& pool, int32_t expected_victims) {
    if (pool.window != group.window ||
        pool.capacity != group.window + expected_victims ||
        static_cast<int32_t>(pool.phys.size()) != pool.capacity ||
        static_cast<int32_t>(pool.map.size()) != pool.window) {
      ok = false;
      return;
    }
    int32_t n_free = 0;
    int32_t n_busy = 0;
    int32_t n_mapped = 0;
    int32_t n_victim = 0;
    std::unordered_map<int32_t, int32_t> seen_experts;
    for (int32_t p = 0; p < pool.capacity; ++p) {
      const Pool::PhysSlot& slot = pool.phys[p];
      switch (slot.state) {
        case Pool::State::kFree:
          ++n_free;
          if (slot.logical != -1 || slot.expert != -1 ||
              slot.lru_prev != -1 || slot.lru_next != -1) {
            ok = false;
          }
          break;
        case Pool::State::kBusy:
          ++n_busy;
          if (slot.logical < 0 || slot.logical >= pool.window ||
              pool.map[slot.logical] != -1 || slot.lru_prev != -1 ||
              slot.lru_next != -1) {
            ok = false;
          }
          break;
        case Pool::State::kMapped:
          ++n_mapped;
          if (slot.logical < 0 || slot.logical >= pool.window ||
              pool.map[slot.logical] != p || slot.expert < 0 ||
              slot.lru_prev != -1 || slot.lru_next != -1) {
            ok = false;
          }
          // V1: an expert is MAPPED or VICTIM at most once per tier.
          if (!seen_experts.emplace(slot.expert, p).second) ok = false;
          break;
        case Pool::State::kVictim:
          ++n_victim;
          if (slot.logical != -1 || slot.expert < 0 || !slot.complete) {
            ok = false;
          }
          if (!seen_experts.emplace(slot.expert, p).second) ok = false;
          break;
      }
    }
    // V2: mapped + busy <= K so free + victim >= M.
    if (n_mapped + n_busy > pool.window) ok = false;
    if (n_free + n_victim < expected_victims) ok = false;
    if (static_cast<int32_t>(pool.free_list.size()) != n_free) ok = false;
    std::vector<uint8_t> seen_free(static_cast<size_t>(pool.capacity), 0u);
    for (const int32_t p : pool.free_list) {
      if (p < 0 || p >= pool.capacity ||
          pool.phys[p].state != Pool::State::kFree || seen_free[p] != 0u) {
        ok = false;
        break;
      }
      seen_free[p] = 1u;
    }
    // Verify victim_by_expert and doubly-linked LRU list.
    if (static_cast<int32_t>(pool.victim_by_expert.size()) != n_victim) {
      ok = false;
    }
    for (const auto& [exp, p] : pool.victim_by_expert) {
      if (p < 0 || p >= pool.capacity ||
          pool.phys[p].state != Pool::State::kVictim ||
          pool.phys[p].expert != exp) {
        ok = false;
      }
    }
    int32_t lru_count = 0;
    int32_t prev = -1;
    for (int32_t p = pool.lru_head; p >= 0; p = pool.phys[p].lru_next) {
      if (lru_count >= pool.capacity || p >= pool.capacity ||
          pool.phys[p].state != Pool::State::kVictim ||
          pool.phys[p].lru_prev != prev) {
        ok = false;
        break;
      }
      prev = p;
      ++lru_count;
    }
    if (lru_count != n_victim || prev != pool.lru_tail) ok = false;
    for (int32_t s = 0; s < pool.window; ++s) {
      const int32_t p = pool.map[s];
      if (p >= 0 &&
          (p >= pool.capacity || pool.phys[p].state != Pool::State::kMapped ||
           pool.phys[p].logical != s)) {
        ok = false;
      }
    }
  };

  const Pool& host_pool = group.victims->host_pool;
  check_pool(host_pool, group.host_victim_slots);
  // H6: host_ready[s] and mailbox host_id[s] match host_pool.map[s].
  uint32_t total_h2d_readers = 0u;
  for (int32_t p = 0; p < host_pool.capacity; ++p) {
    total_h2d_readers += host_pool.phys[p].h2d_readers;
  }
  uint32_t total_promoting = 0u;
  for (int32_t s = 0; s < group.window; ++s) {
    if (group.slot_promoting[s]) ++total_promoting;
    const int32_t hp = host_pool.map[s];
    const uint64_t hw =
        group.host_ready_host != nullptr
            ? MoeStreamHostReadyLoad(&group.host_ready_host[s])
            : 0ull;
    const int32_t mb_hid =
        MoeStreamLoadAcquireI32(&group.mailbox_host->host_id[s]);
    if (hp < 0) {
      if (hw != 0ull || mb_hid != -1) ok = false;
    } else {
      const int32_t exp = host_pool.phys[hp].expert;
      if (hw != MoeStreamHostReadyPack(exp, static_cast<uint32_t>(hp) + 1u)) {
        ok = false;
      }
      if (hp == s) {
        if (mb_hid != exp) ok = false;
      } else {
        if (mb_hid != -1) ok = false;
      }
    }
  }
  if (total_h2d_readers > total_promoting) ok = false;

  if (group.victims->has_dev_pool) {
    const Pool& dev_pool = group.victims->dev_pool;
    check_pool(dev_pool, group.device_victim_slots);
    // H2/H3: slot_promoting[s] matches kBusy on dev_pool, and device_id[s]
    // is published only when physical == s (R4).
    for (int32_t s = 0; s < group.window; ++s) {
      int32_t busy_for_s = 0;
      for (int32_t q = 0; q < dev_pool.capacity; ++q) {
        if (dev_pool.phys[q].state == Pool::State::kBusy &&
            dev_pool.phys[q].logical == s) {
          ++busy_for_s;
        }
      }
      if (group.slot_promoting[s]) {
        if (dev_pool.map[s] != -1 || busy_for_s != 1) ok = false;
      } else {
        if (busy_for_s != 0) ok = false;
      }
      const int32_t mb_did =
          MoeStreamLoadAcquireI32(&group.mailbox_host->device_id[s]);
      if (mb_did != -1) {
        if (dev_pool.map[s] != s || !dev_pool.phys[s].complete ||
            dev_pool.phys[s].expert != mb_did) {
          ok = false;
        }
      }
    }
  }
  if (!ok) {
    victim_invariant_violations_.fetch_add(1, std::memory_order_relaxed);
  }
}

void MoeStreamSession::MaybePromoteSlot(
    const std::shared_ptr<GroupState>& group, int slot) {
  if (!group->has_device_ring || group->device_ring_dev == nullptr) return;
  if (slot < 0 || slot >= group->window) return;
  if (group->slot_promoting[slot]) return;
  const int32_t expert = group->slot_table.host_id(slot);
  if (expert < 0) return;

  if (group->victims == nullptr) {
    group->slot_promoting[slot] = true;
    const size_t offset =
        size_t{static_cast<uint32_t>(slot)} * group->layout.record_stride;
    MigrationTask task;
    task.group = group;
    task.slot = slot;
    task.expert = expert;
    task.generation =
        group->slot_generation[slot].load(std::memory_order_relaxed);
    task.dst_device = group->device_ring_dev + offset;
    task.src_host = group->host_ring_host + offset;
    task.bytes = group->h2d_bytes;
    if (group->ready_dev != nullptr && group->read_tag_exact[slot]) {
      // The copy is published in the table for the request that the record
      // was read for, and for no other: if the device has posted the slot
      // again by the time the copy is complete, the word is not the expected
      // one, also when it wants the same expert again.
      const uint32_t tag = group->read_tag[slot];
      task.publish = true;
      task.ready_table = group->ready_dev;
      task.ready_expected = MoeStreamReadyPack(tag, expert, 0u);
      task.ready_desired =
          MoeStreamReadyPack(tag, expert, static_cast<uint32_t>(slot) + 1u);
    }
    if (trace_ != nullptr) {
      task.enqueue_ns = MoeStreamMonotonicRawNs();
    }
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    if (!stop_transfer_.load(std::memory_order_acquire)) {
      pending_migrations_.push_back(std::move(task));
      transfer_cv_.notify_one();
    } else {
      group->slot_promoting[slot] = false;
    }
    return;
  }

  using Pool = GroupState::VictimPool;
  Pool& host_pool = group->victims->host_pool;
  const int32_t host_phys = host_pool.map[slot];
  if (host_phys < 0) return;
  const uint64_t host_gen = host_pool.phys[host_phys].gen;
  const size_t stride = group->layout.record_stride;

  if (!group->victims->has_dev_pool) {
    // Host victims enabled, device ring stays in-place (M_dev == 0).
    group->slot_promoting[slot] = true;
    ++host_pool.phys[host_phys].h2d_readers;
    MigrationTask task;
    task.group = group;
    task.slot = slot;
    task.expert = expert;
    task.generation =
        group->slot_generation[slot].load(std::memory_order_relaxed);
    task.dst_device =
        group->device_ring_dev + size_t{static_cast<uint32_t>(slot)} * stride;
    task.src_host =
        group->host_ring_host +
        size_t{static_cast<uint32_t>(host_phys)} * stride;
    task.bytes = group->h2d_bytes;
    task.host_phys = host_phys;
    task.host_gen = host_gen;
    task.dev_phys = slot;
    if (group->ready_dev != nullptr && group->read_tag_exact[slot]) {
      const uint32_t tag = group->read_tag[slot];
      task.publish = true;
      task.ready_table = group->ready_dev;
      task.ready_expected = MoeStreamReadyPack(tag, expert, 0u);
      task.ready_desired =
          MoeStreamReadyPack(tag, expert, static_cast<uint32_t>(slot) + 1u);
    }
    if (trace_ != nullptr) {
      task.enqueue_ns = MoeStreamMonotonicRawNs();
    }
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    if (!stop_transfer_.load(std::memory_order_acquire)) {
      pending_migrations_.push_back(std::move(task));
      transfer_cv_.notify_one();
    } else {
      group->slot_promoting[slot] = false;
      --host_pool.phys[host_phys].h2d_readers;
    }
    return;
  }

  Pool& dev_pool = group->victims->dev_pool;
  if (dev_pool.map[slot] >= 0) return;

  // Check VRAM victim hit first (zero H2D copy).
  int32_t q = dev_pool.TakeVictim(expert);
  if (q >= 0) {
    if (group->read_tag_exact[slot]) {
      dev_pool.phys[q].state = Pool::State::kBusy;
      dev_pool.phys[q].expert = expert;
      dev_pool.phys[q].logical = slot;
      dev_pool.phys[q].complete = true;
      group->slot_promoting[slot] = true;
      const uint32_t tag = group->read_tag[slot];
      MigrationTask task;
      task.group = group;
      task.slot = slot;
      task.expert = expert;
      task.generation =
          group->slot_generation[slot].load(std::memory_order_relaxed);
      task.bytes = 0;
      task.publish = true;
      task.ready_table = group->ready_dev;
      task.ready_expected = MoeStreamReadyPack(tag, expert, 0u);
      task.ready_desired =
          MoeStreamReadyPack(tag, expert, static_cast<uint32_t>(q) + 1u);
      task.dev_phys = q;
      task.is_victim_hit = true;
      if (trace_ != nullptr) {
        task.enqueue_ns = MoeStreamMonotonicRawNs();
      }
      std::lock_guard<std::mutex> lock(transfer_mutex_);
      if (!stop_transfer_.load(std::memory_order_acquire)) {
        pending_migrations_.push_back(std::move(task));
        transfer_cv_.notify_one();
        victim_vram_hits_.fetch_add(1, std::memory_order_relaxed);
      } else {
        group->slot_promoting[slot] = false;
        dev_pool.InsertVictimOrFree(q, expert);
      }
      return;
    }
    if (q == slot) {
      // Coalesced doorbells (unknown epoch), but physical == logical: publish
      // directly in the mailbox with zero H2D copy.
      dev_pool.FinishToMapped(q, slot, expert, /*complete=*/true);
      MoeStreamHostPublishDeviceSlot(group->mailbox_host,
                                     static_cast<uint32_t>(slot), expert);
      victim_vram_hits_.fetch_add(1, std::memory_order_relaxed);
      if (trace_ != nullptr) {
        MoeStreamTraceEvent event;
        event.type = MoeStreamTraceEventType::kDevicePublish;
        event.ts_ns = MoeStreamMonotonicRawNs();
        event.group = group->external_buffer_id;
        event.slot = slot;
        event.expert = expert;
        trace_->Record(event);
      }
      return;
    }
    // Cannot publish non-identity q without an exact epoch: preserve victim.
    dev_pool.InsertVictimOrFree(q, expert);
  }

  // VRAM victim miss: copy host_phys -> q.
  bool publish = false;
  if (group->read_tag_exact[slot]) {
    q = dev_pool.AllocateBusy(slot, expert, /*prefer_no_h2d_readers=*/false);
    publish = true;
  } else {
    // Coalesced doorbell: only promote if identity slot `slot` is available
    // (otherwise host tier serves via host_ready[slot]).
    if (!dev_pool.TakeSpecificForBusy(slot, slot, expert)) {
      return;
    }
    q = slot;
  }

  group->slot_promoting[slot] = true;
  ++host_pool.phys[host_phys].h2d_readers;
  MigrationTask task;
  task.group = group;
  task.slot = slot;
  task.expert = expert;
  task.generation =
      group->slot_generation[slot].load(std::memory_order_relaxed);
  task.dst_device =
      group->device_ring_dev + size_t{static_cast<uint32_t>(q)} * stride;
  task.src_host =
      group->host_ring_host +
      size_t{static_cast<uint32_t>(host_phys)} * stride;
  task.bytes = group->h2d_bytes;
  task.host_phys = host_phys;
  task.host_gen = host_gen;
  task.dev_phys = q;
  if (publish) {
    const uint32_t tag = group->read_tag[slot];
    task.publish = true;
    task.ready_table = group->ready_dev;
    task.ready_expected = MoeStreamReadyPack(tag, expert, 0u);
    task.ready_desired =
        MoeStreamReadyPack(tag, expert, static_cast<uint32_t>(q) + 1u);
  }
  if (trace_ != nullptr) {
    task.enqueue_ns = MoeStreamMonotonicRawNs();
  }
  std::lock_guard<std::mutex> lock(transfer_mutex_);
  if (!stop_transfer_.load(std::memory_order_acquire)) {
    pending_migrations_.push_back(std::move(task));
    transfer_cv_.notify_one();
  } else {
    group->slot_promoting[slot] = false;
    --host_pool.phys[host_phys].h2d_readers;
    dev_pool.AddToFree(q);
  }
}

void MoeStreamSession::ExecuteSlotActions(
    const std::shared_ptr<GroupState>& group,
    const std::vector<WindowSlotTable::Action>& actions) {
  if (group->victims == nullptr) {
    for (const auto& action : actions) {
      if (action.kind == WindowSlotTable::Action::kRead) {
        if (action.slot < 0 || action.slot >= group->window ||
            action.expert < 0 ||
            static_cast<uint32_t>(action.expert) >= group->layout.num_experts) {
          const uint32_t slot_u =
              action.slot < 0 ? 0u : static_cast<uint32_t>(action.slot);
          MoeStreamHostSetHostStatus(group->mailbox_host,
                                     kLiteRtNvidiaMoeStreamProtocol, slot_u);
          LatchError(kLiteRtStatusErrorRuntimeFailure,
                     "MoeStreamSession invalid slot/expert in read request: "
                     "group=" +
                         std::to_string(group->external_buffer_id) +
                         " slot=" + std::to_string(action.slot) +
                         " expert=" + std::to_string(action.expert));
          errors_.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        // Invariant I10: invalidate any in-flight promotion of this slot before
        // invalidating the mailbox and overwriting host ring bytes (I5).
        group->slot_generation[action.slot].fetch_add(
            1, std::memory_order_release);
        // The request that this record is read for: the one that the slot has
        // now, which is that of action.expert, also for a read that follows
        // one that was superseded.
        group->read_tag[action.slot] = group->slot_tag[action.slot];
        group->read_tag_exact[action.slot] = group->slot_tag_exact[action.slot];
        MoeStreamHostInvalidateSlot(group->mailbox_host,
                                    static_cast<uint32_t>(action.slot));
        prefetches_.fetch_add(1, std::memory_order_relaxed);
        void* dst = group->host_ring_host +
                    size_t{static_cast<uint32_t>(action.slot)} *
                        group->layout.record_stride;
        const uint32_t group_id = group->external_buffer_id;
        const int slot = action.slot;
        const int32_t expert = action.expert;
        StartRecordRead(
            group->source.get(), group_id, slot, expert, dst, group->read_bytes,
            [this, group, group_id, slot, expert](LiteRtStatus status) {
              PushCompletion(Completion{Completion::kReadDone, group_id, slot,
                                        expert, /*generation=*/0u, status});
            });
      }
    }
    return;
  }

  // Victim-cache path (§5.3): two passes over all kRead actions so an expert
  // leaving one slot and entering another in one doorbell is a hit.
  std::vector<WindowSlotTable::Action> reads;
  reads.reserve(actions.size());
  for (const auto& action : actions) {
    if (action.kind != WindowSlotTable::Action::kRead) continue;
    if (action.slot < 0 || action.slot >= group->window || action.expert < 0 ||
        static_cast<uint32_t>(action.expert) >= group->layout.num_experts) {
      const uint32_t slot_u =
          action.slot < 0 ? 0u : static_cast<uint32_t>(action.slot);
      MoeStreamHostSetHostStatus(group->mailbox_host,
                                 kLiteRtNvidiaMoeStreamProtocol, slot_u);
      LatchError(kLiteRtStatusErrorRuntimeFailure,
                 "MoeStreamSession invalid slot/expert in read request: "
                 "group=" +
                     std::to_string(group->external_buffer_id) +
                     " slot=" + std::to_string(action.slot) +
                     " expert=" + std::to_string(action.expert));
      errors_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    reads.push_back(action);
  }
  if (reads.empty()) return;

  GroupState::VictimPool& host_pool = group->victims->host_pool;
  // Pass 1: release every changed slot before mapping or allocating any.
  for (const auto& action : reads) {
    const int s = action.slot;
    group->slot_generation[s].fetch_add(1, std::memory_order_release);
    group->read_tag[s] = group->slot_tag[s];
    group->read_tag_exact[s] = group->slot_tag_exact[s];
    // H6: clear host_ready[s] before mailbox invalidation + fence so no kernel
    // can acquire the slot before its physical buffer becomes a victim.
    MoeStreamHostClearHostReady(group->host_ready_host,
                                static_cast<uint32_t>(s));
    MoeStreamHostInvalidateSlot(group->mailbox_host, static_cast<uint32_t>(s));
    host_pool.ReleaseMapped(s);
    if (group->victims->has_dev_pool) {
      group->victims->dev_pool.ReleaseMapped(s);
    }
  }

  // Pass 2a: claim host victim hits first so an earlier miss in the same
  // doorbell cannot evict a victim needed by a later slot in this doorbell.
  std::vector<int> host_hit_slots;
  std::vector<WindowSlotTable::Action> host_misses;
  host_hit_slots.reserve(reads.size());
  host_misses.reserve(reads.size());
  for (const auto& action : reads) {
    const int s = action.slot;
    const int32_t expert = action.expert;
    const int32_t p = host_pool.TakeVictim(expert);
    if (p < 0) {
      host_misses.push_back(action);
      continue;
    }
    host_pool.FinishToMapped(p, s, expert, /*complete=*/true);
    victim_host_hits_.fetch_add(1, std::memory_order_relaxed);
    bool publish_host = false;
    const auto follow_up =
        group->slot_table.OnReadDone(s, expert, /*ok=*/true, &publish_host);
    assert(follow_up.empty());
    static_cast<void>(follow_up);
    if (publish_host) {
      MoeStreamHostPublishHostReady(group->host_ready_host,
                                    static_cast<uint32_t>(s), expert,
                                    static_cast<uint32_t>(p));
      if (p == s) {
        MoeStreamHostPublishHostSlot(group->mailbox_host,
                                     static_cast<uint32_t>(s), expert);
      }
      if (trace_ != nullptr) {
        MoeStreamTraceEvent event;
        event.type = MoeStreamTraceEventType::kHostPublish;
        event.ts_ns = MoeStreamMonotonicRawNs();
        event.group = group->external_buffer_id;
        event.slot = s;
        event.expert = expert;
        trace_->Record(event);
      }
      host_hit_slots.push_back(s);
    }
  }

  // Pass 2b: allocate host slots and start storage reads for misses.
  const uint32_t group_id = group->external_buffer_id;
  for (const auto& action : host_misses) {
    const int s = action.slot;
    const int32_t expert = action.expert;
    const int32_t p =
        host_pool.AllocateBusy(s, expert, /*prefer_no_h2d_readers=*/true);
    const uint64_t host_gen = host_pool.phys[p].gen;
    prefetches_.fetch_add(1, std::memory_order_relaxed);
    void* dst = group->host_ring_host +
                size_t{static_cast<uint32_t>(p)} * group->layout.record_stride;
    StartRecordRead(
        group->source.get(), group_id, s, expert, dst, group->read_bytes,
        [this, group, group_id, s, expert, p, host_gen](LiteRtStatus status) {
          Completion comp;
          comp.kind = Completion::kReadDone;
          comp.external_buffer_id = group_id;
          comp.slot = s;
          comp.expert = expert;
          comp.status = status;
          comp.host_phys = p;
          comp.host_gen = host_gen;
          PushCompletion(std::move(comp));
        });
  }

  // Pass 2c: promote host victim hits to device (VRAM victim hits before VRAM
  // misses so a miss cannot evict another slot's VRAM hit in one doorbell).
  if (group->victims->has_dev_pool && host_hit_slots.size() > 1) {
    const auto& dev_victims = group->victims->dev_pool.victim_by_expert;
    std::stable_partition(host_hit_slots.begin(), host_hit_slots.end(),
                          [&](int s) {
                            const int32_t e = group->slot_table.host_id(s);
                            return e >= 0 &&
                                   dev_victims.find(e) != dev_victims.end();
                          });
  }
  for (const int s : host_hit_slots) {
    MaybePromoteSlot(group, s);
  }
}

void MoeStreamSession::ServePoolDoorbell(
    const std::shared_ptr<PoolGroupState>& pool, uint32_t request_seq) {
  const uint32_t count = MoePoolHostLoadCount(pool->mailbox_host);
  const int32_t experts = pool->spec.experts;
  const int32_t pool_slots = pool->pool_slots;
  const auto fail_protocol = [&](uint32_t bad_expert, std::string msg) {
    MoePoolHostSetHostStatus(pool->mailbox_host, kLiteRtNvidiaMoeStreamProtocol,
                             bad_expert);
    LatchError(kLiteRtStatusErrorRuntimeFailure, std::move(msg));
    errors_.fetch_add(1, std::memory_order_relaxed);
    MoePoolHostStoreAckSeq(pool->mailbox_host, request_seq);
  };
  if (count == 0u || count > LITERT_NVIDIA_MOE_POOL_MAX_IDS) {
    fail_protocol(0u, "MoeStreamSession pool invalid count=" +
                          std::to_string(count) + " on group=" +
                          std::to_string(pool->spec.external_buffer_id));
    return;
  }

  std::fill(pool->protected_mask.begin(), pool->protected_mask.end(),
            uint8_t{0});
  std::vector<int32_t> missing_ids;
  uint32_t unique_listed = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const int32_t id = MoePoolHostLoadId(pool->mailbox_host, i);
    if (id < 0 || id >= experts) {
      fail_protocol(id < 0 ? 0u : static_cast<uint32_t>(id),
                    "MoeStreamSession pool invalid expert id=" +
                        std::to_string(id) + " on group=" +
                        std::to_string(pool->spec.external_buffer_id));
      return;
    }
    if (pool->protected_mask[static_cast<size_t>(id)] != 0u) continue;
    pool->protected_mask[static_cast<size_t>(id)] = 1u;
    ++unique_listed;
    const int32_t existing_slot = pool->host_pool_slot[static_cast<size_t>(id)];
    if (existing_slot >= 0) {
      pool->slot_age[static_cast<size_t>(existing_slot)] = ++pool->lru_clock;
      pool->pool_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      missing_ids.push_back(id);
    }
  }
  if (unique_listed > static_cast<uint32_t>(pool_slots)) {
    fail_protocol(static_cast<uint32_t>(missing_ids.empty() ? 0 : missing_ids[0]),
                  "MoeStreamSession pool listed " +
                      std::to_string(unique_listed) +
                      " unique experts exceeding pool_slots=" +
                      std::to_string(pool_slots) + " on group=" +
                      std::to_string(pool->spec.external_buffer_id));
    return;
  }
  if (missing_ids.empty()) {
    MOE_STREAM_FENCE();
    MoePoolHostStoreAckSeq(pool->mailbox_host, request_seq);
    return;
  }

  // Assign slots for all missing experts, evicting ONLY pool entries that are
  // NOT listed in ids[0..count), and revoking their pool_slot entries before
  // any storage read overwrites the slot (§7 step 4).
  std::vector<std::pair<int32_t, int32_t>> assignments;
  assignments.reserve(missing_ids.size());
  for (const int32_t e : missing_ids) {
    int32_t victim = -1;
    uint64_t oldest_age = std::numeric_limits<uint64_t>::max();
    for (int32_t s = 0; s < pool_slots; ++s) {
      const int32_t owner = pool->slot_owner[static_cast<size_t>(s)];
      if (owner < 0) {
        victim = s;
        break;
      }
      if (pool->protected_mask[static_cast<size_t>(owner)] != 0u) continue;
      if (victim < 0 || pool->slot_age[static_cast<size_t>(s)] < oldest_age) {
        oldest_age = pool->slot_age[static_cast<size_t>(s)];
        victim = s;
      }
    }
    if (victim < 0) {
      fail_protocol(static_cast<uint32_t>(e),
                    "MoeStreamSession pool could not find unprotected victim "
                    "slot on group=" +
                        std::to_string(pool->spec.external_buffer_id));
      return;
    }
    const int32_t evicted = pool->slot_owner[static_cast<size_t>(victim)];
    if (evicted >= 0) {
      pool->host_pool_slot[static_cast<size_t>(evicted)] = -1;
      MoePoolHostStoreSlot(pool->pool_slot_host, evicted, -1);
    }
    pool->slot_owner[static_cast<size_t>(victim)] = e;
    pool->slot_age[static_cast<size_t>(victim)] = ++pool->lru_clock;
    assignments.emplace_back(e, victim);
  }
  MOE_STREAM_FENCE();

  pool->serving_doorbell = true;
  pool->active_request_seq = request_seq;
  pool->pending_reads = static_cast<uint32_t>(assignments.size());
  const uint32_t group_id = pool->spec.external_buffer_id;
  for (const auto& [expert, slot] : assignments) {
    prefetches_.fetch_add(1, std::memory_order_relaxed);
    uint8_t* dst = pool->pool_records_host +
                   static_cast<size_t>(slot) *
                       static_cast<size_t>(pool->format.pool_slot_stride);
    // All of the record: the layout that the source of a pool has is not that
    // of its records, and says nothing about how much of one is payload.
    StartRecordRead(
        pool->source.get(), group_id, slot, expert, dst, /*read_bytes=*/0u,
        [this, pool, group_id, slot, expert, request_seq,
         dst](LiteRtStatus status) {
          if (status == kLiteRtStatusOk &&
              !ConvertPoolRecordInPlace(pool->spec, pool->format, dst)) {
            status = kLiteRtStatusErrorInvalidArgument;
          }
          PushCompletion(Completion{Completion::kPoolReadDone, group_id, slot,
                                    expert, /*generation=*/0u, status,
                                    request_seq});
        });
  }
}

void MoeStreamSession::HandleCompletion(
    const Completion& c,
    std::unordered_map<uint32_t, std::shared_ptr<GroupState>>& server_groups,
    std::unordered_map<uint32_t, std::shared_ptr<PoolGroupState>>&
        server_pool_groups) {
  if (c.kind == Completion::kCacheDone) {
    c.cache_done();
    return;
  }
  if (c.kind == Completion::kPoolReadDone) {
    auto pit = server_pool_groups.find(c.external_buffer_id);
    if (pit == server_pool_groups.end()) return;
    const std::shared_ptr<PoolGroupState>& pool = pit->second;
    if (!pool->serving_doorbell || c.request_seq != pool->active_request_seq) {
      return;
    }
    if (c.status == kLiteRtStatusOk) {
      pool->host_pool_slot[static_cast<size_t>(c.expert)] = c.slot;
      MoePoolHostStoreSlot(pool->pool_slot_host, c.expert, c.slot);
      pool->pool_misses.fetch_add(1, std::memory_order_relaxed);
    } else {
      if (c.slot >= 0 && c.slot < pool->pool_slots &&
          pool->slot_owner[static_cast<size_t>(c.slot)] == c.expert) {
        pool->slot_owner[static_cast<size_t>(c.slot)] = -1;
      }
      if (c.status != kLiteRtStatusCancelled) {
        const uint32_t err_code =
            (c.status == kLiteRtStatusErrorInvalidArgument)
                ? kLiteRtNvidiaMoeStreamBadRecord
                : kLiteRtNvidiaMoeStreamIoError;
        MoePoolHostSetHostStatus(pool->mailbox_host, err_code,
                                 static_cast<uint32_t>(c.expert));
        LatchError(kLiteRtStatusErrorFileIO,
                   "MoeStreamSession pool read failed (" +
                       std::string(StreamErrorName(err_code)) + ") on group=" +
                       std::to_string(pool->spec.external_buffer_id) +
                       " expert=" + std::to_string(c.expert));
        errors_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (pool->pending_reads > 0u) {
      --pool->pending_reads;
    }
    if (pool->pending_reads == 0u) {
      pool->serving_doorbell = false;
      MOE_STREAM_FENCE();
      MoePoolHostStoreAckSeq(pool->mailbox_host, pool->active_request_seq);
    }
    return;
  }

  auto it = server_groups.find(c.external_buffer_id);
  if (it == server_groups.end()) return;
  const std::shared_ptr<GroupState>& group = it->second;
  const bool nvtx = NvtxRangesOn(debug_);

  if (c.kind == Completion::kReadDone) {
    if (c.status == kLiteRtStatusCancelled) {
      if (group->victims != nullptr && c.host_phys >= 0) {
        group->victims->host_pool.AddToFree(c.host_phys);
      }
      CheckVictimInvariants(*group);
      return;
    }
    ScopedNvtxRange nvtx_range(nvtx, "moe_stream::read_done");
    const bool ok = (c.status == kLiteRtStatusOk);
    bool publish_host = false;
    const auto follow_up =
        group->slot_table.OnReadDone(c.slot, c.expert, ok, &publish_host);
    if (!ok) {
      if (group->victims != nullptr && c.host_phys >= 0) {
        group->victims->host_pool.AddToFree(c.host_phys);
      }
      const uint32_t err_code = (c.status == kLiteRtStatusErrorInvalidArgument)
                                    ? kLiteRtNvidiaMoeStreamBadRecord
                                    : kLiteRtNvidiaMoeStreamIoError;
      MoeStreamHostSetHostStatus(group->mailbox_host, err_code,
                                 static_cast<uint32_t>(c.slot));
      LatchError(kLiteRtStatusErrorFileIO,
                 "MoeStreamSession read failed (" +
                     std::string(StreamErrorName(err_code)) +
                     ") on group=" + std::to_string(group->external_buffer_id) +
                     " slot=" + std::to_string(c.slot) +
                     " expert=" + std::to_string(c.expert));
      errors_.fetch_add(1, std::memory_order_relaxed);
      CheckVictimInvariants(*group);
      return;
    }
    if (publish_host) {
      // Invariant I2, I5, I10: publish host slot as soon as read bytes are
      // ready, then queue optional device promotion without blocking future
      // reads on this slot.
      if (group->victims != nullptr) {
        const int32_t p = c.host_phys;
        assert(p >= 0);
        group->victims->host_pool.FinishToMapped(p, c.slot, c.expert,
                                                 /*complete=*/true);
        MoeStreamHostPublishHostReady(group->host_ready_host,
                                      static_cast<uint32_t>(c.slot), c.expert,
                                      static_cast<uint32_t>(p));
        if (p == c.slot) {
          MoeStreamHostPublishHostSlot(group->mailbox_host,
                                       static_cast<uint32_t>(c.slot), c.expert);
        }
      } else {
        MoeStreamHostPublishHostSlot(group->mailbox_host,
                                     static_cast<uint32_t>(c.slot), c.expert);
      }
      if (trace_ != nullptr) {
        MoeStreamTraceEvent event;
        event.type = MoeStreamTraceEventType::kHostPublish;
        event.ts_ns = MoeStreamMonotonicRawNs();
        event.group = group->external_buffer_id;
        event.slot = c.slot;
        event.expert = c.expert;
        trace_->Record(event);
      }
      MaybePromoteSlot(group, c.slot);
    } else if (group->victims != nullptr && c.host_phys >= 0) {
      // Superseded read completed cleanly: preserve as a victim (V1-safe).
      group->victims->host_pool.InsertVictimOrFree(c.host_phys, c.expert);
    }
    if (!follow_up.empty()) {
      ExecuteSlotActions(group, follow_up);
    }
    CheckVictimInvariants(*group);
  } else {
    // kMigrateDone (Invariant I10).
    if (c.slot < 0 || c.slot >= group->window) return;
    ScopedNvtxRange nvtx_range(nvtx, "moe_stream::migrate_done");
    group->slot_promoting[c.slot] = false;
    if (group->victims == nullptr) {
      if (c.generation ==
          group->slot_generation[c.slot].load(std::memory_order_relaxed)) {
        if (c.status == kLiteRtStatusOk) {
          MoeStreamHostPublishDeviceSlot(group->mailbox_host,
                                         static_cast<uint32_t>(c.slot),
                                         c.expert);
          // The bytes first: a reader that sees the copy counted finds its
          // bytes counted too.
          h2d_bytes_.fetch_add(c.bytes, std::memory_order_relaxed);
          h2d_copies_.fetch_add(1, std::memory_order_relaxed);
          if (trace_ != nullptr) {
            MoeStreamTraceEvent event;
            event.type = MoeStreamTraceEventType::kDevicePublish;
            event.ts_ns = MoeStreamMonotonicRawNs();
            event.group = group->external_buffer_id;
            event.slot = c.slot;
            event.expert = c.expert;
            trace_->Record(event);
          }
        }
        // Failed promotion stays on the host ring (no retry).
      } else {
        // Stale promotion: never publish torn bytes; promote whatever complete
        // host record currently occupies this slot, if any.
        MaybePromoteSlot(group, c.slot);
      }
      return;
    }

    GroupState::VictimPool& host_pool = group->victims->host_pool;
    if (!c.is_victim_hit && c.host_phys >= 0) {
      assert(host_pool.phys[c.host_phys].h2d_readers > 0u);
      --host_pool.phys[c.host_phys].h2d_readers;
    }
    const bool current =
        c.generation ==
        group->slot_generation[c.slot].load(std::memory_order_relaxed);
    if (!group->victims->has_dev_pool) {
      if (current) {
        if (c.status == kLiteRtStatusOk) {
          MoeStreamHostPublishDeviceSlot(group->mailbox_host,
                                         static_cast<uint32_t>(c.slot),
                                         c.expert);
          h2d_bytes_.fetch_add(c.bytes, std::memory_order_relaxed);
          h2d_copies_.fetch_add(1, std::memory_order_relaxed);
          if (trace_ != nullptr) {
            MoeStreamTraceEvent event;
            event.type = MoeStreamTraceEventType::kDevicePublish;
            event.ts_ns = MoeStreamMonotonicRawNs();
            event.group = group->external_buffer_id;
            event.slot = c.slot;
            event.expert = c.expert;
            trace_->Record(event);
          }
        }
      } else {
        MaybePromoteSlot(group, c.slot);
      }
      CheckVictimInvariants(*group);
      return;
    }

    GroupState::VictimPool& dev_pool = group->victims->dev_pool;
    const int32_t q = c.dev_phys;
    assert(q >= 0 && q < dev_pool.capacity);
    assert(dev_pool.phys[q].state == GroupState::VictimPool::State::kBusy);
    if (current) {
      if (c.status == kLiteRtStatusOk) {
        dev_pool.FinishToMapped(q, c.slot, c.expert, /*complete=*/true);
        if (q == c.slot) {
          MoeStreamHostPublishDeviceSlot(group->mailbox_host,
                                         static_cast<uint32_t>(c.slot),
                                         c.expert);
        }
        if (!c.is_victim_hit) {
          h2d_bytes_.fetch_add(c.bytes, std::memory_order_relaxed);
          h2d_copies_.fetch_add(1, std::memory_order_relaxed);
        }
        if (trace_ != nullptr) {
          MoeStreamTraceEvent event;
          event.type = MoeStreamTraceEventType::kDevicePublish;
          event.ts_ns = MoeStreamMonotonicRawNs();
          event.group = group->external_buffer_id;
          event.slot = c.slot;
          event.expert = c.expert;
          trace_->Record(event);
        }
      } else if (c.status == kLiteRtStatusCancelled) {
        if (c.is_victim_hit) {
          dev_pool.InsertVictimOrFree(q, c.expert);
        } else {
          dev_pool.AddToFree(q);
        }
      } else {
        // H3: publication may or may not have landed on error, so reserve q
        // as kMapped(slot) until the server samples a later want for c.slot.
        dev_pool.FinishToMapped(q, c.slot, c.expert,
                                /*complete=*/c.is_victim_hit);
      }
    } else {
      if (c.is_victim_hit) {
        dev_pool.InsertVictimOrFree(q, c.expert);
      } else if (c.status == kLiteRtStatusOk && c.host_phys >= 0 &&
                 host_pool.phys[c.host_phys].gen == c.host_gen) {
        // Untorn copy: safe to retain as a VRAM victim (V1-safe).
        dev_pool.InsertVictimOrFree(q, c.expert);
      } else {
        dev_pool.AddToFree(q);
      }
      MaybePromoteSlot(group, c.slot);
    }
    CheckVictimInvariants(*group);
  }
}

void MoeStreamSession::ServerLoop() {
  {
    std::lock_guard<std::mutex> lock(server_id_mutex_);
    server_thread_id_ = std::this_thread::get_id();
    server_started_ = true;
  }
  server_id_cv_.notify_all();

  std::unordered_map<uint32_t, std::shared_ptr<GroupState>> server_groups;
  std::vector<std::shared_ptr<GroupState>> server_group_list;
  std::unordered_map<uint32_t, std::shared_ptr<PoolGroupState>>
      server_pool_groups;
  std::vector<std::shared_ptr<PoolGroupState>> server_pool_list;
  std::vector<CacheGroupHandle> server_caches;
  const auto update_cache = [](const CacheGroupHandle& cache, uint32_t ticks,
                               uint32_t stale) {
    auto* m = cache.host_mailbox();
    MoeStreamStoreReleaseU32(&m->wait_timeout_ticks, ticks);
    MoeStreamStoreReleaseU32(&m->stale_poll_limit, stale);
  };
  const auto tick_cache = [](const CacheGroupHandle& cache) {
    auto* beat = &cache.host_mailbox()->heartbeat;
    MoeStreamStoreReleaseU32(beat, MoeStreamLoadRelaxedU32(beat) + 1);
  };

  auto last_heartbeat = steady_clock::now();
  auto last_activity = last_heartbeat;
  const bool nvtx = NvtxRangesOn(debug_);

  while (!stop_server_.load(std::memory_order_acquire)) {
    if (paused_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(pause_mutex_);
      pause_cv_.wait(lock, [this] {
        return !paused_.load(std::memory_order_acquire) ||
               stop_server_.load(std::memory_order_acquire);
      });
      last_heartbeat = steady_clock::now();
      last_activity = last_heartbeat;
      continue;
    }

    bool did_work = false;

    // 1. Ingest newly attached groups.
    if (has_new_groups_.load(std::memory_order_acquire)) {
      std::vector<std::shared_ptr<GroupState>> incoming;
      std::vector<std::shared_ptr<PoolGroupState>> incoming_pools;
      std::vector<CacheGroupHandle> incoming_caches;
      {
        std::lock_guard<std::mutex> lock(new_groups_mutex_);
        incoming.swap(pending_new_groups_);
        incoming_pools.swap(pending_new_pool_groups_);
        incoming_caches.swap(pending_new_cache_groups_);
        has_new_groups_.store(false, std::memory_order_release);
      }
      const uint32_t ticks =
          wait_timeout_ticks_.load(std::memory_order_acquire);
      const uint32_t stale = stale_poll_limit_.load(std::memory_order_acquire);
      for (auto& cache : incoming_caches) {
        did_work = true;
        update_cache(cache, ticks, stale);
        tick_cache(cache);
        server_caches.push_back(cache);
      }
      for (auto& g : incoming) {
        did_work = true;
        server_groups.emplace(g->external_buffer_id, g);
        server_group_list.push_back(g);
        MoeStreamHostUpdateTiming(g->mailbox_host, ticks, stale);
        // What the device wants of each slot, as the mailbox has it now. A
        // doorbell that says which one slot it changed updates one entry;
        // any other doorbell reads them all again.
        for (int s = 0; s < g->window; ++s) {
          g->scratch_want[s] = MoeStreamHostLoadWantId(
              g->mailbox_host, static_cast<uint32_t>(s));
          // What the mailbox was created with, which is request 0 of the
          // ready table: not what it has now, which a device that posted
          // before this thread got here has changed already, with a
          // doorbell that this thread has yet to see.
          g->observed_want[s] =
              config_.prefetch_initial_window ? g->initial_ids[s] : -1;
        }
        if (config_.prefetch_initial_window) {
          const auto actions = g->slot_table.Want(g->initial_ids.data());
          g->table_hits.store(g->slot_table.hits(), std::memory_order_relaxed);
          g->table_misses.store(g->slot_table.misses(),
                                std::memory_order_relaxed);
          g->table_reselect_hits.store(g->slot_table.reselect_hits(),
                                       std::memory_order_relaxed);
          ExecuteSlotActions(g, actions);
          CheckVictimInvariants(*g);
        }
        MoeStreamHostIncrementHeartbeat(g->mailbox_host);
      }
      for (auto& p : incoming_pools) {
        did_work = true;
        server_pool_groups.emplace(p->spec.external_buffer_id, p);
        server_pool_list.push_back(p);
        MoePoolHostUpdateTiming(p->mailbox_host, ticks, stale);
        MoePoolHostIncrementHeartbeat(p->mailbox_host);
      }
      {
        std::lock_guard<std::mutex> lock(new_groups_mutex_);
        for (auto& cache : incoming_caches) {
          cache.MarkIngested();
        }
        for (auto& g : incoming) {
          g->ingested.store(true, std::memory_order_release);
        }
        for (auto& p : incoming_pools) {
          p->ingested.store(true, std::memory_order_release);
        }
      }
      attach_cv_.notify_all();
    }

    // 2. Apply any pending dynamic timing or calibration update.
    if (timing_dirty_.exchange(false, std::memory_order_acq_rel)) {
      const uint32_t ticks =
          wait_timeout_ticks_.load(std::memory_order_acquire);
      const uint32_t stale = stale_poll_limit_.load(std::memory_order_acquire);
      for (const auto& cache : server_caches) update_cache(cache, ticks, stale);
      for (const auto& g : server_group_list) {
        MoeStreamHostUpdateTiming(g->mailbox_host, ticks, stale);
      }
      for (const auto& p : server_pool_list) {
        MoePoolHostUpdateTiming(p->mailbox_host, ticks, stale);
      }
    }

    // 3. Increment heartbeat every heartbeat_period_us.
    const auto now = steady_clock::now();
    const int32_t hb_us = heartbeat_period_us_.load(std::memory_order_relaxed);
    if (duration_cast<microseconds>(now - last_heartbeat).count() >= hb_us) {
      last_heartbeat = now;
      for (const auto& cache : server_caches) tick_cache(cache);
      for (const auto& g : server_group_list) {
        MoeStreamHostIncrementHeartbeat(g->mailbox_host);
      }
      for (const auto& p : server_pool_list) {
        MoePoolHostIncrementHeartbeat(p->mailbox_host);
      }
    }

    // 4. Poll request_seq on every attached group.
    bool has_polling_in_flight = false;
    for (const auto& cache : server_caches) {
      if (cache.Serve(&has_polling_in_flight)) did_work = true;
    }
    for (const auto& g : server_group_list) {
      const uint32_t req = MoeStreamHostLoadRequestSeq(g->mailbox_host);
      if (req != g->last_request_seq) {
        did_work = true;
        ScopedNvtxRange nvtx_range(nvtx, "moe_stream::doorbell");
        const uint64_t seen_ns =
            trace_ != nullptr ? MoeStreamMonotonicRawNs() : 0;
        const uint32_t previous_req = g->last_request_seq;
        g->last_request_seq = req;
        const int k = g->window;
        // If this is the one doorbell since the last look and its hint says
        // that it changed one slot, the wanted ids are those of the last look
        // but for that slot. The hint was stored before the sequence number
        // that was just loaded, so it is that of this doorbell or of a later
        // one, which names another sequence number. Whenever the hint is not
        // exactly that, every wanted id is read: the hint only ever saves
        // loads.
        const int32_t hinted_slot =
            req == previous_req + 1u
                ? MoeStreamHintedSlot(
                      MoeStreamLoadRelaxedU32(
                          &g->mailbox_host->changed_slot_hint),
                      req, static_cast<uint32_t>(k))
                : -1;
        if (hinted_slot >= 0) {
          g->scratch_want[hinted_slot] = MoeStreamHostLoadWantId(
              g->mailbox_host, static_cast<uint32_t>(hinted_slot));
          hinted_doorbells_.fetch_add(1, std::memory_order_relaxed);
          if (g->ready_dev != nullptr) {
            g->ObserveWant(hinted_slot, req, /*exact=*/true);
          }
        } else {
          for (int s = 0; s < k; ++s) {
            g->scratch_want[s] = MoeStreamHostLoadWantId(
                g->mailbox_host, static_cast<uint32_t>(s));
          }
          if (g->ready_dev != nullptr) {
            // A wanted id that changed was announced by this doorbell if no
            // other was rung since the last look. After several, which one
            // it was is not known.
            const bool exact = req == previous_req + 1u;
            for (int s = 0; s < k; ++s) {
              g->ObserveWant(s, req, exact);
            }
          }
        }
        const auto actions = g->slot_table.Want(g->scratch_want.data());
        g->table_hits.store(g->slot_table.hits(), std::memory_order_relaxed);
        g->table_misses.store(g->slot_table.misses(),
                              std::memory_order_relaxed);
        g->table_reselect_hits.store(g->slot_table.reselect_hits(),
                                     std::memory_order_relaxed);
        ExecuteSlotActions(g, actions);
        CheckVictimInvariants(*g);
        MoeStreamHostStoreServedSeq(g->mailbox_host, req);
        if (trace_ != nullptr) {
          MoeStreamTraceEvent event;
          event.type = MoeStreamTraceEventType::kDoorbellSeen;
          event.ts_ns = seen_ns;
          event.group = g->external_buffer_id;
          event.seq = req;
          event.step = MoeStreamLoadRelaxedU32(&g->mailbox_host->device_step);
          event.num_actions = static_cast<uint32_t>(actions.size());
          trace_->Record(event);
        }
      }
    }
    for (const auto& p : server_pool_list) {
      if (p->serving_doorbell) continue;
      const uint32_t req = MoePoolHostLoadRequestSeq(p->mailbox_host);
      if (req != p->last_request_seq) {
        did_work = true;
        p->last_request_seq = req;
        ServePoolDoorbell(p, req);
      }
    }

    // 4b. Submit queued async reads and reap completions on polling sources.
    for (const auto& g : server_group_list) {
      if (g->source->PollCompletions() > 0u) {
        did_work = true;
      }
      if (g->source->in_flight() > 0u) {
        has_polling_in_flight = true;
      }
    }

    // 5. Drain completions from reader threads and transfer thread.
    if (has_completions_.load(std::memory_order_acquire)) {
      std::vector<Completion> batch;
      {
        std::lock_guard<std::mutex> lock(completion_mutex_);
        batch.swap(completion_queue_);
        has_completions_.store(false, std::memory_order_release);
      }
      for (const auto& c : batch) {
        did_work = true;
        HandleCompletion(c, server_groups, server_pool_groups);
      }
    }

    // 6. Idle policy (§6.4): look again at once while there was work
    // recently, else sleep. With a server spin the thread pauses between its
    // looks, for that long after the last work; without one it yields, for
    // 2 ms. A polling source with requests in flight counts as activity so the
    // server never sleeps while an async read is out.
    if (did_work) {
      last_activity = steady_clock::now();
    } else if (has_polling_in_flight) {
      last_activity = steady_clock::now();
      CpuRelax();
    } else {
      const auto idle_us =
          duration_cast<microseconds>(steady_clock::now() - last_activity)
              .count();
      const int64_t spin_us = debug_.server_spin_us;
      if (idle_us >= (spin_us > 0 ? spin_us : 2000)) {
        const int64_t sleep_us = std::min<int64_t>(
            100, std::max<int64_t>(10, static_cast<int64_t>(hb_us) / 2));
        std::this_thread::sleep_for(microseconds(sleep_us));
      } else if (spin_us > 0) {
        CpuRelax();
      } else {
        std::this_thread::yield();
      }
    }
  }
}

void MoeStreamSession::TransferLoop() {
  auto init_status = backend_->InitTransferThread();
  {
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    if (!init_status) {
      transfer_init_status_ = init_status.Error().Status();
      transfer_init_error_ = init_status.Error().Message();
    }
    transfer_init_done_ = true;
  }
  transfer_init_cv_.notify_all();
  if (!init_status) return;

  std::vector<InFlightMigration> in_flight;
  const bool nvtx = NvtxRangesOn(debug_);
  // With the fast poll: when a copy last started or completed, and how long
  // the thread sleeps next once it sleeps between its looks at the copies.
  const bool fast_poll = debug_.fast_h2d_poll;
  auto last_h2d_activity = steady_clock::now();
  microseconds poll_sleep = kH2dPollMinSleep;
  const auto note_h2d_activity = [&] {
    last_h2d_activity = steady_clock::now();
    poll_sleep = kH2dPollMinSleep;
  };

  // The span of one copy in the trace: from just before it was started until
  // it was found complete, or failed with `status`.
  const auto trace_transfer = [this](const GroupState& group, int slot,
                                     int32_t expert, size_t bytes,
                                     uint64_t start_ns, LiteRtStatus status) {
    MoeStreamTraceEvent event;
    event.type = MoeStreamTraceEventType::kH2dTransfer;
    event.ts_ns = start_ns;
    event.dur_ns = MoeStreamMonotonicRawNs() - start_ns;
    event.group = group.external_buffer_id;
    event.slot = slot;
    event.expert = expert;
    event.bytes = bytes;
    event.payload_bytes = group.layout.payload_bytes();
    event.record_stride = group.layout.record_stride;
    event.status = static_cast<int32_t>(status);
    trace_->Record(event);
  };

  for (;;) {
    std::deque<MigrationTask> to_start;
    std::shared_ptr<void> calib_owner;
    const void* calib_hb_dev = nullptr;
    volatile uint32_t* calib_hstat_host = nullptr;
    volatile uint32_t* calib_stale_host = nullptr;
    {
      std::unique_lock<std::mutex> lock(transfer_mutex_);
      if (in_flight.empty() && pending_migrations_.empty() &&
          calibration_owner_ == nullptr &&
          !stop_transfer_.load(std::memory_order_acquire)) {
        transfer_cv_.wait(lock, [this] {
          return !pending_migrations_.empty() ||
                 calibration_owner_ != nullptr ||
                 stop_transfer_.load(std::memory_order_acquire);
        });
      }
      if (stop_transfer_.load(std::memory_order_acquire)) break;
      to_start.swap(pending_migrations_);
      calib_owner = std::move(calibration_owner_);
      calib_hb_dev = calibration_heartbeat_dev_;
      calib_hstat_host = calibration_host_status_host_;
      calib_stale_host = calibration_stale_limit_host_;
      calibration_heartbeat_dev_ = nullptr;
      calibration_host_status_host_ = nullptr;
      calibration_stale_limit_host_ = nullptr;
    }

    // One-time stale_poll_limit calibration on the transfer stream (§6.3).
    if (calib_owner != nullptr && calib_hb_dev != nullptr &&
        !stop_transfer_.load(std::memory_order_acquire)) {
      uint32_t measured_ticks = 0u;
      auto polls_or = backend_->CalibrateHeartbeatPolls(
          calib_hb_dev, kCalibrationTargetTicks, kCalibrationMaxPolls,
          &measured_ticks);
      if (polls_or && *polls_or > 0u &&
          MoeStreamLoadAcquireU32(calib_hstat_host) == 0u) {
        const uint32_t ticks_elapsed = std::max<uint32_t>(1u, measured_ticks);
        const uint64_t polls_per_tick =
            std::max<uint64_t>(1ull, uint64_t{*polls_or} / ticks_elapsed);
        const uint64_t limit = std::clamp<uint64_t>(
            polls_per_tick * kStalePollMultiplierTicks, kMinStalePollLimit,
            kMaxStalePollLimit);
        stale_poll_limit_.store(static_cast<uint32_t>(limit),
                                std::memory_order_release);
        MoeStreamStoreReleaseU32(calib_stale_host, static_cast<uint32_t>(limit));
        last_calibration_polls_.store(*polls_or, std::memory_order_release);
        calibration_ran_.store(true, std::memory_order_release);
        timing_dirty_.store(true, std::memory_order_release);
      }
      {
        std::lock_guard<std::mutex> lock(calibration_mutex_);
        calibration_done_ = true;
      }
      calibration_cv_.notify_all();
    }

    // Start any newly queued H2D migrations.
    for (auto& task : to_start) {
      if (stop_transfer_.load(std::memory_order_acquire)) break;
      if (task.cache_done) {
        if (task.fill_timing) {
          task.fill_timing->publish_call_us.store(ElapsedUs(),
                                                  std::memory_order_relaxed);
          task.fill_timing->publish_call_hb.store(
              MoeStreamLoadAcquireU32(&task.fill_timing->mailbox->heartbeat),
              std::memory_order_relaxed);
          task.fill_timing->has_publish_call.store(true,
                                                   std::memory_order_release);
        }
        auto handle =
            task.is_cache_push
                ? backend_->StartCachePush(task.cache_view, task.cache_fill,
                                           task.dst_device, task.src_host,
                                           task.src_mapped, task.bytes,
                                           task.cache_bank)
                : backend_->StartH2DAndPublish(
                      task.dst_device, task.src_host, task.bytes,
                      task.ready_table, task.slot, task.ready_expected,
                      task.ready_desired);
        if (!handle) {
          if (task.fill_timing) {
            task.fill_timing->copy_done_us.store(ElapsedUs(),
                                                 std::memory_order_relaxed);
            task.fill_timing->copy_done_hb.store(
                MoeStreamLoadAcquireU32(&task.fill_timing->mailbox->heartbeat),
                std::memory_order_relaxed);
            task.fill_timing->completed.store(true, std::memory_order_release);
            RecordCacheFillDone(*task.fill_timing);
          }
          task.cache_done(handle.Error().Status());
        } else {
          InFlightMigration copy;
          copy.handle = *handle;
          copy.cache_done = std::move(task.cache_done);
          copy.fill_timing = std::move(task.fill_timing);
          in_flight.push_back(std::move(copy));
          if (fast_poll) note_h2d_activity();
        }
        continue;
      }
      if (task.generation != task.group->slot_generation[task.slot].load(
                                 std::memory_order_acquire)) {
        // The server thread has started to load another record into the slot
        // since it queued this copy: the copy would carry bytes that are
        // being overwritten, to a slot that waits for another record. The
        // server drops what a stale copy brings (Invariant I10) and promotes
        // the slot again, so not starting the copy changes no result: it
        // saves the copy.
        Completion comp;
        comp.kind = Completion::kMigrateDone;
        comp.external_buffer_id = task.group->external_buffer_id;
        comp.slot = task.slot;
        comp.expert = task.expert;
        comp.generation = task.generation;
        comp.status = kLiteRtStatusCancelled;
        comp.host_phys = task.host_phys;
        comp.host_gen = task.host_gen;
        comp.dev_phys = task.dev_phys;
        comp.is_victim_hit = task.is_victim_hit;
        PushCompletion(std::move(comp));
        continue;
      }
      const uint64_t start_ns =
          trace_ != nullptr ? MoeStreamMonotonicRawNs() : 0;
      if (nvtx) {
        ScopedNvtxRange::Push("moe_stream::h2d_start");
      }
      auto handle_or =
          task.publish
              ? backend_->StartH2DAndPublish(
                    task.dst_device, task.src_host, task.bytes,
                    task.ready_table, static_cast<uint32_t>(task.slot),
                    task.ready_expected, task.ready_desired)
              : backend_->StartH2D(task.dst_device, task.src_host,
                                   task.bytes);
      if (nvtx) {
        ScopedNvtxRange::Pop();
      }
      if (trace_ != nullptr) {
        // How long the copy waited for this thread.
        MoeStreamTraceEvent event;
        event.type = MoeStreamTraceEventType::kH2dQueueWait;
        event.ts_ns = task.enqueue_ns;
        event.dur_ns =
            start_ns > task.enqueue_ns ? start_ns - task.enqueue_ns : 0;
        event.group = task.group->external_buffer_id;
        event.slot = task.slot;
        event.expert = task.expert;
        event.bytes = task.bytes;
        trace_->Record(event);
      }
      if (!handle_or) {
        if (trace_ != nullptr) {
          trace_transfer(*task.group, task.slot, task.expert, task.bytes,
                         start_ns, handle_or.Error().Status());
        }
        Completion comp;
        comp.kind = Completion::kMigrateDone;
        comp.external_buffer_id = task.group->external_buffer_id;
        comp.slot = task.slot;
        comp.expert = task.expert;
        comp.generation = task.generation;
        comp.status = handle_or.Error().Status();
        comp.host_phys = task.host_phys;
        comp.host_gen = task.host_gen;
        comp.dev_phys = task.dev_phys;
        comp.is_victim_hit = task.is_victim_hit;
        PushCompletion(std::move(comp));
        continue;
      }
      InFlightMigration inflight;
      inflight.group = std::move(task.group);
      inflight.slot = task.slot;
      inflight.expert = task.expert;
      inflight.generation = task.generation;
      inflight.handle = *handle_or;
      inflight.bytes = task.bytes;
      inflight.start_ns = start_ns;
      inflight.host_phys = task.host_phys;
      inflight.host_gen = task.host_gen;
      inflight.dev_phys = task.dev_phys;
      inflight.is_victim_hit = task.is_victim_hit;
      in_flight.push_back(std::move(inflight));
      if (fast_poll) {
        note_h2d_activity();
      }
    }

    // Poll in-flight H2D events without blocking synchronize (Invariant I3).
    for (size_t i = 0; i < in_flight.size();) {
      auto done_or = backend_->PollCopyComplete(in_flight[i].handle);
      if (in_flight[i].cache_done && (!done_or || *done_or)) {
        if (in_flight[i].fill_timing) {
          in_flight[i].fill_timing->copy_done_us.store(
              ElapsedUs(), std::memory_order_relaxed);
          in_flight[i].fill_timing->copy_done_hb.store(
              MoeStreamLoadAcquireU32(
                  &in_flight[i].fill_timing->mailbox->heartbeat),
              std::memory_order_relaxed);
          in_flight[i].fill_timing->completed.store(true,
                                                    std::memory_order_release);
          RecordCacheFillDone(*in_flight[i].fill_timing);
        }
        in_flight[i].cache_done(done_or ? kLiteRtStatusOk
                                        : done_or.Error().Status());
        in_flight.erase(in_flight.begin() + static_cast<ptrdiff_t>(i));
        if (fast_poll) note_h2d_activity();
      } else if (!done_or) {
        if (trace_ != nullptr) {
          trace_transfer(*in_flight[i].group, in_flight[i].slot,
                         in_flight[i].expert, in_flight[i].bytes,
                         in_flight[i].start_ns, done_or.Error().Status());
        }
        Completion comp;
        comp.kind = Completion::kMigrateDone;
        comp.external_buffer_id = in_flight[i].group->external_buffer_id;
        comp.slot = in_flight[i].slot;
        comp.expert = in_flight[i].expert;
        comp.generation = in_flight[i].generation;
        comp.status = done_or.Error().Status();
        comp.host_phys = in_flight[i].host_phys;
        comp.host_gen = in_flight[i].host_gen;
        comp.dev_phys = in_flight[i].dev_phys;
        comp.is_victim_hit = in_flight[i].is_victim_hit;
        PushCompletion(std::move(comp));
        in_flight.erase(in_flight.begin() + static_cast<ptrdiff_t>(i));
        if (fast_poll) {
          note_h2d_activity();
        }
      } else if (*done_or) {
        // The copy is complete: its end, as this thread sees it.
        ScopedNvtxRange nvtx_range(nvtx, "moe_stream::h2d_poll_done");
        if (trace_ != nullptr) {
          trace_transfer(*in_flight[i].group, in_flight[i].slot,
                         in_flight[i].expert, in_flight[i].bytes,
                         in_flight[i].start_ns, kLiteRtStatusOk);
        }
        Completion comp;
        comp.kind = Completion::kMigrateDone;
        comp.external_buffer_id = in_flight[i].group->external_buffer_id;
        comp.slot = in_flight[i].slot;
        comp.expert = in_flight[i].expert;
        comp.generation = in_flight[i].generation;
        comp.status = kLiteRtStatusOk;
        comp.bytes = in_flight[i].bytes;
        comp.host_phys = in_flight[i].host_phys;
        comp.host_gen = in_flight[i].host_gen;
        comp.dev_phys = in_flight[i].dev_phys;
        comp.is_victim_hit = in_flight[i].is_victim_hit;
        PushCompletion(std::move(comp));
        in_flight.erase(in_flight.begin() + static_cast<ptrdiff_t>(i));
        if (fast_poll) {
          note_h2d_activity();
        }
      } else {
        ++i;
      }
    }

    if (!in_flight.empty() &&
        !stop_transfer_.load(std::memory_order_acquire)) {
      if (!fast_poll) {
        std::this_thread::sleep_for(kH2dPollMaxSleep);
      } else if (steady_clock::now() - last_h2d_activity < kH2dPollSpin) {
        // A copy just started or completed: this one, or the next, is about
        // to complete. Look again at once, without a system call.
        CpuRelax();
      } else {
        // A copy that takes long: sleep between the looks, longer each time.
        std::this_thread::sleep_for(poll_sleep);
        poll_sleep = std::min(2 * poll_sleep, kH2dPollMaxSleep);
      }
    }
  }

  backend_->ShutdownTransferThread();
  in_flight.clear();
}

int ResolveMoeStreamIoThreadsForHardware(int32_t requested, unsigned int hw) {
  if (requested > 0) return requested;
  if (hw == 0) return 2;
  return static_cast<int>(std::min<unsigned int>(16u, hw));
}

bool ResolveMoeStreamUseIoUring(bool configured) {
  if (const int env = MoeStreamEnvTristate(kMoeStreamEnvUseIoUring);
      env >= 0) {
    return env == 1;
  }
  return configured;
}

Expected<std::unique_ptr<weight_loader::streaming::ExpertRecordSource>>
OpenWindowedExpertRecordSource(
    const weight_loader::WeightFileRange& range,
    const weight_loader::streaming::ExpertRecordLayout& layout,
    const weight_loader::streaming::FileSourceOptions& options,
    bool use_io_uring, uint32_t queue_depth, bool* used_io_uring,
    std::string* fallback_reason) {
  if (used_io_uring != nullptr) *used_io_uring = false;
  if (fallback_reason != nullptr) fallback_reason->clear();
  if (use_io_uring) {
    auto uring_or = weight_loader::streaming::OpenIoUringExpertRecordSource(
        range, layout, options, queue_depth);
    if (uring_or) {
      if (used_io_uring != nullptr) *used_io_uring = true;
      return std::unique_ptr<weight_loader::streaming::ExpertRecordSource>(
          std::move(*uring_or));
    }
    if (uring_or.Error().Status() != kLiteRtStatusErrorUnsupported) {
      return uring_or.Error();
    }
    if (fallback_reason != nullptr) {
      *fallback_reason = uring_or.Error().Message();
    }
  }
  auto file_or = weight_loader::streaming::OpenFileExpertRecordSource(
      range, layout, options);
  if (!file_or) return file_or.Error();
  return std::unique_ptr<weight_loader::streaming::ExpertRecordSource>(
      std::move(*file_or));
}

}  // namespace litert::nvidia
