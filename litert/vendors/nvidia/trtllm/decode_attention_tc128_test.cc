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

#include "litert/vendors/nvidia/trtllm/decode_attention_tc128.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"

namespace {

constexpr int32_t kRows = 16;
constexpr int32_t kDepth = 128;

struct CudaDeleter {
  void operator()(void* ptr) const { cudaFree(ptr); }
};
using CudaBuffer = std::unique_ptr<void, CudaDeleter>;

CudaBuffer AllocDevice(size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaBuffer(ptr);
}

template <typename T>
CudaBuffer Upload(const std::vector<T>& host) {
  auto dev = AllocDevice(host.size() * sizeof(T));
  if (dev != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(dev.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return dev;
}

template <typename T>
std::vector<T> Download(const void* dev, size_t count) {
  std::vector<T> host(count);
  if (count > 0) {
    EXPECT_EQ(cudaMemcpy(host.data(), dev, count * sizeof(T),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  return host;
}

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 112;
  uint32_t mantissa = bits & 0x7FFFFF;
  if (exponent <= 0) {
    if (exponent < -10) return static_cast<uint16_t>(sign);
    mantissa |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7C00);
  uint32_t half =
      sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) ++half;
  return static_cast<uint16_t>(half);
}

float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000) << 16;
  const uint32_t exponent = (half >> 10) & 0x1F;
  const uint32_t mantissa = half & 0x3FF;
  if (exponent == 0) {
    const float mag = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000) ? -mag : mag;
  }
  const uint32_t bits =
      exponent == 31 ? sign | 0x7F800000 | (mantissa << 13)
                     : sign | ((exponent + 112) << 23) | (mantissa << 13);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t bf16) {
  const uint32_t bits = static_cast<uint32_t>(bf16) << 16;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float DecodeQ(uint16_t bits, bool q_bf16) {
  return q_bf16 ? Bf16BitsToFloat(bits) : HalfBitsToFloat(bits);
}

uint16_t EncodeQ(float value, bool q_bf16) {
  return q_bf16 ? FloatToBf16Bits(value) : FloatToHalfBits(value);
}

// Deterministic pseudo-random float in [-scale, +scale] with rich dynamic range
// so softmax exercises peaked and spread distributions.
float Pattern(size_t idx, uint32_t seed, float scale) {
  uint64_t x = static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL ^
               (static_cast<uint64_t>(seed) * 0xbf58476d1ce4e5b9ULL);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x ^= (x >> 31);
  const float u = static_cast<float>(x & 0xFFFFFFu) / 8388608.0f - 1.0f;
  return u * scale;
}

// Exact FP64-accumulated CPU reference matching the quantized inputs.
std::vector<float> CpuReference(const std::vector<uint16_t>& q_bits,
                                bool q_bf16,
                                const std::vector<uint16_t>& k_bits,
                                const std::vector<uint16_t>& v_bits,
                                const std::vector<uint8_t>* mask,
                                int32_t mask_rows, int32_t heads, int32_t seq,
                                float fill) {
  std::vector<float> out(static_cast<size_t>(heads) * kRows * kDepth, 0.0f);
  std::vector<double> scores(seq);
  for (int32_t h = 0; h < heads; ++h) {
    for (int32_t r = 0; r < kRows; ++r) {
      const size_t q_off = (static_cast<size_t>(h) * kRows + r) * kDepth;
      const int32_t mr = mask_rows == 1 ? 0 : r;
      double max_score = -std::numeric_limits<double>::infinity();
      for (int32_t j = 0; j < seq; ++j) {
        const bool visible =
            mask == nullptr || (*mask)[static_cast<size_t>(mr) * seq + j] != 0;
        double s = static_cast<double>(fill);
        if (visible) {
          const size_t k_off = (static_cast<size_t>(h) * seq + j) * kDepth;
          double dot = 0.0;
          for (int32_t d = 0; d < kDepth; ++d) {
            dot += static_cast<double>(DecodeQ(q_bits[q_off + d], q_bf16)) *
                   static_cast<double>(HalfBitsToFloat(k_bits[k_off + d]));
          }
          s = dot;
        }
        scores[j] = s;
        if (s > max_score) max_score = s;
      }
      double denom = 0.0;
      std::vector<double> acc(kDepth, 0.0);
      if (max_score > -std::numeric_limits<double>::infinity()) {
        for (int32_t j = 0; j < seq; ++j) {
          const double w = std::exp(scores[j] - max_score);
          denom += w;
          if (w > 0.0) {
            const size_t v_off = (static_cast<size_t>(h) * seq + j) * kDepth;
            for (int32_t d = 0; d < kDepth; ++d) {
              acc[d] += w * HalfBitsToFloat(v_bits[v_off + d]);
            }
          }
        }
      }
      const double inv = denom > 0.0 ? 1.0 / denom : 0.0;
      for (int32_t d = 0; d < kDepth; ++d) {
        out[q_off + d] = static_cast<float>(acc[d] * inv);
      }
    }
  }
  return out;
}

class ScopedTc128Settings {
 public:
  ScopedTc128Settings() = default;
  ~ScopedTc128Settings() {
    LiteRtNvidiaSetDecodeAttentionTc128(-1);
    LiteRtNvidiaSetDecodeAttentionTc128Splits(0);
    LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(-1);
  }
};

bool RequireSm80Gpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return false;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) !=
      cudaSuccess) {
    return false;
  }
  return major >= 8;
}

struct CaseSpec {
  int32_t heads;
  int32_t seq;
  int32_t mask_rows;
  bool q_bf16;
  bool use_mask;
  // Per-row active counts (length 1 or 16); 0 means all-masked row.
  std::vector<int32_t> active_per_row;
  bool inject_hole = false;  // Masks a slice inside [0, active) to test mixed.
  float fill = -1.0e9f;
  uint32_t seed = 1;
};

void RunAndVerifyCase(const CaseSpec& spec, bool check_cpu = true,
                      int32_t split_override = 0) {
  const size_t q_count = static_cast<size_t>(spec.heads) * kRows * kDepth;
  const size_t kv_count = static_cast<size_t>(spec.heads) * spec.seq * kDepth;
  std::vector<uint16_t> q_host(q_count);
  std::vector<uint16_t> k_host(kv_count);
  std::vector<uint16_t> v_host(kv_count);
  // Scale Q by ~1/sqrt(128) to produce realistic attention logits.
  for (size_t i = 0; i < q_count; ++i) {
    q_host[i] = EncodeQ(Pattern(i, spec.seed + 11, 0.35f), spec.q_bf16);
  }
  for (size_t i = 0; i < kv_count; ++i) {
    k_host[i] = FloatToHalfBits(Pattern(i, spec.seed + 23, 0.75f));
    v_host[i] = FloatToHalfBits(Pattern(i, spec.seed + 37, 1.0f));
  }

  std::vector<uint8_t> mask_host;
  CudaBuffer d_mask;
  if (spec.use_mask) {
    mask_host.assign(static_cast<size_t>(spec.mask_rows) * spec.seq, 0);
    for (int32_t mr = 0; mr < spec.mask_rows; ++mr) {
      const int32_t active =
          spec.active_per_row[mr % spec.active_per_row.size()];
      for (int32_t j = 0; j < std::min(active, spec.seq); ++j) {
        mask_host[static_cast<size_t>(mr) * spec.seq + j] = 1;
      }
      if (spec.inject_hole && active > 220) {
        for (int32_t j = 90; j < 190 && j < active; ++j) {
          mask_host[static_cast<size_t>(mr) * spec.seq + j] = 0;
        }
      }
    }
    d_mask = Upload(mask_host);
  }

  auto d_q = Upload(q_host);
  auto d_k = Upload(k_host);
  auto d_v = Upload(v_host);
  auto d_out_tc = AllocDevice(q_count * sizeof(uint16_t));
  auto d_out_scalar = AllocDevice(q_count * sizeof(uint16_t));

  const size_t ws_tc_bytes = LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(
      spec.heads, kRows, spec.mask_rows, spec.seq, kDepth);
  const size_t ws_scalar_bytes = LiteRtNvidiaDecodeAttentionWorkspaceBytes(
      spec.heads, kRows, spec.seq, kDepth);
  ASSERT_GT(ws_tc_bytes, 0u);
  ASSERT_GT(ws_scalar_bytes, 0u);
  auto d_ws_tc = AllocDevice(ws_tc_bytes);
  auto d_ws_scalar = AllocDevice(ws_scalar_bytes);
  // Fill workspace with non-zero NaN bit pattern (0xFF) to prove the kernel
  // never reads uninitialized ws_acc entries for skipped/empty splits.
  ASSERT_EQ(cudaMemset(d_ws_tc.get(), 0xFF, ws_tc_bytes), cudaSuccess);

  const bool* mask_ptr =
      spec.use_mask ? reinterpret_cast<const bool*>(d_mask.get()) : nullptr;

  ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                d_q.get(), spec.q_bf16, d_k.get(), d_v.get(), mask_ptr,
                spec.mask_rows, spec.heads, kRows, spec.seq, kDepth, spec.fill,
                d_out_tc.get(), d_ws_tc.get(), nullptr),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                d_q.get(), spec.q_bf16, d_k.get(), d_v.get(), mask_ptr,
                spec.mask_rows, spec.heads, kRows, spec.seq, kDepth, spec.fill,
                d_out_scalar.get(), d_ws_scalar.get(), nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto out_tc = Download<uint16_t>(d_out_tc.get(), q_count);
  const auto out_scalar = Download<uint16_t>(d_out_scalar.get(), q_count);

  bool all_masked_finite_fill[kRows] = {};
  bool any_all_masked = false;
  bool has_all_masked_finite_fill = false;
  if (spec.use_mask) {
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t mr = spec.mask_rows == 1 ? 0 : r;
      int32_t row_visible_count = 0;
      for (int32_t j = 0; j < spec.seq; ++j) {
        row_visible_count +=
            mask_host[static_cast<size_t>(mr) * spec.seq + j] != 0 ? 1 : 0;
      }
      if (row_visible_count == 0) {
        any_all_masked = true;
        if (std::isfinite(spec.fill)) {
          all_masked_finite_fill[r] = true;
          has_all_masked_finite_fill = true;
        }
      }
    }
  }

  const float tol_scalar = spec.q_bf16 ? 2.0e-2f : 3.5e-3f;
  const float tol_cpu = spec.q_bf16 ? 1.5e-2f : 2.5e-3f;
  size_t tc_nonfinite = 0;
  size_t scalar_nonfinite = 0;
  float max_diff_tc_scalar_vis = 0.0f;
  float max_diff_tc_scalar_allmasked = 0.0f;
  for (int32_t h = 0; h < spec.heads; ++h) {
    for (int32_t r = 0; r < kRows; ++r) {
      const size_t base = (static_cast<size_t>(h) * kRows + r) * kDepth;
      for (int32_t d = 0; d < kDepth; ++d) {
        const float a = DecodeQ(out_tc[base + d], spec.q_bf16);
        const float b = DecodeQ(out_scalar[base + d], spec.q_bf16);
        const bool a_fin = std::isfinite(a);
        const bool b_fin = std::isfinite(b);
        if (!a_fin) ++tc_nonfinite;
        if (!b_fin) ++scalar_nonfinite;
        if (!a_fin || !b_fin) continue;
        const float diff = std::fabs(a - b);
        if (all_masked_finite_fill[r]) {
          max_diff_tc_scalar_allmasked =
              std::max(max_diff_tc_scalar_allmasked, diff);
        } else {
          max_diff_tc_scalar_vis = std::max(max_diff_tc_scalar_vis, diff);
        }
      }
    }
  }

  float max_diff_tc_cpu = -1.0f;
  float max_diff_scalar_cpu_vis = -1.0f;
  float max_diff_scalar_cpu_allmasked = -1.0f;
  if (check_cpu) {
    const auto ref = CpuReference(
        q_host, spec.q_bf16, k_host, v_host,
        spec.use_mask ? &mask_host : nullptr, spec.mask_rows, spec.heads,
        spec.seq, spec.fill);
    max_diff_tc_cpu = 0.0f;
    max_diff_scalar_cpu_vis = 0.0f;
    if (has_all_masked_finite_fill) {
      max_diff_scalar_cpu_allmasked = 0.0f;
    }
    for (int32_t h = 0; h < spec.heads; ++h) {
      for (int32_t r = 0; r < kRows; ++r) {
        const size_t base = (static_cast<size_t>(h) * kRows + r) * kDepth;
        for (int32_t d = 0; d < kDepth; ++d) {
          const float a = DecodeQ(out_tc[base + d], spec.q_bf16);
          const float b = DecodeQ(out_scalar[base + d], spec.q_bf16);
          const float ref_v = ref[base + d];
          if (std::isfinite(a)) {
            max_diff_tc_cpu = std::max(max_diff_tc_cpu, std::fabs(a - ref_v));
          }
          if (std::isfinite(b)) {
            const float s_diff = std::fabs(b - ref_v);
            if (all_masked_finite_fill[r]) {
              max_diff_scalar_cpu_allmasked =
                  std::max(max_diff_scalar_cpu_allmasked, s_diff);
            } else {
              max_diff_scalar_cpu_vis =
                  std::max(max_diff_scalar_cpu_vis, s_diff);
            }
          }
        }
      }
    }
  }

  const bool failed =
      tc_nonfinite > 0 || scalar_nonfinite > 0 ||
      max_diff_tc_scalar_vis > tol_scalar ||
      (check_cpu &&
       (max_diff_tc_cpu > tol_cpu || max_diff_scalar_cpu_vis > tol_cpu));
  if (spec.seq >= 2048 || any_all_masked || split_override > 0 || failed) {
    std::printf(
        "[tc128] seq=%d mr=%d bf16=%d mask=%d fill=%.1e sp=%d "
        "tc_cpu=%.6f sc_cpu_vis=%.6f tc_sc_vis=%.6f",
        spec.seq, spec.mask_rows, spec.q_bf16 ? 1 : 0, spec.use_mask ? 1 : 0,
        spec.fill, split_override, max_diff_tc_cpu, max_diff_scalar_cpu_vis,
        max_diff_tc_scalar_vis);
    if (has_all_masked_finite_fill) {
      std::printf(" sc_cpu_am=%.6f tc_sc_am=%.6f",
                  max_diff_scalar_cpu_allmasked, max_diff_tc_scalar_allmasked);
    }
    if (tc_nonfinite > 0 || scalar_nonfinite > 0) {
      std::printf(" nonfin=(%zu,%zu)", tc_nonfinite, scalar_nonfinite);
    }
    std::printf("%s\n", failed ? " [FAIL]" : "");
    std::fflush(stdout);
  }

  EXPECT_EQ(tc_nonfinite, 0u)
      << "seq=" << spec.seq << " mask_rows=" << spec.mask_rows
      << " q_bf16=" << spec.q_bf16 << " use_mask=" << spec.use_mask;
  EXPECT_EQ(scalar_nonfinite, 0u)
      << "seq=" << spec.seq << " mask_rows=" << spec.mask_rows
      << " q_bf16=" << spec.q_bf16 << " use_mask=" << spec.use_mask;
  // Scalar DecodeAttentionPartial (decode_attention.cu:457) skips all-masked
  // 32-key chunks on finite-fill all-masked rows, whereas tc128 matches the
  // exact FP64 reference uniform mean(V). Compare against scalar on all
  // visible and -inf-filled rows, and check tc128 against FP64 CPU reference
  // on all rows without exception.
  EXPECT_LE(max_diff_tc_scalar_vis, tol_scalar)
      << "seq=" << spec.seq << " mask_rows=" << spec.mask_rows
      << " q_bf16=" << spec.q_bf16 << " use_mask=" << spec.use_mask;
  if (check_cpu) {
    EXPECT_LE(max_diff_tc_cpu, tol_cpu)
        << "seq=" << spec.seq << " mask_rows=" << spec.mask_rows
        << " q_bf16=" << spec.q_bf16 << " use_mask=" << spec.use_mask;
    EXPECT_LE(max_diff_scalar_cpu_vis, tol_cpu)
        << "seq=" << spec.seq << " mask_rows=" << spec.mask_rows
        << " q_bf16=" << spec.q_bf16 << " use_mask=" << spec.use_mask;
  }
}

TEST(DecodeAttentionTc128Test, RejectsInvalidArguments) {
  if (!RequireSm80Gpu()) {
    GTEST_SKIP() << "Requires SM80+ CUDA GPU";
  }
  auto buf = AllocDevice(4096);
  auto ws = AllocDevice(65536);

  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                nullptr, false, buf.get(), buf.get(), nullptr, 1, 2, kRows, 128,
                kDepth, -1e9f, buf.get(), ws.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                buf.get(), false, buf.get(), buf.get(), nullptr, 1, 2, kRows,
                128, kDepth, -1e9f, buf.get(), nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                buf.get(), false, buf.get(), buf.get(), nullptr, 1, 2, 8, 128,
                kDepth, -1e9f, buf.get(), ws.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                buf.get(), false, buf.get(), buf.get(), nullptr, 1, 2, kRows,
                128, 256, -1e9f, buf.get(), ws.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                buf.get(), false, buf.get(), buf.get(), nullptr, 1, 2, kRows,
                128, 512, -1e9f, buf.get(), ws.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                buf.get(), false, buf.get(), buf.get(), nullptr, 2, 2, kRows,
                128, kDepth, -1e9f, buf.get(), ws.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                buf.get(), false, buf.get(), buf.get(), nullptr, 1, 2, kRows, 0,
                kDepth, -1e9f, buf.get(), ws.get(), nullptr),
            cudaErrorInvalidValue);
}

TEST(DecodeAttentionTc128Test, SmallAndOddSeqsMatchCpuAndScalar) {
  if (!RequireSm80Gpu()) {
    GTEST_SKIP() << "Requires SM80+ CUDA GPU";
  }
  ScopedTc128Settings scoped;
  ASSERT_TRUE(LiteRtNvidiaDecodeAttentionTc128Available());

  uint32_t seed = 10;
  for (const int32_t seq : {1, 17, 63, 64, 65, 100, 128}) {
    for (const bool q_bf16 : {false, true}) {
      for (const int32_t mask_rows : {1, 16}) {
        CaseSpec spec;
        spec.heads = 2;
        spec.seq = seq;
        spec.mask_rows = mask_rows;
        spec.q_bf16 = q_bf16;
        spec.use_mask = true;
        spec.active_per_row = {std::max(1, seq * 3 / 4)};
        spec.seed = seed++;
        RunAndVerifyCase(spec, /*check_cpu=*/true);
      }
      // Also test mask == nullptr on single-split and multi-split seqs.
      if (seq == 64 || seq == 128) {
        CaseSpec spec;
        spec.heads = 2;
        spec.seq = seq;
        spec.mask_rows = 1;
        spec.q_bf16 = q_bf16;
        spec.use_mask = false;
        spec.seed = seed++;
        RunAndVerifyCase(spec, /*check_cpu=*/true);
      }
    }
  }
}

TEST(DecodeAttentionTc128Test, LongContextLadderMatchesCpuAndScalar) {
  if (!RequireSm80Gpu()) {
    GTEST_SKIP() << "Requires SM80+ CUDA GPU";
  }
  ScopedTc128Settings scoped;

  // Test seq in {2048, 8192, 65536}, partial masks, full masks, masked holes,
  // mask_rows=1 and mask_rows=16, FP16 and BF16 Q/out.
  const std::vector<int32_t> seqs = {2048, 8192, 65536};
  uint32_t seed = 100;
  for (const int32_t seq : seqs) {
    // Full CPU reference is fast through 8192 and also verified at 65536
    // (16 * 2 * 65536 * 128 ~= 268M ops, ~0.3s in opt).
    for (const bool q_bf16 : {false, true}) {
      // Partial prefix mask (exercises TileRange early exit & active_splits).
      {
        CaseSpec spec;
        spec.heads = 2;
        spec.seq = seq;
        spec.mask_rows = 1;
        spec.q_bf16 = q_bf16;
        spec.use_mask = true;
        spec.active_per_row = {seq == 65536 ? 4097 : seq / 3 + 17};
        spec.seed = seed++;
        RunAndVerifyCase(spec, /*check_cpu=*/true);
      }
      // Full visible mask (exercises full_end fast path).
      {
        CaseSpec spec;
        spec.heads = 2;
        spec.seq = seq;
        spec.mask_rows = 1;
        spec.q_bf16 = q_bf16;
        spec.use_mask = true;
        spec.active_per_row = {seq};
        spec.seed = seed++;
        RunAndVerifyCase(spec, /*check_cpu=*/true);
      }
      // Per-row mask_rows=16 with mixed active lengths + hole + 1 all-masked.
      {
        CaseSpec spec;
        spec.heads = 2;
        spec.seq = seq;
        spec.mask_rows = 16;
        spec.q_bf16 = q_bf16;
        spec.use_mask = true;
        spec.inject_hole = true;
        spec.active_per_row.resize(16);
        for (int r = 0; r < 16; ++r) {
          spec.active_per_row[r] =
              r == 7 ? 0 : std::max(1, (seq * (r + 1)) / 16 - (r * 3));
        }
        spec.seed = seed++;
        RunAndVerifyCase(spec, /*check_cpu=*/true);
      }
    }
  }

  // Long-context 128k FP64 CPU reference checks (full and partial active prefix
  // across BF16 and FP16 queries).
  struct LongCase {
    bool q_bf16;
    int32_t active;
  };
  for (const LongCase& c :
       {LongCase{true, 131072}, LongCase{true, 100001},
        LongCase{false, 100001}}) {
    CaseSpec spec;
    spec.heads = 2;
    spec.seq = 131072;
    spec.mask_rows = 1;
    spec.q_bf16 = c.q_bf16;
    spec.use_mask = true;
    spec.active_per_row = {c.active};
    spec.seed = seed++;
    RunAndVerifyCase(spec, /*check_cpu=*/true);
  }
}

TEST(DecodeAttentionTc128Test, AllMaskedRowsAndSplitsOverrides) {
  if (!RequireSm80Gpu()) {
    GTEST_SKIP() << "Requires SM80+ CUDA GPU";
  }
  ScopedTc128Settings scoped;

  // All-masked rows with finite fill match uniform softmax over all seq keys.
  for (const float fill : {-1.0e9f, -std::numeric_limits<float>::infinity()}) {
    CaseSpec spec;
    spec.heads = 2;
    spec.seq = 512;
    spec.mask_rows = 1;
    spec.q_bf16 = false;
    spec.use_mask = true;
    spec.active_per_row = {0};
    spec.fill = fill;
    spec.seed = 301;
    RunAndVerifyCase(spec, /*check_cpu=*/true);
  }

  // Split overrides (1, 16, 64, 128) and high_precision=0 all match reference.
  for (const int32_t splits : {1, 16, 64, 128}) {
    LiteRtNvidiaSetDecodeAttentionTc128Splits(splits);
    CaseSpec spec;
    spec.heads = 2;
    spec.seq = 8192;
    spec.mask_rows = 1;
    spec.q_bf16 = true;
    spec.use_mask = true;
    spec.active_per_row = {5001};
    spec.seed = 400 + splits;
    RunAndVerifyCase(spec, /*check_cpu=*/true, splits);
  }
  LiteRtNvidiaSetDecodeAttentionTc128Splits(0);
  LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(0);
  {
    CaseSpec spec;
    spec.heads = 2;
    spec.seq = 2048;
    spec.mask_rows = 1;
    spec.q_bf16 = false;
    spec.use_mask = true;
    spec.active_per_row = {1537};
    spec.seed = 505;
    RunAndVerifyCase(spec, /*check_cpu=*/true);
  }
}

TEST(DecodeAttentionTc128Test, CudaGraphCaptureAndReplay) {
  if (!RequireSm80Gpu()) {
    GTEST_SKIP() << "Requires SM80+ CUDA GPU";
  }
  ScopedTc128Settings scoped;

  constexpr int32_t kHeads = 2;
  constexpr int32_t kSeq = 4096;
  const size_t q_count = static_cast<size_t>(kHeads) * kRows * kDepth;
  const size_t kv_count = static_cast<size_t>(kHeads) * kSeq * kDepth;
  std::vector<uint16_t> q_host(q_count);
  std::vector<uint16_t> k_host(kv_count);
  std::vector<uint16_t> v_host(kv_count);
  std::vector<uint8_t> mask_host(kSeq, 0);
  for (size_t i = 0; i < q_count; ++i) {
    q_host[i] = FloatToBf16Bits(Pattern(i, 701, 0.35f));
  }
  for (size_t i = 0; i < kv_count; ++i) {
    k_host[i] = FloatToHalfBits(Pattern(i, 702, 0.75f));
    v_host[i] = FloatToHalfBits(Pattern(i, 703, 1.0f));
  }
  for (int32_t j = 0; j < 2500; ++j) mask_host[j] = 1;

  auto d_q = Upload(q_host);
  auto d_k = Upload(k_host);
  auto d_v = Upload(v_host);
  auto d_mask = Upload(mask_host);
  auto d_out_eager = AllocDevice(q_count * sizeof(uint16_t));
  auto d_out_graph = AllocDevice(q_count * sizeof(uint16_t));
  auto d_ws = AllocDevice(LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(
      kHeads, kRows, 1, kSeq, kDepth));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                d_q.get(), true, d_k.get(), d_v.get(),
                reinterpret_cast<const bool*>(d_mask.get()), 1, kHeads, kRows,
                kSeq, kDepth, -1e9f, d_out_eager.get(), d_ws.get(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_TRUE(LiteRtNvidiaDecodeAttentionTc128Available());
  ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttentionTc128(
                d_q.get(), true, d_k.get(), d_v.get(),
                reinterpret_cast<const bool*>(d_mask.get()), 1, kHeads, kRows,
                kSeq, kDepth, -1e9f, d_out_graph.get(), d_ws.get(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  const auto eager = Download<uint16_t>(d_out_eager.get(), q_count);
  const auto replayed = Download<uint16_t>(d_out_graph.get(), q_count);
  EXPECT_EQ(eager, replayed);

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

TEST(DecodeAttentionTc128Test, TimingSweep) {
  if (!RequireSm80Gpu()) {
    GTEST_SKIP() << "Requires SM80+ CUDA GPU";
  }
  ScopedTc128Settings scoped;

  constexpr int32_t kHeads = 2;
  constexpr int32_t kMaxSeq = 393216;
  const std::vector<int32_t> seqs = {2048, 65536, 262144, 393216};
  const std::vector<int32_t> split_choices = {128, 192, 256};

  const size_t q_count = static_cast<size_t>(kHeads) * kRows * kDepth;
  const size_t kv_count = static_cast<size_t>(kHeads) * kMaxSeq * kDepth;
  auto d_q = AllocDevice(q_count * sizeof(uint16_t));
  auto d_k = AllocDevice(kv_count * sizeof(uint16_t));
  auto d_v = AllocDevice(kv_count * sizeof(uint16_t));
  auto d_out = AllocDevice(q_count * sizeof(uint16_t));
  std::vector<uint8_t> mask_host(kMaxSeq, 1);
  auto d_mask = Upload(mask_host);
  ASSERT_EQ(cudaMemset(d_q.get(), 0, q_count * sizeof(uint16_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_k.get(), 0, kv_count * sizeof(uint16_t)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_v.get(), 0, kv_count * sizeof(uint16_t)), cudaSuccess);

  const size_t ws_bytes = std::max(
      LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(kHeads, kRows, 1, kMaxSeq,
                                                     kDepth),
      LiteRtNvidiaDecodeAttentionWorkspaceBytes(kHeads, kRows, kMaxSeq,
                                                kDepth));
  auto d_ws = AllocDevice(ws_bytes);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);

  auto measure_graph_us = [&](auto launch_fn, int iters) -> double {
    // Warm up eager first.
    for (int i = 0; i < 5; ++i) {
      EXPECT_EQ(launch_fn(), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    EXPECT_EQ(launch_fn(), cudaSuccess);
    EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    for (int i = 0; i < 5; ++i) {
      EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<double> samples;
    samples.reserve(iters);
    constexpr int kBatch = 10;
    for (int i = 0; i < iters; ++i) {
      EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int b = 0; b < kBatch; ++b) {
        EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      EXPECT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      samples.push_back(static_cast<double>(ms) * 1000.0 / kBatch);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  std::printf(
      "\n=== DecodeAttentionTc128 TimingSweep (heads=%d rows=%d depth=%d "
      "BF16-Q/FP16-KV, CUDA Graph median) ===\n",
      kHeads, kRows, kDepth);
  std::printf("%-10s %-18s %10s %10s %10s\n", "seq", "variant", "us/call",
              "eff_GB/s", "speedup");

  for (const int32_t seq : seqs) {
    const double kv_bytes =
        2.0 * static_cast<double>(kHeads) * seq * kDepth * 2.0;
    const int iters = seq >= 262144 ? 15 : 25;

    const double scalar_us = measure_graph_us(
        [&]() {
          return LiteRtNvidiaLaunchDecodeAttention(
              d_q.get(), true, d_k.get(), d_v.get(),
              reinterpret_cast<const bool*>(d_mask.get()), 1, kHeads, kRows,
              seq, kDepth, -1e9f, d_out.get(), d_ws.get(), stream);
        },
        iters);
    const double scalar_gbps = kv_bytes / (scalar_us * 1e3);
    std::printf("%-10d %-18s %10.2f %10.1f %9.2fx\n", seq, "scalar", scalar_us,
                scalar_gbps, 1.0);

    if (seq == 2048) {
      LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(1);
      LiteRtNvidiaSetDecodeAttentionTc128Splits(0);
      const double tc_us = measure_graph_us(
          [&]() {
            return LiteRtNvidiaLaunchDecodeAttentionTc128(
                d_q.get(), true, d_k.get(), d_v.get(),
                reinterpret_cast<const bool*>(d_mask.get()), 1, kHeads, kRows,
                seq, kDepth, -1e9f, d_out.get(), d_ws.get(), stream);
          },
          iters);
      const double tc_gbps = kv_bytes / (tc_us * 1e3);
      std::printf("%-10d %-18s %10.2f %10.1f %9.2fx\n", seq, "tc128_hp_default",
                  tc_us, tc_gbps, scalar_us / tc_us);
    } else {
      for (const int32_t splits : split_choices) {
        LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(1);
        LiteRtNvidiaSetDecodeAttentionTc128Splits(splits);
        const double tc_us = measure_graph_us(
            [&]() {
              return LiteRtNvidiaLaunchDecodeAttentionTc128(
                  d_q.get(), true, d_k.get(), d_v.get(),
                  reinterpret_cast<const bool*>(d_mask.get()), 1, kHeads, kRows,
                  seq, kDepth, -1e9f, d_out.get(), d_ws.get(), stream);
            },
            iters);
        const double tc_gbps = kv_bytes / (tc_us * 1e3);
        std::string label = "tc128_hp_s" + std::to_string(splits);
        std::printf("%-10d %-18s %10.2f %10.1f %9.2fx\n", seq, label.c_str(),
                    tc_us, tc_gbps, scalar_us / tc_us);
      }
    }

    if (seq == 65536 || seq == 393216) {
      LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(0);
      LiteRtNvidiaSetDecodeAttentionTc128Splits(256);
      const double tc_lp_us = measure_graph_us(
          [&]() {
            return LiteRtNvidiaLaunchDecodeAttentionTc128(
                d_q.get(), true, d_k.get(), d_v.get(),
                reinterpret_cast<const bool*>(d_mask.get()), 1, kHeads, kRows,
                seq, kDepth, -1e9f, d_out.get(), d_ws.get(), stream);
          },
          iters);
      const double tc_lp_gbps = kv_bytes / (tc_lp_us * 1e3);
      std::printf("%-10d %-18s %10.2f %10.1f %9.2fx\n", seq, "tc128_lp_s256",
                  tc_lp_us, tc_lp_gbps, scalar_us / tc_lp_us);
    }
  }
  std::fflush(stdout);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamDestroy(stream);
}

}  // namespace
