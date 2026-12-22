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

#include "litert/vendors/nvidia/trtllm/decode_attention.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"

namespace {

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 112;
  uint32_t mantissa = bits & 0x7FFFFF;
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00);
  }
  uint32_t half =
      sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return static_cast<uint16_t>(half);
}

float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000) << 16;
  const uint32_t exponent = (half >> 10) & 0x1F;
  const uint32_t mantissa = half & 0x3FF;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000) ? -magnitude : magnitude;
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
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

// 1 ULP of the output format (BF16 or FP16) at `ref`.
double OutputUlp(double ref, bool bf16) {
  const double mag = std::fabs(ref);
  if (bf16) {
    if (mag < std::ldexp(1.0, -126)) {
      return std::ldexp(1.0, -133);
    }
    int exp = 0;
    std::frexp(mag, &exp);
    return std::ldexp(1.0, exp - 8);
  }
  if (mag < std::ldexp(1.0, -14)) {
    return std::ldexp(1.0, -24);
  }
  int exp = 0;
  std::frexp(mag, &exp);
  return std::ldexp(1.0, exp - 11);
}

class ScopedFastRow {
 public:
  explicit ScopedFastRow(int32_t enabled) {
    LiteRtNvidiaSetDecodeAttentionFastRow(enabled);
  }
  ~ScopedFastRow() { LiteRtNvidiaSetDecodeAttentionFastRow(-1); }
  ScopedFastRow(const ScopedFastRow&) = delete;
  ScopedFastRow& operator=(const ScopedFastRow&) = delete;
};

struct XorShift {
  uint32_t state;
  explicit XorShift(uint32_t seed) : state(seed == 0 ? 1u : seed) {}
  float NextSigned() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  }
};

enum class MaskPattern {
  kCausal,      // row r sees keys [0, seq - mask_rows + r]
  kMaskedTail,  // row r sees keys [0, max(1, seq / 16) + r]
  kNull,        // nullptr mask (every key visible)
  kHoles,       // causal with every 7th key hidden
  kTailOnly,    // row r sees only keys in the trailing partial window
};

struct RefCase {
  int depth;
  int heads;
  int rows;
  int seq;
  int mask_rows;
  MaskPattern mask_pattern;
  float fill;
  bool bf16;
  uint32_t seed;
};

std::vector<uint8_t> BuildMask(int mask_rows, int seq, MaskPattern pattern) {
  if (pattern == MaskPattern::kNull) {
    return {};
  }
  std::vector<uint8_t> mask(static_cast<size_t>(mask_rows) * seq, 0);
  for (int r = 0; r < mask_rows; ++r) {
    uint8_t* row = mask.data() + static_cast<size_t>(r) * seq;
    if (pattern == MaskPattern::kTailOnly) {
      const int first = std::max(0, seq - std::max(1, mask_rows));
      const int last = std::min(seq - 1, first + r);
      for (int j = first; j <= last; ++j) {
        row[j] = 1;
      }
      continue;
    }
    int last = seq - 1;
    if (pattern == MaskPattern::kCausal || pattern == MaskPattern::kHoles) {
      last = std::max(0, seq - mask_rows + r);
    } else if (pattern == MaskPattern::kMaskedTail) {
      last = std::min(seq - 1, std::max(0, seq / 16 - mask_rows + r));
    }
    for (int j = 0; j <= last; ++j) {
      row[j] = (pattern == MaskPattern::kHoles && j % 7 == 6) ? 0 : 1;
    }
    row[0] = 1;  // ensure at least one key is visible
  }
  return mask;
}

// FP64 CPU reference over the whole sequence for one (head, row).
std::vector<double> ReferenceRow(int depth, int rows, int seq, int mask_rows,
                                 float fill, bool bf16,
                                 const std::vector<uint16_t>& q_bits,
                                 const std::vector<uint16_t>& k_bits,
                                 const std::vector<uint16_t>& v_bits,
                                 const std::vector<uint8_t>& mask, int head,
                                 int row) {
  const uint16_t* q_row =
      q_bits.data() + (static_cast<size_t>(head) * rows + row) * depth;
  std::vector<double> q_f(depth);
  for (int d = 0; d < depth; ++d) {
    q_f[d] = bf16 ? Bf16BitsToFloat(q_row[d]) : HalfBitsToFloat(q_row[d]);
  }
  const uint16_t* k_head =
      k_bits.data() + static_cast<size_t>(head) * seq * depth;
  const uint16_t* v_head =
      v_bits.data() + static_cast<size_t>(head) * seq * depth;
  const uint8_t* mask_row =
      mask.empty()
          ? nullptr
          : mask.data() + static_cast<size_t>(mask_rows == 1 ? 0 : row) * seq;

  std::vector<double> scores(seq);
  double max_score = -INFINITY;
  for (int j = 0; j < seq; ++j) {
    double score = fill;
    if (mask_row == nullptr || mask_row[j] != 0) {
      score = 0.0;
      const uint16_t* k_j = k_head + static_cast<size_t>(j) * depth;
      for (int d = 0; d < depth; ++d) {
        score += q_f[d] * static_cast<double>(HalfBitsToFloat(k_j[d]));
      }
    }
    scores[j] = score;
    if (score > max_score) max_score = score;
  }

  std::vector<double> out(depth, 0.0);
  double sum = 0.0;
  for (int j = 0; j < seq; ++j) {
    const double p =
        std::isinf(max_score) ? 0.0 : std::exp(scores[j] - max_score);
    if (p == 0.0) continue;
    sum += p;
    const uint16_t* v_j = v_head + static_cast<size_t>(j) * depth;
    for (int d = 0; d < depth; ++d) {
      out[d] += p * static_cast<double>(HalfBitsToFloat(v_j[d]));
    }
  }
  const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
  for (double& val : out) {
    val *= inv;
  }
  return out;
}

void CheckRowP1(int head, int row, int depth, bool bf16,
                const uint16_t* got_row, const std::vector<double>& ref) {
  double row_inf = 1.0;
  for (int d = 0; d < depth; ++d) {
    row_inf = std::max(row_inf, std::fabs(ref[d]));
  }
  const double extra = 1.0e-4 * row_inf;
  for (int d = 0; d < depth; ++d) {
    const double got =
        bf16 ? Bf16BitsToFloat(got_row[d]) : HalfBitsToFloat(got_row[d]);
    ASSERT_TRUE(std::isfinite(got))
        << "head=" << head << " row=" << row << " d=" << d;
    const double tol = 0.5 * OutputUlp(ref[d], bf16) + extra;
    EXPECT_LE(std::fabs(got - ref[d]), tol)
        << "head=" << head << " row=" << row << " d=" << d << " got=" << got
        << " ref=" << ref[d] << " ulp=" << OutputUlp(ref[d], bf16)
        << " tol=" << tol;
  }
}

void RunRefCase(const RefCase& c, bool sample_long = true) {
  SCOPED_TRACE(::testing::Message()
               << "depth=" << c.depth << " heads=" << c.heads << " rows="
               << c.rows << " seq=" << c.seq << " mask_rows=" << c.mask_rows
               << " pattern=" << static_cast<int>(c.mask_pattern)
               << " bf16=" << c.bf16);
  const size_t q_elems = static_cast<size_t>(c.heads) * c.rows * c.depth;
  const size_t kv_elems = static_cast<size_t>(c.heads) * c.seq * c.depth;
  XorShift rng(c.seed);
  // Scale Q and K by ~1/sqrt(depth) so dot products stay O(1) and softmax
  // distributes probability mass across many keys and splits.
  const float q_scale = 0.5f / std::sqrt(static_cast<float>(c.depth));
  std::vector<uint16_t> q_bits(q_elems);
  for (uint16_t& bits : q_bits) {
    const float v = q_scale * rng.NextSigned();
    bits = c.bf16 ? FloatToBf16Bits(v) : FloatToHalfBits(v);
  }
  std::vector<uint16_t> k_bits(kv_elems);
  std::vector<uint16_t> v_bits(kv_elems);
  for (size_t i = 0; i < kv_elems; ++i) {
    k_bits[i] = FloatToHalfBits(0.5f * rng.NextSigned());
    v_bits[i] = FloatToHalfBits(2.0f * rng.NextSigned());
  }
  const std::vector<uint8_t> mask =
      BuildMask(c.mask_rows, c.seq, c.mask_pattern);

  auto d_q = Upload(q_bits);
  auto d_k = Upload(k_bits);
  auto d_v = Upload(v_bits);
  CudaAllocation d_mask = mask.empty() ? CudaAllocation(nullptr) : Upload(mask);
  auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
  const size_t ws_bytes = LiteRtNvidiaDecodeAttentionWorkspaceBytes(
      c.heads, c.rows, c.seq, c.depth);
  ASSERT_GT(ws_bytes, 0u);
  auto d_ws = AllocateCuda(ws_bytes);
  ASSERT_TRUE(d_q && d_k && d_v && d_out && d_ws);
  ASSERT_EQ(cudaMemset(d_out.get(), 0xff, q_elems * sizeof(uint16_t)),
            cudaSuccess);

  ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                d_q.get(), c.bf16, d_k.get(), d_v.get(),
                mask.empty() ? nullptr : static_cast<const bool*>(d_mask.get()),
                c.mask_rows, c.heads, c.rows, c.seq, c.depth, c.fill,
                d_out.get(), d_ws.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> out_bits(q_elems);
  ASSERT_EQ(cudaMemcpy(out_bits.data(), d_out.get(), q_elems * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  for (int h = 0; h < c.heads; ++h) {
    if (sample_long && c.seq >= 65536 && h > 0 && h < c.heads - 1) {
      continue;
    }
    for (int r = 0; r < c.rows; ++r) {
      if (sample_long && c.seq >= 262144) {
        // Sample first, middle, and last rows of each head (>= 3 per head).
        if (r != 0 && r != c.rows / 2 && r != c.rows - 1) continue;
      } else if (sample_long && c.seq >= 65536 && c.rows > 8) {
        if (r != 0 && r != 1 && r != c.rows / 2 && r != c.rows - 1) continue;
      }
      const std::vector<double> ref =
          ReferenceRow(c.depth, c.rows, c.seq, c.mask_rows, c.fill, c.bf16,
                       q_bits, k_bits, v_bits, mask, h, r);
      const uint16_t* got_row =
          out_bits.data() + (static_cast<size_t>(h) * c.rows + r) * c.depth;
      CheckRowP1(h, r, c.depth, c.bf16, got_row, ref);
    }
  }
}

// Runs first so a fresh process captures the very first launch inside
// cudaStreamBeginCapture before any uncaptured launch caches function
// attributes.
TEST(DecodeAttentionTest, GraphCaptureReplay) {
  constexpr int kDepth = 512;
  constexpr int kHeads = 2;
  constexpr int kRows = 8;
  constexpr float kFill = -1.0e4f;
  const ScopedFastRow fast(1);

  for (const bool bf16 : {true, false}) {
    for (const int seq : {1024, 4096}) {
      SCOPED_TRACE(::testing::Message() << "bf16=" << bf16 << " seq=" << seq);
      const size_t q_elems = static_cast<size_t>(kHeads) * kRows * kDepth;
      const size_t kv_elems = static_cast<size_t>(kHeads) * seq * kDepth;
      const size_t out_bytes = q_elems * sizeof(uint16_t);

      auto make_q = [&](uint32_t seed) {
        XorShift rng(seed);
        std::vector<uint16_t> buf(q_elems);
        for (uint16_t& bits : buf) {
          const float v = 0.1f * rng.NextSigned();
          bits = bf16 ? FloatToBf16Bits(v) : FloatToHalfBits(v);
        }
        return buf;
      };
      auto make_kv = [&](uint32_t seed, float scale) {
        XorShift rng(seed);
        std::vector<uint16_t> buf(kv_elems);
        for (uint16_t& bits : buf) {
          bits = FloatToHalfBits(scale * rng.NextSigned());
        }
        return buf;
      };

      const std::vector<uint16_t> q0 = make_q(101 + seq + (bf16 ? 1 : 0));
      const std::vector<uint16_t> k0 = make_kv(201 + seq, 0.5f);
      const std::vector<uint16_t> v0 = make_kv(301 + seq, 2.0f);
      const std::vector<uint8_t> m0 =
          BuildMask(kRows, seq, MaskPattern::kCausal);

      auto d_q = Upload(q0);
      auto d_k = Upload(k0);
      auto d_v = Upload(v0);
      auto d_mask = Upload(m0);
      auto d_out = AllocateCuda(out_bytes);
      auto d_ws = AllocateCuda(LiteRtNvidiaDecodeAttentionWorkspaceBytes(
          kHeads, kRows, seq, kDepth));
      ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t capture_status = LiteRtNvidiaLaunchDecodeAttention(
          d_q.get(), bf16, d_k.get(), d_v.get(),
          static_cast<const bool*>(d_mask.get()), kRows, kHeads, kRows, seq,
          kDepth, kFill, d_out.get(), d_ws.get(), stream);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(capture_status, cudaSuccess);
      ASSERT_NE(graph, nullptr);

      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

      auto run_replay_and_direct = [&](std::vector<uint16_t>* replayed,
                                       std::vector<uint16_t>* direct) {
        replayed->resize(q_elems);
        direct->resize(q_elems);
        ASSERT_EQ(cudaMemsetAsync(d_out.get(), 0xff, out_bytes, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(replayed->data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        ASSERT_EQ(cudaMemsetAsync(d_out.get(), 0xee, out_bytes, stream),
                  cudaSuccess);
        ASSERT_EQ(
            LiteRtNvidiaLaunchDecodeAttention(
                d_q.get(), bf16, d_k.get(), d_v.get(),
                static_cast<const bool*>(d_mask.get()), kRows, kHeads, kRows,
                seq, kDepth, kFill, d_out.get(), d_ws.get(), stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(direct->data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      };

      std::vector<uint16_t> replay1, direct1;
      run_replay_and_direct(&replay1, &direct1);
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      EXPECT_EQ(std::memcmp(replay1.data(), direct1.data(), out_bytes), 0);
      EXPECT_TRUE(std::any_of(replay1.begin(), replay1.end(),
                              [](uint16_t v) { return v != 0; }));

      // Rewrite K, V, and mask in place and replay the same graph executable.
      const std::vector<uint16_t> k1 = make_kv(401 + seq, 0.5f);
      const std::vector<uint16_t> v1 = make_kv(501 + seq, 2.0f);
      const std::vector<uint8_t> m1 =
          BuildMask(kRows, seq, MaskPattern::kMaskedTail);
      ASSERT_EQ(cudaMemcpy(d_k.get(), k1.data(), kv_elems * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_v.get(), v1.data(), kv_elems * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_mask.get(), m1.data(), m1.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      std::vector<uint16_t> replay2, direct2;
      run_replay_and_direct(&replay2, &direct2);
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      EXPECT_EQ(std::memcmp(replay2.data(), direct2.data(), out_bytes), 0);
      EXPECT_NE(std::memcmp(replay1.data(), replay2.data(), out_bytes), 0);

      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

TEST(DecodeAttentionTest, RowsMatchReference) {
  // Covers depth {256, 512}, heads {2, 4, 8}, rows {1, 4, 5, 8, 10, 16},
  // seq {1024, 1000, 4096, 65536}, mask_rows {1, rows}, causal / masked tail /
  // holes / null mask, FP16 and BF16 under strict P1 FP64 CPU reference parity.
  const RefCase cases[] = {
      // Depth 512: all row buckets and mask patterns at seq 1000..4096.
      {512, 2, 1, 1000, 1, MaskPattern::kCausal, -1.0e4f, true, 1001},
      {512, 4, 4, 1024, 4, MaskPattern::kMaskedTail, -1.0e4f, false, 1002},
      {512, 2, 5, 1000, 5, MaskPattern::kCausal, -1.0e4f, true, 1003},
      {512, 2, 8, 1000, 1, MaskPattern::kCausal, -1.0e4f, true, 1004},
      {512, 2, 8, 1024, 8, MaskPattern::kMaskedTail, -INFINITY, false, 1005},
      {512, 4, 8, 4096, 1, MaskPattern::kHoles, -1.0e4f, true, 1006},
      {512, 2, 8, 4096, 8, MaskPattern::kNull, -1.0e4f, false, 1007},
      {512, 8, 10, 1024, 10, MaskPattern::kCausal, -1.0e4f, true, 1008},
      {512, 2, 16, 4096, 1, MaskPattern::kMaskedTail, -1.0e4f, false, 1009},
      // Depth 256: all row buckets, heads {2, 4, 8}, seq {1000, 1024, 4096}.
      {256, 8, 1, 1024, 1, MaskPattern::kCausal, -1.0e4f, false, 2001},
      {256, 4, 4, 1000, 4, MaskPattern::kMaskedTail, -1.0e4f, true, 2002},
      {256, 2, 5, 4096, 1, MaskPattern::kCausal, -1.0e4f, false, 2003},
      {256, 4, 8, 1024, 8, MaskPattern::kHoles, -INFINITY, true, 2004},
      {256, 8, 10, 1000, 10, MaskPattern::kCausal, -1.0e4f, true, 2005},
      {256, 2, 16, 4096, 16, MaskPattern::kMaskedTail, -1.0e4f, true, 2006},
      // Long 65536-key caches: depth 512 and 256, FP16 and BF16, mask_rows 1
      // and rows, causal and masked tail.
      {512, 2, 8, 65536, 1, MaskPattern::kCausal, -1.0e4f, true, 3001},
      {512, 2, 8, 65536, 8, MaskPattern::kMaskedTail, -1.0e4f, false, 3002},
      {512, 2, 5, 65536, 5, MaskPattern::kCausal, -INFINITY, false, 3003},
      {256, 4, 10, 65536, 10, MaskPattern::kMaskedTail, -1.0e4f, true, 3004},
  };
  for (const RefCase& c : cases) {
    RunRefCase(c);
  }
}

TEST(DecodeAttentionTest, LongCache262144) {
  // Depth 512, heads 2, rows 8, seq 262144: causal and masked tail, BF16 and
  // FP16, verified with strict P1 parity on sampled rows of every head.
  RunRefCase({512, 2, 8, 262144, 1, MaskPattern::kCausal, -1.0e4f, true, 4001});
  RunRefCase(
      {512, 2, 8, 262144, 8, MaskPattern::kMaskedTail, -1.0e4f, true, 4002});
  RunRefCase(
      {512, 2, 8, 262144, 1, MaskPattern::kCausal, -INFINITY, false, 4003});
}

TEST(DecodeAttentionTest, Depth128HighSplitMatchesReference) {
  // Narrow-head, wide-group depth-128 path (heads <= 4, rows >= 12): covers
  // 32-key chunks up to seq=8192 and 64-key / 512-split chunks at 32k..64k,
  // both mask_rows=1 (hoisted single-row load) and mask_rows=rows, BF16/FP16.
  const RefCase cases[] = {
      {128, 2, 16, 2048, 1, MaskPattern::kCausal, -1.0e4f, true, 6001},
      {128, 2, 16, 2048, 16, MaskPattern::kMaskedTail, -1.0e4f, false, 6002},
      {128, 2, 12, 2051, 1, MaskPattern::kHoles, -INFINITY, true, 6003},
      {128, 2, 16, 8192, 1, MaskPattern::kCausal, -1.0e4f, true, 6004},
      {128, 2, 16, 8192, 16, MaskPattern::kNull, -1.0e4f, false, 6005},
      {128, 2, 16, 32768, 1, MaskPattern::kCausal, -1.0e4f, true, 6006},
      {128, 2, 16, 32768, 16, MaskPattern::kMaskedTail, -INFINITY, false, 6007},
      {128, 2, 16, 65536, 1, MaskPattern::kCausal, -1.0e4f, true, 6008},
      {128, 2, 16, 65536, 16, MaskPattern::kMaskedTail, -1.0e4f, false, 6009},
      {128, 4, 12, 65536, 1, MaskPattern::kCausal, -1.0e4f, true, 6010},
  };
  for (const RefCase& c : cases) {
    RunRefCase(c);
  }

  // At seq=2048 both fast-row and legacy paths use chunk=32, splits=64, so
  // kBatch=2, kQuadBatch=2, and hoisted mask_rows==1 must match legacy bits.
  constexpr int kDepth = 128;
  constexpr int kHeads = 2;
  constexpr int kRows = 16;
  constexpr int kSeq = 2048;
  const size_t q_elems = static_cast<size_t>(kHeads) * kRows * kDepth;
  const size_t kv_elems = static_cast<size_t>(kHeads) * kSeq * kDepth;
  const size_t out_bytes = q_elems * sizeof(uint16_t);
  XorShift rng(6099);
  const float q_scale = 0.5f / std::sqrt(static_cast<float>(kDepth));
  std::vector<uint16_t> q_bits(q_elems);
  for (uint16_t& bits : q_bits) {
    bits = FloatToBf16Bits(q_scale * rng.NextSigned());
  }
  std::vector<uint16_t> k_bits(kv_elems), v_bits(kv_elems);
  for (size_t i = 0; i < kv_elems; ++i) {
    k_bits[i] = FloatToHalfBits(0.5f * rng.NextSigned());
    v_bits[i] = FloatToHalfBits(2.0f * rng.NextSigned());
  }
  const std::vector<uint8_t> mask = BuildMask(1, kSeq, MaskPattern::kCausal);
  auto d_q = Upload(q_bits);
  auto d_k = Upload(k_bits);
  auto d_v = Upload(v_bits);
  auto d_mask = Upload(mask);
  auto d_out = AllocateCuda(out_bytes);
  auto d_ws = AllocateCuda(
      LiteRtNvidiaDecodeAttentionWorkspaceBytes(kHeads, kRows, kSeq, kDepth));
  ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

  std::vector<uint16_t> fast_out(q_elems), legacy_out(q_elems);
  for (const int32_t mode : {1, 0}) {
    const ScopedFastRow scope(mode);
    ASSERT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                  d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
                  static_cast<const bool*>(d_mask.get()), /*mask_rows=*/1,
                  kHeads, kRows, kSeq, kDepth, -1.0e4f, d_out.get(), d_ws.get(),
                  /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto& dst = mode != 0 ? fast_out : legacy_out;
    ASSERT_EQ(cudaMemcpy(dst.data(), d_out.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  EXPECT_EQ(std::memcmp(fast_out.data(), legacy_out.data(), out_bytes), 0);
}

TEST(DecodeAttentionTest, FastRowMatchesLegacyBitForBit) {
  struct BitCase {
    int heads;
    int rows;
    int seq;
    int mask_rows;
    MaskPattern pattern;
    bool bf16;
    uint32_t seed;
  };
  // Covers rows {5, 6, 7, 8}, heads {1, 2, 4},
  // seq {1000, 1024, 4096, 65536, 262144}, mask_rows {1, rows},
  // causal / masked tail, FP16 and BF16.
  const BitCase cases[] = {
      {1, 5, 1000, 1, MaskPattern::kCausal, true, 5001},
      {2, 6, 1000, 6, MaskPattern::kMaskedTail, false, 5002},
      {4, 7, 1024, 1, MaskPattern::kCausal, false, 5003},
      {2, 8, 1024, 8, MaskPattern::kMaskedTail, true, 5004},
      {1, 8, 4096, 8, MaskPattern::kCausal, false, 5005},
      {4, 5, 4096, 5, MaskPattern::kMaskedTail, true, 5006},
      {2, 6, 65536, 1, MaskPattern::kCausal, true, 5007},
      {4, 8, 65536, 8, MaskPattern::kMaskedTail, false, 5008},
      {2, 8, 262144, 1, MaskPattern::kCausal, true, 5009},
      {2, 8, 262144, 8, MaskPattern::kMaskedTail, false, 5010},
      {1, 5, 262144, 5, MaskPattern::kCausal, false, 5011},
      {4, 7, 262144, 1, MaskPattern::kMaskedTail, true, 5012},
  };
  constexpr int kDepth = 512;
  constexpr float kFill = -1.0e4f;

  for (const BitCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "heads=" << c.heads << " rows=" << c.rows
                 << " seq=" << c.seq << " mask_rows=" << c.mask_rows
                 << " pattern=" << static_cast<int>(c.pattern)
                 << " bf16=" << c.bf16);
    const size_t q_elems = static_cast<size_t>(c.heads) * c.rows * kDepth;
    const size_t kv_elems = static_cast<size_t>(c.heads) * c.seq * kDepth;
    const size_t out_bytes = q_elems * sizeof(uint16_t);
    XorShift rng(c.seed);
    const float q_scale = 0.5f / std::sqrt(static_cast<float>(kDepth));
    std::vector<uint16_t> q_bits(q_elems);
    for (uint16_t& bits : q_bits) {
      const float v = q_scale * rng.NextSigned();
      bits = c.bf16 ? FloatToBf16Bits(v) : FloatToHalfBits(v);
    }
    std::vector<uint16_t> k_bits(kv_elems);
    std::vector<uint16_t> v_bits(kv_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
      k_bits[i] = FloatToHalfBits(0.5f * rng.NextSigned());
      v_bits[i] = FloatToHalfBits(2.0f * rng.NextSigned());
    }
    const std::vector<uint8_t> mask = BuildMask(c.mask_rows, c.seq, c.pattern);

    auto d_q = Upload(q_bits);
    auto d_k = Upload(k_bits);
    auto d_v = Upload(v_bits);
    auto d_mask = Upload(mask);
    auto d_out = AllocateCuda(out_bytes);
    auto d_ws = AllocateCuda(LiteRtNvidiaDecodeAttentionWorkspaceBytes(
        c.heads, c.rows, c.seq, kDepth));
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

    auto run = [&](int32_t fast_row, std::vector<uint16_t>* out) {
      const ScopedFastRow fast_scope(fast_row);
      ASSERT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                    d_q.get(), c.bf16, d_k.get(), d_v.get(),
                    static_cast<const bool*>(d_mask.get()), c.mask_rows,
                    c.heads, c.rows, c.seq, kDepth, kFill, d_out.get(),
                    d_ws.get(), /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      out->resize(q_elems);
      ASSERT_EQ(cudaMemcpy(out->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint16_t> fast_out, legacy_out;
    run(/*fast_row=*/1, &fast_out);
    run(/*fast_row=*/0, &legacy_out);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    EXPECT_TRUE(std::any_of(fast_out.begin(), fast_out.end(),
                            [](uint16_t v) { return v != 0; }));
    EXPECT_EQ(std::memcmp(fast_out.data(), legacy_out.data(), out_bytes), 0)
        << "FAST_ROW=1 vs FAST_ROW=0 mismatch";
  }
}

TEST(DecodeAttentionTest, NonMultipleOf16CacheLengthsMatchReference) {
  // Covers cache lengths that are not multiples of 16 (including odd lengths
  // across 32-key and 64-key chunk boundaries), all supported depths
  // {128, 256, 512}, rows up to 16 across all row-cap buckets (including
  // grouped chunk shapes from PlanAttentionRows), and masks whose only visible
  // keys lie in the trailing partial chunk.
  const RefCase cases[] = {
      // Very short odd / non-16 caches (< 1 chunk).
      {128, 2, 1, 1, 1, MaskPattern::kCausal, -1.0e4f, false, 6001},
      {256, 2, 3, 5, 3, MaskPattern::kTailOnly, -1.0e4f, true, 6002},
      {512, 2, 7, 13, 7, MaskPattern::kTailOnly, -INFINITY, false, 6003},
      {256, 4, 15, 17, 15, MaskPattern::kCausal, -1.0e4f, true, 6004},
      {512, 2, 16, 31, 1, MaskPattern::kTailOnly, -1.0e4f, false, 6005},
      // Chunk-32 and chunk-64 boundaries (33, 37, 63, 65, 131).
      {128, 4, 2, 33, 2, MaskPattern::kCausal, -1.0e4f, true, 6006},
      {128, 2, 6, 37, 6, MaskPattern::kTailOnly, -1.0e4f, false, 6007},
      {256, 2, 9, 63, 9, MaskPattern::kHoles, -1.0e4f, true, 6008},
      {512, 4, 12, 65, 1, MaskPattern::kTailOnly, -INFINITY, true, 6009},
      {128, 2, 13, 131, 13, MaskPattern::kMaskedTail, -1.0e4f, false, 6010},
      // Extended-cache lengths (power-of-two base + odd/non-16 delta),
      // including 2689 across the default chunk-32 -> chunk-64 transition.
      {256, 2, 4, 261, 4, MaskPattern::kTailOnly, -1.0e4f, true, 6011},
      {512, 2, 5, 513, 5, MaskPattern::kTailOnly, -1.0e4f, true, 6012},
      {256, 4, 8, 517, 8, MaskPattern::kCausal, -1.0e4f, false, 6013},
      {128, 4, 16, 523, 16, MaskPattern::kTailOnly, -INFINITY, true, 6014},
      {512, 2, 10, 1025, 1, MaskPattern::kTailOnly, -1.0e4f, false, 6015},
      {256, 2, 14, 1029, 14, MaskPattern::kHoles, -1.0e4f, true, 6016},
      {512, 2, 6, 2689, 6, MaskPattern::kTailOnly, -1.0e4f, true, 6017},
      {256, 2, 11, 4097, 11, MaskPattern::kCausal, -1.0e4f, false, 6018},
      {512, 4, 16, 4101, 16, MaskPattern::kNull, -1.0e4f, true, 6019},
      {128, 2, 8, 4103, 1, MaskPattern::kTailOnly, -1.0e4f, true, 6020},
  };
  for (const RefCase& c : cases) {
    RunRefCase(c);
  }
}

TEST(DecodeAttentionTest, FastRowMatchesLegacyBitForBitOnOddCacheLengths) {
  // Exercises both pair-shuffle (depth 512) and quad-shuffle (depth 128, 256)
  // fast-row paths against the legacy path across all fast-row buckets (5..16)
  // at odd and non-multiple-of-16 cache lengths.
  struct BitCase {
    int depth;
    int heads;
    int rows;
    int seq;
    int mask_rows;
    MaskPattern pattern;
    bool bf16;
    uint32_t seed;
  };
  const BitCase cases[] = {
      {128, 2, 5, 37, 5, MaskPattern::kTailOnly, false, 7001},
      {128, 2, 12, 517, 1, MaskPattern::kCausal, true, 7002},
      {128, 2, 16, 4101, 16, MaskPattern::kTailOnly, false, 7003},
      {256, 2, 7, 65, 7, MaskPattern::kTailOnly, true, 7004},
      {256, 2, 9, 1029, 9, MaskPattern::kHoles, false, 7005},
      {256, 2, 15, 2689, 1, MaskPattern::kTailOnly, true, 7006},
      {512, 2, 5, 17, 5, MaskPattern::kTailOnly, true, 7007},
      {512, 2, 8, 513, 8, MaskPattern::kCausal, false, 7008},
      {512, 2, 12, 1025, 12, MaskPattern::kTailOnly, true, 7009},
      {512, 2, 16, 4097, 16, MaskPattern::kTailOnly, false, 7010},
  };
  constexpr float kFill = -1.0e4f;

  for (const BitCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "depth=" << c.depth << " heads=" << c.heads
                 << " rows=" << c.rows << " seq=" << c.seq
                 << " mask_rows=" << c.mask_rows
                 << " pattern=" << static_cast<int>(c.pattern)
                 << " bf16=" << c.bf16);
    const size_t q_elems = static_cast<size_t>(c.heads) * c.rows * c.depth;
    const size_t kv_elems = static_cast<size_t>(c.heads) * c.seq * c.depth;
    const size_t out_bytes = q_elems * sizeof(uint16_t);
    XorShift rng(c.seed);
    const float q_scale = 0.5f / std::sqrt(static_cast<float>(c.depth));
    std::vector<uint16_t> q_bits(q_elems);
    for (uint16_t& bits : q_bits) {
      const float v = q_scale * rng.NextSigned();
      bits = c.bf16 ? FloatToBf16Bits(v) : FloatToHalfBits(v);
    }
    std::vector<uint16_t> k_bits(kv_elems);
    std::vector<uint16_t> v_bits(kv_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
      k_bits[i] = FloatToHalfBits(0.5f * rng.NextSigned());
      v_bits[i] = FloatToHalfBits(2.0f * rng.NextSigned());
    }
    const std::vector<uint8_t> mask = BuildMask(c.mask_rows, c.seq, c.pattern);

    auto d_q = Upload(q_bits);
    auto d_k = Upload(k_bits);
    auto d_v = Upload(v_bits);
    auto d_mask = Upload(mask);
    auto d_out = AllocateCuda(out_bytes);
    auto d_ws = AllocateCuda(LiteRtNvidiaDecodeAttentionWorkspaceBytes(
        c.heads, c.rows, c.seq, c.depth));
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

    auto run = [&](int32_t fast_row, std::vector<uint16_t>* out) {
      const ScopedFastRow fast_scope(fast_row);
      ASSERT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                    d_q.get(), c.bf16, d_k.get(), d_v.get(),
                    static_cast<const bool*>(d_mask.get()), c.mask_rows,
                    c.heads, c.rows, c.seq, c.depth, kFill, d_out.get(),
                    d_ws.get(), /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      out->resize(q_elems);
      ASSERT_EQ(cudaMemcpy(out->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint16_t> fast_out, legacy_out;
    run(/*fast_row=*/1, &fast_out);
    run(/*fast_row=*/0, &legacy_out);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    EXPECT_TRUE(std::any_of(fast_out.begin(), fast_out.end(),
                            [](uint16_t v) { return v != 0; }));
    EXPECT_EQ(fast_out, legacy_out) << "FAST_ROW=1 vs FAST_ROW=0 mismatch";
  }
}

TEST(DecodeAttentionTest, RejectsInvalidArgumentsAndRestoresSwitches) {
  uint16_t sentinel = 0;
  bool mask = true;
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                nullptr, true, &sentinel, &sentinel, &mask, 1, 2, 8, 64, 512,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                &sentinel, true, &sentinel, &sentinel, &mask, 1, 2, 8, 64, 512,
                -1.0e4f, &sentinel, nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                &sentinel, true, &sentinel, &sentinel, &mask, 1, 2, 17, 64, 512,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                &sentinel, true, &sentinel, &sentinel, &mask, 3, 2, 8, 64, 512,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                &sentinel, true, &sentinel, &sentinel, &mask, 1, 2, 8, 64, 384,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);

  const bool default_fast = LiteRtNvidiaDecodeAttentionFastRowEnabled();
  {
    const ScopedFastRow off(0);
    EXPECT_FALSE(LiteRtNvidiaDecodeAttentionFastRowEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionFastRowEnabled(), default_fast);
  {
    const ScopedFastRow on(1);
    EXPECT_TRUE(LiteRtNvidiaDecodeAttentionFastRowEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionFastRowEnabled(), default_fast);
}

TEST(DecodeAttentionTest, DISABLED_BenchmarkGlobalDecode) {
  constexpr int kDepth = 512;
  constexpr int kHeads = 2;
  constexpr int kRows = 8;
  constexpr float kFill = -1.0e4f;

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaEvent_t start = nullptr, stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);

  for (const int seq : {4096, 65536, 131072, 262144}) {
    const size_t q_bytes =
        static_cast<size_t>(kHeads) * kRows * kDepth * sizeof(uint16_t);
    const size_t kv_bytes =
        static_cast<size_t>(kHeads) * seq * kDepth * sizeof(uint16_t);
    auto d_q = AllocateCuda(q_bytes);
    auto d_k = AllocateCuda(kv_bytes);
    auto d_v = AllocateCuda(kv_bytes);
    std::vector<uint8_t> host_mask(static_cast<size_t>(seq), 1);
    auto d_mask = Upload(host_mask);
    auto d_out = AllocateCuda(q_bytes);
    auto d_ws = AllocateCuda(
        LiteRtNvidiaDecodeAttentionWorkspaceBytes(kHeads, kRows, seq, kDepth));
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);
    ASSERT_EQ(cudaMemset(d_q.get(), 0, q_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_k.get(), 0, kv_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_v.get(), 0, kv_bytes), cudaSuccess);

    const double kv_gb = 2.0 * static_cast<double>(kv_bytes) / 1.0e9;
    const int stream_iters = seq >= 131072 ? 100 : 500;
    const int graph_calls = seq >= 131072 ? 20 : 50;
    const int graph_iters = seq >= 131072 ? 5 : 10;

    for (const int32_t fast_row : {0, 1}) {
      const ScopedFastRow fast(fast_row);
      auto launch = [&](cudaStream_t s) {
        return LiteRtNvidiaLaunchDecodeAttention(
            d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
            static_cast<const bool*>(d_mask.get()), /*mask_rows=*/1, kHeads,
            kRows, seq, kDepth, kFill, d_out.get(), d_ws.get(), s);
      };
      for (int i = 0; i < 20; ++i) ASSERT_EQ(launch(stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int i = 0; i < stream_iters; ++i) {
        ASSERT_EQ(launch(stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float stream_ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&stream_ms, start, stop), cudaSuccess);
      const double stream_us = stream_ms * 1000.0 / stream_iters;

      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      for (int i = 0; i < graph_calls; ++i) {
        ASSERT_EQ(launch(stream), cudaSuccess);
      }
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int i = 0; i < graph_iters; ++i) {
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float graph_ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&graph_ms, start, stop), cudaSuccess);
      const double graph_us =
          graph_ms * 1000.0 / (static_cast<double>(graph_iters) * graph_calls);

      std::printf(
          "DECODE_BENCH d=512 h=2 r=8 seq=%6d FAST_ROW=%d  "
          "stream=%8.2f us (%6.1f GB/s)  graph=%8.2f us (%6.1f GB/s)\n",
          seq, fast_row, stream_us, kv_gb / (stream_us * 1.0e-6), graph_us,
          kv_gb / (graph_us * 1.0e-6));

      ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamDestroy(stream);
}

}  // namespace
