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

// The decode attention over several sequence slots in one launch
// (decode_attention_slots.h) against the single-sequence launches
// (decode_attention.h) run on each slot alone: every slot's output must be
// theirs byte for byte, for 1 to 8 slots at different positions, over the
// shapes and cache types of Gemma 4's decode steps. A second test times one
// launch against the slots' separate launches on the 26B's shapes.

#include "litert/vendors/nvidia/trtllm/decode_attention_slots.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"
#include "litert/vendors/nvidia/trtllm/slot_test_util.h"

namespace {

using litert::nvidia::slot_test::Device;
using litert::nvidia::slot_test::Upload;

// A reproducible stream of bits.
class Random {
 public:
  explicit Random(uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint32_t Next() {
    state_ = state_ * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(state_ >> 33);
  }

 private:
  uint64_t state_;
};

// Finite FP16 values of magnitude 2^-5 to 2, either sign.
std::vector<uint16_t> RandomHalves(size_t count, uint64_t seed) {
  Random random(seed);
  std::vector<uint16_t> values(count);
  for (uint16_t& v : values) {
    const uint32_t bits = random.Next();
    v = static_cast<uint16_t>(((bits & 1) << 15) |
                              ((10 + (bits >> 1) % 6) << 10) |
                              ((bits >> 8) & 0x3ff));
  }
  return values;
}

// Finite BF16 values of magnitude 2^-5 to 2, either sign.
std::vector<uint16_t> RandomBf16(size_t count, uint64_t seed) {
  Random random(seed);
  std::vector<uint16_t> values(count);
  for (uint16_t& v : values) {
    const uint32_t bits = random.Next();
    v = static_cast<uint16_t>(((bits & 1) << 15) |
                              ((122 + (bits >> 1) % 6) << 7) |
                              ((bits >> 8) & 0x7f));
  }
  return values;
}

// Smaller finite BF16 values (~2^-8 to 2^-2) so Q.K stays O(1) over long
// contexts and softmax spreads weight across many keys and splits.
std::vector<uint16_t> RandomScaledBf16(size_t count, uint64_t seed) {
  Random random(seed);
  std::vector<uint16_t> values(count);
  for (uint16_t& v : values) {
    const uint32_t bits = random.Next();
    v = static_cast<uint16_t>(((bits & 1) << 15) |
                              ((119 + (bits >> 1) % 6) << 7) |
                              ((bits >> 8) & 0x7f));
  }
  return values;
}

// Smaller finite FP16 values (~2^-8 to 2^-2) for q_bf16=false reference tests.
std::vector<uint16_t> RandomScaledHalves(size_t count, uint64_t seed) {
  Random random(seed);
  std::vector<uint16_t> values(count);
  for (uint16_t& v : values) {
    const uint32_t bits = random.Next();
    v = static_cast<uint16_t>(((bits & 1) << 15) |
                              ((7 + (bits >> 1) % 6) << 10) |
                              ((bits >> 8) & 0x3ff));
  }
  return values;
}

float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t word = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
  const uint32_t exp = (bits >> 10) & 0x1fu;
  const uint32_t frac = bits & 0x3ffu;
  uint32_t word = 0;
  if (exp == 0) {
    if (frac == 0) {
      word = sign;
    } else {
      float f = static_cast<float>(frac) * (1.0f / 16777216.0f);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    word = sign | 0x7f800000u | (frac << 13);
  } else {
    word = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

class ScopedDecodeAttentionFastRow {
 public:
  explicit ScopedDecodeAttentionFastRow(int32_t fast_row) {
    LiteRtNvidiaSetDecodeAttentionFastRow(fast_row);
  }
  ~ScopedDecodeAttentionFastRow() { LiteRtNvidiaSetDecodeAttentionFastRow(-1); }
  ScopedDecodeAttentionFastRow(const ScopedDecodeAttentionFastRow&) = delete;
  ScopedDecodeAttentionFastRow& operator=(const ScopedDecodeAttentionFastRow&) =
      delete;
};

std::vector<int8_t> RandomBytes(size_t count, uint64_t seed) {
  Random random(seed);
  std::vector<int8_t> values(count);
  for (int8_t& v : values) v = static_cast<int8_t>(random.Next() >> 3);
  return values;
}

struct Config {
  const char* name;
  bool q_bf16;
  bool int8;     // INT8 caches (per-tensor quantized), else FP16
  bool columns;  // INT8 value caches stored [heads, depth, cache_len]
  int heads, rows, depth, cache_len;
  int window;     // INT8 only: keys read from each slot's own window start
  int mask_rows;  // 1 or rows
  bool ring;      // a ring cache: slots past the wrap see every key
};

// One slot's buffers on the device, and where the sequence stands.
struct Slot {
  Device q, k, v, mask, window_start, single, batched;
  int position = 0;
};

constexpr float kFill = -10000.0f;
const LiteRtNvidiaInt8CacheParams kInt8Rows = {0.0125f, -3, 0.02f, 5, false};
const LiteRtNvidiaInt8CacheParams kInt8Columns = {0.0125f, -3, 0.02f, 5, true};

// The slots of a step: slot i at its own position (so many keys visible to
// its rows; a ring cache past its wrap shows every key; with mask_rows ==
// rows, row r sees r keys fewer, as a verify step's rows do), its own
// window start where the launch reads a window.
std::vector<Slot> MakeSlots(const Config& c, int slots, uint64_t seed) {
  std::vector<Slot> result(slots);
  const size_t q_elems = static_cast<size_t>(c.heads) * c.rows * c.depth;
  const size_t cache_elems =
      static_cast<size_t>(c.heads) * c.cache_len * c.depth;
  for (int i = 0; i < slots; ++i) {
    Slot& slot = result[i];
    const uint64_t s = seed * 1000 + i * 10;
    const auto q = c.q_bf16 ? RandomBf16(q_elems, s) : RandomHalves(q_elems, s);
    slot.q = Upload(q.data(), q_elems * 2);
    if (c.int8) {
      const auto k = RandomBytes(cache_elems, s + 1);
      const auto v = RandomBytes(cache_elems, s + 2);
      slot.k = Upload(k.data(), cache_elems);
      slot.v = Upload(v.data(), cache_elems);
    } else {
      const auto k = RandomHalves(cache_elems, s + 1);
      const auto v = RandomHalves(cache_elems, s + 2);
      slot.k = Upload(k.data(), cache_elems * 2);
      slot.v = Upload(v.data(), cache_elems * 2);
    }
    // Slot 0 is a few tokens in, the last slot at the end of the cache (a
    // ring: wrapped), the others in between.
    slot.position = i == 0
                        ? std::min(5, c.cache_len)
                        : static_cast<int>(static_cast<int64_t>(c.cache_len) *
                                           (i + 1) / slots);
    std::vector<uint8_t> mask(static_cast<size_t>(c.mask_rows) * c.cache_len,
                              0);
    for (int r = 0; r < c.mask_rows; ++r) {
      const bool wrapped = c.ring && slot.position >= c.cache_len;
      const int visible =
          wrapped ? c.cache_len
                  : std::max(1, slot.position - (c.mask_rows - 1 - r));
      std::fill_n(mask.begin() + static_cast<size_t>(r) * c.cache_len,
                  std::min(visible, c.cache_len), 1);
    }
    slot.mask = Upload(mask.data(), mask.size());
    if (c.window != c.cache_len) {
      // A window that ends at the slot's position, on a multiple of 16.
      const int32_t start = std::max(0, std::min(c.cache_len - c.window,
                                                 slot.position - c.window)) /
                            16 * 16;
      slot.window_start = Upload(&start, sizeof(start));
    }
    slot.single = Upload(nullptr, q_elems * 2);
    slot.batched = Upload(nullptr, q_elems * 2);
    EXPECT_TRUE(slot.q && slot.k && slot.v && slot.mask && slot.single &&
                slot.batched);
  }
  return result;
}

cudaError_t LaunchSingle(const Config& c, const Slot& slot, void* workspace,
                         cudaStream_t stream) {
  const bool* mask = static_cast<const bool*>(slot.mask.get());
  if (c.int8) {
    return LiteRtNvidiaLaunchDecodeAttentionInt8Window(
        slot.q.get(), c.q_bf16, slot.k.get(), slot.v.get(),
        c.columns ? &kInt8Columns : &kInt8Rows, mask, c.mask_rows, c.heads,
        c.rows, c.cache_len, c.window,
        static_cast<const int32_t*>(slot.window_start.get()), c.depth, kFill,
        slot.single.get(), workspace, stream);
  }
  return LiteRtNvidiaLaunchDecodeAttention(
      slot.q.get(), c.q_bf16, slot.k.get(), slot.v.get(), mask, c.mask_rows,
      c.heads, c.rows, c.cache_len, c.depth, kFill, slot.single.get(),
      workspace, stream);
}

cudaError_t LaunchSlots(const Config& c, const std::vector<Slot>& slots,
                        void* workspace, cudaStream_t stream) {
  std::vector<LiteRtNvidiaDecodeAttentionSlot> table(slots.size());
  for (size_t i = 0; i < slots.size(); ++i) {
    table[i] = {slots[i].q.get(),
                slots[i].k.get(),
                slots[i].v.get(),
                static_cast<const bool*>(slots[i].mask.get()),
                static_cast<const int32_t*>(slots[i].window_start.get()),
                slots[i].batched.get()};
  }
  return LiteRtNvidiaLaunchDecodeAttentionSlots(
      table.data(), static_cast<int32_t>(table.size()), c.q_bf16,
      c.int8 ? (c.columns ? &kInt8Columns : &kInt8Rows) : nullptr, c.mask_rows,
      c.heads, c.rows, c.cache_len, c.window, c.depth, kFill, workspace,
      stream);
}

// The decode steps' attention shapes: Gemma 4 26B-A4B and 12B (FP16 caches;
// sliding layers over a ring of 1,024 keys, global layers over the whole
// context, short and long), E4B and E2B (INT8 caches, the value cache as
// the model stores it or as rows, the local layers through a window), and
// a verify step's rows with a mask row each.
const Config kConfigs[] = {
    {"26b local", true, false, false, 8, 2, 256, 1024, 1024, 1, true},
    {"26b global 2k", true, false, false, 2, 8, 512, 2048, 2048, 1, false},
    {"26b global 9k", true, false, false, 2, 8, 512, 9216, 9216, 1, false},
    {"d512 2-kv global 16k+", true, false, false, 2, 8, 512, 16384, 16384, 1,
     false},
    // Either side of the length where many rows' blocks go from 32 to 64 keys.
    {"global 2,688", true, false, false, 2, 8, 512, 2688, 2688, 1, false},
    {"global 2,720", true, false, false, 2, 8, 512, 2720, 2720, 1, false},
    {"12b local", true, false, false, 4, 2, 256, 1024, 1024, 1, true},
    {"12b global 9k", true, false, false, 1, 8, 512, 9216, 9216, 1, false},
    {"fp16 queries", false, false, false, 4, 4, 128, 512, 512, 1, true},
    {"verify rows", true, false, false, 8, 10, 256, 1024, 1024, 10, false},
    {"e4b local window", true, true, true, 2, 4, 256, 2048, 512, 1, false},
    {"e4b global", true, true, true, 1, 8, 512, 2048, 2048, 1, false},
    {"e2b global 9k", true, true, true, 1, 8, 512, 9216, 9216, 1, false},
    {"int8 value rows", true, true, false, 2, 4, 256, 1024, 1024, 1, true},
    {"int8 rows window", false, true, false, 4, 16, 128, 1024, 256, 16, false},
};

// Runs first so a fresh process captures under cudaStreamCaptureModeGlobal
// before any uncaptured launch caches function attributes.
TEST(DecodeAttentionSlotsTest, FastRowWorksUnderCudaGraphCapture) {
  const ScopedDecodeAttentionFastRow mode(1);
  EXPECT_TRUE(LiteRtNvidiaDecodeAttentionFastRowEnabled());
  const Config c = {"d512 2-kv global 16k+ capture",
                    true,
                    false,
                    false,
                    2,
                    8,
                    512,
                    16384,
                    16384,
                    1,
                    false};
  const std::vector<Slot> step = MakeSlots(c, 2, 41);
  const size_t single_ws_bytes = LiteRtNvidiaDecodeAttentionWorkspaceBytes(
      c.heads, c.rows, c.window, c.depth);
  const size_t slots_ws_bytes = LiteRtNvidiaDecodeAttentionSlotsWorkspaceBytes(
      2, c.heads, c.rows, c.window, c.depth);
  Device single_ws = Upload(nullptr, single_ws_bytes);
  Device slots_ws = Upload(nullptr, slots_ws_bytes);
  ASSERT_TRUE(single_ws && slots_ws);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(LaunchSingle(c, step[0], single_ws.get(), stream), cudaSuccess);
  ASSERT_EQ(LaunchSlots(c, step, slots_ws.get(), stream), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);

  const size_t out_bytes =
      static_cast<size_t>(c.heads) * c.rows * c.depth * sizeof(uint16_t);
  std::vector<uint8_t> single(out_bytes), batched(out_bytes);
  ASSERT_EQ(cudaMemcpy(single.data(), step[0].single.get(), out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(batched.data(), step[0].batched.get(), out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_TRUE(std::any_of(single.begin(), single.end(),
                          [](uint8_t b) { return b != 0; }));
  EXPECT_EQ(std::memcmp(single.data(), batched.data(), out_bytes), 0);

  {
    const ScopedDecodeAttentionFastRow legacy(0);
    EXPECT_FALSE(LiteRtNvidiaDecodeAttentionFastRowEnabled());
  }
}

TEST(DecodeAttentionSlotsTest, FastRowMatchesFp32ReferenceAndLegacyFallback) {
  struct RefCase {
    const char* name;
    int heads, rows, depth, seq, mask_rows;
    bool q_bf16;
  };
  const RefCase cases[] = {
      {"d512 8 rows 2k mask1", 2, 8, 512, 2048, 1, true},
      {"d512 8 rows 1k+1 mask1", 2, 8, 512, 1025, 1, true},
      {"d512 8 rows 2k+1 mask1", 2, 8, 512, 2049, 1, true},
      {"d512 8 rows 1k+1 mask1 fp16", 2, 8, 512, 1025, 1, false},
      {"d512 8 rows 32k", 2, 8, 512, 32768, 1, true},
      {"d256 10 rows 1k (verify local)", 8, 10, 256, 1024, 10, true},
      {"d256 9 rows 1k", 4, 9, 256, 1024, 9, true},
      {"d256 12 rows 1k", 4, 12, 256, 1024, 12, true},
      {"d128 12 rows 512", 2, 12, 128, 512, 1, false},
      {"d512 12 rows 2k", 2, 12, 512, 2048, 12, true},
      {"d512 8 rows tail 135", 2, 8, 512, 135, 8, true},
      {"d256 10 rows tail 37", 2, 10, 256, 37, 10, true},
      {"d128 8 rows tail 100", 2, 8, 128, 100, 1, true},
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const RefCase& c = cases[ci];
    SCOPED_TRACE(c.name);
    const size_t q_elems = static_cast<size_t>(c.heads) * c.rows * c.depth;
    const size_t kv_elems = static_cast<size_t>(c.heads) * c.seq * c.depth;
    const uint64_t seed = 100 + ci * 17;
    const std::vector<uint16_t> q = c.q_bf16
                                        ? RandomScaledBf16(q_elems, seed)
                                        : RandomScaledHalves(q_elems, seed);
    const std::vector<uint16_t> k = RandomHalves(kv_elems, seed + 1);
    const std::vector<uint16_t> v = RandomHalves(kv_elems, seed + 2);
    std::vector<uint8_t> mask(static_cast<size_t>(c.mask_rows) * c.seq, 0);
    for (int r = 0; r < c.mask_rows; ++r) {
      const int visible = std::max(1, c.seq - r * 3 - (c.seq > 16 ? 5 : 0));
      std::fill_n(mask.begin() + static_cast<size_t>(r) * c.seq, visible, 1);
    }

    // Exact FP32 host reference.
    std::vector<float> ref(q_elems, 0.0f);
    std::vector<float> scores(c.seq);
    for (int h = 0; h < c.heads; ++h) {
      const uint16_t* k_h = k.data() + static_cast<size_t>(h) * c.seq * c.depth;
      const uint16_t* v_h = v.data() + static_cast<size_t>(h) * c.seq * c.depth;
      for (int r = 0; r < c.rows; ++r) {
        const uint16_t* q_r =
            q.data() + (static_cast<size_t>(h) * c.rows + r) * c.depth;
        const uint8_t* m_r =
            mask.data() + static_cast<size_t>(c.mask_rows == 1 ? 0 : r) * c.seq;
        float max_score = -INFINITY;
        for (int j = 0; j < c.seq; ++j) {
          float s = kFill;
          if (m_r[j]) {
            float dot = 0.0f;
            const uint16_t* k_j = k_h + static_cast<size_t>(j) * c.depth;
            for (int d = 0; d < c.depth; ++d) {
              const float q_val =
                  c.q_bf16 ? Bf16BitsToFloat(q_r[d]) : HalfBitsToFloat(q_r[d]);
              dot += q_val * HalfBitsToFloat(k_j[d]);
            }
            s = dot;
          }
          scores[j] = s;
          if (s > max_score) max_score = s;
        }
        double sum = 0.0;
        for (int j = 0; j < c.seq; ++j) {
          const float p = std::exp(scores[j] - max_score);
          scores[j] = p;
          sum += p;
        }
        float* out_r =
            ref.data() + (static_cast<size_t>(h) * c.rows + r) * c.depth;
        for (int j = 0; j < c.seq; ++j) {
          const float w = scores[j];
          if (w == 0.0f) continue;
          const uint16_t* v_j = v_h + static_cast<size_t>(j) * c.depth;
          for (int d = 0; d < c.depth; ++d) {
            out_r[d] += w * HalfBitsToFloat(v_j[d]);
          }
        }
        const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
        for (int d = 0; d < c.depth; ++d) {
          out_r[d] *= inv;
        }
      }
    }

    Device d_q = Upload(q.data(), q_elems * sizeof(uint16_t));
    Device d_k = Upload(k.data(), kv_elems * sizeof(uint16_t));
    Device d_v = Upload(v.data(), kv_elems * sizeof(uint16_t));
    Device d_mask = Upload(mask.data(), mask.size());
    Device d_single = Upload(nullptr, q_elems * sizeof(uint16_t));
    Device d_slots = Upload(nullptr, q_elems * sizeof(uint16_t));
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_single && d_slots);

    const auto run_mode = [&](int32_t fast_row, std::vector<uint16_t>* out,
                              std::vector<uint16_t>* slot_out) {
      const ScopedDecodeAttentionFastRow mode(fast_row);
      Device ws = Upload(nullptr, LiteRtNvidiaDecodeAttentionWorkspaceBytes(
                                      c.heads, c.rows, c.seq, c.depth));
      ASSERT_TRUE(ws);
      ASSERT_EQ(
          LiteRtNvidiaLaunchDecodeAttention(
              d_q.get(), c.q_bf16, d_k.get(), d_v.get(),
              static_cast<const bool*>(d_mask.get()), c.mask_rows, c.heads,
              c.rows, c.seq, c.depth, kFill, d_single.get(), ws.get(), nullptr),
          cudaSuccess);
      LiteRtNvidiaDecodeAttentionSlot slot = {
          d_q.get(), d_k.get(),
          d_v.get(), static_cast<const bool*>(d_mask.get()),
          nullptr,   d_slots.get()};
      ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttentionSlots(
                    &slot, 1, c.q_bf16, nullptr, c.mask_rows, c.heads, c.rows,
                    c.seq, c.seq, c.depth, kFill, ws.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      out->resize(q_elems);
      slot_out->resize(q_elems);
      ASSERT_EQ(cudaMemcpy(out->data(), d_single.get(),
                           q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(slot_out->data(), d_slots.get(),
                           q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(std::memcmp(out->data(), slot_out->data(),
                            q_elems * sizeof(uint16_t)),
                0);
    };

    std::vector<uint16_t> fast_out, fast_slot_out;
    std::vector<uint16_t> legacy_out, legacy_slot_out;
    run_mode(/*fast_row=*/1, &fast_out, &fast_slot_out);
    run_mode(/*fast_row=*/0, &legacy_out, &legacy_slot_out);
    EXPECT_EQ(std::memcmp(fast_out.data(), legacy_out.data(),
                          q_elems * sizeof(uint16_t)),
              0);

    float max_fast_err = 0.0f;
    float max_legacy_err = 0.0f;
    for (size_t i = 0; i < q_elems; ++i) {
      const float fast_v = c.q_bf16 ? Bf16BitsToFloat(fast_out[i])
                                    : HalfBitsToFloat(fast_out[i]);
      const float legacy_v = c.q_bf16 ? Bf16BitsToFloat(legacy_out[i])
                                      : HalfBitsToFloat(legacy_out[i]);
      ASSERT_TRUE(std::isfinite(fast_v)) << "i=" << i;
      ASSERT_TRUE(std::isfinite(legacy_v)) << "i=" << i;
      max_fast_err = std::max(max_fast_err, std::fabs(fast_v - ref[i]));
      max_legacy_err = std::max(max_legacy_err, std::fabs(legacy_v - ref[i]));
    }
    EXPECT_LE(max_fast_err, 5e-3f) << "max_fast_err=" << max_fast_err;
    EXPECT_LE(max_legacy_err, 5e-3f) << "max_legacy_err=" << max_legacy_err;
  }
}

TEST(DecodeAttentionSlotsTest, EverySlotMatchesItsOwnLaunch) {
  for (const Config& c : kConfigs) {
    const size_t out_bytes =
        static_cast<size_t>(c.heads) * c.rows * c.depth * 2;
    for (int slots = 1; slots <= kLiteRtNvidiaDecodeAttentionMaxSlots;
         ++slots) {
      SCOPED_TRACE(std::string(c.name) + ", " + std::to_string(slots) +
                   " slots");
      const std::vector<Slot> step = MakeSlots(c, slots, 7 + slots);
      Device single_ws =
          Upload(nullptr, LiteRtNvidiaDecodeAttentionWorkspaceBytes(
                              c.heads, c.rows, c.window, c.depth));
      Device slots_ws =
          Upload(nullptr, LiteRtNvidiaDecodeAttentionSlotsWorkspaceBytes(
                              slots, c.heads, c.rows, c.window, c.depth));
      ASSERT_TRUE(single_ws && slots_ws);
      for (const Slot& slot : step) {
        ASSERT_EQ(LaunchSingle(c, slot, single_ws.get(), nullptr), cudaSuccess);
      }
      ASSERT_EQ(LaunchSlots(c, step, slots_ws.get(), nullptr), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint8_t> single(out_bytes), batched(out_bytes);
      for (int i = 0; i < slots; ++i) {
        ASSERT_EQ(cudaMemcpy(single.data(), step[i].single.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(batched.data(), step[i].batched.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        // An output that is all zeros would compare equal without a launch.
        EXPECT_TRUE(std::any_of(single.begin(), single.end(),
                                [](uint8_t b) { return b != 0; }));
        EXPECT_EQ(std::memcmp(single.data(), batched.data(), out_bytes), 0)
            << "slot " << i << " at position " << step[i].position;
      }
    }
  }
}

TEST(DecodeAttentionSlotsTest, RejectsInvalidArguments) {
  const Config& c = kConfigs[0];
  const std::vector<Slot> step = MakeSlots(c, 2, 3);
  Device ws = Upload(nullptr, LiteRtNvidiaDecodeAttentionSlotsWorkspaceBytes(
                                  2, c.heads, c.rows, c.window, c.depth));
  ASSERT_TRUE(ws);
  LiteRtNvidiaDecodeAttentionSlot table[9] = {};
  for (int i = 0; i < 9; ++i) {
    const Slot& slot = step[i % 2];
    table[i] = {slot.q.get(), slot.k.get(),
                slot.v.get(), static_cast<const bool*>(slot.mask.get()),
                nullptr,      slot.batched.get()};
  }
  auto launch = [&](int32_t slots, int32_t rows, int32_t window,
                    int32_t depth) {
    return LiteRtNvidiaLaunchDecodeAttentionSlots(
        table, slots, true, nullptr, 1, c.heads, rows, c.cache_len, window,
        depth, kFill, ws.get(), nullptr);
  };
  EXPECT_EQ(launch(0, c.rows, c.cache_len, c.depth), cudaErrorInvalidValue);
  EXPECT_EQ(launch(9, c.rows, c.cache_len, c.depth), cudaErrorInvalidValue);
  EXPECT_EQ(launch(2, 17, c.cache_len, c.depth), cudaErrorInvalidValue);
  EXPECT_EQ(launch(2, c.rows, c.cache_len, 384), cudaErrorInvalidValue);
  // FP16 caches have no window.
  EXPECT_EQ(launch(2, c.rows, c.cache_len / 2, c.depth), cudaErrorInvalidValue);
  table[1].out = nullptr;
  EXPECT_EQ(launch(2, c.rows, c.cache_len, c.depth), cudaErrorInvalidValue);
}

// One launch over R slots against the slots' R launches, each way captured
// as a CUDA graph (as a decode step runs them) and replayed in turn.
TEST(DecodeAttentionSlotsTest, TimesThe26bShapes) {
  struct Shape {
    const char* name;
    int heads, rows, depth, cache_len, visible;
    bool ring;
  };
  const Shape shapes[] = {
      {"local, ring of 1,024 keys", 8, 2, 256, 1024, 1024, true},
      {"global, 1,024 of 2,048 keys", 2, 8, 512, 2048, 1024, false},
      {"global, 8,192 of 9,216 keys", 2, 8, 512, 9216, 8192, false},
  };
  constexpr int kReplays = 200;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaEvent_t begin = nullptr, end = nullptr;
  ASSERT_EQ(cudaEventCreate(&begin), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&end), cudaSuccess);
  for (const Shape& shape : shapes) {
    const Config c = {shape.name,      true,       false,       false,
                      shape.heads,     shape.rows, shape.depth, shape.cache_len,
                      shape.cache_len, 1,          shape.ring};
    const double slot_mb =
        2.0 * shape.heads * shape.visible * shape.depth * 2 / 1048576.0;
    for (const int slots : {1, 2, 3, 4, 8}) {
      std::vector<Slot> step = MakeSlots(c, slots, 11);
      // Every slot at the shape's context.
      std::vector<uint8_t> mask(shape.cache_len, 0);
      std::fill_n(mask.begin(), shape.visible, 1);
      for (Slot& slot : step) {
        ASSERT_EQ(cudaMemcpy(slot.mask.get(), mask.data(), mask.size(),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      Device single_ws =
          Upload(nullptr, LiteRtNvidiaDecodeAttentionWorkspaceBytes(
                              c.heads, c.rows, c.window, c.depth));
      Device slots_ws =
          Upload(nullptr, LiteRtNvidiaDecodeAttentionSlotsWorkspaceBytes(
                              slots, c.heads, c.rows, c.window, c.depth));
      ASSERT_TRUE(single_ws && slots_ws);
      // Warm launches outside the captures (the kernels' attributes).
      for (const Slot& slot : step) {
        ASSERT_EQ(LaunchSingle(c, slot, single_ws.get(), stream), cudaSuccess);
      }
      ASSERT_EQ(LaunchSlots(c, step, slots_ws.get(), stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      cudaGraphExec_t graphs[2] = {};
      for (int way = 0; way < 2; ++way) {
        ASSERT_EQ(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
        if (way == 0) {
          for (const Slot& slot : step) {
            ASSERT_EQ(LaunchSingle(c, slot, single_ws.get(), stream),
                      cudaSuccess);
          }
        } else {
          ASSERT_EQ(LaunchSlots(c, step, slots_ws.get(), stream), cudaSuccess);
        }
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&graphs[way], graph, 0), cudaSuccess);
        cudaGraphDestroy(graph);
      }
      std::vector<float> times[2];
      // The first replays warm the device up and are not counted.
      for (int i = -kReplays / 4; i < kReplays; ++i) {
        for (int way = 0; way < 2; ++way) {
          ASSERT_EQ(cudaEventRecord(begin, stream), cudaSuccess);
          ASSERT_EQ(cudaGraphLaunch(graphs[way], stream), cudaSuccess);
          ASSERT_EQ(cudaEventRecord(end, stream), cudaSuccess);
          ASSERT_EQ(cudaEventSynchronize(end), cudaSuccess);
          float ms = 0.0f;
          ASSERT_EQ(cudaEventElapsedTime(&ms, begin, end), cudaSuccess);
          if (i >= 0) times[way].push_back(ms * 1000.0f);
        }
      }
      for (auto& t : times) std::sort(t.begin(), t.end());
      const float separate = times[0][kReplays / 2];
      const float one = times[1][kReplays / 2];
      std::printf(
          "%s, %d slots: %d launches %.1f us, one launch %.1f us (%.2fx); "
          "%.1f MB of keys and values read either way\n",
          shape.name, slots, slots, separate, one, separate / one,
          slots * slot_mb);
      for (cudaGraphExec_t graph : graphs) cudaGraphExecDestroy(graph);
    }
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaStreamDestroy(stream);
}

}  // namespace
