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

// The mixture-of-experts launches over INT2 expert weights
// (LiteRtNvidiaMoeArena::weight_bits 2: the model file's bytes) against the
// same launches over those weights widened to INT4, which must give the same
// output bits, and against the host reference.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"

extern "C" void LiteRtNvidiaSetMoeDecodeOptOverrideForTest(int32_t mode);

namespace {

namespace ref = litert::nvidia::moe_ext_reference;

struct CudaDeleter {
  void operator()(void* ptr) const { cudaFree(ptr); }
};
using CudaPtr = std::unique_ptr<void, CudaDeleter>;

CudaPtr AllocateCuda(size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, bytes);
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaPtr(ptr);
}

template <typename T>
CudaPtr UploadCuda(const std::vector<T>& host) {
  auto ptr = AllocateCuda(std::max<size_t>(host.size(), 1) * sizeof(T));
  if (!host.empty()) {
    EXPECT_EQ(cudaMemcpy(ptr.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return ptr;
}

// Restores the environment's choice of the decode kernels at scope exit.
struct RestoreDecodeOpt {
  ~RestoreDecodeOpt() { LiteRtNvidiaSetMoeDecodeOptOverrideForTest(-1); }
};

// One projection of the experts: INT2 rows as in a model file, the same rows
// widened to INT4, and compact scales (a byte per block of 32 columns, in
// 255ths of the row's FP16 maximum), which both arenas share.
struct Projection {
  int rows = 0;
  int cols = 0;
  std::vector<uint8_t> int2;       // [rows, cols / 4]
  std::vector<uint8_t> int4;       // [rows, cols / 2]
  std::vector<uint8_t> fractions;  // [rows, cols / 32]
  std::vector<uint16_t> maxima;    // [rows]
  CudaPtr d_int2;
  CudaPtr d_int4;
  CudaPtr d_fractions;
  CudaPtr d_maxima;

  Projection(int rows, int cols, bool centered, uint32_t seed)
      : rows(rows), cols(cols) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> maximum(0.02f, 0.2f);
    int2.resize(static_cast<size_t>(rows) * cols / 4);
    for (uint8_t& b : int2) b = static_cast<uint8_t>(byte(rng));
    int4 = ref::ReencodeInt2ToInt4(int2.data(), int2.size(), centered);
    fractions.resize(static_cast<size_t>(rows) * cols / 32);
    for (uint8_t& f : fractions) f = static_cast<uint8_t>(byte(rng));
    maxima.resize(rows);
    for (uint16_t& m : maxima) m = ref::FloatToHalfBits(maximum(rng));
    // Always exercise zero-scale masking: an all-zero row and a zero block
    // fraction in a non-zero row.
    if (!maxima.empty()) maxima[0] = 0;
    const size_t blocks = static_cast<size_t>(cols) / 32;
    if (rows > 1 && blocks > 1) fractions[blocks + 1] = 0;
    d_int2 = UploadCuda(int2);
    d_int4 = UploadCuda(int4);
    d_fractions = UploadCuda(fractions);
    d_maxima = UploadCuda(maxima);
  }

  // The scales as the kernels form them, [rows, cols / 32], times `factor`.
  std::vector<float> Scales(float factor) const {
    const int blocks = cols / 32;
    std::vector<float> scales(fractions.size());
    for (int r = 0; r < rows; ++r) {
      const float row_max = ref::HalfBitsToFloat(maxima[r]);
      for (int b = 0; b < blocks; ++b) {
        const size_t at = static_cast<size_t>(r) * blocks + b;
        scales[at] = row_max * (1.0f / 255.0f) *
                     static_cast<float>(fractions[at]) * factor;
      }
    }
    return scales;
  }
};

struct MoeInt2Case {
  int32_t rows;
  int32_t top_k;
  int32_t experts;
  int32_t model_dim;
  int32_t hidden_dim;
  int32_t gate;          // 1 tanh GELU, 2 erf GELU, 3 SiLU
  int32_t centered;      // 0: codes q; 1: codes 2q + 1 (centered INT2)
  int32_t expert_major;  // the rows' order in the arena
  int32_t rot_d;         // hidden rotation block size, 0 without a rotation
  int32_t rot_stages;    // 1: q2; 2: q2 and q1
  int32_t routing;       // 0: given; 1: from logits; 2: and BF16 probabilities
};

std::string Describe(const MoeInt2Case& c) {
  char text[256];
  std::snprintf(text, sizeof(text),
                "rows=%d top_k=%d experts=%d model_dim=%d hidden_dim=%d "
                "gate=%d centered=%d expert_major=%d rot_d=%d rot_stages=%d "
                "routing=%d",
                c.rows, c.top_k, c.experts, c.model_dim, c.hidden_dim, c.gate,
                c.centered, c.expert_major, c.rot_d, c.rot_stages, c.routing);
  return text;
}

// A case's experts, activations and routing, on the host and on the device.
struct MoeData {
  MoeInt2Case c;
  LiteRtNvidiaMoeShape shape;
  Projection gate;
  Projection up;
  Projection down;
  std::vector<uint16_t> activation;  // BF16 [rows, model_dim]
  std::vector<int32_t> indices;      // [rows, top_k]
  std::vector<float> weights;        // [rows, top_k]
  std::vector<uint16_t> logits;      // BF16 [rows, kLogitsStride]
  std::vector<float> expert_scale;   // [experts]
  std::vector<float> q2;             // [rot_d, rot_d]
  std::vector<float> q1;             // [hidden_dim / rot_d]^2
  CudaPtr d_activation;
  CudaPtr d_indices;
  CudaPtr d_weights;
  CudaPtr d_logits;
  CudaPtr d_expert_scale;
  CudaPtr d_q2;
  CudaPtr d_q1;
  size_t workspace_bytes = 0;
  CudaPtr d_workspace;
  CudaPtr d_output;

  // The logits of a row lie at kLogitsOffset of kLogitsStride values.
  static constexpr int32_t kLogitsOffset = 2;
  int32_t LogitsStride() const { return c.experts + 3; }

  explicit MoeData(const MoeInt2Case& c)
      : c(c),
        shape{c.rows,       c.top_k, c.experts,        c.model_dim,
              c.hidden_dim, c.gate,  /*unique_rows=*/0},
        gate(c.hidden_dim * c.experts, c.model_dim, c.centered != 0, 11),
        up(c.hidden_dim * c.experts, c.model_dim, c.centered != 0, 12),
        down(c.model_dim * c.experts, c.hidden_dim, c.centered != 0, 13) {
    std::mt19937 rng(100 + c.rows + c.model_dim);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    activation.resize(static_cast<size_t>(c.rows) * c.model_dim);
    for (uint16_t& a : activation) a = ref::FloatToBf16Bits(value(rng));
    indices.resize(static_cast<size_t>(c.rows) * c.top_k);
    weights.resize(indices.size());
    for (int r = 0; r < c.rows; ++r) {
      for (int j = 0; j < c.top_k; ++j) {
        // Distinct experts in a row where the experts allow it; rows share
        // some experts.
        indices[static_cast<size_t>(r) * c.top_k + j] =
            (r * 3 + j * 5 + r / 2) % c.experts;
        weights[static_cast<size_t>(r) * c.top_k + j] =
            0.05f + 0.1f * static_cast<float>((r + 2 * j) % 7);
      }
    }
    logits.resize(static_cast<size_t>(c.rows) * LogitsStride());
    for (uint16_t& l : logits) l = ref::FloatToBf16Bits(4.0f * value(rng));
    expert_scale.resize(c.experts);
    for (int e = 0; e < c.experts; ++e) {
      expert_scale[e] = 0.9f + 0.01f * static_cast<float>(e % 17);
    }
    if (c.rot_d != 0) {
      const int32_t m = c.hidden_dim / c.rot_d;
      std::uniform_real_distribution<float> q(-0.3f, 0.3f);
      q2.resize(static_cast<size_t>(c.rot_d) * c.rot_d);
      for (float& v : q2) v = q(rng);
      q1.resize(static_cast<size_t>(m) * m);
      for (float& v : q1) v = q(rng);
    }
    d_activation = UploadCuda(activation);
    d_indices = UploadCuda(indices);
    d_weights = UploadCuda(weights);
    d_logits = UploadCuda(logits);
    d_expert_scale = UploadCuda(expert_scale);
    d_q2 = UploadCuda(q2);
    d_q1 = UploadCuda(q1);
    workspace_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
    EXPECT_GT(workspace_bytes, 0u);
    d_workspace = AllocateCuda(workspace_bytes + kGuardBytes);
    d_output = AllocateCuda(OutputValues() * sizeof(uint16_t));
  }

  size_t OutputValues() const {
    return static_cast<size_t>(c.rows) * c.model_dim;
  }

  // The arena over the INT2 rows (`bits` 2) or over the widened ones (4).
  LiteRtNvidiaMoeArena Arena(int bits) const {
    LiteRtNvidiaMoeArena arena = {};
    const bool native = bits == 2;
    arena.gate =
        static_cast<const uint8_t*>((native ? gate.d_int2 : gate.d_int4).get());
    arena.up =
        static_cast<const uint8_t*>((native ? up.d_int2 : up.d_int4).get());
    arena.down =
        static_cast<const uint8_t*>((native ? down.d_int2 : down.d_int4).get());
    arena.gate_scales = gate.d_fractions.get();
    arena.up_scales = up.d_fractions.get();
    arena.down_scales = down.d_fractions.get();
    arena.gate_scale_max = gate.d_maxima.get();
    arena.up_scale_max = up.d_maxima.get();
    arena.down_scale_max = down.d_maxima.get();
    arena.compact_scales = 1;
    arena.expert_major = c.expert_major;
    if (c.rot_d != 0) {
      arena.hidden_rot_q2 = static_cast<const float*>(d_q2.get());
      arena.hidden_rot_q1 =
          c.rot_stages == 2 ? static_cast<const float*>(d_q1.get()) : nullptr;
      arena.hidden_rot_d = c.rot_d;
    }
    arena.weight_bits = native ? 2 : 4;
    arena.centered = native ? c.centered : 0;
    return arena;
  }

  // Launches the case over `arena`. The workspace and the output start from
  // the same bytes every time, which are no output's: a kernel that did not
  // run shows, instead of leaving the launch before's values in place.
  cudaError_t Launch(const LiteRtNvidiaMoeArena& arena,
                     std::vector<uint16_t>* output) const {
    EXPECT_EQ(cudaMemset(d_workspace.get(), 0x5a, workspace_bytes),
              cudaSuccess);
    EXPECT_EQ(
        cudaMemset(static_cast<char*>(d_workspace.get()) + workspace_bytes,
                   0xa5, kGuardBytes),
        cudaSuccess);
    EXPECT_EQ(
        cudaMemset(d_output.get(), 0xff, OutputValues() * sizeof(uint16_t)),
        cudaSuccess);
    const cudaError_t status =
        c.routing == 0
            ? LiteRtNvidiaLaunchMoeInt4Block(
                  &shape, &arena, d_activation.get(),
                  static_cast<const int32_t*>(d_indices.get()),
                  static_cast<const float*>(d_weights.get()),
                  static_cast<const float*>(d_expert_scale.get()),
                  d_workspace.get(), d_output.get(), /*stream=*/nullptr)
            : LiteRtNvidiaLaunchMoeInt4BlockLogits(
                  &shape, &arena, d_activation.get(), d_logits.get(),
                  kLogitsOffset, LogitsStride(), /*renormalize=*/1,
                  /*select_bf16_prob=*/c.routing == 2 ? 1 : 0,
                  static_cast<const float*>(d_expert_scale.get()),
                  d_workspace.get(), d_output.get(), /*stream=*/nullptr);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (status != cudaSuccess) {
      // A refused launch leaves no error behind for the next one.
      static_cast<void>(cudaGetLastError());
      return status;
    }
    std::vector<uint8_t> guard(kGuardBytes);
    EXPECT_EQ(cudaMemcpy(
                  guard.data(),
                  static_cast<const char*>(d_workspace.get()) + workspace_bytes,
                  kGuardBytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuardBytes))
        << "the launch wrote past its workspace";
    output->resize(OutputValues());
    EXPECT_EQ(
        cudaMemcpy(output->data(), d_output.get(),
                   output->size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    return cudaSuccess;
  }

  // Replaces the case's routing indices on host and device (for tests that
  // control how many rows land on one expert).
  void SetIndices(const std::vector<int32_t>& custom_indices) {
    ASSERT_EQ(custom_indices.size(), indices.size());
    indices = custom_indices;
    d_indices = UploadCuda(indices);
  }

  // The output bits of a launch that must succeed.
  std::vector<uint16_t> Run(const LiteRtNvidiaMoeArena& arena) const {
    std::vector<uint16_t> output;
    EXPECT_EQ(Launch(arena, &output), cudaSuccess);
    return output;
  }

  static constexpr size_t kGuardBytes = 4096;
};

// Every value written by the launch: finite, so none is the fill of an
// output the launch left alone.
void ExpectWritten(const std::vector<uint16_t>& output) {
  ASSERT_FALSE(output.empty());
  size_t unwritten = 0;
  for (const uint16_t bits : output) {
    unwritten += !std::isfinite(ref::Bf16BitsToFloat(bits));
  }
  EXPECT_EQ(unwritten, 0u) << "of " << output.size();
}

void ExpectSameBits(const std::vector<uint16_t>& got,
                    const std::vector<uint16_t>& want) {
  ASSERT_EQ(got.size(), want.size());
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i] && mismatches++ == 0) first = i;
  }
  EXPECT_EQ(mismatches, 0u) << "of " << got.size() << ", first at " << first;
}

// One row, a verify step's rows (not grouped by expert), each thread tier of
// the input width (32, 96 and 128 threads), top_k of the fused down kernel
// (up to 8) and of the kernel per pair with its combine (9), both row orders,
// both mappings, given and logits routing, and no, one and two stages of
// hidden rotation.
const std::vector<MoeInt2Case>& DecodeCases() {
  static const std::vector<MoeInt2Case>* const cases =
      new std::vector<MoeInt2Case>({
          {1, 8, 16, 128, 64, 1, 1, 0, 0, 0, 0},
          {1, 8, 16, 1088, 128, 3, 1, 1, 32, 2, 1},
          {2, 2, 5, 2816, 704, 2, 0, 1, 32, 1, 0},
          {3, 9, 12, 64, 64, 1, 1, 0, 0, 0, 2},
          {8, 1, 4, 4096, 128, 3, 0, 0, 16, 2, 0},
          {8, 8, 8, 128, 704, 1, 1, 1, 0, 0, 1},
          {1, 2, 4, 4096, 704, 1, 1, 1, 32, 2, 2},
      });
  return *cases;
}

// The launches over INT2 rows give the bits of the launches over the same
// rows widened to INT4, with the decode kernels' optimizations on and off.
TEST(MoeInt2Test, ArenaMatchesWidenedInt4BitForBit) {
  const RestoreDecodeOpt restore;
  for (const MoeInt2Case& c : DecodeCases()) {
    const MoeData data(c);
    for (int32_t decode_opt : {1, 0}) {
      SCOPED_TRACE(Describe(c) + " decode_opt=" + std::to_string(decode_opt));
      LiteRtNvidiaSetMoeDecodeOptOverrideForTest(decode_opt);
      const std::vector<uint16_t> widened = data.Run(data.Arena(4));
      const std::vector<uint16_t> native = data.Run(data.Arena(2));
      ExpectWritten(widened);
      ExpectWritten(native);
      ExpectSameBits(native, widened);
      // The crumbs are read as the arena says: the other mapping is another
      // output.
      LiteRtNvidiaMoeArena other = data.Arena(2);
      other.centered ^= 1;
      EXPECT_NE(data.Run(other), native);
    }
  }
}

// An oracle that does not go through the INT4 kernels: the host's evaluation
// of the op from the INT2 bytes and the scales the kernels form, within the
// bound of the INT4 experts' decode test (BF16 output rounding and the order
// of FP32 sums, against the magnitudes before they cancel).
TEST(MoeInt2Test, ArenaMatchesHostReference) {
  const std::vector<MoeInt2Case> cases = {
      {3, 4, 6, 128, 64, 1, 1, 0, 0, 0, 0},
      {3, 4, 6, 128, 64, 2, 0, 1, 0, 0, 0},
      {2, 3, 5, 192, 96, 3, 1, 1, 32, 2, 0},
      {1, 8, 16, 1088, 128, 1, 0, 0, 32, 1, 0},
  };
  for (const MoeInt2Case& c : cases) {
    SCOPED_TRACE(Describe(c));
    const MoeData data(c);
    const std::vector<uint16_t> native = data.Run(data.Arena(2));
    ExpectWritten(native);

    std::vector<float> activation(data.activation.size());
    for (size_t i = 0; i < activation.size(); ++i) {
      activation[i] = ref::Bf16BitsToFloat(data.activation[i]);
    }
    // The reference's centered weight is (q + 0.5) * scale: the kernels'
    // (2q + 1) with half that scale.
    const auto evaluate = [&](bool centered, int32_t top_k,
                              const std::vector<int32_t>& indices,
                              const std::vector<float>& weights) {
      const float factor = centered ? 2.0f : 1.0f;
      const std::vector<float> gate_s = data.gate.Scales(factor);
      const std::vector<float> up_s = data.up.Scales(factor);
      const std::vector<float> down_s = data.down.Scales(factor);
      ref::MoeRefParams p;
      p.rows = c.rows;
      p.top_k = top_k;
      p.experts = c.experts;
      p.model_dim = c.model_dim;
      p.hidden_dim = c.hidden_dim;
      p.gate_mode = c.gate;
      p.weight_encoding = centered ? ref::WeightEncoding::kCenteredInt2
                                   : ref::WeightEncoding::kInt2;
      p.gate_scale_cols = c.model_dim / 32;
      p.up_scale_cols = c.model_dim / 32;
      p.down_scale_cols = c.hidden_dim / 32;
      if (c.rot_d != 0) {
        p.hidden_rot_d = c.rot_d;
        p.hidden_rot_q2 = data.q2.data();
        p.hidden_rot_q1 = c.rot_stages == 2 ? data.q1.data() : nullptr;
      }
      p.expert_major = c.expert_major != 0;
      return ref::EvalMoeOp(
          p, activation, indices, weights, data.gate.int2.data(), gate_s.data(),
          data.up.int2.data(), up_s.data(), data.down.int2.data(),
          down_s.data(), data.expert_scale.data());
    };
    const std::vector<float> expected =
        evaluate(c.centered != 0, c.top_k, data.indices, data.weights);
    const std::vector<float> other_mapping =
        evaluate(c.centered == 0, c.top_k, data.indices, data.weights);
    // The magnitudes before the experts' contributions cancel.
    std::vector<double> magnitude(expected.size(), 0.0);
    for (int j = 0; j < c.top_k; ++j) {
      std::vector<int32_t> slot_indices(c.rows);
      std::vector<float> slot_weights(c.rows);
      for (int r = 0; r < c.rows; ++r) {
        slot_indices[r] = data.indices[static_cast<size_t>(r) * c.top_k + j];
        slot_weights[r] = data.weights[static_cast<size_t>(r) * c.top_k + j];
      }
      const std::vector<float> slot =
          evaluate(c.centered != 0, /*top_k=*/1, slot_indices, slot_weights);
      for (size_t i = 0; i < slot.size(); ++i) {
        magnitude[i] += std::fabs(static_cast<double>(slot[i]));
      }
    }
    for (int r = 0; r < c.rows; ++r) {
      double error = 0.0;
      double other_error = 0.0;
      double norm = 0.0;
      for (int o = 0; o < c.model_dim; ++o) {
        const size_t at = static_cast<size_t>(r) * c.model_dim + o;
        const double got = ref::Bf16BitsToFloat(native[at]);
        error += (got - expected[at]) * (got - expected[at]);
        other_error += (got - other_mapping[at]) * (got - other_mapping[at]);
        norm += magnitude[at] * magnitude[at];
      }
      const double bound = 4e-3 * std::sqrt(norm) + 1e-4;
      EXPECT_LE(std::sqrt(error), bound)
          << "r=" << r << " relative " << std::sqrt(error / norm);
      // The bound tells the mappings apart.
      EXPECT_GT(std::sqrt(other_error), bound) << "r=" << r;
    }
  }
}

// A verify step's rows (2, 4, 8) grouped by expert on the tensor cores
// (group_rows = 1, no hidden rotation): INT2 gives the bits of widened INT4,
// over routings that put 1, 2 and 8 rows on one expert, both row orders, both
// mappings, partial 4-block unroll groups (96, 160), and logits routing.
TEST(MoeInt2Test, GroupedVerifyRowsMatchWidenedInt4BitForBit) {
  const RestoreDecodeOpt restore;
  struct GroupedCase {
    MoeInt2Case base;
    // 0: 1 row per expert (all distinct); 1: 2 rows per expert;
    // 2: all rows to the same top_k experts (up to 8 rows on one expert);
    // 3: use base.routing (logits).
    int pattern;
  };
  const std::vector<GroupedCase> cases = {
      // 2 rows, distinct (1 row/expert) and shared (2 rows/expert), partial
      // 4-block unroll (model_dim=96 -> 3 blocks, hidden_dim=160 -> 5 blocks).
      {{2, 2, 16, 96, 160, 1, 1, 1, 0, 0, 0}, 0},
      {{2, 2, 16, 96, 160, 2, 0, 0, 0, 0, 0}, 1},
      // 4 rows, 2 rows/expert and 4 rows/expert, wider dims.
      {{4, 4, 32, 1088, 128, 3, 1, 1, 0, 0, 0}, 1},
      {{4, 2, 16, 128, 704, 1, 0, 1, 0, 0, 0}, 2},
      // 8 rows: 1 row/expert, 2 rows/expert, and all 8 rows on one expert.
      {{8, 2, 24, 128, 64, 1, 1, 0, 0, 0, 0}, 0},
      {{8, 4, 32, 256, 128, 3, 0, 1, 0, 0, 0}, 1},
      {{8, 8, 64, 512, 128, 1, 1, 1, 0, 0, 0}, 2},
      // Logits-routed (plain and BF16 probabilities), grouped.
      {{4, 4, 32, 256, 128, 3, 1, 1, 0, 0, 1}, 3},
      {{8, 2, 16, 128, 64, 1, 0, 0, 0, 0, 2}, 3},
  };
  size_t ungrouped_diff_cases = 0;
  for (const GroupedCase& gc : cases) {
    // Ensure GroupsRows workspace check passes (sizeof(MoeGroup) == 12).
    const size_t group_bytes =
        static_cast<size_t>(gc.base.rows) * gc.base.top_k * 12;
    const size_t logits_bytes =
        ((static_cast<size_t>(gc.base.rows) * gc.base.experts * 2 + 255) /
         256) *
        256;
    ASSERT_LE(group_bytes, logits_bytes) << Describe(gc.base);
    MoeData data(gc.base);
    if (gc.pattern != 3) {
      std::vector<int32_t> custom(data.indices.size());
      for (int r = 0; r < gc.base.rows; ++r) {
        for (int j = 0; j < gc.base.top_k; ++j) {
          int32_t e = 0;
          if (gc.pattern == 0) {
            e = (r * gc.base.top_k + j) % gc.base.experts;
          } else if (gc.pattern == 1) {
            e = ((r / 2) * gc.base.top_k + j) % gc.base.experts;
          } else {
            e = (j * 3) % gc.base.experts;
          }
          custom[static_cast<size_t>(r) * gc.base.top_k + j] = e;
        }
      }
      data.SetIndices(custom);
    }
    for (int32_t decode_opt : {1, 0}) {
      SCOPED_TRACE(Describe(gc.base) +
                   " pattern=" + std::to_string(gc.pattern) +
                   " decode_opt=" + std::to_string(decode_opt));
      LiteRtNvidiaSetMoeDecodeOptOverrideForTest(decode_opt);
      LiteRtNvidiaMoeArena widened = data.Arena(4);
      LiteRtNvidiaMoeArena native = data.Arena(2);
      widened.group_rows = 1;
      native.group_rows = 1;
      const std::vector<uint16_t> out_w = data.Run(widened);
      const std::vector<uint16_t> out_n = data.Run(native);
      ExpectWritten(out_w);
      ExpectWritten(out_n);
      ExpectSameBits(out_n, out_w);

      // Control: the other mapping gives another output.
      LiteRtNvidiaMoeArena other = native;
      other.centered ^= 1;
      EXPECT_NE(data.Run(other), out_n);

      // Track how many cases differ from ungrouped CUDA-core arithmetic,
      // confirming the grouped tensor-core path executed (individual small
      // BF16 outputs can occasionally match despite FP32 rounding order).
      if (decode_opt == 1) {
        LiteRtNvidiaMoeArena ungrouped = data.Arena(2);
        ungrouped.group_rows = 0;
        if (data.Run(ungrouped) != out_n) ++ungrouped_diff_cases;
      }
    }
  }
  EXPECT_GT(ungrouped_diff_cases, 0u);
}

// What an INT2 arena is refused for, each next to the launch that differs in
// that one thing and is taken.
TEST(MoeInt2Test, RefusesWhatHasNoInt2Kernel) {
  const MoeInt2Case base = {2, 2, 4, 64, 64, 1, 1, 0, 0, 0, 0};
  const MoeData data(base);
  std::vector<uint16_t> output;
  const LiteRtNvidiaMoeArena native = data.Arena(2);
  const LiteRtNvidiaMoeArena widened = data.Arena(4);
  ASSERT_EQ(data.Launch(native, &output), cudaSuccess);
  ASSERT_EQ(data.Launch(widened, &output), cudaSuccess);

  // Codes that are neither INT4 nor INT2, and mappings that are neither.
  for (int32_t bits : {1, 3, 8, -2}) {
    LiteRtNvidiaMoeArena arena = native;
    arena.weight_bits = bits;
    EXPECT_EQ(data.Launch(arena, &output), cudaErrorInvalidValue)
        << "weight_bits=" << bits;
  }
  {
    LiteRtNvidiaMoeArena arena = native;
    arena.centered = 2;
    EXPECT_EQ(data.Launch(arena, &output), cudaErrorInvalidValue);
    arena = widened;
    arena.centered = 1;  // INT4 nibbles have no centered mapping
    EXPECT_EQ(data.Launch(arena, &output), cudaErrorInvalidValue);
    arena = widened;
    arena.weight_bits = 0;  // an arena that does not say is INT4
    EXPECT_EQ(data.Launch(arena, &output), cudaSuccess);
  }
  // INT2 rows in host memory.
  {
    LiteRtNvidiaMoeArena arena = native;
    arena.host_memory = 1;
    EXPECT_EQ(data.Launch(arena, &output), cudaErrorInvalidValue);
    arena = widened;
    arena.host_memory = 1;
    EXPECT_EQ(data.Launch(arena, &output), cudaSuccess);
  }
  // INT2 rows without compact scales: the scale pieces are then FP16 scales,
  // which here are the INT4 arena's to launch with.
  {
    const std::vector<uint16_t> gate_s(data.gate.fractions.size(), 0x3000);
    const std::vector<uint16_t> down_s(data.down.fractions.size(), 0x3000);
    const CudaPtr d_gate_s = UploadCuda(gate_s);
    const CudaPtr d_down_s = UploadCuda(down_s);
    LiteRtNvidiaMoeArena arena = native;
    arena.compact_scales = 0;
    arena.gate_scales = d_gate_s.get();
    arena.up_scales = d_gate_s.get();
    arena.down_scales = d_down_s.get();
    EXPECT_EQ(data.Launch(arena, &output), cudaErrorInvalidValue);
    arena.gate = widened.gate;
    arena.up = widened.up;
    arena.down = widened.down;
    arena.weight_bits = 4;
    arena.centered = 0;
    EXPECT_EQ(data.Launch(arena, &output), cudaSuccess);
  }
  // The same refusals through the logits launch.
  {
    MoeInt2Case routed = base;
    routed.routing = 1;
    const MoeData routed_data(routed);
    LiteRtNvidiaMoeArena arena = routed_data.Arena(2);
    EXPECT_EQ(routed_data.Launch(arena, &output), cudaSuccess);
    arena.host_memory = 1;
    EXPECT_EQ(routed_data.Launch(arena, &output), cudaErrorInvalidValue);
    arena = routed_data.Arena(2);
    arena.weight_bits = 3;
    EXPECT_EQ(routed_data.Launch(arena, &output), cudaErrorInvalidValue);
  }
  // More rows than a verify step (prefill): no INT2 kernel yet.
  {
    MoeInt2Case prefill = base;
    prefill.rows = 128;
    const MoeData prefill_data(prefill);
    EXPECT_EQ(prefill_data.Launch(prefill_data.Arena(2), &output),
              cudaErrorInvalidValue);
    EXPECT_EQ(prefill_data.Launch(prefill_data.Arena(4), &output), cudaSuccess);
  }
}

// The launches that norm the experts' input take INT4 experts only.
TEST(MoeInt2Test, RefusesFusedNormOverInt2) {
  const MoeInt2Case base = {2, 2, 4, 64, 64, 1, 1, 0, 0, 0, 0};
  const MoeData data(base);
  // A router of INT4 rows [experts, model_dim] with FP16 block scales, and
  // the two norms' scales.
  std::mt19937 rng(77);
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<uint8_t> router(static_cast<size_t>(base.experts) *
                              base.model_dim / 2);
  for (uint8_t& b : router) b = static_cast<uint8_t>(byte(rng));
  const std::vector<uint16_t> router_scales(
      static_cast<size_t>(base.experts) * base.model_dim / 32,
      ref::FloatToHalfBits(0.05f));
  const std::vector<float> norm_scale(base.model_dim, 1.0f);
  const CudaPtr d_router = UploadCuda(router);
  const CudaPtr d_router_scales = UploadCuda(router_scales);
  const CudaPtr d_norm_scale = UploadCuda(norm_scale);
  const auto launch = [&](LiteRtNvidiaMoeArena arena) {
    arena.router = static_cast<const uint8_t*>(d_router.get());
    arena.router_scales = d_router_scales.get();
    const cudaError_t status = LiteRtNvidiaLaunchMoeInt4BlockFused(
        &data.shape, &arena, data.d_activation.get(),
        static_cast<const float*>(data.d_expert_scale.get()),
        static_cast<const float*>(d_norm_scale.get()),
        /*router_multiplier=*/1.0f,
        static_cast<const float*>(d_norm_scale.get()), /*norm_eps=*/1e-6f,
        /*renormalize=*/1, data.d_workspace.get(), data.d_output.get(),
        /*stream=*/nullptr);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (status != cudaSuccess) static_cast<void>(cudaGetLastError());
    return status;
  };
  EXPECT_EQ(launch(data.Arena(4)), cudaSuccess);
  EXPECT_EQ(launch(data.Arena(2)), cudaErrorInvalidValue);
}

// Microseconds per decode launch over the widened and the INT2 arena, for a
// shape from MOE_INT2_BENCH_SHAPE=experts,top_k,model_dim,hidden_dim,rot_d
// (a small one by default): logits-routed, with a two-stage hidden rotation
// when rot_d is not 0, one row and four. Each launch routes to other experts
// than the one before, as the steps of a decode do.
TEST(MoeInt2Test, TimesDecodeLaunches) {
  if (std::getenv("MOE_INT2_TIMING") == nullptr) {
    GTEST_SKIP() << "Set MOE_INT2_TIMING=1.";
  }
  int experts = 64;
  int top_k = 8;
  int model_dim = 512;
  int hidden_dim = 256;
  int rot_d = 32;
  if (const char* text = std::getenv("MOE_INT2_BENCH_SHAPE")) {
    ASSERT_EQ(std::sscanf(text, "%d,%d,%d,%d,%d", &experts, &top_k, &model_dim,
                          &hidden_dim, &rot_d),
              5)
        << "MOE_INT2_BENCH_SHAPE=experts,top_k,model_dim,hidden_dim,rot_d";
  }
  constexpr int kLaunches = 200;
  constexpr int kRoutings = 16;
  for (int32_t rows : {1, 4}) {
    const MoeInt2Case c = {rows, top_k, experts, model_dim, hidden_dim, 1,
                           1,    1,     rot_d,   2,         1};
    const LiteRtNvidiaMoeShape shape = {rows,       top_k, experts, model_dim,
                                        hidden_dim, 1,     0};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape)) << Describe(c);
    const MoeData data(c);
    // Routings to cycle through: each its own logits.
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> value(-4.0f, 4.0f);
    std::vector<CudaPtr> routings;
    for (int i = 0; i < kRoutings; ++i) {
      std::vector<uint16_t> logits(data.logits.size());
      for (uint16_t& l : logits) l = ref::FloatToBf16Bits(value(rng));
      routings.push_back(UploadCuda(logits));
    }
    cudaEvent_t start;
    cudaEvent_t stop;
    ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
    for (int bits : {4, 2}) {
      const LiteRtNvidiaMoeArena arena = data.Arena(bits);
      float best_ms = 0.0f;
      for (int pass = 0; pass < 3; ++pass) {
        ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
        for (int i = 0; i < kLaunches; ++i) {
          ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(
                        &data.shape, &arena, data.d_activation.get(),
                        routings[i % kRoutings].get(), MoeData::kLogitsOffset,
                        data.LogitsStride(), /*renormalize=*/1,
                        /*select_bf16_prob=*/0,
                        static_cast<const float*>(data.d_expert_scale.get()),
                        data.d_workspace.get(), data.d_output.get(),
                        /*stream=*/nullptr),
                    cudaSuccess);
        }
        ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        if (pass == 0 || ms < best_ms) best_ms = ms;
      }
      std::printf("moe_int2 rows=%d weight_bits=%d: %.2f us per launch\n", rows,
                  bits, 1000.0f * best_ms / kLaunches);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
}

}  // namespace
