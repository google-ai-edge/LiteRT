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
#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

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

// Restores the 64-thread decode hidden tier override at scope exit.
struct RestoreTwoWarpTier {
  ~RestoreTwoWarpTier() { LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(-1); }
};

// Restores the INT2 dual-hidden override at scope exit.
struct RestoreInt2Dual {
  ~RestoreInt2Dual() { LiteRtNvidiaSetMoeInt2DualOverrideForTest(-1); }
};

// Restores the fused hidden rotation override at scope exit.
struct RestoreHiddenRotFused {
  ~RestoreHiddenRotFused() { LiteRtNvidiaSetMoeHiddenRotationFusedForTest(-1); }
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
  int32_t unique_rows = 0;  // prefill: 0 gathered ahead, 1 gathered on the fly
};

std::string Describe(const MoeInt2Case& c) {
  char text[256];
  std::snprintf(text, sizeof(text),
                "rows=%d top_k=%d experts=%d model_dim=%d hidden_dim=%d "
                "gate=%d centered=%d expert_major=%d rot_d=%d rot_stages=%d "
                "routing=%d unique_rows=%d",
                c.rows, c.top_k, c.experts, c.model_dim, c.hidden_dim, c.gate,
                c.centered, c.expert_major, c.rot_d, c.rot_stages, c.routing,
                c.unique_rows);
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
        shape{c.rows,       c.top_k, c.experts,    c.model_dim,
              c.hidden_dim, c.gate,  c.unique_rows},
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
  // Prefill with INT2 weights in host memory is refused; INT4 host memory runs.
  {
    MoeInt2Case prefill = base;
    prefill.rows = 128;
    const MoeData prefill_data(prefill);
    LiteRtNvidiaMoeArena arena = prefill_data.Arena(2);
    arena.host_memory = 1;
    EXPECT_EQ(prefill_data.Launch(arena, &output), cudaErrorInvalidValue);
    arena = prefill_data.Arena(4);
    arena.host_memory = 1;
    EXPECT_EQ(prefill_data.Launch(arena, &output), cudaSuccess);
  }
}

// Direct grouped prefill GEMM (LiteRtNvidiaLaunchBf16Int4GroupedGemm): INT2
// crumbs match widened INT4 bit for bit over gather on/off, row_target on/off,
// tile rows 64 and 128, row gating on/off (including 1..4 active 16-row groups,
// skipped blocks, and unused tiles), gate modes 0 and 3, compact and FP16
// blockwise scales, both mappings, and input sizes 64, 128, 704, 1088.
TEST(MoeInt2Test, GroupedGemmInt2MatchesWidenedInt4) {
  constexpr int32_t kExperts = 4;
  constexpr int32_t kSourceRows = 192;
  constexpr int32_t kPaddedRows = 512;  // 8 blocks of 64 / 4 tiles of 128

  std::vector<int32_t> sources(kPaddedRows, -1);
  // Blocks 0..3 exercise 1, 2, 3, and 4 active 16-row groups.
  for (int r = 0; r < 10; ++r) sources[0 * 64 + r] = r % kSourceRows;
  for (int r = 0; r < 26; ++r) sources[1 * 64 + r] = (20 + r) % kSourceRows;
  for (int r = 0; r < 42; ++r) sources[2 * 64 + r] = (50 + r) % kSourceRows;
  for (int r = 0; r < 64; ++r) sources[3 * 64 + r] = (100 + r) % kSourceRows;
  // Block 4 has no active rows (first index < 0): skipped, leaving sentinels.
  for (int r = 0; r < 64; ++r) sources[4 * 64 + r] = -2;
  // Block 5 has 18 active rows plus a zero row at offset 50 with a target.
  for (int r = 0; r < 18; ++r) sources[5 * 64 + r] = (160 + r) % kSourceRows;
  // Block 6 has 34 active rows; block 7 sits in an unused tile (-1 expert).
  for (int r = 0; r < 34; ++r) sources[6 * 64 + r] = (10 + r) % kSourceRows;
  for (int r = 0; r < 16; ++r) sources[7 * 64 + r] = (30 + r) % kSourceRows;

  std::vector<int32_t> targets(kPaddedRows, -1);
  int32_t stored_rows = 0;
  for (int m = 0; m < kPaddedRows; ++m) {
    if (sources[m] >= 0 || m == 5 * 64 + 50) {
      targets[m] = stored_rows++;
    } else if (sources[m] == -2) {
      targets[m] = -2;
    }
  }
  const std::vector<int32_t> tile_experts_64 = {0, 1, 2, 3, 1, 2, 0, -1};
  const std::vector<int32_t> tile_experts_128 = {0, 1, 2, -1};
  const CudaPtr d_sources = UploadCuda(sources);
  const CudaPtr d_targets = UploadCuda(targets);
  const CudaPtr d_tile_64 = UploadCuda(tile_experts_64);
  const CudaPtr d_tile_128 = UploadCuda(tile_experts_128);

  struct GemmCase {
    int32_t input_size;
    int32_t output_size;
    int32_t gate;
    int32_t centered;
    int32_t compact;
  };
  const std::vector<GemmCase> cases = {
      {64, 128, kLiteRtNvidiaGemmGateNone, 1, 1},
      {128, 192, kLiteRtNvidiaGemmGateSilu, 0, 1},
      {704, 128, kLiteRtNvidiaGemmGateSilu, 1, 0},
      {1088, 130, kLiteRtNvidiaGemmGateNone, 0, 0},
  };
  const auto make_fp16_scales = [](const Projection& p) {
    const int blocks = p.cols / 32;
    std::vector<uint16_t> out(p.fractions.size());
    for (int r = 0; r < p.rows; ++r) {
      const float row_max = ref::HalfBitsToFloat(p.maxima[r]) * (1.0f / 255.0f);
      for (int b = 0; b < blocks; ++b) {
        const size_t idx = static_cast<size_t>(r) * blocks + b;
        out[idx] = ref::FloatToHalfBits(row_max *
                                        static_cast<float>(p.fractions[idx]));
      }
    }
    return UploadCuda(out);
  };

  for (const GemmCase& gc : cases) {
    const LiteRtNvidiaGemmShape shape = {kPaddedRows, gc.input_size,
                                         gc.output_size, gc.gate, 32};
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape));
    const Projection gate(kExperts * gc.output_size, gc.input_size,
                          gc.centered != 0, 41 + gc.input_size);
    const Projection up(kExperts * gc.output_size, gc.input_size,
                        gc.centered != 0, 42 + gc.input_size);
    const CudaPtr d_gate_fp16 =
        gc.compact == 0 ? make_fp16_scales(gate) : CudaPtr{};
    const CudaPtr d_up_fp16 =
        gc.compact == 0 ? make_fp16_scales(up) : CudaPtr{};

    std::mt19937 rng(700 + gc.input_size);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<uint16_t> activation(static_cast<size_t>(kPaddedRows) *
                                     gc.input_size);
    for (uint16_t& a : activation) a = ref::FloatToBf16Bits(value(rng));
    const CudaPtr d_activation = UploadCuda(activation);

    const size_t source_tiles_rows =
        ((static_cast<size_t>(kSourceRows) + 127) / 128) * 128;
    const CudaPtr d_source_scale =
        AllocateCuda(static_cast<size_t>(kSourceRows) * sizeof(float));
    const CudaPtr d_source_scaled =
        AllocateCuda(source_tiles_rows * gc.input_size * sizeof(uint16_t));
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                  d_activation.get(), kSourceRows, gc.input_size, nullptr, 0.0f,
                  1.0f, static_cast<float*>(d_source_scale.get()),
                  d_source_scaled.get(), nullptr),
              cudaSuccess);

    const CudaPtr d_ahead_scale =
        AllocateCuda(static_cast<size_t>(kPaddedRows) * sizeof(float));
    const CudaPtr d_ahead_scaled = AllocateCuda(
        static_cast<size_t>(kPaddedRows) * gc.input_size * sizeof(uint16_t));
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                  d_activation.get(),
                  static_cast<const int32_t*>(d_sources.get()), kPaddedRows,
                  gc.input_size, static_cast<float*>(d_ahead_scale.get()),
                  d_ahead_scaled.get(), nullptr),
              cudaSuccess);

    const CudaPtr d_plain_scale =
        AllocateCuda(static_cast<size_t>(kPaddedRows) * sizeof(float));
    const CudaPtr d_plain_scaled = AllocateCuda(
        static_cast<size_t>(kPaddedRows) * gc.input_size * sizeof(uint16_t));
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                  d_activation.get(), nullptr, kPaddedRows, gc.input_size,
                  static_cast<float*>(d_plain_scale.get()),
                  d_plain_scaled.get(), nullptr),
              cudaSuccess);

    const auto make_weights = [&](int32_t bits, int32_t tile_rows,
                                  int32_t gather, bool with_source,
                                  bool with_target) {
      const bool native = bits == 2;
      const uint64_t row_bytes =
          static_cast<uint64_t>(gc.input_size) * bits / 8;
      const uint64_t row_scales = static_cast<uint64_t>(gc.input_size) / 32;
      const bool has_gate = gc.gate != kLiteRtNvidiaGemmGateNone;
      LiteRtNvidiaGroupedGemmWeights w = {};
      w.gate = static_cast<const uint8_t*>(
          (native ? gate.d_int2 : gate.d_int4).get());
      w.up = has_gate ? static_cast<const uint8_t*>(
                            (native ? up.d_int2 : up.d_int4).get())
                      : nullptr;
      w.gate_scales =
          gc.compact != 0 ? gate.d_fractions.get() : d_gate_fp16.get();
      w.up_scales =
          has_gate ? (gc.compact != 0 ? up.d_fractions.get() : d_up_fp16.get())
                   : nullptr;
      w.channel_stride = row_bytes;
      w.scale_channel_stride = row_scales;
      w.expert_stride = row_bytes * gc.output_size;
      w.expert_scale_stride = row_scales * gc.output_size;
      w.tile_experts = static_cast<const int32_t*>(
          tile_rows == kLiteRtNvidiaGroupedGemmBlockRows ? d_tile_64.get()
                                                         : d_tile_128.get());
      w.gate_scale_max = gc.compact != 0 ? gate.d_maxima.get() : nullptr;
      w.up_scale_max =
          (has_gate && gc.compact != 0) ? up.d_maxima.get() : nullptr;
      w.max_channel_stride = gc.compact != 0 ? 1 : 0;
      w.max_expert_stride = gc.compact != 0 ? gc.output_size : 0;
      w.compact_scales = gc.compact;
      w.row_source =
          with_source ? static_cast<const int32_t*>(d_sources.get()) : nullptr;
      w.host_memory = 0;
      w.gather_rows = gather;
      w.row_target =
          with_target ? static_cast<const int32_t*>(d_targets.get()) : nullptr;
      w.grouped_tile_rows = tile_rows;
      w.weight_bits = bits;
      w.centered = native ? gc.centered : 0;
      return w;
    };

    struct Mode {
      int32_t tile_rows;
      int32_t gather;
      bool with_source;
      bool with_target;
    };
    const std::vector<Mode> modes = {
        {64, 0, false, false},  // row gating off
        {64, 0, true, false},   // row gating on, 64-row tiles
        {128, 0, true, false},  // row gating on, 128-row tiles
        {64, 1, true, false},   // gather on, no row_target
        {64, 1, true, true},    // gather on, with row_target, 64-row tiles
        {128, 1, true, true},   // gather on, with row_target, 128-row tiles
    };
    for (const Mode& mode : modes) {
      SCOPED_TRACE("input=" + std::to_string(gc.input_size) +
                   " output=" + std::to_string(gc.output_size) +
                   " gate=" + std::to_string(gc.gate) +
                   " centered=" + std::to_string(gc.centered) +
                   " compact=" + std::to_string(gc.compact) +
                   " tile_rows=" + std::to_string(mode.tile_rows) +
                   " gather=" + std::to_string(mode.gather) +
                   " with_source=" + std::to_string(mode.with_source) +
                   " with_target=" + std::to_string(mode.with_target));
      const size_t out_rows = mode.with_target
                                  ? static_cast<size_t>(stored_rows + 1)
                                  : static_cast<size_t>(kPaddedRows);
      const size_t out_values = out_rows * gc.output_size;
      const size_t out_bytes = out_values * sizeof(uint16_t);
      const void* scaled = mode.gather != 0
                               ? d_source_scaled.get()
                               : (mode.with_source ? d_ahead_scaled.get()
                                                   : d_plain_scaled.get());
      const float* rscale = static_cast<const float*>(
          mode.gather != 0
              ? d_source_scale.get()
              : (mode.with_source ? d_ahead_scale.get() : d_plain_scale.get()));
      const auto run_gemm = [&](const LiteRtNvidiaGroupedGemmWeights& w) {
        CudaPtr d_out = AllocateCuda(out_bytes);
        EXPECT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
        EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                      &shape, &w, scaled, rscale, d_out.get(), nullptr),
                  cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> host(out_values);
        EXPECT_EQ(cudaMemcpy(host.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return host;
      };
      const LiteRtNvidiaGroupedGemmWeights w4 = make_weights(
          4, mode.tile_rows, mode.gather, mode.with_source, mode.with_target);
      const LiteRtNvidiaGroupedGemmWeights w2 = make_weights(
          2, mode.tile_rows, mode.gather, mode.with_source, mode.with_target);
      const std::vector<uint16_t> out_w = run_gemm(w4);
      const std::vector<uint16_t> out_n = run_gemm(w2);
      // Row 0 is active in every mode and must be finite (not 0xffff sentinel).
      ASSERT_TRUE(std::isfinite(ref::Bf16BitsToFloat(out_n[0])));
      ExpectSameBits(out_n, out_w);
      if (mode.with_target) {
        // Trailing sentinel row past stored_rows must stay untouched.
        for (int n = 0; n < gc.output_size; ++n) {
          ASSERT_EQ(
              out_n[static_cast<size_t>(stored_rows) * gc.output_size + n],
              0xffffu);
        }
      } else if (mode.with_source) {
        // Skipped block 4 must stay untouched at 0xffff.
        ASSERT_EQ(out_n[static_cast<size_t>(4 * 64) * gc.output_size], 0xffffu);
      }
      // Control: flipping centered changes the output.
      LiteRtNvidiaGroupedGemmWeights w2_other = w2;
      w2_other.centered ^= 1;
      EXPECT_NE(run_gemm(w2_other), out_n);
    }

    // Rejections on LiteRtNvidiaLaunchBf16Int4GroupedGemm for INT2.
    if (gc.input_size == 64) {
      const size_t out_bytes =
          static_cast<size_t>(kPaddedRows) * gc.output_size * sizeof(uint16_t);
      CudaPtr d_out = AllocateCuda(out_bytes);
      // host_memory != 0 refused for INT2, accepted for INT4 (128-row tiles).
      LiteRtNvidiaGroupedGemmWeights w = make_weights(2, 128, 0, true, false);
      w.host_memory = 1;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &w, d_ahead_scaled.get(),
                    static_cast<const float*>(d_ahead_scale.get()), d_out.get(),
                    nullptr),
                cudaErrorInvalidValue);
      LiteRtNvidiaGroupedGemmWeights w4_host =
          make_weights(4, 128, 0, true, false);
      w4_host.host_memory = 1;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &w4_host, d_ahead_scaled.get(),
                    static_cast<const float*>(d_ahead_scale.get()), d_out.get(),
                    nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      // Non-blockwise scales (scale_block == 0) refused for INT2.
      LiteRtNvidiaGemmShape non_block = shape;
      non_block.scale_block = 0;
      w = make_weights(2, 64, 0, true, false);
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &non_block, &w, d_ahead_scaled.get(),
                    static_cast<const float*>(d_ahead_scale.get()), d_out.get(),
                    nullptr),
                cudaErrorInvalidValue);
      // Invalid weight_bits and centered values refused.
      w.weight_bits = 3;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &w, d_ahead_scaled.get(),
                    static_cast<const float*>(d_ahead_scale.get()), d_out.get(),
                    nullptr),
                cudaErrorInvalidValue);
      w.weight_bits = 2;
      w.centered = 2;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &w, d_ahead_scaled.get(),
                    static_cast<const float*>(d_ahead_scale.get()), d_out.get(),
                    nullptr),
                cudaErrorInvalidValue);
      w = make_weights(4, 64, 0, true, false);
      w.centered = 1;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &w, d_ahead_scaled.get(),
                    static_cast<const float*>(d_ahead_scale.get()), d_out.get(),
                    nullptr),
                cudaErrorInvalidValue);
      static_cast<void>(cudaGetLastError());
    }
  }
}

// Prefill rows (40, 128, 130, 1024) through the full MoE launch: INT2 gives
// the bits of widened INT4 over unique_rows 0/1, both row orders, both
// mappings, with and without BF16 hidden rotation, and plain/logits routing.
TEST(MoeInt2Test, PrefillArenaMatchesWidenedInt4BitForBit) {
  const std::vector<MoeInt2Case> cases = {
      // rows=40: unique_rows 0 and 1, model-order and expert-major, no rot.
      {40, 2, 16, 128, 128, 1, 1, 1, 0, 0, 0, 0},
      {40, 4, 16, 128, 128, 3, 0, 0, 0, 0, 1, 1},
      // rows=128: 2-stage BF16 hidden rotation, logits routing, unique_rows 0/1
      {128, 4, 32, 256, 128, 2, 1, 1, 16, 2, 1, 1},
      {128, 2, 16, 256, 128, 1, 0, 0, 16, 1, 2, 0},
      // rows=130 (non-multiple of 128): wider dims, 2-stage hidden rotation.
      {130, 4, 32, 512, 256, 3, 1, 1, 32, 2, 1, 1},
      {130, 2, 16, 256, 128, 1, 0, 1, 0, 0, 0, 0},
      // rows=1024: full prefill chunk, unique_rows 1 and 0, with rotation.
      {1024, 4, 32, 256, 128, 1, 1, 1, 16, 2, 1, 1},
      {1024, 2, 16, 128, 128, 3, 0, 0, 0, 0, 0, 0},
  };
  for (const MoeInt2Case& c : cases) {
    SCOPED_TRACE(Describe(c));
    const MoeData data(c);
    const std::vector<uint16_t> out_w = data.Run(data.Arena(4));
    const std::vector<uint16_t> out_n = data.Run(data.Arena(2));
    ExpectWritten(out_w);
    ExpectWritten(out_n);
    ExpectSameBits(out_n, out_w);
    LiteRtNvidiaMoeArena other = data.Arena(2);
    other.centered ^= 1;
    EXPECT_NE(data.Run(other), out_n);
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

// The 64-thread (two-warp) decode hidden tier for 33..64 input blocks gives
// the exact bits of the forced 96-thread tier at 33, 34, and 64 input blocks,
// for INT4 with both compact and FP16 blockwise scales (including fused norm)
// and for INT2 (both mappings, both row orders, plain and logits-routed).
TEST(MoeInt2Test, TwoWarpTierMatchesNinetySixThreadsBitForBit) {
  const RestoreDecodeOpt restore_opt;
  const RestoreTwoWarpTier restore_tier;

  const auto make_fp16_scales = [](const Projection& p) {
    const int blocks = p.cols / 32;
    std::vector<uint16_t> out(p.fractions.size());
    for (int r = 0; r < p.rows; ++r) {
      const float row_max = ref::HalfBitsToFloat(p.maxima[r]) * (1.0f / 255.0f);
      for (int b = 0; b < blocks; ++b) {
        const size_t idx = static_cast<size_t>(r) * blocks + b;
        out[idx] = ref::FloatToHalfBits(row_max *
                                        static_cast<float>(p.fractions[idx]));
      }
    }
    return UploadCuda(out);
  };

  // 33 blocks (1056), 34 blocks (1088), and 64 blocks (2048).
  const std::vector<MoeInt2Case> cases = {
      {1, 4, 16, 33 * 32, 128, 3, 1, 1, 0, 0, 0},
      {4, 2, 16, 33 * 32, 128, 1, 0, 0, 0, 0, 1},
      {1, 4, 16, 34 * 32, 128, 2, 1, 0, 16, 2, 1},
      {1, 8, 32, 64 * 32, 256, 3, 1, 1, 32, 2, 1},
      {4, 2, 16, 64 * 32, 128, 1, 0, 1, 0, 0, 0},
  };
  for (const MoeInt2Case& c : cases) {
    SCOPED_TRACE(Describe(c));
    const MoeData data(c);
    const CudaPtr d_gate_fp16 = make_fp16_scales(data.gate);
    const CudaPtr d_up_fp16 = make_fp16_scales(data.up);
    const CudaPtr d_down_fp16 = make_fp16_scales(data.down);

    LiteRtNvidiaMoeArena int4_fp16 = data.Arena(4);
    int4_fp16.compact_scales = 0;
    int4_fp16.gate_scales = d_gate_fp16.get();
    int4_fp16.up_scales = d_up_fp16.get();
    int4_fp16.down_scales = d_down_fp16.get();
    int4_fp16.gate_scale_max = nullptr;
    int4_fp16.up_scale_max = nullptr;
    int4_fp16.down_scale_max = nullptr;

    const LiteRtNvidiaMoeArena arenas[3] = {data.Arena(4), int4_fp16,
                                            data.Arena(2)};
    for (int kind = 0; kind < 3; ++kind) {
      for (int32_t decode_opt : {1, 0}) {
        SCOPED_TRACE("kind=" + std::to_string(kind) +
                     " decode_opt=" + std::to_string(decode_opt));
        LiteRtNvidiaSetMoeDecodeOptOverrideForTest(decode_opt);
        LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(0);
        const std::vector<uint16_t> out_96 = data.Run(arenas[kind]);
        LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(1);
        const std::vector<uint16_t> out_64 = data.Run(arenas[kind]);
        ExpectWritten(out_96);
        ExpectWritten(out_64);
        ExpectSameBits(out_64, out_96);
      }
    }
  }

  // Also verify fused-norm INT4 launch (exercises MoeHiddenSinglePassKernel<64>
  // when top_k * hidden_dim >= 2048 and MoeHiddenKernel<64> with norm_scale).
  for (int32_t model_dim : {33 * 32, 64 * 32}) {
    const MoeInt2Case c = {1, 8, 16, model_dim, 256, 1, 0, 1, 0, 0, 0};
    const MoeData data(c);
    std::mt19937 rng(91 + model_dim);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> router(static_cast<size_t>(c.experts) * c.model_dim /
                                2);
    for (uint8_t& b : router) b = static_cast<uint8_t>(byte(rng));
    const std::vector<uint16_t> router_scales(
        static_cast<size_t>(c.experts) * c.model_dim / 32,
        ref::FloatToHalfBits(0.05f));
    const std::vector<float> norm_scale(c.model_dim, 1.0f);
    const CudaPtr d_router = UploadCuda(router);
    const CudaPtr d_router_scales = UploadCuda(router_scales);
    const CudaPtr d_norm_scale = UploadCuda(norm_scale);
    const CudaPtr d_gate_fp16 = make_fp16_scales(data.gate);
    const CudaPtr d_up_fp16 = make_fp16_scales(data.up);
    const CudaPtr d_down_fp16 = make_fp16_scales(data.down);

    for (bool compact : {true, false}) {
      LiteRtNvidiaMoeArena arena = data.Arena(4);
      arena.router = static_cast<const uint8_t*>(d_router.get());
      arena.router_scales = d_router_scales.get();
      if (!compact) {
        arena.compact_scales = 0;
        arena.gate_scales = d_gate_fp16.get();
        arena.up_scales = d_up_fp16.get();
        arena.down_scales = d_down_fp16.get();
        arena.gate_scale_max = nullptr;
        arena.up_scale_max = nullptr;
        arena.down_scale_max = nullptr;
      }
      const auto run_fused = [&]() {
        EXPECT_EQ(cudaMemset(data.d_output.get(), 0xff,
                             data.OutputValues() * sizeof(uint16_t)),
                  cudaSuccess);
        EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockFused(
                      &data.shape, &arena, data.d_activation.get(),
                      static_cast<const float*>(data.d_expert_scale.get()),
                      static_cast<const float*>(d_norm_scale.get()),
                      /*router_multiplier=*/1.0f,
                      static_cast<const float*>(d_norm_scale.get()),
                      /*norm_eps=*/1e-6f, /*renormalize=*/1,
                      data.d_workspace.get(), data.d_output.get(),
                      /*stream=*/nullptr),
                  cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> out(data.OutputValues());
        EXPECT_EQ(
            cudaMemcpy(out.data(), data.d_output.get(),
                       out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
        return out;
      };
      for (int32_t decode_opt : {1, 0}) {
        SCOPED_TRACE("fused model_dim=" + std::to_string(model_dim) +
                     " compact=" + std::to_string(compact) +
                     " decode_opt=" + std::to_string(decode_opt));
        LiteRtNvidiaSetMoeDecodeOptOverrideForTest(decode_opt);
        LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(0);
        const std::vector<uint16_t> out_96 = run_fused();
        LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(1);
        const std::vector<uint16_t> out_64 = run_fused();
        ExpectWritten(out_96);
        ExpectSameBits(out_64, out_96);
      }
    }
  }
}

// Single-pass gate+up INT2 hidden kernel (MoeHiddenDualKernel) matches both
// the two-pass INT2 kernel and widened INT4 bit for bit over T1a's full grid
// (all 4 thread tiers 32/64/96/128, rows 1/2/3/8, top_k 1/2/8/9, centered 0/1,
// expert_major 0/1, all gates, plain & logits routing, 0/1/2-stage rotation).
TEST(MoeInt2Test, DualHiddenKernelMatchesTwoPassBitForBit) {
  const RestoreDecodeOpt restore_opt;
  const RestoreInt2Dual restore_dual;
  const std::vector<MoeInt2Case> cases = {
      // 32-thread tier (<= 32 blocks), small shapes, both mappings/orders.
      {1, 1, 8, 64, 64, 1, 0, 0, 0, 0, 0},
      {1, 2, 16, 128, 128, 3, 1, 1, 16, 2, 1},
      {3, 8, 32, 128, 128, 2, 1, 0, 16, 1, 2},
      // top_k = 9 (MoeDownKernel + MoeCombineKernel), verify rows = 8.
      {8, 9, 16, 64, 64, 3, 0, 1, 0, 0, 0},
      // 64-thread tier (33..64 blocks).
      {1, 4, 16, 1088, 128, 3, 1, 1, 0, 0, 1},
      {2, 8, 32, 2048, 256, 1, 0, 0, 32, 2, 2},
      // 96-thread tier (65..96 blocks) and wide hidden_dim = 704.
      {1, 8, 32, 2816, 704, 1, 1, 1, 32, 2, 1},
      // 128-thread tier (> 96 blocks).
      {2, 2, 8, 4096, 128, 2, 0, 1, 16, 2, 0},
  };
  for (const MoeInt2Case& c : cases) {
    for (int32_t decode_opt : {1, 0}) {
      SCOPED_TRACE(Describe(c) + " decode_opt=" + std::to_string(decode_opt));
      LiteRtNvidiaSetMoeDecodeOptOverrideForTest(decode_opt);
      const MoeData data(c);
      const std::vector<uint16_t> out_w = data.Run(data.Arena(4));
      LiteRtNvidiaSetMoeInt2DualOverrideForTest(0);
      const std::vector<uint16_t> out_two = data.Run(data.Arena(2));
      LiteRtNvidiaSetMoeInt2DualOverrideForTest(1);
      const std::vector<uint16_t> out_dual = data.Run(data.Arena(2));
      ExpectWritten(out_two);
      ExpectWritten(out_dual);
      ExpectSameBits(out_dual, out_two);
      ExpectSameBits(out_dual, out_w);
    }
  }
}

// FP32 router logits (LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32):
// (1) Exact-BF16 FP32 logits produce bit-identical outputs to the BF16 path
//     across decode, grouped verify, ungrouped rotated verify, prefill, both
//     INT4 and INT2 (dual and two-pass), select_bf16_prob 0/1, renormalize 0/1,
//     non-zero logits_offset/stride, and >128 experts (RouteRow<8>).
// (2) Sub-BF16 FP32 logits in [16.0, 16.06) that all collapse to 16.0 in BF16
//     route according to their FP32 order (matching ref::RouteFromLogits on the
//     FP32 values) rather than BF16 tie-breaking.
TEST(MoeInt2Test, Fp32LogitsMatchBf16WhenExactAndUseFp32Precision) {
  const RestoreInt2Dual restore_dual;
  const auto launch_bf16 = [](const MoeData& data,
                              const LiteRtNvidiaMoeArena& arena,
                              const void* d_logits, int32_t offset,
                              int32_t stride, int renormalize,
                              int select_bf16_prob) {
    EXPECT_EQ(cudaMemset(data.d_workspace.get(), 0x5a, data.workspace_bytes),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(data.d_output.get(), 0xff,
                         data.OutputValues() * sizeof(uint16_t)),
              cudaSuccess);
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(
                  &data.shape, &arena, data.d_activation.get(), d_logits,
                  offset, stride, renormalize, select_bf16_prob,
                  static_cast<const float*>(data.d_expert_scale.get()),
                  data.d_workspace.get(), data.d_output.get(),
                  /*stream=*/nullptr),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out(data.OutputValues());
    EXPECT_EQ(cudaMemcpy(out.data(), data.d_output.get(),
                         out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  };
  const auto launch_fp32 = [](const MoeData& data,
                              const LiteRtNvidiaMoeArena& arena,
                              const float* d_logits, int32_t offset,
                              int32_t stride, int renormalize,
                              int select_bf16_prob) {
    EXPECT_EQ(cudaMemset(data.d_workspace.get(), 0x5a, data.workspace_bytes),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(data.d_output.get(), 0xff,
                         data.OutputValues() * sizeof(uint16_t)),
              cudaSuccess);
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
                  &data.shape, &arena, data.d_activation.get(), d_logits,
                  offset, stride, renormalize, select_bf16_prob,
                  static_cast<const float*>(data.d_expert_scale.get()),
                  data.d_workspace.get(), data.d_output.get(),
                  /*stream=*/nullptr),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out(data.OutputValues());
    EXPECT_EQ(cudaMemcpy(out.data(), data.d_output.get(),
                         out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  };

  struct ParityCase {
    MoeInt2Case base;
    int group_rows;
    int renormalize;
    int select_bf16_prob;
  };
  const std::vector<ParityCase> parity_cases = {
      // Decode: INT4 + INT2 (dual and two-pass), both renormalize/select modes.
      {{1, 4, 16, 128, 128, 3, 1, 1, 16, 2, 1}, 0, 1, 0},
      {{1, 4, 16, 128, 128, 1, 0, 0, 0, 0, 1}, 0, 0, 1},
      // >128 experts exercises RouteRow<8>.
      {{1, 4, 160, 64, 64, 3, 1, 1, 0, 0, 1}, 0, 1, 0},
      // Grouped verify (tensor cores) and ungrouped rotated verify.
      {{4, 4, 32, 128, 128, 1, 1, 1, 0, 0, 1}, 1, 1, 0},
      {{4, 2, 16, 128, 128, 3, 1, 1, 16, 2, 1}, 0, 1, 1},
      // Prefill with unique_rows=1 and 2-stage hidden rotation.
      {{128, 4, 16, 128, 128, 3, 1, 1, 16, 2, 1, /*unique_rows=*/1}, 0, 1, 0},
      {{128, 2, 16, 128, 128, 1, 0, 0, 0, 0, 1, /*unique_rows=*/1}, 0, 1, 1},
  };
  for (const ParityCase& pc : parity_cases) {
    SCOPED_TRACE(Describe(pc.base) +
                 " group_rows=" + std::to_string(pc.group_rows) +
                 " renorm=" + std::to_string(pc.renormalize) +
                 " bf16_prob=" + std::to_string(pc.select_bf16_prob));
    const MoeData data(pc.base);
    const int32_t offset = MoeData::kLogitsOffset;
    const int32_t stride = data.LogitsStride();
    // Exact BF16 values stored as FP32, with large sentinel garbage in padding
    // columns outside [offset, offset + experts).
    std::vector<float> fp32_logits(data.logits.size(), 999.0f);
    for (int r = 0; r < pc.base.rows; ++r) {
      for (int e = 0; e < pc.base.experts; ++e) {
        const size_t idx = static_cast<size_t>(r) * stride + offset + e;
        fp32_logits[idx] = ref::Bf16BitsToFloat(data.logits[idx]);
      }
    }
    const CudaPtr d_fp32_logits = UploadCuda(fp32_logits);

    for (int bits : {4, 2}) {
      LiteRtNvidiaMoeArena arena = data.Arena(bits);
      arena.group_rows = pc.group_rows;
      for (int dual : {1, 0}) {
        if (bits == 4 && dual == 0) continue;
        LiteRtNvidiaSetMoeInt2DualOverrideForTest(dual);
        const std::vector<uint16_t> out_bf16 =
            launch_bf16(data, arena, data.d_logits.get(), offset, stride,
                        pc.renormalize, pc.select_bf16_prob);
        const std::vector<uint16_t> out_fp32 = launch_fp32(
            data, arena, static_cast<const float*>(d_fp32_logits.get()), offset,
            stride, pc.renormalize, pc.select_bf16_prob);
        ExpectWritten(out_bf16);
        ExpectSameBits(out_fp32, out_bf16);
      }
    }
  }

  // Sub-BF16 discrimination: four experts in [16.0, 16.06) all round to BF16
  // 16.0 (0x4180), so BF16 tie-breaks to the lowest two indices while FP32
  // selects the true highest two (matching ref::RouteFromLogits on FP32).
  ASSERT_EQ(ref::FloatToBf16Bits(16.00f), ref::FloatToBf16Bits(16.05f));
  ASSERT_EQ(ref::FloatToBf16Bits(16.00f), ref::FloatToBf16Bits(16.03f));
  ASSERT_EQ(ref::FloatToBf16Bits(16.00f), ref::FloatToBf16Bits(16.01f));
  struct PrecisionCase {
    int32_t rows;
    int group_rows;
    int select_bf16_prob;
  };
  const std::vector<PrecisionCase> precision_cases = {
      {1, 0, 1},
      {1, 0, 0},
      {4, 1, 1},
      {128, 0, 1},
  };
  for (const PrecisionCase& pc : precision_cases) {
    SCOPED_TRACE("rows=" + std::to_string(pc.rows) +
                 " group_rows=" + std::to_string(pc.group_rows) +
                 " bf16_prob=" + std::to_string(pc.select_bf16_prob));
    const MoeInt2Case c = {pc.rows,
                           2,
                           16,
                           128,
                           128,
                           3,
                           1,
                           1,
                           0,
                           0,
                           0,
                           /*unique_rows=*/pc.rows > 8 ? 1 : 0};
    const MoeData data(c);
    const int32_t offset = MoeData::kLogitsOffset;
    const int32_t stride = data.LogitsStride();
    std::vector<float> flat_fp32(static_cast<size_t>(c.rows) * c.experts,
                                 -10.0f);
    std::vector<float> padded_fp32(static_cast<size_t>(c.rows) * stride,
                                   999.0f);
    std::vector<uint16_t> padded_bf16(padded_fp32.size(),
                                      ref::FloatToBf16Bits(999.0f));
    for (int r = 0; r < c.rows; ++r) {
      // Experts {b+0, b+1, b+2, b+3} get {16.00, 16.01, 16.05, 16.03}:
      // BF16 picks {b+0, b+1}; FP32 strictly picks {b+2, b+3}.
      const int b = (r * 3) % (c.experts - 4);
      const float vals[4] = {16.00f, 16.01f, 16.05f, 16.03f};
      for (int e = 0; e < c.experts; ++e) {
        const float v = (e >= b && e < b + 4) ? vals[e - b] : -10.0f;
        flat_fp32[static_cast<size_t>(r) * c.experts + e] = v;
        padded_fp32[static_cast<size_t>(r) * stride + offset + e] = v;
        padded_bf16[static_cast<size_t>(r) * stride + offset + e] =
            ref::FloatToBf16Bits(v);
      }
    }
    std::vector<int32_t> ref_indices;
    std::vector<float> ref_weights;
    ref::RouteFromLogits(flat_fp32, c.rows, c.experts, c.top_k,
                         /*renormalize=*/true, pc.select_bf16_prob != 0,
                         ref_indices, ref_weights);
    for (int r = 0; r < c.rows; ++r) {
      const int b = (r * 3) % (c.experts - 4);
      ASSERT_EQ(ref_indices[static_cast<size_t>(r) * c.top_k + 0], b + 2);
      ASSERT_EQ(ref_indices[static_cast<size_t>(r) * c.top_k + 1], b + 3);
    }

    const CudaPtr d_padded_fp32 = UploadCuda(padded_fp32);
    const CudaPtr d_padded_bf16 = UploadCuda(padded_bf16);
    const CudaPtr d_ref_idx = UploadCuda(ref_indices);
    const CudaPtr d_ref_w = UploadCuda(ref_weights);

    LiteRtNvidiaMoeArena arena = data.Arena(2);
    arena.group_rows = pc.group_rows;
    const std::vector<uint16_t> out_fp32 =
        launch_fp32(data, arena, static_cast<const float*>(d_padded_fp32.get()),
                    offset, stride, /*renormalize=*/1, pc.select_bf16_prob);
    const std::vector<uint16_t> out_bf16 =
        launch_bf16(data, arena, d_padded_bf16.get(), offset, stride,
                    /*renormalize=*/1, pc.select_bf16_prob);
    EXPECT_NE(out_fp32, out_bf16);

    // Compare against explicit launch using ref::RouteFromLogits's indices &
    // weights.
    EXPECT_EQ(cudaMemset(data.d_workspace.get(), 0x5a, data.workspace_bytes),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(data.d_output.get(), 0xff,
                         data.OutputValues() * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4Block(
                  &data.shape, &arena, data.d_activation.get(),
                  static_cast<const int32_t*>(d_ref_idx.get()),
                  static_cast<const float*>(d_ref_w.get()),
                  static_cast<const float*>(data.d_expert_scale.get()),
                  data.d_workspace.get(), data.d_output.get(),
                  /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out_ref(data.OutputValues());
    ASSERT_EQ(
        cudaMemcpy(out_ref.data(), data.d_output.get(),
                   out_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    if (pc.select_bf16_prob != 0) {
      ExpectSameBits(out_fp32, out_ref);
    } else {
      float max_diff = 0.0f;
      for (size_t i = 0; i < out_fp32.size(); ++i) {
        max_diff =
            std::max(max_diff, std::fabs(ref::Bf16BitsToFloat(out_fp32[i]) -
                                         ref::Bf16BitsToFloat(out_ref[i])));
      }
      EXPECT_LE(max_diff, 1e-3f);
    }
  }

  // Invalid argument rejections on LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32.
  {
    const MoeInt2Case c = {1, 2, 4, 64, 64, 1, 1, 1, 0, 0, 1};
    const MoeData data(c);
    const std::vector<float> fp32(data.logits.size(), 0.0f);
    const CudaPtr d_fp32 = UploadCuda(fp32);
    LiteRtNvidiaMoeArena arena = data.Arena(2);
    EXPECT_EQ(
        LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
            &data.shape, &arena, data.d_activation.get(), nullptr, 0, c.experts,
            1, 0, static_cast<const float*>(data.d_expert_scale.get()),
            data.d_workspace.get(), data.d_output.get(), nullptr),
        cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
                  &data.shape, &arena, data.d_activation.get(),
                  static_cast<const float*>(d_fp32.get()), -1, c.experts, 1, 0,
                  static_cast<const float*>(data.d_expert_scale.get()),
                  data.d_workspace.get(), data.d_output.get(), nullptr),
              cudaErrorInvalidValue);
    arena.host_memory = 1;
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
                  &data.shape, &arena, data.d_activation.get(),
                  static_cast<const float*>(d_fp32.get()), 0, c.experts, 1, 0,
                  static_cast<const float*>(data.d_expert_scale.get()),
                  data.d_workspace.get(), data.d_output.get(), nullptr),
              cudaErrorInvalidValue);
    static_cast<void>(cudaGetLastError());
  }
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
  const RestoreTwoWarpTier restore_tier;
  const RestoreInt2Dual restore_dual;
  const RestoreHiddenRotFused restore_rot;
  int experts = 64;
  int top_k = 8;
  int model_dim = 512;
  int hidden_dim = 256;
  int rot_d = 32;
  if (const char* text = std::getenv("MOE_INT2_BENCH_SHAPE")) {
    int rot_m = 0;
    const int parsed = std::sscanf(text, "%d,%d,%d,%d,%d,%d", &experts, &top_k,
                                   &model_dim, &hidden_dim, &rot_d, &rot_m);
    ASSERT_TRUE(parsed == 5 || parsed == 6)
        << "MOE_INT2_BENCH_SHAPE=experts,top_k,model_dim,hidden_dim,rot_d[,rot_"
           "m]";
    if (parsed == 6 && rot_d > 0) {
      ASSERT_EQ(rot_d * rot_m, hidden_dim);
    }
  }
  constexpr int kLaunches = 200;
  constexpr int kRoutings = 16;
  const int blocks = model_dim / 32;
  const bool has_two_warp_tier = blocks > 32 && blocks <= 64;
  struct Variant {
    const char* label;
    int bits;
    int dual;
    int rot_fused;
    int two_warp;
  };
  std::vector<Variant> variants = {
      {"int4_widened", 4, 0, 1, 1},
      {"int2_twopass", 2, 0, 1, 1},
      {"int2_dual", 2, 1, 1, 1},
  };
  if (rot_d > 0) {
    variants.push_back({"int2_dual_rot_unfused", 2, 1, 0, 1});
  }
  if (has_two_warp_tier) {
    variants.push_back({"int4_tier96", 4, 0, 1, 0});
    variants.push_back({"int2_twopass_tier96", 2, 0, 1, 0});
    variants.push_back({"int2_dual_tier96", 2, 1, 1, 0});
  }
  for (int32_t rows : {1, 4}) {
    const MoeInt2Case c = {rows, top_k, experts, model_dim, hidden_dim,
                           1,    1,     1,       rot_d,     rot_d > 0 ? 2 : 0,
                           1};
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
    for (const Variant& v : variants) {
      LiteRtNvidiaSetMoeInt2DualOverrideForTest(v.dual);
      LiteRtNvidiaSetMoeHiddenRotationFusedForTest(v.rot_fused);
      LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(v.two_warp);
      const LiteRtNvidiaMoeArena arena = data.Arena(v.bits);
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
      std::printf("moe_int2 rows=%d %s: %.2f us per launch\n", rows, v.label,
                  1000.0f * best_ms / kLaunches);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
}

// Milliseconds per 2048-row prefill launch (the two grouped GEMMs, routing,
// scaling, and hidden rotation) over the widened INT4 and native INT2 arenas.
TEST(MoeInt2Test, TimesPrefillGemm) {
  if (std::getenv("MOE_INT2_TIMING") == nullptr) {
    GTEST_SKIP() << "Set MOE_INT2_TIMING=1.";
  }
  int experts = 64;
  int top_k = 8;
  int model_dim = 512;
  int hidden_dim = 256;
  int rot_d = 32;
  if (const char* text = std::getenv("MOE_INT2_BENCH_SHAPE")) {
    int rot_m = 0;
    const int parsed = std::sscanf(text, "%d,%d,%d,%d,%d,%d", &experts, &top_k,
                                   &model_dim, &hidden_dim, &rot_d, &rot_m);
    ASSERT_TRUE(parsed == 5 || parsed == 6)
        << "MOE_INT2_BENCH_SHAPE=experts,top_k,model_dim,hidden_dim,rot_d[,rot_"
           "m]";
    if (parsed == 6 && rot_d > 0) {
      ASSERT_EQ(rot_d * rot_m, hidden_dim);
    }
  }
  constexpr int32_t kRows = 2048;
  constexpr int kLaunches = 20;
  const MoeInt2Case c = {
      kRows, top_k, experts, model_dim,         hidden_dim, 1,
      1,     1,     rot_d,   rot_d > 0 ? 2 : 0, 1,          /*unique_rows=*/1};
  const LiteRtNvidiaMoeShape shape = {
      kRows, top_k, experts, model_dim, hidden_dim, 1, /*unique_rows=*/1};
  ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape)) << Describe(c);
  const MoeData data(c);
  cudaEvent_t start;
  cudaEvent_t stop;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (int bits : {4, 2}) {
    const LiteRtNvidiaMoeArena arena = data.Arena(bits);
    // Warm up once before timing.
    ASSERT_EQ(
        LiteRtNvidiaLaunchMoeInt4BlockLogits(
            &data.shape, &arena, data.d_activation.get(), data.d_logits.get(),
            MoeData::kLogitsOffset, data.LogitsStride(), /*renormalize=*/1,
            /*select_bf16_prob=*/0,
            static_cast<const float*>(data.d_expert_scale.get()),
            data.d_workspace.get(), data.d_output.get(),
            /*stream=*/nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    float best_ms = 0.0f;
    for (int pass = 0; pass < 3; ++pass) {
      ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
      for (int i = 0; i < kLaunches; ++i) {
        ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(
                      &data.shape, &arena, data.d_activation.get(),
                      data.d_logits.get(), MoeData::kLogitsOffset,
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
    std::printf("moe_int2 prefill rows=%d weight_bits=%d: %.3f ms per launch\n",
                kRows, bits, best_ms / kLaunches);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

}  // namespace
