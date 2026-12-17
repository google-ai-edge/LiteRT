/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Per-op CPU-vs-GPU parity for the building blocks of the Qwen3.5 attention
// and MLP graph. Every stage below is one step of `GatedAttention` / `Mlp`
// (see qwen3_5_graph.h), run on XNNPACK and on ML Drift with identical inputs
// at two sizes: the tiny test configuration and the Qwen3.5-0.8B attention
// sizes. When the end-to-end graph diverges between the backends, the first
// failing stage here names the op to look at.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_graph.h"
#include "tensor/models/qwen3_5/qwen3_5_ops.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/models/qwen3_5/test_backends.h"
#include "tensor/models/qwen3_5/test_backends_ml_drift.h"
#include "tensor/models/qwen3_5/test_model.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3_5 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::litert::tensor::examples::LazyTensorMapping;
using ::testing::HasSubstr;

constexpr float kEps = 1e-6f;

// Sizes of one attention/MLP block.
struct Dims {
  const char* name;
  int seq;
  int hidden;
  int heads;
  int kv_heads;
  int head_dim;
  int rotary;
  int inter;
  int vocab;
  float rope_theta;
  // Gated DeltaNet: value heads (= key heads here), key/value head dims,
  // conv kernel.
  int gdn_heads;
  int gdn_k_dim;
  int gdn_v_dim;
  int gdn_kernel;
  int groups() const { return heads / kv_heads; }
  int q_dim() const { return 2 * heads * head_dim; }  // [query, gate] per head
  int conv_dim() const { return gdn_heads * (2 * gdn_k_dim + gdn_v_dim); }
};

// Same as TinyHybridModel() / RealSizeHybridModel().
constexpr Dims kTiny = {"tiny", 3, 8, 2, 1, 8, 4, 12, 10, 10000.0f, 2, 4, 4, 4};
constexpr Dims kReal = {"real_size", 4,  1024, 8,  2,   256, 64,
                        3584,        64, 1e7f, 16, 128, 128, 4};
const Dims kAllDims[] = {kTiny, kReal};

// Weight scale ~ 1/sqrt(fan_in), as a power of two.
float FcScale(int fan_in) {
  return std::exp2(
      -std::round(std::log2(std::sqrt(static_cast<float>(fan_in)))));
}

int64_t Count(const std::vector<int>& shape) {
  int64_t n = 1;
  for (int d : shape) n *= d;
  return n;
}

// A graph input: `name` and `shape` of the placeholder, `seed`/`scale` of the
// pseudo-random data fed to it.
struct Input {
  std::string name;
  std::vector<int> shape;
  uint32_t seed;
  float scale = 1.0f;
};

// Constant weight created inside a stage, for the backend's tensor type.
template <class T>
T Const(absl::string_view name, std::vector<int> shape, uint32_t seed,
        float scale) {
  return T({.name = std::string(name),
            .type = Type::kFP32,
            .shape = shape,
            .buffer = Random(Count(shape), seed, scale)});
}

template <class T>
T Eps() {
  return T({.type = Type::kFP32, .shape = {1}, .buffer = kEps});
}

std::vector<float> RopeTable(const Dims& d, int dim, bool is_cos) {
  std::vector<float> cos, sin;
  RopeTables(/*start_pos=*/0, d.seq, dim, d.rope_theta, cos, sin);
  return is_cos ? cos : sin;
}

// Builds the stage graph for `Backend` from `inputs`, feeds `data`, returns
// the output values.
template <class Backend, class Build>
absl::StatusOr<std::vector<float>> RunStage(
    Build&& build, const std::vector<Input>& inputs,
    const std::vector<std::vector<float>>& data) {
  using T = Tensor<typename Backend::Tag>;
  std::vector<T> placeholders;
  placeholders.reserve(inputs.size());
  for (const Input& input : inputs) {
    placeholders.push_back(
        T({.name = input.name, .type = Type::kFP32, .shape = input.shape}));
  }
  std::vector<FedInput> fed;
  fed.reserve(inputs.size());
  for (int i = 0; i < inputs.size(); ++i) {
    fed.push_back({placeholders[i], data[i]});
  }
  T output = build(placeholders);
  output.SetName("out");
  return Backend::Run(fed, output);
}

// Runs `build` on both backends and expects the outputs to agree within
// |cpu - gpu| <= atol + rtol * |cpu|.
template <class Build>
void ExpectParity(absl::string_view stage, Build&& build,
                  const std::vector<Input>& inputs,
                  std::vector<std::vector<float>> data = {}, float atol = 1e-4f,
                  float rtol = 1e-4f) {
  SCOPED_TRACE(std::string(stage));
  if (data.empty()) {
    for (const Input& input : inputs) {
      data.push_back(Random(Count(input.shape), input.seed, input.scale));
    }
  }
  absl::StatusOr<std::vector<float>> cpu =
      RunStage<XnnpackBackend>(build, inputs, data);
  absl::StatusOr<std::vector<float>> gpu =
      RunStage<MlDriftBackend>(build, inputs, data);
  ASSERT_THAT(cpu, IsOk());
  ASSERT_THAT(gpu, IsOk());
  ASSERT_EQ(cpu->size(), gpu->size());

  float max_abs_diff = 0.0f;
  float worst_ratio = 0.0f;
  int worst = 0;
  for (int i = 0; i < cpu->size(); ++i) {
    const float diff = std::abs((*cpu)[i] - (*gpu)[i]);
    max_abs_diff = std::max(max_abs_diff, diff);
    const float ratio = diff / (atol + rtol * std::abs((*cpu)[i]));
    if (ratio > worst_ratio) {
      worst_ratio = ratio;
      worst = i;
    }
  }
  ABSL_LOG(INFO) << "[parity] " << stage << ": " << cpu->size()
                 << " values, max_abs_diff=" << max_abs_diff
                 << ", worst at index " << worst << " (cpu=" << (*cpu)[worst]
                 << ", gpu=" << (*gpu)[worst] << ")";
  EXPECT_LE(worst_ratio, 1.0f) << "index " << worst << ": cpu=" << (*cpu)[worst]
                               << " gpu=" << (*gpu)[worst];
}

// Returns the input data of the stage in the order of `inputs`, with the
// positional tables / mask replacing the pseudo-random data where needed.
std::vector<std::vector<float>> WithTables(
    const std::vector<Input>& inputs,
    const std::vector<std::pair<std::string, std::vector<float>>>& fixed) {
  std::vector<std::vector<float>> data;
  for (const Input& input : inputs) {
    auto it = std::find_if(fixed.begin(), fixed.end(), [&](const auto& f) {
      return f.first == input.name;
    });
    data.push_back(it != fixed.end()
                       ? it->second
                       : Random(Count(input.shape), input.seed, input.scale));
  }
  return data;
}

std::string Stage(const Dims& d, absl::string_view what) {
  return absl::StrCat(d.name, ": ", what);
}

#define T_OF(in) std::decay_t<decltype((in)[0])>

// --- Projections -----------------------------------------------------------

TEST(Qwen3_5OpParity, LmHeadFullyConnected) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "FullyConnected [1,seq,hidden] x [vocab,hidden]"),
        [d](auto& in) {
          using T = T_OF(in);
          return FullyConnected(
              in[0], Const<T>("w", {d.vocab, d.hidden}, 11, FcScale(d.hidden)));
        },
        {{"x", {1, d.seq, d.hidden}, 1}});
  }
}

TEST(Qwen3_5OpParity, QueryProjection) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "FullyConnected q_proj [2*heads*head_dim, hidden]"),
                 [d](auto& in) {
                   using T = T_OF(in);
                   return FullyConnected(
                       in[0], Const<T>("wq", {d.q_dim(), d.hidden}, 12,
                                       FcScale(d.hidden)));
                 },
                 {{"x", {1, d.seq, d.hidden}, 1}});
  }
}

TEST(Qwen3_5OpParity, OutputProjection) {
  for (const Dims& d : kAllDims) {
    const int in_dim = d.heads * d.head_dim;
    ExpectParity(Stage(d, "FullyConnected o_proj [hidden, heads*head_dim]"),
                 [d, in_dim](auto& in) {
                   using T = T_OF(in);
                   return FullyConnected(
                       in[0],
                       Const<T>("wo", {d.hidden, in_dim}, 13, FcScale(in_dim)));
                 },
                 {{"x", {1, d.seq, in_dim}, 2}});
  }
}

TEST(Qwen3_5OpParity, Int8ChannelFullyConnected) {
  for (const Dims& d : kAllDims) {
    const int in_dim = std::max(d.hidden, weights::kQ4_0BlockSize);
    TensorHandle w_fp32(
        {.name = "w",
         .type = Type::kFP32,
         .shape = {d.vocab, in_dim},
         .buffer = Random(d.vocab * in_dim, 14, FcScale(in_dim))});
    ASSERT_OK_AND_ASSIGN(TensorHandle w_i8,
                         weights::QuantizeTensorToInt8Channel("w_i8", w_fp32));
    // XNNPACK quantizes activations dynamically (qd8); ML Drift keeps FP32.
    ExpectParity(
        Stage(d, "FullyConnected int8_channel [vocab, in_dim]"),
        [w_i8](auto& in) {
          using T = T_OF(in);
          return FullyConnected(in[0], T(w_i8));
        },
        {{"x", {1, d.seq, in_dim}, 3}}, /*data=*/{}, /*atol=*/0.15f,
        /*rtol=*/0.05f);
  }
}

TEST(Qwen3_5OpParity, Q4_0FullyConnected) {
  for (const Dims& d : kAllDims) {
    const int in_dim = std::max(d.hidden, weights::kQ4_0BlockSize);
    TensorHandle w_fp32(
        {.name = "w",
         .type = Type::kFP32,
         .shape = {d.vocab, in_dim},
         .buffer = Random(d.vocab * in_dim, 15, FcScale(in_dim))});
    ASSERT_OK_AND_ASSIGN(TensorHandle w_q4,
                         weights::QuantizeTensorToQ4_0("w_q4", w_fp32));
    ExpectParity(
        Stage(d, "FullyConnected q4_0 [vocab, in_dim]"),
        [w_q4](auto& in) {
          using T = T_OF(in);
          return FullyConnected(in[0], T(w_q4));
        },
        {{"x", {1, d.seq, in_dim}, 4}}, /*data=*/{}, /*atol=*/0.2f,
        /*rtol=*/0.05f);
  }
}

// --- Reshape / Slice / Transpose on the head axis --------------------------

TEST(Qwen3_5OpParity, Reshape3DTo4D) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "Reshape [1,seq,q_dim] -> [1,seq,heads,2*head_dim]"),
                 [d](auto& in) {
                   return Reshape(in[0], {1, d.seq, d.heads, 2 * d.head_dim});
                 },
                 {{"x", {1, d.seq, d.q_dim()}, 3}});
  }
}

TEST(Qwen3_5OpParity, SliceQueryHalf) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "Slice query half of [1,seq,heads,2*head_dim]"),
                 [d](auto& in) {
                   return Slice(in[0], {0, 0, 0, 0},
                                {1, d.seq, d.heads, d.head_dim});
                 },
                 {{"x", {1, d.seq, d.heads, 2 * d.head_dim}, 4}});
  }
}

TEST(Qwen3_5OpParity, SliceGateHalfThenReshape) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "Slice gate half + Reshape -> [1,seq,heads*head_dim]"),
        [d](auto& in) {
          auto gate = Slice(in[0], {0, 0, 0, d.head_dim},
                            {1, d.seq, d.heads, d.head_dim});
          return Reshape(gate, {1, d.seq, d.heads * d.head_dim});
        },
        {{"x", {1, d.seq, d.heads, 2 * d.head_dim}, 4}});
  }
}

TEST(Qwen3_5OpParity, Transpose0213) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "Transpose [1,seq,heads,head_dim] -> [1,heads,seq,head_dim]"),
        [](auto& in) { return Transpose(in[0], {0, 2, 1, 3}); },
        {{"x", {1, d.seq, d.heads, d.head_dim}, 5}});
  }
}

TEST(Qwen3_5OpParity, TransposeBackAndMerge) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "Transpose back + Reshape -> [1,seq,heads*head_dim]"),
                 [d](auto& in) {
                   return Reshape(Transpose(in[0], {0, 2, 1, 3}),
                                  {1, d.seq, d.heads * d.head_dim});
                 },
                 {{"x", {1, d.heads, d.seq, d.head_dim}, 6}});
  }
}

// --- Norms -----------------------------------------------------------------

TEST(Qwen3_5OpParity, RmsNorm3D) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "RmsNorm [1,seq,hidden]"),
                 [d](auto& in) {
                   using T = T_OF(in);
                   return RmsNorm(in[0], Const<T>("w", {d.hidden}, 21, 0.5f),
                                  Eps<T>());
                 },
                 {{"x", {1, d.seq, d.hidden}, 7, 2.0f}});
  }
}

TEST(Qwen3_5OpParity, RmsNorm4DPerHead) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "RmsNorm [1,heads,seq,head_dim] with [head_dim] scale"),
        [d](auto& in) {
          using T = T_OF(in);
          return RmsNorm(in[0], Const<T>("w", {d.head_dim}, 22, 0.5f),
                         Eps<T>());
        },
        {{"x", {1, d.heads, d.seq, d.head_dim}, 8, 2.0f}});
  }
}

// --- RoPE ------------------------------------------------------------------

TEST(Qwen3_5OpParity, SliceLastAxisLow) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "Slice rotary part [.., 0:rotary]"),
                 [d](auto& in) {
                   return Slice(in[0], {0, 0, 0, 0},
                                {1, d.heads, d.seq, d.rotary});
                 },
                 {{"x", {1, d.heads, d.seq, d.head_dim}, 9}});
  }
}

TEST(Qwen3_5OpParity, SliceLastAxisHigh) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "Slice pass-through part [.., rotary:head_dim]"),
                 [d](auto& in) {
                   return Slice(in[0], {0, 0, 0, d.rotary},
                                {1, d.heads, d.seq, d.head_dim - d.rotary});
                 },
                 {{"x", {1, d.heads, d.seq, d.head_dim}, 9}});
  }
}

TEST(Qwen3_5OpParity, ConcatLastAxis) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "Concatenation [.., rotary] ++ [.., head_dim-rotary]"),
        [](auto& in) { return Concatenation({in[0], in[1]}, 3); },
        {{"a", {1, d.heads, d.seq, d.rotary}, 10},
         {"b", {1, d.heads, d.seq, d.head_dim - d.rotary}, 11}});
  }
}

TEST(Qwen3_5OpParity, SliceNegConcat) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "rotate_half on [1,heads,seq,rotary]"),
        [d](auto& in) {
          const int half = d.rotary / 2;
          auto x1 = Slice(in[0], {0, 0, 0, 0}, {1, d.heads, d.seq, half});
          auto x2 = Slice(in[0], {0, 0, 0, half}, {1, d.heads, d.seq, half});
          return Concatenation({Neg(x2), x1}, 3);
        },
        {{"x", {1, d.heads, d.seq, d.rotary}, 12}});
  }
}

TEST(Qwen3_5OpParity, MulBroadcastTable) {
  for (const Dims& d : kAllDims) {
    const std::vector<Input> inputs = {{"x", {1, d.heads, d.seq, d.rotary}, 13},
                                       {"cos", {1, 1, d.seq, d.rotary}, 0}};
    ExpectParity(
        Stage(d, "Mul [1,heads,seq,rotary] * [1,1,seq,rotary]"),
        [](auto& in) { return Mul(in[0], in[1]); }, inputs,
        WithTables(inputs, {{"cos", RopeTable(d, d.rotary, true)}}));
  }
}

TEST(Qwen3_5OpParity, RoPEFullHead) {
  for (const Dims& d : kAllDims) {
    const std::vector<Input> inputs = {
        {"x", {1, d.heads, d.seq, d.head_dim}, 14},
        {"cos", {1, 1, d.seq, d.head_dim}, 0},
        {"sin", {1, 1, d.seq, d.head_dim}, 0}};
    ExpectParity(
        Stage(d, "RoPE over the full head"),
        [](auto& in) { return RoPE(in[0], in[1], in[2]); }, inputs,
        WithTables(inputs, {{"cos", RopeTable(d, d.head_dim, true)},
                            {"sin", RopeTable(d, d.head_dim, false)}}));
  }
}

TEST(Qwen3_5OpParity, PartialRoPE) {
  for (const Dims& d : kAllDims) {
    const std::vector<Input> inputs = {
        {"x", {1, d.heads, d.seq, d.head_dim}, 16},
        {"cos", {1, 1, d.seq, d.rotary}, 0},
        {"sin", {1, 1, d.seq, d.rotary}, 0}};
    ExpectParity(
        Stage(d, "PartialRoPE"),
        [d](auto& in) { return PartialRoPE(in[0], in[1], in[2], d.rotary); },
        inputs,
        WithTables(inputs, {{"cos", RopeTable(d, d.rotary, true)},
                            {"sin", RopeTable(d, d.rotary, false)}}));
  }
}

// --- Attention core --------------------------------------------------------

// ML Drift's BatchedMatMul does not broadcast the head axis; a graph that
// relies on it must be rejected at conversion, not computed with zeros for the
// heads beyond the rhs extent.
TEST(Qwen3_5OpParity, BatchMatMulHeadBroadcastIsRejectedOnMlDrift) {
  const Dims& d = kTiny;
  const std::vector<Input> inputs = {
      {"q", {1, d.heads, d.seq, d.head_dim}, 17},
      {"k", {1, d.kv_heads, d.seq, d.head_dim}, 18}};
  std::vector<std::vector<float>> data;
  for (const Input& input : inputs) {
    data.push_back(Random(Count(input.shape), input.seed, input.scale));
  }
  auto build = [](auto& in) { return BatchMatMul(in[0], in[1], false, true); };
  EXPECT_THAT(RunStage<XnnpackBackend>(build, inputs, data), IsOk());
  EXPECT_THAT(
      RunStage<MlDriftBackend>(build, inputs, data),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("broadcast")));
}

TEST(Qwen3_5OpParity, RepeatKVHeads) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "RepeatKVHeads [1,kv_heads,seq,head_dim] x groups"),
                 [d](auto& in) { return RepeatKVHeads(in[0], d.groups()); },
                 {{"k", {1, d.kv_heads, d.seq, d.head_dim}, 18}});
  }
}

TEST(Qwen3_5OpParity, BatchMatMulQKRepeatedHeads) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "BatchMatMul q x RepeatKVHeads(k)^T"),
                 [d](auto& in) {
                   return BatchMatMul(in[0], RepeatKVHeads(in[1], d.groups()),
                                      false, true);
                 },
                 {{"q", {1, d.heads, d.seq, d.head_dim}, 17},
                  {"k", {1, d.kv_heads, d.seq, d.head_dim}, 18}});
  }
}

TEST(Qwen3_5OpParity, ScoresScaleMaskSoftmax) {
  for (const Dims& d : kAllDims) {
    const std::vector<Input> inputs = {
        {"s", {1, d.heads, d.seq, d.seq}, 19, 4.0f},
        {"mask", {1, 1, d.seq, d.seq}, 0}};
    ExpectParity(
        Stage(d, "Softmax(s * scale + mask)"),
        [d](auto& in) {
          using T = T_OF(in);
          T scale({.type = Type::kFP32,
                   .shape = {1},
                   .buffer = 1.0f / std::sqrt(static_cast<float>(d.head_dim))});
          return Softmax(Add(Mul(in[0], scale), in[1]));
        },
        inputs, WithTables(inputs, {{"mask", CausalMask(d.seq, d.seq)}}));
  }
}

TEST(Qwen3_5OpParity, BatchMatMulPVRepeatedHeads) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "BatchMatMul p x RepeatKVHeads(v)"),
                 [d](auto& in) {
                   return BatchMatMul(in[0], RepeatKVHeads(in[1], d.groups()));
                 },
                 {{"p", {1, d.heads, d.seq, d.seq}, 20},
                  {"v", {1, d.kv_heads, d.seq, d.head_dim}, 21}});
  }
}

TEST(Qwen3_5OpParity, SdpaRepeatedKv) {
  for (const Dims& d : kAllDims) {
    const std::vector<Input> inputs = {
        {"q", {1, d.heads, d.seq, d.head_dim}, 22},
        {"k", {1, d.kv_heads, d.seq, d.head_dim}, 23},
        {"v", {1, d.kv_heads, d.seq, d.head_dim}, 24},
        {"mask", {1, 1, d.seq, d.seq}, 0}};
    ExpectParity(
        Stage(d, "SDPA with RepeatKVHeads(k/v) and causal mask"),
        [d](auto& in) {
          return ScaledDotProductAttention(
              in[0], RepeatKVHeads(in[1], d.groups()),
              RepeatKVHeads(in[2], d.groups()), in[3],
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        inputs, WithTables(inputs, {{"mask", CausalMask(d.seq, d.seq)}}));
  }
}

// Decode-step attention: one query over a cache of `seq` keys plus itself.
TEST(Qwen3_5OpParity, SdpaDecodeStepOverCache) {
  for (const Dims& d : kAllDims) {
    const int kv_len = d.seq + 1;
    const std::vector<Input> inputs = {
        {"q", {1, d.heads, 1, d.head_dim}, 22},
        {"k_cache", {1, d.kv_heads, d.seq, d.head_dim}, 23},
        {"v_cache", {1, d.kv_heads, d.seq, d.head_dim}, 24},
        {"k", {1, d.kv_heads, 1, d.head_dim}, 25},
        {"v", {1, d.kv_heads, 1, d.head_dim}, 26},
        {"mask", {1, 1, 1, kv_len}, 0}};
    ExpectParity(
        Stage(d, "SDPA q[1] over Concatenation(cache, k/v)"),
        [d](auto& in) {
          auto k_all = Concatenation({in[1], in[3]}, 2);
          auto v_all = Concatenation({in[2], in[4]}, 2);
          return ScaledDotProductAttention(
              in[0], RepeatKVHeads(k_all, d.groups()),
              RepeatKVHeads(v_all, d.groups()), in[5],
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        inputs, WithTables(inputs, {{"mask", CausalMask(1, kv_len)}}));
  }
}

TEST(Qwen3_5OpParity, OutputGate) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "ctx * Logistic(gate)"),
                 [](auto& in) { return Mul(in[0], Logistic(in[1])); },
                 {{"ctx", {1, d.seq, d.heads * d.head_dim}, 25},
                  {"gate", {1, d.seq, d.heads * d.head_dim}, 26, 4.0f}});
  }
}

// --- MLP and residual ------------------------------------------------------

TEST(Qwen3_5OpParity, FeedForwardSwiGlu) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "FeedForward SwiGLU"),
        [d](auto& in) {
          using T = T_OF(in);
          return FeedForward(
              in[0], Const<T>("wg", {d.inter, d.hidden}, 31, FcScale(d.hidden)),
              Const<T>("wu", {d.inter, d.hidden}, 32, FcScale(d.hidden)),
              Const<T>("wd", {d.hidden, d.inter}, 33, FcScale(d.inter)),
              FFNActivation::kSwish);
        },
        {{"x", {1, d.seq, d.hidden}, 27}});
  }
}

TEST(Qwen3_5OpParity, ResidualAdd) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "Add residual"), [](auto& in) { return Add(in[0], in[1]); },
        {{"a", {1, d.seq, d.hidden}, 28}, {"b", {1, d.seq, d.hidden}, 29}});
  }
}

// Two FullyConnected ops sharing one input, as in q/k/v projections.
TEST(Qwen3_5OpParity, SharedInputProjections) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "FC(x, wk) + FC(x, wv)"),
                 [d](auto& in) {
                   using T = T_OF(in);
                   const int kv_dim = d.kv_heads * d.head_dim;
                   return Add(
                       FullyConnected(in[0], Const<T>("wk", {kv_dim, d.hidden},
                                                      41, FcScale(d.hidden))),
                       FullyConnected(in[0], Const<T>("wv", {kv_dim, d.hidden},
                                                      42, FcScale(d.hidden))));
                 },
                 {{"x", {1, d.seq, d.hidden}, 30}});
  }
}

// --- Gated DeltaNet building blocks -----------------------------------------

// Causal depthwise conv over the sequence: [state; x] -> DepthwiseConv2D
// (valid) with a [1, 1, kernel, conv_dim] filter, then SiLU.
TEST(Qwen3_5OpParity, CausalDepthwiseConv) {
  for (const Dims& d : kAllDims) {
    const int state_len = d.gdn_kernel - 1;
    ExpectParity(
        Stage(d, "Concat(state, x) + DepthwiseConv2D [1,1,K,C] + Swish"),
        [d, state_len](auto& in) {
          using T = T_OF(in);
          auto conv_in = Concatenation({in[0], in[1]}, 1);
          auto conv_out = DepthwiseConv2D(
              Reshape(conv_in, {1, 1, d.seq + state_len, d.conv_dim()}),
              Const<T>("filter", {1, 1, d.gdn_kernel, d.conv_dim()}, 51, 1.0f),
              1, 1, kPaddingValid);
          return Swish(Reshape(conv_out, {1, d.seq, d.conv_dim()}));
        },
        {{"state", {1, state_len, d.conv_dim()}, 52},
         {"x", {1, d.seq, d.conv_dim()}, 53}});
  }
}

TEST(Qwen3_5OpParity, ConvStateUpdateSlice) {
  for (const Dims& d : kAllDims) {
    const int state_len = d.gdn_kernel - 1;
    ExpectParity(Stage(d, "Slice last kernel-1 rows of Concat(state, x)"),
                 [d, state_len](auto& in) {
                   auto conv_in = Concatenation({in[0], in[1]}, 1);
                   return Slice(conv_in, {0, d.seq, 0},
                                {1, state_len, d.conv_dim()});
                 },
                 {{"state", {1, state_len, d.conv_dim()}, 52},
                  {"x", {1, d.seq, d.conv_dim()}, 53}});
  }
}

TEST(Qwen3_5OpParity, SoftplusGate) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "exp(-exp(A_log) * softplus(a + dt_bias))"),
                 [d](auto& in) {
                   using T = T_OF(in);
                   auto g = Mul(
                       Softplus(Add(in[0], Const<T>("dt_bias", {d.gdn_heads},
                                                    54, 4.0f))),
                       Neg(Exp(Const<T>("a_log", {d.gdn_heads}, 55, 2.0f))));
                   return Exp(g);
                 },
                 {{"a", {1, d.seq, d.gdn_heads}, 56, 2.0f}});
  }
}

TEST(Qwen3_5OpParity, ScaledL2NormPerHead) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "l2norm(q) / sqrt(Dk) as RmsNorm [1,H,seq,Dk]"),
                 [d](auto& in) {
                   return ScaledL2Norm(
                       in[0], d.gdn_k_dim, 1e-6f,
                       1.0f / std::sqrt(static_cast<float>(d.gdn_k_dim)));
                 },
                 {{"q", {1, d.gdn_heads, d.seq, d.gdn_k_dim}, 57, 2.0f}});
  }
}

TEST(Qwen3_5OpParity, StateDecayBroadcast) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "Mul S[1,H,Dk,Dv] * decay[1,H,1,1]"),
                 [](auto& in) { return Mul(in[0], in[1]); },
                 {{"S", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 58},
                  {"decay", {1, d.gdn_heads, 1, 1}, 59, 0.5f}});
  }
}

TEST(Qwen3_5OpParity, KvMemoryReadout) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "BatchMatMul k[1,H,1,Dk] x S[1,H,Dk,Dv]"),
                 [](auto& in) { return BatchMatMul(in[0], in[1]); },
                 {{"k", {1, d.gdn_heads, 1, d.gdn_k_dim}, 60},
                  {"S", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 61}});
  }
}

TEST(Qwen3_5OpParity, OuterProductUpdate) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "BatchMatMul k^T[1,H,Dk,1] x delta[1,H,1,Dv]"),
                 [](auto& in) {
                   return BatchMatMul(Transpose(in[0], {0, 1, 3, 2}), in[1]);
                 },
                 {{"k", {1, d.gdn_heads, 1, d.gdn_k_dim}, 62},
                  {"delta", {1, d.gdn_heads, 1, d.gdn_v_dim}, 63}});
  }
}

// One full delta-rule step: S' = S * decay + k^T (beta (v - k S)); o = q S'.
TEST(Qwen3_5OpParity, DeltaRuleStep) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "delta-rule step output q S'"),
                 [](auto& in) {
                   auto state = Mul(in[0], in[4]);
                   auto kv_mem = BatchMatMul(in[2], state);
                   auto delta = Mul(Sub(in[3], kv_mem), in[5]);
                   state =
                       Add(state,
                           BatchMatMul(Transpose(in[2], {0, 1, 3, 2}), delta));
                   return BatchMatMul(in[1], state);
                 },
                 {{"S", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 64},
                  {"q", {1, d.gdn_heads, 1, d.gdn_k_dim}, 65},
                  {"k", {1, d.gdn_heads, 1, d.gdn_k_dim}, 66},
                  {"v", {1, d.gdn_heads, 1, d.gdn_v_dim}, 67},
                  {"decay", {1, d.gdn_heads, 1, 1}, 68, 0.5f},
                  {"beta", {1, d.gdn_heads, 1, 1}, 69, 0.5f}});
  }
}

TEST(Qwen3_5OpParity, GatedRmsNorm) {
  for (const Dims& d : kAllDims) {
    ExpectParity(Stage(d, "RmsNorm(o) * Swish(z) per head"),
                 [d](auto& in) {
                   using T = T_OF(in);
                   auto o = RmsNorm(
                       in[0], Const<T>("w", {d.gdn_v_dim}, 70, 0.5f), Eps<T>());
                   return Mul(o, Swish(in[1]));
                 },
                 {{"o", {1, d.seq, d.gdn_heads, d.gdn_v_dim}, 71, 2.0f},
                  {"z", {1, d.seq, d.gdn_heads, d.gdn_v_dim}, 72, 2.0f}});
  }
}

TEST(Qwen3_5OpParity, FusedCausalConv1dSiLU) {
  for (const Dims& d : kAllDims) {
    const int state_len = d.gdn_kernel - 1;
    ExpectParity(
        Stage(d, "CausalConv1dSiLU qkv output"),
        [d](auto& in) {
          using T = T_OF(in);
          auto [qkv, state_out] = CausalConv1dSiLU(
              in[0], in[1],
              Const<T>("filter", {1, 1, d.gdn_kernel, d.conv_dim()}, 51, 1.0f),
              /*batch=*/1, d.seq, d.conv_dim(), d.gdn_kernel);
          return qkv;
        },
        {{"x", {1, d.seq, d.conv_dim()}, 53},
         {"state", {1, state_len, d.conv_dim()}, 52}});
    ExpectParity(
        Stage(d, "CausalConv1dSiLU conv_state_out"),
        [d](auto& in) {
          using T = T_OF(in);
          auto [qkv, state_out] = CausalConv1dSiLU(
              in[0], in[1],
              Const<T>("filter", {1, 1, d.gdn_kernel, d.conv_dim()}, 51, 1.0f),
              /*batch=*/1, d.seq, d.conv_dim(), d.gdn_kernel);
          return state_out;
        },
        {{"x", {1, d.seq, d.conv_dim()}, 53},
         {"state", {1, state_len, d.conv_dim()}, 52}});
  }
}

void ExpectFusedGatedDeltaNetParity(const Dims& d) {
  Config cfg;
  cfg.linear_num_key_heads = d.gdn_heads;
  cfg.linear_num_value_heads = d.gdn_heads;
  cfg.linear_key_head_dim = d.gdn_k_dim;
  cfg.linear_value_head_dim = d.gdn_v_dim;
  cfg.rms_norm_eps = kEps;
  const int value_dim = d.gdn_heads * d.gdn_v_dim;
  ExpectParity(
      Stage(d, "GatedDeltaNetRecurrent o output"),
      [d, cfg](auto& in) {
        using T = T_OF(in);
        auto [o, state_out] = GatedDeltaNetRecurrent(
            in[0], in[1], in[2], in[3], in[4],
            Const<T>("a_log", {d.gdn_heads}, 55, 1.0f),
            Const<T>("dt_bias", {d.gdn_heads}, 54, 1.0f),
            Const<T>("norm", {d.gdn_v_dim}, 70, 0.5f), cfg, Eps<T>());
        return o;
      },
      {{"qkv", {1, d.seq, d.conv_dim()}, 80},
       {"z", {1, d.seq, value_dim}, 81},
       {"a", {1, d.seq, d.gdn_heads}, 82},
       {"b", {1, d.seq, d.gdn_heads}, 83},
       {"state", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 84}});
  ExpectParity(
      Stage(d, "GatedDeltaNetRecurrent state_out"),
      [d, cfg, value_dim](auto& in) {
        using T = T_OF(in);
        auto [o, state_out] = GatedDeltaNetRecurrent(
            in[0], Const<T>("z", {1, d.seq, value_dim}, 81, 1.0f), in[1],
            in[2], in[3], Const<T>("a_log", {d.gdn_heads}, 55, 1.0f),
            Const<T>("dt_bias", {d.gdn_heads}, 54, 1.0f),
            Const<T>("norm", {d.gdn_v_dim}, 70, 0.5f), cfg, Eps<T>());
        return state_out;
      },
      {{"qkv", {1, d.seq, d.conv_dim()}, 80},
       {"a", {1, d.seq, d.gdn_heads}, 82},
       {"b", {1, d.seq, d.gdn_heads}, 83},
       {"state", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 84}});
}

TEST(Qwen3_5OpParity, FusedGatedDeltaNetRecurrent) {
  for (const Dims& d : kAllDims) {
    ExpectFusedGatedDeltaNetParity(d);
  }
}

TEST(Qwen3_5OpParity, FusedGatedDeltaNetRecurrentSigmoidGate) {
  for (const Dims& base : kAllDims) {
    for (const int seq : {1, base.seq}) {
      Dims d = base;
      d.seq = seq;
      Config cfg;
      cfg.linear_num_key_heads = d.gdn_heads;
      cfg.linear_num_value_heads = d.gdn_heads;
      cfg.linear_key_head_dim = d.gdn_k_dim;
      cfg.linear_value_head_dim = d.gdn_v_dim;
      cfg.rms_norm_eps = kEps;
      const int value_dim = d.gdn_heads * d.gdn_v_dim;
      ExpectParity(
          Stage(d, absl::StrCat("GatedDeltaNetRecurrent sigmoid gate seq=",
                                seq)),
          [d, cfg](auto& in) {
            using T = T_OF(in);
            auto [o, state_out] = GatedDeltaNetRecurrent(
                in[0], in[1], in[2], in[3], in[4],
                Const<T>("a_log", {d.gdn_heads}, 55, 1.0f),
                Const<T>("dt_bias", {d.gdn_heads}, 54, 1.0f),
                Const<T>("norm", {d.gdn_v_dim}, 70, 0.5f), cfg, Eps<T>(),
                /*sigmoid_output_gate=*/true);
            return o;
          },
          {{"qkv", {1, d.seq, d.conv_dim()}, 80},
           {"z", {1, d.seq, value_dim}, 81},
           {"a", {1, d.seq, d.gdn_heads}, 82},
           {"b", {1, d.seq, d.gdn_heads}, 83},
           {"state", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 84}});
    }
  }
}

// The whole Gated DeltaNet layer of qwen3_5_graph.h with the test models'
// weights. On ML Drift the four input projections run as one zero-padded
// [qkv; z; a; b] FullyConnected whose z / a / b channel ranges feed the conv,
// recurrence and gated-norm kernels; on XNNPACK they are separate. The tiny
// hybrid model's 2-row in_proj_a / in_proj_b cannot be concatenated (4-channel
// multiples), so it keeps separate projections on ML Drift too.
TEST(Qwen3_5OpParity, GatedDeltaNetLayer) {
  for (const TestModel& model :
       {TinyHybridModel(), TinyGroupedHybridModel(),
        Tiny27BRegimeHybridModel(), RealSizeHybridModel()}) {
    const Config& c = model.config;
    for (const int seq : {1, 7}) {
      const std::vector<Input> inputs = {
          {"x", {1, seq, c.hidden_size}, 160},
          {"conv_state",
           {1, c.linear_conv_kernel_dim - 1, c.LinearConvDim()},
           161},
          {"recurrent_state",
           {1, c.linear_num_value_heads, c.linear_key_head_dim,
            c.linear_value_head_dim},
           162,
           0.5f}};
      constexpr const char* kOutputs[] = {"output", "conv_state_out",
                                          "recurrent_state_out"};
      for (int output = 0; output < 3; ++output) {
        // conv_state_out does not depend on the recurrent state, and runners
        // reject placeholders that are not in the graph.
        std::vector<Input> stage_inputs = inputs;
        if (output == 1) {
          stage_inputs.pop_back();
        }
        ExpectParity(
            absl::StrCat(model.name, " seq=", seq, ": GatedDeltaNet ",
                         kOutputs[output]),
            [&model, output](auto& in) {
              using T = T_OF(in);
              LazyTensorMapping weights(
                  ToGraphConvention(CreateWeights(model)));
              const T recurrent_state =
                  in.size() > 2 ? in[2] : T(TensorHandle::Invalid());
              auto gdn = GatedDeltaNet(in[0], in[1], recurrent_state,
                                       model.config, weights,
                                       /*layer_idx=*/0, Eps<T>());
              ABSL_CHECK_OK(gdn.status());
              return output == 0
                         ? gdn->output
                         : (output == 1 ? gdn->conv_state
                                        : gdn->recurrent_state);
            },
            stage_inputs);
      }
    }
  }
}

// Exercises mixed-quantization GGUF Gated DeltaNet input projections (as in
// `Qwen3.5-27B-Q4_0.gguf`, where `in_proj_qkv` and `in_proj_z` are blockwise
// Q4_0 `kI4` and `in_proj_a` / `in_proj_b` are per-channel INT8 `kI8`):
// on ML Drift this activates 2-way `[qkv; z]` + `[a; b]` fusion, while on
// XNNPACK `seq = 1` exercises the single-token decode fast path and `seq = 18`
// exercises one `kChunk = 16` WY chunk plus a 2-token sequential tail.
TEST(Qwen3_5OpParity, GatedDeltaNetLayerMixedQuantTwoWayFusion) {
  const TestModel model = Tiny27BRegimeHybridModel();
  const Config& c = model.config;
  auto base_weights = ToGraphConvention(CreateWeights(model));
  for (const std::string& name :
       {weights::LinearAttnInProjQkv(0), weights::LinearAttnInProjZ(0),
        weights::LinearAttnOutProj(0)}) {
    ASSERT_OK_AND_ASSIGN(base_weights[name], weights::QuantizeTensorToQ4_0(
                                                 name, base_weights[name]));
  }
  for (const std::string& name :
       {weights::LinearAttnInProjA(0), weights::LinearAttnInProjB(0)}) {
    ASSERT_OK_AND_ASSIGN(
        base_weights[name],
        weights::QuantizeTensorToInt8Channel(name, base_weights[name]));
  }

  for (const int seq : {1, 18}) {
    const std::vector<Input> inputs = {
        {"x", {1, seq, c.hidden_size}, 170},
        {"conv_state",
         {1, c.linear_conv_kernel_dim - 1, c.LinearConvDim()},
         171},
        {"recurrent_state",
         {1, c.linear_num_value_heads, c.linear_key_head_dim,
          c.linear_value_head_dim},
         172,
         0.5f}};
    constexpr const char* kOutputs[] = {"output", "conv_state_out",
                                        "recurrent_state_out"};
    for (int output = 0; output < 3; ++output) {
      std::vector<Input> stage_inputs = inputs;
      if (output == 1) stage_inputs.pop_back();
      ExpectParity(
          absl::StrCat("tiny_27b_mixed_quant seq=", seq, ": GatedDeltaNet ",
                       kOutputs[output]),
          [&c, &base_weights, output](auto& in) {
            using T = T_OF(in);
            LazyTensorMapping weights(base_weights);
            const T recurrent_state =
                in.size() > 2 ? in[2] : T(TensorHandle::Invalid());
            auto gdn = GatedDeltaNet(in[0], in[1], recurrent_state, c, weights,
                                     /*layer_idx=*/0, Eps<T>());
            ABSL_CHECK_OK(gdn.status());
            return output == 0
                       ? gdn->output
                       : (output == 1 ? gdn->conv_state : gdn->recurrent_state);
          },
          stage_inputs, /*data=*/{}, /*atol=*/0.25f, /*rtol=*/0.1f);
    }
  }
}

// Causal conv1d + SiLU and the Gated DeltaNet recurrence as one op: on ML Drift
// the conv epilogue writes the L2-normalized q / k, v and the gates (no
// convolved `qkv`), on XNNPACK `CausalConv1dSiLU` + `GatedDeltaNetRecurrent`.
// Decode (1 token, the conv window comes from `conv_state_in`), 2 tokens
// (fewer than the conv state rows), the stage length, and a longer prefill.
TEST(Qwen3_5OpParity, FusedGatedDeltaNetConvRecurrent) {
  for (const Dims& base : kAllDims) {
    for (const int seq : {1, 2, base.seq, 37}) {
      Dims d = base;
      d.seq = seq;
      Config cfg;
      cfg.linear_num_key_heads = d.gdn_heads;
      cfg.linear_num_value_heads = d.gdn_heads;
      cfg.linear_key_head_dim = d.gdn_k_dim;
      cfg.linear_value_head_dim = d.gdn_v_dim;
      cfg.linear_conv_kernel_dim = d.gdn_kernel;
      cfg.rms_norm_eps = kEps;
      const int value_dim = d.gdn_heads * d.gdn_v_dim;
      const std::vector<Input> inputs = {
          {"mixed_qkv", {1, seq, d.conv_dim()}, 150},
          {"conv_state", {1, d.gdn_kernel - 1, d.conv_dim()}, 151},
          {"z", {1, seq, value_dim}, 152},
          {"a", {1, seq, d.gdn_heads}, 153},
          {"b", {1, seq, d.gdn_heads}, 154},
          {"state", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 155, 0.5f}};
      constexpr const char* kOutputs[] = {"o", "conv_state_out",
                                          "recurrent_state_out"};
      for (int output = 0; output < 3; ++output) {
        // Inputs an output does not depend on are constants with the same
        // values (runners reject placeholders that are not in the graph):
        // conv_state_out reads only mixed_qkv / conv_state, and
        // recurrent_state_out does not read z.
        std::vector<bool> fed(inputs.size(), output != 1);
        fed[0] = fed[1] = true;
        if (output == 2) fed[2] = false;
        std::vector<Input> stage_inputs;
        for (size_t i = 0; i < inputs.size(); ++i) {
          if (fed[i]) stage_inputs.push_back(inputs[i]);
        }
        ExpectParity(
            Stage(d, absl::StrCat("GatedDeltaNetConvRecurrent seq=", seq, " ",
                                  kOutputs[output])),
            [d, cfg, output, &inputs, &fed](auto& in) {
              using T = T_OF(in);
              std::vector<T> args;
              int next = 0;
              for (size_t i = 0; i < inputs.size(); ++i) {
                args.push_back(fed[i] ? in[next++]
                                      : Const<T>(inputs[i].name,
                                                 inputs[i].shape,
                                                 inputs[i].seed,
                                                 inputs[i].scale));
              }
              auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
                  args[0], args[1],
                  Const<T>("filter", {1, 1, d.gdn_kernel, d.conv_dim()}, 51,
                           1.0f),
                  args[2], args[3], args[4], args[5],
                  Const<T>("a_log", {d.gdn_heads}, 55, 1.0f),
                  Const<T>("dt_bias", {d.gdn_heads}, 54, 1.0f),
                  Const<T>("norm", {d.gdn_v_dim}, 70, 0.5f), cfg, Eps<T>());
              return output == 0 ? o
                                 : (output == 1 ? conv_state_out : state_out);
            },
            stage_inputs);
      }
    }
  }
}

// Single-token decode (`seq = 1`, `head_dim = 128`) with GQA key-to-value head
// broadcast (`k_heads = 4, v_heads = 8`) and both SiLU and sigmoid output
// gates, exercising the single-dispatch `gdn_conv_recurrence_post_norm` kernel
// (`write_qk_conv` deduplication and in-WG conv/recurrence/post-norm fusion).
TEST(Qwen3_5OpParity, FusedGatedDeltaNetConvRecurrentDecodeGqaAndSigmoid) {
  constexpr int kSeq = 1;
  constexpr int kKHeads = 4;
  constexpr int kVHeads = 8;
  constexpr int kHeadDim = 128;
  constexpr int kKernel = 4;
  Config cfg;
  cfg.linear_num_key_heads = kKHeads;
  cfg.linear_num_value_heads = kVHeads;
  cfg.linear_key_head_dim = kHeadDim;
  cfg.linear_value_head_dim = kHeadDim;
  cfg.linear_conv_kernel_dim = kKernel;
  cfg.rms_norm_eps = kEps;
  const int conv_dim = cfg.LinearConvDim();
  const int value_dim = kVHeads * kHeadDim;
  const std::vector<Input> inputs = {
      {"mixed_qkv", {1, kSeq, conv_dim}, 160},
      {"conv_state", {1, kKernel - 1, conv_dim}, 161},
      {"z", {1, kSeq, value_dim}, 162},
      {"a", {1, kSeq, kVHeads}, 163},
      {"b", {1, kSeq, kVHeads}, 164},
      {"state", {1, kVHeads, kHeadDim, kHeadDim}, 165, 0.5f}};
  constexpr const char* kOutputs[] = {"o", "conv_state_out",
                                      "recurrent_state_out"};
  for (bool sigmoid_gate : {false, true}) {
    for (int output = 0; output < 3; ++output) {
      std::vector<bool> fed(inputs.size(), output != 1);
      fed[0] = fed[1] = true;
      if (output == 2) fed[2] = false;
      std::vector<Input> stage_inputs;
      for (size_t i = 0; i < inputs.size(); ++i) {
        if (fed[i]) stage_inputs.push_back(inputs[i]);
      }
      ExpectParity(
          absl::StrCat("GatedDeltaNetConvRecurrentDecodeGqa ",
                       sigmoid_gate ? "sigmoid " : "silu ", kOutputs[output]),
          [cfg, conv_dim, sigmoid_gate, output, &inputs, &fed](auto& in) {
            using T = T_OF(in);
            std::vector<T> args;
            int next = 0;
            for (size_t i = 0; i < inputs.size(); ++i) {
              args.push_back(fed[i]
                                 ? in[next++]
                                 : Const<T>(inputs[i].name, inputs[i].shape,
                                            inputs[i].seed, inputs[i].scale));
            }
            auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
                args[0], args[1],
                Const<T>("filter", {1, 1, kKernel, conv_dim}, 51, 1.0f),
                args[2], args[3], args[4], args[5],
                Const<T>("a_log", {kVHeads}, 55, 1.0f),
                Const<T>("dt_bias", {kVHeads}, 54, 1.0f),
                Const<T>("norm", {kHeadDim}, 70, 0.5f), cfg, Eps<T>(),
                sigmoid_gate);
            return output == 0 ? o : (output == 1 ? conv_state_out : state_out);
          },
          stage_inputs);
    }
  }
}

// A longer prefill through the fused recurrence: several chunks of the
// chunked GPU scan (LRT_GDN_CHUNK), plus a length that is not a multiple of
// the chunk.
TEST(Qwen3_5OpParity, FusedGatedDeltaNetRecurrentLongPrefill) {
  for (const int seq : {64, 66}) {
    Dims d = kReal;
    d.name = seq == 64 ? "real_size_seq64" : "real_size_seq66";
    d.seq = seq;
    ExpectFusedGatedDeltaNetParity(d);
  }
}

// Key heads of 3 and 6 slices: the shared-memory reduction of the generic
// recurrence kernel over a number of key slices that is not a power of two.
TEST(Qwen3_5OpParity, FusedGatedDeltaNetRecurrentOddKeySlices) {
  for (const int k_dim : {12, 24}) {
    Dims d = kTiny;
    d.name = k_dim == 12 ? "tiny_k_dim12" : "tiny_k_dim24";
    d.gdn_k_dim = k_dim;
    ExpectFusedGatedDeltaNetParity(d);
  }
}

// --- Chunked Gated DeltaNet recurrence --------------------------------------
//
// Long prefills run the recurrence in chunks (`gdn_chunk_prep` +
// `gdn_chunk_scan`) instead of token by token (`gdn_recurrence`). Both GPU
// paths (forced with `LRT_GDN_CHUNKED`) are checked, outputs and final state,
// against a double-precision host reference of the whole fused op and against
// each other, at the real head sizes.

constexpr int kGdnHeadDim = 128;

struct GdnCase {
  int seq;
  int k_heads;
  int v_heads;
  bool nonzero_state;
  // Centers of `a_log` and `dt_bias` (each +-0.25 per head): with `a` in
  // [-1, 1], decay = exp(-exp(a_log) * softplus(a + dt_bias)).
  float a_log;
  float dt_bias;
};

// Strong decay: decay in ~[1e-6, 0.13]; weak decay: ~[0.9995, 0.99997].
constexpr float kStrongALog = 1.5f;
constexpr float kStrongDtBias = 1.0f;
constexpr float kWeakALog = -5.0f;
constexpr float kWeakDtBias = -4.0f;

struct GdnData {
  std::vector<float> qkv;  // [1, seq, 2 * k_heads * Dk + v_heads * Dv]
  std::vector<float> z;    // [1, seq, v_heads * Dv]
  std::vector<float> a;    // [1, seq, v_heads]
  std::vector<float> b;    // [1, seq, v_heads]
  std::vector<float> state;  // [1, v_heads, Dk, Dv]
  std::vector<float> a_log;
  std::vector<float> dt_bias;
  std::vector<float> norm;
};

GdnData MakeGdnData(const GdnCase& c) {
  const int key_dim = c.k_heads * kGdnHeadDim;
  const int value_dim = c.v_heads * kGdnHeadDim;
  const int state_size = c.v_heads * kGdnHeadDim * kGdnHeadDim;
  GdnData data;
  data.qkv = Random(c.seq * (2 * key_dim + value_dim), 201, 2.0f);
  data.z = Random(c.seq * value_dim, 202, 2.0f);
  data.a = Random(c.seq * c.v_heads, 203, 2.0f);
  data.b = Random(c.seq * c.v_heads, 204, 4.0f);
  data.state = c.nonzero_state ? Random(state_size, 205, 1.0f)
                               : std::vector<float>(state_size, 0.0f);
  data.a_log = Random(c.v_heads, 206, 0.5f);
  for (float& v : data.a_log) v += c.a_log;
  data.dt_bias = Random(c.v_heads, 207, 0.5f);
  for (float& v : data.dt_bias) v += c.dt_bias;
  data.norm = Random(kGdnHeadDim, 208, 0.5f);
  for (float& v : data.norm) v += 1.0f;
  return data;
}

// `GatedDeltaNetRecurrent` on the host in double precision: L2-normalized q
// (scaled by 1/sqrt(Dk)) and k, the per-token delta rule, then
// RMSNorm(o) * SiLU(z). Returns {o, final state}.
std::pair<std::vector<float>, std::vector<float>> ReferenceGatedDeltaNet(
    const GdnCase& c, const GdnData& data) {
  const int dk = kGdnHeadDim;
  const int dv = kGdnHeadDim;
  const int key_dim = c.k_heads * dk;
  const int value_dim = c.v_heads * dv;
  const int conv_dim = 2 * key_dim + value_dim;
  const int gqa = c.v_heads / c.k_heads;
  std::vector<double> state(data.state.begin(), data.state.end());
  std::vector<float> out(static_cast<size_t>(c.seq) * value_dim);
  std::vector<double> q(dk), k(dk), delta(dv), o(dv);
  for (int t = 0; t < c.seq; ++t) {
    const float* row = &data.qkv[static_cast<size_t>(t) * conv_dim];
    for (int h = 0; h < c.v_heads; ++h) {
      const int h_k = h / gqa;
      double q_sq = 0.0;
      double k_sq = 0.0;
      for (int i = 0; i < dk; ++i) {
        q[i] = row[h_k * dk + i];
        k[i] = row[key_dim + h_k * dk + i];
        q_sq += q[i] * q[i];
        k_sq += k[i] * k[i];
      }
      const double q_scale = 1.0 / std::sqrt(q_sq + 1e-6) / std::sqrt(dk * 1.0);
      const double k_scale = 1.0 / std::sqrt(k_sq + 1e-6);
      for (int i = 0; i < dk; ++i) {
        q[i] *= q_scale;
        k[i] *= k_scale;
      }
      const double x = data.a[t * c.v_heads + h] + data.dt_bias[h];
      const double softplus = x > 20.0 ? x : std::log1p(std::exp(x));
      const double decay = std::exp(-std::exp(data.a_log[h]) * softplus);
      const double beta = 1.0 / (1.0 + std::exp(-data.b[t * c.v_heads + h]));
      double* s = &state[static_cast<size_t>(h) * dk * dv];
      for (int e = 0; e < dk * dv; ++e) s[e] *= decay;
      for (int j = 0; j < dv; ++j) {
        double kv = 0.0;
        for (int i = 0; i < dk; ++i) kv += k[i] * s[i * dv + j];
        delta[j] = beta * (row[2 * key_dim + h * dv + j] - kv);
      }
      for (int i = 0; i < dk; ++i) {
        for (int j = 0; j < dv; ++j) s[i * dv + j] += k[i] * delta[j];
      }
      double o_sq = 0.0;
      for (int j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int i = 0; i < dk; ++i) acc += q[i] * s[i * dv + j];
        o[j] = acc;
        o_sq += acc * acc;
      }
      const double inv_rms = 1.0 / std::sqrt(o_sq / dv + kEps);
      for (int j = 0; j < dv; ++j) {
        const size_t idx = static_cast<size_t>(t) * value_dim + h * dv + j;
        const double zv = data.z[idx];
        out[idx] = o[j] * inv_rms * data.norm[j] * (zv / (1.0 + std::exp(-zv)));
      }
    }
  }
  return {out, std::vector<float>(state.begin(), state.end())};
}

// Sets an environment variable for the lifetime of the object and restores any
// previous value on destruction.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = getenv(name)) {
      prev_ = old;
    }
    setenv(name, value, /*overwrite=*/1);
  }
  ~ScopedEnv() {
    if (prev_.has_value()) {
      setenv(name_, prev_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char* name_;
  std::optional<std::string> prev_;
};

// Runs `GatedDeltaNetRecurrent` on ML Drift (FP32) with the chunked
// recurrence forced on or off. Returns {o, state_out}.
absl::StatusOr<std::vector<std::vector<float>>> RunGatedDeltaNetOnMlDrift(
    const GdnCase& c, const GdnData& data, bool chunked) {
  using T = Tensor<MlDriftBackend::Tag>;
  Config cfg;
  cfg.linear_num_key_heads = c.k_heads;
  cfg.linear_num_value_heads = c.v_heads;
  cfg.linear_key_head_dim = kGdnHeadDim;
  cfg.linear_value_head_dim = kGdnHeadDim;
  cfg.rms_norm_eps = kEps;
  const int key_dim = c.k_heads * kGdnHeadDim;
  const int value_dim = c.v_heads * kGdnHeadDim;
  const auto placeholder = [](const char* name, Shape shape) {
    return T({.name = name, .type = Type::kFP32, .shape = std::move(shape)});
  };
  const auto constant = [](const char* name, const std::vector<float>& v) {
    return T({.name = name,
              .type = Type::kFP32,
              .shape = {static_cast<int>(v.size())},
              .buffer = v});
  };
  T qkv = placeholder("qkv", {1, c.seq, 2 * key_dim + value_dim});
  T z = placeholder("z", {1, c.seq, value_dim});
  T a = placeholder("a", {1, c.seq, c.v_heads});
  T b = placeholder("b", {1, c.seq, c.v_heads});
  T state =
      placeholder("state", {1, c.v_heads, kGdnHeadDim, kGdnHeadDim});
  auto [o, state_out] = GatedDeltaNetRecurrent(
      qkv, z, a, b, state, constant("a_log", data.a_log),
      constant("dt_bias", data.dt_bias), constant("norm", data.norm), cfg,
      Eps<T>());
  o.SetName("o");
  state_out.SetName("state_out");
  ScopedEnv env("LRT_GDN_CHUNKED", chunked ? "1" : "0");
  return MlDriftBackend::RunAll({{qkv, data.qkv},
                                 {z, data.z},
                                 {a, data.a},
                                 {b, data.b},
                                 {state, data.state}},
                                {o, state_out});
}

// Expects |actual - expected| <= atol + rtol * |expected| and logs the max
// absolute and relative (to max |expected|) differences.
void ExpectGdnClose(absl::string_view what, const std::vector<float>& actual,
                    const std::vector<float>& expected, float atol,
                    float rtol) {
  ASSERT_EQ(actual.size(), expected.size()) << what;
  float max_abs_diff = 0.0f;
  float max_expected = 0.0f;
  float worst_ratio = 0.0f;
  size_t worst = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const float diff = std::abs(actual[i] - expected[i]);
    const float ratio = std::isnan(diff)
                            ? std::numeric_limits<float>::infinity()
                            : diff / (atol + rtol * std::abs(expected[i]));
    max_abs_diff = std::max(max_abs_diff, diff);
    max_expected = std::max(max_expected, std::abs(expected[i]));
    if (ratio > worst_ratio || i == 0) {
      worst_ratio = ratio;
      worst = i;
    }
  }
  ABSL_LOG(INFO) << "[gdn] " << what << ": max_abs_diff=" << max_abs_diff
                 << " (relative to max |expected| " << max_expected << ": "
                 << max_abs_diff / std::max(max_expected, 1e-30f)
                 << "), worst ratio " << worst_ratio << " at " << worst;
  EXPECT_LE(worst_ratio, 1.0f)
      << what << ": index " << worst << ": actual=" << actual[worst]
      << " expected=" << expected[worst];
}

class GatedDeltaNetChunkedParityTest
    : public ::testing::TestWithParam<GdnCase> {};

TEST_P(GatedDeltaNetChunkedParityTest, ChunkedMatchesSequentialAndReference) {
  const GdnCase& c = GetParam();
  const GdnData data = MakeGdnData(c);
  const auto [ref_o, ref_state] = ReferenceGatedDeltaNet(c, data);
  ASSERT_OK_AND_ASSIGN(const std::vector<std::vector<float>> chunked,
                       RunGatedDeltaNetOnMlDrift(c, data, /*chunked=*/true));
  ASSERT_OK_AND_ASSIGN(const std::vector<std::vector<float>> sequential,
                       RunGatedDeltaNetOnMlDrift(c, data, /*chunked=*/false));
  // `o` is RMS-normalized per head (|o| ~ 1); the state is O(|v|).
  ExpectGdnClose("chunked o vs reference", chunked[0], ref_o, 2e-4f, 2e-4f);
  ExpectGdnClose("chunked state vs reference", chunked[1], ref_state, 1e-4f,
                 1e-4f);
  ExpectGdnClose("sequential o vs reference", sequential[0], ref_o, 2e-4f,
                 2e-4f);
  ExpectGdnClose("sequential state vs reference", sequential[1], ref_state,
                 1e-4f, 1e-4f);
  ExpectGdnClose("chunked o vs sequential", chunked[0], sequential[0], 2e-4f,
                 2e-4f);
  ExpectGdnClose("chunked state vs sequential", chunked[1], sequential[1],
                 1e-4f, 1e-4f);
}

// Exercises `GatedDeltaNetConvRecurrent` (`v_src_offset_slices = 0`, separate
// `v_conv` tensor) on the chunked recurrence path (`seq = 160 >= 128`) against
// XNNPACK and the sequential ML Drift recurrence.
TEST(Qwen3_5OpParity, FusedGatedDeltaNetConvRecurrentChunked) {
  Dims d = kReal;
  d.name = "real_size_conv_recurrent_seq160";
  d.seq = 160;
  Config cfg;
  cfg.linear_num_key_heads = d.gdn_heads;
  cfg.linear_num_value_heads = d.gdn_heads;
  cfg.linear_key_head_dim = d.gdn_k_dim;
  cfg.linear_value_head_dim = d.gdn_v_dim;
  cfg.linear_conv_kernel_dim = d.gdn_kernel;
  cfg.rms_norm_eps = kEps;
  const int value_dim = d.gdn_heads * d.gdn_v_dim;
  const std::vector<Input> inputs = {
      {"mixed_qkv", {1, d.seq, d.conv_dim()}, 170},
      {"conv_state", {1, d.gdn_kernel - 1, d.conv_dim()}, 171},
      {"z", {1, d.seq, value_dim}, 172},
      {"a", {1, d.seq, d.gdn_heads}, 173},
      {"b", {1, d.seq, d.gdn_heads}, 174},
      {"state", {1, d.gdn_heads, d.gdn_k_dim, d.gdn_v_dim}, 175, 0.5f}};
  ScopedEnv env("LRT_GDN_CHUNKED", "1");
  ExpectParity(
      Stage(d, "GatedDeltaNetConvRecurrent chunked o"),
      [d, cfg](auto& in) {
        using T = T_OF(in);
        auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
            in[0], in[1],
            Const<T>("filter", {1, 1, d.gdn_kernel, d.conv_dim()}, 51, 1.0f),
            in[2], in[3], in[4], in[5],
            Const<T>("a_log", {d.gdn_heads}, 55, 1.0f),
            Const<T>("dt_bias", {d.gdn_heads}, 54, 1.0f),
            Const<T>("norm", {d.gdn_v_dim}, 70, 0.5f), cfg, Eps<T>());
        return o;
      },
      inputs);
}

std::vector<GdnCase> GdnChunkedCases() {
  std::vector<GdnCase> cases;
  for (const int seq : {64, 256, 1000, 1024}) {
    for (const bool nonzero_state : {false, true}) {
      for (const bool strong : {true, false}) {
        cases.push_back({seq, 16, 16, nonzero_state,
                         strong ? kStrongALog : kWeakALog,
                         strong ? kStrongDtBias : kWeakDtBias});
      }
    }
  }
  // Grouped heads (two value heads per key head), a partial last chunk.
  cases.push_back({300, 8, 16, true, kWeakALog, kWeakDtBias});
  // Qwen3.5-27B Gated DeltaNet head geometry (16 key heads, 48 value heads =
  // 3 value heads per key head), exact-chunk and partial-last-chunk.
  cases.push_back({64, 16, 48, false, kStrongALog, kStrongDtBias});
  cases.push_back({200, 16, 48, true, kWeakALog, kWeakDtBias});
  return cases;
}

INSTANTIATE_TEST_SUITE_P(
    RealSize, GatedDeltaNetChunkedParityTest,
    ::testing::ValuesIn(GdnChunkedCases()),
    [](const ::testing::TestParamInfo<GdnCase>& info) {
      const GdnCase& c = info.param;
      return absl::StrCat("seq", c.seq, "_kh", c.k_heads, "_vh", c.v_heads,
                          c.nonzero_state ? "_state" : "_zerostate",
                          c.a_log > 0.0f ? "_strongdecay" : "_weakdecay");
    });

TEST(Qwen3_5OpParity, FusedSplitQGateAndDualQkNormAndSwiGlu) {
  for (const Dims& d : kAllDims) {
    ExpectParity(
        Stage(d, "SplitQGate q"),
        [d](auto& in) {
          auto [q, gate] = SplitQGate(in[0], 1, d.seq, d.heads, d.head_dim);
          return q;
        },
        {{"q_raw", {1, d.seq, d.q_dim()}, 90}});
    ExpectParity(
        Stage(d, "SplitQGate gate"),
        [d](auto& in) {
          auto [q, gate] = SplitQGate(in[0], 1, d.seq, d.heads, d.head_dim);
          return gate;
        },
        {{"q_raw", {1, d.seq, d.q_dim()}, 90}});
    ExpectParity(
        Stage(d, "DualQkNorm q+k"),
        [d](auto& in) {
          using T = T_OF(in);
          auto [qo, ko] = DualQkNorm(
              in[0], in[1], Const<T>("qn", {d.head_dim}, 91, 0.5f),
              Const<T>("kn", {d.head_dim}, 92, 0.5f), Eps<T>(), kEps);
          return Concatenation({qo, ko}, /*axis=*/1);
        },
        {{"q", {1, d.heads, d.seq, d.head_dim}, 93},
         {"k", {1, d.kv_heads, d.seq, d.head_dim}, 94}});
    ExpectParity(
        Stage(d, "SwiGluMlpGateUp"),
        [d](auto& in) {
          using T = T_OF(in);
          return SwiGluMlpGateUp(
              in[0], Const<T>("wg", {d.inter, d.hidden}, 95, FcScale(d.hidden)),
              Const<T>("wu", {d.inter, d.hidden}, 96, FcScale(d.hidden)));
        },
        {{"x", {1, d.seq, d.hidden}, 97}});
  }
}

TEST(Qwen3_5OpParity, FusedGqaQkvPrepAndSdpaGate) {
  for (const Dims& d : kAllDims) {
    const int kv_dim = d.kv_heads * d.head_dim;
    const std::vector<Input> prep_inputs = {
        {"q_raw", {1, d.seq, d.q_dim()}, 101},
        {"k_raw", {1, d.seq, kv_dim}, 102},
        {"v_raw", {1, d.seq, kv_dim}, 103},
        {"cos", {1, 1, d.seq, d.rotary}, 0},
        {"sin", {1, 1, d.seq, d.rotary}, 0}};
    const auto prep_data =
        WithTables(prep_inputs, {{"cos", RopeTable(d, d.rotary, true)},
                                 {"sin", RopeTable(d, d.rotary, false)}});
    ExpectParity(
        Stage(d, "GqaQkvPrep q+k+v+gate"),
        [d](auto& in) {
          using T = T_OF(in);
          auto res = GqaQkvPrep(
              in[0], in[1], in[2], Const<T>("qn", {d.head_dim}, 104, 0.5f),
              Const<T>("kn", {d.head_dim}, 105, 0.5f), in[3], in[4], Eps<T>(),
              1, d.seq, d.heads, d.kv_heads, d.head_dim, d.rotary,
              /*gated_q_proj=*/true, kEps);
          auto g4d = Reshape(res.gate, {1, d.heads, d.seq, d.head_dim});
          return Concatenation({res.q, g4d, res.k, res.v}, /*axis=*/1);
        },
        prep_inputs, prep_data);

    // 2-way fused Q+K (`q_raw == k_raw`) + separate `v_raw` (as in `Q4_K_M`,
    // where `q_proj` and `k_proj` are `Q4_K` and `v_proj` is `Q6_K`).
    const std::vector<Input> prep_qk_inputs = {
        {"qk_raw", {1, d.seq, d.q_dim() + kv_dim}, 121},
        {"v_raw", {1, d.seq, kv_dim}, 122},
        {"cos", {1, 1, d.seq, d.rotary}, 0},
        {"sin", {1, 1, d.seq, d.rotary}, 0}};
    const auto prep_qk_data =
        WithTables(prep_qk_inputs, {{"cos", RopeTable(d, d.rotary, true)},
                                    {"sin", RopeTable(d, d.rotary, false)}});
    ExpectParity(
        Stage(d, "GqaQkvPrep 2-way fused qk + separate v"),
        [d](auto& in) {
          using T = T_OF(in);
          auto res = GqaQkvPrep(
              in[0], in[0], in[1], Const<T>("qn", {d.head_dim}, 123, 0.5f),
              Const<T>("kn", {d.head_dim}, 124, 0.5f), in[2], in[3], Eps<T>(),
              1, d.seq, d.heads, d.kv_heads, d.head_dim, d.rotary,
              /*gated_q_proj=*/true, kEps);
          auto g4d = Reshape(res.gate, {1, d.heads, d.seq, d.head_dim});
          return Concatenation({res.q, g4d, res.k, res.v}, /*axis=*/1);
        },
        prep_qk_inputs, prep_qk_data);

    // GqaSdpaGate prefill (no cache)
    const std::vector<Input> sdpa_inputs = {
        {"q", {1, d.heads, d.seq, d.head_dim}, 106},
        {"k", {1, d.kv_heads, d.seq, d.head_dim}, 107},
        {"v", {1, d.kv_heads, d.seq, d.head_dim}, 108},
        {"mask", {1, 1, d.seq, d.seq}, 0},
        {"gate", {1, d.seq, d.heads * d.head_dim}, 109}};
    ExpectParity(
        Stage(d, "GqaSdpaGate prefill"),
        [d](auto& in) {
          using T = T_OF(in);
          return GqaSdpaGate(
              in[0], in[1], in[2], T(TensorHandle::Invalid()),
              T(TensorHandle::Invalid()), in[3], in[4], 1, d.seq, d.heads,
              d.kv_heads, d.head_dim,
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        sdpa_inputs,
        WithTables(sdpa_inputs, {{"mask", CausalMask(d.seq, d.seq)}}));

    // GqaSdpaGate decode over large cache (exercises Split-KV path on kReal).
    const int cache_len = 160;
    const int kv_len = cache_len + 1;
    std::vector<float> decode_mask(kv_len, -1e9f);
    for (int j = 0; j < 40; ++j) decode_mask[j] = 0.0f;
    decode_mask[cache_len] = 0.0f;
    const std::vector<Input> decode_inputs = {
        {"q", {1, d.heads, 1, d.head_dim}, 110},
        {"k", {1, d.kv_heads, 1, d.head_dim}, 111},
        {"v", {1, d.kv_heads, 1, d.head_dim}, 112},
        {"k_cache", {1, d.kv_heads, cache_len, d.head_dim}, 113},
        {"v_cache", {1, d.kv_heads, cache_len, d.head_dim}, 114},
        {"mask", {1, 1, 1, kv_len}, 0},
        {"gate", {1, 1, d.heads * d.head_dim}, 115}};
    ExpectParity(
        Stage(d, "GqaSdpaGate decode split-KV"),
        [d](auto& in) {
          return GqaSdpaGate(
              in[0], in[1], in[2], in[3], in[4], in[5], in[6], 1, 1, d.heads,
              d.kv_heads, d.head_dim,
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        decode_inputs, WithTables(decode_inputs, {{"mask", decode_mask}}));

    // Decode over a short cache (`kv_len = 41`, 2 key blocks): a single KV
    // split that applies the gate in the decode kernel (no reduce pass).
    const int short_cache_len = 40;
    const int short_kv_len = short_cache_len + 1;
    std::vector<float> short_decode_mask(short_kv_len, -1e9f);
    for (int j = 0; j < 25; ++j) short_decode_mask[j] = 0.0f;
    short_decode_mask[short_cache_len] = 0.0f;
    const std::vector<Input> short_decode_inputs = {
        {"q", {1, d.heads, 1, d.head_dim}, 140},
        {"k", {1, d.kv_heads, 1, d.head_dim}, 141},
        {"v", {1, d.kv_heads, 1, d.head_dim}, 142},
        {"k_cache", {1, d.kv_heads, short_cache_len, d.head_dim}, 143},
        {"v_cache", {1, d.kv_heads, short_cache_len, d.head_dim}, 144},
        {"mask", {1, 1, 1, short_kv_len}, 0},
        {"gate", {1, 1, d.heads * d.head_dim}, 145}};
    ExpectParity(
        Stage(d, "GqaSdpaGate decode single split"),
        [d](auto& in) {
          return GqaSdpaGate(
              in[0], in[1], in[2], in[3], in[4], in[5], in[6], 1, 1, d.heads,
              d.kv_heads, d.head_dim,
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        short_decode_inputs,
        WithTables(short_decode_inputs, {{"mask", short_decode_mask}}));

    // Short multi-token steps over a large cache (speculative verify; take the
    // Split-KV path on kReal unless `LRT_SDPA_SPLIT_KV=generic`): query row `t`
    // sees 40 cache slots and the new tokens `0 .. t`. 5 rows leave a partial
    // last mask block; 8 is the largest step the split-KV kernels take.
    for (const int verify_len : {4, 5, 8}) {
      for (const bool generic : {false, true}) {
        ScopedEnv env("LRT_SDPA_SPLIT_KV", generic ? "generic" : "");
        const int verify_kv_len = cache_len + verify_len;
        std::vector<float> verify_mask(verify_len * verify_kv_len, -1e9f);
        for (int t = 0; t < verify_len; ++t) {
          for (int j = 0; j < 40; ++j)
            verify_mask[t * verify_kv_len + j] = 0.0f;
          for (int j = 0; j <= t; ++j) {
            verify_mask[t * verify_kv_len + cache_len + j] = 0.0f;
          }
        }
        const std::vector<Input> verify_inputs = {
            {"q", {1, d.heads, verify_len, d.head_dim}, 130},
            {"k", {1, d.kv_heads, verify_len, d.head_dim}, 131},
            {"v", {1, d.kv_heads, verify_len, d.head_dim}, 132},
            {"k_cache", {1, d.kv_heads, cache_len, d.head_dim}, 133},
            {"v_cache", {1, d.kv_heads, cache_len, d.head_dim}, 134},
            {"mask", {1, 1, verify_len, verify_kv_len}, 0},
            {"gate", {1, verify_len, d.heads * d.head_dim}, 135}};
        ExpectParity(
            Stage(d, absl::StrCat("GqaSdpaGate verify split-KV len=",
                                  verify_len, generic ? " generic" : "")),
            [d, verify_len](auto& in) {
              return GqaSdpaGate(
                  in[0], in[1], in[2], in[3], in[4], in[5], in[6], 1,
                  verify_len, d.heads, d.kv_heads, d.head_dim,
                  1.0f / std::sqrt(static_cast<float>(d.head_dim)));
            },
            verify_inputs, WithTables(verify_inputs, {{"mask", verify_mask}}));
      }
    }

    // GqaSdpaGate prefill chunks of several query/key tiles, without and with
    // a partly filled KV cache (19 tokens: partial last query and key tiles;
    // 21 of 40 cache slots filled: partial last cache tile).
    const int chunk = 19;
    const std::vector<Input> chunk_inputs = {
        {"q", {1, d.heads, chunk, d.head_dim}, 116},
        {"k", {1, d.kv_heads, chunk, d.head_dim}, 117},
        {"v", {1, d.kv_heads, chunk, d.head_dim}, 118},
        {"mask", {1, 1, chunk, chunk}, 0},
        {"gate", {1, chunk, d.heads * d.head_dim}, 119}};
    ExpectParity(
        Stage(d, "GqaSdpaGate prefill multi-tile"),
        [d, chunk](auto& in) {
          using T = T_OF(in);
          return GqaSdpaGate(
              in[0], in[1], in[2], T(TensorHandle::Invalid()),
              T(TensorHandle::Invalid()), in[3], in[4], 1, chunk, d.heads,
              d.kv_heads, d.head_dim,
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        chunk_inputs,
        WithTables(chunk_inputs, {{"mask", CausalMask(chunk, chunk)}}));

    // Long prefill without a cache (the GEMM-style kernels; 261 % 4 != 0
    // exercises the padded last key slice).
    const int long_chunk = 261;
    const std::vector<Input> long_inputs = {
        {"q", {1, d.heads, long_chunk, d.head_dim}, 126},
        {"k", {1, d.kv_heads, long_chunk, d.head_dim}, 127},
        {"v", {1, d.kv_heads, long_chunk, d.head_dim}, 128},
        {"mask", {1, 1, long_chunk, long_chunk}, 0},
        {"gate", {1, long_chunk, d.heads * d.head_dim}, 129}};
    ExpectParity(
        Stage(d, "GqaSdpaGate long prefill"),
        [d, long_chunk](auto& in) {
          using T = T_OF(in);
          return GqaSdpaGate(
              in[0], in[1], in[2], T(TensorHandle::Invalid()),
              T(TensorHandle::Invalid()), in[3], in[4], 1, long_chunk, d.heads,
              d.kv_heads, d.head_dim,
              1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        long_inputs,
        WithTables(long_inputs,
                   {{"mask", CausalMask(long_chunk, long_chunk)}}));

    const int chunk_cache_len = 40;
    const int start_pos = 21;
    const std::vector<Input> cached_chunk_inputs = {
        {"q", {1, d.heads, chunk, d.head_dim}, 120},
        {"k", {1, d.kv_heads, chunk, d.head_dim}, 121},
        {"v", {1, d.kv_heads, chunk, d.head_dim}, 122},
        {"k_cache", {1, d.kv_heads, chunk_cache_len, d.head_dim}, 123},
        {"v_cache", {1, d.kv_heads, chunk_cache_len, d.head_dim}, 124},
        {"mask", {1, 1, chunk, chunk_cache_len + chunk}, 0},
        {"gate", {1, chunk, d.heads * d.head_dim}, 125}};
    ExpectParity(
        Stage(d, "GqaSdpaGate prefill chunk over partly filled cache"),
        [d, chunk](auto& in) {
          return GqaSdpaGate(in[0], in[1], in[2], in[3], in[4], in[5], in[6], 1,
                             chunk, d.heads, d.kv_heads, d.head_dim,
                             1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        cached_chunk_inputs,
        WithTables(cached_chunk_inputs,
                   {{"mask", common::CausalRingBufferMask(start_pos, chunk,
                                                          chunk_cache_len)}}));

    // 64-token prefill chunk over a 64-slot cache (40 filled): the length that
    // takes the cached GEMM prefill on Apple M5.
    const int gemm_chunk = 64;
    const int gemm_cache_len = 64;
    const int gemm_start_pos = 40;
    const std::vector<Input> gemm_chunk_inputs = {
        {"q", {1, d.heads, gemm_chunk, d.head_dim}, 150},
        {"k", {1, d.kv_heads, gemm_chunk, d.head_dim}, 151},
        {"v", {1, d.kv_heads, gemm_chunk, d.head_dim}, 152},
        {"k_cache", {1, d.kv_heads, gemm_cache_len, d.head_dim}, 153},
        {"v_cache", {1, d.kv_heads, gemm_cache_len, d.head_dim}, 154},
        {"mask", {1, 1, gemm_chunk, gemm_cache_len + gemm_chunk}, 0},
        {"gate", {1, gemm_chunk, d.heads * d.head_dim}, 155}};
    ExpectParity(
        Stage(d, "GqaSdpaGate 64-token prefill chunk over cache"),
        [d, gemm_chunk](auto& in) {
          return GqaSdpaGate(in[0], in[1], in[2], in[3], in[4], in[5], in[6], 1,
                             gemm_chunk, d.heads, d.kv_heads, d.head_dim,
                             1.0f / std::sqrt(static_cast<float>(d.head_dim)));
        },
        gemm_chunk_inputs,
        WithTables(gemm_chunk_inputs,
                   {{"mask", common::CausalRingBufferMask(gemm_start_pos,
                                                          gemm_chunk,
                                                          gemm_cache_len)}}));
  }
}

// Small-batch W=2..8 GatedDeltaNetConvRecurrentWithPackedSnapshots parity on
// all 5 outputs (output, final conv/recurrent states, and packed intermediate
// conv/recurrent snapshots) across both fused single-dispatch and fallback
// (`LRT_GDN_FUSE_VERIFY=0`) paths, with GQA value/key ratio 2 and both SiLU
// and sigmoid output gates.
TEST(Qwen3_5OpParity, FusedGatedDeltaNetConvRecurrentWithPackedSnapshots) {
  for (const bool disable_fused : {false, true}) {
    std::optional<ScopedEnv> env;
    if (disable_fused) {
      env.emplace("LRT_GDN_FUSE_VERIFY", "0");
    }
    for (const bool sigmoid_gate : {false, true}) {
      for (const int seq : {2, 5}) {
        constexpr int kKeyHeads = 4;
        constexpr int kValHeads = 8;
        constexpr int kHeadDim = 128;
        constexpr int kKernel = 4;
        Config cfg;
        cfg.linear_num_key_heads = kKeyHeads;
        cfg.linear_num_value_heads = kValHeads;
        cfg.linear_key_head_dim = kHeadDim;
        cfg.linear_value_head_dim = kHeadDim;
        cfg.linear_conv_kernel_dim = kKernel;
        cfg.rms_norm_eps = kEps;
        const int conv_dim = cfg.LinearConvDim();
        const int value_dim = cfg.LinearValueDim();
        const std::vector<Input> all_inputs = {
            {"mixed_qkv", {1, seq, conv_dim}, 141, 0.5f},
            {"conv_state", {1, kKernel - 1, conv_dim}, 142, 0.5f},
            {"z", {1, seq, value_dim}, 143, 0.5f},
            {"a", {1, seq, kValHeads}, 144, 0.5f},
            {"b", {1, seq, kValHeads}, 145, 0.5f},
            {"state", {1, kValHeads, kHeadDim, kHeadDim}, 146, 0.25f}};
        constexpr const char* kOutNames[5] = {
            "output", "conv_state_out", "recurrent_state_out",
            "conv_snapshots_packed", "recurrent_snapshots_packed"};
        for (int output = 0; output < 5; ++output) {
          // Omit placeholders that the selected output does not depend on
          // (XNNPACK rejects unused placeholders): conv outputs read only
          // mixed_qkv/conv_state, and recurrent state outputs do not read z.
          const bool conv_only = (output == 1 || output == 3);
          std::vector<bool> fed(all_inputs.size(), !conv_only);
          fed[0] = fed[1] = true;
          if (output == 2 || output == 4) fed[2] = false;
          std::vector<Input> stage_inputs;
          for (size_t i = 0; i < all_inputs.size(); ++i) {
            if (fed[i]) stage_inputs.push_back(all_inputs[i]);
          }
          ExpectParity(
              absl::StrCat("gdn_verify_snapshots seq=", seq,
                           sigmoid_gate ? " sigmoid" : " silu",
                           disable_fused ? " fallback" : " fused", " ",
                           kOutNames[output]),
              [cfg, conv_dim, sigmoid_gate, output, &all_inputs,
               &fed](auto& in) {
                using T = T_OF(in);
                std::vector<T> args;
                int next = 0;
                for (size_t i = 0; i < all_inputs.size(); ++i) {
                  args.push_back(
                      fed[i]
                          ? in[next++]
                          : Const<T>(all_inputs[i].name, all_inputs[i].shape,
                                     all_inputs[i].seed, all_inputs[i].scale));
                }
                auto res = GatedDeltaNetConvRecurrentWithPackedSnapshots(
                    args[0], args[1],
                    Const<T>("conv1d", {1, 1, kKernel, conv_dim}, 53, 0.5f),
                    args[2], args[3], args[4], args[5],
                    Const<T>("a_log", {kValHeads}, 55, 1.0f),
                    Const<T>("dt_bias", {kValHeads}, 54, 1.0f),
                    Const<T>("norm", {kHeadDim}, 70, 0.5f), cfg, Eps<T>(),
                    sigmoid_gate);
                switch (output) {
                  case 0:
                    return res.output;
                  case 1:
                    return res.conv_state_out;
                  case 2:
                    return res.recurrent_state_out;
                  case 3:
                    return res.conv_snapshots_packed;
                  default:
                    return res.recurrent_snapshots_packed;
                }
              },
              stage_inputs);
        }
      }
    }
  }

  // Additional edge cases: `batch > 1` (`SetBatchRef` / `batch_idx` snapshot
  // indexing), `seq_len = 8` (upper fused bound), and `seq_len = 9`
  // (`Slice`/`ConcatenateMany` fallback in `qwen3_5_ops.h`).
  struct EdgeCase {
    int batch;
    int seq;
  };
  for (const EdgeCase ec : std::vector<EdgeCase>{{2, 3}, {1, 8}, {1, 9}}) {
    constexpr int kKeyHeads = 4;
    constexpr int kValHeads = 8;
    constexpr int kHeadDim = 128;
    constexpr int kKernel = 4;
    Config cfg;
    cfg.linear_num_key_heads = kKeyHeads;
    cfg.linear_num_value_heads = kValHeads;
    cfg.linear_key_head_dim = kHeadDim;
    cfg.linear_value_head_dim = kHeadDim;
    cfg.linear_conv_kernel_dim = kKernel;
    cfg.rms_norm_eps = kEps;
    const int conv_dim = cfg.LinearConvDim();
    const int value_dim = cfg.LinearValueDim();
    const std::vector<Input> all_inputs = {
        {"mixed_qkv", {ec.batch, ec.seq, conv_dim}, 241, 0.5f},
        {"conv_state", {ec.batch, kKernel - 1, conv_dim}, 242, 0.5f},
        {"z", {ec.batch, ec.seq, value_dim}, 243, 0.5f},
        {"a", {ec.batch, ec.seq, kValHeads}, 244, 0.5f},
        {"b", {ec.batch, ec.seq, kValHeads}, 245, 0.5f},
        {"state", {ec.batch, kValHeads, kHeadDim, kHeadDim}, 246, 0.25f}};
    for (const int output : {0, 3, 4}) {
      const bool conv_only = (output == 3);
      std::vector<bool> fed(all_inputs.size(), !conv_only);
      fed[0] = fed[1] = true;
      if (output == 4) fed[2] = false;
      std::vector<Input> stage_inputs;
      for (size_t i = 0; i < all_inputs.size(); ++i) {
        if (fed[i]) stage_inputs.push_back(all_inputs[i]);
      }
      ExpectParity(
          absl::StrCat("gdn_verify_snapshots_edge b=", ec.batch,
                       " seq=", ec.seq, " out=", output),
          [cfg, conv_dim, output, &all_inputs, &fed](auto& in) {
            using T = T_OF(in);
            std::vector<T> args;
            int next = 0;
            for (size_t i = 0; i < all_inputs.size(); ++i) {
              args.push_back(
                  fed[i] ? in[next++]
                         : Const<T>(all_inputs[i].name, all_inputs[i].shape,
                                    all_inputs[i].seed, all_inputs[i].scale));
            }
            auto res = GatedDeltaNetConvRecurrentWithPackedSnapshots(
                args[0], args[1],
                Const<T>("conv1d", {1, 1, kKernel, conv_dim}, 53, 0.5f),
                args[2], args[3], args[4], args[5],
                Const<T>("a_log", {kValHeads}, 55, 1.0f),
                Const<T>("dt_bias", {kValHeads}, 54, 1.0f),
                Const<T>("norm", {kHeadDim}, 70, 0.5f), cfg, Eps<T>(),
                /*use_sigmoid_gate=*/true);
            if (output == 0) return res.output;
            if (output == 3) return res.conv_snapshots_packed;
            return res.recurrent_snapshots_packed;
          },
          stage_inputs);
    }
  }
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
