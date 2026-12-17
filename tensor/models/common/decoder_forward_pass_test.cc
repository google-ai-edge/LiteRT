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

#include "tensor/models/common/decoder_forward_pass.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/examples/gemma4/helpers/rope.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_cache_hash.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::StatusIs;
using ::litert::tensor::examples::LazyTensorMapping;
using ::litert::tensor::examples::TensorMapping;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::IsEmpty;
using ::testing::Pointwise;

TEST(DecoderForwardPassTest, LayerStateSpecSlidingWindowAndNone) {
  const LayerStateSpec full_kv = LayerStateSpec::KvCache(4, 16);
  EXPECT_TRUE(full_kv.IsKvCache());
  EXPECT_FALSE(full_kv.IsNone());
  EXPECT_EQ(full_kv.sliding_window, 0);
  EXPECT_EQ(full_kv.EffectiveCacheLen(10), 10);
  EXPECT_EQ(full_kv.EffectiveCacheLen(0), 0);

  const LayerStateSpec sw_kv =
      LayerStateSpec::KvCache(4, 16, /*sliding_window=*/4);
  EXPECT_TRUE(sw_kv.IsKvCache());
  EXPECT_EQ(sw_kv.sliding_window, 4);
  // `sliding_window - 1 == 3` prior tokens are needed at most.
  EXPECT_EQ(sw_kv.EffectiveCacheLen(10), 3);
  EXPECT_EQ(sw_kv.EffectiveCacheLen(2), 2);
  EXPECT_EQ(sw_kv.EffectiveCacheLen(0), 0);
  EXPECT_EQ(sw_kv.RingBufferSlot(0, 3), 0);
  EXPECT_EQ(sw_kv.RingBufferSlot(2, 3), 2);
  EXPECT_EQ(sw_kv.RingBufferSlot(3, 3), 0);
  EXPECT_EQ(sw_kv.RingBufferSlot(5, 3), 2);

  const LayerStateSpec none_spec = LayerStateSpec::None();
  EXPECT_TRUE(none_spec.IsNone());
  EXPECT_FALSE(none_spec.IsKvCache());
  EXPECT_EQ(none_spec.EffectiveCacheLen(10), 0);
  EXPECT_EQ(none_spec.NumStateTensors(), 0);

  DecoderLayout layout;
  layout.hidden_size = 16;
  layout.vocab_size = 32;
  layout.rotary_dim = 8;
  layout.layers = {sw_kv, none_spec};
  EXPECT_EQ(layout.EffectiveMaxCacheLen(10), 3);
  EXPECT_TRUE(layout.HasUniformKvCacheCapacity(10));
  EXPECT_EQ(layout.UniformSlidingWindow(), 4);

  layout.layers.push_back(full_kv);
  EXPECT_EQ(layout.EffectiveMaxCacheLen(10), 10);
  EXPECT_FALSE(layout.HasUniformKvCacheCapacity(10));
  EXPECT_EQ(layout.UniformSlidingWindow(), 0);
}

TEST(DecoderForwardPassTest, CausalAndRingBufferMasksHonorSlidingWindow) {
  constexpr float kMaskNegInf = -1e9f;

  // `q_len = 4, kv_len = 4, sliding_window = 2`: each query `i` attends only to
  // `j in [max(0, i - 1), i]`.
  const std::vector<float> mask = CausalMask(4, 4, /*sliding_window=*/2);
  EXPECT_THAT(mask,
              ElementsAre(0.0f, kMaskNegInf, kMaskNegInf, kMaskNegInf,  // q=0
                          0.0f, 0.0f, kMaskNegInf, kMaskNegInf,         // q=1
                          kMaskNegInf, 0.0f, 0.0f, kMaskNegInf,         // q=2
                          kMaskNegInf, kMaskNegInf, 0.0f, 0.0f));       // q=3

  // Ring buffer with `cache_capacity = 2`, `sliding_window = 3`, `q_len = 1`:
  // - At `start_pos = 1`, only slot 0 is populated (pos 0); slot 1 is unused.
  EXPECT_THAT(CausalRingBufferMask(/*start_pos=*/1, /*q_len=*/1,
                                   /*cache_capacity=*/2, /*sliding_window=*/3),
              ElementsAre(0.0f, kMaskNegInf, 0.0f));
  // - At `start_pos = 3` (after wrapping: slot 0 holds pos 2, slot 1 holds
  //   pos 1), both slots are within `[3 - 3 + 1, 2] = [1, 2]`.
  EXPECT_THAT(CausalRingBufferMask(/*start_pos=*/3, /*q_len=*/1,
                                   /*cache_capacity=*/2, /*sliding_window=*/3),
              ElementsAre(0.0f, 0.0f, 0.0f));
}

TEST(DecoderForwardPassTest, CausalRingBufferMaskHandlesBoundaryInputs) {
  constexpr float kMaskNegInf = -1e9f;
  // No cache slots: only the current token is visible (no division by zero).
  EXPECT_THAT(CausalRingBufferMask(/*start_pos=*/1, /*q_len=*/1,
                                   /*cache_capacity=*/0, /*sliding_window=*/1),
              ElementsAre(0.0f));
  // A negative `start_pos` masks every cache slot.
  EXPECT_THAT(CausalRingBufferMask(/*start_pos=*/-1, /*q_len=*/1,
                                   /*cache_capacity=*/2, /*sliding_window=*/2),
              ElementsAre(kMaskNegInf, kMaskNegInf, 0.0f));
}

TEST(DecoderForwardPassTest, CausalMasksHandleDegenerateInputs) {
  constexpr float kMaskNegInf = -1e9f;
  EXPECT_THAT(CausalMask(/*q_len=*/0, /*kv_len=*/4), IsEmpty());
  EXPECT_THAT(CausalMask(/*q_len=*/2, /*kv_len=*/0), IsEmpty());
  EXPECT_THAT(CausalRingBufferMask(/*start_pos=*/0, /*q_len=*/0,
                                   /*cache_capacity=*/4, /*sliding_window=*/2),
              IsEmpty());
  EXPECT_THAT(CausalRingBufferMask(/*start_pos=*/0, /*q_len=*/2,
                                   /*cache_capacity=*/-1, /*sliding_window=*/2),
              IsEmpty());
  // More queries than keys with a huge window: the first query sees no key.
  EXPECT_THAT(CausalMask(/*q_len=*/3, /*kv_len=*/2,
                         /*sliding_window=*/std::numeric_limits<int>::max()),
              ElementsAre(kMaskNegInf, kMaskNegInf, 0.0f, kMaskNegInf, 0.0f,
                          0.0f));
}

TEST(DecoderForwardPassTest, FlattenInputsSkipsNoneAndUsesEffectiveCacheLen) {
  DecoderLayout layout;
  layout.hidden_size = 4;
  layout.vocab_size = 16;
  layout.rotary_dim = 4;
  layout.layers = {
      LayerStateSpec::KvCache(/*num_kv_heads=*/1, /*head_dim=*/4,
                              /*sliding_window=*/3),
      LayerStateSpec::None(),
  };

  const std::vector<float> embedded(4, 0.5f);
  // `EffectiveMaxCacheLen(8) == 2`, so mask has width `2 + 1 = 3`.
  const std::vector<float> mask = {0.0f, 0.0f, 0.0f};
  const std::vector<float> cos = {1.0f, 1.0f, 1.0f, 1.0f};
  const std::vector<float> sin = {0.0f, 0.0f, 0.0f, 0.0f};
  // Layer 0 KV cache has `EffectiveCacheLen(8) == 2` -> `1 * 2 * 4 = 8` floats.
  const std::vector<float> k_cache(8, 1.0f);
  const std::vector<float> v_cache(8, 2.0f);

  ForwardInputs in;
  in.embedded_input = embedded;
  in.attention_mask = mask;
  in.rope_cos = cos;
  in.rope_sin = sin;
  in.key_caches = {k_cache, {}};
  in.value_caches = {v_cache, {}};
  in.conv_states = {{}, {}};
  in.recurrent_states = {{}, {}};

  ASSERT_OK_AND_ASSIGN(
      std::vector<absl::Span<const float>> flat,
      FlattenInputs(layout, /*seq_len=*/1, /*cache_len=*/8, in));
  // 4 shared spans (embedded, mask, cos, sin) + 2 state spans for layer 0 + 0
  // for layer 1 = 6 spans.
  EXPECT_EQ(flat.size(), 6u);
}

// A local sliding-window KV cache layer (window 3, so 2 cached tokens), a
// global KV cache layer with wider heads and a KV-sharing layer, with the
// local attention inputs enabled.
DecoderLayout LocalGlobalLayout() {
  DecoderLayout layout;
  layout.hidden_size = 4;
  layout.vocab_size = 16;
  layout.rotary_dim = 8;
  layout.rope_theta = 1000000.0f;
  layout.rope_proportion = 0.5f;
  layout.local_rotary_dim = 4;
  layout.local_rope_theta = 10000.0f;
  layout.local_sliding_window = 3;
  layout.layers = {
      LayerStateSpec::KvCache(/*num_kv_heads=*/1, /*head_dim=*/4,
                              /*sliding_window=*/3),
      LayerStateSpec::KvCache(/*num_kv_heads=*/1, /*head_dim=*/8),
      LayerStateSpec::None(),
  };
  return layout;
}

std::vector<std::string> InputNames(
    const ForwardGraph<XnnpackMixinTag>& graph) {
  std::vector<std::string> names;
  for (const TensorHandle& handle : graph.input_handles) {
    names.push_back(std::string(handle.GetName()));
  }
  return names;
}

std::vector<const float*> DataPointers(
    absl::Span<const absl::Span<const float>> spans) {
  std::vector<const float*> pointers;
  for (const absl::Span<const float> span : spans) {
    pointers.push_back(span.data());
  }
  return pointers;
}

// A model body with a distinct output per KV cache layer, for tests that only
// look at the placeholders.
absl::StatusOr<DecoderOutputs<XnnpackMixinTag>> PlaceholderTestBody(
    const DecoderLayout& layout, const DecoderInputs<XnnpackMixinTag>& in) {
  const int num_layers = layout.num_layers();
  DecoderOutputs<XnnpackMixinTag> out;
  out.logits = Mul(in.embedded_input, 2.0f);
  for (auto* list : {&out.key_caches, &out.value_caches, &out.conv_states,
                     &out.recurrent_states}) {
    list->resize(num_layers, TensorHandle::Invalid());
  }
  for (int l = 0; l < num_layers; ++l) {
    if (!layout.layers[l].IsKvCache()) continue;
    out.key_caches[l] = Mul(in.embedded_input, 3.0f);
    out.value_caches[l] = Mul(in.embedded_input, 4.0f);
  }
  return out;
}

TEST(DecoderForwardPassTest, LocalAttentionInputsAreOptIn) {
  DecoderLayout layout = LocalGlobalLayout();
  layout.local_rotary_dim = 0;
  EXPECT_FALSE(layout.HasLocalAttentionInputs());
  EXPECT_EQ(layout.NumHeadInputs(), 4);
  EXPECT_OK(layout.Validate());

  layout.local_rotary_dim = 4;
  EXPECT_TRUE(layout.HasLocalAttentionInputs());
  EXPECT_EQ(layout.NumHeadInputs(), 7);
  EXPECT_OK(layout.Validate());
  // The local mask spans the cache of the local layers (`window - 1` tokens
  // at most), the global mask the largest cache.
  EXPECT_EQ(layout.LocalMaskCacheLen(0), 0);
  EXPECT_EQ(layout.LocalMaskCacheLen(1), 1);
  EXPECT_EQ(layout.LocalMaskCacheLen(10), 2);
  EXPECT_EQ(layout.LocalMaskCacheLen(10),
            layout.layers[0].EffectiveCacheLen(10));
  EXPECT_EQ(layout.EffectiveMaxCacheLen(10), 10);
}

// The local layers' `ring_buffer_spare_slot` adds a slot to the local KV
// caches and masks, and must be the same on every local layer.
TEST(DecoderForwardPassTest, RingBufferSpareSlotOfTheLocalLayers) {
  DecoderLayout layout = LocalGlobalLayout();
  layout.layers.insert(layout.layers.begin() + 1,
                       LayerStateSpec::KvCache(/*num_kv_heads=*/1,
                                               /*head_dim=*/4,
                                               /*sliding_window=*/3));
  EXPECT_EQ(layout.LocalMaskCacheLen(10), 2);
  layout.layers[0].ring_buffer_spare_slot = true;
  layout.layers[1].ring_buffer_spare_slot = true;
  EXPECT_OK(layout.Validate());
  EXPECT_EQ(layout.LocalMaskCacheLen(10), 3);
  EXPECT_EQ(layout.LocalMaskCacheLen(10),
            layout.layers[0].EffectiveCacheLen(10));

  layout.layers[1].ring_buffer_spare_slot = false;
  EXPECT_THAT(layout.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  layout.layers[0].ring_buffer_spare_slot = false;
  EXPECT_OK(layout.Validate());
  // A global layer's flag doesn't matter.
  layout.layers[2].ring_buffer_spare_slot = true;
  EXPECT_OK(layout.Validate());
  EXPECT_EQ(layout.LocalMaskCacheLen(10), 2);
}

TEST(DecoderForwardPassTest, ValidateRejectsInconsistentLocalAttentionInputs) {
  DecoderLayout layout = LocalGlobalLayout();
  layout.local_sliding_window = 4;  // Layer 0 has a window of 3.
  EXPECT_THAT(layout.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));

  layout = LocalGlobalLayout();
  layout.local_rotary_dim = 3;
  EXPECT_THAT(layout.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));

  layout = LocalGlobalLayout();
  layout.local_rope_proportion = 1.5f;
  EXPECT_THAT(layout.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));

  layout = LocalGlobalLayout();
  layout.local_rotary_dim = 0;
  layout.rope_proportion = -0.25f;
  EXPECT_THAT(layout.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DecoderForwardPassTest,
     BuildDecoderForwardGraphDeclaresLocalInputsAfterRopeTables) {
  const DecoderLayout layout = LocalGlobalLayout();
  const auto body = [&](const DecoderInputs<XnnpackMixinTag>& in) {
    return PlaceholderTestBody(layout, in);
  };

  // 2 tokens over a cache budget of 8.
  ASSERT_OK_AND_ASSIGN(
      const ForwardGraph<XnnpackMixinTag> step,
      BuildDecoderForwardGraph<XnnpackMixinTag>(layout, /*seq_len=*/2,
                                                /*cache_len=*/8, body));
  EXPECT_THAT(InputNames(step),
              ElementsAre("embedded_input", "attention_mask", "rope_cos",
                          "rope_sin", "local_attention_mask", "local_rope_cos",
                          "local_rope_sin", "key_cache_0", "value_cache_0",
                          "key_cache_1", "value_cache_1"));
  EXPECT_THAT(step.inputs.attention_mask.GetShape(), ElementsAre(1, 1, 2, 10));
  EXPECT_THAT(step.inputs.rope_cos.GetShape(), ElementsAre(1, 1, 2, 8));
  EXPECT_THAT(step.inputs.local_attention_mask.GetShape(),
              ElementsAre(1, 1, 2, 4));
  EXPECT_THAT(step.inputs.local_rope_cos.GetShape(), ElementsAre(1, 1, 2, 4));
  EXPECT_THAT(step.inputs.local_rope_sin.GetShape(), ElementsAre(1, 1, 2, 4));
  EXPECT_THAT(step.inputs.key_caches[0].GetShape(), ElementsAre(1, 1, 2, 4));
  EXPECT_THAT(step.inputs.key_caches[1].GetShape(), ElementsAre(1, 1, 8, 8));

  // A prefill from the start of a sequence has no cached tokens.
  ASSERT_OK_AND_ASSIGN(
      const ForwardGraph<XnnpackMixinTag> prefill,
      BuildDecoderForwardGraph<XnnpackMixinTag>(layout, /*seq_len=*/3,
                                                /*cache_len=*/0, body));
  EXPECT_THAT(
      InputNames(prefill),
      ElementsAre("embedded_input", "attention_mask", "rope_cos", "rope_sin",
                  "local_attention_mask", "local_rope_cos", "local_rope_sin"));
  EXPECT_THAT(prefill.inputs.local_attention_mask.GetShape(),
              ElementsAre(1, 1, 3, 3));

  // Without local attention inputs the placeholders are unchanged.
  DecoderLayout global_only = layout;
  global_only.local_rotary_dim = 0;
  ASSERT_OK_AND_ASSIGN(const ForwardGraph<XnnpackMixinTag> plain,
                       BuildDecoderForwardGraph<XnnpackMixinTag>(
                           global_only, /*seq_len=*/2, /*cache_len=*/8,
                           [&](const DecoderInputs<XnnpackMixinTag>& in) {
                             return PlaceholderTestBody(global_only, in);
                           }));
  EXPECT_THAT(InputNames(plain),
              ElementsAre("embedded_input", "attention_mask", "rope_cos",
                          "rope_sin", "key_cache_0", "value_cache_0",
                          "key_cache_1", "value_cache_1"));
  EXPECT_FALSE(plain.inputs.local_attention_mask.GetStatus().ok());
  EXPECT_FALSE(plain.inputs.local_rope_cos.GetStatus().ok());
  EXPECT_FALSE(plain.inputs.local_rope_sin.GetStatus().ok());

  DecoderLayout inconsistent = layout;
  inconsistent.local_sliding_window = 5;
  EXPECT_THAT(BuildDecoderForwardGraph<XnnpackMixinTag>(
                  inconsistent, /*seq_len=*/1, /*cache_len=*/8, body),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DecoderForwardPassTest, FlattenInputsEmitsLocalInputsAfterRopeTables) {
  DecoderLayout layout = LocalGlobalLayout();
  // 1 token over a cache budget of 8: layer 0 caches 2 tokens, layer 1 8.
  const std::vector<float> embedded(4);
  const std::vector<float> mask(8 + 1);
  const std::vector<float> cos(8);
  const std::vector<float> sin(8);
  const std::vector<float> local_mask(2 + 1);
  const std::vector<float> local_cos(4);
  const std::vector<float> local_sin(4);
  const std::vector<float> key0(2 * 4);
  const std::vector<float> value0(2 * 4);
  const std::vector<float> key1(8 * 8);
  const std::vector<float> value1(8 * 8);
  ForwardInputs in;
  in.embedded_input = embedded;
  in.attention_mask = mask;
  in.rope_cos = cos;
  in.rope_sin = sin;
  in.local_attention_mask = local_mask;
  in.local_rope_cos = local_cos;
  in.local_rope_sin = local_sin;
  in.key_caches = {key0, key1, {}};
  in.value_caches = {value0, value1, {}};
  in.conv_states = {{}, {}, {}};
  in.recurrent_states = {{}, {}, {}};

  ASSERT_OK_AND_ASSIGN(
      std::vector<absl::Span<const float>> flat,
      FlattenInputs(layout, /*seq_len=*/1, /*cache_len=*/8, in));
  EXPECT_THAT(
      DataPointers(flat),
      ElementsAre(embedded.data(), mask.data(), cos.data(), sin.data(),
                  local_mask.data(), local_cos.data(), local_sin.data(),
                  key0.data(), value0.data(), key1.data(), value1.data()));

  ForwardInputs global_sized_local_mask = in;
  global_sized_local_mask.local_attention_mask = mask;
  EXPECT_THAT(FlattenInputs(layout, /*seq_len=*/1, /*cache_len=*/8,
                            global_sized_local_mask),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // A layout without local attention inputs rejects local spans and keeps the
  // previous order.
  layout.local_rotary_dim = 0;
  EXPECT_THAT(FlattenInputs(layout, /*seq_len=*/1, /*cache_len=*/8, in),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ForwardInputs global_only = in;
  global_only.local_attention_mask = {};
  global_only.local_rope_cos = {};
  global_only.local_rope_sin = {};
  ASSERT_OK_AND_ASSIGN(
      flat, FlattenInputs(layout, /*seq_len=*/1, /*cache_len=*/8, global_only));
  EXPECT_THAT(
      DataPointers(flat),
      ElementsAre(embedded.data(), mask.data(), cos.data(), sin.data(),
                  key0.data(), value0.data(), key1.data(), value1.data()));
}

// RoPE tables of the direct formula: pair `i` of the `rotary_dim / 2` pairs
// rotates by `pos * theta^(-2i / rotary_dim)` when `i < rope_angles` and not
// at all otherwise, in both halves of a row.
struct RopeTablePair {
  std::vector<float> cos;
  std::vector<float> sin;
};
RopeTablePair DirectRopeTables(int start_pos, int seq_len, int rotary_dim,
                               double theta, int rope_angles) {
  const int half = rotary_dim / 2;
  RopeTablePair tables{.cos = std::vector<float>(seq_len * rotary_dim),
                       .sin = std::vector<float>(seq_len * rotary_dim)};
  for (int t = 0; t < seq_len; ++t) {
    for (int i = 0; i < half; ++i) {
      const double inv_freq =
          i < rope_angles ? std::pow(theta, -2.0 * i / rotary_dim) : 0.0;
      const double angle = (start_pos + t) * inv_freq;
      tables.cos[t * rotary_dim + i] = tables.cos[t * rotary_dim + half + i] =
          static_cast<float>(std::cos(angle));
      tables.sin[t * rotary_dim + i] = tables.sin[t * rotary_dim + half + i] =
          static_cast<float>(std::sin(angle));
    }
  }
  return tables;
}

TEST(DecoderForwardPassTest, RopeTablesRotateOnlyTheProportionOfPairs) {
  // 4 frequency pairs at positions 3 and 4.
  std::vector<float> cos, sin;
  RopeTables(/*start_pos=*/3, /*seq_len=*/2, /*rotary_dim=*/8,
             /*theta=*/100.0f, cos, sin, /*proportion=*/0.25f);
  // `int(0.25 * 4) = 1` pair rotates (with frequency 1); the others are fixed.
  EXPECT_THAT(absl::MakeConstSpan(cos).first(8),
              ElementsAre(FloatNear(std::cos(3.0f), 1e-6f), 1.0f, 1.0f, 1.0f,
                          FloatNear(std::cos(3.0f), 1e-6f), 1.0f, 1.0f, 1.0f));
  const RopeTablePair quarter = DirectRopeTables(3, 2, 8, 100.0, 1);
  EXPECT_THAT(cos, Pointwise(FloatNear(1e-6f), quarter.cos));
  EXPECT_THAT(sin, Pointwise(FloatNear(1e-6f), quarter.sin));

  RopeTables(/*start_pos=*/3, /*seq_len=*/2, /*rotary_dim=*/8,
             /*theta=*/100.0f, cos, sin, /*proportion=*/1.0f);
  const RopeTablePair full = DirectRopeTables(3, 2, 8, 100.0, 4);
  EXPECT_THAT(cos, Pointwise(FloatNear(1e-6f), full.cos));
  EXPECT_THAT(sin, Pointwise(FloatNear(1e-6f), full.sin));

  RopeTables(/*start_pos=*/3, /*seq_len=*/2, /*rotary_dim=*/8,
             /*theta=*/100.0f, cos, sin, /*proportion=*/0.0f);
  EXPECT_THAT(cos, Each(1.0f));
  EXPECT_THAT(sin, Each(0.0f));

  // The default proportion of 1 keeps the tables of existing callers.
  std::vector<float> default_cos, default_sin;
  RopeTables(/*start_pos=*/3, /*seq_len=*/2, /*rotary_dim=*/8,
             /*theta=*/100.0f, default_cos, default_sin);
  RopeTables(/*start_pos=*/3, /*seq_len=*/2, /*rotary_dim=*/8,
             /*theta=*/100.0f, cos, sin, /*proportion=*/1.0f);
  EXPECT_EQ(default_cos, cos);
  EXPECT_EQ(default_sin, sin);
}

TEST(DecoderForwardPassTest, RopeTablesMatchReferenceProportionalRope) {
  // Gemma 4-style global (0.25 of the pairs of a 256-wide head, base 1e6)
  // and local (all pairs, base 1e4) tables, against
  // `examples/gemma4/helpers/rope.h`.
  constexpr int kStartPos = 100;
  constexpr int kSeqLen = 3;
  constexpr int kHeadDim = 256;
  std::vector<float> cos, sin;
  std::vector<float> reference_cos(kSeqLen * kHeadDim);
  std::vector<float> reference_sin(kSeqLen * kHeadDim);

  RopeTables(kStartPos, kSeqLen, kHeadDim, /*theta=*/1000000.0f, cos, sin,
             /*proportion=*/0.25f);
  examples::gemma4::RopeCosSin(kStartPos, kSeqLen, kHeadDim,
                               /*rope_base=*/1000000.0f,
                               /*rope_proportion=*/0.25f,
                               absl::MakeSpan(reference_cos),
                               absl::MakeSpan(reference_sin));
  EXPECT_THAT(cos, Pointwise(FloatNear(1e-6f), reference_cos));
  EXPECT_THAT(sin, Pointwise(FloatNear(1e-6f), reference_sin));

  RopeTables(kStartPos, kSeqLen, kHeadDim, /*theta=*/10000.0f, cos, sin);
  examples::gemma4::RopeCosSin(kStartPos, kSeqLen, kHeadDim,
                               /*rope_base=*/10000.0f, /*rope_proportion=*/1.0f,
                               absl::MakeSpan(reference_cos),
                               absl::MakeSpan(reference_sin));
  EXPECT_THAT(cos, Pointwise(FloatNear(1e-6f), reference_cos));
  EXPECT_THAT(sin, Pointwise(FloatNear(1e-6f), reference_sin));
}

TEST(DecoderForwardPassTest, MakeMaskAndRopeTablesBuildsLocalRingBufferMask) {
  constexpr float kX = -1e9f;
  const DecoderLayout layout = LocalGlobalLayout();
  std::vector<float> cos, sin;

  // Prefill of 4 tokens: a causal global mask and a window-3 local mask.
  const MaskAndRopeTables prefill = MakeMaskAndRopeTables(
      layout, /*start_pos=*/0, /*seq_len=*/4, /*cache_len=*/0);
  EXPECT_THAT(prefill.attention_mask, ElementsAreArray(CausalMask(4, 4)));
  EXPECT_THAT(prefill.local_attention_mask,
              ElementsAreArray({0.0f, kX, kX, kX,      //
                                0.0f, 0.0f, kX, kX,    //
                                0.0f, 0.0f, 0.0f, kX,  //
                                kX, 0.0f, 0.0f, 0.0f}));
  RopeTables(/*start_pos=*/0, /*seq_len=*/4, /*rotary_dim=*/8,
             /*theta=*/1000000.0f, cos, sin, /*proportion=*/0.5f);
  EXPECT_EQ(prefill.rope_cos, cos);
  EXPECT_EQ(prefill.rope_sin, sin);
  RopeTables(/*start_pos=*/0, /*seq_len=*/4, /*rotary_dim=*/4,
             /*theta=*/10000.0f, cos, sin);
  EXPECT_EQ(prefill.local_rope_cos, cos);
  EXPECT_EQ(prefill.local_rope_sin, sin);

  // 2 tokens at positions 5 and 6 over a cache budget of 8. The local layer
  // caches positions 3 and 4 in its 2 slots, where the runtime writes them
  // (`RingBufferSlot`); the global layer caches positions 0..4 in slots 0..4.
  EXPECT_EQ(layout.layers[0].RingBufferSlot(/*pos=*/3, /*capacity=*/2), 1);
  EXPECT_EQ(layout.layers[0].RingBufferSlot(/*pos=*/4, /*capacity=*/2), 0);
  const MaskAndRopeTables step = MakeMaskAndRopeTables(
      layout, /*start_pos=*/5, /*seq_len=*/2, /*cache_len=*/8);
  // Columns: slot 0 (position 4), slot 1 (position 3), positions 5 and 6.
  // Position 6 no longer sees position 3.
  EXPECT_THAT(step.local_attention_mask,
              ElementsAreArray({0.0f, 0.0f, 0.0f, kX,  //
                                0.0f, kX, 0.0f, 0.0f}));
  EXPECT_THAT(
      step.attention_mask,
      ElementsAreArray({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, kX, kX, kX, 0.0f, kX,  //
                        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, kX, kX, kX, 0.0f, 0.0f}));
  RopeTables(/*start_pos=*/5, /*seq_len=*/2, /*rotary_dim=*/4,
             /*theta=*/10000.0f, cos, sin);
  EXPECT_EQ(step.local_rope_cos, cos);
  EXPECT_EQ(step.local_rope_sin, sin);

  // Without local attention inputs the local tables stay empty.
  DecoderLayout global_only = layout;
  global_only.local_rotary_dim = 0;
  const MaskAndRopeTables plain = MakeMaskAndRopeTables(
      global_only, /*start_pos=*/5, /*seq_len=*/2, /*cache_len=*/8);
  EXPECT_EQ(plain.attention_mask, step.attention_mask);
  EXPECT_THAT(plain.local_attention_mask, IsEmpty());
  EXPECT_THAT(plain.local_rope_cos, IsEmpty());
  EXPECT_THAT(plain.local_rope_sin, IsEmpty());
}

// Synthetic 2-layer model config where:
// - Layer 0 is a sliding-window GQA layer (`sliding_window = 3`, so
//   `EffectiveCacheLen(max_seq_len) = 2`).
// - Layer 1 is a KV-sharing GQA layer (`LayerStateSpec::None()`) that reuses
//   Layer 0's K/V cache and current K/V without allocating its own state.
struct SlidingWindowKvSharingConfig {
  int vocab_size = 16;
  int hidden_size = 8;
  int num_heads = 2;
  int num_kv_heads = 1;
  int head_dim = 4;
  int sliding_window = 3;
  float rope_theta = 10000.0f;
};

struct SlidingWindowKvSharingTraits {
  static constexpr absl::string_view kName = "SlidingWindowKvSharing";
  using Config = SlidingWindowKvSharingConfig;

  static absl::StatusOr<Config> ParseConfig(absl::string_view) {
    return Config{};
  }
  static absl::Status ValidateConfig(const Config&) { return absl::OkStatus(); }
  static absl::string_view EmbeddingTensorName() { return "embed"; }
  static bool HasTiedLmHead(const Config&) { return true; }
  static absl::flat_hash_map<std::string, std::string> CheckpointNameMapping(
      absl::Span<const std::string> names) {
    absl::flat_hash_map<std::string, std::string> m;
    for (const auto& n : names) m[n] = n;
    return m;
  }
  static absl::flat_hash_map<std::string, std::string> GgufNameMapping(
      absl::Span<const std::string> names) {
    return CheckpointNameMapping(names);
  }
  static void RegisterCheckpointHooks(LazyTensorMapping&, WeightQuantization) {}
  static void RegisterGgufCheckpointHooks(LazyTensorMapping&, const Config&) {}
  static std::string FormatUserTurn(absl::string_view msg) {
    return std::string(msg);
  }
  static bool IsEndOfTurn(int) { return false; }

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = c.head_dim;
    layout.rope_theta = c.rope_theta;
    layout.layers = {
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim, c.sliding_window),
        LayerStateSpec::None(),
    };
    return layout;
  }

  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    const int q_dim = c.num_heads * c.head_dim;
    const int kv_dim = c.num_kv_heads * c.head_dim;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    map.Add("l0.q", {q_dim, c.hidden_size});
    map.Add("l0.k", {kv_dim, c.hidden_size});
    map.Add("l0.v", {kv_dim, c.hidden_size});
    map.Add("l0.o", {c.hidden_size, q_dim});
    map.Add("l1.q", {q_dim, c.hidden_size});
    map.Add("l1.o", {c.hidden_size, q_dim});
    return map;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    const DecoderLayout layout = Layout(c);
    return BuildDecoderForwardGraph<Tag>(
        layout, seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          const int batch = in.embedded_input.GetShape()[0];
          const int q_len = in.embedded_input.GetShape()[1];
          Tensor<Tag> x = in.embedded_input;

          // Layer 0: computes Q, K, V, applies RoPE, updates KV cache, and runs
          // SDPA.
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_q_w, weights.Get("l0.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_k_w, weights.Get("l0.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_v_w, weights.Get("l0.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_o_w, weights.Get("l0.o"));
          Tensor<Tag> q0 = FullyConnected(x, l0_q_w);
          q0 = Reshape(q0, {batch, q_len, c.num_heads, c.head_dim});
          q0 = Transpose(q0, {0, 2, 1, 3});
          q0 = RoPE(q0, in.rope_cos, in.rope_sin);

          Tensor<Tag> k0 = FullyConnected(x, l0_k_w);
          k0 = Reshape(k0, {batch, q_len, c.num_kv_heads, c.head_dim});
          k0 = Transpose(k0, {0, 2, 1, 3});
          k0 = RoPE(k0, in.rope_cos, in.rope_sin);

          Tensor<Tag> v0 = FullyConnected(x, l0_v_w);
          v0 = Reshape(v0, {batch, q_len, c.num_kv_heads, c.head_dim});
          v0 = Transpose(v0, {0, 2, 1, 3});

          Tensor<Tag> k_all = k0;
          Tensor<Tag> v_all = v0;
          if (!in.key_caches.empty() && !in.value_caches.empty() &&
              in.key_caches[0].GetStatus().ok() &&
              in.value_caches[0].GetStatus().ok() &&
              in.key_caches[0].GetShape().size() == 4 &&
              in.key_caches[0].GetShape()[2] > 0) {
            k_all = Concatenation({in.key_caches[0], k0}, /*axis=*/2);
            v_all = Concatenation({in.value_caches[0], v0}, /*axis=*/2);
          }
          const int num_groups = c.num_heads / c.num_kv_heads;
          Tensor<Tag> k_rep =
              num_groups > 1 ? RepeatKVHeads(k_all, num_groups) : k_all;
          Tensor<Tag> v_rep =
              num_groups > 1 ? RepeatKVHeads(v_all, num_groups) : v_all;

          const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
          Tensor<Tag> attn0 = ScaledDotProductAttention(
              q0, k_rep, v_rep, in.attention_mask, scale);
          attn0 = Transpose(attn0, {0, 2, 1, 3});
          attn0 = Reshape(attn0, {batch, q_len, c.hidden_size});
          attn0 = FullyConnected(attn0, l0_o_w);
          x = Add(x, attn0);

          // Layer 1 (`LayerStateKind::kNone`): shares Layer 0's `k_rep` and
          // `v_rep` without its own KV cache state tensors.
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l1_q_w, weights.Get("l1.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l1_o_w, weights.Get("l1.o"));
          Tensor<Tag> q1 = FullyConnected(x, l1_q_w);
          q1 = Reshape(q1, {batch, q_len, c.num_heads, c.head_dim});
          q1 = Transpose(q1, {0, 2, 1, 3});
          q1 = RoPE(q1, in.rope_cos, in.rope_sin);

          Tensor<Tag> attn1 = ScaledDotProductAttention(
              q1, k_rep, v_rep, in.attention_mask, scale);
          attn1 = Transpose(attn1, {0, 2, 1, 3});
          attn1 = Reshape(attn1, {batch, q_len, c.hidden_size});
          attn1 = FullyConnected(attn1, l1_o_w);
          x = Add(x, attn1);

          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));
          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(x, embed);
          out.key_caches.resize(2, TensorHandle::Invalid());
          out.value_caches.resize(2, TensorHandle::Invalid());
          out.conv_states.resize(2, TensorHandle::Invalid());
          out.recurrent_states.resize(2, TensorHandle::Invalid());
          out.key_caches[0] = k0;
          out.value_caches[0] = v0;
          return out;
        });
  }
};

// Wrapper backend that disables `SupportsDeviceState()` to exercise the
// host-side ring-buffer fallback in `TextDecoderRuntime` alongside the
// device-state path in `XnnpackRuntimeBackend`.
class HostFallbackXnnpackBackend
    : public RuntimeBackend<SlidingWindowKvSharingConfig> {
 public:
  HostFallbackXnnpackBackend()
      : inner_(XnnpackBackendOptions{.num_threads = 1}) {}

  absl::string_view Name() const override { return "XNNPACK-HostFallback"; }

  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const SlidingWindowKvSharingConfig& config, TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only) override {
    return inner_.Compile(config, weights, seq_len, cache_len,
                          last_token_logits_only);
  }

  bool SupportsDeviceState() const override { return false; }

 private:
  XnnpackRuntimeBackend<SlidingWindowKvSharingTraits> inner_;
};

TEST(DecoderForwardPassTest,
     SlidingWindowRingBufferAndKvSharingMatchFullPrefillOnDeviceAndHost) {
  using Runtime = TextDecoderRuntime<SlidingWindowKvSharingTraits>;
  const SlidingWindowKvSharingConfig config;
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3, 5};

  for (const bool use_device_state : {true, false}) {
    SCOPED_TRACE(use_device_state ? "DeviceState" : "HostFallback");
    std::unique_ptr<RuntimeBackend<SlidingWindowKvSharingConfig>> backend;
    if (use_device_state) {
      backend =
          std::make_unique<XnnpackRuntimeBackend<SlidingWindowKvSharingTraits>>(
              XnnpackBackendOptions{.num_threads = 1});
    } else {
      backend = std::make_unique<HostFallbackXnnpackBackend>();
    }
    ASSERT_OK_AND_ASSIGN(auto runtime,
                         Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                  std::move(backend)));

    // Full prefill uses `CausalMask(6, 6, sliding_window=3)`.
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         runtime->Prefill(tokens));
    ASSERT_EQ(full_logits.size(), tokens.size() * vocab);

    // Prefill 2 tokens (`{1, 4}`), then decode 4 tokens (`2`, `7`, `3`, `5`).
    // Because `sliding_window = 3`, the KV cache capacity is capped at
    // `cap_0 = 2`, so decoding at positions 2, 3, 4, 5 wraps around the
    // 2-slot ring buffer multiple times!
    ASSERT_OK_AND_ASSIGN(
        std::vector<float> step_logits,
        runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
    for (size_t i = 2; i < tokens.size(); ++i) {
      ASSERT_OK_AND_ASSIGN(step_logits, runtime->Decode(tokens[i]));
      EXPECT_THAT(
          step_logits,
          Pointwise(FloatNear(1e-5f),
                    absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
          << "step " << i;
    }
  }
}

// Synthetic 2-layer local + global model (`per_layer_input_dim = 2`,
// `rope_proportion = 0.5f`, `local_sliding_window = 3`):
// - Layer 0: sliding-window attention (`sliding_window = 3`, `head_dim = 4`,
//   `local_rotary_dim = 4`)
// - Layer 1: full attention (`sliding_window = 0`, `head_dim = 4`,
//   `rotary_dim = 4`, `rope_proportion = 0.5f` proportional RoPE) + per-layer
//   token embedding (`in.per_layer_inputs`).
struct LocalGlobalPleConfig {
  int vocab_size = 16;
  int hidden_size = 8;
  int num_heads = 2;
  int num_kv_heads = 1;
  int head_dim = 4;
  int per_layer_input_dim = 2;
  int sliding_window = 3;
  float local_rope_theta = 10000.0f;
  float global_rope_theta = 1000000.0f;
  float global_rope_proportion = 0.5f;
};

struct LocalGlobalPleTraits : SlidingWindowKvSharingTraits {
  using Config = LocalGlobalPleConfig;
  static absl::StatusOr<Config> ParseConfig(absl::string_view) {
    return Config{};
  }
  static absl::Status ValidateConfig(const Config&) { return absl::OkStatus(); }
  static bool HasTiedLmHead(const Config&) { return true; }
  static void RegisterGgufCheckpointHooks(LazyTensorMapping&, const Config&) {}
  static absl::string_view PerLayerEmbeddingTensorName() { return "ple_embed"; }

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = c.head_dim;
    layout.rope_theta = c.global_rope_theta;
    layout.rope_proportion = c.global_rope_proportion;
    layout.local_rotary_dim = c.head_dim;
    layout.local_rope_theta = c.local_rope_theta;
    layout.local_sliding_window = c.sliding_window;
    layout.per_layer_input_dim = c.per_layer_input_dim;
    layout.layers = {
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim, c.sliding_window),
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim,
                                /*sliding_window=*/0),
    };
    return layout;
  }

  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    const int q_dim = c.num_heads * c.head_dim;
    const int kv_dim = c.num_kv_heads * c.head_dim;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    map.Add("ple_embed", {c.vocab_size, 2 * c.per_layer_input_dim});
    map.Add("ple_proj", {c.hidden_size, 2 * c.per_layer_input_dim});
    map.Add("l0.q", {q_dim, c.hidden_size});
    map.Add("l0.k", {kv_dim, c.hidden_size});
    map.Add("l0.v", {kv_dim, c.hidden_size});
    map.Add("l0.o", {c.hidden_size, q_dim});
    map.Add("l1.q", {q_dim, c.hidden_size});
    map.Add("l1.k", {kv_dim, c.hidden_size});
    map.Add("l1.v", {kv_dim, c.hidden_size});
    map.Add("l1.o", {c.hidden_size, q_dim});
    return map;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    const DecoderLayout layout = Layout(c);
    return BuildDecoderForwardGraph<Tag>(
        layout, seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          const int batch = in.embedded_input.GetShape()[0];
          const int q_len = in.embedded_input.GetShape()[1];
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> ple_proj,
                                      weights.Get("ple_proj"));
          Tensor<Tag> x = Add(in.embedded_input,
                              FullyConnected(in.per_layer_inputs, ple_proj));
          const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
          const int num_groups = c.num_heads / c.num_kv_heads;

          // Layer 0: local sliding-window attention using `in.local_rope_cos` /
          // `in.local_rope_sin` and `in.local_attention_mask`.
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_q_w, weights.Get("l0.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_k_w, weights.Get("l0.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_v_w, weights.Get("l0.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l0_o_w, weights.Get("l0.o"));
          Tensor<Tag> q0 = RoPE(
              Transpose(Reshape(FullyConnected(x, l0_q_w),
                                {batch, q_len, c.num_heads, c.head_dim}),
                        {0, 2, 1, 3}),
              in.local_rope_cos, in.local_rope_sin);
          Tensor<Tag> k0 = RoPE(
              Transpose(Reshape(FullyConnected(x, l0_k_w),
                                {batch, q_len, c.num_kv_heads, c.head_dim}),
                        {0, 2, 1, 3}),
              in.local_rope_cos, in.local_rope_sin);
          Tensor<Tag> v0 =
              Transpose(Reshape(FullyConnected(x, l0_v_w),
                                {batch, q_len, c.num_kv_heads, c.head_dim}),
                        {0, 2, 1, 3});
          Tensor<Tag> k0_all = k0;
          Tensor<Tag> v0_all = v0;
          if (!in.key_caches.empty() && in.key_caches[0].GetStatus().ok() &&
              in.key_caches[0].GetShape()[2] > 0) {
            k0_all = Concatenation({in.key_caches[0], k0}, /*axis=*/2);
            v0_all = Concatenation({in.value_caches[0], v0}, /*axis=*/2);
          }
          Tensor<Tag> attn0 = ScaledDotProductAttention(
              q0, num_groups > 1 ? RepeatKVHeads(k0_all, num_groups) : k0_all,
              num_groups > 1 ? RepeatKVHeads(v0_all, num_groups) : v0_all,
              in.local_attention_mask, scale);
          x = Add(x, FullyConnected(Reshape(Transpose(attn0, {0, 2, 1, 3}),
                                            {batch, q_len, c.hidden_size}),
                                    l0_o_w));

          // Layer 1: global full-attention using `in.rope_cos` / `in.rope_sin`
          // (proportional RoPE) and `in.attention_mask`.
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l1_q_w, weights.Get("l1.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l1_k_w, weights.Get("l1.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l1_v_w, weights.Get("l1.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> l1_o_w, weights.Get("l1.o"));
          Tensor<Tag> q1 = RoPE(
              Transpose(Reshape(FullyConnected(x, l1_q_w),
                                {batch, q_len, c.num_heads, c.head_dim}),
                        {0, 2, 1, 3}),
              in.rope_cos, in.rope_sin);
          Tensor<Tag> k1 = RoPE(
              Transpose(Reshape(FullyConnected(x, l1_k_w),
                                {batch, q_len, c.num_kv_heads, c.head_dim}),
                        {0, 2, 1, 3}),
              in.rope_cos, in.rope_sin);
          Tensor<Tag> v1 =
              Transpose(Reshape(FullyConnected(x, l1_v_w),
                                {batch, q_len, c.num_kv_heads, c.head_dim}),
                        {0, 2, 1, 3});
          Tensor<Tag> k1_all = k1;
          Tensor<Tag> v1_all = v1;
          if (in.key_caches.size() > 1 && in.key_caches[1].GetStatus().ok() &&
              in.key_caches[1].GetShape()[2] > 0) {
            k1_all = Concatenation({in.key_caches[1], k1}, /*axis=*/2);
            v1_all = Concatenation({in.value_caches[1], v1}, /*axis=*/2);
          }
          Tensor<Tag> attn1 = ScaledDotProductAttention(
              q1, num_groups > 1 ? RepeatKVHeads(k1_all, num_groups) : k1_all,
              num_groups > 1 ? RepeatKVHeads(v1_all, num_groups) : v1_all,
              in.attention_mask, scale);
          x = Add(x, FullyConnected(Reshape(Transpose(attn1, {0, 2, 1, 3}),
                                            {batch, q_len, c.hidden_size}),
                                    l1_o_w));

          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));
          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(x, embed);
          out.key_caches = {k0, k1};
          out.value_caches = {v0, v1};
          out.conv_states.resize(2, TensorHandle::Invalid());
          out.recurrent_states.resize(2, TensorHandle::Invalid());
          return out;
        });
  }
};

class HostFallbackLocalGlobalBackend
    : public RuntimeBackend<LocalGlobalPleConfig> {
 public:
  HostFallbackLocalGlobalBackend()
      : inner_(XnnpackBackendOptions{.num_threads = 1}) {}
  absl::string_view Name() const override { return "XNNPACK-HostFallback"; }
  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const LocalGlobalPleConfig& config, TensorMapping& weights, int seq_len,
      int cache_len, bool last_token_logits_only) override {
    return inner_.Compile(config, weights, seq_len, cache_len,
                          last_token_logits_only);
  }
  bool SupportsDeviceState() const override { return false; }

 private:
  XnnpackRuntimeBackend<LocalGlobalPleTraits> inner_;
};

TEST(DecoderForwardPassTest,
     MixedLocalGlobalAttentionWithDualRoPEAndTokenIdsMatchesFullPrefill) {
  using Runtime = TextDecoderRuntime<LocalGlobalPleTraits>;
  const LocalGlobalPleConfig config;
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3, 5};

  for (const bool use_device_state : {true, false}) {
    SCOPED_TRACE(use_device_state ? "DeviceState" : "HostFallback");
    std::unique_ptr<RuntimeBackend<LocalGlobalPleConfig>> backend;
    if (use_device_state) {
      backend = std::make_unique<XnnpackRuntimeBackend<LocalGlobalPleTraits>>(
          XnnpackBackendOptions{.num_threads = 1});
    } else {
      backend = std::make_unique<HostFallbackLocalGlobalBackend>();
    }
    ASSERT_OK_AND_ASSIGN(auto runtime,
                         Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                  std::move(backend)));

    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         runtime->Prefill(tokens));
    ASSERT_EQ(full_logits.size(), tokens.size() * vocab);

    ASSERT_OK_AND_ASSIGN(
        std::vector<float> step_logits,
        runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
    for (size_t i = 2; i < tokens.size(); ++i) {
      ASSERT_OK_AND_ASSIGN(step_logits, runtime->Decode(tokens[i]));
      EXPECT_THAT(
          step_logits,
          Pointwise(FloatNear(1e-5f),
                    absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
          << "step " << i;
    }
  }
}

// `LocalGlobalPleTraits` whose 4-wide `per_layer_inputs` come from a
// `PerLayerInputProvider` (overriding `num_layers() * per_layer_input_dim`)
// that hashes each token with its predecessor, so decode only matches the
// full prefill when the provider keeps the sequence history.
struct BigramProviderTraits : LocalGlobalPleTraits {
  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout = LocalGlobalPleTraits::Layout(c);
    // Only the explicit total width describes the per-layer inputs.
    layout.per_layer_input_total_dim = 2 * c.per_layer_input_dim;
    layout.per_layer_input_dim = 0;
    return layout;
  }
  // Not a declared weight: `CreateInternal` must not load it because the
  // trait has a `CreatePerLayerInputProvider`.
  static absl::string_view PerLayerEmbeddingTensorName() {
    return "undeclared_per_layer_embedding_table";
  }

  class BigramProvider : public PerLayerInputProvider {
   public:
    absl::StatusOr<std::vector<float>> Compute(
        int start_pos, absl::Span<const int> tokens) override {
      if (start_pos > static_cast<int>(history_.size())) {
        return absl::InvalidArgumentError("gap in the token history");
      }
      history_.resize(start_pos);
      Calls().push_back({start_pos, static_cast<int>(tokens.size())});
      std::vector<float> out;
      for (int t : tokens) {
        const int prev = history_.empty() ? 0 : history_.back();
        history_.push_back(t);
        for (int i = 0; i < 4; ++i) {
          out.push_back(0.1f * static_cast<float>((t * 7 + prev * 3 + i) % 11) -
                        0.5f);
        }
      }
      return out;
    }

    // `{start_pos, tokens.size()}` of every `Compute` call (test-only).
    static std::vector<std::pair<int, int>>& Calls() {
      static auto* calls = new std::vector<std::pair<int, int>>();
      return *calls;
    }

   private:
    std::vector<int> history_;
  };

  static absl::StatusOr<std::unique_ptr<PerLayerInputProvider>>
  CreatePerLayerInputProvider(const Config&, const RuntimeOptions&,
                              TensorMapping&) {
    return std::make_unique<BigramProvider>();
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    const DecoderLayout layout = Layout(c);
    // Same body as `LocalGlobalPleTraits` (its layout has the same width).
    absl::StatusOr<ForwardGraph<Tag>> graph =
        LocalGlobalPleTraits::BuildForwardGraph<Tag>(c, weights, seq_len,
                                                     cache_len);
    if (graph.ok() && layout.TotalPerLayerInputDim() !=
                          graph->inputs.per_layer_inputs.GetShape()[2]) {
      return absl::InternalError("per_layer_inputs width mismatch");
    }
    return graph;
  }
};

TEST(DecoderForwardPassTest, PerLayerInputTotalDimOverridesLayerProduct) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(1, 4), LayerStateSpec::Conv({3, 8})};
  EXPECT_FALSE(layout.HasPerLayerInputs());
  layout.per_layer_input_total_dim = 6;
  EXPECT_TRUE(layout.HasPerLayerInputs());
  EXPECT_EQ(layout.TotalPerLayerInputDim(), 6);
  EXPECT_EQ(layout.NumHeadInputs(), 5);
  // The explicit total also overrides a non-zero per-layer width.
  layout.per_layer_input_dim = 2;
  EXPECT_EQ(layout.TotalPerLayerInputDim(), 6);
  layout.per_layer_input_total_dim = 0;
  EXPECT_EQ(layout.TotalPerLayerInputDim(), 4);
  layout.per_layer_input_total_dim = -1;
  EXPECT_FALSE(layout.Validate().ok());
}

TEST(DecoderForwardPassTest, PerLayerInputProviderSeesSequenceHistory) {
  using Runtime = TextDecoderRuntime<BigramProviderTraits>;
  const LocalGlobalPleConfig config;
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3, 5};
  ASSERT_OK_AND_ASSIGN(
      auto runtime,
      Runtime::CreateSynthetic(
          config, {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<BigramProviderTraits>>(
              XnnpackBackendOptions{.num_threads = 1})));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(std::vector<float> step_logits,
                       runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
  for (size_t i = 2; i < tokens.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(step_logits, runtime->Decode(tokens[i]));
    EXPECT_THAT(
        step_logits,
        Pointwise(FloatNear(1e-5f),
                  absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
        << "step " << i;
  }
}

// The provider sees every pass at its sequence position: chunked prefill,
// decode, `Append`, and a new sequence after `Truncate(0)`; chunked prefill
// matches a single-pass prefill.
TEST(DecoderForwardPassTest, PerLayerInputProviderTracksChunksAndTruncation) {
  using Runtime = TextDecoderRuntime<BigramProviderTraits>;
  using Calls = std::vector<std::pair<int, int>>;
  const LocalGlobalPleConfig config;
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3};
  auto make_runtime = [&](int prefill_chunk_size) {
    return Runtime::CreateSynthetic(
        config, {.max_seq_len = 12, .prefill_chunk_size = prefill_chunk_size},
        std::make_unique<XnnpackRuntimeBackend<BigramProviderTraits>>(
            XnnpackBackendOptions{.num_threads = 1}));
  };
  ASSERT_OK_AND_ASSIGN(auto reference, make_runtime(0));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> want,
                       reference->Prefill(tokens, /*last_token_logits_only=*/
                                          true));
  ASSERT_OK_AND_ASSIGN(auto runtime, make_runtime(2));
  BigramProviderTraits::BigramProvider::Calls().clear();

  ASSERT_OK_AND_ASSIGN(const std::vector<float> got,
                       runtime->Prefill(tokens, /*last_token_logits_only=*/
                                        true));
  ASSERT_EQ(got.size(), static_cast<size_t>(vocab));
  EXPECT_THAT(got, Pointwise(FloatNear(1e-5f), want));
  EXPECT_EQ(BigramProviderTraits::BigramProvider::Calls(),
            (Calls{{0, 2}, {2, 2}, {4, 1}}));

  BigramProviderTraits::BigramProvider::Calls().clear();
  ASSERT_OK(runtime->Decode(5).status());
  ASSERT_OK_AND_ASSIGN(const std::vector<float> appended,
                       runtime->Append({6, 8}));
  // Every pass continues where the previous one ended.
  int next = 5;
  for (const auto& [start, count] :
       BigramProviderTraits::BigramProvider::Calls()) {
    EXPECT_EQ(start, next);
    next = start + count;
  }
  EXPECT_EQ(next, 8);
  // ... and sees the same bigram contexts as a single prefill.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> want_appended,
                       reference->Prefill({1, 4, 2, 7, 3, 5, 6, 8},
                                          /*last_token_logits_only=*/true));
  EXPECT_THAT(appended, Pointwise(FloatNear(1e-5f), want_appended));

  // A new sequence after `Truncate(0)` starts the history over.
  BigramProviderTraits::BigramProvider::Calls().clear();
  ASSERT_OK(runtime->Truncate(0));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> restarted,
                       runtime->Append({2, 2}));
  ASSERT_FALSE(BigramProviderTraits::BigramProvider::Calls().empty());
  EXPECT_EQ(BigramProviderTraits::BigramProvider::Calls().front().first, 0);
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> want_restarted,
      reference->Prefill({2, 2}, /*last_token_logits_only=*/true));
  EXPECT_THAT(restarted, Pointwise(FloatNear(1e-5f), want_restarted));
}

// `value_num_kv_heads` sizes only the value cache (and its placeholder), and
// negative values are rejected.
TEST(DecoderForwardPassTest, AsymmetricValueKvHeadsSizeOnlyTheValueCache) {
  LayerStateSpec spec = LayerStateSpec::KvCache(/*num_kv_heads=*/3,
                                                /*head_dim=*/4);
  EXPECT_EQ(spec.EffectiveValueNumKvHeads(), 3);
  EXPECT_EQ(spec.ValueCacheSize(8), spec.KvCacheSize(8));
  spec.value_num_kv_heads = 1;
  EXPECT_EQ(spec.EffectiveValueNumKvHeads(), 1);
  EXPECT_EQ(spec.KvCacheSize(8), 3 * 8 * 4);
  EXPECT_EQ(spec.ValueCacheSize(8), 1 * 8 * 4);

  DecoderLayout layout;
  layout.hidden_size = 4;
  layout.vocab_size = 16;
  layout.rotary_dim = 4;
  layout.layers = {spec};
  ASSERT_OK(layout.Validate());
  ASSERT_OK_AND_ASSIGN(
      const ForwardGraph<XnnpackMixinTag> step,
      BuildDecoderForwardGraph<XnnpackMixinTag>(
          layout, /*seq_len=*/2, /*cache_len=*/8,
          [&](const DecoderInputs<XnnpackMixinTag>& in) {
            return PlaceholderTestBody(layout, in);
          }));
  EXPECT_THAT(step.inputs.key_caches[0].GetShape(), ElementsAre(1, 3, 8, 4));
  EXPECT_THAT(step.inputs.value_caches[0].GetShape(), ElementsAre(1, 1, 8, 4));

  layout.layers[0].value_num_kv_heads = -1;
  EXPECT_THAT(layout.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
}

// The weight cache hash keeps existing caches valid when `value_num_kv_heads`
// is unset or equal to `num_kv_heads`, and changes for distinct values.
TEST(DecoderForwardPassTest, WeightCacheHashMixesOnlyDistinctValueKvHeads) {
  const auto hash = [](int value_num_kv_heads) {
    DecoderLayout layout;
    layout.hidden_size = 4;
    layout.vocab_size = 16;
    layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                             /*head_dim=*/4)};
    layout.layers[0].value_num_kv_heads = value_num_kv_heads;
    uint64_t h = 14695981039346656037ull;
    weight_cache_internal::HashDecoderLayoutAndWeights(layout, {}, &h);
    return h;
  };
  EXPECT_EQ(hash(0), hash(0));
  EXPECT_EQ(hash(0), hash(2));
  EXPECT_NE(hash(0), hash(1));
  EXPECT_NE(hash(1), hash(3));
  EXPECT_EQ(hash(1), hash(1));
}

// Synthetic 1-layer GQA model whose value cache has fewer heads
// (`value_num_kv_heads = 1`) than its key cache (`num_kv_heads = 2`).
struct AsymmetricValueKvConfig {
  int vocab_size = 16;
  int hidden_size = 8;
  int num_heads = 2;
  int num_kv_heads = 2;
  int value_num_kv_heads = 1;
  int head_dim = 4;
  float rope_theta = 10000.0f;
};

struct AsymmetricValueKvTraits : SlidingWindowKvSharingTraits {
  using Config = AsymmetricValueKvConfig;
  static absl::StatusOr<Config> ParseConfig(absl::string_view) {
    return Config{};
  }
  static absl::Status ValidateConfig(const Config&) { return absl::OkStatus(); }
  static bool HasTiedLmHead(const Config&) { return true; }
  static void RegisterGgufCheckpointHooks(LazyTensorMapping&, const Config&) {}

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = c.head_dim;
    layout.rope_theta = c.rope_theta;
    LayerStateSpec spec = LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim);
    spec.value_num_kv_heads = c.value_num_kv_heads;
    layout.layers = {spec};
    return layout;
  }

  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    map.Add("l0.q", {c.num_heads * c.head_dim, c.hidden_size});
    map.Add("l0.k", {c.num_kv_heads * c.head_dim, c.hidden_size});
    map.Add("l0.v", {c.value_num_kv_heads * c.head_dim, c.hidden_size});
    map.Add("l0.o", {c.hidden_size, c.num_heads * c.head_dim});
    return map;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    const DecoderLayout layout = Layout(c);
    return BuildDecoderForwardGraph<Tag>(
        layout, seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          const int batch = in.embedded_input.GetShape()[0];
          const int q_len = in.embedded_input.GetShape()[1];
          Tensor<Tag> x = in.embedded_input;
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> q_w, weights.Get("l0.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> k_w, weights.Get("l0.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> v_w, weights.Get("l0.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> o_w, weights.Get("l0.o"));
          const auto heads = [&](const Tensor<Tag>& t, int n) {
            return Transpose(Reshape(t, {batch, q_len, n, c.head_dim}),
                             {0, 2, 1, 3});
          };
          Tensor<Tag> q = RoPE(heads(FullyConnected(x, q_w), c.num_heads),
                               in.rope_cos, in.rope_sin);
          Tensor<Tag> k = RoPE(heads(FullyConnected(x, k_w), c.num_kv_heads),
                               in.rope_cos, in.rope_sin);
          Tensor<Tag> v = heads(FullyConnected(x, v_w), c.value_num_kv_heads);
          Tensor<Tag> k_all = k;
          Tensor<Tag> v_all = v;
          if (!in.key_caches.empty() && in.key_caches[0].GetStatus().ok() &&
              in.key_caches[0].GetShape()[2] > 0) {
            k_all = Concatenation({in.key_caches[0], k}, /*axis=*/2);
            v_all = Concatenation({in.value_caches[0], v}, /*axis=*/2);
          }
          const int k_groups = c.num_heads / c.num_kv_heads;
          const int v_groups = c.num_heads / c.value_num_kv_heads;
          Tensor<Tag> attn = ScaledDotProductAttention(
              q, k_groups > 1 ? RepeatKVHeads(k_all, k_groups) : k_all,
              v_groups > 1 ? RepeatKVHeads(v_all, v_groups) : v_all,
              in.attention_mask,
              1.0f / std::sqrt(static_cast<float>(c.head_dim)));
          x = Add(x, FullyConnected(Reshape(Transpose(attn, {0, 2, 1, 3}),
                                            {batch, q_len, c.hidden_size}),
                                    o_w));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));
          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(x, embed);
          out.key_caches = {k};
          out.value_caches = {v};
          out.conv_states.resize(1, TensorHandle::Invalid());
          out.recurrent_states.resize(1, TensorHandle::Invalid());
          return out;
        });
  }
};

// Decoding with asymmetric key / value head counts on XNNPACK (device-state
// KV append, with and without dynamic KV reshape) matches a full prefill.
TEST(DecoderForwardPassTest, AsymmetricValueKvHeadsDecodeMatchesFullPrefill) {
  using Runtime = TextDecoderRuntime<AsymmetricValueKvTraits>;
  const AsymmetricValueKvConfig config;
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3, 5};
  for (const int max_values_for_reshape : {16384, 0}) {
    SCOPED_TRACE(max_values_for_reshape > 0 ? "DynamicReshape" : "Fixed");
    ASSERT_OK_AND_ASSIGN(
        auto runtime,
        Runtime::CreateSynthetic(
            config, {.max_seq_len = 8},
            std::make_unique<XnnpackRuntimeBackend<AsymmetricValueKvTraits>>(
                XnnpackBackendOptions{
                    .num_threads = 1,
                    .max_values_for_dynamic_kv_reshape =
                        max_values_for_reshape})));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         runtime->Prefill(tokens));
    ASSERT_EQ(full_logits.size(), tokens.size() * vocab);

    ASSERT_OK_AND_ASSIGN(
        std::vector<float> step_logits,
        runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
    for (size_t i = 2; i < tokens.size(); ++i) {
      ASSERT_OK_AND_ASSIGN(step_logits, runtime->Decode(tokens[i]));
      EXPECT_THAT(step_logits,
                  Pointwise(FloatNear(1e-5f), absl::MakeConstSpan(full_logits)
                                                  .subspan(i * vocab, vocab)))
          << "step " << i;
    }
  }
}

}  // namespace
}  // namespace litert::tensor::models::common
