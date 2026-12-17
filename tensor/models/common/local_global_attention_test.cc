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

// Hermetic XNNPACK runtime tests of a decoder mixing local sliding-window and
// global attention layers through the local attention inputs of
// `DecoderLayout` (`testing/local_global_test_model.h`): the shared
// `TextDecoderRuntimeTest` gates, and decode steps past the local window on
// the device-state and host-state paths.

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/testing/local_global_test_model.h"
#include "tensor/models/common/testing/text_decoder_runtime_test_suite.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common::testing {
namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;
using Runtime = TextDecoderRuntime<LocalGlobalTestTraits>;
using Backend = RuntimeBackend<LocalGlobalTestConfig>;

struct LocalGlobalRuntimeFixture {
  using Traits = LocalGlobalTestTraits;
  // Sliding window 3: the local KV cache holds 2 tokens, so the suite's
  // sequences wrap it.
  static LocalGlobalTestConfig TinyConfig() { return {}; }
  // Q4_0 needs 2-D linear inner dimensions divisible by 32.
  static LocalGlobalTestConfig TinyQuantizableConfig() {
    LocalGlobalTestConfig config;
    config.vocab_size = 64;
    config.hidden_size = 32;
    config.intermediate_size = 64;
    config.head_dim = 16;
    config.global_head_dim = 32;
    return config;
  }
  static std::unique_ptr<Backend> MakeBackend(int num_threads) {
    return std::make_unique<XnnpackRuntimeBackend<LocalGlobalTestTraits>>(
        XnnpackBackendOptions{.num_threads = num_threads});
  }
};

// XNNPACK without device-resident state: `TextDecoderRuntime` then keeps the
// KV caches on the host (`StoreSequenceState`) and the pass binds every input
// in `FlattenInputs` order.
class HostStateXnnpackBackend : public Backend {
 public:
  absl::string_view Name() const override { return "xnnpack_host_state"; }

  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const LocalGlobalTestConfig& config,
      ::litert::tensor::examples::TensorMapping& weights, int seq_len,
      int cache_len, bool last_token_logits_only) override {
    return inner_.Compile(config, weights, seq_len, cache_len,
                          last_token_logits_only);
  }

 private:
  XnnpackRuntimeBackend<LocalGlobalTestTraits> inner_;
};

std::unique_ptr<Backend> MakeBackend(bool device_state) {
  if (device_state) return LocalGlobalRuntimeFixture::MakeBackend(1);
  return std::make_unique<HostStateXnnpackBackend>();
}

TEST(LocalGlobalAttentionTest, DecodePastTheLocalWindowMatchesFullPrefill) {
  const LocalGlobalTestConfig config;  // Local KV caches of 2 tokens.
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3, 5, 6};
  std::vector<std::vector<float>> last_decode_logits;

  for (const bool device_state : {true, false}) {
    SCOPED_TRACE(device_state ? "DeviceState" : "HostState");
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> runtime,
                         Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                  MakeBackend(device_state)));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         runtime->Prefill(tokens));
    ASSERT_EQ(full_logits.size(), tokens.size() * vocab);

    // prefill(6) + decode(1) == prefill(7), with the local caches wrapped.
    ASSERT_OK_AND_ASSIGN(
        std::vector<float> logits,
        runtime->Prefill(absl::MakeConstSpan(tokens).first(6)));
    ASSERT_OK_AND_ASSIGN(logits, runtime->Decode(tokens[6]));
    EXPECT_THAT(logits,
                Pointwise(FloatNear(1e-5f),
                          absl::MakeConstSpan(full_logits).last(vocab)));

    // One token at a time from position 2: every step wraps the local ring
    // buffer and drops a token out of the local window.
    ASSERT_OK_AND_ASSIGN(
        logits, runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
    for (size_t i = 2; i < tokens.size(); ++i) {
      ASSERT_OK_AND_ASSIGN(logits, runtime->Decode(tokens[i]));
      EXPECT_THAT(
          logits,
          Pointwise(FloatNear(1e-5f),
                    absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
          << "position " << i;
    }
    last_decode_logits.push_back(std::move(logits));
  }

  // The device-state pass binds the local inputs by handle and the host-state
  // pass by `FlattenInputs` order; both see the same masks and RoPE tables.
  EXPECT_THAT(last_decode_logits[0],
              Pointwise(FloatNear(1e-6f), last_decode_logits[1]));
}

TEST(LocalGlobalAttentionTest, WindowLongerThanTheCacheMatchesFullPrefill) {
  // Every KV cache holds the whole sequence: the uniform capacity enables the
  // device-state pass's dynamic KV reshape, which rebuilds both masks.
  LocalGlobalTestConfig config;
  config.sliding_window = 8;
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {3, 1, 6, 2, 5};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> runtime,
      Runtime::CreateSynthetic(config, {.max_seq_len = 6},
                               MakeBackend(/*device_state=*/true)));
  ASSERT_TRUE(runtime->layout().HasUniformKvCacheCapacity(6));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(std::vector<float> logits,
                       runtime->Prefill(absl::MakeConstSpan(tokens).first(1)));
  for (size_t i = 1; i < tokens.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(logits, runtime->Decode(tokens[i]));
    EXPECT_THAT(
        logits,
        Pointwise(FloatNear(1e-5f),
                  absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
        << "position " << i;
  }
}

TEST(LocalGlobalAttentionTest, RejectsLayersWithAnotherSlidingWindow) {
  // A global layer with a window of its own matches neither mask.
  struct MismatchedWindowTraits : LocalGlobalTestTraits {
    static DecoderLayout Layout(const LocalGlobalTestConfig& config) {
      DecoderLayout layout = LocalGlobalTestTraits::Layout(config);
      layout.layers[1].sliding_window = config.sliding_window + 1;
      return layout;
    }
  };
  EXPECT_THAT(
      TextDecoderRuntime<MismatchedWindowTraits>::CreateSynthetic(
          LocalGlobalTestConfig(), {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<MismatchedWindowTraits>>()),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace

INSTANTIATE_TYPED_TEST_SUITE_P(LocalGlobalXnnpack, TextDecoderRuntimeTest,
                               LocalGlobalRuntimeFixture);

}  // namespace litert::tensor::models::common::testing
