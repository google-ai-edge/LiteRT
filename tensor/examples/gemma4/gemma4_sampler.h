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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_SAMPLER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_SAMPLER_H_

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::tensor::examples::gemma4 {

struct SamplerOptions {
  // Softmax temperature. `<= 0` selects the most likely token (greedy).
  float temperature = 0.0f;
  // Only samples among the `top_k` most likely tokens. `0` disables it, `1` is
  // greedy.
  int top_k = 0;
  // Only samples among the most likely tokens whose cumulative probability
  // reaches `top_p` (nucleus sampling). `1` disables it.
  float top_p = 1.0f;
  // Only samples tokens at least `min_p` times as likely as the most likely
  // one. `0` disables it.
  float min_p = 0.0f;
  // Seed of the random number generator. `0` uses a fixed default seed.
  uint64_t seed = 0;

  // True when sampling always picks the most likely token.
  bool IsGreedy() const { return temperature <= 0.0f || top_k == 1; }

  // Checks that `temperature` is finite, `top_k >= 0`, `top_p` is in (0, 1] and
  // `min_p` in [0, 1].
  absl::Status Validate() const;
};

// Returns the index of the largest logit, the first one on ties.
//
// NaN logits are ignored. Returns 0 if every logit is NaN or `logits` is empty.
int32_t ArgMax(absl::Span<const float> logits);

// Picks the next token from the logits of the model.
//
// The token is drawn from the softmax of `logits / temperature`, restricted to
// the `top_k` most likely tokens, then to the tokens at least `min_p` times as
// likely as the most likely one, then to the smallest set of most likely tokens
// whose probability (over the `top_k` tokens) reaches `top_p`.
//
// - Greedy sampling reads `logits` in place, without allocating.
// - NaN logits are never sampled.
// - `top_k` is selected in a single pass, without sorting the vocabulary.
// - `min_p` is applied in logit space, before computing any probability.
// - `top_p` over the whole vocabulary bins the tokens by probability and only
//   sorts the bin where the nucleus ends.
//
// Not thread safe: the random number generator changes with each draw.
class Gemma4Sampler {
 public:
  static constexpr uint64_t kDefaultSeed = 0x5EED1234ULL;

  static absl::StatusOr<Gemma4Sampler> Create(const SamplerOptions& options);

  // Move-only: a copy would repeat the random draws of the original.
  Gemma4Sampler(Gemma4Sampler&&) = default;
  Gemma4Sampler& operator=(Gemma4Sampler&&) = default;

  const SamplerOptions& options() const { return options_; }

  // Returns the next token. `logits` holds one value per vocabulary token.
  int32_t Sample(absl::Span<const float> logits);

 private:
  struct Candidate {
    float logit;
    int32_t id;
    // Probability relative to the most likely token.
    float weight;
  };

  explicit Gemma4Sampler(const SamplerOptions& options);

  int32_t SampleStochastic(absl::Span<const float> logits);

  // Without `top_k`: fills `candidates_` with the tokens that pass `min_p`
  // (`logit >= min_logit`), and moves the `top_p` nucleus among them to the
  // front. Returns the size of the nucleus.
  size_t KeepNucleus(absl::Span<const float> logits, float max_logit,
                     float min_logit);

  SamplerOptions options_;
  std::mt19937_64 rng_;
  // Reused between calls so that sampling doesn't reallocate them.
  std::vector<Candidate> candidates_;
  std::vector<double> bin_weights_;
};

}  // namespace litert::tensor::examples::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_SAMPLER_H_
