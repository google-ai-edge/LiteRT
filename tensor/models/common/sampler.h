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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_SAMPLER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_SAMPLER_H_

// Token sampler for autoregressive text decoders (`TextDecoderRuntime`).
//
// Supports greedy decoding (`temperature <= 0` or `top_k == 1`) as well as
// stochastic sampling with:
//   * multiplicative `repetition_penalty` over previously seen token IDs
//     (Hugging Face / llama.cpp convention: positive logits are divided by
//     `repetition_penalty`, negative logits are multiplied by it);
//   * `temperature` scaling;
//   * `top_k` candidate truncation;
//   * `min_p` relative probability threshold (`p >= min_p * max_p`);
//   * `top_p` (nucleus) cumulative probability filtering;
//   * deterministic `std::mt19937_64` RNG seeded by `seed`.

#include <cstdint>
#include <random>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::tensor::models::common {

struct SamplingOptions {
  // Softmax temperature (`<= 0.0f` selects deterministic greedy argmax).
  float temperature = 0.0f;
  // Top-K candidate truncation (`<= 0` = disabled, `1` = greedy argmax).
  int top_k = 0;
  // Nucleus (Top-P) cumulative probability threshold (`>= 1.0f` = disabled).
  float top_p = 1.0f;
  // Min-P relative probability threshold (`<= 0.0f` = disabled): retains
  // candidates with `prob >= min_p * max_prob`.
  float min_p = 0.0f;
  // Multiplicative repetition penalty applied to tokens in `history`
  // (`1.0f` = disabled).
  float repetition_penalty = 1.0f;
  // Deterministic PRNG seed (`0` uses a fixed default seed).
  uint64_t seed = 0;

  // True when sampling reduces to a pure argmax over raw logits without
  // repetition penalty or stochastic filtering.
  bool IsPureGreedy() const {
    return (temperature <= 0.0f || top_k == 1) && repetition_penalty == 1.0f;
  }

  // Validates option ranges (`top_p in (0, 1]`, `min_p in [0, 1]`,
  // `repetition_penalty > 0`).
  absl::Status Validate() const;
};

// Stateful token sampler for autoregressive text decoding.
//
// `Sampler` implements a 7-stage sampling pipeline over a single token's raw
// vocabulary logits (`[vocab_size]`):
//   1. **Pure-greedy fast path**: When `SamplingOptions::IsPureGreedy()` is
//      true (`(temperature <= 0 || top_k == 1)` and `repetition_penalty == 1`),
//      returns `argmax(logits)` in $O(V)$ without allocating candidate buffers.
//   2. **Repetition penalty**: When `repetition_penalty != 1.0f` and `history`
//      is non-empty, penalizes each unique in-range token ID in `history`
//      following the Hugging Face / `llama.cpp` convention (positive logits are
//      divided by `repetition_penalty`, non-positive logits are multiplied by
//      it). If `temperature <= 0` or `top_k == 1`, returns the argmax of the
//      penalized logits immediately.
//   3. **Top-K truncation**: Retains the `top_k` highest-logit candidates via
//      `absl::c_partial_sort` (breaking ties by smaller token ID) when
//      `0 < top_k < vocab_size`, or sorts all candidates in descending order.
//   4. **Temperature-scaled softmax**: Scales candidate logits by
//      `1 / temperature` and normalizes them into a probability distribution.
//   5. **Min-P filtering**: When `min_p > 0`, drops candidates whose
//      probability is strictly below `min_p * max_prob` (always keeping at
//      least the top candidate).
//   6. **Top-P (nucleus) filtering**: When `top_p < 1`, retains the smallest
//      prefix of descending-probability candidates whose cumulative probability
//      is at least `top_p`.
//   7. **Multinomial draw**: Draws one token from the surviving candidates
//      proportional to their filtered probabilities using a `std::mt19937_64`
//      PRNG seeded by `options.seed` (or `kDefaultSeed` when `seed == 0`).
//
// Thread safety: `Sampler` mutates its internal PRNG state on non-greedy
// `Sample()` calls and is not thread-safe; use one instance per decoding
// stream.
class Sampler {
 public:
  static constexpr uint64_t kDefaultSeed = 0x5EED1234ULL;

  explicit Sampler(const SamplingOptions& options = {});

  const SamplingOptions& options() const { return options_; }

  // Resets the PRNG to its initial seed.
  void Reset();

  // Selects the next token ID from `logits` (`[vocab_size]`), optionally
  // penalizing tokens present in `history`.
  int Sample(absl::Span<const float> logits,
             absl::Span<const int> history = {});
  // Selects the next token like `Sample` without a repetition penalty, from
  // the `top_k` highest logits only: `logits` in descending order (ties by
  // smaller token ID, as `Sample` sorts them) and their token IDs `tokens`
  // (`min(top_k, vocab_size)` entries; `top_k > 0`; extra entries of the
  // longer span are ignored). Draws the same token as `Sample` over the full
  // logits from the same RNG state.
  int SampleTopK(absl::Span<const float> logits, absl::Span<const int> tokens);

 private:
  struct Candidate {
    float val;
    int id;
  };
  // Stages 4-7 of `Sample` over `candidates`, sorted descending.
  int SampleSortedCandidates(std::vector<Candidate> candidates);

  SamplingOptions options_;
  std::mt19937_64 rng_;
};

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_SAMPLER_H_
