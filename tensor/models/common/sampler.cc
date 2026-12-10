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

#include "tensor/models/common/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <random>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::tensor::models::common {
namespace {

int ArgMaxSpan(absl::Span<const float> values) {
  if (values.empty()) return 0;
  return static_cast<int>(
      std::distance(values.begin(), absl::c_max_element(values)));
}

}  // namespace

absl::Status SamplingOptions::Validate() const {
  if (std::isnan(temperature)) {
    return absl::InvalidArgumentError("temperature must not be NaN");
  }
  if (top_p <= 0.0f || top_p > 1.0f || std::isnan(top_p)) {
    return absl::InvalidArgumentError(
        absl::StrCat("top_p must be in (0, 1], got ", top_p));
  }
  if (min_p < 0.0f || min_p > 1.0f || std::isnan(min_p)) {
    return absl::InvalidArgumentError(
        absl::StrCat("min_p must be in [0, 1], got ", min_p));
  }
  if (repetition_penalty <= 0.0f || std::isnan(repetition_penalty)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "repetition_penalty must be positive, got ", repetition_penalty));
  }
  return absl::OkStatus();
}

Sampler::Sampler(const SamplingOptions& options)
    : options_(options),
      rng_(options.seed != 0 ? options.seed : kDefaultSeed) {}

void Sampler::Reset() {
  rng_.seed(options_.seed != 0 ? options_.seed : kDefaultSeed);
}

int Sampler::Sample(absl::Span<const float> logits,
                    absl::Span<const int> history) {
  if (logits.empty()) return 0;
  if (options_.IsPureGreedy()) {
    return ArgMaxSpan(logits);
  }

  std::vector<float> penalized;
  absl::Span<const float> active_logits = logits;
  if (options_.repetition_penalty != 1.0f && !history.empty()) {
    penalized.assign(logits.begin(), logits.end());
    const float penalty = options_.repetition_penalty;
    const int vocab_size = static_cast<int>(penalized.size());
    absl::flat_hash_set<int> seen;
    seen.reserve(history.size());
    for (int tok : history) {
      if (tok < 0 || tok >= vocab_size) continue;
      if (!seen.insert(tok).second) continue;
      if (penalized[tok] > 0.0f) {
        penalized[tok] /= penalty;
      } else {
        penalized[tok] *= penalty;
      }
    }
    active_logits = penalized;
  }

  if (options_.temperature <= 0.0f || options_.top_k == 1) {
    return ArgMaxSpan(active_logits);
  }

  const int vocab_size = static_cast<int>(active_logits.size());
  std::vector<Candidate> candidates(vocab_size);
  for (int i = 0; i < vocab_size; ++i) {
    candidates[i] = Candidate{.val = active_logits[i], .id = i};
  }

  auto cmp_desc = [](const Candidate& a, const Candidate& b) {
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
  };

  if (options_.top_k > 0 && options_.top_k < vocab_size) {
    absl::c_partial_sort(candidates, candidates.begin() + options_.top_k,
                         cmp_desc);
    candidates.resize(options_.top_k);
  } else {
    absl::c_sort(candidates, cmp_desc);
  }

  return SampleSortedCandidates(std::move(candidates));
}

int Sampler::SampleTopK(absl::Span<const float> logits,
                        absl::Span<const int> tokens) {
  const size_t count = std::min(logits.size(), tokens.size());
  std::vector<Candidate> candidates(count);
  for (size_t i = 0; i < count; ++i) {
    candidates[i] = Candidate{.val = logits[i], .id = tokens[i]};
  }
  if (candidates.empty()) return 0;
  if (options_.temperature <= 0.0f || options_.top_k == 1) {
    return candidates.front().id;
  }
  return SampleSortedCandidates(std::move(candidates));
}

int Sampler::SampleSortedCandidates(std::vector<Candidate> candidates) {
  const float inv_temp = 1.0f / options_.temperature;
  const float max_logit = candidates.front().val * inv_temp;
  double sum_probs = 0.0;
  for (Candidate& c : candidates) {
    c.val = std::exp(c.val * inv_temp - max_logit);
    sum_probs += c.val;
  }
  if (sum_probs <= 0.0 || !std::isfinite(sum_probs)) {
    return candidates.front().id;
  }
  const float inv_sum = static_cast<float>(1.0 / sum_probs);
  for (Candidate& c : candidates) {
    c.val *= inv_sum;
  }

  // Min-P filtering (`candidates` are already sorted descending by `val`).
  if (options_.min_p > 0.0f && candidates.size() > 1) {
    const float threshold = options_.min_p * candidates.front().val;
    size_t keep = 1;
    while (keep < candidates.size() && candidates[keep].val >= threshold) {
      ++keep;
    }
    candidates.resize(keep);
  }

  // Top-P (nucleus) filtering (`candidates` are already sorted descending).
  if (options_.top_p < 1.0f && candidates.size() > 1) {
    float cum_prob = 0.0f;
    size_t keep = 0;
    for (; keep < candidates.size(); ++keep) {
      cum_prob += candidates[keep].val;
      if (cum_prob >= options_.top_p) {
        ++keep;
        break;
      }
    }
    candidates.resize(std::max<size_t>(1, keep));
  }

  double filtered_sum = 0.0;
  for (const Candidate& c : candidates) {
    filtered_sum += c.val;
  }
  if (filtered_sum <= 0.0 || candidates.size() == 1) {
    return candidates.front().id;
  }

  std::uniform_real_distribution<double> dist(0.0, filtered_sum);
  const double sample = dist(rng_);
  double acc = 0.0;
  for (const Candidate& c : candidates) {
    acc += c.val;
    if (sample <= acc) {
      return c.id;
    }
  }
  return candidates.back().id;
}

}  // namespace litert::tensor::models::common
