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

#include "tensor/examples/gemma4/gemma4_sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/utils/macros.h"

namespace litert::tensor::examples::gemma4 {
namespace {

constexpr float kMinusInfinity = -std::numeric_limits<float>::infinity();

}  // namespace

absl::Status SamplerOptions::Validate() const {
  if (!std::isfinite(temperature)) {
    return absl::InvalidArgumentError(
        absl::StrCat("temperature must be finite, got ", temperature));
  }
  if (top_k < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("top_k must not be negative, got ", top_k));
  }
  if (!(top_p > 0.0f && top_p <= 1.0f)) {
    return absl::InvalidArgumentError(
        absl::StrCat("top_p must be in (0, 1], got ", top_p));
  }
  if (!(min_p >= 0.0f && min_p <= 1.0f)) {
    return absl::InvalidArgumentError(
        absl::StrCat("min_p must be in [0, 1], got ", min_p));
  }
  return absl::OkStatus();
}

int32_t ArgMax(const absl::Span<const float> logits) {
  // Finds the largest value with independent lanes, which the compiler turns
  // into vector max instructions. NaN never compares greater, so it is skipped.
  constexpr size_t kLanes = 16;
  const float* const data = logits.data();
  const size_t size = logits.size();
  float lane_max[kLanes];
  std::fill_n(lane_max, kLanes, kMinusInfinity);
  size_t i = 0;
  for (; i + kLanes <= size; i += kLanes) {
    for (size_t k = 0; k < kLanes; ++k) {
      lane_max[k] = data[i + k] > lane_max[k] ? data[i + k] : lane_max[k];
    }
  }
  float max = kMinusInfinity;
  for (const float lane : lane_max) {
    max = lane > max ? lane : max;
  }
  for (; i < size; ++i) {
    max = data[i] > max ? data[i] : max;
  }
  // Then the first index that holds it.
  for (size_t j = 0; j < size; ++j) {
    if (data[j] == max) {
      return static_cast<int32_t>(j);
    }
  }
  return 0;
}

absl::StatusOr<Gemma4Sampler> Gemma4Sampler::Create(
    const SamplerOptions& options) {
  LRT_TENSOR_RETURN_IF_ERROR(options.Validate());
  return Gemma4Sampler(options);
}

Gemma4Sampler::Gemma4Sampler(const SamplerOptions& options)
    : options_(options),
      rng_(options.seed != 0 ? options.seed : kDefaultSeed) {}

int32_t Gemma4Sampler::Sample(const absl::Span<const float> logits) {
  if (options_.IsGreedy()) {
    return ArgMax(logits);
  }
  return SampleStochastic(logits);
}

int32_t Gemma4Sampler::SampleStochastic(const absl::Span<const float> logits) {
  if (logits.empty()) {
    return 0;
  }
  // Candidates in descending logit order, ties by smaller ID.
  const auto more_likely = [](const Candidate& a, const Candidate& b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
  };
  const int32_t vocab_size = static_cast<int32_t>(logits.size());
  const bool use_top_k = options_.top_k > 0 && options_.top_k < vocab_size;
  candidates_.clear();
  if (use_top_k) {
    // Single pass top-k selection with a heap whose top is the least likely
    // candidate kept so far.
    const size_t k = static_cast<size_t>(options_.top_k);
    for (int32_t i = 0; i < vocab_size; ++i) {
      const float logit = logits[i];
      if (candidates_.size() < k) {
        if (!std::isnan(logit)) {
          candidates_.push_back({logit, i, 0.0f});
          std::push_heap(candidates_.begin(), candidates_.end(), more_likely);
        }
      } else if (logit > candidates_.front().logit) {  // False for NaN.
        std::pop_heap(candidates_.begin(), candidates_.end(), more_likely);
        candidates_.back() = {logit, i, 0.0f};
        std::push_heap(candidates_.begin(), candidates_.end(), more_likely);
      }
    }
    std::sort_heap(candidates_.begin(), candidates_.end(), more_likely);
  }
  // The most likely token (the first one on ties), as `ArgMax` finds it.
  const int32_t argmax = !use_top_k            ? ArgMax(logits)
                         : candidates_.empty() ? 0
                                               : candidates_.front().id;
  const float max_logit = logits[argmax];
  // Nothing to draw from (every logit is NaN or -inf), or +inf, which takes
  // all the probability.
  if (!std::isfinite(max_logit)) {
    return argmax;
  }

  const float inv_temperature = 1.0f / options_.temperature;
  // A subnormal temperature leaves only the most likely token.
  if (!std::isfinite(inv_temperature)) {
    return argmax;
  }
  // Probability relative to the most likely token, in [0, 1].
  const auto weight = [max_logit, inv_temperature](const float logit) {
    return std::exp((logit - max_logit) * inv_temperature);
  };
  // `p >= min_p * p_max` in logit space.
  const float min_logit =
      options_.min_p > 0.0f
          ? max_logit + options_.temperature * std::log(options_.min_p)
          : kMinusInfinity;
  const bool use_top_p = options_.top_p < 1.0f;
  // Number of leading candidates to draw from.
  size_t num_kept = 0;

  if (use_top_k) {
    // The `top_p` probabilities are relative to the `top_k` tokens.
    double normalizer = 0.0;
    for (Candidate& candidate : candidates_) {
      candidate.weight = weight(candidate.logit);
      normalizer += candidate.weight;
    }
    // `min_p` then `top_p` keep a prefix of the sorted candidates, without
    // the zero weight `-inf` ones.
    num_kept = std::partition_point(candidates_.begin(), candidates_.end(),
                                    [min_logit](const Candidate& c) {
                                      return c.logit >= min_logit &&
                                             c.logit > kMinusInfinity;
                                    }) -
               candidates_.begin();
    if (use_top_p) {
      const double target = options_.top_p * normalizer;
      double cumulative = 0.0;
      size_t i = 0;
      while (i < num_kept && cumulative < target) {
        cumulative += candidates_[i++].weight;
      }
      num_kept = i;
    }
  } else if (!use_top_p) {
    for (int32_t i = 0; i < vocab_size; ++i) {
      const float logit = logits[i];
      // Also skips NaN.
      if (logit >= min_logit && logit > kMinusInfinity) {
        candidates_.push_back({logit, i, weight(logit)});
      }
    }
    num_kept = candidates_.size();
  } else {
    num_kept = KeepNucleus(logits, max_logit, min_logit);
  }

  double total = 0.0;
  for (size_t i = 0; i < num_kept; ++i) {
    total += candidates_[i].weight;
  }
  if (num_kept <= 1 || !(total > 0.0) || !std::isfinite(total)) {
    return argmax;
  }
  const double draw = std::uniform_real_distribution<double>(0.0, total)(rng_);
  double cumulative = 0.0;
  // `draw` can round up to `total`: falls back to the last token that can be
  // drawn rather than to a zero weight one.
  size_t last_drawable = 0;
  for (size_t i = 0; i < num_kept; ++i) {
    if (candidates_[i].weight > 0.0f) {
      last_drawable = i;
    }
    cumulative += candidates_[i].weight;
    if (draw < cumulative) {
      return candidates_[i].id;
    }
  }
  return candidates_[last_drawable].id;
}

size_t Gemma4Sampler::KeepNucleus(const absl::Span<const float> logits,
                                  const float max_logit,
                                  const float min_logit) {
  // Sorting the whole vocabulary would cost more than everything else, so the
  // candidates are first binned by `-log(weight)`. Whole bins are kept until
  // the next one would reach `top_p`, and only that bin is sorted. The last bin
  // takes the weights below exp(-kMaxLogRatio).
  constexpr int kBinsPerUnit = 64;
  constexpr float kMaxLogRatio = 32.0f;
  constexpr int kNumBins = static_cast<int>(kMaxLogRatio) * kBinsPerUnit + 1;
  const float inv_temperature = 1.0f / options_.temperature;
  // Non-decreasing as the logit decreases, so that a bin only holds tokens less
  // likely than the bins before it.
  const auto bin = [max_logit, inv_temperature](const float logit) {
    const float log_ratio = (max_logit - logit) * inv_temperature;
    return log_ratio < kMaxLogRatio ? static_cast<int>(log_ratio * kBinsPerUnit)
                                    : kNumBins - 1;
  };
  bin_weights_.assign(kNumBins, 0.0);
  // The `top_p` probabilities are relative to the whole vocabulary.
  double normalizer = 0.0;
  const int32_t vocab_size = static_cast<int32_t>(logits.size());
  for (int32_t i = 0; i < vocab_size; ++i) {
    const float logit = logits[i];
    // Skips NaN and the zero weight `-inf`.
    if (!(logit > kMinusInfinity)) {
      continue;
    }
    const float weight = std::exp((logit - max_logit) * inv_temperature);
    normalizer += weight;
    if (logit >= min_logit) {
      candidates_.push_back({logit, i, weight});
      bin_weights_[bin(logit)] += weight;
    }
  }

  const double target = options_.top_p * normalizer;
  double cumulative = 0.0;
  int boundary = 0;
  for (; boundary < kNumBins - 1; ++boundary) {
    if (cumulative + bin_weights_[boundary] >= target) {
      break;
    }
    cumulative += bin_weights_[boundary];
  }
  // Keeps the bins before `boundary`, then the most likely candidates of
  // `boundary` until `top_p` is reached.
  const auto boundary_begin = std::partition(
      candidates_.begin(), candidates_.end(),
      [&](const Candidate& c) { return bin(c.logit) < boundary; });
  const auto boundary_end = std::partition(
      boundary_begin, candidates_.end(),
      [&](const Candidate& c) { return bin(c.logit) == boundary; });
  std::sort(boundary_begin, boundary_end,
            [](const Candidate& a, const Candidate& b) {
              return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
            });
  auto kept_end = boundary_begin;
  while (kept_end != boundary_end && cumulative < target) {
    cumulative += kept_end->weight;
    ++kept_end;
  }
  return kept_end - candidates_.begin();
}

}  // namespace litert::tensor::examples::gemma4
