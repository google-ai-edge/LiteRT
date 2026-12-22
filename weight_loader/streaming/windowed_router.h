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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_ROUTER_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_ROUTER_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "weight_loader/streaming/windowed_op_schema.h"

namespace weight_loader::streaming {

// The reference of `odml.windowed_router_select`: the definition that every
// backend matches, bit for bit in the integer outputs.
//
// The state of a routed group is K expert ids (the window) and a step count.
// Each row (token) replaces the expert in slot `step mod K` with the best
// expert that is not in one of the other K-1 slots, and counts a step:
//
//   ids  = clamp(state_in[0..K), 0, E-1);  step = state_in[K]
//   if step == 0: ids = initial_window_ids        # a zero state is a new
//   session for each row r of logits:
//     slot = uint32(step) mod K
//     protected = { ids[i] : i != slot }           # ids[slot] is not excluded
//     key(e) = logits[r][e], or -infinity if that is NaN
//     ids[slot] = the e not in protected with the largest key(e); among equal
//                 keys the lowest e (an ascending scan with a strict >)
//     u[k] = logits[r][ids[k]];  m = max over the active slots of u[k]
//     sqrt_softmax: w[k] = exp((u[k] - m) / 2) / sqrt(sum_j exp(u[j] - m))
//     softmax:      w[k] = exp(u[k] - m) / sum_j exp(u[j] - m)
//     sigmoid:      w[k] = 1 / (1 + exp(-u[k]))
//     step = step + 1                              # wraps as uint32
//     trace[r] = (ids, step);  weights[r] = w
//   state_out = trace[rows - 1]
//
// A slot may select the expert it already holds: then nothing has to be
// loaded. The slot that row r replaced is uint32(trace[r][K] - 1) mod K.
//
// Every slot is active unless `max_active_experts` is M > 0: then the active
// slots are the M with the largest key(ids[k]) (among equal keys the lowest
// slots), the sums run over the active slots, and the weight of every other
// slot is 0.
//
// The weights are computed in float32 from the logits as they are: a NaN or
// infinite logit of an expert in the window gives weights that are not
// finite.
//
//   logits     [rows, E], row r at logits + r * logits_stride (in floats)
//   state_in   [K + 1]
//   state_out  [K + 1]; may be state_in
//   trace      [rows, K + 1]
//   weights    [rows, K]
//
// `params` is as ParseWindowedRouterSelect() leaves it: 1 <= K < E, the
// initial ids empty (0, 1, ..., K-1) or K ids in [0, E), rows >= 1.
//
// `freeze_window` is a control for measurements, not part of the op: the scan
// runs as usual and its result is dropped, so every slot keeps its expert
// (ids[slot] is not assigned). The weights are those of the experts that
// stay, the step counts as usual, and trace and state_out carry the same ids
// in every row.
inline void WindowedRouterSelect(const WindowedRouterParams& params,
                                 const float* logits, size_t logits_stride,
                                 const int32_t* state_in, int32_t* state_out,
                                 int32_t* trace, float* weights,
                                 bool freeze_window = false) {
  const int32_t num_experts = params.num_experts;
  const size_t window = static_cast<size_t>(params.window_size);
  const size_t rows = static_cast<size_t>(params.rows);

  std::vector<int32_t> ids(window);
  uint32_t step = static_cast<uint32_t>(state_in[window]);
  if (step == 0) {
    for (size_t k = 0; k < window; ++k) {
      ids[k] =
          params.initial_window_ids.empty()
              ? static_cast<int32_t>(k)
              : std::clamp(params.initial_window_ids[k], 0, num_experts - 1);
    }
  } else {
    for (size_t k = 0; k < window; ++k) {
      ids[k] = std::clamp(state_in[k], 0, num_experts - 1);
    }
  }

  const size_t max_active = static_cast<size_t>(params.max_active_experts);
  const bool all_active = max_active == 0 || max_active >= window;
  std::vector<int32_t> protected_ids;
  protected_ids.reserve(window);
  std::vector<float> u(window);
  std::vector<uint8_t> active(window, 1);
  std::vector<size_t> order;

  for (size_t r = 0; r < rows; ++r) {
    const float* row = logits + r * logits_stride;
    const size_t slot = step % static_cast<uint32_t>(window);

    // The ids of the other K-1 slots, ascending, to skip them in one pass.
    protected_ids.clear();
    for (size_t i = 0; i < window; ++i) {
      if (i != slot) {
        protected_ids.push_back(ids[i]);
      }
    }
    std::sort(protected_ids.begin(), protected_ids.end());

    int32_t best = -1;
    float best_key = 0.0f;
    size_t next_protected = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      while (next_protected < protected_ids.size() &&
             protected_ids[next_protected] < e) {
        ++next_protected;
      }
      if (next_protected < protected_ids.size() &&
          protected_ids[next_protected] == e) {
        continue;
      }
      float key = row[e];
      if (key != key) {
        key = -std::numeric_limits<float>::infinity();
      }
      if (best < 0 || key > best_key) {
        best = e;
        best_key = key;
      }
    }
    // K < E: at least two experts are not protected, so `best` is set.
    if (!freeze_window) {
      ids[slot] = best;
    }

    for (size_t k = 0; k < window; ++k) {
      u[k] = row[ids[k]];
    }
    if (!all_active) {
      // The M slots with the largest keys; a stable sort keeps the lowest
      // slots among equal keys.
      order.resize(window);
      for (size_t k = 0; k < window; ++k) {
        order[k] = k;
      }
      const auto key_of = [&u](size_t k) {
        return u[k] != u[k] ? -std::numeric_limits<float>::infinity() : u[k];
      };
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return key_of(a) > key_of(b);
      });
      std::fill(active.begin(), active.end(), 0);
      for (size_t i = 0; i < max_active; ++i) {
        active[order[i]] = 1;
      }
    }

    float* w = weights + r * window;
    if (params.combine == WindowedRouterParams::kSigmoid) {
      for (size_t k = 0; k < window; ++k) {
        w[k] = active[k] ? 1.0f / (1.0f + std::exp(-u[k])) : 0.0f;
      }
    } else {
      bool have_max = false;
      float max_u = 0.0f;
      for (size_t k = 0; k < window; ++k) {
        if (active[k] && (!have_max || u[k] > max_u)) {
          max_u = u[k];
          have_max = true;
        }
      }
      float sum = 0.0f;
      for (size_t k = 0; k < window; ++k) {
        if (active[k]) {
          sum += std::exp(u[k] - max_u);
        }
      }
      if (params.combine == WindowedRouterParams::kSoftmax) {
        for (size_t k = 0; k < window; ++k) {
          w[k] = active[k] ? std::exp(u[k] - max_u) / sum : 0.0f;
        }
      } else {
        const float norm = std::sqrt(sum);
        for (size_t k = 0; k < window; ++k) {
          w[k] = active[k] ? std::exp(0.5f * (u[k] - max_u)) / norm : 0.0f;
        }
      }
    }

    ++step;
    int32_t* t = trace + r * (window + 1);
    for (size_t k = 0; k < window; ++k) {
      t[k] = ids[k];
    }
    t[window] = static_cast<int32_t>(step);
  }

  for (size_t k = 0; k < window; ++k) {
    state_out[k] = ids[k];
  }
  state_out[window] = static_cast<int32_t>(step);
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_ROUTER_H_
