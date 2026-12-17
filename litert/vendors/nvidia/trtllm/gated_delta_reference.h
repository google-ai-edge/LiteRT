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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_REFERENCE_H_

// Host references of the Gated DeltaNet kernels (gated_delta.h,
// gated_delta_block.h), for tests: the decompositions of the composites, in
// double precision.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

namespace litert::nvidia::gated_delta_reference {

// The odml.short_conv_step decomposition. The state holds a row of its
// history per channel and the weight a row of taps per channel, or with
// p.channels_last a row of channels per entry.
inline void ShortConv(const LiteRtNvidiaShortConvParams& p,
                      const std::vector<float>& x,
                      const std::vector<float>& state,
                      const std::vector<float>& weight,
                      std::optional<int32_t> valid_len, std::vector<float>& y,
                      std::vector<float>& new_state,
                      const std::vector<float>* dyn_weight = nullptr) {
  const int c_count = p.channels, n = p.tokens, history = p.taps - 1;
  auto at = [&](int per_channel, int c, int j) {
    return p.channels_last != 0 ? static_cast<size_t>(j) * c_count + c
                                : static_cast<size_t>(c) * per_channel + j;
  };
  auto window = [&](int c, int position) -> double {
    return position < history
               ? state[at(history, c, position)]
               : x[static_cast<size_t>(position - history) * c_count + c];
  };
  const int head_channels = p.num_heads > 0 ? c_count / p.num_heads : c_count;
  y.assign(static_cast<size_t>(n) * c_count, 0.0f);
  for (int t = 0; t < n; ++t) {
    for (int c = 0; c < c_count; ++c) {
      double acc = 0.0;
      const int head = p.num_heads > 0 ? c / head_channels : 0;
      const size_t dw_base =
          (static_cast<size_t>(t) * p.num_heads + head) * p.taps;
      for (int j = 0; j < p.taps; ++j) {
        double w = weight[at(p.taps, c, j)];
        if (p.num_heads > 0 && dyn_weight != nullptr) {
          w += (*dyn_weight)[dw_base + static_cast<size_t>(p.taps - 1 - j)];
        }
        acc += w * window(c, t + j);
      }
      if (p.silu) acc = acc / (1.0 + std::exp(-acc));
      if (p.residual_scale > 0.0f) {
        acc = (acc + x[static_cast<size_t>(t) * c_count + c]) *
              static_cast<double>(p.residual_scale);
      }
      y[static_cast<size_t>(t) * c_count + c] = static_cast<float>(acc);
    }
  }
  const int valid = valid_len.has_value() ? std::clamp(*valid_len, 0, n) : n;
  new_state.assign(state.size(), 0.0f);
  for (int c = 0; c < c_count; ++c) {
    for (int j = 0; j < history; ++j) {
      new_state[at(history, c, j)] = static_cast<float>(window(c, valid + j));
    }
  }
}

// The operands of odml.gated_delta_block, as gated_delta_block.h lays them
// out.
struct BlockOperands {
  std::vector<float> conv_out, zba, a_log, dt_bias, norm_weight, state;
  std::optional<std::vector<float>> mask;
};

// The decomposition of odml.gated_delta_block: the gates, the masks and the
// valid length it takes from the mask of a chunk, the l2 norms of q and k,
// the recurrence row by row, and the gated rms norm.
inline void Block(const LiteRtNvidiaGatedDeltaBlockParams& p,
                  const BlockOperands& in, std::vector<float>& out,
                  std::vector<float>& new_state) {
  const int n = p.tokens, hk = p.key_heads, hv = p.value_heads;
  const int dk = p.key_dim, dv = p.value_dim;
  const int keys = hk * dk, values = hv * dv;
  const size_t width = 2 * static_cast<size_t>(keys) + values;
  const size_t gates = static_cast<size_t>(values) + 2 * hv;
  const auto mask = [&](int t) -> double {
    return in.mask.has_value() ? (*in.mask)[t] : 1.0;
  };
  // q [t][key head][dk] of the masked values, k of the values as they are.
  std::vector<double> q(static_cast<size_t>(n) * keys);
  std::vector<double> k(q.size());
  for (int t = 0; t < n; ++t) {
    for (int h = 0; h < hk; ++h) {
      const float* row = &in.conv_out[t * width + static_cast<size_t>(h) * dk];
      double q_squares = 0.0, k_squares = 0.0;
      for (int i = 0; i < dk; ++i) {
        q_squares += std::pow(row[i] * mask(t), 2);
        k_squares += std::pow(static_cast<double>(row[keys + i]), 2);
      }
      for (int i = 0; i < dk; ++i) {
        const size_t at = (static_cast<size_t>(t) * hk + h) * dk + i;
        q[at] = row[i] * mask(t) / std::sqrt(q_squares + p.eps) /
                std::sqrt(static_cast<double>(dk));
        k[at] = row[keys + i] / std::sqrt(k_squares + p.eps);
      }
    }
  }
  // A valid length only for the mask of a chunk: int32(max m_t * (t + 1)).
  int active = n;
  if (in.mask.has_value() && n > 1) {
    float last = (*in.mask)[0];
    for (int t = 1; t < n; ++t) {
      last = std::max(last, (*in.mask)[t] * static_cast<float>(t + 1));
    }
    active = std::clamp(static_cast<int>(last), 0, n);
  }
  const int ratio = hv / hk;
  std::vector<double> o(static_cast<size_t>(n) * values, 0.0);
  new_state.assign(in.state.size(), 0.0f);
  std::vector<double> s(static_cast<size_t>(dk) * dv);
  std::vector<double> memory(dv);
  for (int h = 0; h < hv; ++h) {
    const int key_head = h / ratio;
    for (size_t i = 0; i < s.size(); ++i) {
      s[i] = in.state[static_cast<size_t>(h) * dk * dv + i];
    }
    for (int t = 0; t < active; ++t) {
      const float* row = &in.zba[t * gates + values];
      const double beta = 1.0 / (1.0 + std::exp(-row[h])) * mask(t);
      const double a = static_cast<double>(row[hv + h]) + in.dt_bias[h];
      const double g =
          -std::exp(in.a_log[h]) *
          (std::max(a, 0.0) + std::log1p(std::exp(-std::fabs(a)))) * mask(t);
      const double* q_t = &q[(static_cast<size_t>(t) * hk + key_head) * dk];
      const double* k_t = &k[(static_cast<size_t>(t) * hk + key_head) * dk];
      const float* v_t =
          &in.conv_out[t * width + 2 * static_cast<size_t>(keys) +
                       static_cast<size_t>(h) * dv];
      const double decay = std::exp(g);
      for (auto& value : s) value *= decay;
      for (int j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int i = 0; i < dk; ++i) acc += s[i * dv + j] * k_t[i];
        memory[j] = acc;
      }
      for (int j = 0; j < dv; ++j) {
        const double delta = (v_t[j] - memory[j]) * beta;
        for (int i = 0; i < dk; ++i) s[i * dv + j] += k_t[i] * delta;
      }
      for (int j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int i = 0; i < dk; ++i) acc += s[i * dv + j] * q_t[i];
        o[(static_cast<size_t>(t) * hv + h) * dv + j] = acc;
      }
    }
    for (size_t i = 0; i < s.size(); ++i) {
      new_state[static_cast<size_t>(h) * dk * dv + i] =
          static_cast<float>(s[i]);
    }
  }
  out.assign(static_cast<size_t>(n) * values, 0.0f);
  for (int t = 0; t < n; ++t) {
    if (mask(t) == 0.0) continue;
    for (int h = 0; h < hv; ++h) {
      const double* x = &o[(static_cast<size_t>(t) * hv + h) * dv];
      double squares = 0.0;
      for (int j = 0; j < dv; ++j) squares += x[j] * x[j];
      const double factor = 1.0 / std::sqrt(squares / dv + p.norm_eps);
      for (int j = 0; j < dv; ++j) {
        const double z = in.zba[t * gates + static_cast<size_t>(h) * dv + j];
        const double sigmoid = 1.0 / (1.0 + std::exp(-z));
        out[(static_cast<size_t>(t) * hv + h) * dv + j] =
            static_cast<float>(x[j] * factor * in.norm_weight[j] *
                               (p.sigmoid_gate != 0 ? sigmoid : z * sigmoid));
      }
    }
  }
}

}  // namespace litert::nvidia::gated_delta_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_REFERENCE_H_
