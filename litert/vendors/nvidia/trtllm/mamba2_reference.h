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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_REFERENCE_H_

#include <algorithm>
#include <cmath>
#include <vector>

#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"

namespace litert::nvidia::mamba2_reference {

template <typename Real>
struct Result {
  std::vector<Real> output;
  std::vector<Real> conv_state;
  std::vector<Real> ssm_state;
};

// Sequential host oracle. Inputs (including expanded BF16 values) are FP32;
// use double for comparison with the device and float to chain single steps.
template <typename Real>
Result<Real> Run(const LiteRtNvidiaMamba2BlockShape& s,
                 const LiteRtNvidiaMamba2BlockWeights& w, const float* projected,
                 const float* valid, const float* conv_state,
                 const float* ssm_state) {
  const int inner = s.heads * s.head_dim;
  const int channels = inner + 2 * s.groups * s.state_size;
  const int width = inner + channels + s.heads;
  const int history = s.conv_kernel - 1;
  const auto window = [&](int row, int c) -> Real {
    return row < history ? conv_state[row * channels + c]
                         : projected[(row - history) * width + inner + c];
  };
  const auto silu = [](Real v) { return v / (Real{1} + std::exp(-v)); };
  Result<Real> result;
  result.output.resize(s.rows * inner);
  result.ssm_state.assign(ssm_state, ssm_state + inner * s.state_size);
  std::vector<Real> activated(channels);
  int count = 0;
  for (int t = 0; t < s.rows; ++t) {
    const Real mask = valid ? valid[t] : 1;
    count += mask != 0;
    for (int c = 0; c < channels; ++c) {
      Real sum = 0;
      for (int j = 0; j < s.conv_kernel; ++j) {
        sum += window(t + j, c) * w.conv_weight[j * channels + c];
      }
      activated[c] = silu(sum + w.conv_bias[c]) * mask;
    }
    const float* gate = projected + t * width;
    Real* out = result.output.data() + t * inner;
    for (int h = 0; h < s.heads; ++h) {
      const Real z = Real(gate[inner + channels + h]) + w.dt_bias[h];
      Real dt = z > s.softplus_threshold ? z : std::log1p(std::exp(z));
      if (s.flags & kLiteRtNvidiaMamba2ClampMin) dt = std::max<Real>(dt, s.dt_min);
      if (s.flags & kLiteRtNvidiaMamba2ClampMax) dt = std::min<Real>(dt, s.dt_max);
      dt *= mask;
      const Real decay = std::exp(dt * w.a[h]);
      const int group = h / (s.heads / s.groups);
      const Real* b = activated.data() + inner + group * s.state_size;
      const Real* c = b + s.groups * s.state_size;
      for (int p = 0; p < s.head_dim; ++p) {
        const int i = h * s.head_dim + p;
        const Real x = activated[i];
        Real* state = result.ssm_state.data() + i * s.state_size;
        Real y = 0;
        for (int n = 0; n < s.state_size; ++n) {
          state[n] = state[n] * decay + (dt * b[n]) * x;
          y += state[n] * c[n];
        }
        out[i] = (y + w.d[h] * x) * silu(gate[i]);
      }
    }
    const int group_size = inner / s.norm_groups;
    for (int base = 0; base < inner; base += group_size) {
      Real sum = 0;
      for (int i = base; i < base + group_size; ++i) sum += out[i] * out[i];
      const Real inv = Real{1} / std::sqrt(sum / group_size + s.eps);
      for (int i = base; i < base + group_size; ++i) {
        out[i] = w.norm_weight[i] * (out[i] * inv);
      }
    }
  }
  // Only the count chooses the history slice. A hole in a non-prefix mask
  // does not compact the raw rows of the convolution window.
  result.conv_state.reserve(history * channels);
  for (int j = 0; j < history; ++j) {
    for (int c = 0; c < channels; ++c) {
      result.conv_state.push_back(window(count + j, c));
    }
  }
  return result;
}

}  // namespace litert::nvidia::mamba2_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_REFERENCE_H_
