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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_MOE_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_MOE_REFERENCE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

namespace litert::nvidia::lut {

// CPU oracle for a validated bank. This is scalar FP32 math, not a simulation
// of CUDA reductions. On either backend, changing the set or order of passes
// must preserve the bits produced by a single pass on that backend.
struct LutMoeReference {
  int rows;
  int top_k;
  int experts;
  int model_dim;
  int hidden_dim;
  int code_bits;
  int block;
  size_t up_codes;
  size_t up_scales;
  size_t down_codes;
  size_t down_scales;
  bool relu_square;
  float activation_limit = 0;
  const float* up_tensor_scale = nullptr;
  const float* down_tensor_scale = nullptr;

  float Activate(float v) const {
    if (relu_square && activation_limit > 0) {
      v = activation_limit *
          std::tanh(std::clamp(v / activation_limit, -20.0f, 20.0f));
    }
    const float r = std::fmax(v, 0.0f);
    return relu_square ? r * r : r;
  }

  // records[slot] points to a host record. slot_of maps each expert to a
  // slot (-1 skips it); null selects all experts at their own indices.
  // A pass updates only its own [rows * top_k, model_dim] partial rows.
  void Pass(const LiteRtNvidiaLutTables& tables, const float* x,
            const int32_t* top_indices, const float* top_weights,
            const uint8_t* const* records, const int32_t* slot_of,
            float* partial) const {
    std::vector<float> hidden(hidden_dim);
    for (size_t p = 0; p < static_cast<size_t>(rows) * top_k; ++p) {
      const int e = top_indices[p];
      if (e < 0 || e >= experts) continue;
      const int slot = slot_of == nullptr ? e : slot_of[e];
      if (slot < 0) continue;
      const uint8_t* record = records[slot];
      const float up = up_tensor_scale == nullptr ? 1 : up_tensor_scale[e];
      const float down =
          down_tensor_scale == nullptr ? 1 : down_tensor_scale[e];
      for (int h = 0; h < hidden_dim; ++h) {
        hidden[h] = Activate(up * Dot(tables, x + (p / top_k) * model_dim,
                                      record + up_codes, record + up_scales,
                                      h, model_dim));
      }
      for (int d = 0; d < model_dim; ++d) {
        const float sum = Dot(tables, hidden.data(), record + down_codes,
                              record + down_scales, d, hidden_dim);
        partial[p * model_dim + d] = (sum * down) * top_weights[p];
      }
    }
  }

  // Sum in routing order, not pass order. A missing expert never causes a
  // read from an uninitialized partial row.
  void Combine(const int32_t* top_indices, const int32_t* slot_tables,
               int num_tables, const float* partial, float* output) const {
    std::vector<bool> selected(experts, slot_tables == nullptr);
    if (slot_tables != nullptr) {
      for (int t = 0; t < num_tables; ++t) {
        for (int e = 0; e < experts; ++e) {
          if (slot_tables[static_cast<size_t>(t) * experts + e] >= 0) {
            selected[e] = true;
          }
        }
      }
    }
    std::fill_n(output, static_cast<size_t>(rows) * model_dim, 0.0f);
    for (size_t p = 0; p < static_cast<size_t>(rows) * top_k; ++p) {
      const int e = top_indices[p];
      if (e < 0 || e >= experts || !selected[e]) continue;
      for (int d = 0; d < model_dim; ++d) {
        output[(p / top_k) * model_dim + d] += partial[p * model_dim + d];
      }
    }
  }

 private:
  float Dot(const LiteRtNvidiaLutTables& tables, const float* x,
            const uint8_t* codes, const uint8_t* scales, int row,
            int cols) const {
    float sum = 0;
    for (int k = 0; k < cols; ++k) {
      const size_t i = static_cast<size_t>(row) * cols + k;
      const int code = code_bits == 4 ? (codes[i / 2] >> (4 * (i % 2))) & 15
                                     : codes[i];
      const float weight = tables.code[code] * tables.scale[scales[i / block]];
      sum = std::fma(x[k], weight, sum);
    }
    return sum;
  }
};

}  // namespace litert::nvidia::lut

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_MOE_REFERENCE_H_
