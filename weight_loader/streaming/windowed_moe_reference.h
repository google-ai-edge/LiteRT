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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_MOE_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_MOE_REFERENCE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/packed_expert_codec.h"
#include "weight_loader/streaming/windowed_op_schema.h"

namespace weight_loader::streaming {

namespace reference_internal {

// Rounds a row to symmetric 8-bit steps of its largest magnitude, in place:
// x = round(x / s) * s with s = max|x| / 127 (halves round away from zero).
// A row whose step is not a positive finite float is left as it is: a row of
// zeros, a row so small that the step underflows to zero, and a row with an
// infinite value. A finite value stays finite: where 127 * s rounds up past
// the largest float, the result is the largest magnitude of the row.
inline void QuantizeRowDynamicInt8(float* values, size_t size) {
  float max_abs = 0.0f;
  for (size_t i = 0; i < size; ++i) {
    max_abs = std::max(max_abs, std::fabs(values[i]));
  }
  const float scale = max_abs / 127.0f;
  if (!(scale > 0.0f) || !std::isfinite(scale)) {
    return;
  }
  for (size_t i = 0; i < size; ++i) {
    const float q = std::clamp(std::round(values[i] / scale), -127.0f, 127.0f);
    const float rounded = q * scale;
    values[i] = std::isinf(rounded) ? std::copysign(max_abs, rounded) : rounded;
  }
}

}  // namespace reference_internal

// The reference of `odml.windowed_moe`: per row r, the weighted sum of the K
// experts of that row's window applied to the row,
//
//   z_out[r] = sum_k weights[r][k] *
//              ( SiLU( z_in[r] @ Wg(ids[k])^T ) @ Wd(ids[k])^T )
//   ids = trace[r][0..K), each clamped to [0, E)
//   Wg(e)[f][l] = (gate code(e)[f][l] - zp) * gate_scale(e)[f]     # [F, L]
//   Wd(e)[l][f] = (down code(e)[l][f] - zp) * down_scale(e)[l]     # [L, F]
//   SiLU(x) = x / (1 + exp(-x));  zp = weight_zero_point_offset
//
// evaluated in float32: a product with a row of weights is the sum over its
// columns in ascending order of activation * (code - zp), times the scale of
// the row; the experts are added in slot order. A slot whose weight is zero is
// skipped: its record is not asked for.
//
// With `activation_quant == kDynamicInt8`, z_in[r] and the output of SiLU are
// each rounded to symmetric 8-bit steps before their product.
//
//   record(e)  the record of expert e: a pointer to `layout.record_stride`
//              bytes (const uint8_t*, or anything that converts to it) that
//              stays valid until the next call of `record`
//   z_in       [rows, L]
//   trace      [rows, K + 1], as the router wrote it
//   weights    [rows, K]
//   z_out      [rows, L]; may be z_in
//
// `params` is as ParseWindowedMoe() leaves it (a valid layout), rows >= 1.
template <typename RecordFn>
void WindowedMoeReference(const WindowedMoeParams& params, RecordFn&& record,
                          const float* z_in, const int32_t* trace,
                          const float* weights, float* z_out) {
  const ExpertRecordLayout& layout = params.layout;
  const size_t latent = layout.latent_dim;
  const size_t ffw = layout.ffw_dim;
  const size_t window = static_cast<size_t>(params.window_size);
  const size_t rows = static_cast<size_t>(params.rows);
  const uint32_t bits = layout.weight_bits;
  const float zero_point = layout.weight_zero_point_offset;
  const size_t gate_row_bytes = layout.gate_row_bytes();
  const size_t down_row_bytes = layout.down_row_bytes();
  const int32_t last_expert = static_cast<int32_t>(layout.num_experts) - 1;
  const bool quantize =
      params.activation_quant == WindowedMoeParams::kDynamicInt8;

  std::vector<float> z(latent);
  std::vector<float> hidden(ffw);
  std::vector<float> codes(std::max(latent, ffw));
  std::vector<float> sum(latent);

  for (size_t r = 0; r < rows; ++r) {
    std::copy(z_in + r * latent, z_in + (r + 1) * latent, z.begin());
    if (quantize) {
      reference_internal::QuantizeRowDynamicInt8(z.data(), latent);
    }
    std::fill(sum.begin(), sum.end(), 0.0f);
    const int32_t* ids = trace + r * (window + 1);
    for (size_t k = 0; k < window; ++k) {
      const float weight = weights[r * window + k];
      if (weight == 0.0f) {
        continue;
      }
      const int32_t expert = std::clamp(ids[k], 0, last_expert);
      const uint8_t* rec = record(static_cast<uint32_t>(expert));
      const uint8_t* gate_packed = rec + layout.gate_packed_offset;
      const uint8_t* down_packed = rec + layout.down_packed_offset;
      const uint8_t* gate_scale = rec + layout.gate_scale_offset;
      const uint8_t* down_scale = rec + layout.down_scale_offset;

      // hidden = SiLU(z @ Wg^T)
      for (size_t f = 0; f < ffw; ++f) {
        DequantizeRow(gate_packed + f * gate_row_bytes, latent, bits,
                      zero_point, 1.0f, codes.data());
        float dot = 0.0f;
        for (size_t l = 0; l < latent; ++l) {
          dot += z[l] * codes[l];
        }
        const float x = dot * LoadFp16Scale(gate_scale, f);
        hidden[f] = x / (1.0f + std::exp(-x));
      }
      if (quantize) {
        reference_internal::QuantizeRowDynamicInt8(hidden.data(), ffw);
      }
      // sum += weight * (hidden @ Wd^T)
      for (size_t l = 0; l < latent; ++l) {
        DequantizeRow(down_packed + l * down_row_bytes, ffw, bits, zero_point,
                      1.0f, codes.data());
        float dot = 0.0f;
        for (size_t f = 0; f < ffw; ++f) {
          dot += hidden[f] * codes[f];
        }
        sum[l] += weight * (dot * LoadFp16Scale(down_scale, l));
      }
    }
    std::copy(sum.begin(), sum.end(), z_out + r * latent);
  }
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_MOE_REFERENCE_H_
