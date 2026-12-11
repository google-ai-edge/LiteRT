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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_GPU_LOGITS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_GPU_LOGITS_H_

// Host-side selection of the logits a GPU forward pass returns (all positions,
// the last one, or only its greedy token) from a `[rows, channels]` logits
// tensor read back from the device.

#include <cstddef>
#include <limits>

#include "tensor/models/common/decoder_forward_pass.h"

namespace litert::tensor::models::common {

// Memory layout of a `[rows, channels]` logits tensor read back from the GPU.
enum class GpuLogitsLayout {
  // Element (r, c) at `r * channels + c`.
  kRowMajor,
  // ML Drift's 4-channel slices of a BHWC tensor with `W = rows`: element
  // (r, c) at `((c / 4) * rows + r) * 4 + c % 4`. Same as `kRowMajor` when
  // `rows == 1`.
  kChannelSlices,
};

namespace gpu_logits_internal {

template <typename T, typename IndexFn>
int ArgMaxRow(const T* src, int row, int channels, IndexFn index) {
  // First index on ties, skipping NaNs so a leading NaN does not mask a later
  // finite peak (matching the OpenCL / Metal `lrt_argmax_*` kernels).
  int best_index = channels;
  float best_value = -std::numeric_limits<float>::infinity();
  for (int c = 0; c < channels; ++c) {
    const float value = static_cast<float>(src[index(row, c)]);
    if (value > best_value || (value == best_value && c < best_index)) {
      best_value = value;
      best_index = c;
    }
  }
  return best_index < channels ? best_index : 0;
}

template <typename T, typename IndexFn>
void SelectLogits(const T* src, int rows, int channels,
                  bool last_token_logits_only, bool sample_argmax_only,
                  IndexFn index, ForwardOutputs* outputs) {
  const int last_row = rows - 1;
  if (sample_argmax_only) {
    if (last_token_logits_only) {
      outputs->sampled_tokens.clear();
      outputs->sampled_token = ArgMaxRow(src, last_row, channels, index);
    } else {
      outputs->sampled_tokens.resize(rows);
      for (int r = 0; r < rows; ++r) {
        outputs->sampled_tokens[r] = ArgMaxRow(src, r, channels, index);
      }
      if (!outputs->sampled_tokens.empty()) {
        outputs->sampled_token = outputs->sampled_tokens.back();
      }
    }
    return;
  }
  const int first_row = last_token_logits_only ? last_row : 0;
  outputs->logits.resize(static_cast<size_t>(rows - first_row) * channels);
  float* dst = outputs->logits.data();
  for (int r = first_row; r < rows; ++r) {
    for (int c = 0; c < channels; ++c) {
      *dst++ = static_cast<float>(src[index(r, c)]);
    }
  }
}

}  // namespace gpu_logits_internal

// Fills `outputs` from the host copy `src` of a `[rows, channels]` logits
// tensor (`rows >= 1`) stored in `layout`, with values of type `T` (`float`
// or a half type convertible to `float`):
//   * `sample_argmax_only`: `sampled_token` is the argmax of the last row, and
//     when `last_token_logits_only` is false `sampled_tokens` holds the argmax
//     for every row `[0, rows)`;
//   * otherwise `logits` holds the last row when `last_token_logits_only`,
//     else every row, row-major.
template <typename T>
void SelectGpuLogits(const T* src, GpuLogitsLayout layout, int rows,
                     int channels, bool last_token_logits_only,
                     bool sample_argmax_only, ForwardOutputs* outputs) {
  if (layout == GpuLogitsLayout::kRowMajor || rows == 1) {
    gpu_logits_internal::SelectLogits(
        src, rows, channels, last_token_logits_only, sample_argmax_only,
        [channels](int r, int c) {
          return static_cast<size_t>(r) * channels + c;
        },
        outputs);
    return;
  }
  gpu_logits_internal::SelectLogits(
      src, rows, channels, last_token_logits_only, sample_argmax_only,
      [rows](int r, int c) {
        return (static_cast<size_t>(c >> 2) * rows + r) * 4 + (c & 3);
      },
      outputs);
}

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_GPU_LOGITS_H_
