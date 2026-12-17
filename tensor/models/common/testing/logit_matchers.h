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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_LOGIT_MATCHERS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_LOGIT_MATCHERS_H_

// Element-wise closeness checks for logit vectors shared by the model tests
// under `tensor/models/`, so every backend and golden comparison reports
// mismatches the same way (count, max error, and the worst offender).

#include <cstddef>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::tensor::models::common::testing {

// |actual - expected| <= atol + rtol * |expected|, element-wise.
struct LogitTolerance {
  float atol = 1e-4f;
  float rtol = 1e-4f;
  // Rows whose golden top-1 minus top-2 logit margin exceeds this also have to
  // agree on the greedy token (`ExpectLogitRowsClose`). Negative: `2 * atol`,
  // where the element-wise check already implies agreement, so the argmax
  // check adds nothing; set it lower than `2 * atol` for fixtures with a wide
  // `atol` (quantized GPU modes) to pin greedy decoding independently of the
  // logit tolerance.
  float argmax_min_margin = -1.0f;
};

// Result of comparing two equally sized vectors under a `LogitTolerance`.
struct AllCloseReport {
  // Elements outside the tolerance (NaNs count).
  size_t num_bad = 0;
  // Index of the element that exceeds its tolerance by the most (NaN wins);
  // 0 when `num_bad == 0`.
  size_t worst = 0;
  float max_err = 0.0f;
  float max_expected = 0.0f;
};

// Compares the first `min(actual.size(), expected.size())` elements; callers
// that require equal sizes check that themselves (`ExpectAllClose` does).
AllCloseReport CompareAllClose(absl::Span<const float> actual,
                               absl::Span<const float> expected,
                               LogitTolerance tolerance);

// Expects `actual` and `expected` to have the same size and every element to
// be within `tolerance` (NaNs fail), reporting the counts of `CompareAllClose`
// and the worst offender. `label` prefixes the failure message.
void ExpectAllClose(absl::Span<const float> actual,
                    absl::Span<const float> expected, LogitTolerance tolerance,
                    absl::string_view label = "");
inline void ExpectAllClose(absl::Span<const float> actual,
                           absl::Span<const float> expected, float atol,
                           float rtol, absl::string_view label = "") {
  ExpectAllClose(actual, expected, LogitTolerance{.atol = atol, .rtol = rtol},
                 label);
}

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_LOGIT_MATCHERS_H_
