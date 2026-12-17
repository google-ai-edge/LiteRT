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

#include "tensor/models/common/testing/logit_matchers.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::tensor::models::common::testing {

AllCloseReport CompareAllClose(absl::Span<const float> actual,
                               absl::Span<const float> expected,
                               LogitTolerance tolerance) {
  AllCloseReport report;
  float worst_excess = -std::numeric_limits<float>::infinity();
  const size_t n = std::min(actual.size(), expected.size());
  for (size_t i = 0; i < n; ++i) {
    const float tol = tolerance.atol + tolerance.rtol * std::fabs(expected[i]);
    const float err = std::fabs(actual[i] - expected[i]);
    report.max_err = std::max(report.max_err, err);
    report.max_expected = std::max(report.max_expected, std::fabs(expected[i]));
    if (!(err <= tol)) {
      ++report.num_bad;
      const float excess =
          std::isnan(err) ? std::numeric_limits<float>::infinity() : err - tol;
      if (excess > worst_excess) {
        worst_excess = excess;
        report.worst = i;
      }
    }
  }
  return report;
}

void ExpectAllClose(absl::Span<const float> actual,
                    absl::Span<const float> expected, LogitTolerance tolerance,
                    absl::string_view label) {
  ASSERT_EQ(actual.size(), expected.size()) << label;
  const AllCloseReport report = CompareAllClose(actual, expected, tolerance);
  EXPECT_EQ(report.num_bad, 0u)
      << label << (label.empty() ? "" : ": ") << report.num_bad << " of "
      << actual.size() << " values differ (atol=" << tolerance.atol
      << ", rtol=" << tolerance.rtol << ", max |err|=" << report.max_err
      << ", max |expected|=" << report.max_expected << "); worst at "
      << report.worst << ": " << actual[report.worst] << " vs "
      << expected[report.worst];
}

}  // namespace litert::tensor::models::common::testing
