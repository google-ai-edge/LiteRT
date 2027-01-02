// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_UTILS_QNN_VALIDATION_TEST_UTILS_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_UTILS_QNN_VALIDATION_TEST_UTILS_H_

#include <string>
#include <utility>

#include <gtest/gtest.h>
#include "absl/strings/match.h"  // from @com_google_absl

namespace litert::qnn {

inline constexpr char kUnsupportedHtpFp16Message[] =
    "The SocModel doesn't support FP16";

template <typename Result>
struct QnnValidationResult {
  Result result;
  std::string log;

  bool ReportsUnsupportedFp16() const {
    return absl::StrContains(log, kUnsupportedHtpFp16Message);
  }
};

template <typename Validate>
auto CaptureQnnValidation(Validate validate) {
  ::testing::internal::CaptureStdout();
  auto result = validate();
  std::string log = ::testing::internal::GetCapturedStdout();
  return QnnValidationResult<decltype(result)>{result, std::move(log)};
}

}  // namespace litert::qnn

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_UTILS_QNN_VALIDATION_TEST_UTILS_H_
