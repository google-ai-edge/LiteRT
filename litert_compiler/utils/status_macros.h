/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

// Macros to propagate absl::Status errors, for the code forked from TensorFlow
// that used `TF_RETURN_IF_ERROR` and `TF_ASSIGN_OR_RETURN`.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_STATUS_MACROS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_STATUS_MACROS_H_

#include <utility>  // IWYU pragma: keep

#include "absl/status/status.h"  // from @com_google_absl  // IWYU pragma: keep

// Returns the status of `expr` from the current function if it isn't OK.
#define LITERT_COMPILER_RETURN_IF_ERROR(expr)              \
  do {                                                     \
    const ::absl::Status litert_compiler_status_ = (expr); \
    if (!litert_compiler_status_.ok()) {                   \
      return litert_compiler_status_;                      \
    }                                                      \
  } while (0)

#define LITERT_COMPILER_STATUS_MACROS_CONCAT_INNER(x, y) x##y
#define LITERT_COMPILER_STATUS_MACROS_CONCAT(x, y) \
  LITERT_COMPILER_STATUS_MACROS_CONCAT_INNER(x, y)

#define LITERT_COMPILER_ASSIGN_OR_RETURN_IMPL(statusor, lhs, rexpr) \
  auto statusor = (rexpr);                                          \
  if (!statusor.ok()) {                                             \
    return statusor.status();                                       \
  }                                                                 \
  lhs = std::move(statusor).value()

// Evaluates `rexpr`, which must return an absl::StatusOr. Returns its status
// from the current function if it isn't OK, otherwise assigns its value to
// `lhs`, which may declare a variable (e.g. `auto x`).
#define LITERT_COMPILER_ASSIGN_OR_RETURN(lhs, rexpr)                  \
  LITERT_COMPILER_ASSIGN_OR_RETURN_IMPL(                              \
      LITERT_COMPILER_STATUS_MACROS_CONCAT(litert_compiler_statusor_, \
                                           __LINE__),                 \
      lhs, rexpr)

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_STATUS_MACROS_H_
