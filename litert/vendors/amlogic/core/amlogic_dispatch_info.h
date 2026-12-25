// Copyright 2026 Amlogic, Inc.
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

#ifndef ODML_LITERT_LITERT_VENDORS_AMLOGIC_CORE_AMLOGIC_DISPATCH_INFO_H_
#define ODML_LITERT_LITERT_VENDORS_AMLOGIC_CORE_AMLOGIC_DISPATCH_INFO_H_

/// @file
/// @brief Per-call metadata shared by the AML plugin and dispatch runtime.
///
/// Not owned by aml_compiler_core. The ADLA binary itself is the single
/// shared bytecode module; this header only describes per-call info.

/**
 * @brief Call-info text. Every compiled call uses this name.
 *
 * Format: "aml_partition_<subgraph_idx>". The index selects a subgraph inside
 * the single shared ADLA bytecode module (byte_code_index is always 0).
 */
inline constexpr char kAmlogicPartitionCallInfoFmt[] = "aml_partition_%d";

/**
 * @brief Parse `kAmlogicPartitionCallInfoFmt`.
 * @param call_info Null-terminated call info from the compiled result.
 * @param[out] subgraph_idx Subgraph index on success.
 * @return false when `call_info` is missing or not exactly that format.
 */
bool ParseAmlogicPartitionCallInfo(const char* call_info, int* subgraph_idx);

#endif  // ODML_LITERT_LITERT_VENDORS_AMLOGIC_CORE_AMLOGIC_DISPATCH_INFO_H_
