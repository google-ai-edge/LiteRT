// Copyright 2026 The LiteRT Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
// <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_ARM_VULKAN_ML_COMPILER_EXTENDED_OPS_H_
#define ODML_LITERT_LITERT_VENDORS_ARM_VULKAN_ML_COMPILER_EXTENDED_OPS_H_

#include <string>
#include <vector>

#include "litert/vendors/arm_vulkan_ml/compiler/operation.h"

namespace litert::arm_vulkan_ml {

// Validates and populates `plan` for an extended-route operator, or populates
// `reason` on failure.
bool AnalyzeExtendedOperation(const Op& op, OperationPlan& plan,
                              std::string& reason);

// Emits TOSA instructions for a validated extended-route `OperationPlan`.
tfsc::tosa::ResId EmitExtendedOperation(
    tfsc::tosa::Graph& graph, const std::vector<tfsc::tosa::ResId>& inputs,
    const OperationPlan& plan, GraphConstantPool& constants);

}  // namespace litert::arm_vulkan_ml
#endif  // ODML_LITERT_LITERT_VENDORS_ARM_VULKAN_ML_COMPILER_EXTENDED_OPS_H_
