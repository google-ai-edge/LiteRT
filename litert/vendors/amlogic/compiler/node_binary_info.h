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

#ifndef LITERT_VENDORS_AMLOGIC_COMPILER_NODE_BINARY_INFO_H_
#define LITERT_VENDORS_AMLOGIC_COMPILER_NODE_BINARY_INFO_H_

#include "aml_npu/compiler_core/compiler_core_context.h"  // from @aml_npu_nn_runtime
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_op_options.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"

/// @file
/// @module amlogic_compiler
/// @brief Map LiteRT op options into C IR node params (TFLite-aligned
/// values).

namespace aml_compiler_core {
struct FuncTable;
}

/**
 * @brief Map an AmlCompilerStatus error onto the closest LiteRT status.
 */
LiteRtStatus ToLiteRtStatus(AmlCompilerStatus status);

/**
 * @brief Log a failing @p what call and map it to a LiteRT status.
 */
LiteRtStatus CheckIr(AmlCompilerStatus status, const char* what);

/**
 * @brief Map a LiteRT element type onto the numeric TFLite type.
 */
int ToTfLiteType(litert::ElementType element_type);

/**
 * @brief Fill @p t (name/dtype/index/dims/quantization/const data) from
 *        @p tensor through @p api.
 * @param api SDK function table; inject a stub in unit tests.
 */
LiteRtStatus FillAmlogicTensor(const aml_compiler_core::FuncTable* api,
                               AmlTensor t,
                               const litert::compiler::Tensor& tensor,
                               bool copy_const_weights, int aml_index);

/**
 * @brief Parse LiteRT op attributes into @p node via AmlNodeSetParamI/F.
 * @param ctx      Compiler context for option reads (never dereferenced
 *                 through the runtime's internal op structs).
 * @param node     Handle from AmlNodeCreate (Node_type already set).
 * @param op_code  LiteRtOpCode (numeric TFLite BuiltinOperator).
 * @param c_op     LiteRT op handle for option queries.
 */
LiteRtStatus ParseOpParams(const LiteRtCompilerContext* ctx, AmlNode node,
                           int op_code, LiteRtOp c_op);

/**
 * @brief Overload with an injected SDK function table for unit tests.
 */
LiteRtStatus ParseOpParams(const LiteRtCompilerContext* ctx,
                           const aml_compiler_core::FuncTable* api,
                           AmlNode node, int op_code, LiteRtOp c_op);

#endif  // LITERT_VENDORS_AMLOGIC_COMPILER_NODE_BINARY_INFO_H_
