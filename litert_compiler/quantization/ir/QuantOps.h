/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_QUANTIZATION_IR_QUANTOPS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_QUANTIZATION_IR_QUANTOPS_H_

#include "llvm/Support/MathExtras.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "litert_compiler/quantization/ir/QuantOpsDialect.h.inc"
#define GET_OP_CLASSES

#include "litert_compiler/quantization/ir/QuantOps.h.inc"

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_QUANTIZATION_IR_QUANTOPS_H_
