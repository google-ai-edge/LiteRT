/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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
#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_STABLEHLO_TRANSFORMS_LEGALIZE_HLO_CONVERSIONS_PAD_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_STABLEHLO_TRANSFORMS_LEGALIZE_HLO_CONVERSIONS_PAD_H_

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::litert_compiler {

// Patterns to legalize stablehlo.pad to TFL
//
// Prefers tfl.pad over tfl.padv2 when it can be asserted that the pad
// values are zero.
//
// Matches: stablehlo.pad
//  padding_high/low: all positive or zero
//. interior_padding: all zero
//
// Emits: tfl.pad, tfl.padv2
void PopulatePadPatterns(MLIRContext* ctx, RewritePatternSet& patterns,
                         ConversionTarget& target);

}  // namespace mlir::litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_STABLEHLO_TRANSFORMS_LEGALIZE_HLO_CONVERSIONS_PAD_H_
