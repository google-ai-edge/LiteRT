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
#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_STABLEHLO_TRANSFORMS_LEGALIZE_HLO_CONVERSIONS_REDUCE_WINDOW_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_STABLEHLO_TRANSFORMS_LEGALIZE_HLO_CONVERSIONS_REDUCE_WINDOW_UTIL_H_

#include <cstdint>
#include <optional>

#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/op_util_common.h"
#include "stablehlo/dialect/StablehloOps.h"

// Helpers for working with stablehlo.reduce_window attrs in the mlir api as
// native cc types.

namespace mlir::litert_compiler {

class ReduceWindowView {
 public:
  explicit ReduceWindowView(stablehlo::ReduceWindowOp op);

  llvm::ArrayRef<int64_t> WindowDims() const { return window_dims_; }
  int64_t WindowSize() const { return window_size_; }
  llvm::ArrayRef<int64_t> WindowStrides() const { return window_strides_; }
  llvm::ArrayRef<DimPadding> Paddings() const { return paddings_; }
  llvm::ArrayRef<int64_t> WindowDilations() const { return window_dilations_; }
  llvm::ArrayRef<int64_t> BaseDilations() const { return base_dilations_; }
  int64_t Rank() const { return rank_; }

  std::optional<Layout> GuessLayout() const;

 private:
  int64_t rank_;

  llvm::SmallVector<int64_t, 4> window_dims_;
  llvm::SmallVector<int64_t, 4> window_strides_;
  llvm::SmallVector<int64_t, 4> window_dilations_;

  llvm::SmallVector<DimPadding, 4> paddings_;

  llvm::SmallVector<int64_t, 4> base_dilations_;

  int64_t window_size_;
};

}  // namespace mlir::litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_STABLEHLO_TRANSFORMS_LEGALIZE_HLO_CONVERSIONS_REDUCE_WINDOW_UTIL_H_
