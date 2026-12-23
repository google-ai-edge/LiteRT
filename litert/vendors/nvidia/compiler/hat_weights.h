// Copyright 2026 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_HAT_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_HAT_WEIGHTS_H_

#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// Hat weights: the weights max(c1 - |x - c2|, 0) by which a graph interpolates
// linearly between the entries of a table, x a source coordinate computed at
// run time and c2 the constant coordinates of the entries. A vision encoder
// that resizes its position embeddings in the graph computes them so, once
// for each axis of the image.
//
// The default partition policy leaves ABS ops on the CPU: other models hold
// ABS ops that keep their place. An ABS left there cuts the ops between the
// weights of two axes off from the rest of the graph, an island too small to
// keep, and the graph into two engines around it. IsHatWeightAbs names the
// ABS ops that the policy takes instead.
//
// A plain predicate over the graph, without TensorRT, so that a host test
// holds it.
namespace litert::nvidia {

// Whether `op` is the ABS of a hat weight c1 - |x - c2|: an ABS between
// FLOAT32 tensors, of the SUB of a tensor computed at run time and a constant
// (in either order), whose one reader is a SUB that takes it from a constant.
inline bool IsHatWeightAbs(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeTflAbs || op.Inputs().size() != 1 ||
      op.Outputs().size() != 1) {
    return false;
  }
  const auto distance = op.Inputs()[0];
  const auto magnitude = op.Outputs()[0];
  if (distance.ElementType() != litert::ElementType::Float32 ||
      magnitude.ElementType() != litert::ElementType::Float32 ||
      distance.IsSubgraphInput() || distance.HasWeights()) {
    return false;
  }
  const auto difference = distance.GetDefiningOp();
  if (!difference || difference->Code() != kLiteRtOpCodeTflSub ||
      difference->Inputs().size() != 2 ||
      difference->Inputs()[0].HasWeights() ==
          difference->Inputs()[1].HasWeights()) {
    return false;
  }
  const auto readers = magnitude.Uses();
  if (readers.size() != 1 || readers[0].user.Code() != kLiteRtOpCodeTflSub) {
    return false;
  }
  const auto hat = readers[0].user.Inputs();
  return hat.size() == 2 && hat[0].HasWeights() &&
         hat[1].Get() == magnitude.Get();
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_HAT_WEIGHTS_H_
