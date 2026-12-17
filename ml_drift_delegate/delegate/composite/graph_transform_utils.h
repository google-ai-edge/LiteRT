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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_GRAPH_TRANSFORM_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_GRAPH_TRANSFORM_UTILS_H_

#include <any>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift

namespace litert::ml_drift {

// Cached canonical operation-type strings shared across graph transformation
// passes to avoid repeated `ToString(OperationType)` heap allocations.
struct CommonOpNames {
  std::string add;
  std::string batched_matmul;
  std::string concat;
  std::string constant;
  std::string copy;
  std::string div;
  std::string floor_mod;
  std::string maximum;
  std::string minimum;
  std::string mul;
  std::string select_v2;
  std::string slice;
  std::string softmax;
  std::string sub;
  std::string tanh;
  std::string transpose;
};

// Returns process-wide cached canonical names for common ML Drift operations.
const CommonOpNames& GetCommonOpNames();

// Extracts a scalar float value from a single-element FP32 or FP16
// `ConstTensorAttributes`. Returns `std::nullopt` otherwise.
std::optional<float> GetScalarFloatFromConstAttr(const std::any& attr_any);

// Extracts a scalar int32 value from a single-element `ConstTensorAttributes`.
// Returns `std::nullopt` otherwise.
std::optional<int> GetScalarIntFromConstAttr(const std::any& attr_any);

// Extracts a scalar float parameter from `ElementwiseAttributes::param`.
// Returns `std::nullopt` if `attr_any` does not hold a float scalar.
std::optional<float> GetScalarFloatFromElementwiseAttr(
    const std::any& attr_any);

// Extracts a scalar int parameter from `ElementwiseAttributes::param`,
// accepting `int`, in-range `unsigned int`, or finite exact-integer `float`
// values within `[INT_MIN, INT_MAX]`. Returns `std::nullopt` on overflow or
// type mismatch.
std::optional<int> GetScalarIntFromElementwiseAttr(const std::any& attr_any);

// Returns true iff `attr_any` holds a `SliceAttributes` with `starts`, `ends`,
// and unit strides `(1, 1, 1, 1)`.
bool IsUnitStrideSlice(const std::any& attr_any, const ::ml_drift::BHWC& starts,
                       const ::ml_drift::BHWC& ends);

// Returns true iff `attr_any` holds a `ConcatAttributes` along `axis`.
bool IsConcatOnAxis(const std::any& attr_any, ::ml_drift::Axis axis);

// Returns true iff `attr_any` holds a `TransposeAttributes` swapping the last
// two BHWC dimensions (`perm == (0, 1, 3, 2)`).
bool IsSwapLastTwoDimsTranspose(const std::any& attr_any);

// Walks backward through any chain of single-input `kCopy` nodes in `graph`
// and returns the underlying source value (or `value` if null or not a copy).
::ml_drift::Value* PeelCopy(const ::ml_drift::GraphFloat32* graph,
                            ::ml_drift::Value* value);

// Returns true iff `value` is non-null, is not in `orig_graph_outputs`, and
// has exactly one consumer in `graph`.
bool IsSingleUseInternal(
    const ::ml_drift::GraphFloat32* graph, const ::ml_drift::Value* value,
    const absl::flat_hash_set<::ml_drift::ValueId>& orig_graph_outputs);

// Checks whether `node` computes `op_type(runtime_input, expected_const)`
// where `expected_const` is either embedded in `ElementwiseAttributes::param`
// or supplied as a single-element int32 `kConstant` operand. When
// `require_first_runtime` is true (for non-commutative ops like `kFloorMod`),
// requires the runtime tensor to be the first operand. Returns the runtime
// input value on match, or `nullptr` otherwise.
::ml_drift::Value* MatchElementwiseIntConst(
    const ::ml_drift::GraphFloat32* graph, const ::ml_drift::Node* node,
    ::ml_drift::OperationType op_type, int expected_const,
    bool require_first_runtime);

// Safely prunes dead producer nodes and their internal output values reachable
// backward from `worklist`, using a fixed-point safety check so pruning
// preserves `orig_graph_outputs`, surviving multi-output producers, and never
// exposes an internal output of a still-live producer as a consumer-less
// `GraphFloat32::outputs()` entry.
absl::Status PruneDeadNodes(
    ::ml_drift::GraphFloat32* graph, std::vector<::ml_drift::ValueId> worklist,
    const absl::flat_hash_set<::ml_drift::ValueId>& orig_graph_outputs);

namespace ir {

// Walks backward through any chain of single-input `kCopy` ops in `model` and
// returns the underlying source tensor ID. Returns `tensor_id` unchanged if
// `model` is null or `tensor_id` does not refer to a live tensor.
::ml_drift::ir::IrTensorId PeelCopy(const ::ml_drift::ir::IrModel* model,
                                    ::ml_drift::ir::IrTensorId tensor_id);

// Returns true iff `tensor_id` refers to a live tensor in `model` that is not
// in `orig_graph_outputs` and has exactly one consumer op.
bool IsSingleUseInternal(
    const ::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrTensorId tensor_id,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs);

// Checks whether `op` computes `op_type(runtime_input, expected_const)` in
// `model`, mirroring the `GraphFloat32` overload above. Returns the runtime
// input tensor ID on match, or `std::nullopt` otherwise.
std::optional<::ml_drift::ir::IrTensorId> MatchElementwiseIntConst(
    const ::ml_drift::ir::IrModel* model, const ::ml_drift::ir::IrOp* op,
    ::ml_drift::OperationType op_type, int expected_const,
    bool require_first_runtime);

// Detaches `op` from its input consumers and output producers and clears its
// inputs, outputs, and attribute so the op slot can be reused in place.
void ClearOpInPlace(::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrOp* op);

// Removes a detached, consumer-less internal tensor from `model` (leaving
// shared constants, graph outputs, and still-connected tensors untouched).
absl::Status DeleteOrphanedTensor(
    ::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrTensorId tensor_id,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs);

// Safely prunes dead producer ops reachable backward from `worklist` in
// `model`. Uses a fixed-point safety check before calling `IrModel::RemoveOp`
// so pruning never leaks outputs of partially-live multi-output producers into
// `model->outputs()`, never tombstones shared constants
// (`buffer_source.is_shared`), and never removes pass-through graph outputs.
absl::Status PruneDeadOps(
    ::ml_drift::ir::IrModel* model,
    std::vector<::ml_drift::ir::IrTensorId> worklist,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs);

}  // namespace ir
}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_GRAPH_TRANSFORM_UTILS_H_
