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

#ifndef LITERT_ML_DRIFT_DELEGATE_COMPOSITE_DECODE_RESHAPES_TEST_GRAPH_H_
#define LITERT_ML_DRIFT_DELEGATE_COMPOSITE_DECODE_RESHAPES_TEST_GRAPH_H_

#include <initializer_list>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_transformations.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/delegate_options.h"

namespace litert::ml_drift::testing {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::Value;

enum class Pattern { kGate, kGateFirst, kSlice, kTopK, kTopKWithNeg };

struct DecodeGraph {
  ::ml_drift::GraphFloat32 graph;
  Node* candidate;
  Value* intermediate;
  Value* result;

  Value* Tensor(BHWC shape, DataType type = DataType::kFloat32) {
    auto* v = graph.NewValue();
    v->tensor.shape = shape;
    v->tensor.type = type;
    return v;
  }

  Node* Add(OperationType type, std::initializer_list<Value*> inputs,
            std::initializer_list<Value*> outputs) {
    auto* n = graph.NewNode();
    n->operation.type = ToString(type);
    for (auto* v : inputs) graph.AddConsumer(n->id, v->id);
    for (auto* v : outputs) graph.SetProducer(n->id, v->id);
    return n;
  }

  Value* Computed(BHWC shape) {
    auto* in = Tensor(shape);
    auto* out = Tensor(shape);
    Add(OperationType::kNeg, {in}, {out});
    return out;
  }

  Node* Reshape(Value* src, Value* dst) {
    auto* n = Add(OperationType::kReshape, {src}, {dst});
    n->operation.attributes = ::ml_drift::ReshapeAttributes{dst->tensor.shape};
    return n;
  }

  explicit DecodeGraph(Pattern pattern, int offset = 0, int streams = 4) {
    if (pattern == Pattern::kSlice) {
      auto* x = Computed(BHWC(1, 1, 1, 640));
      intermediate = Tensor(BHWC(1, 1, 1, 512));
      result = Tensor(BHWC(1, 1, 4, 128));
      candidate = Add(OperationType::kSlice, {x}, {intermediate});
      candidate->operation.attributes = ::ml_drift::SliceAttributes{
          BHWC(0, 0, 0, offset), BHWC(1, 1, 1, offset + 512), BHWC(1, 1, 1, 1)};
      Reshape(intermediate, result);
      auto* norm = Add(OperationType::kRmsNorm, {result},
                       {Tensor(result->tensor.shape)});
      norm->operation.attributes = ::ml_drift::RmsNormAttributes{1e-6f};
    } else if (pattern == Pattern::kTopKWithNeg) {
      const BHWC row(1, 1, 1, 8);
      auto* scores = Computed(row);
      intermediate = Tensor(row);
      result = Tensor(row, DataType::kInt32);
      candidate = Add(OperationType::kTopK, {scores}, {intermediate, result});
      candidate->operation.attributes = ::ml_drift::TopKAttributes{8};
      Add(OperationType::kNeg, {intermediate}, {Tensor(row)});
      auto* table = Tensor(row);
      Add(OperationType::kGather, {table, result}, {Tensor(row)})
          ->operation.attributes =
          ::ml_drift::GatherAttributes{::ml_drift::Axis::kChannels};
    } else if (pattern == Pattern::kTopK) {
      auto* x = Tensor(BHWC(1, 1, 1, 256));
      auto* probs = Tensor(x->tensor.shape);
      Add(OperationType::kSoftmax, {x}, {probs})->operation.attributes =
          ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
      intermediate = Tensor(BHWC(1, 1, 1, 8));
      result = Tensor(BHWC(1, 1, 1, 8), DataType::kInt32);
      candidate = Add(OperationType::kTopK, {probs}, {intermediate, result});
      candidate->operation.attributes = ::ml_drift::TopKAttributes{8};
      auto* sum = Tensor(BHWC(1, 1, 1, 1));
      Add(OperationType::kReduceSum, {intermediate}, {sum})
          ->operation.attributes =
          ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
      Add(OperationType::kDiv, {intermediate, sum},
          {Tensor(intermediate->tensor.shape)});
      // A non-elementwise reader, like the expert kernels that consume ids.
      auto* table = Tensor(probs->tensor.shape);
      Add(OperationType::kGather, {table, result},
          {Tensor(result->tensor.shape)})
          ->operation.attributes =
          ::ml_drift::GatherAttributes{::ml_drift::Axis::kChannels};
    } else {
      auto* x = Computed(BHWC(1, 1, 1, 2048));
      auto* g = Computed(BHWC(1, 1, 1, streams));
      intermediate = Tensor(BHWC(1, 1, streams, 1));
      Reshape(g, intermediate);
      result = Tensor(BHWC(1, 1, streams, 2048));
      candidate = pattern == Pattern::kGateFirst
                      ? Add(OperationType::kMul, {intermediate, x}, {result})
                      : Add(OperationType::kMul, {x, intermediate}, {result});
      auto* h = Tensor(result->tensor.shape);
      Add(OperationType::kAdd, {h, result}, {Tensor(result->tensor.shape)});
    }
  }

  absl::Status Lower(bool patch, const ::ml_drift::GpuInfo& gpu,
                     const ::ml_drift::CreateGpuModelInfo& info,
                     ::ml_drift::GpuModel* model) {
    CustomTransformationsContext context;
    if (patch) context.gpu_info = &gpu;
    ABSL_RETURN_IF_ERROR(
        ApplyCustomTransformations(&graph, MlDriftDelegateOptions{}, context));
    LiteRtOpSelector selector(&info, &gpu);
    return ::ml_drift::GraphToGpuModel(graph, info, gpu, model, &selector);
  }
};
}  // namespace litert::ml_drift::testing

#endif  // LITERT_ML_DRIFT_DELEGATE_COMPOSITE_DECODE_RESHAPES_TEST_GRAPH_H_
