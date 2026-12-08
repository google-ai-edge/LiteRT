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

#include "ml_drift_delegate/delegate/composite/outer_product_add.h"

#include <any>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::Value;

// A reshape with one input and one output whose new_shape is its output's
// shape.
bool IsPlainReshape(const GraphFloat32& graph, const Node* node) {
  if (node == nullptr ||
      node->operation.type != ToString(OperationType::kReshape)) {
    return false;
  }
  const auto* attr =
      std::any_cast<ReshapeAttributes>(&node->operation.attributes);
  if (attr == nullptr || graph.FindInputs(node->id).size() != 1) return false;
  const auto outputs = graph.FindOutputs(node->id);
  return outputs.size() == 1 && attr->new_shape == outputs[0]->tensor.shape;
}

// An elementwise op of `type` on two graph values (no constant operand).
bool IsTwoValueOp(const GraphFloat32& graph, const Node* node,
                  OperationType type) {
  if (node == nullptr || node->operation.type != ToString(type)) return false;
  if (graph.FindInputs(node->id).size() != 2 ||
      graph.FindOutputs(node->id).size() != 1) {
    return false;
  }
  const std::any& attributes = node->operation.attributes;
  if (!attributes.has_value()) return true;
  const auto* attr = std::any_cast<ElementwiseAttributes>(&attributes);
  return attr != nullptr && std::holds_alternative<std::monostate>(attr->param);
}

bool IsPlainFloat(const Value* value, DataType type) {
  return value->tensor.type == type && !value->quant_params.has_value() &&
         (type == DataType::kFloat32 || type == DataType::kFloat16);
}

// Neither a graph output nor a variable input (which the GPU model also
// exports).
bool IsNotExported(const GraphFloat32& graph, const Value* value) {
  return !graph.IsGraphOutput(value->id) && !value->tensor.is_variable_input;
}

// A value with one consumer that is not exported, so it can be removed.
bool IsInternal(const GraphFloat32& graph, const Value* value) {
  return IsNotExported(graph, value) &&
         graph.FindConsumers(value->id).size() == 1;
}

// A value made by a node of the graph and not exported. The fused node reads x
// and g later than the reshapes did, and it needs h, x and g to be stored in
// the same type and layout. A graph input can be updated in place by another
// node or have its own descriptor, and an exported value can keep a wider type
// than the internal values, so h, x and g must each be such a value.
bool IsComputedInGraph(const GraphFloat32& graph, const Value* value) {
  return graph.FindProducer(value->id) != nullptr &&
         IsNotExported(graph, value);
}

// out, h [T, 1, S, C]; x [1, H, W, C] and g [1, H, W, S] with H * W = T (in
// BHWC order, as the GPU delegate maps [T, S, C], [1, T, C] and [1, T, S]).
bool IsOuterProductAddShape(const BHWC& out, const BHWC& h, const BHWC& x,
                            const BHWC& g) {
  if (out.b <= 0 || out.h != 1 || out.w <= 0 || out.c <= 0 ||
      out.c % 4 != 0 || h != out) {
    return false;
  }
  if (x.b != 1 || x.h <= 0 || x.w <= 0 || x.c != out.c) return false;
  if (g.b != 1 || g.h != x.h || g.w != x.w || g.c != out.w) return false;
  return int64_t{x.h} * x.w == out.b;
}

// out[t, s, c] = h[t, s, c] + x[t, c] * g[t, s]. Reads and computes in the
// tensors' type and writes as the MUL with a linked ADD does in ML Drift's
// elementwise kernels (one thread per output slice, batch in the X axis).
std::string GetKernelCode(const TensorDescriptor& h_desc,
                          const TensorDescriptor& x_desc,
                          const TensorDescriptor& g_desc,
                          const TensorDescriptor& dst_desc) {
  std::string c = "MAIN_FUNCTION($0) {\n";
  if (dst_desc.HasAxis(Axis::kBatch)) {
    c += "  int linear_id = ucl::GetGlobalId<0>();\n";
    c += "  int X = linear_id / args.dst_tensor.Batch();\n";
    c += "  int B = linear_id % args.dst_tensor.Batch();\n";
    c += "  args.dst_tensor.SetBatchRef(B);\n";
  } else {
    c += "  int X = ucl::GetGlobalId<0>();\n";
    c += "  int B = 0;\n";
  }
  c += R"(  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height() ||
      S >= args.dst_tensor.Slices()) {
    return;
  }
  int t = B * args.dst_tensor.Height() + Y;
  int t_x = t % args.x_tensor.Width();
  int t_y = t / args.x_tensor.Width();
)";
  c += "  args.h_tensor::type h = args.h_tensor.Read(X, Y, S";
  c += h_desc.HasAxis(Axis::kBatch) ? ", B);\n" : ");\n";
  c += "  args.x_tensor::type x = args.x_tensor.Read(t_x, t_y, S";
  c += x_desc.HasAxis(Axis::kBatch) ? ", 0);\n" : ");\n";
  c += "  args.g_tensor::type g = args.g_tensor.Read(t_x, t_y, X / 4";
  c += g_desc.HasAxis(Axis::kBatch) ? ", 0);\n" : ");\n";
  c += R"(  int lane = X % 4;
  if (lane == 1) {
    g.x = g.y;
  } else if (lane == 2) {
    g.x = g.z;
  } else if (lane == 3) {
    g.x = g.w;
  }
  g.y = g.x;
  g.z = g.x;
  g.w = g.x;
  args.dst_tensor::type result;
  result = x * g;
  result = result + h;
  args.dst_tensor.Write(result, X, Y, S);
}
)";
  return c;
}

std::unique_ptr<::ml_drift::GPUOperation> CreateOuterProductAddOp(
    const TensorDescriptor& h_desc, const TensorDescriptor& x_desc,
    const TensorDescriptor& g_desc, const TensorDescriptor& dst_desc,
    const BHWC& dst_shape) {
  ::ml_drift::GPUOperation op;
  op.AddSrcTensor("h_tensor", h_desc);
  op.AddSrcTensor("x_tensor", x_desc);
  op.AddSrcTensor("g_tensor", g_desc);
  op.AddDstTensor("dst_tensor", dst_desc);
  op.tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  op.code_ = GetKernelCode(h_desc, x_desc, g_desc, dst_desc);
  // One multiply and one add per element, as the MUL and ADD count them.
  op.flops_ = dst_shape.DimensionsProduct() * 2;
  return std::make_unique<::ml_drift::GPUOperation>(std::move(op));
}

}  // namespace

absl::Status FuseOuterProductAdd(GraphFloat32* graph) {
  if (graph == nullptr) return absl::OkStatus();

  std::vector<::ml_drift::NodeId> add_ids;
  for (Node* node : graph->nodes()) {
    if (IsTwoValueOp(*graph, node, OperationType::kAdd)) {
      add_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId add_id : add_ids) {
    Node* add = graph->GetNode(add_id);
    if (!IsTwoValueOp(*graph, add, OperationType::kAdd)) continue;
    const auto add_inputs = graph->FindInputs(add->id);
    Value* out = graph->FindOutputs(add->id)[0];
    if (!IsNotExported(*graph, out)) continue;

    Node* mul = nullptr;
    Node* x_reshape = nullptr;
    Node* g_reshape = nullptr;
    Value* h = nullptr;
    Value* m = nullptr;
    Value* x = nullptr;
    Value* g = nullptr;
    Value* x_rows = nullptr;
    Value* g_rows = nullptr;
    for (int i = 0; i < 2 && mul == nullptr; ++i) {
      Value* m_candidate = add_inputs[i];
      Value* h_candidate = add_inputs[1 - i];
      if (!IsInternal(*graph, m_candidate)) continue;
      Node* mul_candidate = graph->FindProducer(m_candidate->id);
      if (!IsTwoValueOp(*graph, mul_candidate, OperationType::kMul)) continue;
      const auto mul_inputs = graph->FindInputs(mul_candidate->id);
      for (int j = 0; j < 2; ++j) {
        Value* xr = mul_inputs[j];
        Value* gr = mul_inputs[1 - j];
        if (xr == gr || !IsInternal(*graph, xr) || !IsInternal(*graph, gr)) {
          continue;
        }
        Node* xr_node = graph->FindProducer(xr->id);
        Node* gr_node = graph->FindProducer(gr->id);
        if (!IsPlainReshape(*graph, xr_node) ||
            !IsPlainReshape(*graph, gr_node)) {
          continue;
        }
        Value* x_candidate = graph->FindInputs(xr_node->id)[0];
        Value* g_candidate = graph->FindInputs(gr_node->id)[0];
        const BHWC& os = out->tensor.shape;
        if (!IsOuterProductAddShape(os, h_candidate->tensor.shape,
                                    x_candidate->tensor.shape,
                                    g_candidate->tensor.shape) ||
            m_candidate->tensor.shape != os ||
            xr->tensor.shape != BHWC(os.b, 1, 1, os.c) ||
            gr->tensor.shape != BHWC(os.b, 1, os.w, 1)) {
          continue;
        }
        // The fused node takes h, x and g as three distinct inputs.
        if (h_candidate == x_candidate || h_candidate == g_candidate ||
            x_candidate == g_candidate) {
          continue;
        }
        if (!IsComputedInGraph(*graph, h_candidate) ||
            !IsComputedInGraph(*graph, x_candidate) ||
            !IsComputedInGraph(*graph, g_candidate)) {
          continue;
        }
        const DataType type = out->tensor.type;
        if (!IsPlainFloat(out, type) || !IsPlainFloat(h_candidate, type) ||
            !IsPlainFloat(m_candidate, type) || !IsPlainFloat(xr, type) ||
            !IsPlainFloat(gr, type) || !IsPlainFloat(x_candidate, type) ||
            !IsPlainFloat(g_candidate, type)) {
          continue;
        }
        mul = mul_candidate;
        x_reshape = xr_node;
        g_reshape = gr_node;
        h = h_candidate;
        m = m_candidate;
        x = x_candidate;
        g = g_candidate;
        x_rows = xr;
        g_rows = gr;
        break;
      }
    }
    if (mul == nullptr || x_reshape == nullptr || g_reshape == nullptr ||
        h == nullptr || m == nullptr || x == nullptr || g == nullptr ||
        x_rows == nullptr || g_rows == nullptr) {
      continue;
    }

    Node* fused = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(add->id, &fused));
    fused->operation.type = kOuterProductAddType;
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(add->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(mul->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(x_reshape->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(g_reshape->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(m->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(x_rows->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(g_rows->id));
    graph->AddConsumer(fused->id, h->id);
    graph->AddConsumer(fused->id, x->id);
    graph->AddConsumer(fused->id, g->id);
    graph->SetProducer(fused->id, out->id);
  }
  return absl::OkStatus();
}

absl::Status CreateOuterProductAddFromNode(
    const std::vector<Value*>& inputs, const std::vector<Value*>& outputs,
    const Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  if (inputs.size() != 3 || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "outer_product_add expects three inputs and one output.");
  }
  ABSL_ASSIGN_OR_RETURN(auto h, model_builder->GetTensor(inputs[0]->id));
  ABSL_ASSIGN_OR_RETURN(auto x, model_builder->GetTensor(inputs[1]->id));
  ABSL_ASSIGN_OR_RETURN(auto g, model_builder->GetTensor(inputs[2]->id));
  const BHWC dst_shape = outputs[0]->tensor.shape;
  if (!IsOuterProductAddShape(dst_shape, h.tensor_desc.GetBHWCShape(),
                              x.tensor_desc.GetBHWCShape(),
                              g.tensor_desc.GetBHWCShape())) {
    return absl::InvalidArgumentError(
        "outer_product_add: input and output shapes do not match.");
  }
  const DataType type = h.tensor_desc.GetDataType();
  if (x.tensor_desc.GetDataType() != type ||
      g.tensor_desc.GetDataType() != type) {
    return absl::InvalidArgumentError(
        "outer_product_add: inputs have different data types.");
  }
  auto dst = model_builder->AddTensor(dst_shape, type);
  model_builder->AddGpuOperation(
      {h, x, g}, {dst},
      CreateOuterProductAddOp(h.tensor_desc, x.tensor_desc, g.tensor_desc,
                              dst.tensor_desc, dst_shape),
      "outer_product_add");
  return model_builder->UpdateOutputTensor(dst, outputs[0]->id);
}

}  // namespace litert::ml_drift
