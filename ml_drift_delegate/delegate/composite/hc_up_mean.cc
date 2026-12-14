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

#include "ml_drift_delegate/delegate/composite/hc_up_mean.h"

#include <algorithm>
#include <any>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/hc_graph.h"

namespace litert::ml_drift {
namespace {
using absl::StrCat;
using ::ml_drift::AccessType;
using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::BufferDescriptor;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::FullyConnectedInt4Attributes;
using ::ml_drift::FullyConnectedInt8Attributes;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GpuNode;
using ::ml_drift::GPUOperation;
using ::ml_drift::GraphFloat32;
using ::ml_drift::int3;
using ::ml_drift::KernelInfo;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::NodeId;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::ReduceAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::SliceAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorStorageType;
using ::ml_drift::TuningType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using Op = OperationType;

struct Site {
  const Value* updated = nullptr;
  const Value* normalized = nullptr;
  const Value* hidden = nullptr;
  const Value* mean = nullptr;
  // Destination of the stock reduction, including an already-linked ABS.
  const Value* sink = nullptr;
  const Value* gates = nullptr;
  const Value* gated = nullptr;
  NodeId norm, flat, up, rows, reduction;
  const Value* scaled = nullptr;
  NodeId gate_slice;  // Set when gates is present.
  int rank = 0;
  std::set<NodeId> nodes;
};

bool Is(const Node* n, Op type) {
  return n && n->operation.type == ToString(type);
}
template <typename T>
const T* Attr(const Node* n) {
  return n ? std::any_cast<T>(&n->operation.attributes) : nullptr;
}
Value* Input(const GraphFloat32& g, const Node* n, int i = 0) {
  if (!n) return nullptr;
  auto in = g.FindInputs(n->id);
  return i < in.size() ? in[i] : nullptr;
}
Value* Output(const GraphFloat32& g, const Node* n) {
  if (!n) return nullptr;
  auto out = g.FindOutputs(n->id);
  return out.size() == 1 ? out[0] : nullptr;
}
Node* Producer(const GraphFloat32& g, const Value* v) {
  return v ? g.FindProducer(v->id) : nullptr;
}
bool Vector(const Value* v, int c) {
  return v && v->tensor.shape == BHWC(1, 1, 1, c);
}
bool Slice(const GraphFloat32& g, const Node* n, int start, int count) {
  auto* a = Attr<SliceAttributes>(n);
  return Is(n, Op::kSlice) && a && g.FindInputs(n->id).size() == 1 &&
         a->strides == BHWC(1, 1, 1, 1) && a->starts == BHWC(0, 0, 0, start) &&
         a->ends == BHWC(1, 1, 1, start + count) && Vector(Output(g, n), count);
}
bool ProjectionShape(const GraphFloat32& graph, const Node* n, int o, int i) {
  const auto inputs = graph.FindInputs(n->id);
  // Resident FCs retain the logical weight shape. The lowered FC supplies all
  // packed operands and their actual descriptors, including integer weights.
  if (inputs.size() > 1) {
    if (Is(n, Op::kFullyConnectedInt4)) {
      auto* a = Attr<FullyConnectedInt4Attributes>(n);
      return a && a->bias.empty() && inputs.size() == 3 && i % 32 == 0 &&
             a->scale.shape == OHWI(o, 1, 1, i / 32) &&
             std::visit([](const auto& w) { return w.shape; }, a->weights) ==
                 OHWI(o, 1, 1, i);
    }
    auto* a = Attr<FullyConnectedInt8Attributes>(n);
    return Is(n, Op::kFullyConnectedInt8) && a && a->bias.empty() &&
           (inputs.size() == 3 || inputs.size() == 4) &&
           a->scale.shape == OHWI(o, 1, 1, 1) &&
           a->weights.shape == OHWI(o, 1, 1, i);
  }
  if (Is(n, Op::kFullyConnectedInt4)) {
    auto* a = Attr<FullyConnectedInt4Attributes>(n);
    return a && a->bias.empty() && i % 32 == 0 && a->zero_point.empty() &&
           a->scale.spanned_data.empty() &&
           a->scale.data.size() == o * (i / 32) &&
           std::visit(
               [&](const auto& w) {
                 return w.spanned_data.empty() &&
                        w.data.size() ==
                            (w.kType == DataType::kInt4 ? o * i / 2 : o * i);
               },
               a->weights) &&
           a->scale.shape == OHWI(o, 1, 1, i / 32) &&
           std::visit([](const auto& w) { return w.shape; }, a->weights) ==
               OHWI(o, 1, 1, i);
  }
  auto* a = Attr<FullyConnectedInt8Attributes>(n);
  return Is(n, Op::kFullyConnectedInt8) && a && a->bias.empty() &&
         a->weights.spanned_data.empty() && a->scale.spanned_data.empty() &&
         a->zero_point.spanned_data.empty() &&
         a->weights.data.size() == o * i && a->scale.data.size() == o &&
         (a->zero_point.empty() || a->zero_point.data.size() == o) &&
         a->scale.shape == OHWI(o, 1, 1, 1) &&
         a->weights.shape == OHWI(o, 1, 1, i);
}
bool Match(const GraphFloat32& g, const Node& mean, Site* s) {
  if (!Is(&mean, Op::kMean) || g.FindInputs(mean.id).size() != 1) return false;
  const auto* reduce = Attr<ReduceAttributes>(&mean);
  auto* rows = Input(g, &mean);
  auto* reshape = Producer(g, rows);
  if (!reduce || reduce->dims != std::set<Axis>{Axis::kWidth} ||
      !hc::IsPlainReshape(g, reshape))
    return false;
  Node* product = Producer(g, Input(g, reshape));
  s->rows = reshape->id;
  s->reduction = mean.id;
  s->mean = Output(g, &mean);
  if (!s->mean) return false;
  int c = s->mean->tensor.shape.c;
  if (rows->tensor.shape != BHWC(1, 1, 4, c) || !Vector(s->mean, c) || c < 4 ||
      c > 2048 || c % 4)
    return false;
  if (!hc::IsTwoValueOp(g, product, Op::kMul)) return false;
  auto* sigmoid = Producer(g, Input(g, product));
  int other = 1;
  if (!Is(sigmoid, Op::kSigmoid)) {
    other = 0;
    sigmoid = Producer(g, Input(g, product, 1));
  }
  if (!Is(sigmoid, Op::kSigmoid)) return false;
  s->normalized = Input(g, product, other);
  Node* scale = Producer(g, s->normalized);
  s->nodes = {mean.id, s->rows, product->id, sigmoid->id};
  // The flat [1,4*C] and [1,1,4*C] shapes have identical GPU coordinates.
  if (hc::IsPlainReshape(g, scale) && Vector(Input(g, scale), 4 * c)) {
    s->nodes.insert(scale->id);
    scale = Producer(g, Input(g, scale));
  }
  if (!Is(scale, Op::kMul) || !Vector(s->normalized, 4 * c)) return false;
  if (g.FindInputs(scale->id).size() != 1) return false;
  auto* a = Attr<ElementwiseAttributes>(scale);
  auto* mult =
      a ? std::get_if<Tensor<Linear, DataType::kFloat32>>(&a->param) : nullptr;
  if (!mult || !mult->spanned_data.empty() || mult->shape.v != 4 * c ||
      mult->data.size() != 4 * c)
    return false;
  Node* flat = Producer(g, Input(g, scale));
  if (!hc::IsPlainReshape(g, flat) || !Vector(Output(g, flat), 4 * c))
    return false;
  auto* norm = Producer(g, Input(g, flat));
  if (!Is(norm, Op::kRmsNorm) || g.FindInputs(norm->id).size() != 1 ||
      !Output(g, norm) || Output(g, norm)->tensor.shape != rows->tensor.shape)
    return false;
  s->nodes.insert(flat->id);
  s->flat = flat->id;
  s->scaled = Output(g, scale);
  s->norm = norm->id;
  s->updated = Input(g, norm);
  auto* rms = Attr<RmsNormAttributes>(norm);
  if (!s->updated || s->updated->tensor.shape != BHWC(1, 1, 4, c) || !rms ||
      !rms->scale || !rms->scale->spanned_data.empty() ||
      rms->scale->shape.v != c || rms->scale->data.size() != c || rms->bias)
    return false;
  auto* up = Producer(g, Input(g, sigmoid));
  auto* silu = Producer(g, Input(g, up));
  if (!hc::IsTwoValueOp(g, silu, Op::kMul)) return false;
  Node* low = Producer(g, Input(g, silu));
  Node* activation = Producer(g, Input(g, silu, 1));
  if (!Is(low, Op::kSlice)) std::swap(low, activation);
  // The final mixer applies SiLU directly to its down projection.
  const bool final = !Is(low, Op::kSlice) && !Is(activation, Op::kSlice);
  if (final && Is(low, Op::kSigmoid)) std::swap(low, activation);
  if (!Output(g, low) || !Is(activation, Op::kSigmoid) ||
      Input(g, activation) != Output(g, low))
    return false;
  int rank = Output(g, low)->tensor.shape.c;
  if (rank < 4 || rank > 256 || rank % 4 || (!final && !Slice(g, low, 0, rank)))
    return false;
  s->hidden = final ? Output(g, low) : Input(g, low);
  Node* down = Producer(g, s->hidden);
  const int outputs = final ? rank : rank + 4;
  if (!down || !up || !Vector(s->hidden, outputs) ||
      Input(g, down) != s->normalized ||
      !ProjectionShape(g, down, outputs, 4 * c) ||
      !ProjectionShape(g, up, 4 * c, rank))
    return false;
  Node *high = nullptr, *gate_sig = nullptr, *gate = nullptr;
  if (!final) {
    for (auto* n : g.FindConsumers(s->hidden->id))
      if (Slice(g, n, rank, 4)) high = n;
    if (!high || g.FindConsumers(Output(g, high)->id).size() != 1) return false;
    gate_sig = g.FindConsumers(Output(g, high)->id)[0];
    if (!Is(gate_sig, Op::kSigmoid) || !Output(g, gate_sig) ||
        g.FindConsumers(Output(g, gate_sig)->id).size() != 1)
      return false;
    gate = g.FindConsumers(Output(g, gate_sig)->id)[0];
    auto* a = Attr<ElementwiseAttributes>(gate);
    if (!Is(gate, Op::kMul) || g.FindInputs(gate->id).size() != 1 || !a ||
        !GetIfFloatScalar(&a->param) || !Vector(Output(g, gate), 4))
      return false;
    if (!Vector(Output(g, gate_sig), 4) ||
        Input(g, gate_sig) != Output(g, high))
      return false;
    s->gates = Output(g, gate);
    s->gate_slice = high->id;
  }
  for (auto* n : {low, activation, silu})
    if (!Vector(Output(g, n), rank)) return false;
  for (auto* n : {up, sigmoid, product, scale})
    if (!Vector(Output(g, n), 4 * c)) return false;
  for (auto* n :
       {scale, norm, down, low, activation, silu, up, high, gate_sig, gate})
    if (n) s->nodes.insert(n->id);
  s->up = up->id;
  s->gated = Output(g, product);
  s->rank = rank;
  for (auto* n : {sigmoid, activation, gate_sig})
    if (n && g.FindInputs(n->id).size() != 1) return false;
  return true;
}
// The supported gate writer starts at the high slice and the merged writer
// starts at the width mean. An independent FC or channel reduction on their
// shared hidden input needs its own launch. Check execution order, not node
// IDs (InsertNodeAfter can put a newer ID between these anchors).
bool CrossesIndependentHiddenOp(const GraphFloat32& graph, const Site& site) {
  if (!site.gates) return false;
  std::set<NodeId> side;
  for (auto* n : graph.FindConsumers(site.hidden->id)) {
    if (site.nodes.count(n->id) || Input(graph, n) != site.hidden) continue;
    const auto* reduce = Attr<ReduceAttributes>(n);
    if (Is(n, Op::kFullyConnected) || Is(n, Op::kFullyConnectedInt4) ||
        Is(n, Op::kFullyConnectedInt8) ||
        (Is(n, Op::kMean) && reduce && reduce->dims.count(Axis::kChannels)))
      side.insert(n->id);
  }
  if (side.empty()) return false;
  bool between = false;
  for (auto* n : graph.nodes()) {
    if (n->id == site.gate_slice || n->id == site.reduction) {
      if (between) break;
      between = true;
    } else if (between && side.count(n->id)) {
      return true;
    }
  }
  return false;
}
constexpr char kMain[] = "MAIN_FUNCTION($0) {";
constexpr char kBarrier[] =
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
constexpr char kSlice[] = "strided_slice -> sigmoid -> mul";

class FixedGrid : public GPUOperation {
 public:
  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo& gpu,
      const KernelInfo& kernel_info) const override {
    const auto wg = work_group_size_;
    if (wg.x <= 0 || wg.y <= 0 || wg.z <= 0 || !IsValidWorkgroup(gpu, wg) ||
        int64_t{wg.x} * wg.y * wg.z > kernel_info.max_work_group_size)
      return {};
    return {wg};
  }
};

// Change only the lvalue/address of a stock load or store. Refuse unfamiliar
// code rather than emitting a partially rewritten kernel.
int Redirect(std::string* body, const std::string& buffer,
             const std::string& replacement) {
  const std::string token = StrCat("args.", buffer, "_buffer[");
  size_t pos = 0;
  int count = 0;
  while ((pos = body->find(token, pos)) != std::string::npos) {
    size_t end = body->find(']', pos + token.size());
    if (end == std::string::npos || body->find('[', pos + token.size()) < end)
      return -1;
    body->replace(pos, end + 1 - pos, replacement);
    pos += replacement.size();
    ++count;
  }
  return count;
}

// Keep every live kernel argument (including scalar precision and tensor
// layout). An eliminated buffer still has shape uniforms in the stock code.
struct Fusion {
  const GpuModel& model;
  int64_t flops = 0;
  std::unique_ptr<FixedGrid> op = std::make_unique<FixedGrid>();
  GpuNode result;

  absl::Status Import(const GpuNode& n, const std::string& prefix,
                      const std::set<ValueId>& local, std::string* body) {
    const auto& src = *n.gpu_operation;
    if (!n.optional_tag.empty() || !n.subgraph_id.empty() ||
        !src.compiler_options_.empty())
      return absl::FailedPreconditionError(
          StrCat(n.name, " tag, subgraph or compiler options"));
    size_t start = src.code_.find(kMain);
    size_t end = src.code_.rfind('}');
    if (start == std::string::npos || end == std::string::npos ||
        end <= start + sizeof(kMain) - 1 ||
        src.code_.find_last_not_of(" \r\n\t") != end ||
        src.code_.find_first_not_of(" \r\n\t") != start)
      return absl::FailedPreconditionError(
          StrCat(n.name, " unsupported kernel body"));
    start += sizeof(kMain) - 1;
    *body = absl::StrReplaceAll(src.code_.substr(start, end - start),
                                {{"args.", "args." + prefix}});
    const auto& a = src.args_;
    for (const auto& [key, v] : a.GetIntValues())
      op->args_.AddInt(prefix + key, v.value);
    for (const auto& [key, v] : a.GetFloatValues())
      op->args_.AddFloat(prefix + key, v.value);
    for (const auto& [key, v] : a.GetHalfValues())
      op->args_.AddHalf(prefix + key, v.value);
    if (!a.GetUintValues().empty())
      return absl::FailedPreconditionError(StrCat(n.name, " unsigned scalar"));
    for (const auto& [key, obj] : a.GetObjects()) {
      auto* t = dynamic_cast<const TensorDescriptor*>(obj.get());
      if (!t || t->GetStorageType() != TensorStorageType::kBuffer)
        return absl::FailedPreconditionError(
            StrCat(n.name, " non-buffer constant"));
      op->args_.AddObject(prefix + key, std::make_unique<TensorDescriptor>(*t));
    }
    for (bool input : {true, false}) {
      const auto& ids = input ? n.inputs : n.outputs;
      const auto& names =
          input ? src.GetSrcTensorsNames() : src.GetDstTensorsNames();
      if (ids.size() != names.size())
        return absl::FailedPreconditionError(
            StrCat(n.name, " tensor binding count"));
      for (int i = 0; i < ids.size(); ++i) {
        auto id = ids[i];
        if (!a.GetObjectRefs().count(names[i]))
          return absl::FailedPreconditionError(
              StrCat(n.name, " missing tensor binding"));
        const auto& desc = a.GetObjectRefs().at(names[i]);
        auto* t = dynamic_cast<const TensorDescriptor*>(desc.get());
        const std::string name = prefix + names[i];
        if (t && model.tensors.contains(id) &&
            t->GetDataType() != model.tensors.at(id).GetDataType())
          return absl::FailedPreconditionError(
              StrCat(n.name, " binding dtype"));
        if (local.count(id)) {
          if (!t || !model.tensors.contains(id) || *t != model.tensors.at(id) ||
              t->GetBHWDCShape() != model.tensors.at(id).GetBHWDCShape() ||
              t->GetStorageType() != TensorStorageType::kBuffer)
            return absl::FailedPreconditionError(
                StrCat(n.name, " scratch ", names[i], " ",
                       t ? ToStringWithShape(*t) : "non-tensor"));
          auto sh = model.tensors.at(id).GetBHWCShape();
          op->args_.AddInt(name + "_slices", (sh.c + 3) / 4);
          op->args_.AddInt(name + "_channels", sh.c);
          op->args_.AddInt(name + "_width", sh.w);
          op->args_.AddInt(name + "_height", sh.h);
          op->args_.AddInt(name + "_batch", sh.b);
          op->args_.AddInt(name + "_slice_stride", sh.b * sh.w * sh.h);
          continue;
        }
        if (t && t->GetStorageType() == TensorStorageType::kBuffer) {
          if (input)
            op->AddSrcTensor(name, *t);
          else
            op->AddDstTensor(name, *t);
        } else if (auto* buf =
                       dynamic_cast<const BufferDescriptor*>(desc.get());
                   input && buf) {
          op->AddSrcBuffer(name, *buf);
        } else {
          return absl::FailedPreconditionError(
              StrCat(n.name, " unsupported live descriptor"));
        }
        (input ? result.inputs : result.outputs).push_back(id);
      }
    }
    *body =
        "// HC_BEGIN " + prefix + "\n" + *body + "\n// HC_END " + prefix + "\n";
    flops += src.flops_;
    return absl::OkStatus();
  }

  GpuNode Finish(int3 wg, int3 grid, const std::string& body) {
    op->flops_ = flops;
    op->work_group_size_ = wg;
    op->SetGridSize(grid);
    op->RecalculateWorkGroupsCount();
    op->code_ = StrCat(kMain, "\n", body, "}\n");
    op->args_.GetActiveArguments(op->code_);
    op->code_info_.uses_local_id = op->code_info_.uses_global_id = true;
    op->code_info_.uses_group_id = op->code_info_.uses_group_size = true;
    op->CalculateConstArgsSize();
    result.gpu_operation = std::move(op);
    result.name = "hc_linked_up_mean";
    return std::move(result);
  }
};

int ProducerIndex(const GpuModel& model, ValueId id) {
  for (int i = 0; i < model.nodes.size(); ++i) {
    const auto& out = model.nodes[i].outputs;
    if (std::find(out.begin(), out.end(), id) != out.end()) return i;
  }
  return -1;
}

absl::Status SliceBody(Fusion* fusion, int index, bool low, ValueId activation,
                       std::string* body) {
  if (index < 0 || fusion->model.nodes[index].name != kSlice)
    return absl::FailedPreconditionError("unexpected slice kernel");
  const std::string prefix = low ? "lo_" : "hi_";
  ABSL_RETURN_IF_ERROR(fusion->Import(
      fusion->model.nodes[index], prefix,
      low ? std::set<ValueId>{activation} : std::set<ValueId>{}, body));
  *body = absl::StrReplaceAll(*body, {{"reserved_gid.x", "0"},
                                      {"reserved_gid.y", "0"},
                                      {"reserved_gid.z", low ? "j" : "0"},
                                      {"return;", "break;"}});
  if (low && Redirect(body, "lo_dst_tensor", "activation[j]") != 1)
    return absl::FailedPreconditionError("unrecognized low slice store");
  return absl::OkStatus();
}

absl::StatusOr<GpuNode> Up(const Site& s, const GpuModel* m, const char* type,
                           const GpuInfo& gpu, const GpuNode& mean) {
  const int i = ProducerIndex(*m, s.gated->id);
  if (i < 0) return absl::FailedPreconditionError("missing up projection");
  const auto& fc = m->nodes[i];
  if ((fc.name != "fc1x1_int4_weights -> sigmoid -> mul" &&
       fc.name != "fc1x1_int8_weights -> sigmoid -> mul" &&
       fc.name != "fully_connected_int8 -> sigmoid -> mul") ||
      fc.inputs.empty())
    return absl::FailedPreconditionError("unexpected up FC kernel");
  auto wg = fc.gpu_operation->work_group_size_;
  int width = s.mean->tensor.shape.c, rank = s.rank;
  if (wg.x <= 0 || wg.x % 4 || wg.z != 1 || width % wg.x || wg.y < 2 ||
      !IsValidWorkgroup(gpu, wg))
    return absl::FailedPreconditionError(
        "unsupported up FC workgroup or output width");
  auto activation = fc.inputs[0];
  if (s.gates &&
      (!m->tensors.contains(activation) ||
       m->tensors.at(activation).GetBHWCShape() != BHWC(1, 1, 1, rank) ||
       m->tensors.at(activation).GetDataType() !=
           m->tensors.at(s.updated->id).GetDataType()))
    return absl::FailedPreconditionError("unsupported activation scratch");
  Fusion f{*m};
  std::string body, dot, low, high, reduce;
  std::set<ValueId> local{s.gated->id};
  if (s.gates) local.insert(activation);
  ABSL_RETURN_IF_ERROR(f.Import(fc, "fc_", local, &dot));
  body = StrCat("  int lane = static_cast<int>(reserved_lid.y) * ", wg.x,
                " + static_cast<int>(reserved_lid.x);\n");
  if (s.gates) {
    ABSL_RETURN_IF_ERROR(
        SliceBody(&f, ProducerIndex(*m, activation), true, activation, &low));
    ABSL_RETURN_IF_ERROR(SliceBody(&f, ProducerIndex(*m, s.gates->id), false,
                                   activation, &high));
    absl::StrAppend(&body, "  __local ", type, " activation[", rank / 4, "];\n",
                    "  for (int j = lane; j < ", rank / 4,
                    "; j += ", wg.x * wg.y, ") { do {\n", low,
                    "  } while (false); }\n",
                    "  if (reserved_group_id.x == 0 && lane == 0) { do {\n",
                    high, "  } while (false); }\n", kBarrier);
    if (Redirect(&dot, "fc_src_tensor", "activation[src_s]") != 1)
      return absl::FailedPreconditionError("unrecognized FC activation load");
  }
  ABSL_RETURN_IF_ERROR(f.Import(mean, "m_", {s.gated->id}, &reduce));
  int columns = wg.x / 4;
  absl::StrAppend(&body, "  int col = static_cast<int>(reserved_group_id.x) * ",
                  columns, " + static_cast<int>(reserved_lid.x) % ", columns,
                  ";\n", "  __local ", type, " products[", wg.x, "];\n");
  dot = absl::StrReplaceAll(
      dot, {{"static_cast<int>(reserved_gid.x)",
             StrCat("col + (static_cast<int>(reserved_lid.x) / ", columns,
                    ") * ", width / 4)},
            {"return;", "break;"}});
  if (Redirect(&dot, "fc_dst_tensor",
               "products[static_cast<int>(reserved_lid.x)]") != 1 ||
      Redirect(&reduce, "m_src_tensor",
               StrCat("products[static_cast<int>(reserved_lid.x) + g * ",
                      columns, "]")) != 1)
    return absl::FailedPreconditionError(
        "unrecognized product store or mean load");
  reduce = absl::StrReplaceAll(reduce, {{"reserved_gid.x", "0"},
                                        {"reserved_gid.y", "0"},
                                        {"reserved_gid.z", "col"}});
  // MSL requires a threadgroup declaration at kernel scope.
  size_t temp = dot.find("  __local "), end = dot.find(';', temp);
  if (temp == std::string::npos || end == std::string::npos)
    return absl::FailedPreconditionError("missing FC partial storage");
  body += dot.substr(temp, end - temp + 1) + "\n";
  dot.erase(temp, end - temp + 1);
  absl::StrAppend(&body, "  do {\n", dot, "  } while (false);\n", kBarrier,
                  "  if (reserved_lid.y == 1 && reserved_lid.x < ", columns,
                  ") {\n", reduce, "  }\n");
  return f.Finish(wg, int3(width, wg.y, 1), body);
}

// Build this read-only index from stock registration once per trial. A graph
// boundary is not itself an external GPU object: the pin allocates unbound I/O
// and tracks its lifetime. Shared references and variable tensors can be named
// elsewhere, including through a different mutable view of the same storage.
struct Storage {
  const GraphFloat32& graph;
  const GpuModel& model;
  const HcSharedConstants& immutable;
  std::set<ValueId> boundary, external, shared_refs, constants;

  Storage(const GraphFloat32& g, const GpuModel& m,
          const CreateGpuModelInfo& info, const HcSharedConstants& shared)
      : graph(g), model(m), immutable(info.external_immutable_tensors) {
    std::map<int64_t, ValueId> first;
    auto reference = [&](ValueId id, int64_t ref) {
      if (ref < 0) return;
      auto [it, inserted] = first.emplace(ref, id);
      if (!inserted && it->second != id) {
        shared_refs.insert(id);
        shared_refs.insert(it->second);
      }
    };
    for (auto* v : g.values()) {
      reference(v->id, v->tensor.ref);
      if (g.IsGraphInput(v->id) || g.IsGraphOutput(v->id))
        boundary.insert(v->id);
      if (v->tensor.is_variable_input) external.insert(v->id);
    }
    for (auto* edges : {&m.input_ids_and_refs, &m.output_ids_and_refs}) {
      for (auto [id, ref] : *edges) {
        boundary.insert(id);
        if (ref != static_cast<ValueId>(-1)) reference(id, ref);
      }
    }
    for (const auto& [id, d] : info.predefined) boundary.insert(id);
    for (const auto& [id, d] : info.external_mutable_tensors)
      external.insert(id);
    for (const auto& [id, object] : immutable) {
      auto it = shared.find(id);
      // A variable or rebindable identity cannot certify read-only storage.
      if (object && it != shared.end() && it->second == object &&
          !external.count(id))
        constants.insert(id);
      external.insert(id);
    }
    external.insert(shared_refs.begin(), shared_refs.end());
    boundary.insert(external.begin(), external.end());
  }

  bool MayAlias(ValueId a, ValueId b) const {
    if (a == b) return true;
    // Pointer equality proves aliasing; distinct views can still overlap.
    auto x = immutable.find(a), y = immutable.find(b);
    if (x != immutable.end() && y != immutable.end() && x->second == y->second)
      return true;
    // An uploaded or imported constant can share backing with another
    // external binding. Only a separately allocated local tensor is disjoint.
    if ((constants.count(a) && !shared_refs.count(a) && !external.count(b)) ||
        (constants.count(b) && !shared_refs.count(b) && !external.count(a)))
      return false;
    return (external.count(a) && boundary.count(b)) ||
           (external.count(b) && boundary.count(a));
  }
  bool Owned(ValueId id) const {
    return !boundary.count(id) && model.tensors.contains(id) &&
           !model.const_tensors.contains(id);
  }
};

struct Access {
  ValueId id;
  int before, after;
  bool write;
};

int Order(int a, int b) { return (a > b) - (a < b); }

// Changed stores include eliminated raw links and the earlier normalized
// destination. Retained accesses carry actual stock dispatch indices; equal
// indices mean concurrent workgroups, not a happens-before relationship.
bool Eligible(const Storage& storage, const Site& site, DataType scratch,
              const std::set<ValueId>& changed,
              const std::vector<Access>& accesses,
              const std::set<int>& outside) {
  for (ValueId id : changed) {
    if (!storage.Owned(id) ||
        storage.model.tensors.at(id).GetDataType() != scratch)
      return false;
    for (auto* reader : storage.graph.FindConsumers(id))
      if (!site.nodes.count(reader->id)) return false;
  }
  for (const auto& a : accesses) {
    if (a.before == a.after) continue;
    if (a.write) {
      auto next = outside.upper_bound(std::min(a.before, a.after));
      if (next != outside.end() && *next < std::max(a.before, a.after)) {
        if (!storage.Owned(a.id)) return false;
        for (auto* reader : storage.graph.FindConsumers(a.id))
          if (!site.nodes.count(reader->id)) return false;
        for (const auto& use : accesses)
          if (use.id == a.id && outside.count(use.before)) return false;
      }
    }
    for (const auto& b : accesses)
      if ((a.write || b.write) &&
          Order(a.before, b.before) != Order(a.after, b.after) &&
          storage.MayAlias(a.id, b.id))
        return false;
  }
  return true;
}

// Generate the mean from this site's registered descriptors. All
// generated intermediate IDs live in this builder and never enter the model.
// Type of the temporary node in the site's private lowering.
inline constexpr char kChannelGroupMeanType[] = "litert.channel_group_mean";

struct ChannelGroupMeanAttributes {
  // The input has `groups` times as many channels as the output. Output
  // channel c is the mean of input channels c + g * C for g in [0, groups),
  // where C is the output channel count.
  int groups = 1;
};

class ChannelGroupMeanOp : public ::ml_drift::GPUOperation {
 public:
  ChannelGroupMeanOp() = default;
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(dst_[0]->Width(), dst_[0]->Height(),
                            dst_[0]->Slices());
  }

  // Move only
  ChannelGroupMeanOp(ChannelGroupMeanOp&&) = default;
  ChannelGroupMeanOp& operator=(ChannelGroupMeanOp&&) = default;
  ChannelGroupMeanOp(const ChannelGroupMeanOp&) = delete;
  ChannelGroupMeanOp& operator=(const ChannelGroupMeanOp&) = delete;
};

std::unique_ptr<::ml_drift::GPUOperation> CreateChannelGroupMeanOp(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int groups,
    int group_slices) {
  ChannelGroupMeanOp op;
  op.args_.AddInt("groups", groups);
  op.args_.AddInt("group_slices", group_slices);
  op.args_.AddFloat("inv_groups", 1.0f / groups);
  op.AddSrcTensor("src_tensor", src_desc);
  op.AddDstTensor("dst_tensor", dst_desc);
  // Sums in fp32 in group order and then scales, as the MEAN kernel it
  // replaces does.
  op.code_ = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height() || S >= args.dst_tensor.Slices()) {
    return;
  }
  float4 sum = ucl::Init<float4>(0.0f);
  for (int g = 0; g < args.groups; ++g) {
    sum += ucl::Convert<float4>(args.src_tensor.Read(X, Y, S + g * args.group_slices));
  }
  sum *= args.inv_groups;
  args.dst_tensor::type res = ucl::Convert<args.dst_tensor::type>(sum);
  args.dst_tensor.Write(res, X, Y, S);
}
)";
  return std::make_unique<ChannelGroupMeanOp>(std::move(op));
}

absl::Status CreateChannelGroupMeanFromNode(
    const std::vector<Value*>& inputs, const std::vector<Value*>& outputs,
    const Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  if (inputs.size() != 1 || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "channel_group_mean expects one input and one output.");
  }
  const auto* attr =
      std::any_cast<ChannelGroupMeanAttributes>(&node.operation.attributes);
  if (attr == nullptr || attr->groups < 1) {
    return absl::InvalidArgumentError(
        "channel_group_mean has no valid attributes.");
  }
  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(inputs[0]->id));
  const BHWC src_shape = src.tensor_desc.GetBHWCShape();
  const BHWC dst_shape = outputs[0]->tensor.shape;
  if (src_shape.b != 1 || dst_shape.b != 1 || src_shape.h != dst_shape.h ||
      src_shape.w != dst_shape.w || dst_shape.c % 4 != 0 ||
      src_shape.c != int64_t{attr->groups} * dst_shape.c) {
    return absl::InvalidArgumentError(
        "channel_group_mean: input and output shapes do not match.");
  }
  ::ml_drift::TensorDescriptor dst_desc = src.tensor_desc;
  dst_desc.SetBHWCShape(dst_shape);
  auto dst = model_builder->AddTensor(dst_desc);
  model_builder->AddGpuOperation(
      {src}, {dst},
      CreateChannelGroupMeanOp(src.tensor_desc, dst.tensor_desc, attr->groups,
                               dst_shape.c / 4),
      "channel_group_mean");
  return model_builder->UpdateOutputTensor(dst, outputs[0]->id);
}

absl::StatusOr<GpuModel> MeanHelper(const GraphFloat32& g, const Site& s,
                                    const GpuModel& stock,
                                    const CreateGpuModelInfo& info,
                                    const GpuInfo& gpu) {
  decltype(stock.tensors) tensors;
  for (const auto* v : std::vector<const Value*>{s.gated, s.mean, s.sink})
    tensors.emplace(v->id, stock.tensors.at(v->id));
  GpuModelBuilder builder(gpu,
                          {info.hints, info.storage_type,
                           info.precision == CalculationsPrecision::kF32F16},
                          std::move(tensors), {});
  Node mean{s.reduction,
            {kChannelGroupMeanType, ChannelGroupMeanAttributes{4}}};
  ABSL_RETURN_IF_ERROR(CreateChannelGroupMeanFromNode(
      {g.GetValue(s.gated->id)}, {g.GetValue(s.mean->id)}, mean, &builder));
  if (s.sink != s.mean) {
    ABSL_ASSIGN_OR_RETURN(auto value, builder.GetTensor(s.mean->id));
    ABSL_RETURN_IF_ERROR(builder.UpdateOutputTensor(
        builder.Elementwise(value, Op::kAbs), s.sink->id));
  }
  GpuModel result;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel(std::vector<ValueId>{s.gated->id},
                                           std::vector<ValueId>{s.sink->id},
                                           &result));
  if (!result.const_tensors.empty() || result.nodes.size() != 1 ||
      result.nodes[0].name != (s.sink == s.mean
                                   ? "channel_group_mean"
                                   : "channel_group_mean -> abs") ||
      result.nodes[0].inputs != std::vector<ValueId>{s.gated->id} ||
      result.nodes[0].outputs != std::vector<ValueId>{s.sink->id})
    return absl::FailedPreconditionError("unexpected helper lowering");
  return result;
}

absl::StatusOr<bool> TrySite(const GraphFloat32& g,
                             const CreateGpuModelInfo& info, const GpuInfo& gpu,
                             Site s, GpuModel* model, const Storage& storage) {
  if (s.gates) {
    const auto* sigmoid = Input(g, Producer(g, s.gates));
    const auto* slice = Input(g, Producer(g, sigmoid));
    if (!hc::IsPrivateIntermediate(g, sigmoid) ||
        !hc::IsPrivateIntermediate(g, slice))
      return false;
  }
  DataType type = DeduceDataTypeFromPrecision(info.precision);
  s.sink = s.mean;
  // Recognize exactly one already-linked unary epilogue. Its input was never
  // stored. Preserve its typed expression and destination in the same launch
  // slot. A standalone ABS or a different/multi-input link is not absorbed.
  if (ProducerIndex(*model, s.mean->id) < 0) {
    const auto consumers = g.FindConsumers(s.mean->id);
    if (consumers.size() != 1 || !Is(consumers[0], Op::kAbs) ||
        g.FindInputs(consumers[0]->id).size() != 1 ||
        !Output(g, consumers[0]) ||
        Output(g, consumers[0])->tensor.shape != s.mean->tensor.shape)
      return false;
    s.sink = Output(g, consumers[0]);
    s.nodes.insert(consumers[0]->id);
  }
  std::set<ValueId> values, operands;
  for (NodeId id : s.nodes) {
    auto* v = Output(g, g.GetNode(id));
    if (!v || !hc::IsPlainFloat(v, s.updated->tensor.type) ||
        !model->tensors.contains(v->id))
      return false;
    values.insert(v->id);
    for (auto* input : g.FindInputs(id)) operands.insert(input->id);
  }
  if (!hc::IsPlainFloat(s.updated, s.updated->tensor.type) ||
      !model->tensors.contains(s.updated->id) ||
      model->tensors.at(s.updated->id).GetDataType() != type)
    return false;
  std::map<ValueId, int> writers;
  for (int i = 0; i < model->nodes.size(); ++i) {
    const auto& n = model->nodes[i];
    for (auto id : n.outputs) {
      if (!values.count(id)) continue;
      if (n.outputs.size() != 1 || !n.optional_tag.empty() ||
          !n.subgraph_id.empty() || !n.gpu_operation ||
          !writers.emplace(id, i).second)
        return false;
      for (auto input : n.inputs)
        if (!operands.count(input) && !model->const_tensors.contains(input))
          return false;
    }
  }
  auto* norm = Output(g, g.GetNode(s.norm));
  auto* rows = Output(g, g.GetNode(s.rows));
  auto matches = [&](const Value* v, const char* name, ValueId input) {
    auto it = writers.find(v->id);
    if (it == writers.end()) return false;
    const auto& n = model->nodes[it->second];
    return n.name == name && n.inputs == std::vector<ValueId>{input};
  };
  if (!matches(norm, "rms_normalization -> mul", s.updated->id) ||
      !matches(s.scaled, "reshape -> mul", norm->id) ||
      (s.scaled != s.normalized &&
       !matches(s.normalized, "reshape", s.scaled->id)) ||
      !matches(rows, "reshape", s.gated->id) ||
      !matches(s.sink, s.sink == s.mean ? "reduce_mean" : "reduce_mean -> abs",
               rows->id) ||
      !writers.count(s.gated->id))
    return false;
  std::set<int> erase{writers.at(s.gated->id), writers.at(rows->id)};
  // The stock RMS and reshape/scale dispatches stay in place. A trailing
  // identity copy can be elided only between descriptor-identical private
  // tensors: the old scaled store disappears and normalized is written early.
  const bool redirect = s.scaled != s.normalized;
  if (redirect) {
    const auto& scaled = model->tensors.at(s.scaled->id);
    const auto& normalized = model->tensors.at(s.normalized->id);
    if (scaled != normalized ||
        scaled.GetBHWDCShape() != normalized.GetBHWDCShape())
      return false;
    erase.insert(writers.at(s.normalized->id));
  }
  int mean = writers.at(s.sink->id);
  std::set<int> merged{writers.at(s.gated->id), mean};
  if (s.gates) {
    const auto& fc = model->nodes[writers.at(s.gated->id)];
    if (fc.inputs.empty()) return false;
    const auto activation = fc.inputs[0];
    if (!writers.count(activation) || !writers.count(s.gates->id)) return false;
    merged.insert(writers.at(activation));
    merged.insert(writers.at(s.gates->id));
    erase.insert(writers.at(activation));
    erase.insert(writers.at(s.gates->id));
  }
  std::set<ValueId> changed = values;
  changed.erase(s.sink->id);
  if (s.gates) changed.erase(s.gates->id);
  // All other surviving writers are the same, untouched stock GPU operations.
  for (auto [id, pos] : writers)
    if (!erase.count(pos) && !(redirect && id == s.scaled->id))
      changed.erase(id);

  std::vector<Access> accesses;
  std::set<int> outside;
  for (int pos = 0; pos < model->nodes.size(); ++pos) {
    const auto& n = model->nodes[pos];
    if (!n.gpu_operation) return false;
    bool member = n.outputs.size() == 1 && writers.count(n.outputs[0]);
    if (!member) outside.insert(pos);
    int dest = merged.count(pos) ? mean : pos;
    for (int j = 0; j < n.inputs.size(); ++j) {
      ValueId id = n.inputs[j];
      // A read/write source of an in-place op is also a writer. Unknown
      // bindings are conservative. Imported member code must be read-only.
      const auto& op = *n.gpu_operation;
      const auto& names = op.GetSrcTensorsNames();
      const auto& refs = op.args_.GetObjectRefs();
      bool writes = j >= names.size() || !refs.count(names[j]) ||
                    !refs.at(names[j]) ||
                    refs.at(names[j])->GetAccess() != AccessType::kRead;
      if (changed.count(id)) {
        if (writes || !member) return false;
        if (redirect && id == s.scaled->id &&
            pos != writers.at(s.normalized->id))
          return false;
        if (writers.count(id) && erase.count(writers.at(id)) &&
            id != s.normalized->id && !erase.count(pos) && pos != mean)
          return false;
        continue;
      }
      if (writes && (merged.count(pos) || storage.constants.count(id)))
        return false;
      accesses.push_back({id, pos, dest, writes});
    }
    for (ValueId id : n.outputs) {
      if (storage.constants.count(id)) return false;
      if (!changed.count(id)) accesses.push_back({id, pos, dest, true});
    }
  }
  if (!Eligible(storage, s, type, changed, accesses, outside)) return false;
  auto helper = MeanHelper(g, s, *model, info, gpu);
  if (!helper.ok()) return helper.status();
  auto up = Up(s, model, type == DataType::kFloat16 ? "half4" : "float4", gpu,
               helper->nodes.front());
  if (!up.ok()) {
    if (absl::IsFailedPrecondition(up.status())) return false;
    return up.status();
  }
  if (redirect)
    model->nodes[writers.at(s.scaled->id)].outputs[0] = s.normalized->id;
  model->nodes[mean] = std::move(*up);
  for (auto it = erase.rbegin(); it != erase.rend(); ++it)
    model->nodes.erase(model->nodes.begin() + *it);
  return true;
}
}  // namespace

bool IsHcSiteSeed(const GraphFloat32& graph, const Node& node) {
  if (node.operation.type != "mean") return false;
  auto* rows = Input(graph, &node);
  if (!rows || rows->tensor.shape.b != 1 || rows->tensor.shape.h != 1 ||
      rows->tensor.shape.w != 4)
    return false;
  Site site;
  return Match(graph, node, &site);
}

bool MayFoldHcSites(const GraphFloat32& graph, absl::Span<const NodeId> seeds,
                    const CreateGpuModelInfo& info) {
  for (NodeId id : seeds) {
    Site s;
    auto* node = graph.GetNode(id);
    if (!node || !Match(graph, *node, &s) ||
        CrossesIndependentHiddenOp(graph, s))
      continue;
    // The upper projection and both published stores occupy different
    // stock slots. The fused operation makes them concurrent.
    const auto& mutable_ids = info.external_mutable_tensors;
    const bool mutable_mean = mutable_ids.contains(s.mean->id);
    const bool mutable_gate = s.gates && mutable_ids.contains(s.gates->id);
    if ((mutable_gate && (mutable_mean || graph.IsGraphOutput(s.mean->id))) ||
        (mutable_mean && s.gates && graph.IsGraphOutput(s.gates->id)))
      continue;
    if (mutable_mean || mutable_gate) {
      const auto operands = graph.FindInputs(s.up);
      if (std::any_of(operands.begin(), operands.end(), [&](const Value* v) {
            return info.external_immutable_tensors.contains(v->id) ||
                   mutable_ids.contains(v->id);
          }))
        continue;
    }
    // These stores necessarily disappear or move for this lowering. Check
    // their parsed graph consumers and registered bindings before a trial.
    std::vector<const Value*> changed{s.gated,
                                      Output(graph, graph.GetNode(s.rows)),
                                      Output(graph, graph.GetNode(s.flat))};
    if (s.scaled != s.normalized)
      changed.insert(changed.end(), {s.scaled, s.normalized});
    if (s.gates) {
      auto* sigmoid = Input(graph, Producer(graph, s.gates));
      changed.push_back(sigmoid);
      changed.push_back(Input(graph, Producer(graph, sigmoid)));
    }
    auto is_private = [&](const Value* value) {
      if (graph.IsGraphInput(value->id) || hc::IsObservable(graph, value) ||
          info.predefined.contains(value->id) ||
          info.external_mutable_tensors.contains(value->id) ||
          info.external_immutable_tensors.contains(value->id))
        return false;
      for (auto* reader : graph.FindConsumers(value->id))
        if (!s.nodes.count(reader->id)) return false;
      return true;
    };
    if (std::all_of(changed.begin(), changed.end(), is_private)) return true;
  }
  return false;
}

int FoldHcSites(const GraphFloat32& graph, const CreateGpuModelInfo& info,
                const GpuInfo& gpu, absl::Span<const NodeId> seeds,
                GpuModel* model, const HcSharedConstants& shared) {
  if (!SupportsHcUpMean(true, &gpu) || !model->subgraphs.empty()) return 0;
  Storage storage(graph, *model, info, shared);
  int selected = 0;
  for (auto id : seeds) {
    const Node* n = graph.GetNode(id);
    Site s;
    absl::StatusOr<bool> accepted = false;
    if (n && Match(graph, *n, &s))
      accepted = TrySite(graph, info, gpu, s, model, storage);
    // The caller discards the entire trial model on any construction error.
    if (!accepted.ok()) return -1;
    selected += *accepted;
  }
  return selected;
}
}  // namespace litert::ml_drift
