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

#include "ml_drift_delegate/delegate/composite/hc_down_front.h"

#include <algorithm>
#include <any>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/hc_graph.h"
#include "ml_drift_delegate/delegate/composite/hc_up_mean.h"

namespace litert::ml_drift {
namespace {
using absl::StrCat;
using ::ml_drift::BHWC;
using ::ml_drift::BufferDescriptor;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuNode;
using ::ml_drift::GPUOperation;
using ::ml_drift::GraphFloat32;
using ::ml_drift::int3;
using ::ml_drift::KernelInfo;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::NodeId;
using ::ml_drift::OperationType;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorStorageType;
using ::ml_drift::TuningType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using Op = OperationType;

// Stock kernel names of the merged dispatches, in stock order.
constexpr char kGateName[] = "reshape";
constexpr char kUpdateName[] = "mul -> add";
constexpr char kNormName[] = "rms_normalization -> mul";
constexpr char kScaleName[] = "reshape -> mul";

struct Site {
  int c = 0;
  const Value* updated = nullptr;  // RMS input, [1,1,4,C].
  const Value* norm = nullptr;     // RMS output, [1,1,4,C].
  const Value* flat = nullptr;     // Plain reshape of norm, [1,1,1,4C].
  const Value* scaled = nullptr;   // Flat times a constant, [1,1,1,4C].
  // Set only when the stock gate/update chain writes `updated`.
  const Value* gates = nullptr;     // [1,1,1,4]
  const Value* rows = nullptr;      // Reshaped gates, [1,1,4,1].
  const Value* sublayer = nullptr;  // [1,1,1,C]
  const Value* delta = nullptr;     // sublayer * rows, never stored.
  const Value* base = nullptr;      // Residual rows before the update.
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
Node* Single(const GraphFloat32& g, const Value* v) {
  if (!v) return nullptr;
  auto readers = g.FindConsumers(v->id);
  return readers.size() == 1 ? readers[0] : nullptr;
}
bool Vector(const Value* v, int c) {
  return v && v->tensor.shape == BHWC(1, 1, 1, c);
}

// rows = reshape(gates); delta = sublayer * rows; updated = base + delta.
bool MatchUpdate(const GraphFloat32& g, Site* s) {
  Node* add = Producer(g, s->updated);
  if (!hc::IsTwoValueOp(g, add, Op::kAdd)) return false;
  const BHWC rows_shape(1, 1, 4, s->c);
  for (int i = 0; i < 2; ++i) {
    Value* delta = Input(g, add, i);
    Value* base = Input(g, add, 1 - i);
    Node* mul = Producer(g, delta);
    if (!delta || !base || delta == base || delta->tensor.shape != rows_shape ||
        base->tensor.shape != rows_shape || !hc::IsTwoValueOp(g, mul, Op::kMul))
      continue;
    for (int j = 0; j < 2; ++j) {
      Value* sublayer = Input(g, mul, j);
      Value* rows = Input(g, mul, 1 - j);
      Node* reshape = Producer(g, rows);
      if (!Vector(sublayer, s->c) || !rows ||
          rows->tensor.shape != BHWC(1, 1, 4, 1) ||
          !hc::IsPlainReshape(g, reshape) || !Vector(Input(g, reshape), 4))
        continue;
      s->gates = Input(g, reshape);
      s->rows = rows;
      s->sublayer = sublayer;
      s->delta = delta;
      s->base = base;
      s->nodes.insert({reshape->id, mul->id, add->id});
      return true;
    }
  }
  return false;
}

bool Match(const GraphFloat32& g, const Node& node, Site* s) {
  if (!Is(&node, Op::kRmsNorm) || g.FindInputs(node.id).size() != 1)
    return false;
  s->updated = Input(g, &node);
  s->norm = Output(g, &node);
  if (!s->updated || !s->norm) return false;
  const int c = s->updated->tensor.shape.c;
  const BHWC rows(1, 1, 4, c);
  if (s->updated->tensor.shape != rows || s->norm->tensor.shape != rows ||
      c < 4 || c > 2048 || c % 4)
    return false;
  auto* rms = Attr<RmsNormAttributes>(&node);
  if (!rms || !rms->scale || !rms->scale->spanned_data.empty() ||
      rms->scale->shape.v != c || rms->scale->data.size() != c || rms->bias)
    return false;
  Node* flat = Single(g, s->norm);
  if (!hc::IsPlainReshape(g, flat) || !Vector(Output(g, flat), 4 * c))
    return false;
  s->flat = Output(g, flat);
  Node* scale = Single(g, s->flat);
  if (!Is(scale, Op::kMul) || g.FindInputs(scale->id).size() != 1) return false;
  auto* a = Attr<ElementwiseAttributes>(scale);
  auto* mult =
      a ? std::get_if<Tensor<Linear, DataType::kFloat32>>(&a->param) : nullptr;
  if (!mult || !mult->spanned_data.empty() || mult->shape.v != 4 * c ||
      mult->data.size() != 4 * c)
    return false;
  s->scaled = Output(g, scale);
  if (!Vector(s->scaled, 4 * c)) return false;
  s->c = c;
  s->nodes = {node.id, flat->id, scale->id};
  // Without the exact stock update chain only the RMS/scale pair merges.
  MatchUpdate(g, s);
  return true;
}

// A removed value: allocated for this site alone and read only inside it.
bool Private(const GraphFloat32& g, const CreateGpuModelInfo& info,
             const Site& s, const Value* v) {
  if (!v || g.IsGraphInput(v->id) || hc::IsObservable(g, v) ||
      info.predefined.contains(v->id) ||
      info.external_mutable_tensors.contains(v->id) ||
      info.external_immutable_tensors.contains(v->id))
    return false;
  const auto readers = g.FindConsumers(v->id);
  if (readers.empty()) return false;
  for (auto* reader : readers)
    if (!s.nodes.count(reader->id)) return false;
  return true;
}

// A tensor the partition allocates itself. Graph and lowered endpoints,
// predefined and external bindings, variables and shared references are not.
struct Ownership {
  const GpuModel& model;
  std::set<ValueId> boundary;

  Ownership(const GraphFloat32& g, const GpuModel& m,
            const CreateGpuModelInfo& info)
      : model(m) {
    std::map<int64_t, ValueId> first;
    for (auto* v : g.values()) {
      if (v->tensor.ref >= 0) {
        auto [it, inserted] = first.emplace(v->tensor.ref, v->id);
        if (!inserted && it->second != v->id) {
          boundary.insert(v->id);
          boundary.insert(it->second);
        }
      }
      if (g.IsGraphInput(v->id) || g.IsGraphOutput(v->id) ||
          v->tensor.is_variable_input)
        boundary.insert(v->id);
    }
    for (auto* edges : {&m.input_ids_and_refs, &m.output_ids_and_refs})
      for (const auto& edge : *edges) boundary.insert(edge.first);
    for (const auto& [id, d] : info.predefined) boundary.insert(id);
    for (const auto& [id, d] : info.external_mutable_tensors)
      boundary.insert(id);
    for (const auto& [id, d] : info.external_immutable_tensors)
      boundary.insert(id);
  }
  bool Owned(ValueId id) const {
    return !boundary.count(id) && model.tensors.contains(id) &&
           !model.const_tensors.contains(id);
  }
};

constexpr char kMain[] = "MAIN_FUNCTION($0) {";
constexpr char kBarrier[] =
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
constexpr char kIdentifier[] =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";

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

int Count(const std::string& text, const std::string& token) {
  int n = 0;
  for (size_t p = text.find(token); p != std::string::npos;
       p = text.find(token, p + token.size()))
    ++n;
  return n;
}

// Replace the only occurrence of `from`. Refuse unfamiliar code otherwise.
bool ReplaceOnce(std::string* body, const std::string& from,
                 const std::string& to) {
  if (Count(*body, from) != 1) return false;
  body->replace(body->find(from), from.size(), to);
  return true;
}

// Keep the stock store `<lvalue> = <name>;` and copy the same variable into
// `copy`. The copy has the stored type, so it holds the stored bits.
bool Tee(std::string* body, const std::string& lvalue,
         const std::string& copy) {
  const std::string head = lvalue + " = ";
  if (Count(*body, head) != 1) return false;
  const size_t start = body->find(head) + head.size();
  const size_t end = body->find(';', start);
  if (end == std::string::npos) return false;
  const std::string value = body->substr(start, end - start);
  if (value.empty() ||
      value.find_first_not_of(kIdentifier) != std::string::npos)
    return false;
  body->insert(end + 1, StrCat(" ", copy, " = ", value, ";"));
  return true;
}

// Replace the stock texture store `args.<name>_image2d.write(<v>, <coord>);`
// with `<lvalue> = <v>;`.
bool RedirectImageWrite(std::string* body, const std::string& name,
                        const std::string& coord, const std::string& lvalue) {
  const std::string head = StrCat("args.", name, "_image2d.write(");
  const std::string tail = StrCat(", ", coord, ");");
  if (Count(*body, head) != 1) return false;
  const size_t start = body->find(head);
  const size_t value = start + head.size();
  const size_t end = body->find(tail, value);
  if (end == std::string::npos) return false;
  const std::string v = body->substr(value, end - value);
  if (v.empty() || v.find_first_not_of(kIdentifier) != std::string::npos)
    return false;
  body->replace(start, end + tail.size() - start,
                StrCat(lvalue, " = ", v, ";"));
  return true;
}

// MSL requires threadgroup declarations at kernel scope.
bool Hoist(std::string* body, std::string* head) {
  for (size_t p; (p = body->find("__local ")) != std::string::npos;) {
    const size_t end = body->find(';', p);
    if (end == std::string::npos) return false;
    absl::StrAppend(head, "  ", body->substr(p, end + 1 - p), "\n");
    body->erase(p, end + 1 - p);
  }
  return true;
}

bool Touches(const std::string& body, const std::string& name) {
  return Count(body, StrCat("args.", name, "_buffer[")) ||
         Count(body, StrCat("args.", name, "_image2d"));
}

// Same import as the up/mean fold. Keep every live kernel argument
// (including scalar precision and tensor layout). An eliminated tensor
// still has shape uniforms in the stock code; it is not bound.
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
          // The gate rows can be a 2D texture. Every access to it is
          // rewritten below; an unrecognized form refuses the site.
          if (!t || !model.tensors.contains(id) || *t != model.tensors.at(id) ||
              t->GetBHWDCShape() != model.tensors.at(id).GetBHWDCShape())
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
    result.name = "hc_down_front";
    return std::move(result);
  }
};

// One workgroup per residual row, with the stock RMS workgroup (1, 1, G).
// Thread z of row X runs, for its slices S = z, z + G, ...:
//   [full] the stock gate reshape (lane 0 only) and the stock update of
//          (X, S), keeping its store and a threadgroup copy of the value;
//   the stock RMS body unchanged, reading that copy instead of the buffer
//   and writing its result to threadgroup memory;
//   the stock flat-scale body for flat slices X * C/4 + S, reading the
//   threadgroup result and keeping its store.
absl::StatusOr<GpuNode> Build(const Site& s, const GpuModel& m, int first,
                              int norm_index, bool full) {
  const GpuNode& rms = m.nodes[norm_index];
  const GpuNode& flat = m.nodes[norm_index + 1];
  const int3 wg = rms.gpu_operation->work_group_size_;
  if (wg.x != 1 || wg.y != 1 || wg.z < 1)
    return absl::FailedPreconditionError("unsupported RMS workgroup");
  const int slices = s.c / 4;
  Fusion f{m};
  std::string gate, update, norm, scale;
  std::string head = StrCat("  __local half4 hc_norm[", slices, "];\n");
  std::string body;
  if (full) {
    const GpuNode& g = m.nodes[first];
    const GpuNode& u = m.nodes[first + 1];
    ABSL_RETURN_IF_ERROR(f.Import(g, "g_", {s.rows->id}, &gate));
    ABSL_RETURN_IF_ERROR(f.Import(u, "u_", {s.rows->id}, &update));
    const auto& g_dst = g.gpu_operation->GetDstTensorsNames();
    const auto& u_src = u.gpu_operation->GetSrcTensorsNames();
    const auto& u_dst = u.gpu_operation->GetDstTensorsNames();
    if (g_dst.size() != 1 || u_src.size() != 3 || u_dst.size() != 1)
      return absl::FailedPreconditionError("unexpected update bindings");
    const std::string w = "g_" + g_dst[0];
    const std::string r = "u_" + u_src[1];
    const std::string d = "u_" + u_dst[0];
    // The stock reshape writes the gate of row X at (X, Y) and the update
    // reads it back at the same coordinate in the same row.
    const std::string coord = "ushort2((X), (Y))";
    int gate_slots = 0;
    if (Count(gate, StrCat("args.", w, "_image2d.")) == 1 &&
        Count(update, StrCat("args.", r, "_image2d.")) == 1) {
      if (!RedirectImageWrite(&gate, w, coord, "hc_gate[0]") ||
          !ReplaceOnce(&update,
                       StrCat("args.", r, "_image2d.read(", coord, ")"),
                       "hc_gate[0]"))
        return absl::FailedPreconditionError("unrecognized gate texture");
      gate_slots = 1;
    } else if (Count(gate, StrCat("args.", w, "_buffer[")) == 1 &&
               Count(update, StrCat("args.", r, "_buffer[")) == 1) {
      // Keep the stock index expressions on a threadgroup copy of the
      // whole [1,1,4,1] tensor.
      gate = absl::StrReplaceAll(
          gate, {{StrCat("args.", w, "_buffer["), "hc_gate["}});
      update = absl::StrReplaceAll(
          update, {{StrCat("args.", r, "_buffer["), "hc_gate["}});
      const BHWC sh = s.rows->tensor.shape;
      gate_slots = sh.b * sh.h * sh.w * ((sh.c + 3) / 4);
    } else {
      return absl::FailedPreconditionError("unrecognized gate rows access");
    }
    if (Touches(gate, w) || Touches(update, r))
      return absl::FailedPreconditionError("residual gate rows access");
    if (Count(update, StrCat("args.", d, "_buffer[")) != 1 ||
        !Tee(&update,
             StrCat("args.", d, "_buffer[(((S) * args.", d,
                    "_height + (Y)) * args.", d, "_width + (X))]"),
             "hc_rows[S]"))
      return absl::FailedPreconditionError("unrecognized update store");
    gate = absl::StrReplaceAll(
        gate, {{"reserved_gid.z", "0"}, {"return;", "break;"}});
    update = absl::StrReplaceAll(
        update, {{"reserved_gid.z", "hc_s"}, {"return;", "break;"}});
    absl::StrAppend(&head, "  __local half4 hc_rows[", slices, "];\n",
                    "  __local half4 hc_gate[", gate_slots, "];\n");
  }
  std::set<ValueId> rms_local{s.norm->id};
  if (full) rms_local.insert(s.updated->id);
  ABSL_RETURN_IF_ERROR(f.Import(rms, "n_", rms_local, &norm));
  ABSL_RETURN_IF_ERROR(f.Import(flat, "f_", {s.norm->id}, &scale));
  const auto& n_src = rms.gpu_operation->GetSrcTensorsNames();
  const auto& n_dst = rms.gpu_operation->GetDstTensorsNames();
  const auto& f_src = flat.gpu_operation->GetSrcTensorsNames();
  if (n_src.size() != 1 || n_dst.size() != 1 || f_src.size() != 1)
    return absl::FailedPreconditionError("unexpected RMS or scale bindings");
  const std::string ns = "n_" + n_src[0];
  const std::string nd = "n_" + n_dst[0];
  const std::string fs = "f_" + f_src[0];
  // Row X of the RMS input at slice S, as both stock loops address it.
  if (full &&
      (!ReplaceOnce(&norm,
                    StrCat("args.", ns, "_buffer[(((S) * args.", ns,
                           "_height + (y_clamped)) * args.", ns,
                           "_width + (x_clamped))]"),
                    "hc_rows[S]") ||
       !ReplaceOnce(&norm,
                    StrCat("args.", ns, "_buffer[(((S) * args.", ns,
                           "_height + (Y)) * args.", ns, "_width + (X))]"),
                    "hc_rows[S]") ||
       Touches(norm, ns)))
    return absl::FailedPreconditionError("unrecognized RMS loads");
  if (!ReplaceOnce(&norm,
                   StrCat("args.", nd, "_buffer[(((S) * args.", nd,
                          "_height + (Y)) * args.", nd, "_width + (X))]"),
                   "hc_norm[S]") ||
      Touches(norm, nd))
    return absl::FailedPreconditionError("unrecognized RMS store");
  // Flat slice X * C/4 + S reads norm at row X, slice S, with the stock
  // index arithmetic below.
  if (Count(scale, StrCat("out_linear = ((out_linear * 1 + (Y)) * 1 + (X)) * ",
                          s.c, " + (S);")) != 1 ||
      Count(scale, StrCat("r_s_s = out_linear % args.", fs, "_slices;")) != 1 ||
      Count(scale, StrCat("out_linear = out_linear / args.", fs, "_slices;")) !=
          1 ||
      Count(scale, StrCat("r_s_x = out_linear % args.", fs, "_width;")) != 1 ||
      !ReplaceOnce(
          &scale,
          StrCat("args.", fs, "_buffer[(((r_s_s) * args.", fs,
                 "_height + (r_s_y)) * args.", fs, "_width + (r_s_x))]"),
          "hc_norm[r_s_s]") ||
      Touches(scale, fs))
    return absl::FailedPreconditionError("unrecognized flat scale load");
  norm = absl::StrReplaceAll(norm, {{"return;", "break;"}});
  scale = absl::StrReplaceAll(scale, {{"reserved_gid.x", "0"},
                                      {"reserved_gid.y", "0"},
                                      {"reserved_gid.z", "hc_flat"},
                                      {"return;", "break;"}});
  for (std::string* text : {&gate, &update, &norm, &scale})
    if (!Hoist(text, &head))
      return absl::FailedPreconditionError("unterminated threadgroup array");
  absl::StrAppend(&body, head,
                  "  int hc_row = static_cast<int>(reserved_gid.x);\n");
  if (full) {
    absl::StrAppend(
        &body, "  if (reserved_lid.z == 0) { do {\n", gate,
        "  } while (false); }\n", kBarrier,
        "  for (int hc_s = static_cast<int>(reserved_lid.z); hc_s < ", slices,
        "; hc_s += static_cast<int>(reserved_group_size.z)) { do {\n", update,
        "  } while (false); }\n", kBarrier);
  }
  absl::StrAppend(&body, "  do {\n", norm, "  } while (false);\n", kBarrier,
                  "  for (int hc_f = static_cast<int>(reserved_lid.z); hc_f < ",
                  slices,
                  "; hc_f += static_cast<int>(reserved_group_size.z)) {\n",
                  "  int hc_flat = hc_row * ", slices, " + hc_f;\n", "  do {\n",
                  scale, "  } while (false); }\n");
  return f.Finish(wg, int3(4, 1, wg.z), body);
}

std::vector<int> Writers(const GpuModel& m, ValueId id) {
  std::vector<int> result;
  for (int i = 0; i < m.nodes.size(); ++i) {
    const auto& out = m.nodes[i].outputs;
    if (std::find(out.begin(), out.end(), id) != out.end()) result.push_back(i);
  }
  return result;
}

// True when a dispatch outside [lo, hi] reads or writes `id`.
bool UsedOutside(const GpuModel& m, ValueId id, int lo, int hi) {
  for (int i = 0; i < m.nodes.size(); ++i) {
    if (i >= lo && i <= hi) continue;
    for (const auto* ids : {&m.nodes[i].inputs, &m.nodes[i].outputs})
      if (std::find(ids->begin(), ids->end(), id) != ids->end()) return true;
  }
  return false;
}

absl::StatusOr<bool> TrySite(const GraphFloat32& g,
                             const CreateGpuModelInfo& info, const Site& s,
                             GpuModel* model, const Ownership& own) {
  // The stock text read for this merge is the F16 lowering.
  if (info.precision != CalculationsPrecision::kF16) return false;
  auto f16 = [&](ValueId id) {
    return model->tensors.contains(id) &&
           model->tensors.at(id).GetDataType() == DataType::kFloat16;
  };
  auto plain = [&](const GpuNode& n) {
    return n.gpu_operation && n.outputs.size() == 1 && n.optional_tag.empty() &&
           n.subgraph_id.empty();
  };
  const auto norm_writers = Writers(*model, s.norm->id);
  if (norm_writers.size() != 1) return false;
  const int n = norm_writers[0];
  if (n + 1 >= model->nodes.size()) return false;
  const GpuNode& rms = model->nodes[n];
  const GpuNode& flat = model->nodes[n + 1];
  if (!plain(rms) || !plain(flat) || rms.name != kNormName ||
      flat.name != kScaleName ||
      rms.inputs != std::vector<ValueId>{s.updated->id} ||
      flat.inputs != std::vector<ValueId>{s.norm->id})
    return false;
  const ValueId out = flat.outputs[0];
  if (out != s.scaled->id) {
    // The up/mean fold moves this store onto a trailing identity copy.
    Node* copy = Single(g, s.scaled);
    const Value* copied = Output(g, copy);
    if (!hc::IsPlainReshape(g, copy) || !copied || copied->id != out ||
        !Writers(*model, s.scaled->id).empty())
      return false;
  }
  if (Writers(*model, out).size() != 1 || !own.Owned(out) || !f16(out) ||
      !own.Owned(s.norm->id) || !f16(s.norm->id) ||
      !Writers(*model, s.flat->id).empty() || !Private(g, info, s, s.norm) ||
      !Private(g, info, s, s.flat) || UsedOutside(*model, s.norm->id, n, n + 1))
    return false;
  bool full = s.rows && n >= 2;
  if (full) {
    const GpuNode& gate = model->nodes[n - 2];
    const GpuNode& update = model->nodes[n - 1];
    full = plain(gate) && plain(update) && gate.name == kGateName &&
           update.name == kUpdateName &&
           gate.inputs == std::vector<ValueId>{s.gates->id} &&
           gate.outputs == std::vector<ValueId>{s.rows->id} &&
           update.inputs ==
               std::vector<ValueId>{s.sublayer->id, s.rows->id, s.base->id} &&
           update.outputs == std::vector<ValueId>{s.updated->id} &&
           Writers(*model, s.rows->id).size() == 1 &&
           Writers(*model, s.updated->id).size() == 1 &&
           Writers(*model, s.delta->id).empty() && own.Owned(s.rows->id) &&
           own.Owned(s.updated->id) && f16(s.rows->id) && f16(s.updated->id) &&
           Private(g, info, s, s.rows) && Private(g, info, s, s.delta) &&
           !UsedOutside(*model, s.rows->id, n - 2, n + 1);
  }
  absl::StatusOr<GpuNode> merged =
      absl::FailedPreconditionError("update not merged");
  if (full) merged = Build(s, *model, n - 2, n, true);
  if (!merged.ok() && absl::IsFailedPrecondition(merged.status())) {
    full = false;
    merged = Build(s, *model, n, n, false);
  }
  if (!merged.ok()) {
    if (absl::IsFailedPrecondition(merged.status())) return false;
    return merged.status();
  }
  const int first = full ? n - 2 : n;
  model->nodes[first] = std::move(*merged);
  model->nodes.erase(model->nodes.begin() + first + 1,
                     model->nodes.begin() + n + 2);
  return true;
}
}  // namespace

bool IsHcDownFrontSeed(const GraphFloat32& graph, const Node& node) {
  if (node.operation.type != ToString(Op::kRmsNorm)) return false;
  Site site;
  return Match(graph, node, &site);
}

bool MayFoldHcDownFront(const GraphFloat32& graph,
                        absl::Span<const NodeId> seeds,
                        const CreateGpuModelInfo& info) {
  for (NodeId id : seeds) {
    Site s;
    auto* node = graph.GetNode(id);
    if (node && Match(graph, *node, &s) && Private(graph, info, s, s.norm) &&
        Private(graph, info, s, s.flat))
      return true;
  }
  return false;
}

int FoldHcDownFront(const GraphFloat32& graph, const CreateGpuModelInfo& info,
                    const GpuInfo& gpu, absl::Span<const NodeId> seeds,
                    GpuModel* model) {
  if (!SupportsHcUpMean(true, &gpu) || !model->subgraphs.empty()) return 0;
  Ownership own(graph, *model, info);
  int selected = 0;
  for (auto id : seeds) {
    const Node* n = graph.GetNode(id);
    Site s;
    absl::StatusOr<bool> accepted = false;
    if (n && Match(graph, *n, &s))
      accepted = TrySite(graph, info, s, model, own);
    // The caller discards the entire trial model on any construction error.
    if (!accepted.ok()) return -1;
    selected += *accepted;
  }
  return selected;
}
}  // namespace litert::ml_drift
