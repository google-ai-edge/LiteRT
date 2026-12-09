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

#include "ml_drift_delegate/delegate/composite/fused_norm_kernels.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/substitute.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GPUOperation;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GraphFloat32;
using ::ml_drift::int3;
using ::ml_drift::KernelInfo;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::NodeId;
using ::ml_drift::OperationType;
using ::ml_drift::OperationTypeFromString;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TuningType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrOpId;
using ::ml_drift::ir::IrTensor;

constexpr int kMaxRegSlicesPerThread = 8;

absl::Status NotMatched() {
  return absl::NotFoundError("Fused norm pattern not matched.");
}

bool IsOp(absl::string_view name, OperationType expected) {
  return OperationTypeFromString(std::string(name)) == expected;
}

bool IsValidQdqAttr(const QuantizeAndDequantizeAttributes& attr) {
  return std::isfinite(attr.min) && std::isfinite(attr.max) &&
         std::isfinite(attr.scale) && attr.scale >= 0.0f;
}

bool UseWave32Reduce(const GpuInfo& gpu_info) {
  if (!gpu_info.IsWaveSizeEqualTo32()) {
    return false;
  }
  if (gpu_info.IsApiMetal()) {
    return true;
  }
  return gpu_info.IsApiWebGpu() && gpu_info.webgpu_info.supports_subgroups;
}

// Registers the uniform arguments for one inline QDQ step once per op so
// multiple vector registers can reuse the same uniforms.
void AddInlineQdqUniforms(GPUOperation* op, absl::string_view prefix,
                          DataType tensor_dtype, const GpuInfo& gpu_info,
                          const QuantizeAndDequantizeAttributes& raw_attr) {
  const bool use_fp32_qdq = tensor_dtype == DataType::kFloat16 &&
                            gpu_info.IsApple() && gpu_info.IsApiMetal();
  const DataType qdq_type = use_fp32_qdq ? DataType::kFloat32 : tensor_dtype;
  QuantizeAndDequantizeAttributes attr = raw_attr;
  if (qdq_type == DataType::kFloat16 && attr.scale > 0.0f &&
      attr.scale < 0.000062f) {
    attr.scale = 0.000062f;
  }
  op->args_.AddFloat(absl::StrCat(prefix, "_min"), attr.min, qdq_type);
  if (attr.scale == 0.0f) {
    return;
  }
  const float inverse_scale = 1.0f / attr.scale;
  const float zero_point = -attr.min * inverse_scale;
  const float zero_point_int = std::round(zero_point);
  const float zero_point_frac = zero_point - zero_point_int;
  op->args_.AddFloat(absl::StrCat(prefix, "_max"), attr.max, qdq_type);
  op->args_.AddFloat(absl::StrCat(prefix, "_scale"), attr.scale, qdq_type);
  op->args_.AddFloat(absl::StrCat(prefix, "_inv_scale"), inverse_scale,
                     qdq_type);
  op->args_.AddFloat(absl::StrCat(prefix, "_zp_frac_half"),
                     zero_point_frac + 0.5f, qdq_type);
  op->args_.AddFloat(
      absl::StrCat(prefix, "_q_min"),
      std::floor(attr.min * inverse_scale + zero_point_frac + 0.5f), qdq_type);
  op->args_.AddFloat(
      absl::StrCat(prefix, "_q_max"),
      std::floor(attr.max * inverse_scale + zero_point_frac + 0.5f), qdq_type);
  op->args_.AddFloat(absl::StrCat(prefix, "_deq_off"),
                     -zero_point_frac * attr.scale, qdq_type);
}

// Emits inline QDQ UCL code operating in-place on `var_name` (of type
// `ToUclDataType(tensor_dtype, 4)`), matching `CreateQuantizeAndOrDequantize`.
void AppendInlineQdqApply(std::string* code, absl::string_view prefix,
                          absl::string_view var_name, DataType tensor_dtype,
                          const GpuInfo& gpu_info,
                          const QuantizeAndDequantizeAttributes& raw_attr) {
  const bool use_fp32_qdq = tensor_dtype == DataType::kFloat16 &&
                            gpu_info.IsApple() && gpu_info.IsApiMetal();
  const DataType qdq_type = use_fp32_qdq ? DataType::kFloat32 : tensor_dtype;
  const std::string q_vec = ::ml_drift::ToUclDataType(qdq_type, 4);
  const std::string t_vec = ::ml_drift::ToUclDataType(tensor_dtype, 4);

  if (raw_attr.scale == 0.0f) {
    *code += absl::Substitute(
        "  $0 = ucl::Convert<$1>(ucl::Init<$2>(args.$3_min));\n", var_name,
        t_vec, q_vec, prefix);
    return;
  }
  *code += absl::Substitute(R"(  {
    $2 q_in = ucl::Convert<$2>($0);
    $2 clamped_v = min(ucl::Init<$2>(args.$3_max), max(ucl::Init<$2>(args.$3_min), q_in));
    $2 centered_q = floor(clamped_v * ucl::Init<$2>(args.$3_inv_scale) + ucl::Init<$2>(args.$3_zp_frac_half));
    centered_q = min(ucl::Init<$2>(args.$3_q_max), max(ucl::Init<$2>(args.$3_q_min), centered_q));
    $2 q_out = centered_q * ucl::Init<$2>(args.$3_scale) + ucl::Init<$2>(args.$3_deq_off);
    $0 = ucl::Convert<$1>(q_out);
  }
)",
                            var_name, t_vec, q_vec, prefix);
}

// Emits a workgroup-wide float sum reduction across `wg_x` threads (on local
// dim 0) from `partial_var` into `out_var`. `smem_name` must be unique per
// reduction when two reductions occur back-to-back without an extra barrier.
void AppendWorkGroupFloatSum(std::string* code, const GpuInfo& gpu_info,
                             int wg_x, absl::string_view tid_var,
                             absl::string_view partial_var,
                             absl::string_view out_var,
                             absl::string_view smem_name) {
  const bool use_wave32 = UseWave32Reduce(gpu_info);
  if (use_wave32 && wg_x == 32) {
    absl::StrAppend(code, "  float ", out_var, " = ucl::SubGroupReduceAdd(",
                    partial_var, ");\n");
    return;
  }
  if (use_wave32 && wg_x > 32 && wg_x % 32 == 0) {
    const int num_waves = wg_x / 32;
    absl::StrAppend(code, "  __local float ", smem_name, "[", num_waves,
                    "];\n");
    absl::StrAppend(code, "  float ", smem_name,
                    "_wsum = ucl::SubGroupReduceAdd(", partial_var, ");\n");
    absl::StrAppend(code, "  if (", tid_var, " % 32 == 0) { ", smem_name, "[",
                    tid_var, " / 32] = ", smem_name, "_wsum; }\n");
    absl::StrAppend(code, "  ucl::SyncThreads<WorkGroup, Local>();\n");
    absl::StrAppend(code, "  float ", out_var, " = ", smem_name, "[0]");
    for (int w = 1; w < num_waves; ++w) {
      absl::StrAppend(code, " + ", smem_name, "[", w, "]");
    }
    absl::StrAppend(code, ";\n");
    return;
  }
  // Portable reduction across arbitrary `wg_x >= 1`.
  if (wg_x == 1) {
    absl::StrAppend(code, "  float ", out_var, " = ", partial_var, ";\n");
    return;
  }
  absl::StrAppend(code, "  __local float ", smem_name, "[", wg_x, "];\n");
  absl::StrAppend(code, "  ", smem_name, "[", tid_var, "] = ", partial_var,
                  ";\n");
  absl::StrAppend(code, "  ucl::SyncThreads<WorkGroup, Local>();\n");
  absl::StrAppend(code, "  {\n");
  absl::StrAppend(code, "    float r_acc = ", partial_var, ";\n");
  absl::StrAppend(code, "    int r_size = ", wg_x, ";\n");
  absl::StrAppend(code, "    while (r_size > 1) {\n");
  absl::StrAppend(code, "      int r_limit = r_size / 2;\n");
  absl::StrAppend(code, "      int r_off = (r_size + 1) / 2;\n");
  absl::StrAppend(code, "      if (", tid_var, " < r_limit) {\n");
  absl::StrAppend(code, "        r_acc += ", smem_name, "[", tid_var,
                  " + r_off];\n");
  absl::StrAppend(code, "        ", smem_name, "[", tid_var, "] = r_acc;\n");
  absl::StrAppend(code, "      }\n");
  absl::StrAppend(code, "      ucl::SyncThreads<WorkGroup, Local>();\n");
  absl::StrAppend(code, "      r_size = r_off;\n");
  absl::StrAppend(code, "    }\n");
  absl::StrAppend(code, "  }\n");
  absl::StrAppend(code, "  float ", out_var, " = ", smem_name, "[0];\n");
}

struct GraphFloat32NormAdapter {
  using GraphT = GraphFloat32;
  using OpT = Node;
  using OpIdT = NodeId;
  using TensorT = Value;

  static const OpT* GetOp(const GraphT& g, OpIdT id) { return g.GetNode(id); }
  static OpIdT GetOpId(const OpT* op) { return op->id; }
  static absl::string_view OpName(const OpT* op) { return op->operation.type; }
  static const std::any& OpAttributes(const OpT* op) {
    return op->operation.attributes;
  }
  static ValueId TensorValueId(const TensorT* t) { return t->id; }
  static BHWC TensorShape(const TensorT* t) { return t->tensor.shape; }
  static bool IsGraphOutput(const GraphT& g, const TensorT* t) {
    return t != nullptr && g.IsGraphOutput(t->id);
  }
  static const OpT* FindProducer(const GraphT& g, const TensorT* t) {
    return t == nullptr ? nullptr : g.FindProducer(t->id);
  }
  static std::vector<const TensorT*> FindInputs(const GraphT& g,
                                                const OpT* op) {
    const std::vector<Value*> ins = g.FindInputs(op->id);
    return std::vector<const TensorT*>(ins.begin(), ins.end());
  }
  static std::vector<const OpT*> FindConsumers(const GraphT& g,
                                               const TensorT* t) {
    if (t == nullptr) return {};
    const std::vector<Node*> cs = g.FindConsumers(t->id);
    return std::vector<const OpT*>(cs.begin(), cs.end());
  }
  static const TensorT* SingleInput(const GraphT& g, const OpT* op) {
    if (op == nullptr) return nullptr;
    const std::vector<Value*> ins = g.FindInputs(op->id);
    return ins.size() == 1 ? ins[0] : nullptr;
  }
  static const TensorT* SingleOutput(const GraphT& g, const OpT* op) {
    if (op == nullptr) return nullptr;
    const std::vector<Value*> outs = g.FindOutputs(op->id);
    return outs.size() == 1 ? outs[0] : nullptr;
  }
  static const OpT* SingleConsumer(const GraphT& g, const TensorT* t) {
    if (t == nullptr || g.IsGraphOutput(t->id)) return nullptr;
    const std::vector<Node*> cs = g.FindConsumers(t->id);
    return cs.size() == 1 ? cs[0] : nullptr;
  }
};

struct IrModelNormAdapter {
  using GraphT = IrModel;
  using OpT = IrOp;
  using OpIdT = IrOpId;
  using TensorT = IrTensor;

  static const OpT* GetOp(const GraphT& g, OpIdT id) { return g.op(id); }
  static OpIdT GetOpId(const OpT* op) { return op->id; }
  static absl::string_view OpName(const OpT* op) { return op->name; }
  static const std::any& OpAttributes(const OpT* op) { return op->attr; }
  static ValueId TensorValueId(const TensorT* t) {
    return static_cast<ValueId>(t->id);
  }
  static BHWC TensorShape(const TensorT* t) { return t->desc.GetBHWCShape(); }
  static bool IsGraphOutput(const GraphT& g, const TensorT* t) {
    return t != nullptr && g.IsGraphOutput(t->id);
  }
  static const OpT* FindProducer(const GraphT& g, const TensorT* t) {
    return t == nullptr ? nullptr : g.FindProducer(t->id);
  }
  static std::vector<const TensorT*> FindInputs(const GraphT& g,
                                                const OpT* op) {
    std::vector<const TensorT*> ins;
    ins.reserve(op->inputs.size());
    for (::ml_drift::ir::IrTensorId id : op->inputs) {
      ins.push_back(g.tensor(id));
    }
    return ins;
  }
  static std::vector<const OpT*> FindConsumers(const GraphT& g,
                                               const TensorT* t) {
    if (t == nullptr) return {};
    std::vector<const OpT*> cs;
    cs.reserve(t->consumers.size());
    for (IrOpId id : t->consumers) {
      cs.push_back(g.op(id));
    }
    return cs;
  }
  static const TensorT* SingleInput(const GraphT& g, const OpT* op) {
    if (op == nullptr || op->inputs.size() != 1) return nullptr;
    return g.tensor(op->inputs[0]);
  }
  static const TensorT* SingleOutput(const GraphT& g, const OpT* op) {
    if (op == nullptr || op->outputs.size() != 1) return nullptr;
    return g.tensor(op->outputs[0]);
  }
  static const OpT* SingleConsumer(const GraphT& g, const TensorT* t) {
    if (t == nullptr || g.IsGraphOutput(t->id) || t->consumers.size() != 1) {
      return nullptr;
    }
    return g.op(*t->consumers.begin());
  }
};

template <typename Adapter, typename ConsumedSetT>
bool IsTensorReady(const typename Adapter::GraphT& graph,
                   const typename Adapter::TensorT* tensor,
                   const ConsumedSetT& consumed_ops) {
  if (tensor == nullptr) return false;
  const typename Adapter::OpT* prod = Adapter::FindProducer(graph, tensor);
  return prod == nullptr || consumed_ops.count(Adapter::GetOpId(prod)) != 0;
}

template <typename Adapter, typename ConsumedSetT>
void AbsorbTrailingCastAndQdqs(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const ConsumedSetT& consumed_ops,
    const typename Adapter::TensorT** cur_tensor, DataType* cur_dtype,
    bool* cast_to_f32, std::vector<QuantizeAndDequantizeAttributes>* dst_qdqs,
    std::vector<const typename Adapter::OpT*>* ops) {
  using OpT = typename Adapter::OpT;
  using TensorT = typename Adapter::TensorT;

  // Optional Cast(F16->F32) only when followed by QDQ (e.g. INT4 KV output).
  if (*cur_dtype == DataType::kFloat16) {
    const OpT* next = Adapter::SingleConsumer(graph, *cur_tensor);
    if (next != nullptr && consumed_ops.count(Adapter::GetOpId(next)) == 0 &&
        IsOp(Adapter::OpName(next), OperationType::kCast) &&
        Adapter::SingleInput(graph, next) == *cur_tensor) {
      const TensorT* cast_out = Adapter::SingleOutput(graph, next);
      auto cast_h = cast_out == nullptr
                        ? absl::NotFoundError("")
                        : builder.GetTensor(Adapter::TensorValueId(cast_out));
      const OpT* after_cast =
          cast_out == nullptr ? nullptr
                              : Adapter::SingleConsumer(graph, cast_out);
      if (cast_h.ok() && cast_h->tensor_desc.GetDataType() == DataType::kFloat32 &&
          !cast_h->tensor_desc.HasAxis(Axis::kDepth) &&
          after_cast != nullptr &&
          consumed_ops.count(Adapter::GetOpId(after_cast)) == 0 &&
          IsOp(Adapter::OpName(after_cast),
               OperationType::kQuantizeAndDequantize)) {
        ops->push_back(next);
        *cur_tensor = cast_out;
        *cur_dtype = DataType::kFloat32;
        *cast_to_f32 = true;
      }
    }
  }

  // Zero or more trailing QDQs matching `*cur_dtype`.
  while (true) {
    const OpT* next = Adapter::SingleConsumer(graph, *cur_tensor);
    if (next == nullptr || consumed_ops.count(Adapter::GetOpId(next)) != 0 ||
        !IsOp(Adapter::OpName(next), OperationType::kQuantizeAndDequantize) ||
        Adapter::SingleInput(graph, next) != *cur_tensor) {
      break;
    }
    const auto* qdq_attr = std::any_cast<QuantizeAndDequantizeAttributes>(
        &Adapter::OpAttributes(next));
    const TensorT* qdq_out = Adapter::SingleOutput(graph, next);
    if (qdq_attr == nullptr || !IsValidQdqAttr(*qdq_attr) ||
        qdq_out == nullptr) {
      break;
    }
    auto qdq_h = builder.GetTensor(Adapter::TensorValueId(qdq_out));
    if (!qdq_h.ok() || qdq_h->tensor_desc.GetDataType() != *cur_dtype ||
        qdq_h->tensor_desc.HasAxis(Axis::kDepth)) {
      break;
    }
    ops->push_back(next);
    dst_qdqs->push_back(*qdq_attr);
    *cur_tensor = qdq_out;
  }
}

// ============================================================================
// Opt 3: Fused Post-Norm + Residual Add (+ Skip Scale) + Pre-Norm (+ QDQ)
// ============================================================================

class FusedPostNormResidualPreNormOp : public GPUOperation {
 public:
  FusedPostNormResidualPreNormOp(int num_tokens, int wg_x, int wg_z = 1)
      : num_tokens_(num_tokens), wg_x_(wg_x), wg_z_(wg_z) {}

  int3 GetGridSize() const override {
    if (wg_z_ > 1) {
      return int3(num_tokens_, 1, wg_z_);
    }
    return int3(num_tokens_ * wg_x_, 1, 1);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&, const KernelInfo&) const override {
    return {int3(wg_x_, 1, wg_z_)};
  }

  FusedPostNormResidualPreNormOp(FusedPostNormResidualPreNormOp&&) = default;
  FusedPostNormResidualPreNormOp& operator=(FusedPostNormResidualPreNormOp&&) =
      default;
  FusedPostNormResidualPreNormOp(const FusedPostNormResidualPreNormOp&) =
      delete;
  FusedPostNormResidualPreNormOp& operator=(
      const FusedPostNormResidualPreNormOp&) = delete;

 private:
  int num_tokens_;
  int wg_x_;
  int wg_z_ = 1;
};

struct FusedResidualNormSpec {
  int num_tokens = 0;
  int channels = 0;
  float eps1 = 1e-6f;
  std::optional<Tensor<Linear, DataType::kFloat32>> gamma1;
  std::optional<float> skip_scale;
  bool emit_res_out = true;
  float eps2 = 1e-6f;
  std::optional<Tensor<Linear, DataType::kFloat32>> gamma2;
  bool trailing_cast_to_f32 = false;
  std::vector<QuantizeAndDequantizeAttributes> dst_qdqs;
};

int ChooseResidualNormWorkGroupX(const GpuInfo& gpu_info, int slices) {
  // Desktop Metal/WebGPU scale to 512/256 with wave32 subgroup reductions;
  // mobile OpenCL GPUs (e.g. Adreno) perform best at <= 256 threads per WG.
  int max_wg = (gpu_info.IsApiOpenCl() && gpu_info.IsMobileGpu()) ? 256 : 512;
  if (gpu_info.GetMaxWorkGroupSizeForX() > 0) {
    max_wg = std::min(max_wg, gpu_info.GetMaxWorkGroupSizeForX());
  }
  if (gpu_info.GetMaxWorkGroupTotalSize() > 0) {
    max_wg = std::min(max_wg, gpu_info.GetMaxWorkGroupTotalSize());
  }
  // Prefer `max_wg` threads (512 on Metal = 16 SIMD-groups of 32, 1 slice/thread
  // for C=2048; 256 on WebGPU / mobile OpenCL).
  int wg = max_wg;
  int p2 = 1;
  while (p2 * 2 <= wg) {
    p2 *= 2;
  }
  wg = p2;
  // If `slices` is small, shrink `wg` so each thread does at least 1 slice
  // (keeping >= 32 when wave32 is active and `slices >= 32`).
  while (wg > slices && wg > 32) {
    wg /= 2;
  }
  if (slices < 32) {
    wg = 1;
    while (wg * 2 <= slices && wg * 2 <= max_wg) {
      wg *= 2;
    }
  }
  // If `slices` exceeds `wg * kMaxRegSlicesPerThread`, try scaling up to
  // `max_wg` (up to 256).
  while (slices > wg * kMaxRegSlicesPerThread && wg * 2 <= max_wg) {
    wg *= 2;
  }
  return wg;
}

absl::Status AddFusedPostNormResidualPreNormOp(
    const GpuInfo& gpu_info, GpuModelBuilder* builder,
    const GpuModelBuilder::TensorHandle& x_in,
    const GpuModelBuilder::TensorHandle& res_in,
    const std::optional<GpuModelBuilder::TensorHandle>& dst_res,
    const GpuModelBuilder::TensorHandle& dst_norm,
    const FusedResidualNormSpec& spec) {
  const int slices = spec.channels / 4;
  // For multi-token prefill on `kDCHWBC4` linear buffers, `X` (`t`) is the
  // stride-1 memory dimension. Grouping `wg_t = 16` contiguous tokens along
  // `local_id.x` with `wg_z` slice-strided waves coalesces all global reads and
  // writes into full 128-byte cache lines while caching `half4` activations in
  // registers (single DRAM pass per input tensor).
  int coalesced_wg_t = 0;
  int coalesced_wg_z = 0;
  const bool all_dchwbc4 =
      x_in.tensor_desc.IsLinear() && !x_in.tensor_desc.IsCC4Layout() &&
      res_in.tensor_desc.IsLinear() && !res_in.tensor_desc.IsCC4Layout() &&
      dst_norm.tensor_desc.IsLinear() && !dst_norm.tensor_desc.IsCC4Layout() &&
      (!spec.emit_res_out || (dst_res->tensor_desc.IsLinear() &&
                              !dst_res->tensor_desc.IsCC4Layout()));
  if (spec.num_tokens >= 16) {
    const int wg_cap = all_dchwbc4 ? 512 : 256;
    const int max_wg_total =
        gpu_info.GetMaxWorkGroupTotalSize() > 0
            ? std::min(wg_cap, gpu_info.GetMaxWorkGroupTotalSize())
            : wg_cap;
    const int max_wg_z = gpu_info.GetMaxWorkGroupSizeForZ() > 0
                             ? gpu_info.GetMaxWorkGroupSizeForZ()
                             : wg_cap;
    // Linear `kDCHWBC4` buffers coalesce 16 tokens along `local_id.x` into full
    // 128-byte cache lines; non-linear texture storage (e.g. Adreno `kTexture2D`)
    // uses `wg_t = 8, wg_z = 32` (256 threads, `half4 v[16]` per thread) to
    // keep texture X reads coalesced while avoiding register spills.
    const int wg_t = all_dchwbc4 ? 16 : 8;
    const int max_z = std::min({slices, max_wg_z, max_wg_total / wg_t});
    int wg_z = 1;
    while (wg_z * 2 <= max_z) {
      wg_z *= 2;
    }
    const int k_c = ::ml_drift::DivideRoundUp(slices, wg_z);
    if (wg_z >= 4 && k_c <= 32) {
      coalesced_wg_t = wg_t;
      coalesced_wg_z = wg_z;
    }
  }

  const bool use_coalesced_2d = coalesced_wg_t > 0;
  const int wg_x = use_coalesced_2d
                       ? coalesced_wg_t
                       : ChooseResidualNormWorkGroupX(gpu_info, slices);
  const int wg_z = use_coalesced_2d ? coalesced_wg_z : 1;
  const int k_iters = ::ml_drift::DivideRoundUp(slices, use_coalesced_2d ? wg_z : wg_x);
  if (k_iters <= 0 || (!use_coalesced_2d && k_iters > kMaxRegSlicesPerThread)) {
    return NotMatched();
  }

  auto op = std::make_unique<FusedPostNormResidualPreNormOp>(spec.num_tokens,
                                                             wg_x, wg_z);
  op->work_group_size_ = int3(wg_x, 1, wg_z);
  op->AddSrcTensor("x_in", x_in.tensor_desc);
  op->AddSrcTensor("res_in", res_in.tensor_desc);
  if (spec.emit_res_out) {
    op->AddDstTensor("dst_res", dst_res->tensor_desc);
  }
  op->AddDstTensor("dst_norm", dst_norm.tensor_desc);

  op->args_.AddInt("slices", slices);
  if (use_coalesced_2d) {
    op->args_.AddInt("num_tokens", spec.num_tokens);
  }
  op->args_.AddFloat("inv_ch_count", 1.0f / static_cast<float>(spec.channels));
  op->args_.AddFloat("eps1", spec.eps1);
  op->args_.AddFloat("eps2", spec.eps2);
  if (spec.gamma1.has_value()) {
    TensorDescriptor g1 = CreateConstantLinearTensorDescriptor(
        gpu_info, DataType::kFloat32, *spec.gamma1);
    op->args_.AddObject("gamma1",
                        std::make_unique<TensorDescriptor>(std::move(g1)));
  }
  if (spec.gamma2.has_value()) {
    TensorDescriptor g2 = CreateConstantLinearTensorDescriptor(
        gpu_info, DataType::kFloat32, *spec.gamma2);
    op->args_.AddObject("gamma2",
                        std::make_unique<TensorDescriptor>(std::move(g2)));
  }
  if (spec.skip_scale.has_value()) {
    op->args_.AddFloat("skip_scale", *spec.skip_scale, DataType::kFloat16);
  }

  const DataType dst_dtype = dst_norm.tensor_desc.GetDataType();
  for (size_t i = 0; i < spec.dst_qdqs.size(); ++i) {
    AddInlineQdqUniforms(op.get(), absl::StrCat("dst_qdq", i), dst_dtype,
                         gpu_info, spec.dst_qdqs[i]);
  }

  const bool use_wave32 = UseWave32Reduce(gpu_info);
  const bool need_webgpu_subgroups =
      !use_coalesced_2d && gpu_info.IsApiWebGpu() && use_wave32 &&
      (wg_x == 32 || (wg_x > 32 && wg_x % 32 == 0));

  const std::string x_batch =
      x_in.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  const std::string r_batch =
      res_in.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  const std::string dst_r_batch =
      (spec.emit_res_out && dst_res->tensor_desc.HasAxis(Axis::kBatch)) ? ", 0"
                                                                        : "";
  const std::string dst_n_batch =
      dst_norm.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  const std::string dst_vec = ::ml_drift::ToUclDataType(dst_dtype, 4);

  std::string c;
  if (need_webgpu_subgroups) {
    c += "enable subgroups;\n";
  }
  c += "MAIN_FUNCTION($0) {\n";

  if (use_coalesced_2d) {
    const bool exact_div = (slices % wg_z) == 0;
    absl::StrAppend(&c, "  __local float smem1[", wg_z, "][", wg_x, "];\n");
    absl::StrAppend(&c, "  __local float smem2[", wg_z, "][", wg_x, "];\n");
    c += "  int t = ucl::GetGlobalId<0>();\n";
    c += "  int tx = ucl::GetLocalId<0>();\n";
    c += "  int tz = ucl::GetLocalId<2>();\n";
    c += "  bool in_bounds = t < args.num_tokens;\n";
    c += "  int t_clamped = min(t, args.num_tokens - 1);\n";
    if (all_dchwbc4) {
      if (x_in.tensor_desc.HasAxis(Axis::kBatch)) {
        c += "  args.x_in.SetBatchRef(0);\n";
      }
      if (res_in.tensor_desc.HasAxis(Axis::kBatch)) {
        c += "  args.res_in.SetBatchRef(0);\n";
      }
      if (spec.emit_res_out && dst_res->tensor_desc.HasAxis(Axis::kBatch)) {
        c += "  args.dst_res.SetBatchRef(0);\n";
      }
      if (dst_norm.tensor_desc.HasAxis(Axis::kBatch)) {
        c += "  args.dst_norm.SetBatchRef(0);\n";
      }
      absl::StrAppend(&c, "  int x_step = ", wg_z,
                      " * args.x_in.SliceStride();\n");
      c += "  int x_addr = args.x_in.GetAddress(t_clamped, 0, tz);\n";
    }
    absl::StrAppend(&c, "  half4 v[", k_iters, "];\n");
    c += "  float partial1 = 0.0f;\n";
    absl::StrAppend(&c, "  for (int i = 0; i < ", k_iters, "; ++i) {\n");
    if (!all_dchwbc4 || !exact_div) {
      absl::StrAppend(&c, "    int s = tz + i * ", wg_z, ";\n");
    }
    if (!exact_div) {
      c += "    if (s < args.slices) {\n";
    }
    if (all_dchwbc4) {
      c += "      half4 xh = args.x_in.Read(x_addr);\n";
      c += "      x_addr += x_step;\n";
    } else {
      absl::StrAppend(&c, "      half4 xh = args.x_in.Read(t_clamped, 0, s",
                      x_batch, ");\n");
    }
    c += "      v[i] = xh;\n";
    c += "      float4 xf = ucl::Convert<float4>(xh);\n";
    c += "      partial1 += dot(xf, xf);\n";
    if (!exact_div) {
      c += "    }\n";
    }
    c += "  }\n";

    c += "  smem1[tz][tx] = partial1;\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  if (tz == 0) {\n";
    c += "    float acc = smem1[0][tx];\n";
    absl::StrAppend(&c, "    for (int z = 1; z < ", wg_z, "; ++z) {\n");
    c += "      acc += smem1[z][tx];\n";
    c += "    }\n";
    c += "    smem1[0][tx] = acc;\n";
    c += "  }\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  float inv_std1 = rsqrt(smem1[0][tx] * args.inv_ch_count + "
         "args.eps1);\n";

    if (all_dchwbc4) {
      absl::StrAppend(&c, "  int r_step = ", wg_z,
                      " * args.res_in.SliceStride();\n");
      c += "  int r_addr = args.res_in.GetAddress(t_clamped, 0, tz);\n";
      if (spec.emit_res_out) {
        absl::StrAppend(&c, "  int dr_step = ", wg_z,
                        " * args.dst_res.SliceStride();\n");
        c += "  int dr_addr = args.dst_res.GetAddress(t_clamped, 0, tz);\n";
      }
    }
    c += "  float partial2 = 0.0f;\n";
    absl::StrAppend(&c, "  for (int i = 0; i < ", k_iters, "; ++i) {\n");
    absl::StrAppend(&c, "    int s = tz + i * ", wg_z, ";\n");
    if (!exact_div) {
      c += "    if (s < args.slices) {\n";
    }
    c += "      float4 n1 = ucl::Convert<float4>(v[i]) * inv_std1;\n";
    if (spec.gamma1.has_value()) {
      c += "      n1 = n1 * args.gamma1.Read<float>(s);\n";
    }
    if (all_dchwbc4) {
      c +=
          "      half4 r = args.res_in.Read(r_addr) + ucl::Convert<half4>(n1);\n";
      c += "      r_addr += r_step;\n";
    } else {
      absl::StrAppend(&c, "      half4 r = args.res_in.Read(t_clamped, 0, s",
                      r_batch, ") + ucl::Convert<half4>(n1);\n");
    }
    if (spec.skip_scale.has_value()) {
      c += "      r = r * ucl::Init<half4>(args.skip_scale);\n";
    }
    if (spec.emit_res_out) {
      c += "      if (in_bounds) {\n";
      if (all_dchwbc4) {
        c += "        args.dst_res.WriteLinear(r, dr_addr);\n";
      } else {
        absl::StrAppend(&c, "        args.dst_res.Write(r, t_clamped, 0, s",
                        dst_r_batch, ");\n");
      }
      c += "      }\n";
      if (all_dchwbc4) {
        c += "      dr_addr += dr_step;\n";
      }
    }
    c += "      v[i] = r;\n";
    c += "      float4 rf = ucl::Convert<float4>(r);\n";
    c += "      partial2 += dot(rf, rf);\n";
    if (!exact_div) {
      c += "    }\n";
    }
    c += "  }\n";

    c += "  smem2[tz][tx] = partial2;\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  if (tz == 0) {\n";
    c += "    float acc = smem2[0][tx];\n";
    absl::StrAppend(&c, "    for (int z = 1; z < ", wg_z, "; ++z) {\n");
    c += "      acc += smem2[z][tx];\n";
    c += "    }\n";
    c += "    smem2[0][tx] = acc;\n";
    c += "  }\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  float inv_std2 = rsqrt(smem2[0][tx] * args.inv_ch_count + "
         "args.eps2);\n";

    if (all_dchwbc4) {
      absl::StrAppend(&c, "  int dn_step = ", wg_z,
                      " * args.dst_norm.SliceStride();\n");
      c += "  int dn_addr = args.dst_norm.GetAddress(t_clamped, 0, tz);\n";
    }
    absl::StrAppend(&c, "  for (int i = 0; i < ", k_iters, "; ++i) {\n");
    absl::StrAppend(&c, "    int s = tz + i * ", wg_z, ";\n");
    if (!exact_div) {
      c += "    if (s < args.slices) {\n";
    }
    c += "      float4 n2 = ucl::Convert<float4>(v[i]) * inv_std2;\n";
    if (spec.gamma2.has_value()) {
      c += "      n2 = n2 * args.gamma2.Read<float>(s);\n";
    }
    c += "      half4 h2 = ucl::Convert<half4>(n2);\n";
    absl::StrAppend(&c, "      ", dst_vec, " o = ucl::Convert<", dst_vec,
                    ">(h2);\n");
    for (size_t qi = 0; qi < spec.dst_qdqs.size(); ++qi) {
      AppendInlineQdqApply(&c, absl::StrCat("dst_qdq", qi), "o", dst_dtype,
                           gpu_info, spec.dst_qdqs[qi]);
    }
    c += "      if (in_bounds) {\n";
    if (all_dchwbc4) {
      c += "        args.dst_norm.WriteLinear(o, dn_addr);\n";
    } else {
      absl::StrAppend(&c, "        args.dst_norm.Write(o, t_clamped, 0, s",
                      dst_n_batch, ");\n");
    }
    c += "      }\n";
    if (all_dchwbc4) {
      c += "      dn_addr += dn_step;\n";
    }
    if (!exact_div) {
      c += "    }\n";
    }
    c += "  }\n";
    c += "}\n";
  } else {
    const bool need_bounds_check = (slices % wg_x != 0);
    c += "  int tid = ucl::GetLocalId<0>();\n";
    c += "  int t = ucl::GetGroupId<0>();\n";
    c += "  float partial1 = 0.0f;\n";

    // Pass 1 load: keep all `k_iters` float4 slices in registers.
    for (int i = 0; i < k_iters; ++i) {
      const std::string s_expr =
          i == 0 ? "tid" : absl::StrCat("(tid + ", i * wg_x, ")");
      absl::StrAppend(&c, "  float4 v", i, " = ucl::Init<float4>(0.0f);\n");
      if (need_bounds_check) {
        absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
      }
      absl::StrAppend(&c, "    v", i, " = args.x_in.Read<float>(t, 0, ", s_expr,
                      x_batch, ");\n");
      absl::StrAppend(&c, "    partial1 += dot(v", i, ", v", i, ");\n");
      if (need_bounds_check) {
        c += "  }\n";
      }
    }

    AppendWorkGroupFloatSum(&c, gpu_info, wg_x, "tid", "partial1", "sum_sq1",
                            "smem1");
    c +=
        "  float inv_std1 = rsqrt(sum_sq1 * args.inv_ch_count + args.eps1);\n";
    c += "  float partial2 = 0.0f;\n";

    // Pass 1 finish + Residual Add (+ optional SkipScale) + write `dst_res` +
    // Pass 2 sum-of-squares accumulation directly from registers.
    for (int i = 0; i < k_iters; ++i) {
      const std::string s_expr =
          i == 0 ? "tid" : absl::StrCat("(tid + ", i * wg_x, ")");
      if (need_bounds_check) {
        absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
      }
      absl::StrAppend(&c, "    float4 n1_", i, " = v", i, " * inv_std1;\n");
      if (spec.gamma1.has_value()) {
        absl::StrAppend(&c, "    n1_", i, " = n1_", i,
                        " * args.gamma1.Read<float>(", s_expr, ");\n");
      }
      absl::StrAppend(&c, "    half4 r", i, " = args.res_in.Read(t, 0, ",
                      s_expr, r_batch, ") + ucl::Convert<half4>(n1_", i,
                      ");\n");
      if (spec.skip_scale.has_value()) {
        absl::StrAppend(&c, "    r", i, " = r", i,
                        " * ucl::Init<half4>(args.skip_scale);\n");
      }
      if (spec.emit_res_out) {
        absl::StrAppend(&c, "    args.dst_res.Write(r", i, ", t, 0, ", s_expr,
                        dst_r_batch, ");\n");
      }
      absl::StrAppend(&c, "    v", i, " = ucl::Convert<float4>(r", i, ");\n");
      absl::StrAppend(&c, "    partial2 += dot(v", i, ", v", i, ");\n");
      if (need_bounds_check) {
        c += "  }\n";
      }
    }

    AppendWorkGroupFloatSum(&c, gpu_info, wg_x, "tid", "partial2", "sum_sq2",
                            "smem2");
    c +=
        "  float inv_std2 = rsqrt(sum_sq2 * args.inv_ch_count + args.eps2);\n";

    // Pass 2 finish + optional trailing Cast/QDQ + write `dst_norm`.
    for (int i = 0; i < k_iters; ++i) {
      const std::string s_expr =
          i == 0 ? "tid" : absl::StrCat("(tid + ", i * wg_x, ")");
      if (need_bounds_check) {
        absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
      }
      absl::StrAppend(&c, "    float4 n2_", i, " = v", i, " * inv_std2;\n");
      if (spec.gamma2.has_value()) {
        absl::StrAppend(&c, "    n2_", i, " = n2_", i,
                        " * args.gamma2.Read<float>(", s_expr, ");\n");
      }
      absl::StrAppend(&c, "    half4 h2_", i, " = ucl::Convert<half4>(n2_", i,
                      ");\n");
      const std::string o_var = absl::StrCat("o", i);
      absl::StrAppend(&c, "    ", dst_vec, " ", o_var, " = ucl::Convert<",
                      dst_vec, ">(h2_", i, ");\n");
      for (size_t qi = 0; qi < spec.dst_qdqs.size(); ++qi) {
        AppendInlineQdqApply(&c, absl::StrCat("dst_qdq", qi), o_var, dst_dtype,
                             gpu_info, spec.dst_qdqs[qi]);
      }
      absl::StrAppend(&c, "    args.dst_norm.Write(", o_var, ", t, 0, ", s_expr,
                      dst_n_batch, ");\n");
      if (need_bounds_check) {
        c += "  }\n";
      }
    }
    c += "}\n";
  }

  op->code_ = std::move(c);
  op->flops_ = spec.num_tokens * spec.channels * 10;

  std::vector<ValueId> src_ids = {x_in.id, res_in.id};
  std::vector<ValueId> dst_ids;
  if (spec.emit_res_out) {
    dst_ids.push_back(dst_res->id);
  }
  dst_ids.push_back(dst_norm.id);
  builder->AddGpuOperation(src_ids, dst_ids, std::move(op),
                           "fused_post_norm_res_pre_norm");
  return absl::OkStatus();
}

template <typename Adapter, typename ConsumedSetT>
absl::Status TryFusedPostNormResidualPreNormImpl(
    const GpuInfo& gpu_info, const typename Adapter::GraphT& graph,
    typename Adapter::OpIdT first_op_id, const ConsumedSetT& consumed_ops,
    ConsumedSetT* new_consumed_ops, GpuModelBuilder* model_builder) {
  if (new_consumed_ops == nullptr || model_builder == nullptr) {
    return absl::InvalidArgumentError("Null consumed set or GpuModelBuilder.");
  }
  using OpT = typename Adapter::OpT;
  using TensorT = typename Adapter::TensorT;
  const GpuModelBuilder& readonly_builder = *model_builder;

  // Match Pass 1: `Cast(F16->F32) -> RmsNorm1 -> Cast(F32->F16)`.
  const OpT* cast1_in = Adapter::GetOp(graph, first_op_id);
  if (cast1_in == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast1_in)) != 0 ||
      !IsOp(Adapter::OpName(cast1_in), OperationType::kCast)) {
    return NotMatched();
  }
  const TensorT* x_in = Adapter::SingleInput(graph, cast1_in);
  const TensorT* f32_1_in = Adapter::SingleOutput(graph, cast1_in);
  if (x_in == nullptr || f32_1_in == nullptr) return NotMatched();

  auto x_in_h = readonly_builder.GetTensor(Adapter::TensorValueId(x_in));
  auto f32_1_in_h =
      readonly_builder.GetTensor(Adapter::TensorValueId(f32_1_in));
  if (!x_in_h.ok() || !f32_1_in_h.ok()) return NotMatched();
  if (x_in_h->tensor_desc.HasAxis(Axis::kDepth) ||
      x_in_h->tensor_desc.GetDataType() != DataType::kFloat16 ||
      (f32_1_in_h->tensor_desc.GetDataType() != DataType::kFloat32 &&
       f32_1_in_h->tensor_desc.GetDataType() != DataType::kFloat16)) {
    return NotMatched();
  }
  const BHWC shape = x_in_h->tensor_desc.GetBHWCShape();
  if (shape.b != 1 || shape.h != 1 || shape.w < 1 || shape.c < 4 ||
      shape.c % 4 != 0) {
    return NotMatched();
  }

  const OpT* norm1 = Adapter::SingleConsumer(graph, f32_1_in);
  if (norm1 == nullptr || consumed_ops.count(Adapter::GetOpId(norm1)) != 0 ||
      !IsOp(Adapter::OpName(norm1), OperationType::kRmsNorm) ||
      Adapter::SingleInput(graph, norm1) != f32_1_in) {
    return NotMatched();
  }
  const auto* norm1_attr =
      std::any_cast<RmsNormAttributes>(&Adapter::OpAttributes(norm1));
  const TensorT* f32_1_out = Adapter::SingleOutput(graph, norm1);
  if (norm1_attr == nullptr || norm1_attr->bias.has_value() ||
      f32_1_out == nullptr) {
    return NotMatched();
  }
  if (norm1_attr->scale.has_value() && norm1_attr->scale->shape.v != shape.c) {
    return NotMatched();
  }

  const OpT* cast1_out = Adapter::SingleConsumer(graph, f32_1_out);
  if (cast1_out == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast1_out)) != 0 ||
      !IsOp(Adapter::OpName(cast1_out), OperationType::kCast) ||
      Adapter::SingleInput(graph, cast1_out) != f32_1_out) {
    return NotMatched();
  }
  const TensorT* f16_1_out = Adapter::SingleOutput(graph, cast1_out);
  auto f16_1_out_h =
      f16_1_out == nullptr
          ? absl::NotFoundError("")
          : readonly_builder.GetTensor(Adapter::TensorValueId(f16_1_out));
  if (!f16_1_out_h.ok() ||
      f16_1_out_h->tensor_desc.GetDataType() != DataType::kFloat16) {
    return NotMatched();
  }

  // Match binary `Add(res_in, f16_1_out)`.
  const OpT* add_op = Adapter::SingleConsumer(graph, f16_1_out);
  if (add_op == nullptr || consumed_ops.count(Adapter::GetOpId(add_op)) != 0 ||
      !IsOp(Adapter::OpName(add_op), OperationType::kAdd)) {
    return NotMatched();
  }
  if (Adapter::OpAttributes(add_op).has_value()) {
    if (const auto* add_attr =
            std::any_cast<ElementwiseAttributes>(&Adapter::OpAttributes(add_op));
        add_attr != nullptr &&
        !std::holds_alternative<std::monostate>(add_attr->param)) {
      return NotMatched();
    }
  }
  const std::vector<const TensorT*> add_ins = Adapter::FindInputs(graph, add_op);
  const TensorT* add_out = Adapter::SingleOutput(graph, add_op);
  if (add_ins.size() != 2 || add_out == nullptr) return NotMatched();
  const TensorT* res_in =
      add_ins[0] == f16_1_out ? add_ins[1]
                              : (add_ins[1] == f16_1_out ? add_ins[0] : nullptr);
  if (res_in == nullptr || !IsTensorReady<Adapter>(graph, res_in, consumed_ops)) {
    return NotMatched();
  }
  auto res_in_h = readonly_builder.GetTensor(Adapter::TensorValueId(res_in));
  auto add_out_h = readonly_builder.GetTensor(Adapter::TensorValueId(add_out));
  if (!res_in_h.ok() || !add_out_h.ok() ||
      res_in_h->tensor_desc.HasAxis(Axis::kDepth) ||
      res_in_h->tensor_desc.GetDataType() != DataType::kFloat16 ||
      res_in_h->tensor_desc.GetBHWCShape() != shape ||
      add_out_h->tensor_desc.GetDataType() != DataType::kFloat16 ||
      add_out_h->tensor_desc.GetBHWCShape() != shape) {
    return NotMatched();
  }

  std::vector<const OpT*> ops = {cast1_in, norm1, cast1_out, add_op};
  FusedResidualNormSpec spec;
  spec.num_tokens = shape.w;
  spec.channels = shape.c;
  spec.eps1 = norm1_attr->epsilon;
  spec.gamma1 = norm1_attr->scale;

  // Optional scalar `Mul(skip_scale)` after `Add`.
  const TensorT* res_tensor = add_out;
  if (const OpT* skip_mul = Adapter::SingleConsumer(graph, res_tensor);
      skip_mul != nullptr &&
      consumed_ops.count(Adapter::GetOpId(skip_mul)) == 0 &&
      IsOp(Adapter::OpName(skip_mul), OperationType::kMul) &&
      Adapter::SingleInput(graph, skip_mul) == res_tensor) {
    const auto* mul_attr =
        std::any_cast<ElementwiseAttributes>(&Adapter::OpAttributes(skip_mul));
    const float* scalar =
        mul_attr == nullptr ? nullptr
                            : ::ml_drift::GetIfFloatScalar(&mul_attr->param);
    const TensorT* mul_out = Adapter::SingleOutput(graph, skip_mul);
    if (scalar != nullptr && std::isfinite(*scalar) && mul_out != nullptr) {
      auto mul_h = readonly_builder.GetTensor(Adapter::TensorValueId(mul_out));
      if (mul_h.ok() && !mul_h->tensor_desc.HasAxis(Axis::kDepth) &&
          mul_h->tensor_desc.GetDataType() == DataType::kFloat16 &&
          mul_h->tensor_desc.GetBHWCShape() == shape) {
        spec.skip_scale = *scalar;
        ops.push_back(skip_mul);
        res_tensor = mul_out;
      }
    }
  }

  // Find a `Cast(F16->F32) -> RmsNorm2 -> Cast(F32->F16)` consumer branch on
  // `res_tensor`.
  const std::vector<const OpT*> res_consumers =
      Adapter::FindConsumers(graph, res_tensor);
  const OpT* cast2_in = nullptr;
  const OpT* norm2 = nullptr;
  const OpT* cast2_out = nullptr;
  const RmsNormAttributes* norm2_attr = nullptr;
  const TensorT* f16_2_out = nullptr;

  for (const OpT* cand : res_consumers) {
    if (cand == nullptr || consumed_ops.count(Adapter::GetOpId(cand)) != 0 ||
        !IsOp(Adapter::OpName(cand), OperationType::kCast) ||
        Adapter::SingleInput(graph, cand) != res_tensor) {
      continue;
    }
    const TensorT* f32_2_in = Adapter::SingleOutput(graph, cand);
    if (f32_2_in == nullptr) continue;
    auto f32_2_in_h =
        readonly_builder.GetTensor(Adapter::TensorValueId(f32_2_in));
    if (!f32_2_in_h.ok() ||
        (f32_2_in_h->tensor_desc.GetDataType() != DataType::kFloat32 &&
         f32_2_in_h->tensor_desc.GetDataType() != DataType::kFloat16)) {
      continue;
    }
    const OpT* n2 = Adapter::SingleConsumer(graph, f32_2_in);
    if (n2 == nullptr || consumed_ops.count(Adapter::GetOpId(n2)) != 0 ||
        !IsOp(Adapter::OpName(n2), OperationType::kRmsNorm) ||
        Adapter::SingleInput(graph, n2) != f32_2_in) {
      continue;
    }
    const auto* n2_attr =
        std::any_cast<RmsNormAttributes>(&Adapter::OpAttributes(n2));
    const TensorT* f32_2_out = Adapter::SingleOutput(graph, n2);
    if (n2_attr == nullptr || n2_attr->bias.has_value() ||
        f32_2_out == nullptr) {
      continue;
    }
    if (n2_attr->scale.has_value() && n2_attr->scale->shape.v != shape.c) {
      continue;
    }
    const OpT* c2_out = Adapter::SingleConsumer(graph, f32_2_out);
    if (c2_out == nullptr ||
        consumed_ops.count(Adapter::GetOpId(c2_out)) != 0 ||
        !IsOp(Adapter::OpName(c2_out), OperationType::kCast) ||
        Adapter::SingleInput(graph, c2_out) != f32_2_out) {
      continue;
    }
    const TensorT* c2_out_t = Adapter::SingleOutput(graph, c2_out);
    if (c2_out_t == nullptr) continue;
    auto c2_out_h =
        readonly_builder.GetTensor(Adapter::TensorValueId(c2_out_t));
    if (!c2_out_h.ok() ||
        c2_out_h->tensor_desc.GetDataType() != DataType::kFloat16) {
      continue;
    }
    cast2_in = cand;
    norm2 = n2;
    norm2_attr = n2_attr;
    cast2_out = c2_out;
    f16_2_out = c2_out_t;
    break;
  }

  if (cast2_in == nullptr || norm2_attr == nullptr) {
    return NotMatched();
  }

  spec.eps2 = norm2_attr->epsilon;
  spec.gamma2 = norm2_attr->scale;
  spec.emit_res_out =
      Adapter::IsGraphOutput(graph, res_tensor) || res_consumers.size() > 1;
  ops.push_back(cast2_in);
  ops.push_back(norm2);
  ops.push_back(cast2_out);

  const TensorT* cur = f16_2_out;
  DataType cur_dtype = DataType::kFloat16;
  AbsorbTrailingCastAndQdqs<Adapter>(graph, readonly_builder, consumed_ops,
                                     &cur, &cur_dtype,
                                     &spec.trailing_cast_to_f32, &spec.dst_qdqs,
                                     &ops);

  std::optional<GpuModelBuilder::TensorHandle> dst_res_handle;
  if (spec.emit_res_out) {
    auto res_h = readonly_builder.GetTensor(Adapter::TensorValueId(res_tensor));
    if (!res_h.ok() || res_h->tensor_desc.HasAxis(Axis::kDepth)) {
      return NotMatched();
    }
    dst_res_handle = *std::move(res_h);
  }
  auto dst_norm_handle =
      readonly_builder.GetTensor(Adapter::TensorValueId(cur));
  if (!dst_norm_handle.ok() ||
      dst_norm_handle->tensor_desc.HasAxis(Axis::kDepth)) {
    return NotMatched();
  }

  if (!AddFusedPostNormResidualPreNormOp(gpu_info, model_builder, *x_in_h,
                                         *res_in_h, dst_res_handle,
                                         *dst_norm_handle, spec)
           .ok()) {
    return NotMatched();
  }
  for (const OpT* op : ops) {
    new_consumed_ops->insert(Adapter::GetOpId(op));
  }
  return absl::OkStatus();
}

}  // namespace


absl::Status TryFusedPostNormResidualPreNorm(
    const ::ml_drift::CreateGpuModelInfo&, const GpuInfo& gpu_info,
    const GraphFloat32& graph, NodeId first_node_id,
    const std::set<NodeId>& consumed_nodes,
    std::set<NodeId>* new_consumed_nodes, GpuModelBuilder* model_builder) {
  return TryFusedPostNormResidualPreNormImpl<GraphFloat32NormAdapter>(
      gpu_info, graph, first_node_id, consumed_nodes, new_consumed_nodes,
      model_builder);
}

absl::Status TryFusedPostNormResidualPreNormFromIrModel(
    const ::ml_drift::CreateGpuModelInfo&, const GpuInfo& gpu_info,
    const IrModel& ir_model, IrOpId first_op_id,
    const absl::flat_hash_set<IrOpId>& consumed_ops,
    absl::flat_hash_set<IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  return TryFusedPostNormResidualPreNormImpl<IrModelNormAdapter>(
      gpu_info, ir_model, first_op_id, consumed_ops, new_consumed_ops,
      model_builder);
}

}  // namespace litert::ml_drift
