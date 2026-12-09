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
#include <cstdint>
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
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GPUOperation;
using ::ml_drift::GraphFloat32;
using ::ml_drift::int3;
using ::ml_drift::KernelInfo;
using ::ml_drift::Layout;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::NodeId;
using ::ml_drift::OperationType;
using ::ml_drift::OperationTypeFromString;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::RoPEAttributes;
using ::ml_drift::RoPEKernelType;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TransposeAttributes;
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

bool IsSwapHWTranspose(const std::any& attr) {
  if (const auto* t_attr = std::any_cast<TransposeAttributes>(&attr)) {
    return t_attr->perm == BHWC(0, 2, 1, 3);
  }
  return false;
}

bool UseWave32Reduce(const GpuInfo& gpu_info) {
  if (!gpu_info.IsWaveSizeEqualTo32()) {
    return false;
  }
  if (gpu_info.IsApiMetal()) {
    return true;
  }
  // `IsWaveSizeEqualTo32` comes from a per-vendor table. The reductions below
  // assume exactly 32 lanes per subgroup, so on WebGPU also require the adapter
  // to report a fixed subgroup size of 32.
  return gpu_info.IsApiWebGpu() && gpu_info.webgpu_info.supports_subgroups &&
         gpu_info.webgpu_info.min_subgroup_size == 32 &&
         gpu_info.webgpu_info.max_subgroup_size == 32;
}

// `fused_post_norm_res_pre_norm` uses spatial coordinates, which reads of
// `Layout::kLinear` and `Layout::kHW` tensors reject, so it only takes `kHWC`
// and `kBHWC` tensors.
bool HasSpatialLayout(const TensorDescriptor& desc) {
  return desc.GetLayout() == Layout::kHWC || desc.GetLayout() == Layout::kBHWC;
}

// Whether `scale` is absent or holds exactly one value per channel.
bool IsPerChannelScale(
    const std::optional<Tensor<Linear, DataType::kFloat32>>& scale,
    int channels) {
  return !scale.has_value() || (scale->shape.v == channels &&
                                scale->size() == static_cast<size_t>(channels));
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
    // The mapping from local invocation index to subgroup is implementation
    // defined, so the first lane of each subgroup stores the subgroup's sum in
    // the slot of its subgroup index instead of deriving both from `tid_var`.
    absl::StrAppend(code, "  if (ucl::GetSubGroupLocalId() == 0) { ", smem_name,
                    "[ucl::GetSubGroupId()] = ", smem_name, "_wsum; }\n");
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

// TODO(b/585686521): Consolidate `GraphFloat32NormAdapter` and
// `IrModelNormAdapter` into a shared delegate graph adapter utility.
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
    std::vector<QuantizeAndDequantizeAttributes>* dst_qdqs,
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
      const OpT* after_cast = cast_out == nullptr
                                  ? nullptr
                                  : Adapter::SingleConsumer(graph, cast_out);
      if (cast_h.ok() &&
          cast_h->tensor_desc.GetDataType() == DataType::kFloat32 &&
          !cast_h->tensor_desc.HasAxis(Axis::kDepth) &&
          HasSpatialLayout(cast_h->tensor_desc) && after_cast != nullptr &&
          consumed_ops.count(Adapter::GetOpId(after_cast)) == 0 &&
          IsOp(Adapter::OpName(after_cast),
               OperationType::kQuantizeAndDequantize)) {
        ops->push_back(next);
        *cur_tensor = cast_out;
        *cur_dtype = DataType::kFloat32;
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
        qdq_h->tensor_desc.HasAxis(Axis::kDepth) ||
        !HasSpatialLayout(qdq_h->tensor_desc)) {
      break;
    }
    ops->push_back(next);
    dst_qdqs->push_back(*qdq_attr);
    *cur_tensor = qdq_out;
  }
}

// ============================================================================
// Fused Reshape + RmsNorm (+ optional RoPE, Mul scalar, QDQ, Reshape)
// ============================================================================

class FusedNormRopeOp : public GPUOperation {
 public:
  FusedNormRopeOp(int num_tokens, int num_heads, int half_slices,
                  int wg_tokens = 1)
      : num_tokens_(num_tokens),
        num_heads_(num_heads),
        half_slices_(half_slices),
        wg_tokens_(wg_tokens) {}

  int3 GetGridSize() const override {
    if (wg_tokens_ > 1) {
      return int3(num_tokens_, num_heads_, half_slices_);
    }
    return int3(num_tokens_ * half_slices_, num_heads_, 1);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&, const KernelInfo&) const override {
    if (wg_tokens_ > 1) {
      return {int3(wg_tokens_, 1, half_slices_)};
    }
    return {int3(half_slices_, 1, 1)};
  }

  FusedNormRopeOp(FusedNormRopeOp&&) = default;
  FusedNormRopeOp& operator=(FusedNormRopeOp&&) = default;
  FusedNormRopeOp(const FusedNormRopeOp&) = delete;
  FusedNormRopeOp& operator=(const FusedNormRopeOp&) = delete;

 private:
  int num_tokens_;
  int num_heads_;
  int half_slices_;
  int wg_tokens_ = 1;
};

enum class NormRopeOutputLayout {
  kTH,   // [1, T, H, D]
  kHT,   // [1, H, T, D]
  kGqa,  // [1, H_kv, (H / H_kv) * T, D]
};

struct FusedNormRopeSpec {
  int num_tokens = 0;
  int num_heads = 0;
  int head_dim = 0;
  int gqa_group_size = 1;
  float epsilon = 1e-6f;
  std::optional<Tensor<Linear, DataType::kFloat32>> gamma;
  std::vector<QuantizeAndDequantizeAttributes> src_qdqs;
  bool has_rope = false;
  RoPEAttributes rope_attr;
  std::optional<float> mul_scalar;
  bool trailing_cast_to_f32 = false;
  std::vector<QuantizeAndDequantizeAttributes> dst_qdqs;
  NormRopeOutputLayout output_layout = NormRopeOutputLayout::kTH;
};

std::vector<float> ComputeRopeInvTimescales(int head_dim,
                                            const RoPEAttributes& attr) {
  const int half_dim = head_dim / 2;
  std::vector<float> inv_ts;
  inv_ts.reserve(half_dim);
  const double min_ts = static_cast<double>(attr.min_timescale);
  const double max_ts = static_cast<double>(attr.max_timescale);
  const double ratio = max_ts / min_ts;
  const double inv_dim = 2.0 / static_cast<double>(head_dim);
  for (int i = 0; i < half_dim; ++i) {
    const double ts =
        min_ts * std::pow(ratio, static_cast<double>(i) * inv_dim);
    inv_ts.push_back(static_cast<float>(1.0 / ts));
  }
  return inv_ts;
}

absl::Status AddFusedNormRopeOp(
    const GpuInfo& gpu_info, GpuModelBuilder* builder,
    const GpuModelBuilder::TensorHandle& src,
    const std::optional<GpuModelBuilder::TensorHandle>& position,
    const GpuModelBuilder::TensorHandle& dst, const FusedNormRopeSpec& spec) {
  const int total_slices = spec.head_dim / 4;
  const int half_slices = total_slices / 2;
  const int max_wg_total =
      gpu_info.GetMaxWorkGroupTotalSize() > 0
          ? std::min(512, gpu_info.GetMaxWorkGroupTotalSize())
          : 512;
  const int max_wg_x = gpu_info.GetMaxWorkGroupSizeForX() > 0
                           ? gpu_info.GetMaxWorkGroupSizeForX()
                           : 512;
  const int max_wg_z = gpu_info.GetMaxWorkGroupSizeForZ() > 0
                           ? gpu_info.GetMaxWorkGroupSizeForZ()
                           : 512;
  if (half_slices <= 0 || half_slices > max_wg_x ||
      half_slices > max_wg_total) {
    return NotMatched();
  }

  // For multi-token prefill on `kDCHWBC4` linear buffers, `X` (`t`) is the
  // stride-1 memory dimension. Grouping `wg_tokens` consecutive tokens along
  // `local_id.x` coalesces all global reads and writes into full cache lines.
  int wg_tokens = 1;
  if (spec.num_tokens >= 16 && half_slices <= max_wg_z &&
      src.tensor_desc.IsLinear() && !src.tensor_desc.IsCC4Layout() &&
      dst.tensor_desc.IsLinear() && !dst.tensor_desc.IsCC4Layout()) {
    int max_t = std::min(16, max_wg_total / half_slices);
    max_t = std::min(max_t, max_wg_x);
    if (max_t >= 16) {
      wg_tokens = 16;
    } else if (max_t >= 8) {
      wg_tokens = 8;
    }
  }

  auto op = std::make_unique<FusedNormRopeOp>(spec.num_tokens, spec.num_heads,
                                              half_slices, wg_tokens);
  op->work_group_size_ =
      wg_tokens > 1 ? int3(wg_tokens, 1, half_slices) : int3(half_slices, 1, 1);
  op->AddSrcTensor("src_tensor", src.tensor_desc);
  if (spec.has_rope) {
    op->AddSrcTensor("position", position->tensor_desc);
  }
  op->AddDstTensor("dst_tensor", dst.tensor_desc);

  op->args_.AddInt("total_slices", total_slices);
  op->args_.AddInt("half_slices", half_slices);
  op->args_.AddFloat("inv_head_dim", 1.0f / static_cast<float>(spec.head_dim));
  op->args_.AddFloat("epsilon", spec.epsilon);
  if (wg_tokens > 1 || spec.output_layout == NormRopeOutputLayout::kGqa) {
    op->args_.AddInt("num_tokens", spec.num_tokens);
  }
  const bool precompute_rope = spec.has_rope &&
                               spec.rope_attr.min_timescale > 0.0f &&
                               spec.rope_attr.max_timescale > 0.0f;
  int rope_ts_slice_offset = -1;
  if (spec.gamma.has_value() || precompute_rope) {
    Tensor<Linear, DataType::kFloat32> gamma_ts;
    const int total_elems = (spec.gamma.has_value() ? spec.head_dim : 0) +
                            (precompute_rope ? spec.head_dim / 2 : 0);
    gamma_ts.shape = Linear(total_elems);
    gamma_ts.data.reserve(total_elems);
    if (spec.gamma.has_value()) {
      gamma_ts.data.insert(gamma_ts.data.end(), spec.gamma->data.begin(),
                           spec.gamma->data.end());
    }
    if (precompute_rope) {
      rope_ts_slice_offset = spec.gamma.has_value() ? total_slices : 0;
      const std::vector<float> inv_ts =
          ComputeRopeInvTimescales(spec.head_dim, spec.rope_attr);
      gamma_ts.data.insert(gamma_ts.data.end(), inv_ts.begin(), inv_ts.end());
    }
    TensorDescriptor gamma_desc = CreateConstantLinearTensorDescriptor(
        gpu_info, DataType::kFloat32, gamma_ts);
    op->args_.AddObject(
        "gamma_ts", std::make_unique<TensorDescriptor>(std::move(gamma_desc)));
  }
  if (spec.has_rope) {
    if (!precompute_rope) {
      op->args_.AddInt("head_dim", spec.head_dim);
      op->args_.AddFloat("min_timescale", spec.rope_attr.min_timescale);
      op->args_.AddFloat("max_timescale", spec.rope_attr.max_timescale);
    }
    if (spec.rope_attr.proportion < 1.0f) {
      op->args_.AddFloat("proportion", spec.rope_attr.proportion);
    }
  }
  if (spec.mul_scalar.has_value()) {
    op->args_.AddFloat("mul_scalar", *spec.mul_scalar, DataType::kFloat16);
  }
  if (spec.output_layout == NormRopeOutputLayout::kGqa) {
    op->args_.AddInt("gqa_group_size", spec.gqa_group_size);
  }

  const DataType src_dtype = src.tensor_desc.GetDataType();
  const DataType dst_dtype = dst.tensor_desc.GetDataType();
  for (size_t i = 0; i < spec.src_qdqs.size(); ++i) {
    AddInlineQdqUniforms(op.get(), absl::StrCat("src_qdq", i), src_dtype,
                         gpu_info, spec.src_qdqs[i]);
  }
  for (size_t i = 0; i < spec.dst_qdqs.size(); ++i) {
    AddInlineQdqUniforms(op.get(), absl::StrCat("dst_qdq", i), dst_dtype,
                         gpu_info, spec.dst_qdqs[i]);
  }

  const bool use_wave32 = UseWave32Reduce(gpu_info);
  const bool need_webgpu_subgroups =
      wg_tokens == 1 && gpu_info.IsApiWebGpu() && use_wave32 &&
      (half_slices == 32 || (half_slices > 32 && half_slices % 32 == 0));

  const std::string src_batch =
      src.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  const std::string dst_batch =
      dst.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  const std::string pos_batch =
      (spec.has_rope && position->tensor_desc.HasAxis(Axis::kBatch)) ? ", 0"
                                                                     : "";

  std::string pow_fn = "pow";
  std::string sin_fn = "sin";
  std::string cos_fn = "cos";
  if (gpu_info.IsAdreno() && gpu_info.IsApiOpenCl()) {
    pow_fn = "native_powr";
    sin_fn = "native_sin";
    cos_fn = "native_cos";
  }

  std::string c;
  if (need_webgpu_subgroups) {
    c += "enable subgroups;\n";
  }
  c += "MAIN_FUNCTION($0) {\n";
  const std::string t_read = wg_tokens > 1 ? "t_clamped" : "t";
  if (wg_tokens > 1) {
    absl::StrAppend(&c, "  __local float shared_sum[", half_slices, "][",
                    wg_tokens, "];\n");
    c += "  int t = ucl::GetGlobalId<0>();\n";
    c += "  int h = ucl::GetGlobalId<1>();\n";
    c += "  int tx = ucl::GetLocalId<0>();\n";
    c += "  int S = ucl::GetLocalId<2>();\n";
    c += "  bool in_bounds = t < args.num_tokens;\n";
    c += "  int t_clamped = min(t, args.num_tokens - 1);\n";
  } else {
    c += "  int S = ucl::GetLocalId<0>();\n";
    c += "  int t = ucl::GetGroupId<0>();\n";
    c += "  int h = ucl::GetGroupId<1>();\n";
  }
  c += "  int base_slice = h * args.total_slices;\n";
  if (spec.src_qdqs.empty()) {
    absl::StrAppend(&c, "  float4 val0 = args.src_tensor.Read<float>(", t_read,
                    ", 0, base_slice + S", src_batch, ");\n");
    absl::StrAppend(&c, "  float4 val1 = args.src_tensor.Read<float>(", t_read,
                    ", 0, base_slice + S + args.half_slices", src_batch,
                    ");\n");
  } else {
    const std::string src_vec = ::ml_drift::ToUclDataType(src_dtype, 4);
    absl::StrAppend(&c, "  ", src_vec, " raw0 = args.src_tensor.Read(", t_read,
                    ", 0, base_slice + S", src_batch, ");\n");
    absl::StrAppend(&c, "  ", src_vec, " raw1 = args.src_tensor.Read(", t_read,
                    ", 0, base_slice + S + args.half_slices", src_batch,
                    ");\n");
    for (size_t i = 0; i < spec.src_qdqs.size(); ++i) {
      const std::string p = absl::StrCat("src_qdq", i);
      AppendInlineQdqApply(&c, p, "raw0", src_dtype, gpu_info,
                           spec.src_qdqs[i]);
      AppendInlineQdqApply(&c, p, "raw1", src_dtype, gpu_info,
                           spec.src_qdqs[i]);
    }
    c += "  float4 val0 = ucl::Convert<float4>(raw0);\n";
    c += "  float4 val1 = ucl::Convert<float4>(raw1);\n";
  }

  c += "  float partial_sq = dot(val0, val0) + dot(val1, val1);\n";
  if (wg_tokens > 1) {
    c += "  shared_sum[S][tx] = partial_sq;\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  if (S == 0) {\n";
    c += "    float acc = shared_sum[0][tx];\n";
    absl::StrAppend(&c, "    for (int z = 1; z < ", half_slices, "; ++z) {\n");
    c += "      acc += shared_sum[z][tx];\n";
    c += "    }\n";
    c += "    shared_sum[0][tx] = acc;\n";
    c += "  }\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  float sum_sq = shared_sum[0][tx];\n";
  } else {
    AppendWorkGroupFloatSum(&c, gpu_info, half_slices, "S", "partial_sq",
                            "sum_sq", "shared_sum");
  }
  c += "  float inv_std = rsqrt(sum_sq * args.inv_head_dim + args.epsilon);\n";
  c += "  val0 = val0 * inv_std;\n";
  c += "  val1 = val1 * inv_std;\n";
  if (spec.gamma.has_value()) {
    c += "  val0 = val0 * args.gamma_ts.Read<float>(S);\n";
    c += "  val1 = val1 * args.gamma_ts.Read<float>(S + args.half_slices);\n";
  }
  c += "  half4 out0 = ucl::Convert<half4>(val0);\n";
  c += "  half4 out1 = ucl::Convert<half4>(val1);\n";

  if (spec.has_rope) {
    c += "  {\n";
    if (precompute_rope) {
      const std::string ts_idx =
          rope_ts_slice_offset == 0
              ? "S"
              : absl::StrCat(rope_ts_slice_offset, " + S");
      const std::string rope_body = absl::Substitute(
          R"(      float pos_scalar;
      if (args.position.Channels() > 1) {
        args.position.ReadPerChannel<float>(pos_scalar, 0, 0, $3 % args.position.Channels()$2);
      } else {
        pos_scalar = args.position.Read<float>($3 % args.position.Width(), 0, 0$2).x;
      }
      float4 sinusoid_inp = ucl::Init<float4>(pos_scalar) * args.gamma_ts.Read<float>($4);
      half4 sin_val = ucl::Convert<half4>($0(sinusoid_inp));
      half4 cos_val = ucl::Convert<half4>($1(sinusoid_inp));
      half4 r0 = out0 * cos_val - out1 * sin_val;
      half4 r1 = out1 * cos_val + out0 * sin_val;
      out0 = r0;
      out1 = r1;
)",
          sin_fn, cos_fn, pos_batch, t_read, ts_idx);
      if (spec.rope_attr.proportion < 1.0f) {
        c += "    if (ucl::Convert<float>(2 * (S * 4 + 3)) * args.inv_head_dim "
             "< args.proportion) {\n";
        c += rope_body;
        c += "    }\n";
      } else {
        c += rope_body;
      }
    } else {
      c +=
          "    float inv_dst_ch = 1.0f / ucl::Convert<float>(args.head_dim);\n";
      c += "    int4 p = S * 4 + ucl::Init<int4>(0, 1, 2, 3);\n";
      c += "    float4 fraction = 2.0f * ucl::Convert<float4>(p) * "
           "inv_dst_ch;\n";
      const std::string rope_body = absl::Substitute(
          R"(      float pos_scalar;
      if (args.position.Channels() > 1) {
        args.position.ReadPerChannel<float>(pos_scalar, 0, 0, $4 % args.position.Channels()$3);
      } else {
        pos_scalar = args.position.Read<float>($4 % args.position.Width(), 0, 0$3).x;
      }
      float4 pos_val = ucl::Init<float4>(pos_scalar);
      float4 min_timescale = ucl::Init<float4>(args.min_timescale);
      float4 max_timescale = ucl::Init<float4>(args.max_timescale);
      float4 timescale = min_timescale * $0(max_timescale / min_timescale, fraction);
      float4 sinusoid_inp = pos_val / timescale;
      half4 sin_val = ucl::Convert<half4>($1(sinusoid_inp));
      half4 cos_val = ucl::Convert<half4>($2(sinusoid_inp));
      half4 r0 = out0 * cos_val - out1 * sin_val;
      half4 r1 = out1 * cos_val + out0 * sin_val;
      out0 = r0;
      out1 = r1;
)",
          pow_fn, sin_fn, cos_fn, pos_batch, t_read);
      if (spec.rope_attr.proportion < 1.0f) {
        c += "    if (fraction.w < args.proportion) {\n";
        c += rope_body;
        c += "    }\n";
      } else {
        c += rope_body;
      }
    }
    c += "  }\n";
  }

  if (spec.mul_scalar.has_value()) {
    c += "  out0 = out0 * ucl::Init<half4>(args.mul_scalar);\n";
    c += "  out1 = out1 * ucl::Init<half4>(args.mul_scalar);\n";
  }

  const std::string dst_vec = ::ml_drift::ToUclDataType(dst_dtype, 4);
  if (spec.trailing_cast_to_f32) {
    c += "  float4 fout0 = ucl::Convert<float4>(out0);\n";
    c += "  float4 fout1 = ucl::Convert<float4>(out1);\n";
  } else {
    absl::StrAppend(&c, "  ", dst_vec, " fout0 = ucl::Convert<", dst_vec,
                    ">(out0);\n");
    absl::StrAppend(&c, "  ", dst_vec, " fout1 = ucl::Convert<", dst_vec,
                    ">(out1);\n");
  }
  for (size_t i = 0; i < spec.dst_qdqs.size(); ++i) {
    const std::string p = absl::StrCat("dst_qdq", i);
    AppendInlineQdqApply(&c, p, "fout0", dst_dtype, gpu_info, spec.dst_qdqs[i]);
    AppendInlineQdqApply(&c, p, "fout1", dst_dtype, gpu_info, spec.dst_qdqs[i]);
  }

  std::string dst_x;
  std::string dst_y;
  switch (spec.output_layout) {
    case NormRopeOutputLayout::kTH:
      dst_x = "h";
      dst_y = "t";
      break;
    case NormRopeOutputLayout::kHT:
      dst_x = "t";
      dst_y = "h";
      break;
    case NormRopeOutputLayout::kGqa:
      c += "  int dst_y = h / args.gqa_group_size;\n";
      c += "  int dst_x = (h % args.gqa_group_size) * args.num_tokens + t;\n";
      dst_x = "dst_x";
      dst_y = "dst_y";
      break;
  }
  if (wg_tokens > 1) {
    c += "  if (in_bounds) {\n";
    absl::StrAppend(&c, "    args.dst_tensor.Write(fout0, ", dst_x, ", ", dst_y,
                    ", S", dst_batch, ");\n");
    absl::StrAppend(&c, "    args.dst_tensor.Write(fout1, ", dst_x, ", ", dst_y,
                    ", S + args.half_slices", dst_batch, ");\n");
    c += "  }\n";
  } else {
    absl::StrAppend(&c, "  args.dst_tensor.Write(fout0, ", dst_x, ", ", dst_y,
                    ", S", dst_batch, ");\n");
    absl::StrAppend(&c, "  args.dst_tensor.Write(fout1, ", dst_x, ", ", dst_y,
                    ", S + args.half_slices", dst_batch, ");\n");
  }
  c += "}\n";

  op->code_ = std::move(c);
  const int elems = spec.num_tokens * spec.num_heads * spec.head_dim;
  op->flops_ = elems * (spec.has_rope ? 10 : 4);

  std::vector<ValueId> src_ids = {src.id};
  if (spec.has_rope) {
    src_ids.push_back(position->id);
  }
  builder->AddGpuOperation(
      src_ids, std::vector<ValueId>{dst.id}, std::move(op),
      spec.has_rope ? "fused_norm_rope" : "fused_reshape_rms_norm");
  return absl::OkStatus();
}

struct MatchedNormRopeBranch {
  FusedNormRopeSpec spec;
  GpuModelBuilder::TensorHandle src;
  std::optional<GpuModelBuilder::TensorHandle> position;
  GpuModelBuilder::TensorHandle dst;
};

struct NormBindingCounts {
  int buffer_args = 0;
  int src_image_args = 0;
  int dst_image_args = 0;

  void Record(::ml_drift::TensorStorageType storage, bool is_dst) {
    if (storage == ::ml_drift::TensorStorageType::kBuffer) {
      ++buffer_args;
    } else if (is_dst) {
      ++dst_image_args;
    } else {
      ++src_image_args;
    }
  }
};

bool ExceedsMultiNormRopeBindingLimits(
    const GpuInfo& gpu_info, const std::vector<MatchedNormRopeBranch>& branches,
    const std::optional<GpuModelBuilder::TensorHandle>& shared_pos,
    bool has_any_gamma, int total_gamma_elems) {
  NormBindingCounts counts;
  for (const auto& br : branches) {
    counts.Record(br.src.tensor_desc.GetStorageType(), /*is_dst=*/false);
    counts.Record(br.dst.tensor_desc.GetStorageType(), /*is_dst=*/true);
  }
  if (shared_pos.has_value()) {
    counts.Record(shared_pos->tensor_desc.GetStorageType(), /*is_dst=*/false);
  }
  if (has_any_gamma) {
    Tensor<Linear, DataType::kFloat32> dummy;
    dummy.shape = Linear(total_gamma_elems);
    dummy.data.assign(total_gamma_elems, 0.0f);
    const TensorDescriptor gamma_desc = CreateConstantLinearTensorDescriptor(
        gpu_info, DataType::kFloat32, dummy);
    counts.Record(gamma_desc.GetStorageType(), /*is_dst=*/false);
  }
  const int effective_buffer_args =
      gpu_info.IsApiWebGpu() ? counts.buffer_args : counts.buffer_args + 1;
  if (effective_buffer_args > gpu_info.GetMaxBufferArguments()) {
    return true;
  }
  if (gpu_info.IsApiWebGpu() || gpu_info.IsApiMetal()) {
    return counts.src_image_args + counts.dst_image_args >
           gpu_info.GetMaxImageArguments();
  }
  return counts.src_image_args > gpu_info.GetMaxTextureArguments() ||
         counts.dst_image_args > gpu_info.GetMaxImageArguments();
}

absl::Status AddFusedMultiNormRopeOp(
    const GpuInfo& gpu_info, GpuModelBuilder* builder,
    const std::vector<MatchedNormRopeBranch>& branches) {
  if (branches.size() < 2) {
    return NotMatched();
  }
  const int head_dim = branches[0].spec.head_dim;
  const int total_slices = head_dim / 4;
  const int half_slices = total_slices / 2;
  const int max_wg_total =
      gpu_info.GetMaxWorkGroupTotalSize() > 0
          ? std::min(512, gpu_info.GetMaxWorkGroupTotalSize())
          : 512;
  const int max_wg_x = gpu_info.GetMaxWorkGroupSizeForX() > 0
                           ? gpu_info.GetMaxWorkGroupSizeForX()
                           : 512;
  if (half_slices <= 0 || half_slices > max_wg_x ||
      half_slices > max_wg_total) {
    return NotMatched();
  }

  std::optional<GpuModelBuilder::TensorHandle> shared_pos;
  int total_heads = 0;
  int gamma_count = 0;
  std::vector<int> head_offsets;
  std::vector<int> gamma_slice_offsets;
  std::vector<int> rope_ts_slice_offsets;
  std::vector<std::pair<float, float>> unique_rope_ts;
  bool any_gpu_pow_rope = false;
  head_offsets.reserve(branches.size());
  gamma_slice_offsets.reserve(branches.size());
  rope_ts_slice_offsets.reserve(branches.size());
  for (const auto& br : branches) {
    if (br.spec.num_tokens != 1 || br.spec.head_dim != head_dim) {
      return NotMatched();
    }
    head_offsets.push_back(total_heads);
    total_heads += br.spec.num_heads;
    if (br.spec.has_rope) {
      if (!br.position.has_value()) return NotMatched();
      if (shared_pos.has_value()) {
        if (shared_pos->id != br.position->id) return NotMatched();
      } else {
        shared_pos = br.position;
      }
    }
    if (br.spec.gamma.has_value()) {
      gamma_slice_offsets.push_back(gamma_count * total_slices);
      ++gamma_count;
    } else {
      gamma_slice_offsets.push_back(-1);
    }
  }
  for (const auto& br : branches) {
    if (br.spec.has_rope && br.spec.rope_attr.min_timescale > 0.0f &&
        br.spec.rope_attr.max_timescale > 0.0f) {
      const std::pair<float, float> key = {br.spec.rope_attr.min_timescale,
                                           br.spec.rope_attr.max_timescale};
      int idx = -1;
      for (size_t i = 0; i < unique_rope_ts.size(); ++i) {
        if (unique_rope_ts[i] == key) {
          idx = static_cast<int>(i);
          break;
        }
      }
      if (idx < 0) {
        idx = static_cast<int>(unique_rope_ts.size());
        unique_rope_ts.push_back(key);
      }
      rope_ts_slice_offsets.push_back(gamma_count * total_slices +
                                      idx * half_slices);
    } else {
      if (br.spec.has_rope) any_gpu_pow_rope = true;
      rope_ts_slice_offsets.push_back(-1);
    }
  }
  const int total_const_elems =
      gamma_count * head_dim +
      static_cast<int>(unique_rope_ts.size()) * (head_dim / 2);

  if (ExceedsMultiNormRopeBindingLimits(gpu_info, branches, shared_pos,
                                        total_const_elems > 0,
                                        total_const_elems)) {
    return NotMatched();
  }

  auto op = std::make_unique<FusedNormRopeOp>(/*num_tokens=*/1, total_heads,
                                              half_slices, /*wg_tokens=*/1);
  op->work_group_size_ = int3(half_slices, 1, 1);

  std::vector<ValueId> src_ids;
  std::vector<ValueId> dst_ids;
  src_ids.reserve(branches.size() + (shared_pos.has_value() ? 1 : 0));
  dst_ids.reserve(branches.size());
  for (size_t b = 0; b < branches.size(); ++b) {
    op->AddSrcTensor(absl::StrCat("src_", b), branches[b].src.tensor_desc);
    src_ids.push_back(branches[b].src.id);
    op->AddDstTensor(absl::StrCat("dst_", b), branches[b].dst.tensor_desc);
    dst_ids.push_back(branches[b].dst.id);
  }
  if (shared_pos.has_value()) {
    op->AddSrcTensor("position", shared_pos->tensor_desc);
    src_ids.push_back(shared_pos->id);
  }

  op->args_.AddInt("total_slices", total_slices);
  op->args_.AddInt("half_slices", half_slices);
  op->args_.AddFloat("inv_head_dim", 1.0f / static_cast<float>(head_dim));
  if (any_gpu_pow_rope) {
    op->args_.AddInt("head_dim", head_dim);
  }

  if (total_const_elems > 0) {
    Tensor<Linear, DataType::kFloat32> gamma_all;
    gamma_all.shape = Linear(total_const_elems);
    gamma_all.data.reserve(total_const_elems);
    for (const auto& br : branches) {
      if (br.spec.gamma.has_value()) {
        gamma_all.data.insert(gamma_all.data.end(), br.spec.gamma->data.begin(),
                              br.spec.gamma->data.end());
      }
    }
    for (const auto& [min_ts, max_ts] : unique_rope_ts) {
      RoPEAttributes tmp;
      tmp.min_timescale = min_ts;
      tmp.max_timescale = max_ts;
      const std::vector<float> inv_ts = ComputeRopeInvTimescales(head_dim, tmp);
      gamma_all.data.insert(gamma_all.data.end(), inv_ts.begin(), inv_ts.end());
    }
    TensorDescriptor gamma_desc = CreateConstantLinearTensorDescriptor(
        gpu_info, DataType::kFloat32, gamma_all);
    op->args_.AddObject(
        "gamma_all", std::make_unique<TensorDescriptor>(std::move(gamma_desc)));
  }

  for (size_t b = 0; b < branches.size(); ++b) {
    const auto& spec = branches[b].spec;
    const DataType src_dtype = branches[b].src.tensor_desc.GetDataType();
    const DataType dst_dtype = branches[b].dst.tensor_desc.GetDataType();
    op->args_.AddFloat(absl::StrCat("eps_", b), spec.epsilon);
    if (spec.has_rope) {
      if (rope_ts_slice_offsets[b] < 0) {
        op->args_.AddFloat(absl::StrCat("min_ts_", b),
                           spec.rope_attr.min_timescale);
        op->args_.AddFloat(absl::StrCat("max_ts_", b),
                           spec.rope_attr.max_timescale);
      }
      if (spec.rope_attr.proportion < 1.0f) {
        op->args_.AddFloat(absl::StrCat("prop_", b), spec.rope_attr.proportion);
      }
    }
    if (spec.mul_scalar.has_value()) {
      op->args_.AddFloat(absl::StrCat("mul_scalar_", b), *spec.mul_scalar,
                         DataType::kFloat16);
    }
    if (spec.output_layout == NormRopeOutputLayout::kGqa) {
      op->args_.AddInt(absl::StrCat("gqa_g_", b), spec.gqa_group_size);
    }
    for (size_t i = 0; i < spec.src_qdqs.size(); ++i) {
      AddInlineQdqUniforms(op.get(), absl::StrCat("src_", b, "_qdq", i),
                           src_dtype, gpu_info, spec.src_qdqs[i]);
    }
    for (size_t i = 0; i < spec.dst_qdqs.size(); ++i) {
      AddInlineQdqUniforms(op.get(), absl::StrCat("dst_", b, "_qdq", i),
                           dst_dtype, gpu_info, spec.dst_qdqs[i]);
    }
  }

  const bool use_wave32 = UseWave32Reduce(gpu_info);
  const bool need_webgpu_subgroups =
      gpu_info.IsApiWebGpu() && use_wave32 &&
      (half_slices == 32 || (half_slices > 32 && half_slices % 32 == 0));
  const std::string pos_batch =
      (shared_pos.has_value() && shared_pos->tensor_desc.HasAxis(Axis::kBatch))
          ? ", 0"
          : "";

  std::string pow_fn = "pow";
  std::string sin_fn = "sin";
  std::string cos_fn = "cos";
  if (gpu_info.IsAdreno() && gpu_info.IsApiOpenCl()) {
    pow_fn = "native_powr";
    sin_fn = "native_sin";
    cos_fn = "native_cos";
  }

  std::string c;
  if (need_webgpu_subgroups) {
    c += "enable subgroups;\n";
  }
  c += "MAIN_FUNCTION($0) {\n";
  c += "  int S = ucl::GetLocalId<0>();\n";
  c += "  int g_h = ucl::GetGroupId<1>();\n";
  c += "  float4 val0 = ucl::Init<float4>(0.0f);\n";
  c += "  float4 val1 = ucl::Init<float4>(0.0f);\n";

  // 1. Branch-uniform source load (+ optional source QDQ).
  for (size_t b = 0; b < branches.size(); ++b) {
    const auto& spec = branches[b].spec;
    const int head_end = head_offsets[b] + spec.num_heads;
    if (b == 0) {
      absl::StrAppend(&c, "  if (g_h < ", head_end, ") {\n");
    } else if (b + 1 < branches.size()) {
      absl::StrAppend(&c, "  } else if (g_h < ", head_end, ") {\n");
    } else {
      c += "  } else {\n";
    }
    const std::string h_expr =
        head_offsets[b] == 0 ? "g_h"
                             : absl::StrCat("(g_h - ", head_offsets[b], ")");
    const std::string src_batch =
        branches[b].src.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
    absl::StrAppend(&c, "    int base_slice = ", h_expr,
                    " * args.total_slices;\n");
    if (spec.src_qdqs.empty()) {
      absl::StrAppend(&c, "    val0 = args.src_", b,
                      ".Read<float>(0, 0, base_slice + S", src_batch, ");\n");
      absl::StrAppend(&c, "    val1 = args.src_", b,
                      ".Read<float>(0, 0, base_slice + S + args.half_slices",
                      src_batch, ");\n");
    } else {
      const DataType src_dtype = branches[b].src.tensor_desc.GetDataType();
      const std::string src_vec = ::ml_drift::ToUclDataType(src_dtype, 4);
      absl::StrAppend(&c, "    ", src_vec, " raw0 = args.src_", b,
                      ".Read(0, 0, base_slice + S", src_batch, ");\n");
      absl::StrAppend(&c, "    ", src_vec, " raw1 = args.src_", b,
                      ".Read(0, 0, base_slice + S + args.half_slices",
                      src_batch, ");\n");
      for (size_t i = 0; i < spec.src_qdqs.size(); ++i) {
        const std::string p = absl::StrCat("src_", b, "_qdq", i);
        AppendInlineQdqApply(&c, p, "raw0", src_dtype, gpu_info,
                             spec.src_qdqs[i]);
        AppendInlineQdqApply(&c, p, "raw1", src_dtype, gpu_info,
                             spec.src_qdqs[i]);
      }
      c += "    val0 = ucl::Convert<float4>(raw0);\n";
      c += "    val1 = ucl::Convert<float4>(raw1);\n";
    }
  }
  c += "  }\n";

  // 2. Common workgroup sum-of-squares reduction (outside any branch so WGSL
  // uniformity analysis always sees the barrier/subgroup op at top level).
  c += "  float partial_sq = dot(val0, val0) + dot(val1, val1);\n";
  AppendWorkGroupFloatSum(&c, gpu_info, half_slices, "S", "partial_sq",
                          "sum_sq", "shared_sum");

  // 3. Branch-uniform norm scale, optional RoPE, scalar Mul, QDQ, and store.
  for (size_t b = 0; b < branches.size(); ++b) {
    const auto& spec = branches[b].spec;
    const int head_end = head_offsets[b] + spec.num_heads;
    if (b == 0) {
      absl::StrAppend(&c, "  if (g_h < ", head_end, ") {\n");
    } else if (b + 1 < branches.size()) {
      absl::StrAppend(&c, "  } else if (g_h < ", head_end, ") {\n");
    } else {
      c += "  } else {\n";
    }
    const std::string h_expr =
        head_offsets[b] == 0 ? "g_h"
                             : absl::StrCat("(g_h - ", head_offsets[b], ")");
    absl::StrAppend(&c, "    int h = ", h_expr, ";\n");
    absl::StrAppend(&c,
                    "    float inv_std = rsqrt(sum_sq * args.inv_head_dim + "
                    "args.eps_",
                    b, ");\n");
    c += "    val0 = val0 * inv_std;\n";
    c += "    val1 = val1 * inv_std;\n";
    if (gamma_slice_offsets[b] >= 0) {
      const std::string g_base =
          gamma_slice_offsets[b] == 0
              ? "S"
              : absl::StrCat(gamma_slice_offsets[b], " + S");
      absl::StrAppend(&c, "    val0 = val0 * args.gamma_all.Read<float>(",
                      g_base, ");\n");
      absl::StrAppend(&c, "    val1 = val1 * args.gamma_all.Read<float>(",
                      g_base, " + args.half_slices);\n");
    }
    c += "    half4 out0 = ucl::Convert<half4>(val0);\n";
    c += "    half4 out1 = ucl::Convert<half4>(val1);\n";

    if (spec.has_rope) {
      c += "    {\n";
      if (rope_ts_slice_offsets[b] >= 0) {
        const std::string ts_idx =
            rope_ts_slice_offsets[b] == 0
                ? "S"
                : absl::StrCat(rope_ts_slice_offsets[b], " + S");
        const std::string rope_body = absl::Substitute(
            R"(        float pos_scalar;
        if (args.position.Channels() > 1) {
          args.position.ReadPerChannel<float>(pos_scalar, 0, 0, 0$2);
        } else {
          pos_scalar = args.position.Read<float>(0, 0, 0$2).x;
        }
        float4 sinusoid_inp = ucl::Init<float4>(pos_scalar) * args.gamma_all.Read<float>($3);
        half4 sin_val = ucl::Convert<half4>($0(sinusoid_inp));
        half4 cos_val = ucl::Convert<half4>($1(sinusoid_inp));
        half4 r0 = out0 * cos_val - out1 * sin_val;
        half4 r1 = out1 * cos_val + out0 * sin_val;
        out0 = r0;
        out1 = r1;
)",
            sin_fn, cos_fn, pos_batch, ts_idx);
        if (spec.rope_attr.proportion < 1.0f) {
          absl::StrAppend(&c,
                          "      if (ucl::Convert<float>(2 * (S * 4 + 3)) * "
                          "args.inv_head_dim < args.prop_",
                          b, ") {\n", rope_body, "      }\n");
        } else {
          c += rope_body;
        }
      } else {
        c += "      float inv_dst_ch = 1.0f / "
             "ucl::Convert<float>(args.head_dim);\n";
        c += "      int4 p = S * 4 + ucl::Init<int4>(0, 1, 2, 3);\n";
        c += "      float4 fraction = 2.0f * ucl::Convert<float4>(p) * "
             "inv_dst_ch;\n";
        const std::string rope_body = absl::Substitute(
            R"(        float pos_scalar;
        if (args.position.Channels() > 1) {
          args.position.ReadPerChannel<float>(pos_scalar, 0, 0, 0$3);
        } else {
          pos_scalar = args.position.Read<float>(0, 0, 0$3).x;
        }
        float4 pos_val = ucl::Init<float4>(pos_scalar);
        float4 min_timescale = ucl::Init<float4>(args.min_ts_$4);
        float4 max_timescale = ucl::Init<float4>(args.max_ts_$4);
        float4 timescale = min_timescale * $0(max_timescale / min_timescale, fraction);
        float4 sinusoid_inp = pos_val / timescale;
        half4 sin_val = ucl::Convert<half4>($1(sinusoid_inp));
        half4 cos_val = ucl::Convert<half4>($2(sinusoid_inp));
        half4 r0 = out0 * cos_val - out1 * sin_val;
        half4 r1 = out1 * cos_val + out0 * sin_val;
        out0 = r0;
        out1 = r1;
)",
            pow_fn, sin_fn, cos_fn, pos_batch, b);
        if (spec.rope_attr.proportion < 1.0f) {
          absl::StrAppend(&c, "      if (fraction.w < args.prop_", b, ") {\n",
                          rope_body, "      }\n");
        } else {
          c += rope_body;
        }
      }
      c += "    }\n";
    }

    if (spec.mul_scalar.has_value()) {
      absl::StrAppend(&c, "    out0 = out0 * ucl::Init<half4>(args.mul_scalar_",
                      b, ");\n");
      absl::StrAppend(&c, "    out1 = out1 * ucl::Init<half4>(args.mul_scalar_",
                      b, ");\n");
    }

    const DataType dst_dtype = branches[b].dst.tensor_desc.GetDataType();
    const std::string dst_vec = ::ml_drift::ToUclDataType(dst_dtype, 4);
    if (spec.trailing_cast_to_f32) {
      c += "    float4 fout0 = ucl::Convert<float4>(out0);\n";
      c += "    float4 fout1 = ucl::Convert<float4>(out1);\n";
    } else {
      absl::StrAppend(&c, "    ", dst_vec, " fout0 = ucl::Convert<", dst_vec,
                      ">(out0);\n");
      absl::StrAppend(&c, "    ", dst_vec, " fout1 = ucl::Convert<", dst_vec,
                      ">(out1);\n");
    }
    for (size_t i = 0; i < spec.dst_qdqs.size(); ++i) {
      const std::string p = absl::StrCat("dst_", b, "_qdq", i);
      AppendInlineQdqApply(&c, p, "fout0", dst_dtype, gpu_info,
                           spec.dst_qdqs[i]);
      AppendInlineQdqApply(&c, p, "fout1", dst_dtype, gpu_info,
                           spec.dst_qdqs[i]);
    }

    const std::string dst_batch =
        branches[b].dst.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
    std::string dst_x;
    std::string dst_y;
    switch (spec.output_layout) {
      case NormRopeOutputLayout::kTH:
        dst_x = "h";
        dst_y = "0";
        break;
      case NormRopeOutputLayout::kHT:
        dst_x = "0";
        dst_y = "h";
        break;
      case NormRopeOutputLayout::kGqa:
        absl::StrAppend(&c, "    int dst_y = h / args.gqa_g_", b, ";\n");
        absl::StrAppend(&c, "    int dst_x = h % args.gqa_g_", b, ";\n");
        dst_x = "dst_x";
        dst_y = "dst_y";
        break;
    }
    absl::StrAppend(&c, "    args.dst_", b, ".Write(fout0, ", dst_x, ", ",
                    dst_y, ", S", dst_batch, ");\n");
    absl::StrAppend(&c, "    args.dst_", b, ".Write(fout1, ", dst_x, ", ",
                    dst_y, ", S + args.half_slices", dst_batch, ");\n");
  }
  c += "  }\n}\n";

  op->code_ = std::move(c);
  uint64_t flops = 0;
  for (const auto& br : branches) {
    flops += static_cast<uint64_t>(br.spec.num_heads) * head_dim *
             (br.spec.has_rope ? 10 : 4);
  }
  op->flops_ = flops;
  builder->AddGpuOperation(src_ids, dst_ids, std::move(op),
                           "fused_qkv_norm_rope");
  return absl::OkStatus();
}

template <typename Adapter>
struct MatchedNormRopeResult {
  MatchedNormRopeBranch branch;
  const typename Adapter::TensorT* src_tensor = nullptr;
  std::vector<const typename Adapter::OpT*> ops;
};

template <typename Adapter, typename ConsumedSetT>
std::optional<MatchedNormRopeResult<Adapter>> MatchSingleNormRope(
    const typename Adapter::GraphT& graph, typename Adapter::OpIdT first_op_id,
    const ConsumedSetT& consumed_ops, const GpuModelBuilder& readonly_builder) {
  using OpT = typename Adapter::OpT;
  using TensorT = typename Adapter::TensorT;

  const OpT* reshape_in = Adapter::GetOp(graph, first_op_id);
  if (reshape_in == nullptr ||
      consumed_ops.count(Adapter::GetOpId(reshape_in)) != 0 ||
      !IsOp(Adapter::OpName(reshape_in), OperationType::kReshape)) {
    return std::nullopt;
  }
  const TensorT* src_tensor = Adapter::SingleInput(graph, reshape_in);
  const TensorT* reshaped_tensor = Adapter::SingleOutput(graph, reshape_in);
  if (src_tensor == nullptr || reshaped_tensor == nullptr) return std::nullopt;

  auto src_handle =
      readonly_builder.GetTensor(Adapter::TensorValueId(src_tensor));
  auto reshaped_handle =
      readonly_builder.GetTensor(Adapter::TensorValueId(reshaped_tensor));
  if (!src_handle.ok() || !reshaped_handle.ok()) return std::nullopt;
  if (src_handle->tensor_desc.HasAxis(Axis::kDepth) ||
      reshaped_handle->tensor_desc.HasAxis(Axis::kDepth)) {
    return std::nullopt;
  }
  if (src_handle->tensor_desc.GetDataType() != DataType::kFloat16 ||
      reshaped_handle->tensor_desc.GetDataType() != DataType::kFloat16) {
    return std::nullopt;
  }

  const BHWC src_shape = src_handle->tensor_desc.GetBHWCShape();
  const BHWC mid_shape = reshaped_handle->tensor_desc.GetBHWCShape();
  // Match `[1, 1, T, H * D] -> [1, T, H, D]` with `D % 8 == 0`.
  if (src_shape.b != 1 || src_shape.h != 1 || src_shape.w < 1 ||
      mid_shape.b != 1 || mid_shape.h != src_shape.w || mid_shape.w < 1 ||
      mid_shape.c < 8 || mid_shape.c % 8 != 0 ||
      mid_shape.w * mid_shape.c != src_shape.c) {
    return std::nullopt;
  }

  FusedNormRopeSpec spec;
  spec.num_tokens = src_shape.w;
  spec.num_heads = mid_shape.w;
  spec.head_dim = mid_shape.c;

  std::vector<const OpT*> ops = {reshape_in};
  const TensorT* cur = reshaped_tensor;

  // Optional QDQ(s) on `reshaped_tensor` (FP16) before Cast(F16->F32).
  while (true) {
    const OpT* next = Adapter::SingleConsumer(graph, cur);
    if (next == nullptr || consumed_ops.count(Adapter::GetOpId(next)) != 0 ||
        !IsOp(Adapter::OpName(next), OperationType::kQuantizeAndDequantize) ||
        Adapter::SingleInput(graph, next) != cur) {
      break;
    }
    const auto* qdq_attr = std::any_cast<QuantizeAndDequantizeAttributes>(
        &Adapter::OpAttributes(next));
    const TensorT* next_out = Adapter::SingleOutput(graph, next);
    if (qdq_attr == nullptr || !IsValidQdqAttr(*qdq_attr) ||
        next_out == nullptr) {
      break;
    }
    auto next_h = readonly_builder.GetTensor(Adapter::TensorValueId(next_out));
    if (!next_h.ok() ||
        next_h->tensor_desc.GetDataType() != DataType::kFloat16) {
      break;
    }
    ops.push_back(next);
    spec.src_qdqs.push_back(*qdq_attr);
    cur = next_out;
  }

  // Require `Cast(F16->F32) -> RmsNorm -> Cast(F32->F16)`.
  const OpT* cast_f32 = Adapter::SingleConsumer(graph, cur);
  if (cast_f32 == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast_f32)) != 0 ||
      !IsOp(Adapter::OpName(cast_f32), OperationType::kCast) ||
      Adapter::SingleInput(graph, cast_f32) != cur) {
    return std::nullopt;
  }
  const TensorT* f32_in = Adapter::SingleOutput(graph, cast_f32);
  auto f32_in_h =
      f32_in == nullptr
          ? absl::NotFoundError("")
          : readonly_builder.GetTensor(Adapter::TensorValueId(f32_in));
  if (!f32_in_h.ok() ||
      (f32_in_h->tensor_desc.GetDataType() != DataType::kFloat32 &&
       f32_in_h->tensor_desc.GetDataType() != DataType::kFloat16)) {
    return std::nullopt;
  }

  const OpT* norm_op = Adapter::SingleConsumer(graph, f32_in);
  if (norm_op == nullptr ||
      consumed_ops.count(Adapter::GetOpId(norm_op)) != 0 ||
      !IsOp(Adapter::OpName(norm_op), OperationType::kRmsNorm) ||
      Adapter::SingleInput(graph, norm_op) != f32_in) {
    return std::nullopt;
  }
  const auto* norm_attr =
      std::any_cast<RmsNormAttributes>(&Adapter::OpAttributes(norm_op));
  const TensorT* f32_out = Adapter::SingleOutput(graph, norm_op);
  if (norm_attr == nullptr || norm_attr->bias.has_value() ||
      f32_out == nullptr) {
    return std::nullopt;
  }
  if (norm_attr->scale.has_value() &&
      norm_attr->scale->shape.v != spec.head_dim) {
    return std::nullopt;
  }

  const OpT* cast_f16 = Adapter::SingleConsumer(graph, f32_out);
  if (cast_f16 == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast_f16)) != 0 ||
      !IsOp(Adapter::OpName(cast_f16), OperationType::kCast) ||
      Adapter::SingleInput(graph, cast_f16) != f32_out) {
    return std::nullopt;
  }
  const TensorT* f16_normed = Adapter::SingleOutput(graph, cast_f16);
  auto f16_normed_h =
      f16_normed == nullptr
          ? absl::NotFoundError("")
          : readonly_builder.GetTensor(Adapter::TensorValueId(f16_normed));
  if (!f16_normed_h.ok() ||
      f16_normed_h->tensor_desc.GetDataType() != DataType::kFloat16) {
    return std::nullopt;
  }

  spec.epsilon = norm_attr->epsilon;
  spec.gamma = norm_attr->scale;
  ops.push_back(cast_f32);
  ops.push_back(norm_op);
  ops.push_back(cast_f16);
  cur = f16_normed;

  // Check for Branch A: `[1, T, H, D] -> [1, H, T, D]` (or single-token GQA
  // `[1, 1, H, D] -> [1, H_kv, G, D]` with `H_kv * G == H`) layout op + `RoPE`.
  std::optional<GpuModelBuilder::TensorHandle> position_handle;
  auto match_to_ht_or_gqa_layout =
      [&](const OpT* layout_op,
          const TensorT* in_t) -> std::pair<const TensorT*, int> {
    if (layout_op == nullptr ||
        consumed_ops.count(Adapter::GetOpId(layout_op)) != 0 ||
        Adapter::SingleInput(graph, layout_op) != in_t) {
      return {nullptr, 0};
    }
    const TensorT* out_t = Adapter::SingleOutput(graph, layout_op);
    if (out_t == nullptr) return {nullptr, 0};
    auto out_h = readonly_builder.GetTensor(Adapter::TensorValueId(out_t));
    if (!out_h.ok() || out_h->tensor_desc.HasAxis(Axis::kDepth)) {
      return {nullptr, 0};
    }
    const BHWC s = out_h->tensor_desc.GetBHWCShape();
    if (s == BHWC(1, spec.num_heads, spec.num_tokens, spec.head_dim)) {
      if ((spec.num_tokens == 1 || spec.num_heads == 1) &&
          IsOp(Adapter::OpName(layout_op), OperationType::kReshape)) {
        return {out_t, 1};
      }
      if (IsOp(Adapter::OpName(layout_op), OperationType::kTranspose) &&
          IsSwapHWTranspose(Adapter::OpAttributes(layout_op))) {
        return {out_t, 1};
      }
      return {nullptr, 0};
    }
    if (spec.num_tokens == 1 &&
        IsOp(Adapter::OpName(layout_op), OperationType::kReshape) && s.b == 1 &&
        s.h >= 1 && s.w > 1 && s.h * s.w == spec.num_heads &&
        s.c == spec.head_dim) {
      return {out_t, s.w};
    }
    return {nullptr, 0};
  };

  if (const OpT* layout_op = Adapter::SingleConsumer(graph, cur)) {
    const auto [ht_tensor, gqa_g] = match_to_ht_or_gqa_layout(layout_op, cur);
    if (ht_tensor != nullptr) {
      const OpT* rope_op = Adapter::SingleConsumer(graph, ht_tensor);
      if (rope_op != nullptr &&
          consumed_ops.count(Adapter::GetOpId(rope_op)) == 0 &&
          IsOp(Adapter::OpName(rope_op), OperationType::kRope)) {
        const std::vector<const TensorT*> rope_ins =
            Adapter::FindInputs(graph, rope_op);
        const TensorT* rope_out = Adapter::SingleOutput(graph, rope_op);
        if (rope_ins.size() == 2 && rope_ins[0] == ht_tensor &&
            rope_out != nullptr && rope_ins[1] != nullptr &&
            IsTensorReady<Adapter>(graph, rope_ins[1], consumed_ops)) {
          RoPEAttributes rope_attr;
          if (Adapter::OpAttributes(rope_op).has_value()) {
            if (const auto* r = std::any_cast<RoPEAttributes>(
                    &Adapter::OpAttributes(rope_op))) {
              rope_attr = *r;
            }
          }
          auto pos_h =
              readonly_builder.GetTensor(Adapter::TensorValueId(rope_ins[1]));
          auto rope_out_h =
              readonly_builder.GetTensor(Adapter::TensorValueId(rope_out));
          const BHWC expected_rope_shape(1, spec.num_heads / gqa_g,
                                         gqa_g * spec.num_tokens,
                                         spec.head_dim);
          const bool pos_ok =
              pos_h.ok() && !pos_h->tensor_desc.HasAxis(Axis::kDepth) &&
              pos_h->tensor_desc.GetBHWCShape().b == 1 &&
              (gqa_g == 1 || (pos_h->tensor_desc.GetBHWCShape().w == 1 &&
                              pos_h->tensor_desc.GetBHWCShape().c == 1));
          if (rope_attr.kernel_type == RoPEKernelType::kPlanar1D && pos_ok &&
              rope_out_h.ok() &&
              rope_out_h->tensor_desc.GetDataType() == DataType::kFloat16 &&
              rope_out_h->tensor_desc.GetBHWCShape() == expected_rope_shape) {
            spec.has_rope = true;
            spec.rope_attr = rope_attr;
            spec.output_layout = gqa_g > 1 ? NormRopeOutputLayout::kGqa
                                           : NormRopeOutputLayout::kHT;
            spec.gqa_group_size = gqa_g;
            position_handle = *std::move(pos_h);
            ops.push_back(layout_op);
            ops.push_back(rope_op);
            cur = rope_out;
          }
        }
      }
    }
  }

  // Optional scalar Mul after RoPE (e.g. query rescale scalar).
  if (spec.has_rope) {
    const OpT* mul_op = Adapter::SingleConsumer(graph, cur);
    if (mul_op != nullptr &&
        consumed_ops.count(Adapter::GetOpId(mul_op)) == 0 &&
        IsOp(Adapter::OpName(mul_op), OperationType::kMul) &&
        Adapter::SingleInput(graph, mul_op) == cur) {
      const auto* mul_attr =
          std::any_cast<ElementwiseAttributes>(&Adapter::OpAttributes(mul_op));
      const float* scalar =
          mul_attr == nullptr ? nullptr
                              : ::ml_drift::GetIfFloatScalar(&mul_attr->param);
      const TensorT* mul_out = Adapter::SingleOutput(graph, mul_op);
      if (scalar != nullptr && std::isfinite(*scalar) && mul_out != nullptr) {
        auto mul_h =
            readonly_builder.GetTensor(Adapter::TensorValueId(mul_out));
        if (mul_h.ok() &&
            mul_h->tensor_desc.GetDataType() == DataType::kFloat16) {
          spec.mul_scalar = *scalar;
          ops.push_back(mul_op);
          cur = mul_out;
        }
      }
    }
  }

  // Trailing optional Cast(F16->F32) + QDQ(s).
  DataType cur_dtype = DataType::kFloat16;
  AbsorbTrailingCastAndQdqs<Adapter>(graph, readonly_builder, consumed_ops,
                                     &cur, &cur_dtype, &spec.dst_qdqs, &ops);

  // Optional trailing layout op:
  // - If `kHT`: GQA Reshape `[1, H, T, D] -> [1, H_kv, (H/H_kv)*T, D]`.
  // - If `kTH` (V path): `[1, T, H, D] -> [1, H, T, D]` Reshape (T==1) or
  //   Transpose(0, 2, 1, 3).
  if (spec.output_layout == NormRopeOutputLayout::kHT) {
    const OpT* gqa_op = Adapter::SingleConsumer(graph, cur);
    if (gqa_op != nullptr &&
        consumed_ops.count(Adapter::GetOpId(gqa_op)) == 0 &&
        IsOp(Adapter::OpName(gqa_op), OperationType::kReshape) &&
        Adapter::SingleInput(graph, gqa_op) == cur) {
      const TensorT* gqa_out = Adapter::SingleOutput(graph, gqa_op);
      if (gqa_out != nullptr) {
        auto gqa_h =
            readonly_builder.GetTensor(Adapter::TensorValueId(gqa_out));
        if (gqa_h.ok() && !gqa_h->tensor_desc.HasAxis(Axis::kDepth) &&
            gqa_h->tensor_desc.GetDataType() == cur_dtype) {
          const BHWC gs = gqa_h->tensor_desc.GetBHWCShape();
          if (gs.b == 1 && gs.h >= 1 && spec.num_heads % gs.h == 0 &&
              gs.c == spec.head_dim &&
              gs.w == (spec.num_heads / gs.h) * spec.num_tokens) {
            spec.output_layout = NormRopeOutputLayout::kGqa;
            spec.gqa_group_size = spec.num_heads / gs.h;
            ops.push_back(gqa_op);
            cur = gqa_out;
          }
        }
      }
    }
  } else if (spec.output_layout == NormRopeOutputLayout::kTH) {
    const OpT* layout_op = Adapter::SingleConsumer(graph, cur);
    const auto [ht_out, gqa_g] = match_to_ht_or_gqa_layout(layout_op, cur);
    if (ht_out != nullptr && gqa_g == 1) {
      auto ht_h = readonly_builder.GetTensor(Adapter::TensorValueId(ht_out));
      if (ht_h.ok() && ht_h->tensor_desc.GetDataType() == cur_dtype) {
        spec.output_layout = NormRopeOutputLayout::kHT;
        ops.push_back(layout_op);
        cur = ht_out;
      }
    }
  }

  // Absorb any QDQ placed after the trailing layout op too.
  AbsorbTrailingCastAndQdqs<Adapter>(graph, readonly_builder, consumed_ops,
                                     &cur, &cur_dtype, &spec.dst_qdqs, &ops);
  // The tracked type only turns FP32 when a trailing Cast(F16->F32) was
  // absorbed.
  spec.trailing_cast_to_f32 = cur_dtype == DataType::kFloat32;

  auto dst_handle = readonly_builder.GetTensor(Adapter::TensorValueId(cur));
  if (!dst_handle.ok() || dst_handle->tensor_desc.HasAxis(Axis::kDepth)) {
    return std::nullopt;
  }

  MatchedNormRopeResult<Adapter> res;
  res.branch.spec = std::move(spec);
  res.branch.src = *std::move(src_handle);
  res.branch.position = std::move(position_handle);
  res.branch.dst = *std::move(dst_handle);
  res.src_tensor = src_tensor;
  res.ops = std::move(ops);
  return res;
}

template <typename Adapter, typename ConsumedSetT>
absl::Status TryFusedNormRopeImpl(const GpuInfo& gpu_info,
                                  const typename Adapter::GraphT& graph,
                                  typename Adapter::OpIdT first_op_id,
                                  const ConsumedSetT& consumed_ops,
                                  ConsumedSetT* new_consumed_ops,
                                  GpuModelBuilder* model_builder) {
  if (new_consumed_ops == nullptr || model_builder == nullptr) {
    return absl::InvalidArgumentError("Null consumed set or GpuModelBuilder.");
  }
  using OpT = typename Adapter::OpT;
  using OpIdT = typename Adapter::OpIdT;
  using TensorT = typename Adapter::TensorT;
  const GpuModelBuilder& readonly_builder = *model_builder;

  auto first = MatchSingleNormRope<Adapter>(graph, first_op_id, consumed_ops,
                                            readonly_builder);
  if (!first.has_value()) {
    return NotMatched();
  }

  // For single-token decode (`num_tokens == 1`), try fusing sibling Q/K/V
  // norm+RoPE branches whose producers share the same pre-attention norm input
  // and have already been lowered (e.g., via `fused_decode_fc_x3`).
  if (first->branch.spec.num_tokens == 1) {
    const TensorT* cur_up = first->src_tensor;
    const OpT* prod_op = Adapter::FindProducer(graph, cur_up);
    while (
        prod_op != nullptr &&
        consumed_ops.count(Adapter::GetOpId(prod_op)) != 0 &&
        IsOp(Adapter::OpName(prod_op), OperationType::kQuantizeAndDequantize)) {
      cur_up = Adapter::SingleInput(graph, prod_op);
      if (cur_up == nullptr) {
        prod_op = nullptr;
        break;
      }
      prod_op = Adapter::FindProducer(graph, cur_up);
    }
    if (prod_op != nullptr &&
        consumed_ops.count(Adapter::GetOpId(prod_op)) != 0) {
      const auto prod_ins = Adapter::FindInputs(graph, prod_op);
      if (!prod_ins.empty() && prod_ins[0] != nullptr) {
        const TensorT* shared_in = prod_ins[0];
        std::vector<MatchedNormRopeBranch> branches;
        branches.push_back(first->branch);
        std::vector<const OpT*> all_ops = first->ops;
        absl::flat_hash_set<OpIdT> claimed_ops;
        for (const OpT* op : first->ops) {
          claimed_ops.insert(Adapter::GetOpId(op));
        }
        std::optional<ValueId> shared_pos_id;
        if (first->branch.spec.has_rope && first->branch.position.has_value()) {
          shared_pos_id = first->branch.position->id;
        }
        constexpr size_t kMaxMultiNormRopeBranches = 3;
        for (const OpT* sib_prod : Adapter::FindConsumers(graph, shared_in)) {
          if (branches.size() >= kMaxMultiNormRopeBranches) break;
          if (sib_prod == nullptr || sib_prod == prod_op ||
              consumed_ops.count(Adapter::GetOpId(sib_prod)) == 0) {
            continue;
          }
          const TensorT* sib_cur = Adapter::SingleOutput(graph, sib_prod);
          if (sib_cur == nullptr) continue;
          // Walk past any already-consumed trailing QDQ(s) absorbed into
          // `sib_prod` (e.g., `fused_decode_fc_x3`).
          while (true) {
            const OpT* next = Adapter::SingleConsumer(graph, sib_cur);
            if (next == nullptr ||
                consumed_ops.count(Adapter::GetOpId(next)) == 0 ||
                !IsOp(Adapter::OpName(next),
                      OperationType::kQuantizeAndDequantize) ||
                Adapter::SingleInput(graph, next) != sib_cur) {
              break;
            }
            const TensorT* next_out = Adapter::SingleOutput(graph, next);
            if (next_out == nullptr) break;
            sib_cur = next_out;
          }
          const OpT* sib_reshape = Adapter::SingleConsumer(graph, sib_cur);
          if (sib_reshape == nullptr ||
              consumed_ops.count(Adapter::GetOpId(sib_reshape)) != 0 ||
              claimed_ops.count(Adapter::GetOpId(sib_reshape)) != 0) {
            continue;
          }
          auto sib =
              MatchSingleNormRope<Adapter>(graph, Adapter::GetOpId(sib_reshape),
                                           consumed_ops, readonly_builder);
          if (!sib.has_value()) continue;
          if (sib->branch.spec.num_tokens != 1 ||
              sib->branch.spec.head_dim != first->branch.spec.head_dim) {
            continue;
          }
          bool overlaps = false;
          for (const OpT* op : sib->ops) {
            if (claimed_ops.count(Adapter::GetOpId(op)) != 0) {
              overlaps = true;
              break;
            }
          }
          if (overlaps) continue;
          if (sib->branch.spec.has_rope) {
            if (!sib->branch.position.has_value()) continue;
            if (shared_pos_id.has_value() &&
                *shared_pos_id != sib->branch.position->id) {
              continue;
            }
            shared_pos_id = sib->branch.position->id;
          }
          branches.push_back(std::move(sib->branch));
          for (const OpT* op : sib->ops) {
            claimed_ops.insert(Adapter::GetOpId(op));
            all_ops.push_back(op);
          }
        }
        if (branches.size() > 1 &&
            AddFusedMultiNormRopeOp(gpu_info, model_builder, branches).ok()) {
          for (const OpT* op : all_ops) {
            new_consumed_ops->insert(Adapter::GetOpId(op));
          }
          return absl::OkStatus();
        }
      }
    }
  }

  if (!AddFusedNormRopeOp(gpu_info, model_builder, first->branch.src,
                          first->branch.position, first->branch.dst,
                          first->branch.spec)
           .ok()) {
    return NotMatched();
  }
  for (const OpT* op : first->ops) {
    new_consumed_ops->insert(Adapter::GetOpId(op));
  }
  return absl::OkStatus();
}

// ============================================================================
// Fused Post-Norm + Residual Add (+ Skip Scale) + Pre-Norm (+ QDQ)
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
  // Prefer `max_wg` threads (512 on Metal = 16 SIMD-groups of 32, 1
  // slice/thread for C=2048; 256 on WebGPU / mobile OpenCL).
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

struct ResidualNormCodegenContext {
  int slices = 0;
  int wg_x = 0;
  int wg_z = 1;
  int k_iters = 0;
  bool all_dchwbc4 = false;
  DataType dst_dtype = DataType::kFloat16;
  std::string dst_vec;
  std::string x_batch;
  std::string r_batch;
  std::string dst_r_batch;
  std::string dst_n_batch;
};

// Emits the 2-D coalesced prefill kernel (`wg_x` contiguous tokens along X,
// `wg_z` channel slices along Z) with `k_iters` scalarized `v0..vN` registers
// unrolled in C++ to avoid thread-private array spilling on WGSL/OpenCL.
std::string BuildPostNormResidualPreNorm2DPrefillCode(
    const GpuInfo& gpu_info, const FusedResidualNormSpec& spec,
    const ResidualNormCodegenContext& ctx) {
  // ML Drift links a single elementwise consumer of an op's first output into
  // that op, which it supports for `Write` but not for `WriteLinear`. The
  // residual output is always first, so only the norm output can use
  // `WriteLinear`, and only when the residual output is emitted before it.
  const bool norm_write_linear = ctx.all_dchwbc4 && spec.emit_res_out;
  const bool exact_div = (ctx.slices % ctx.wg_z) == 0;

  std::string c;
  c += "MAIN_FUNCTION($0) {\n";
  absl::StrAppend(&c, "  __local float smem1[", ctx.wg_z, "][", ctx.wg_x,
                  "];\n");
  absl::StrAppend(&c, "  __local float smem2[", ctx.wg_z, "][", ctx.wg_x,
                  "];\n");
  c += "  int t = ucl::GetGlobalId<0>();\n";
  c += "  int tx = ucl::GetLocalId<0>();\n";
  c += "  int tz = ucl::GetLocalId<2>();\n";
  c += "  bool in_bounds = t < args.num_tokens;\n";
  c += "  int t_clamped = min(t, args.num_tokens - 1);\n";
  if (ctx.all_dchwbc4) {
    if (!ctx.x_batch.empty()) {
      c += "  args.x_in.SetBatchRef(0);\n";
    }
    if (!ctx.r_batch.empty()) {
      c += "  args.res_in.SetBatchRef(0);\n";
    }
    if (norm_write_linear && !ctx.dst_n_batch.empty()) {
      c += "  args.dst_norm.SetBatchRef(0);\n";
    }
    if (ctx.k_iters > 1) {
      absl::StrAppend(&c, "  int x_step = ", ctx.wg_z,
                      " * args.x_in.SliceStride();\n");
    }
    c += "  int x_addr = args.x_in.GetAddress(t_clamped, 0, tz);\n";
  }

  c += "  float partial1 = 0.0f;\n";
  for (int i = 0; i < ctx.k_iters; ++i) {
    const std::string s_expr =
        i == 0 ? "tz" : absl::StrCat("(tz + ", i * ctx.wg_z, ")");
    absl::StrAppend(&c, "  half4 v", i, " = ucl::Init<half4>(0.0f);\n");
    if (!exact_div) {
      absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
    }
    if (ctx.all_dchwbc4) {
      absl::StrAppend(&c, "    v", i, " = args.x_in.Read(x_addr);\n");
      if (i + 1 < ctx.k_iters) {
        c += "    x_addr += x_step;\n";
      }
    } else {
      absl::StrAppend(&c, "    v", i, " = args.x_in.Read(t_clamped, 0, ",
                      s_expr, ctx.x_batch, ");\n");
    }
    absl::StrAppend(&c, "    float4 xf", i, " = ucl::Convert<float4>(v", i,
                    ");\n");
    absl::StrAppend(&c, "    partial1 += dot(xf", i, ", xf", i, ");\n");
    if (!exact_div) {
      c += "  }\n";
    }
  }

  c += "  smem1[tz][tx] = partial1;\n";
  c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  c += "  if (tz == 0) {\n";
  c += "    float acc = smem1[0][tx];\n";
  absl::StrAppend(&c, "    for (int z = 1; z < ", ctx.wg_z, "; ++z) {\n");
  c += "      acc += smem1[z][tx];\n";
  c += "    }\n";
  c += "    smem1[0][tx] = acc;\n";
  c += "  }\n";
  c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  c += "  float inv_std1 = rsqrt(smem1[0][tx] * args.inv_ch_count + "
       "args.eps1);\n";

  if (ctx.all_dchwbc4) {
    if (ctx.k_iters > 1) {
      absl::StrAppend(&c, "  int r_step = ", ctx.wg_z,
                      " * args.res_in.SliceStride();\n");
    }
    c += "  int r_addr = args.res_in.GetAddress(t_clamped, 0, tz);\n";
  }
  c += "  float partial2 = 0.0f;\n";
  for (int i = 0; i < ctx.k_iters; ++i) {
    const std::string s_expr =
        i == 0 ? "tz" : absl::StrCat("(tz + ", i * ctx.wg_z, ")");
    if (!exact_div) {
      absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
    }
    absl::StrAppend(&c, "    float4 n1_", i, " = ucl::Convert<float4>(v", i,
                    ") * inv_std1;\n");
    if (spec.gamma1.has_value()) {
      absl::StrAppend(&c, "    n1_", i, " = n1_", i,
                      " * args.gamma1.Read<float>(", s_expr, ");\n");
    }
    if (ctx.all_dchwbc4) {
      absl::StrAppend(&c, "    half4 r", i,
                      " = args.res_in.Read(r_addr) + ucl::Convert<half4>(n1_",
                      i, ");\n");
      if (i + 1 < ctx.k_iters) {
        c += "    r_addr += r_step;\n";
      }
    } else {
      absl::StrAppend(&c, "    half4 r", i,
                      " = args.res_in.Read(t_clamped, 0, ", s_expr, ctx.r_batch,
                      ") + ucl::Convert<half4>(n1_", i, ");\n");
    }
    if (spec.skip_scale.has_value()) {
      absl::StrAppend(&c, "    r", i, " = r", i,
                      " * ucl::Init<half4>(args.skip_scale);\n");
    }
    if (spec.emit_res_out) {
      c += "    if (in_bounds) {\n";
      absl::StrAppend(&c, "      args.dst_res.Write(r", i, ", t_clamped, 0, ",
                      s_expr, ctx.dst_r_batch, ");\n");
      c += "    }\n";
    }
    absl::StrAppend(&c, "    v", i, " = r", i, ";\n");
    absl::StrAppend(&c, "    float4 rf", i, " = ucl::Convert<float4>(r", i,
                    ");\n");
    absl::StrAppend(&c, "    partial2 += dot(rf", i, ", rf", i, ");\n");
    if (!exact_div) {
      c += "  }\n";
    }
  }

  c += "  smem2[tz][tx] = partial2;\n";
  c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  c += "  if (tz == 0) {\n";
  c += "    float acc = smem2[0][tx];\n";
  absl::StrAppend(&c, "    for (int z = 1; z < ", ctx.wg_z, "; ++z) {\n");
  c += "      acc += smem2[z][tx];\n";
  c += "    }\n";
  c += "    smem2[0][tx] = acc;\n";
  c += "  }\n";
  c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  c += "  float inv_std2 = rsqrt(smem2[0][tx] * args.inv_ch_count + "
       "args.eps2);\n";

  if (norm_write_linear) {
    if (ctx.k_iters > 1) {
      absl::StrAppend(&c, "  int dn_step = ", ctx.wg_z,
                      " * args.dst_norm.SliceStride();\n");
    }
    c += "  int dn_addr = args.dst_norm.GetAddress(t_clamped, 0, tz);\n";
  }
  for (int i = 0; i < ctx.k_iters; ++i) {
    const std::string s_expr =
        i == 0 ? "tz" : absl::StrCat("(tz + ", i * ctx.wg_z, ")");
    if (!exact_div) {
      absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
    }
    absl::StrAppend(&c, "    float4 n2_", i, " = ucl::Convert<float4>(v", i,
                    ") * inv_std2;\n");
    if (spec.gamma2.has_value()) {
      absl::StrAppend(&c, "    n2_", i, " = n2_", i,
                      " * args.gamma2.Read<float>(", s_expr, ");\n");
    }
    absl::StrAppend(&c, "    half4 h2_", i, " = ucl::Convert<half4>(n2_", i,
                    ");\n");
    const std::string o_var = absl::StrCat("o", i);
    absl::StrAppend(&c, "    ", ctx.dst_vec, " ", o_var, " = ucl::Convert<",
                    ctx.dst_vec, ">(h2_", i, ");\n");
    for (size_t qi = 0; qi < spec.dst_qdqs.size(); ++qi) {
      AppendInlineQdqApply(&c, absl::StrCat("dst_qdq", qi), o_var,
                           ctx.dst_dtype, gpu_info, spec.dst_qdqs[qi]);
    }
    c += "    if (in_bounds) {\n";
    if (norm_write_linear) {
      absl::StrAppend(&c, "      args.dst_norm.WriteLinear(", o_var,
                      ", dn_addr);\n");
    } else {
      absl::StrAppend(&c, "      args.dst_norm.Write(", o_var,
                      ", t_clamped, 0, ", s_expr, ctx.dst_n_batch, ");\n");
    }
    c += "    }\n";
    if (norm_write_linear && i + 1 < ctx.k_iters) {
      c += "    dn_addr += dn_step;\n";
    }
    if (!exact_div) {
      c += "  }\n";
    }
  }
  c += "}\n";
  return c;
}

// Emits the 1-D single-token/small-batch kernel (`wg_x` threads per token)
// keeping all `k_iters` float4 slices in registers across both norm passes.
std::string BuildPostNormResidualPreNorm1DDecodeCode(
    const GpuInfo& gpu_info, const FusedResidualNormSpec& spec,
    const ResidualNormCodegenContext& ctx) {
  const bool use_wave32 = UseWave32Reduce(gpu_info);
  const bool need_webgpu_subgroups =
      gpu_info.IsApiWebGpu() && use_wave32 &&
      (ctx.wg_x == 32 || (ctx.wg_x > 32 && ctx.wg_x % 32 == 0));
  const bool need_bounds_check = (ctx.slices % ctx.wg_x != 0);

  std::string c;
  if (need_webgpu_subgroups) {
    c += "enable subgroups;\n";
  }
  c += "MAIN_FUNCTION($0) {\n";
  c += "  int tid = ucl::GetLocalId<0>();\n";
  c += "  int t = ucl::GetGroupId<0>();\n";
  c += "  float partial1 = 0.0f;\n";

  // Pass 1 load: keep all `k_iters` float4 slices in registers.
  for (int i = 0; i < ctx.k_iters; ++i) {
    const std::string s_expr =
        i == 0 ? "tid" : absl::StrCat("(tid + ", i * ctx.wg_x, ")");
    absl::StrAppend(&c, "  float4 v", i, " = ucl::Init<float4>(0.0f);\n");
    if (need_bounds_check) {
      absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
    }
    absl::StrAppend(&c, "    v", i, " = args.x_in.Read<float>(t, 0, ", s_expr,
                    ctx.x_batch, ");\n");
    absl::StrAppend(&c, "    partial1 += dot(v", i, ", v", i, ");\n");
    if (need_bounds_check) {
      c += "  }\n";
    }
  }

  AppendWorkGroupFloatSum(&c, gpu_info, ctx.wg_x, "tid", "partial1", "sum_sq1",
                          "smem1");
  c += "  float inv_std1 = rsqrt(sum_sq1 * args.inv_ch_count + args.eps1);\n";
  c += "  float partial2 = 0.0f;\n";

  // Pass 1 finish + Residual Add (+ optional SkipScale) + write `dst_res` +
  // Pass 2 sum-of-squares accumulation directly from registers.
  for (int i = 0; i < ctx.k_iters; ++i) {
    const std::string s_expr =
        i == 0 ? "tid" : absl::StrCat("(tid + ", i * ctx.wg_x, ")");
    if (need_bounds_check) {
      absl::StrAppend(&c, "  if (", s_expr, " < args.slices) {\n");
    }
    absl::StrAppend(&c, "    float4 n1_", i, " = v", i, " * inv_std1;\n");
    if (spec.gamma1.has_value()) {
      absl::StrAppend(&c, "    n1_", i, " = n1_", i,
                      " * args.gamma1.Read<float>(", s_expr, ");\n");
    }
    absl::StrAppend(&c, "    half4 r", i, " = args.res_in.Read(t, 0, ", s_expr,
                    ctx.r_batch, ") + ucl::Convert<half4>(n1_", i, ");\n");
    if (spec.skip_scale.has_value()) {
      absl::StrAppend(&c, "    r", i, " = r", i,
                      " * ucl::Init<half4>(args.skip_scale);\n");
    }
    if (spec.emit_res_out) {
      absl::StrAppend(&c, "    args.dst_res.Write(r", i, ", t, 0, ", s_expr,
                      ctx.dst_r_batch, ");\n");
    }
    absl::StrAppend(&c, "    v", i, " = ucl::Convert<float4>(r", i, ");\n");
    absl::StrAppend(&c, "    partial2 += dot(v", i, ", v", i, ");\n");
    if (need_bounds_check) {
      c += "  }\n";
    }
  }

  AppendWorkGroupFloatSum(&c, gpu_info, ctx.wg_x, "tid", "partial2", "sum_sq2",
                          "smem2");
  c += "  float inv_std2 = rsqrt(sum_sq2 * args.inv_ch_count + args.eps2);\n";

  // Pass 2 finish + optional trailing Cast/QDQ + write `dst_norm`.
  for (int i = 0; i < ctx.k_iters; ++i) {
    const std::string s_expr =
        i == 0 ? "tid" : absl::StrCat("(tid + ", i * ctx.wg_x, ")");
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
    absl::StrAppend(&c, "    ", ctx.dst_vec, " ", o_var, " = ucl::Convert<",
                    ctx.dst_vec, ">(h2_", i, ");\n");
    for (size_t qi = 0; qi < spec.dst_qdqs.size(); ++qi) {
      AppendInlineQdqApply(&c, absl::StrCat("dst_qdq", qi), o_var,
                           ctx.dst_dtype, gpu_info, spec.dst_qdqs[qi]);
    }
    absl::StrAppend(&c, "    args.dst_norm.Write(", o_var, ", t, 0, ", s_expr,
                    ctx.dst_n_batch, ");\n");
    if (need_bounds_check) {
      c += "  }\n";
    }
  }
  c += "}\n";
  return c;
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
    const bool cap_mobile_opencl =
        gpu_info.IsApiOpenCl() && gpu_info.IsMobileGpu();
    const int wg_cap = (all_dchwbc4 && !cap_mobile_opencl) ? 512 : 256;
    const int max_wg_total =
        gpu_info.GetMaxWorkGroupTotalSize() > 0
            ? std::min(wg_cap, gpu_info.GetMaxWorkGroupTotalSize())
            : wg_cap;
    const int max_wg_z = gpu_info.GetMaxWorkGroupSizeForZ() > 0
                             ? gpu_info.GetMaxWorkGroupSizeForZ()
                             : wg_cap;
    // Linear `kDCHWBC4` buffers coalesce 16 tokens along `local_id.x` into full
    // 128-byte cache lines; non-linear texture storage (e.g. Adreno
    // `kTexture2D`) uses `wg_t = 8, wg_z = 32` (256 threads, 16 `half4` slices
    // per thread) to keep texture X reads coalesced while avoiding register
    // spills.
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
  const int k_iters =
      ::ml_drift::DivideRoundUp(slices, use_coalesced_2d ? wg_z : wg_x);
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

  ResidualNormCodegenContext ctx;
  ctx.slices = slices;
  ctx.wg_x = wg_x;
  ctx.wg_z = wg_z;
  ctx.k_iters = k_iters;
  ctx.all_dchwbc4 = all_dchwbc4;
  ctx.dst_dtype = dst_dtype;
  ctx.dst_vec = ::ml_drift::ToUclDataType(dst_dtype, 4);
  ctx.x_batch = x_in.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  ctx.r_batch = res_in.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";
  ctx.dst_r_batch =
      (spec.emit_res_out && dst_res->tensor_desc.HasAxis(Axis::kBatch)) ? ", 0"
                                                                        : "";
  ctx.dst_n_batch = dst_norm.tensor_desc.HasAxis(Axis::kBatch) ? ", 0" : "";

  op->code_ =
      use_coalesced_2d
          ? BuildPostNormResidualPreNorm2DPrefillCode(gpu_info, spec, ctx)
          : BuildPostNormResidualPreNorm1DDecodeCode(gpu_info, spec, ctx);
  op->flops_ = static_cast<uint64_t>(spec.num_tokens) * spec.channels * 10;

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

template <typename Adapter>
struct MatchedCastRmsNormCast {
  const typename Adapter::OpT* cast_in = nullptr;
  const typename Adapter::OpT* norm = nullptr;
  const typename Adapter::OpT* cast_out = nullptr;
  const RmsNormAttributes* norm_attr = nullptr;
  const typename Adapter::TensorT* output = nullptr;
};

// Matches `Cast(-> F32/F16) -> RmsNorm(no bias) -> Cast(-> F16)` starting at
// `cast_in`, verifying that `cast_in` consumes `expected_input` and that any
// RmsNorm scale matches `channels`.
template <typename Adapter, typename ConsumedSetT>
std::optional<MatchedCastRmsNormCast<Adapter>> MatchCastRmsNormCast(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const ConsumedSetT& consumed_ops, const typename Adapter::OpT* cast_in,
    const typename Adapter::TensorT* expected_input, int channels) {
  using OpT = typename Adapter::OpT;
  using TensorT = typename Adapter::TensorT;

  if (cast_in == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast_in)) != 0 ||
      !IsOp(Adapter::OpName(cast_in), OperationType::kCast) ||
      Adapter::SingleInput(graph, cast_in) != expected_input) {
    return std::nullopt;
  }
  const TensorT* norm_in = Adapter::SingleOutput(graph, cast_in);
  if (norm_in == nullptr) return std::nullopt;
  auto norm_in_h = builder.GetTensor(Adapter::TensorValueId(norm_in));
  if (!norm_in_h.ok() ||
      (norm_in_h->tensor_desc.GetDataType() != DataType::kFloat32 &&
       norm_in_h->tensor_desc.GetDataType() != DataType::kFloat16)) {
    return std::nullopt;
  }

  const OpT* norm = Adapter::SingleConsumer(graph, norm_in);
  if (norm == nullptr || consumed_ops.count(Adapter::GetOpId(norm)) != 0 ||
      !IsOp(Adapter::OpName(norm), OperationType::kRmsNorm) ||
      Adapter::SingleInput(graph, norm) != norm_in) {
    return std::nullopt;
  }
  const auto* norm_attr =
      std::any_cast<RmsNormAttributes>(&Adapter::OpAttributes(norm));
  const TensorT* norm_out = Adapter::SingleOutput(graph, norm);
  if (norm_attr == nullptr || norm_attr->bias.has_value() ||
      norm_out == nullptr || !IsPerChannelScale(norm_attr->scale, channels)) {
    return std::nullopt;
  }

  const OpT* cast_out = Adapter::SingleConsumer(graph, norm_out);
  if (cast_out == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast_out)) != 0 ||
      !IsOp(Adapter::OpName(cast_out), OperationType::kCast) ||
      Adapter::SingleInput(graph, cast_out) != norm_out) {
    return std::nullopt;
  }
  const TensorT* f16_out = Adapter::SingleOutput(graph, cast_out);
  if (f16_out == nullptr) return std::nullopt;
  auto f16_out_h = builder.GetTensor(Adapter::TensorValueId(f16_out));
  if (!f16_out_h.ok() ||
      f16_out_h->tensor_desc.GetDataType() != DataType::kFloat16) {
    return std::nullopt;
  }

  return MatchedCastRmsNormCast<Adapter>{cast_in, norm, cast_out, norm_attr,
                                         f16_out};
}

template <typename Adapter>
struct MatchedPostNormEntry {
  GpuModelBuilder::TensorHandle x_in_h;
  BHWC shape;
  MatchedCastRmsNormCast<Adapter> norm;
};

// Matches the entry post-norm block starting at `first_op_id`, validating that
// the input is an FP16 spatial `(1, 1, W, C)` tensor with `C % 4 == 0`.
template <typename Adapter, typename ConsumedSetT>
std::optional<MatchedPostNormEntry<Adapter>> MatchPostNormEntry(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const ConsumedSetT& consumed_ops, typename Adapter::OpIdT first_op_id) {
  const typename Adapter::OpT* cast1_in = Adapter::GetOp(graph, first_op_id);
  if (cast1_in == nullptr ||
      consumed_ops.count(Adapter::GetOpId(cast1_in)) != 0 ||
      !IsOp(Adapter::OpName(cast1_in), OperationType::kCast)) {
    return std::nullopt;
  }
  const typename Adapter::TensorT* x_in = Adapter::SingleInput(graph, cast1_in);
  if (x_in == nullptr) return std::nullopt;
  auto x_in_h = builder.GetTensor(Adapter::TensorValueId(x_in));
  if (!x_in_h.ok() || x_in_h->tensor_desc.HasAxis(Axis::kDepth) ||
      !HasSpatialLayout(x_in_h->tensor_desc) ||
      x_in_h->tensor_desc.GetDataType() != DataType::kFloat16) {
    return std::nullopt;
  }
  const BHWC shape = x_in_h->tensor_desc.GetBHWCShape();
  if (shape.b != 1 || shape.h != 1 || shape.w < 1 || shape.c < 4 ||
      shape.c % 4 != 0) {
    return std::nullopt;
  }
  auto norm = MatchCastRmsNormCast<Adapter>(graph, builder, consumed_ops,
                                            cast1_in, x_in, shape.c);
  if (!norm.has_value()) return std::nullopt;
  return MatchedPostNormEntry<Adapter>{*std::move(x_in_h), shape, *norm};
}

template <typename Adapter>
struct MatchedResidualAdd {
  const typename Adapter::OpT* add_op = nullptr;
  GpuModelBuilder::TensorHandle res_in_h;
  const typename Adapter::TensorT* add_out = nullptr;
};

// Matches binary `Add(res_in, norm_out)` where `res_in` is ready and both
// `res_in` and `add_out` are FP16 spatial tensors matching `shape`.
template <typename Adapter, typename ConsumedSetT>
std::optional<MatchedResidualAdd<Adapter>> MatchResidualAdd(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const ConsumedSetT& consumed_ops, const typename Adapter::TensorT* norm_out,
    const BHWC& shape) {
  using OpT = typename Adapter::OpT;
  using TensorT = typename Adapter::TensorT;

  const OpT* add_op = Adapter::SingleConsumer(graph, norm_out);
  if (add_op == nullptr || consumed_ops.count(Adapter::GetOpId(add_op)) != 0 ||
      !IsOp(Adapter::OpName(add_op), OperationType::kAdd)) {
    return std::nullopt;
  }
  if (Adapter::OpAttributes(add_op).has_value()) {
    if (const auto* add_attr = std::any_cast<ElementwiseAttributes>(
            &Adapter::OpAttributes(add_op));
        add_attr != nullptr &&
        !std::holds_alternative<std::monostate>(add_attr->param)) {
      return std::nullopt;
    }
  }
  const std::vector<const TensorT*> add_ins =
      Adapter::FindInputs(graph, add_op);
  const TensorT* add_out = Adapter::SingleOutput(graph, add_op);
  if (add_ins.size() != 2 || add_out == nullptr) return std::nullopt;
  const TensorT* res_in = add_ins[0] == norm_out
                              ? add_ins[1]
                              : (add_ins[1] == norm_out ? add_ins[0] : nullptr);
  if (res_in == nullptr ||
      !IsTensorReady<Adapter>(graph, res_in, consumed_ops)) {
    return std::nullopt;
  }
  auto res_in_h = builder.GetTensor(Adapter::TensorValueId(res_in));
  auto add_out_h = builder.GetTensor(Adapter::TensorValueId(add_out));
  if (!res_in_h.ok() || !add_out_h.ok() ||
      res_in_h->tensor_desc.HasAxis(Axis::kDepth) ||
      !HasSpatialLayout(res_in_h->tensor_desc) ||
      res_in_h->tensor_desc.GetDataType() != DataType::kFloat16 ||
      res_in_h->tensor_desc.GetBHWCShape() != shape ||
      add_out_h->tensor_desc.GetDataType() != DataType::kFloat16 ||
      add_out_h->tensor_desc.GetBHWCShape() != shape) {
    return std::nullopt;
  }
  return MatchedResidualAdd<Adapter>{add_op, *std::move(res_in_h), add_out};
}

// Absorbs an optional scalar `Mul(skip_scale)` on `*res_tensor`, appending the
// op to `*ops` and recording the scalar in `*skip_scale` on match.
template <typename Adapter, typename ConsumedSetT>
void AbsorbOptionalSkipScaleMul(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const ConsumedSetT& consumed_ops, const BHWC& shape,
    const typename Adapter::TensorT** res_tensor,
    std::optional<float>* skip_scale,
    std::vector<const typename Adapter::OpT*>* ops) {
  const typename Adapter::OpT* skip_mul =
      Adapter::SingleConsumer(graph, *res_tensor);
  if (skip_mul == nullptr ||
      consumed_ops.count(Adapter::GetOpId(skip_mul)) != 0 ||
      !IsOp(Adapter::OpName(skip_mul), OperationType::kMul) ||
      Adapter::SingleInput(graph, skip_mul) != *res_tensor) {
    return;
  }
  const auto* mul_attr =
      std::any_cast<ElementwiseAttributes>(&Adapter::OpAttributes(skip_mul));
  const float* scalar = mul_attr == nullptr
                            ? nullptr
                            : ::ml_drift::GetIfFloatScalar(&mul_attr->param);
  const typename Adapter::TensorT* mul_out =
      Adapter::SingleOutput(graph, skip_mul);
  if (scalar == nullptr || !std::isfinite(*scalar) || mul_out == nullptr) {
    return;
  }
  auto mul_h = builder.GetTensor(Adapter::TensorValueId(mul_out));
  if (!mul_h.ok() || mul_h->tensor_desc.HasAxis(Axis::kDepth) ||
      mul_h->tensor_desc.GetDataType() != DataType::kFloat16 ||
      mul_h->tensor_desc.GetBHWCShape() != shape) {
    return;
  }
  *skip_scale = *scalar;
  ops->push_back(skip_mul);
  *res_tensor = mul_out;
}

// ML Drift's `LinkNodes` merges a chain of single-consumer elementwise ops
// that follows an op's first output into that op, which then writes the last
// tensor of the chain with this kernel's spatial coordinates. Returns true if
// that tensor may have a depth axis or lack a spatial layout, in which case the
// fused kernel must not be emitted. `absorbed_ops` are the ops that the fused
// kernel replaces. Which ops ML Drift links is only known after lowering, so
// this follows every consumer that keeps the shape of its input.
template <typename Adapter>
bool FirstOutputMayLinkIntoNonSpatialTensor(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const std::vector<const typename Adapter::OpT*>& absorbed_ops,
    const typename Adapter::TensorT* first_output, const BHWC& shape) {
  const typename Adapter::TensorT* cur = first_output;
  while (cur != nullptr && !Adapter::IsGraphOutput(graph, cur)) {
    const typename Adapter::OpT* consumer = nullptr;
    int num_consumers = 0;
    for (const typename Adapter::OpT* candidate :
         Adapter::FindConsumers(graph, cur)) {
      if (std::find(absorbed_ops.begin(), absorbed_ops.end(), candidate) ==
          absorbed_ops.end()) {
        consumer = candidate;
        ++num_consumers;
      }
    }
    if (num_consumers != 1) return false;
    const typename Adapter::TensorT* out =
        Adapter::SingleOutput(graph, consumer);
    if (out == nullptr) return false;
    auto out_h = builder.GetTensor(Adapter::TensorValueId(out));
    if (!out_h.ok() || out_h->tensor_desc.GetBHWCShape() != shape) {
      return false;
    }
    if (out_h->tensor_desc.HasAxis(Axis::kDepth) ||
        !HasSpatialLayout(out_h->tensor_desc)) {
      return true;
    }
    cur = out;
  }
  return false;
}

// Finds a `Cast(F16->F32) -> RmsNorm -> Cast(F32->F16)` consumer branch on
// `res_tensor`.
template <typename Adapter, typename ConsumedSetT>
std::optional<MatchedCastRmsNormCast<Adapter>> MatchPreNormBranch(
    const typename Adapter::GraphT& graph, const GpuModelBuilder& builder,
    const ConsumedSetT& consumed_ops,
    const std::vector<const typename Adapter::OpT*>& res_consumers,
    const typename Adapter::TensorT* res_tensor, int channels) {
  for (const typename Adapter::OpT* cand : res_consumers) {
    if (auto matched = MatchCastRmsNormCast<Adapter>(
            graph, builder, consumed_ops, cand, res_tensor, channels);
        matched.has_value()) {
      return matched;
    }
  }
  return std::nullopt;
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

  // Step 1: Match post-norm `Cast(F16->F32) -> RmsNorm1 -> Cast(F32->F16)`.
  auto post_norm = MatchPostNormEntry<Adapter>(graph, readonly_builder,
                                               consumed_ops, first_op_id);
  if (!post_norm.has_value()) return NotMatched();

  // Step 2: Match binary residual `Add(res_in, post_norm.output)`.
  auto residual_add =
      MatchResidualAdd<Adapter>(graph, readonly_builder, consumed_ops,
                                post_norm->norm.output, post_norm->shape);
  if (!residual_add.has_value()) return NotMatched();

  std::vector<const OpT*> ops = {post_norm->norm.cast_in, post_norm->norm.norm,
                                 post_norm->norm.cast_out,
                                 residual_add->add_op};
  FusedResidualNormSpec spec;
  spec.num_tokens = post_norm->shape.w;
  spec.channels = post_norm->shape.c;
  spec.eps1 = post_norm->norm.norm_attr->epsilon;
  spec.gamma1 = post_norm->norm.norm_attr->scale;

  // Step 3: Absorb optional scalar `Mul(skip_scale)` after `Add`.
  const TensorT* res_tensor = residual_add->add_out;
  AbsorbOptionalSkipScaleMul<Adapter>(graph, readonly_builder, consumed_ops,
                                      post_norm->shape, &res_tensor,
                                      &spec.skip_scale, &ops);

  // Step 4: Match pre-norm `Cast -> RmsNorm2 -> Cast` branch on `res_tensor`.
  const std::vector<const OpT*> res_consumers =
      Adapter::FindConsumers(graph, res_tensor);
  auto pre_norm = MatchPreNormBranch<Adapter>(graph, readonly_builder,
                                              consumed_ops, res_consumers,
                                              res_tensor, post_norm->shape.c);
  if (!pre_norm.has_value()) return NotMatched();

  spec.eps2 = pre_norm->norm_attr->epsilon;
  spec.gamma2 = pre_norm->norm_attr->scale;
  spec.emit_res_out =
      Adapter::IsGraphOutput(graph, res_tensor) || res_consumers.size() > 1;
  ops.push_back(pre_norm->cast_in);
  ops.push_back(pre_norm->norm);
  ops.push_back(pre_norm->cast_out);

  // Step 5: Absorb optional trailing `Cast(F16->F32)` and `QDQ`s.
  const TensorT* cur = pre_norm->output;
  DataType cur_dtype = DataType::kFloat16;
  AbsorbTrailingCastAndQdqs<Adapter>(graph, readonly_builder, consumed_ops,
                                     &cur, &cur_dtype, &spec.dst_qdqs, &ops);

  // Step 6: Validate output handles and emit the fused kernel.
  if (FirstOutputMayLinkIntoNonSpatialTensor<Adapter>(
          graph, readonly_builder, ops, spec.emit_res_out ? res_tensor : cur,
          post_norm->shape)) {
    return NotMatched();
  }
  std::optional<GpuModelBuilder::TensorHandle> dst_res_handle;
  if (spec.emit_res_out) {
    auto res_h = readonly_builder.GetTensor(Adapter::TensorValueId(res_tensor));
    if (!res_h.ok() || res_h->tensor_desc.HasAxis(Axis::kDepth) ||
        !HasSpatialLayout(res_h->tensor_desc)) {
      return NotMatched();
    }
    dst_res_handle = *std::move(res_h);
  }
  auto dst_norm_handle =
      readonly_builder.GetTensor(Adapter::TensorValueId(cur));
  if (!dst_norm_handle.ok() ||
      dst_norm_handle->tensor_desc.HasAxis(Axis::kDepth) ||
      !HasSpatialLayout(dst_norm_handle->tensor_desc)) {
    return NotMatched();
  }

  if (!AddFusedPostNormResidualPreNormOp(
           gpu_info, model_builder, post_norm->x_in_h, residual_add->res_in_h,
           dst_res_handle, *dst_norm_handle, spec)
           .ok()) {
    return NotMatched();
  }
  for (const OpT* op : ops) {
    new_consumed_ops->insert(Adapter::GetOpId(op));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status TryFusedNormRope(const ::ml_drift::CreateGpuModelInfo&,
                              const GpuInfo& gpu_info,
                              const GraphFloat32& graph, NodeId first_node_id,
                              const std::set<NodeId>& consumed_nodes,
                              std::set<NodeId>* new_consumed_nodes,
                              GpuModelBuilder* model_builder) {
  return TryFusedNormRopeImpl<GraphFloat32NormAdapter>(
      gpu_info, graph, first_node_id, consumed_nodes, new_consumed_nodes,
      model_builder);
}

absl::Status TryFusedNormRopeFromIrModel(
    const ::ml_drift::CreateGpuModelInfo&, const GpuInfo& gpu_info,
    const IrModel& ir_model, IrOpId first_op_id,
    const absl::flat_hash_set<IrOpId>& consumed_ops,
    absl::flat_hash_set<IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  return TryFusedNormRopeImpl<IrModelNormAdapter>(
      gpu_info, ir_model, first_op_id, consumed_ops, new_consumed_ops,
      model_builder);
}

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
