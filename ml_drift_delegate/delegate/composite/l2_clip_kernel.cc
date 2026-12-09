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

#include "ml_drift_delegate/delegate/composite/l2_clip_kernel.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/l2_clip_parser.h"

namespace litert::ml_drift {

namespace {

class FusedL2ClipOp : public ::ml_drift::GPUOperation {
 public:
  FusedL2ClipOp() = default;
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(dst_[0]->Width() * dst_[0]->Batch(),
                            dst_[0]->Height(), 1);
  }

  FusedL2ClipOp(FusedL2ClipOp&&) = default;
  FusedL2ClipOp& operator=(FusedL2ClipOp&&) = default;
  FusedL2ClipOp(const FusedL2ClipOp&) = delete;
  FusedL2ClipOp& operator=(const FusedL2ClipOp&) = delete;
};

}  // namespace

std::unique_ptr<::ml_drift::GPUOperation> CreateFusedL2Clip(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor* scale_desc,
    const ::ml_drift::TensorDescriptor* tau_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, float threshold) {
  const int channels = src_desc.GetBHWCShape().c;
  const int rem = channels % 4;
  const bool has_scale = scale_desc != nullptr;
  const bool has_tau = tau_desc != nullptr;

  FusedL2ClipOp op;
  // Matches GetGridSize() so serialized program caches recompute Z = 1.
  op.tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_ZIs1;
  op.args_.AddFloat("threshold", threshold);
  const float threshold_sq = static_cast<float>(std::min<double>(
      static_cast<double>(threshold) * static_cast<double>(threshold),
      static_cast<double>(std::numeric_limits<float>::max())));
  op.args_.AddFloat("threshold_sq", threshold_sq);

  op.AddSrcTensor("src", src_desc);
  if (has_scale) {
    op.AddSrcTensor("scale", *scale_desc);
  }
  if (has_tau) {
    op.AddSrcTensor("tau", *tau_desc);
  }
  op.AddDstTensor("dst", dst_desc);

  std::string c = "MAIN_FUNCTION($0) {\n";
  c += "  args.src.SetBatchRef(0);\n";
  if (has_scale) {
    c += "  args.scale.SetBatchRef(0);\n";
  }
  if (has_tau) {
    c += "  args.tau.SetBatchRef(0);\n";
  }
  c += "  args.dst.SetBatchRef(0);\n";
  c += R"(  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  if (X >= args.dst.Width() || Y >= args.dst.Height()) {
    return;
  }
  int num_slices = args.dst.Slices();
  float sq_sum = 0.0f;
  for (int s = 0; s < num_slices; ++s) {
    float4 v = ucl::Convert<float4>(args.src.Read(X, Y, s));
)";
  if (has_scale) {
    c += "    v *= ucl::Convert<float4>(args.scale.Read(X, 0, s));\n";
  }
  if (rem != 0) {
    c += "    if (s == num_slices - 1) {\n";
    if (rem <= 1) c += "      v.y = 0.0f;\n";
    if (rem <= 2) c += "      v.z = 0.0f;\n";
    if (rem <= 3) c += "      v.w = 0.0f;\n";
    c += "    }\n";
  }
  c += R"(    sq_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  float scale_factor =
      sq_sum > args.threshold_sq ? (args.threshold * rsqrt(sq_sum)) : 1.0f;
)";
  if (has_tau) {
    c += "  scale_factor *= ucl::Convert<float4>(args.tau.Read(0, Y, 0)).x;\n";
  }
  c += R"(  float4 sf = ucl::Init<float4>(scale_factor);
  for (int s = 0; s < num_slices; ++s) {
    float4 v = ucl::Convert<float4>(args.src.Read(X, Y, s));
)";
  if (has_scale) {
    c += "    v *= ucl::Convert<float4>(args.scale.Read(X, 0, s));\n";
  }
  c += "    float4 scaled = v * sf;\n";
  if (rem != 0) {
    c += "    if (s == num_slices - 1) {\n";
    if (rem <= 1) c += "      scaled.y = 0.0f;\n";
    if (rem <= 2) c += "      scaled.z = 0.0f;\n";
    if (rem <= 3) c += "      scaled.w = 0.0f;\n";
    c += "    }\n";
  }
  c += R"(    args.dst::type out_val = ucl::Convert<args.dst::type>(scaled);
    args.dst.Write(out_val, X, Y, s);
  }
}
)";

  op.code_ = std::move(c);
  return std::make_unique<FusedL2ClipOp>(std::move(op));
}

namespace {

absl::Status BuildL2ClipGpuGraph(const std::vector<uint32_t>& input_ids,
                                 uint32_t output_id,
                                 const L2ClipAttributes& attr,
                                 ::ml_drift::GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError("L2Clip received null model_builder.");
  }
  if (input_ids.empty() || input_ids.size() > 3) {
    return absl::InvalidArgumentError("L2Clip expects 1 to 3 inputs.");
  }
  if (!std::isfinite(attr.threshold) || attr.threshold <= 0.0f) {
    return absl::InvalidArgumentError("L2Clip requires finite threshold > 0.");
  }

  auto check_layout_and_depth = [](const ::ml_drift::TensorDescriptor& desc,
                                   const char* name) -> absl::Status {
    if (desc.GetLayout() == ::ml_drift::Layout::kLinear) {
      return absl::UnimplementedError(absl::StrCat(
          "L2Clip does not support Layout::kLinear for ", name, "."));
    }
    if (desc.HasAxis(::ml_drift::Axis::kDepth) ||
        desc.GetBHWDCShape().d != 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "L2Clip does not support 5D depth > 1 for ", name, ", got ",
          ::ml_drift::ToString(desc.GetBHWDCShape())));
    }
    return absl::OkStatus();
  };

  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(input_ids[0]));
  ABSL_RETURN_IF_ERROR(check_layout_and_depth(src.tensor_desc, "src"));
  const ::ml_drift::BHWC src_shape = src.tensor_desc.GetBHWCShape();
  if (src_shape.b != 1 || src_shape.h <= 0 || src_shape.w <= 0 ||
      src_shape.c <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "L2Clip requires src shape [1, T, H, D] with positive dims, got ",
        ::ml_drift::ToString(src_shape)));
  }

  ABSL_ASSIGN_OR_RETURN(auto out_tensor, model_builder->GetTensor(output_id));
  ABSL_RETURN_IF_ERROR(
      check_layout_and_depth(out_tensor.tensor_desc, "output"));
  if (out_tensor.tensor_desc.GetBHWDCShape() !=
      src.tensor_desc.GetBHWDCShape()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "L2Clip output shape ",
        ::ml_drift::ToString(out_tensor.tensor_desc.GetBHWDCShape()),
        " must match src shape ",
        ::ml_drift::ToString(src.tensor_desc.GetBHWDCShape())));
  }

  std::optional<::ml_drift::TensorHandle> scale;
  const ::ml_drift::TensorDescriptor* scale_desc = nullptr;
  std::optional<::ml_drift::TensorHandle> tau;
  const ::ml_drift::TensorDescriptor* tau_desc = nullptr;

  for (size_t i = 1; i < input_ids.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(auto extra, model_builder->GetTensor(input_ids[i]));
    const ::ml_drift::BHWC es = extra.tensor_desc.GetBHWCShape();
    const bool matches_scale =
        es == ::ml_drift::BHWC(1, 1, src_shape.w, src_shape.c);
    const bool matches_tau =
        es == ::ml_drift::BHWC(1, src_shape.h, 1, 1);
    if (matches_scale && matches_tau) {
      return absl::InvalidArgumentError(
          "L2Clip extra input shape [1, 1, 1, 1] is ambiguous between scale "
          "and tau for [1, 1, 1, 1] input.");
    }
    if (matches_scale && !scale.has_value()) {
      ABSL_RETURN_IF_ERROR(check_layout_and_depth(extra.tensor_desc, "scale"));
      scale = std::move(extra);
      scale_desc = &scale->tensor_desc;
    } else if (matches_tau && !tau.has_value()) {
      ABSL_RETURN_IF_ERROR(check_layout_and_depth(extra.tensor_desc, "tau"));
      tau = std::move(extra);
      tau_desc = &tau->tensor_desc;
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("L2Clip received unexpected extra input shape ",
                       ::ml_drift::ToString(es), " for src shape ",
                       ::ml_drift::ToString(src_shape)));
    }
  }

  auto dst_desc = out_tensor.tensor_desc;
  auto dst = model_builder->AddTensor(dst_desc);

  auto op = CreateFusedL2Clip(src.tensor_desc, scale_desc, tau_desc, dst_desc,
                              attr.threshold);

  std::vector<::ml_drift::TensorHandle> src_tensors = {src};
  if (scale.has_value()) {
    src_tensors.push_back(*scale);
  }
  if (tau.has_value()) {
    src_tensors.push_back(*tau);
  }
  model_builder->AddGpuOperation(src_tensors, {dst}, std::move(op), "l2_clip");
  return model_builder->UpdateOutputTensor(dst, output_id);
}

}  // namespace

absl::Status CreateL2ClipFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError("L2Clip received null model_builder.");
  }
  if (outputs.size() != 1 || outputs[0] == nullptr) {
    return absl::InvalidArgumentError("L2Clip expects 1 non-null output.");
  }
  const L2ClipAttributes& attr =
      std::any_cast<const L2ClipAttributes&>(node.operation.attributes);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) {
    if (input == nullptr) {
      return absl::InvalidArgumentError("L2Clip received null input.");
    }
    input_ids.push_back(input->id);
  }
  return BuildL2ClipGpuGraph(input_ids, outputs[0]->id, attr, model_builder);
}

absl::Status CreateL2ClipFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError("L2Clip received null model_builder.");
  }
  if (outputs.size() != 1 || outputs[0] == nullptr) {
    return absl::InvalidArgumentError("L2Clip expects 1 non-null output.");
  }
  const L2ClipAttributes& attr =
      std::any_cast<const L2ClipAttributes&>(node.attr);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) {
    if (input == nullptr) {
      return absl::InvalidArgumentError("L2Clip received null input.");
    }
    input_ids.push_back(input->id);
  }
  return BuildL2ClipGpuGraph(input_ids, outputs[0]->id, attr, model_builder);
}

}  // namespace litert::ml_drift
