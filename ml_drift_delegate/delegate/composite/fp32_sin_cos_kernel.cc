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

#include "ml_drift_delegate/delegate/composite/fp32_sin_cos_kernel.h"

#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/substitute.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

bool IsPositiveShape(const ::ml_drift::BHWC& shape) {
  return shape.b > 0 && shape.h > 0 && shape.w > 0 && shape.c > 0;
}

bool IsSupportedFloatOutputType(::ml_drift::DataType type) {
  switch (type) {
    case ::ml_drift::DataType::kFloat32:
    case ::ml_drift::DataType::kFloat16:
    case ::ml_drift::DataType::kBfloat16:
      return true;
    default:
      return false;
  }
}

absl::Status ValidatePosDescriptor(const ::ml_drift::TensorDescriptor& desc) {
  if (!IsSupportedFp32SinCosPosType(desc.GetDataType())) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos does not support position dtype ",
                     ::ml_drift::ToString(desc.GetDataType()), "."));
  }
  const ::ml_drift::Layout layout = desc.GetLayout();
  if (layout != ::ml_drift::Layout::kLinear &&
      layout != ::ml_drift::Layout::kHWC &&
      layout != ::ml_drift::Layout::kBHWC) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos does not support position layout ",
                     ::ml_drift::ToString(layout), "."));
  }
  if (desc.HasAxis(::ml_drift::Axis::kDepth) || desc.GetBHWDCShape().d != 1) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos does not support 5D position tensor.");
  }
  const ::ml_drift::BHWC shape = desc.GetBHWCShape();
  if (!IsPositiveShape(shape)) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos requires positive dimensions for position tensor.");
  }
  if (layout == ::ml_drift::Layout::kLinear &&
      (shape.b != 1 || shape.h != 1 || shape.w != 1)) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos requires b=h=w=1 for Layout::kLinear position tensor.");
  }
  if (layout == ::ml_drift::Layout::kHWC && shape.b != 1) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos requires b=1 for Layout::kHWC position tensor.");
  }
  return absl::OkStatus();
}

absl::Status ValidateDstDescriptor(const ::ml_drift::TensorDescriptor& desc,
                                   absl::string_view name) {
  if (!IsSupportedFloatOutputType(desc.GetDataType())) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos requires float output dtype for ", name,
                     ", got ", ::ml_drift::ToString(desc.GetDataType()), "."));
  }
  const ::ml_drift::Layout layout = desc.GetLayout();
  if (layout != ::ml_drift::Layout::kHWC &&
      layout != ::ml_drift::Layout::kBHWC) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos does not support layout ",
                     ::ml_drift::ToString(layout), " for ", name, "."));
  }
  if (desc.HasAxis(::ml_drift::Axis::kDepth) || desc.GetBHWDCShape().d != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "fp32_sin_cos does not support 5D depth > 1 for ", name, "."));
  }
  const ::ml_drift::BHWC shape = desc.GetBHWCShape();
  if (!IsPositiveShape(shape)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "fp32_sin_cos requires positive dimensions for ", name, "."));
  }
  if (layout == ::ml_drift::Layout::kHWC && shape.b != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos requires b=1 for Layout::kHWC ", name, "."));
  }
  return absl::OkStatus();
}

// Generates a UCL kernel that computes `sin`/`cos` of `pos * freq` in FP32 with
// 3-part Cody-Waite 2*pi range reduction before downcasting the bounded
// outputs.
//
// Example expanded UCL shader for `Layout::kHWC` `pos` (C = 1) and FP16
// `dst_sin`/`dst_cos` (`Layout::kHWC`) on the default (non-Metal,
// non-Adreno-OpenCL) path:
//   MAIN_FUNCTION($0) {
//     int X = ucl::GetGlobalId<0>();
//     int Y = ucl::GetGlobalId<1>();
//     int S = ucl::GetGlobalId<2>();
//     if (X >= args.dst_sin.Width() || Y >= args.dst_sin.Height() ||
//         S >= args.dst_sin.Slices()) {
//       return;
//     }
//     float pos_scalar;
//     int linear_idx = Y * args.dst_sin.Width() + X;
//     int pos_x = linear_idx % args.pos.Width();
//     int pos_rem = linear_idx / args.pos.Width();
//     int pos_y = pos_rem % args.pos.Height();
//     pos_scalar = args.pos.Read<float>(pos_x, pos_y, 0).x;
//     float4 pos_val = ucl::Init<float4>(pos_scalar);
//     float4 freq_val = args.freq.Read(S);
//     float4 angle = pos_val * freq_val;
//     float4 k = floor(angle * ucl::Init<float4>(0.1591549367f) +
//                      ucl::Init<float4>(0.5f));
//     float4 reduced = ((angle - k * ucl::Init<float4>(6.25f)) -
//                       k * ucl::Init<float4>(0.033203125f)) -
//                      k * ucl::Init<float4>(-1.781781975e-05f);
//     args.dst_sin::type sin_val =
//         ucl::Convert<args.dst_sin::type>(sin(reduced));
//     args.dst_sin.Write(sin_val, X, Y, S);
//     args.dst_cos::type cos_val =
//         ucl::Convert<args.dst_cos::type>(cos(reduced));
//     args.dst_cos.Write(cos_val, X, Y, S);
//   }
std::unique_ptr<::ml_drift::GPUOperation> CreateFp32SinCos(
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::TensorDescriptor& pos_desc,
    const ::ml_drift::TensorDescriptor& freq_desc,
    const ::ml_drift::TensorDescriptor* dst_sin_desc,
    const ::ml_drift::TensorDescriptor* dst_cos_desc) {
  const bool is_metal = gpu_info.IsApiMetal();
  const bool use_native_opencl_trig =
      gpu_info.IsAdreno() && gpu_info.IsApiOpenCl();
  auto op = std::make_unique<::ml_drift::GPUOperation>();
  op->AddSrcTensor("pos", pos_desc);
  op->AddSrcTensor("freq", freq_desc);
  if (dst_sin_desc != nullptr) {
    op->AddDstTensor("dst_sin", *dst_sin_desc);
  }
  if (dst_cos_desc != nullptr) {
    op->AddDstTensor("dst_cos", *dst_cos_desc);
  }
  op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;

  const ::ml_drift::TensorDescriptor& dst_ref =
      dst_sin_desc != nullptr ? *dst_sin_desc : *dst_cos_desc;
  const char* dst_ref_name = dst_sin_desc != nullptr ? "dst_sin" : "dst_cos";
  const bool dst_has_batch = dst_ref.HasAxis(::ml_drift::Axis::kBatch);
  const bool pos_has_batch = pos_desc.HasAxis(::ml_drift::Axis::kBatch);
  const ::ml_drift::BHWC pos_shape = pos_desc.GetBHWCShape();
  const int64_t pos_elements = static_cast<int64_t>(pos_shape.b) * pos_shape.h *
                               pos_shape.w * pos_shape.c;
  const bool is_scalar_pos = pos_elements == 1;

  // 1. Decode thread coordinates (X, Y, S[, B]) and guard against grid padding.
  std::string c = "MAIN_FUNCTION($0) {\n";
  if (dst_has_batch) {
    c += "  int linear_id = ucl::GetGlobalId<0>();\n";
    c += absl::Substitute("  int X = linear_id / args.$0.Batch();\n",
                          dst_ref_name);
    c += absl::Substitute("  int B = linear_id % args.$0.Batch();\n",
                          dst_ref_name);
  } else {
    c += "  int X = ucl::GetGlobalId<0>();\n";
  }
  c += "  int Y = ucl::GetGlobalId<1>();\n";
  c += "  int S = ucl::GetGlobalId<2>();\n";
  c += absl::Substitute(
      "  if (X >= args.$0.Width() || Y >= args.$0.Height() || "
      "S >= args.$0.Slices()) {\n    return;\n  }\n",
      dst_ref_name);

  // 2. Map the output spatial coordinate to the integer position tensor and
  //    convert directly to FP32 so positions >= 2048 are never rounded to FP16.
  c += "  float pos_scalar;\n";
  if (is_scalar_pos) {
    if (pos_desc.GetLayout() == ::ml_drift::Layout::kLinear) {
      c += "  pos_scalar = args.pos.Read<float>(0).x;\n";
    } else if (pos_has_batch) {
      c += "  pos_scalar = args.pos.Read<float>(0, 0, 0, 0).x;\n";
    } else {
      c += "  pos_scalar = args.pos.Read<float>(0, 0, 0).x;\n";
    }
  } else {
    if (dst_has_batch) {
      c += absl::Substitute(
          "  int linear_idx = (B * args.$0.Height() + Y) * args.$0.Width() + "
          "X;\n",
          dst_ref_name);
    } else {
      c += absl::Substitute("  int linear_idx = Y * args.$0.Width() + X;\n",
                            dst_ref_name);
    }
    if (pos_desc.GetLayout() == ::ml_drift::Layout::kLinear) {
      c += "  args.pos.ReadPerChannel<float>(pos_scalar, linear_idx);\n";
    } else {
      const char* pos_batch_arg = pos_has_batch ? ", pos_b" : "";
      if (pos_shape.c == 1) {
        c += "  int pos_x = linear_idx % args.pos.Width();\n";
        c += "  int pos_rem = linear_idx / args.pos.Width();\n";
        c += "  int pos_y = pos_rem % args.pos.Height();\n";
        if (pos_has_batch) {
          c += "  int pos_b = pos_rem / args.pos.Height();\n";
        }
        c += absl::Substitute(
            "  pos_scalar = args.pos.Read<float>(pos_x, pos_y, 0$0).x;\n",
            pos_batch_arg);
      } else {
        c += "  int pos_c = linear_idx % args.pos.Channels();\n";
        c += "  int pos_rem = linear_idx / args.pos.Channels();\n";
        c += "  int pos_x = pos_rem % args.pos.Width();\n";
        c += "  pos_rem = pos_rem / args.pos.Width();\n";
        c += "  int pos_y = pos_rem % args.pos.Height();\n";
        if (pos_has_batch) {
          c += "  int pos_b = pos_rem / args.pos.Height();\n";
        }
        c += absl::Substitute(
            "  args.pos.ReadPerChannel<float>(pos_scalar, pos_x, pos_y, "
            "pos_c$0);\n",
            pos_batch_arg);
      }
    }
  }

  // 3. Compute the rotary angle in FP32 and reduce modulo 2*pi via a 3-part
  //    Cody-Waite split (c1 + c2 + c3 = 2*pi, c1 and c2 each 5-bit exact so
  //    k * c1 and k * c2 stay exact up to |k| <= 524,288 / |angle| ~ 3.29M).
  //    On Metal, ML Drift compiles globally with MTLMathModeFast, which
  //    reassociates plain subtractions into a single 2*pi constant; using
  //    `precise::fma`, `precise::sin`, and `precise::cos` preserves exact
  //    Cody-Waite reduction and trig accuracy on Apple GPUs.
  c += "  float4 pos_val = ucl::Init<float4>(pos_scalar);\n";
  c += "  float4 freq_val = args.freq.Read(S);\n";
  c += "  float4 angle = pos_val * freq_val;\n";
  c += "  float4 k = floor(angle * ucl::Init<float4>(0.1591549367f) + "
       "ucl::Init<float4>(0.5f));\n";
  if (is_metal) {
    c += "  float4 reduced = precise::fma(-k, ucl::Init<float4>(6.25f), "
         "angle);\n";
    c += "  reduced = precise::fma(-k, ucl::Init<float4>(0.033203125f), "
         "reduced);\n";
    c += "  reduced = precise::fma(-k, ucl::Init<float4>(-1.781781975e-05f), "
         "reduced);\n";
  } else {
    c += "  float4 reduced = ((angle - k * ucl::Init<float4>(6.25f)) - "
         "k * ucl::Init<float4>(0.033203125f)) - "
         "k * ucl::Init<float4>(-1.781781975e-05f);\n";
  }

  // 4. Evaluate sin/cos in FP32 and downcast only the bounded [-1, 1] results.
  //    On Adreno OpenCL, non-native `sin`/`cos` expand to heavy software range
  //    reduction that is redundant after Cody-Waite reduction to [-pi, pi].
  const char* dst_batch_arg = dst_has_batch ? ", B" : "";
  const char* sin_fn = is_metal
                           ? "precise::sin"
                           : (use_native_opencl_trig ? "native_sin" : "sin");
  const char* cos_fn = is_metal
                           ? "precise::cos"
                           : (use_native_opencl_trig ? "native_cos" : "cos");
  if (dst_sin_desc != nullptr) {
    c += absl::Substitute(
        "  args.dst_sin::type sin_val = "
        "ucl::Convert<args.dst_sin::type>($0(reduced));\n",
        sin_fn);
    c += absl::Substitute("  args.dst_sin.Write(sin_val, X, Y, S$0);\n",
                          dst_batch_arg);
  }
  if (dst_cos_desc != nullptr) {
    c += absl::Substitute(
        "  args.dst_cos::type cos_val = "
        "ucl::Convert<args.dst_cos::type>($0(reduced));\n",
        cos_fn);
    c += absl::Substitute("  args.dst_cos.Write(cos_val, X, Y, S$0);\n",
                          dst_batch_arg);
  }
  c += "}\n";

  op->code_ = std::move(c);
  const int ops_per_elem =
      5 + (dst_sin_desc != nullptr ? 1 : 0) + (dst_cos_desc != nullptr ? 1 : 0);
  op->flops_ = dst_ref.GetBHWDCShape().DimensionsProduct() * ops_per_elem;
  return op;
}

absl::Status BuildFp32SinCosGpuGraph(
    uint32_t pos_id, const std::vector<uint32_t>& output_ids,
    const Fp32SinCosAttributes& attr,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos received null model_builder.");
  }
  const size_t expected_outputs =
      (attr.emit_sin ? 1 : 0) + (attr.emit_cos ? 1 : 0);
  if (expected_outputs == 0 || output_ids.size() != expected_outputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos output count mismatch: expected ",
                     expected_outputs, ", got ", output_ids.size()));
  }

  ABSL_ASSIGN_OR_RETURN(auto pos, model_builder->GetTensor(pos_id));
  ABSL_RETURN_IF_ERROR(ValidatePosDescriptor(pos.tensor_desc));

  std::vector<::ml_drift::GpuModelBuilder::TensorHandle> dst_handles;
  dst_handles.reserve(output_ids.size());
  for (uint32_t out_id : output_ids) {
    ABSL_ASSIGN_OR_RETURN(auto dst, model_builder->GetTensor(out_id));
    ABSL_RETURN_IF_ERROR(ValidateDstDescriptor(dst.tensor_desc, "output"));
    dst_handles.push_back(std::move(dst));
  }

  const ::ml_drift::BHWC dst_shape = dst_handles[0].tensor_desc.GetBHWCShape();
  if (dst_handles.size() == 2 &&
      (dst_handles[1].tensor_desc.GetBHWCShape() != dst_shape ||
       dst_handles[1].tensor_desc.GetLayout() !=
           dst_handles[0].tensor_desc.GetLayout())) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos sin and cos outputs must have identical shapes and "
        "layouts.");
  }
  if (static_cast<int>(attr.freq.size()) != dst_shape.c) {
    return absl::InvalidArgumentError(
        absl::StrCat("fp32_sin_cos freq size ", attr.freq.size(),
                     " does not match output channels ", dst_shape.c));
  }
  if (!IsValidFp32SinCosFreq(attr.freq, attr.is_div)) {
    return absl::InvalidArgumentError(
        attr.is_div
            ? "fp32_sin_cos DIV frequencies must be non-NaN, non-zero, and "
              "have finite FP32 reciprocals (or +/-inf)."
            : "fp32_sin_cos MUL frequencies must be finite.");
  }

  const ::ml_drift::BHWC pos_shape = pos.tensor_desc.GetBHWCShape();
  const int64_t pos_elements = static_cast<int64_t>(pos_shape.b) * pos_shape.h *
                               pos_shape.w * pos_shape.c;
  const int64_t dst_spatial =
      static_cast<int64_t>(dst_shape.b) * dst_shape.h * dst_shape.w;
  if (pos_elements != dst_spatial && pos_elements != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "fp32_sin_cos position elements ", pos_elements,
        " must match output spatial size ", dst_spatial, " or 1."));
  }

  // Fold constant DIV divisors into FP32 reciprocals via FP64 on CPU. This
  // maps +/-inf non-rotating channels cleanly to +/-0.0f instead of dividing
  // by infinity on GPU (undefined under Metal MTLMathModeFast and
  // indeterminate in WGSL).
  std::vector<float> effective_freq;
  if (attr.is_div) {
    effective_freq.reserve(attr.freq.size());
    for (float v : attr.freq) {
      if (std::isinf(v)) {
        effective_freq.push_back(std::copysign(0.0f, v));
      } else {
        effective_freq.push_back(
            static_cast<float>(1.0 / static_cast<double>(v)));
      }
    }
  } else {
    effective_freq = attr.freq;
  }

  // Keep frequencies in FP32 regardless of the delegate's activation precision
  // so small inverse frequencies (e.g. theta=1e6 -> 1e-6) never underflow to
  // FP16 subnormals/zero.
  ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32>
      freq_tensor;
  freq_tensor.shape = ::ml_drift::Linear(dst_shape.c);
  freq_tensor.data = std::move(effective_freq);
  auto freq_handle = model_builder->AddConstantTensor(
      freq_tensor, ::ml_drift::DataType::kFloat32);

  const ::ml_drift::TensorDescriptor* dst_sin_desc = nullptr;
  const ::ml_drift::TensorDescriptor* dst_cos_desc = nullptr;
  size_t idx = 0;
  if (attr.emit_sin) {
    dst_sin_desc = &dst_handles[idx++].tensor_desc;
  }
  if (attr.emit_cos) {
    dst_cos_desc = &dst_handles[idx++].tensor_desc;
  }

  auto op =
      CreateFp32SinCos(model_builder->gpu_info(), pos.tensor_desc,
                       freq_handle.tensor_desc, dst_sin_desc, dst_cos_desc);
  model_builder->AddGpuOperation(
      std::vector<::ml_drift::ValueId>{pos.id, freq_handle.id}, output_ids,
      std::move(op), std::string(kFp32SinCosType));
  return absl::OkStatus();
}

}  // namespace

bool IsSupportedFp32SinCosPosType(::ml_drift::DataType type) {
  switch (type) {
    case ::ml_drift::DataType::kInt32:
    case ::ml_drift::DataType::kUint32:
    case ::ml_drift::DataType::kInt16:
    case ::ml_drift::DataType::kUint16:
      return true;
    default:
      return false;
  }
}

bool IsValidFp32SinCosFreq(const std::vector<float>& freq, bool is_div) {
  if (freq.empty()) return false;
  for (float v : freq) {
    if (is_div) {
      // Allow +/-inf divisors (used for non-rotating RoPE channels where
      // pos / inf == +/-0), but reject NaN, 0, and subnormals whose FP32
      // reciprocal overflows.
      if (std::isnan(v) || v == 0.0f) return false;
      if (!std::isinf(v) &&
          !std::isfinite(static_cast<float>(1.0 / static_cast<double>(v)))) {
        return false;
      }
    } else if (!std::isfinite(v)) {
      return false;
    }
  }
  return true;
}

absl::Status CreateFp32SinCosFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  if (inputs.size() != 1 || inputs[0] == nullptr) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos expects 1 non-null input (position tensor).");
  }
  const auto* attr =
      std::any_cast<Fp32SinCosAttributes>(&node.operation.attributes);
  if (attr == nullptr) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos node is missing Fp32SinCosAttributes.");
  }
  std::vector<uint32_t> output_ids;
  output_ids.reserve(outputs.size());
  for (const ::ml_drift::Value* out : outputs) {
    if (out == nullptr) {
      return absl::InvalidArgumentError("fp32_sin_cos has null output value.");
    }
    output_ids.push_back(out->id);
  }
  return BuildFp32SinCosGpuGraph(inputs[0]->id, output_ids, *attr,
                                 model_builder);
}

absl::Status CreateFp32SinCosFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& op,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (inputs.size() != 1 || inputs[0] == nullptr) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos expects 1 non-null input (position tensor).");
  }
  const auto* attr = std::any_cast<Fp32SinCosAttributes>(&op.attr);
  if (attr == nullptr) {
    return absl::InvalidArgumentError(
        "fp32_sin_cos IrOp is missing Fp32SinCosAttributes.");
  }
  std::vector<uint32_t> output_ids;
  output_ids.reserve(outputs.size());
  for (const ::ml_drift::ir::IrTensor* out : outputs) {
    if (out == nullptr) {
      return absl::InvalidArgumentError("fp32_sin_cos has null output tensor.");
    }
    output_ids.push_back(out->id);
  }
  return BuildFp32SinCosGpuGraph(inputs[0]->id, output_ids, *attr,
                                 model_builder);
}

}  // namespace litert::ml_drift
