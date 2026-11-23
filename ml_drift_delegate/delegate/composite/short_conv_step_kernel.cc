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

#include "ml_drift_delegate/delegate/composite/short_conv_step_kernel.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/substitute.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/short_conv_step_parser.h"

namespace litert::ml_drift {

namespace {

class FusedShortConvStepOp : public ::ml_drift::GPUOperation {
 public:
  FusedShortConvStepOp() = default;
  // One work item per (token, channel slice) of the output.
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(dst_[0]->Width(), dst_[0]->Height(),
                            dst_[0]->Slices());
  }

  // Move only
  FusedShortConvStepOp(FusedShortConvStepOp&&) = default;
  FusedShortConvStepOp& operator=(FusedShortConvStepOp&&) = default;
  FusedShortConvStepOp(const FusedShortConvStepOp&) = delete;
  FusedShortConvStepOp& operator=(const FusedShortConvStepOp&) = delete;
};

// Vector component that holds channel lane `k` of a slice.
absl::string_view Component(int k) {
  static constexpr absl::string_view kComponents[] = {"x", "y", "z", "w"};
  return kComponents[k];
}

// Reads 4 channels [4 * S + channel_offset .. 4 * S + channel_offset + 3] from
// `in_proj` at `token`. When `channel_offset` is a multiple of 4, this is a
// single aligned slice read at `S + slice_offset_expr`.
std::string ReadInProjAtChannelOffset(absl::string_view token,
                                      int channel_offset,
                                      absl::string_view slice_offset_expr) {
  if (channel_offset == 0) {
    return absl::Substitute("ucl::Convert<float4>(args.in_proj.Read($0, 0, S))",
                            token);
  }
  if (channel_offset % 4 == 0) {
    return absl::Substitute(
        "ucl::Convert<float4>(args.in_proj.Read($0, 0, S + $1))", token,
        slice_offset_expr);
  }
  std::string expr = "ucl::Init<float4>(";
  for (int i = 0; i < 4; ++i) {
    const int c_off = channel_offset + i;
    const int s_off = c_off / 4;
    const absl::string_view comp = Component(c_off % 4);
    absl::StrAppend(
        &expr, i > 0 ? ", " : "",
        absl::Substitute(
            "ucl::Convert<float4>(args.in_proj.Read($0, 0, min(S + $1, "
            "args.in_proj.Slices() - 1))).$2",
            token, s_off, comp));
  }
  expr += ')';
  return expr;
}

// Shader expression of B * x (or x when ungated) at token `token` in slice `S`.
std::string BxExpr(absl::string_view token, bool is_gated, int hidden_size) {
  if (!is_gated) {
    return ReadInProjAtChannelOffset(token, 0, "0");
  }
  return absl::Substitute("($0 * $1)", ReadInProjAtChannelOffset(token, 0, "0"),
                          ReadInProjAtChannelOffset(token, 2 * hidden_size,
                                                    "2 * args.num_slices"));
}

// Shader expression for post-conv activation, optional residual scaling, and
// gating at `token`.
std::string PostConvOutExpr(absl::string_view acc_var, absl::string_view token,
                            absl::string_view residual_var, bool is_gated,
                            bool use_silu, float residual_scale,
                            int hidden_size) {
  std::string val =
      use_silu ? absl::Substitute("($0 / (ucl::Init<float4>(1.0f) + exp(-$0)))",
                                  acc_var)
               : std::string(acc_var);
  if (residual_scale > 0.0f) {
    val =
        absl::Substitute("(($0 + $1) * ucl::Init<float4>(args.residual_scale))",
                         val, residual_var);
  }
  if (is_gated) {
    return absl::Substitute(
        "($0 * $1)",
        ReadInProjAtChannelOffset(token, hidden_size, "args.num_slices"), val);
  }
  return val;
}

}  // namespace

std::unique_ptr<::ml_drift::GPUOperation> CreateFusedShortConvStep(
    const ::ml_drift::TensorDescriptor& in_proj_desc,
    const ::ml_drift::TensorDescriptor& conv_weight_desc,
    const ::ml_drift::TensorDescriptor* conv_bias_desc,
    const ::ml_drift::TensorDescriptor& dst_desc,
    const ::ml_drift::TensorDescriptor& state_in_out_desc, int num_slices,
    int hidden_size, int conv_L_cache, bool is_gated, bool use_silu,
    const ::ml_drift::TensorDescriptor* num_valid_tokens_desc, int num_heads,
    float residual_scale, const ::ml_drift::TensorDescriptor* dyn_weight_desc) {
  ABSL_DCHECK_OK(ValidateShortConvLCache(conv_L_cache));
  const int num_state_taps = conv_L_cache - 1;
  const int seq_len = dst_desc.GetBHWCShape().w;
  // Tokens [0, num_head_tokens) convolve windows that reach into conv_state.
  const int num_head_tokens = std::min(seq_len, num_state_taps);
  const bool has_dyn_weight =
      dyn_weight_desc != nullptr && num_heads > 0 && conv_L_cache == 4;

  FusedShortConvStepOp custom_op;
  custom_op.args_.AddInt("num_slices", num_slices);
  custom_op.args_.AddInt("hidden_size", hidden_size);
  custom_op.args_.AddInt("conv_L_cache", conv_L_cache);
  custom_op.args_.AddInt("has_bias", conv_bias_desc != nullptr ? 1 : 0);
  if (residual_scale > 0.0f) {
    custom_op.args_.AddFloat("residual_scale", residual_scale);
  }
  if (has_dyn_weight) {
    custom_op.args_.AddInt("head_slices", (hidden_size / num_heads) / 4);
  }

  custom_op.AddSrcTensor("in_proj", in_proj_desc);
  custom_op.AddSrcTensor("conv_weight", conv_weight_desc);
  if (conv_bias_desc != nullptr) {
    custom_op.AddSrcTensor("conv_bias", *conv_bias_desc);
  }
  if (has_dyn_weight) {
    custom_op.AddSrcTensor("dyn_weight", *dyn_weight_desc);
  }
  if (num_valid_tokens_desc != nullptr) {
    custom_op.AddSrcTensor("num_valid_tokens", *num_valid_tokens_desc);
  }
  custom_op.AddDstTensor("out", dst_desc);
  custom_op.AddDstTensor("state_in_out", state_in_out_desc);

  const bool has_partial_slice = (hidden_size % 4) != 0;
  auto channel_idx_expr = [&](int i) -> std::string {
    if (!has_partial_slice || i == 0) {
      return absl::StrCat("4 * S + ", i);
    }
    return absl::StrCat("min(4 * S + ", i, ", args.hidden_size - 1)");
  };

  std::string bias_expr = "ucl::Init<float4>(0.0f, 0.0f, 0.0f, 0.0f)";
  if (conv_bias_desc != nullptr) {
    const ::ml_drift::BHWC bias_shape = conv_bias_desc->GetBHWCShape();
    if (bias_shape.b == hidden_size && bias_shape.c != hidden_size) {
      bias_expr = "ucl::Init<float4>(";
      for (int i = 0; i < 4; ++i) {
        absl::StrAppend(&bias_expr, i > 0 ? ", " : "",
                        "ucl::Convert<float4>(args.conv_bias.Read(0, 0, 0, ",
                        channel_idx_expr(i), ")).x");
      }
      bias_expr += ')';
    } else {
      bias_expr = "ucl::Convert<float4>(args.conv_bias.Read(0, 0, S))";
    }
  }

  // With L = conv_L_cache and padded = concat(conv_state, B * x) along the
  // sequence, padded[p] is conv_state tap p for p < L - 1 and B * x of token
  // p - (L - 1) otherwise. Token t convolves the window padded[t : t + L].
  std::string c = "MAIN_FUNCTION($0) {\n";
  c += "  args.in_proj.SetBatchRef(0);\n";
  c += "  args.conv_weight.SetBatchRef(0);\n";
  if (conv_bias_desc != nullptr) {
    c += "  args.conv_bias.SetBatchRef(0);\n";
  }
  if (has_dyn_weight) {
    c += "  args.dyn_weight.SetBatchRef(0);\n";
  }
  if (num_valid_tokens_desc != nullptr) {
    c += "  args.num_valid_tokens.SetBatchRef(0);\n";
  }
  c += "  args.out.SetBatchRef(0);\n";
  c += "  args.state_in_out.SetBatchRef(0);\n";
  c += R"(
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.out.Width() || Y >= args.out.Height() ||
      S >= args.out.Slices()) {
    return;
  }
)";
  if (has_dyn_weight) {
    // Map the float4 channel slice `S` to its attention head `H`
    // (`head_slices = head_dim / 4`) so we can read that head's 4 dynamic
    // tap weights from `dyn_weight[X, 0, H]`.
    c += "  int H = S / args.head_slices;\n";
  }
  // Work item 0 computes the tokens whose window reaches into conv_state
  // (tokens [0, num_head_tokens)) and then writes next_state. Keeping every
  // conv_state read and next_state write in one work item keeps the kernel
  // correct when the runtime binds the same buffer to conv_state and
  // next_state, as LiteRT-LM does for in-place state updates.
  if (num_head_tokens > 1) {
    absl::StrAppend(&c, "  if (X > 0 && X < ", num_head_tokens,
                    ") {\n    return;\n  }\n");
  }

  // Load `wt<k>` holding tap k across the 4 channels of slice S from the
  // channels-last weight BHWC(1, 1, L, H).
  for (int k = 0; k < conv_L_cache; ++k) {
    absl::StrAppend(&c, "  float4 wt", k,
                    " = ucl::Convert<float4>(args.conv_weight.Read(", k,
                    ", 0, S));\n");
  }
  absl::StrAppend(&c, "  float4 bias = ", bias_expr, ";\n");

  // Tokens [L - 1, seq_len): the whole window comes from in_proj.
  if (seq_len > num_state_taps) {
    absl::StrAppend(&c, "  if (X >= ", num_state_taps, ") {\n");
    c += "    float4 acc = bias;\n";
    if (has_dyn_weight) {
      c += "    float4 dw = ucl::Convert<float4>(args.dyn_weight.Read(X, 0, "
           "H));\n";
    }
    if (residual_scale > 0.0f) {
      absl::StrAppend(
          &c, "    float4 cur_x = ", BxExpr("X", is_gated, hidden_size), ";\n");
    }
    for (int k = 0; k < conv_L_cache; ++k) {
      const int offset = num_state_taps - k;
      const std::string x_expr =
          (offset == 0 && residual_scale > 0.0f)
              ? "cur_x"
              : BxExpr(offset == 0 ? "X" : absl::StrCat("X - ", offset),
                       is_gated, hidden_size);
      const std::string w_expr =
          has_dyn_weight ? absl::StrCat("(wt", k, " + ucl::Init<float4>(dw.",
                                        Component(num_state_taps - k), "))")
                         : absl::StrCat("wt", k);
      absl::StrAppend(&c, "    acc += ", w_expr, " * ", x_expr, ";\n");
    }
    absl::StrAppend(
        &c, "    args.out::type out_val = ucl::Convert<args.out::type>(",
        PostConvOutExpr("acc", "X", "cur_x", is_gated, use_silu, residual_scale,
                        hidden_size),
        ");\n    args.out.Write(out_val, X, 0, S);\n");
    c += "    return;\n  }\n";
  }

  // Work item 0. `st<j>` holds state tap j of the 4 channels, read from the
  // channels-last state BHWC(1, 1, L - 1, H), and `bx<t>` holds B * x of
  // token t.
  for (int j = 0; j < num_state_taps; ++j) {
    absl::StrAppend(&c, "  float4 st", j,
                    " = ucl::Convert<float4>(args.state_in_out.Read(", j,
                    ", 0, S));\n");
  }
  for (int t = 0; t < num_head_tokens; ++t) {
    absl::StrAppend(&c, "  float4 bx", t, " = ",
                    BxExpr(absl::StrCat(t), is_gated, hidden_size), ";\n");
  }
  // Shader expression of padded[p] for a p known at code generation.
  auto padded = [&](int p) -> std::string {
    if (p < num_state_taps) {
      return absl::StrCat("st", p);
    }
    const int token = p - num_state_taps;
    return token < num_head_tokens
               ? absl::StrCat("bx", token)
               : BxExpr(absl::StrCat(token), is_gated, hidden_size);
  };
  for (int t = 0; t < num_head_tokens; ++t) {
    absl::StrAppend(&c, "  float4 acc", t, " = bias;\n");
    if (has_dyn_weight) {
      absl::StrAppend(&c, "  float4 dw", t,
                      " = ucl::Convert<float4>(args.dyn_weight.Read(", t,
                      ", 0, H));\n");
    }
    for (int k = 0; k < conv_L_cache; ++k) {
      const std::string w_expr =
          has_dyn_weight
              ? absl::StrCat("(wt", k, " + ucl::Init<float4>(dw", t, ".",
                             Component(num_state_taps - k), "))")
              : absl::StrCat("wt", k);
      absl::StrAppend(&c, "  acc", t, " += ", w_expr, " * ", padded(t + k),
                      ";\n");
    }
    const std::string acc_var = absl::StrCat("acc", t);
    const std::string tok_str = absl::StrCat(t);
    const std::string res_var = absl::StrCat("bx", t);
    absl::StrAppend(&c, "  args.out::type out_val", t,
                    " = ucl::Convert<args.out::type>(",
                    PostConvOutExpr(acc_var, tok_str, res_var, is_gated,
                                    use_silu, residual_scale, hidden_size),
                    ");\n  args.out.Write(out_val", t, ", ", t, ", 0, S);\n");
  }

  // next_state tap j = padded[n + j] with n = num_valid_tokens clamped to
  // [0, seq_len], or n = seq_len when num_valid_tokens is omitted.
  if (num_valid_tokens_desc == nullptr) {
    for (int j = 0; j < num_state_taps; ++j) {
      absl::StrAppend(&c, "  float4 ns", j, " = ", padded(seq_len + j), ";\n");
    }
  } else {
    c += absl::Substitute(
        R"(  int n = ucl::Convert<int4>(args.num_valid_tokens.Read(0, 0, 0)).x;
  if (n < 0) {
    n = 0;
  }
  if (n > $0) {
    n = $0;
  }
)",
        seq_len);
    for (int j = 0; j < num_state_taps; ++j) {
      absl::StrAppend(&c, "  int p", j, " = n + ", j, ";\n");
      absl::StrAppend(&c, "  float4 ns", j, ";\n");
      // p<j> >= j, so conv_state taps below j are never selected.
      for (int i = j; i < num_state_taps; ++i) {
        absl::StrAppend(&c, i == j ? "  if (p" : "  } else if (p", j, " == ", i,
                        ") {\n    ns", j, " = st", i, ";\n");
      }
      absl::StrAppend(&c, "  } else {\n    ns", j, " = ",
                      BxExpr(absl::StrCat("p", j, " - ", num_state_taps),
                             is_gated, hidden_size),
                      ";\n  }\n");
    }
  }
  for (int j = 0; j < num_state_taps; ++j) {
    absl::StrAppend(
        &c,
        "  args.state_in_out.Write(ucl::Convert<args.state_in_out::type>(ns", j,
        "), ", j, ", 0, S);\n");
  }
  c += "}\n";

  custom_op.code_ = std::move(c);
  return std::make_unique<FusedShortConvStepOp>(std::move(custom_op));
}

namespace {

// Checks the channels-last weight BHWC(1, 1, L, H) and state
// BHWC(1, 1, L - 1, H) that the kernel reads.
absl::Status CheckShortConvStepChannelsLast(const ::ml_drift::BHWC& weight,
                                            const ::ml_drift::BHWC& state,
                                            int hidden_size, int conv_L_cache) {
  if (weight != ::ml_drift::BHWC(1, 1, conv_L_cache, hidden_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep expects a channels-last conv_weight [1, L, H] = "
        "BHWC(1, 1, ",
        conv_L_cache, ", ", hidden_size, "), but got ",
        ::ml_drift::ToString(weight)));
  }
  if (state != ::ml_drift::BHWC(1, 1, conv_L_cache - 1, hidden_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep expects a channels-last conv_state [1, L - 1, H] = "
        "BHWC(1, 1, ",
        conv_L_cache - 1, ", ", hidden_size, "), but got ",
        ::ml_drift::ToString(state)));
  }
  return absl::OkStatus();
}

absl::Status BuildShortConvStepGpuGraph(
    const std::vector<uint32_t>& input_ids,
    const std::vector<uint32_t>& output_ids,
    const ShortConvStepAttributes& attr,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (input_ids.size() < 2 || input_ids.size() > 4) {
    return absl::InvalidArgumentError("ShortConvStep expects 2 to 4 inputs.");
  }
  if (output_ids.size() != 2) {
    return absl::InvalidArgumentError("ShortConvStep expects 2 outputs.");
  }
  ABSL_RETURN_IF_ERROR(ValidateShortConvLCache(attr.conv_L_cache));
  if (!std::isfinite(attr.residual_scale)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep residual_scale must be finite, got ",
        attr.residual_scale));
  }
  if (attr.num_heads < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep num_heads must be >= 0, got ", attr.num_heads));
  }

  ABSL_ASSIGN_OR_RETURN(auto in_proj, model_builder->GetTensor(input_ids[0]));
  ABSL_ASSIGN_OR_RETURN(auto conv_weight,
                        model_builder->GetTensor(input_ids[1]));

  std::optional<::ml_drift::TensorHandle> conv_bias;
  const ::ml_drift::TensorDescriptor* conv_bias_desc = nullptr;
  std::optional<::ml_drift::TensorHandle> dyn_weight;
  const ::ml_drift::TensorDescriptor* dyn_weight_desc = nullptr;
  std::optional<::ml_drift::TensorHandle> num_valid_tokens;
  const ::ml_drift::TensorDescriptor* num_valid_tokens_desc = nullptr;
  for (size_t i = 2; i < input_ids.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(auto extra_input,
                          model_builder->GetTensor(input_ids[i]));
    if (extra_input.tensor_desc.GetDataType() == ::ml_drift::DataType::kInt32) {
      if (num_valid_tokens.has_value()) {
        return absl::InvalidArgumentError(
            "ShortConvStep received duplicate num_valid_tokens input.");
      }
      num_valid_tokens = std::move(extra_input);
      num_valid_tokens_desc = &num_valid_tokens->tensor_desc;
    } else if (attr.num_heads > 0) {
      if (dyn_weight.has_value()) {
        return absl::InvalidArgumentError(
            "ShortConvStep with num_heads > 0 expects a single float "
            "dyn_weight extra input.");
      }
      dyn_weight = std::move(extra_input);
      dyn_weight_desc = &dyn_weight->tensor_desc;
    } else {
      if (conv_bias.has_value()) {
        return absl::InvalidArgumentError(
            "ShortConvStep received duplicate conv_bias input.");
      }
      conv_bias = std::move(extra_input);
      conv_bias_desc = &conv_bias->tensor_desc;
    }
  }

  auto in_proj_shape = in_proj.tensor_desc.GetBHWCShape();
  int hidden_size = attr.is_gated ? (in_proj_shape.c / 3) : in_proj_shape.c;
  int num_slices = (hidden_size + 3) / 4;
  if (attr.num_heads > 0) {
    if (attr.is_gated) {
      return absl::InvalidArgumentError(
          "ShortConvStep with num_heads > 0 does not support is_gated.");
    }
    if (!dyn_weight.has_value()) {
      return absl::InvalidArgumentError(
          "ShortConvStep with num_heads > 0 requires a dyn_weight tensor.");
    }
    if (attr.conv_L_cache != 4 || hidden_size <= 0 ||
        hidden_size % attr.num_heads != 0 ||
        (hidden_size / attr.num_heads) % 4 != 0) {
      return absl::InvalidArgumentError(
          "ShortConvStep dynamic weights require conv_L_cache == 4 and "
          "head_dim divisible by 4.");
    }
    const ::ml_drift::BHWC expected_dyn_shape(1, 1, in_proj_shape.w,
                                              attr.num_heads * 4);
    if (dyn_weight->tensor_desc.GetBHWCShape() != expected_dyn_shape) {
      return absl::InvalidArgumentError(absl::StrCat(
          "ShortConvStep expects dyn_weight shape ",
          ::ml_drift::ToString(expected_dyn_shape), ", but got ",
          ::ml_drift::ToString(dyn_weight->tensor_desc.GetBHWCShape())));
    }
  }

  auto dst_desc = in_proj.tensor_desc;
  dst_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, in_proj_shape.w, hidden_size));
  auto dst = model_builder->AddTensor(dst_desc);

  ABSL_ASSIGN_OR_RETURN(auto state_in_out_ref,
                        model_builder->GetTensor(output_ids[1]));
  auto state_in_out_desc = state_in_out_ref.tensor_desc;
  ABSL_RETURN_IF_ERROR(CheckShortConvStepChannelsLast(
      conv_weight.tensor_desc.GetBHWCShape(), state_in_out_desc.GetBHWCShape(),
      hidden_size, attr.conv_L_cache));
  auto state_in_out = model_builder->AddTensor(state_in_out_desc);

  auto op = CreateFusedShortConvStep(
      in_proj.tensor_desc, conv_weight.tensor_desc, conv_bias_desc, dst_desc,
      state_in_out_desc, num_slices, hidden_size, attr.conv_L_cache,
      attr.is_gated, attr.use_silu, num_valid_tokens_desc, attr.num_heads,
      attr.residual_scale, dyn_weight_desc);

  std::vector<::ml_drift::TensorHandle> src_tensors = {in_proj, conv_weight};
  if (conv_bias.has_value()) {
    src_tensors.push_back(*conv_bias);
  }
  if (dyn_weight.has_value()) {
    src_tensors.push_back(*dyn_weight);
  }
  if (num_valid_tokens.has_value()) {
    src_tensors.push_back(*num_valid_tokens);
  }
  std::vector<::ml_drift::TensorHandle> dst_tensors = {dst, state_in_out};
  model_builder->AddGpuOperation(src_tensors, dst_tensors, std::move(op),
                                 "short_conv_step");

  ABSL_RETURN_IF_ERROR(model_builder->UpdateOutputTensor(dst, output_ids[0]));
  return model_builder->UpdateOutputTensor(state_in_out, output_ids[1]);
}

}  // namespace

absl::Status CreateShortConvStepFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  const ShortConvStepAttributes& attr =
      std::any_cast<const ShortConvStepAttributes&>(node.operation.attributes);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) input_ids.push_back(input->id);
  std::vector<uint32_t> output_ids;
  output_ids.reserve(outputs.size());
  for (const auto* output : outputs) output_ids.push_back(output->id);
  return BuildShortConvStepGpuGraph(input_ids, output_ids, attr, model_builder);
}

absl::Status CreateShortConvStepFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder) {
  const ShortConvStepAttributes& attr =
      std::any_cast<const ShortConvStepAttributes&>(node.attr);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) input_ids.push_back(input->id);
  std::vector<uint32_t> output_ids;
  output_ids.reserve(outputs.size());
  for (const auto* output : outputs) output_ids.push_back(output->id);
  return BuildShortConvStepGpuGraph(input_ids, output_ids, attr, model_builder);
}

}  // namespace litert::ml_drift
