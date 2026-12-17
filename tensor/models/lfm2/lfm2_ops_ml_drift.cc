/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/lfm2/lfm2_ops_ml_drift.h"

#include <memory>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/lfm2/lfm2_ops_graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

absl::Status OpMixin<Lfm2ShortConvOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 3) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Lfm2ShortConv expects 3 inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const Lfm2ShortConvOperation& data,
                              op.As<Lfm2ShortConvOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Lfm2ShortConv expects 2 outputs, got ", outputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto bcx, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto conv_state_in,
                              GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto conv_filter,
                              GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto y_out, GetTensorHandle(ctx, outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto conv_state_out,
                              GetTensorHandle(ctx, outputs[1]));

  const int kernel_size = data.kernel_size;
  const int state_len = kernel_size - 1;
  const int hidden_slices = (data.hidden_size + 3) / 4;
  const int seq_len = y_out.tensor_desc.GetBHWCShape().w;

  // Note: On decode (seq_len == 1, cache_len > 0), conv_state_in and
  // conv_state_out alias the same GPU state tensor. For X == 0, each thread
  // (0, Y, S) reads conv_state_in[0..state_len-1, Y, S] and bcx[0, Y, *] first
  // to compute y_out, and only afterwards shifts conv_state_out in ascending
  // order sx = 0 .. state_len - 1 (where source pos + state_len = sx + 1 > sx),
  // which is safe for in-place aliasing.
  ml_drift::GPUOperation conv_op;
  conv_op.AddSrcTensor("bcx", bcx.tensor_desc);
  conv_op.AddSrcTensor("conv_state_in", conv_state_in.tensor_desc);
  conv_op.AddSrcTensor("conv_filter", conv_filter.tensor_desc);
  conv_op.AddDstTensor("y_out", y_out.tensor_desc);
  conv_op.AddDstTensor("conv_state_out", conv_state_out.tensor_desc);
  conv_op.args_.AddInt("hidden_slices", hidden_slices);
  conv_op.args_.AddInt("kernel_size", kernel_size);
  conv_op.args_.AddInt("state_len", state_len);
  conv_op.args_.AddInt("seq_len", seq_len);
  conv_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  conv_op.code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int X = linear_xb / args.y_out.Batch();
  int B = linear_xb % args.y_out.Batch();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.y_out.Width() || Y >= args.y_out.Height() || S >= args.y_out.Slices()) {
    return;
  }
  args.bcx.SetBatchRef(B);
  args.conv_state_in.SetBatchRef(B);
  args.y_out.SetBatchRef(B);
  args.conv_state_out.SetBatchRef(B);

  float4 acc = ucl::Init<float4>(0.0f);
  for (int tap = 0; tap < args.kernel_size; ++tap) {
    int pos = X - args.state_len + tap;
    float4 val;
    if (pos < 0) {
      val = ucl::Convert<float4>(args.conv_state_in.Read(pos + args.state_len, Y, S));
    } else {
      float4 b_val = ucl::Convert<float4>(args.bcx.Read(pos, Y, S));
      float4 x_val = ucl::Convert<float4>(args.bcx.Read(pos, Y, S + 2 * args.hidden_slices));
      val = b_val * x_val;
    }
    float4 w = ucl::Convert<float4>(args.conv_filter.Read(tap, 0, S));
    acc += val * w;
  }
  float4 c_val = ucl::Convert<float4>(args.bcx.Read(X, Y, S + args.hidden_slices));
  float4 res = c_val * acc;
  { args.y_out::type lrt_wv = ucl::Convert<args.y_out::type>(res); args.y_out.Write(lrt_wv, X, Y, S); }

  if (args.seq_len >= args.state_len) {
    if (X < args.state_len) {
      int pos = args.seq_len - args.state_len + X;
      float4 b_p = ucl::Convert<float4>(args.bcx.Read(pos, Y, S));
      float4 x_p = ucl::Convert<float4>(args.bcx.Read(pos, Y, S + 2 * args.hidden_slices));
      args.conv_state_out.Write(ucl::Convert<args.conv_state_out::type>(b_p * x_p), X, Y, S);
    }
  } else if (X == 0) {
    for (int sx = 0; sx < args.state_len; ++sx) {
      int pos = args.seq_len - args.state_len + sx;
      args.conv_state_out::type sval;
      if (pos < 0) {
        sval = args.conv_state_in.Read(pos + args.state_len, Y, S);
      } else {
        float4 b_p = ucl::Convert<float4>(args.bcx.Read(pos, Y, S));
        float4 x_p = ucl::Convert<float4>(args.bcx.Read(pos, Y, S + 2 * args.hidden_slices));
        sval = ucl::Convert<args.conv_state_out::type>(b_p * x_p);
      }
      args.conv_state_out.Write(sval, sx, Y, S);
    }
  }
}
)";
  ctx.gpu_model_builder->AddGpuOperation(
      {bcx, conv_state_in, conv_filter}, {y_out, conv_state_out},
      std::make_unique<ml_drift::GPUOperation>(std::move(conv_op)),
      "lfm2_short_conv_fused");

  return CheckGpuOpOk(ctx, op);
}

}  // namespace litert::tensor::graph
