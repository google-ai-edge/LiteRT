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

#include "ml_drift_delegate/delegate/composite/hc_kernel.h"

#include <any>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

class HcElementwiseOp : public ::ml_drift::GPUOperation {
 public:
  HcElementwiseOp() = default;
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(dst_[0]->Width(), dst_[0]->Height(),
                            dst_[0]->Slices());
  }
  HcElementwiseOp(HcElementwiseOp&&) = default;
  HcElementwiseOp& operator=(HcElementwiseOp&&) = default;
  HcElementwiseOp(const HcElementwiseOp&) = delete;
  HcElementwiseOp& operator=(const HcElementwiseOp&) = delete;
};

// Inject-add op operating on grouped `BHWC(S, 1, hc_count, D)` streams:
// grid = (hc_count, S, D / 4).
class HcInjectAddGridOp : public ::ml_drift::GPUOperation {
 public:
  HcInjectAddGridOp(int hc_count, int seq_len, int d_slices)
      : hc_count_(hc_count), seq_len_(seq_len), d_slices_(d_slices) {}
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(hc_count_, seq_len_, d_slices_);
  }
  HcInjectAddGridOp(HcInjectAddGridOp&&) = default;
  HcInjectAddGridOp& operator=(HcInjectAddGridOp&&) = default;
  HcInjectAddGridOp(const HcInjectAddGridOp&) = delete;
  HcInjectAddGridOp& operator=(const HcInjectAddGridOp&) = delete;

 private:
  int hc_count_ = 1;
  int seq_len_ = 1;
  int d_slices_ = 1;
};

// Fixed-workgroup op with one workgroup of `wg_size` threads per
// `(token, stream)`.
class HcFixedWgOp : public ::ml_drift::GPUOperation {
 public:
  HcFixedWgOp(int work_group_size, int seq_len, int hc_count)
      : wg_size_(work_group_size), seq_len_(seq_len), hc_count_(hc_count) {
    work_group_size_ = ::ml_drift::int3(work_group_size, 1, 1);
  }
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(wg_size_ * seq_len_, hc_count_, 1);
  }
  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType, const ::ml_drift::GpuInfo&,
      const ::ml_drift::KernelInfo&) const override {
    return {::ml_drift::int3(wg_size_, 1, 1)};
  }
  HcFixedWgOp(HcFixedWgOp&&) = default;
  HcFixedWgOp& operator=(HcFixedWgOp&&) = default;
  HcFixedWgOp(const HcFixedWgOp&) = delete;
  HcFixedWgOp& operator=(const HcFixedWgOp&) = delete;

 private:
  int wg_size_ = 32;
  int seq_len_ = 1;
  int hc_count_ = 1;
};

int HcNormWorkGroupSize(int d_slices) {
  if (d_slices >= 128) return 256;
  if (d_slices >= 64) return 64;
  return 32;
}

std::string ReadExpr(absl::string_view name, bool has_batch,
                     absl::string_view x, absl::string_view y,
                     absl::string_view s, absl::string_view b) {
  if (has_batch) {
    return absl::StrCat("args.", name, ".Read(", x, ", ", y, ", ", s, ", ", b,
                        ")");
  }
  return absl::StrCat("args.", name, ".Read(", x, ", ", y, ", ", s, ")");
}

std::string WriteExpr(absl::string_view name, bool has_batch,
                      absl::string_view val, absl::string_view x,
                      absl::string_view y, absl::string_view s,
                      absl::string_view b) {
  if (has_batch) {
    return absl::StrCat("args.", name, ".Write(", val, ", ", x, ", ", y, ", ",
                        s, ", ", b, ")");
  }
  return absl::StrCat("args.", name, ".Write(", val, ", ", x, ", ", y, ", ", s,
                      ")");
}

std::string EmitSumReduction(int wg) {
  if (wg == 256) {
    return R"(  if (tid < 16) {
    float acc = 0.0f;
    for (int k = tid; k < 256; k += 16) {
      acc += partial[k];
    }
    partial[tid] = acc;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  float sum_sq = partial[0] + partial[1] + partial[2] + partial[3] +
                 partial[4] + partial[5] + partial[6] + partial[7] +
                 partial[8] + partial[9] + partial[10] + partial[11] +
                 partial[12] + partial[13] + partial[14] + partial[15];)";
  }
  return R"(  for (int stride = HC_WG / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      partial[tid] += partial[tid + stride];
    }
    ucl::SyncThreads<WorkGroup, Local>();
  }
  float sum_sq = partial[0];)";
}

}  // namespace

bool IsHcOpName(absl::string_view name) {
  return name == kHcNormType || name == kHcScaledSwishSliceType ||
         name == kHcMixMeanType || name == kHcInjectAddType ||
         name == kHcInjectAddNormType;
}

std::unique_ptr<::ml_drift::GPUOperation> CreateHcNormOp(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor& weight_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int hc_count, float epsilon) {
  const ::ml_drift::BHWC src_shape = src_desc.GetBHWCShape();
  const ::ml_drift::BHWC dst_shape = dst_desc.GetBHWCShape();
  const int seq_len = dst_shape.w;
  const int channels = dst_shape.c;
  const int d = channels / hc_count;
  const int d_slices = d / 4;
  const int wg = HcNormWorkGroupSize(d_slices);
  const int iters = ::ml_drift::DivideRoundUp(d_slices, wg);
  const bool grouped_src = (src_shape.c == d && src_shape.w == hc_count);

  HcFixedWgOp op(wg, seq_len, hc_count);
  op.AddSrcTensor("src", src_desc);
  op.AddSrcTensor("weight", weight_desc);
  op.AddDstTensor("dst", dst_desc);
  op.args_.AddInt("d_slices", d_slices);
  op.args_.AddFloat("inv_dim", 1.0f / static_cast<float>(d));
  op.args_.AddFloat("eps", epsilon);

  const std::string src_read =
      grouped_src ? ReadExpr("src", src_desc.HasAxis(::ml_drift::Axis::kBatch),
                             "c", "0", "s", "t")
                  : ReadExpr("src", src_desc.HasAxis(::ml_drift::Axis::kBatch),
                             "t", "0", "base + s", "0");
  const std::string weight_read =
      ReadExpr("weight", weight_desc.HasAxis(::ml_drift::Axis::kBatch), "0",
               "0", "base + s", "0");
  const std::string dst_write =
      WriteExpr("dst", dst_desc.HasAxis(::ml_drift::Axis::kBatch), "res_value",
                "t", "0", "base + s", "0");

  std::string code;
  if (iters <= 8) {
    // Register-cache `src` slices so we read `src` from global memory only
    // once.
    code = R"(
MAIN_FUNCTION($0) {
  int t = ucl::GetGroupId<0>();
  int c = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  int base = c * args.d_slices;
  __local float partial[HC_WG];
  float4 vals[MAX_ITERS];
  float my_sq = 0.0f;
  for (int u = 0; u < MAX_ITERS; ++u) {
    int s = tid + u * HC_WG;
    if (s < args.d_slices) {
      float4 v = ucl::Convert<float4>(SRC_READ);
      vals[u] = v;
      my_sq += dot(v, v);
    } else {
      vals[u] = ucl::Init<float4>(0.0f);
    }
  }
  partial[tid] = my_sq;
  ucl::SyncThreads<WorkGroup, Local>();
REDUCE_SUM
  float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);
  for (int u = 0; u < MAX_ITERS; ++u) {
    int s = tid + u * HC_WG;
    if (s < args.d_slices) {
      float4 w = ucl::Convert<float4>(WEIGHT_READ);
      float4 res = vals[u] * inv_rms * w;
      args.dst::type res_value = ucl::Convert<args.dst::type>(res);
      DST_WRITE;
    }
  }
}
)";
  } else {
    code = R"(
MAIN_FUNCTION($0) {
  int t = ucl::GetGroupId<0>();
  int c = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  int base = c * args.d_slices;
  __local float partial[HC_WG];
  float my_sq = 0.0f;
  for (int s = tid; s < args.d_slices; s += HC_WG) {
    float4 v = ucl::Convert<float4>(SRC_READ);
    my_sq += dot(v, v);
  }
  partial[tid] = my_sq;
  ucl::SyncThreads<WorkGroup, Local>();
REDUCE_SUM
  float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);
  for (int s = tid; s < args.d_slices; s += HC_WG) {
    float4 v = ucl::Convert<float4>(SRC_READ);
    float4 w = ucl::Convert<float4>(WEIGHT_READ);
    float4 res = v * inv_rms * w;
    args.dst::type res_value = ucl::Convert<args.dst::type>(res);
    DST_WRITE;
  }
}
)";
  }
  absl::StrReplaceAll({{"REDUCE_SUM", EmitSumReduction(wg)}}, &code);
  absl::StrReplaceAll({{"HC_WG", absl::StrCat(wg)},
                       {"MAX_ITERS", absl::StrCat(iters)},
                       {"SRC_READ", src_read},
                       {"WEIGHT_READ", weight_read},
                       {"DST_WRITE", dst_write}},
                      &code);
  op.code_ = std::move(code);
  return std::make_unique<HcFixedWgOp>(std::move(op));
}

std::unique_ptr<::ml_drift::GPUOperation> CreateHcScaledSwishSliceOp(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, float scale) {
  HcElementwiseOp op;
  op.AddSrcTensor("src", src_desc);
  op.AddDstTensor("dst", dst_desc);
  op.args_.AddFloat("scale", scale);
  std::string code = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst.Width() || Y >= args.dst.Height() || S >= args.dst.Slices()) {
    return;
  }
  float4 x = ucl::Convert<float4>(SRC_READ) * args.scale;
  float4 res = x / (ucl::Init<float4>(1.0f) + exp(-x));
  args.dst::type res_value = ucl::Convert<args.dst::type>(res);
  DST_WRITE;
}
)";
  absl::StrReplaceAll(
      {{"SRC_READ", ReadExpr("src", src_desc.HasAxis(::ml_drift::Axis::kBatch),
                             "X", "Y", "S", "0")},
       {"DST_WRITE",
        WriteExpr("dst", dst_desc.HasAxis(::ml_drift::Axis::kBatch),
                  "res_value", "X", "Y", "S", "0")}},
      &code);
  op.code_ = std::move(code);
  return std::make_unique<HcElementwiseOp>(std::move(op));
}

std::unique_ptr<::ml_drift::GPUOperation> CreateHcMixMeanOp(
    const ::ml_drift::TensorDescriptor& up_desc,
    const ::ml_drift::TensorDescriptor& normed_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int hc_count) {
  HcElementwiseOp op;
  op.AddSrcTensor("up", up_desc);
  op.AddSrcTensor("normed", normed_desc);
  op.AddDstTensor("dst", dst_desc);
  op.args_.AddInt("hc_count", hc_count);
  op.args_.AddInt("d_slices", dst_desc.GetBHWCShape().c / 4);
  op.args_.AddFloat("inv_hc_count", 1.0f / static_cast<float>(hc_count));
  std::string code = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst.Width() || Y >= args.dst.Height() || S >= args.dst.Slices()) {
    return;
  }
  float4 acc = ucl::Init<float4>(0.0f);
  for (int c = 0; c < args.hc_count; ++c) {
    int src_s = c * args.d_slices + S;
    float4 u = ucl::Convert<float4>(UP_READ);
    float4 n = ucl::Convert<float4>(NORMED_READ);
    acc += n / (ucl::Init<float4>(1.0f) + exp(-u));
  }
  float4 res = acc * args.inv_hc_count;
  args.dst::type res_value = ucl::Convert<args.dst::type>(res);
  DST_WRITE;
}
)";
  absl::StrReplaceAll(
      {{"UP_READ", ReadExpr("up", up_desc.HasAxis(::ml_drift::Axis::kBatch),
                            "X", "Y", "src_s", "0")},
       {"NORMED_READ",
        ReadExpr("normed", normed_desc.HasAxis(::ml_drift::Axis::kBatch), "X",
                 "Y", "src_s", "0")},
       {"DST_WRITE",
        WriteExpr("dst", dst_desc.HasAxis(::ml_drift::Axis::kBatch),
                  "res_value", "X", "Y", "S", "0")}},
      &code);
  op.code_ = std::move(code);
  return std::make_unique<HcElementwiseOp>(std::move(op));
}

std::unique_ptr<::ml_drift::GPUOperation> CreateHcInjectAddOp(
    const ::ml_drift::TensorDescriptor& h_desc,
    const ::ml_drift::TensorDescriptor& sub_desc,
    const ::ml_drift::TensorDescriptor& inject_src_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int hc_count,
    int inject_offset, float scale, float gate_scale) {
  const ::ml_drift::BHWC dst_shape = dst_desc.GetBHWCShape();
  const int seq_len = dst_shape.b;
  const int d_slices = dst_shape.c / 4;

  HcInjectAddGridOp op(hc_count, seq_len, d_slices);
  op.AddSrcTensor("residual", h_desc);
  op.AddSrcTensor("sublayer", sub_desc);
  op.AddSrcTensor("inject_src", inject_src_desc);
  op.AddDstTensor("dst", dst_desc);
  op.args_.AddInt("hc_count", hc_count);
  op.args_.AddInt("seq_len", seq_len);
  op.args_.AddInt("d_slices", d_slices);
  op.args_.AddInt("inject_offset", inject_offset);
  op.args_.AddFloat("scale", scale);
  op.args_.AddFloat("gate_scale", gate_scale);

  std::string code = R"(
MAIN_FUNCTION($0) {
  int c = ucl::GetGlobalId<0>();
  int t = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (c >= args.hc_count || t >= args.seq_len || s >= args.d_slices) {
    return;
  }
  int ch = args.inject_offset + c;
  int comp = ch % 4;
  float4 iv = ucl::Convert<float4>(INJ_READ);
  float logit = iv.x;
  if (comp == 1) logit = iv.y;
  if (comp == 2) logit = iv.z;
  if (comp == 3) logit = iv.w;
  float gate = args.gate_scale / (1.0f + exp(-logit * args.scale));
  float4 h_val = ucl::Convert<float4>(H_READ);
  float4 sub_val = ucl::Convert<float4>(SUB_READ);
  float4 res = h_val + sub_val * gate;
  args.dst::type res_value = ucl::Convert<args.dst::type>(res);
  DST_WRITE;
}
)";
  absl::StrReplaceAll(
      {{"INJ_READ", ReadExpr("inject_src",
                             inject_src_desc.HasAxis(::ml_drift::Axis::kBatch),
                             "t", "0", "ch / 4", "0")},
       {"H_READ", ReadExpr("residual", h_desc.HasAxis(::ml_drift::Axis::kBatch),
                           "c", "0", "s", "t")},
       {"SUB_READ",
        ReadExpr("sublayer", sub_desc.HasAxis(::ml_drift::Axis::kBatch), "t",
                 "0", "s", "0")},
       {"DST_WRITE",
        WriteExpr("dst", dst_desc.HasAxis(::ml_drift::Axis::kBatch),
                  "res_value", "c", "0", "s", "t")}},
      &code);
  op.code_ = std::move(code);
  return std::make_unique<HcInjectAddGridOp>(std::move(op));
}

std::unique_ptr<::ml_drift::GPUOperation> CreateHcInjectAddNormOp(
    const ::ml_drift::TensorDescriptor& h_desc,
    const ::ml_drift::TensorDescriptor& sub_desc,
    const ::ml_drift::TensorDescriptor& inject_src_desc,
    const ::ml_drift::TensorDescriptor& weight_desc,
    const ::ml_drift::TensorDescriptor& h_next_desc,
    const ::ml_drift::TensorDescriptor& norm_out_desc, int hc_count,
    int inject_offset, float scale, float gate_scale, float epsilon) {
  const ::ml_drift::BHWC h_shape = h_next_desc.GetBHWCShape();
  const int seq_len = h_shape.b;
  const int d = h_shape.c;
  const int d_slices = d / 4;
  const int wg = HcNormWorkGroupSize(d_slices);
  const int iters = ::ml_drift::DivideRoundUp(d_slices, wg);

  HcFixedWgOp op(wg, seq_len, hc_count);
  op.AddSrcTensor("residual", h_desc);
  op.AddSrcTensor("sublayer", sub_desc);
  op.AddSrcTensor("inject_src", inject_src_desc);
  op.AddSrcTensor("weight", weight_desc);
  op.AddDstTensor("h_next", h_next_desc);
  op.AddDstTensor("norm_out", norm_out_desc);
  op.args_.AddInt("d_slices", d_slices);
  op.args_.AddInt("inject_offset", inject_offset);
  op.args_.AddFloat("scale", scale);
  op.args_.AddFloat("gate_scale", gate_scale);
  op.args_.AddFloat("inv_dim", 1.0f / static_cast<float>(d));
  op.args_.AddFloat("eps", epsilon);

  const std::string inj_read =
      ReadExpr("inject_src", inject_src_desc.HasAxis(::ml_drift::Axis::kBatch),
               "t", "0", "ch / 4", "0");
  const std::string h_read = ReadExpr(
      "residual", h_desc.HasAxis(::ml_drift::Axis::kBatch), "c", "0", "s", "t");
  const std::string sub_read =
      ReadExpr("sublayer", sub_desc.HasAxis(::ml_drift::Axis::kBatch), "t", "0",
               "s", "0");
  const std::string weight_read =
      ReadExpr("weight", weight_desc.HasAxis(::ml_drift::Axis::kBatch), "0",
               "0", "base + s", "0");
  const std::string h_next_write =
      WriteExpr("h_next", h_next_desc.HasAxis(::ml_drift::Axis::kBatch), "h_wv",
                "c", "0", "s", "t");
  const std::string norm_write =
      WriteExpr("norm_out", norm_out_desc.HasAxis(::ml_drift::Axis::kBatch),
                "norm_wv", "t", "0", "base + s", "0");

  std::string code;
  if (iters <= 8) {
    code = R"(
MAIN_FUNCTION($0) {
  int t = ucl::GetGroupId<0>();
  int c = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  int base = c * args.d_slices;

  int ch = args.inject_offset + c;
  int comp = ch % 4;
  float4 iv = ucl::Convert<float4>(INJ_READ);
  float logit = iv.x;
  if (comp == 1) logit = iv.y;
  if (comp == 2) logit = iv.z;
  if (comp == 3) logit = iv.w;
  float gate = args.gate_scale / (1.0f + exp(-logit * args.scale));

  __local float partial[HC_WG];
  float4 vals[MAX_ITERS];
  float my_sq = 0.0f;
  for (int u = 0; u < MAX_ITERS; ++u) {
    int s = tid + u * HC_WG;
    if (s < args.d_slices) {
      float4 res = ucl::Convert<float4>(H_READ) +
                   ucl::Convert<float4>(SUB_READ) * gate;
      args.h_next::type h_wv = ucl::Convert<args.h_next::type>(res);
      H_NEXT_WRITE;
      float4 v = ucl::Convert<float4>(h_wv);
      vals[u] = v;
      my_sq += dot(v, v);
    } else {
      vals[u] = ucl::Init<float4>(0.0f);
    }
  }
  partial[tid] = my_sq;
  ucl::SyncThreads<WorkGroup, Local>();
REDUCE_SUM
  float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);

  for (int u = 0; u < MAX_ITERS; ++u) {
    int s = tid + u * HC_WG;
    if (s < args.d_slices) {
      float4 w = ucl::Convert<float4>(WEIGHT_READ);
      float4 norm_res = vals[u] * inv_rms * w;
      args.norm_out::type norm_wv = ucl::Convert<args.norm_out::type>(norm_res);
      NORM_WRITE;
    }
  }
}
)";
  } else {
    code = R"(
MAIN_FUNCTION($0) {
  int t = ucl::GetGroupId<0>();
  int c = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  int base = c * args.d_slices;

  int ch = args.inject_offset + c;
  int comp = ch % 4;
  float4 iv = ucl::Convert<float4>(INJ_READ);
  float logit = iv.x;
  if (comp == 1) logit = iv.y;
  if (comp == 2) logit = iv.z;
  if (comp == 3) logit = iv.w;
  float gate = args.gate_scale / (1.0f + exp(-logit * args.scale));

  __local float partial[HC_WG];
  float my_sq = 0.0f;
  for (int s = tid; s < args.d_slices; s += HC_WG) {
    float4 res = ucl::Convert<float4>(H_READ) +
                 ucl::Convert<float4>(SUB_READ) * gate;
    args.h_next::type h_wv = ucl::Convert<args.h_next::type>(res);
    H_NEXT_WRITE;
    float4 v = ucl::Convert<float4>(h_wv);
    my_sq += dot(v, v);
  }
  partial[tid] = my_sq;
  ucl::SyncThreads<WorkGroup, Local>();
REDUCE_SUM
  float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);

  for (int s = tid; s < args.d_slices; s += HC_WG) {
    float4 res = ucl::Convert<float4>(H_READ) +
                 ucl::Convert<float4>(SUB_READ) * gate;
    float4 v = ucl::Convert<float4>(ucl::Convert<args.h_next::type>(res));
    float4 w = ucl::Convert<float4>(WEIGHT_READ);
    float4 norm_res = v * inv_rms * w;
    args.norm_out::type norm_wv = ucl::Convert<args.norm_out::type>(norm_res);
    NORM_WRITE;
  }
}
)";
  }
  absl::StrReplaceAll({{"REDUCE_SUM", EmitSumReduction(wg)}}, &code);
  absl::StrReplaceAll({{"HC_WG", absl::StrCat(wg)},
                       {"MAX_ITERS", absl::StrCat(iters)},
                       {"INJ_READ", inj_read},
                       {"H_READ", h_read},
                       {"SUB_READ", sub_read},
                       {"WEIGHT_READ", weight_read},
                       {"H_NEXT_WRITE", h_next_write},
                       {"NORM_WRITE", norm_write}},
                      &code);
  op.code_ = std::move(code);
  return std::make_unique<HcFixedWgOp>(std::move(op));
}

namespace {

absl::Status BuildHcGpuGraph(absl::string_view type,
                             const std::vector<uint32_t>& input_ids,
                             const std::vector<uint32_t>& output_ids,
                             const HcAttributes& attr,
                             ::ml_drift::GpuModelBuilder* model_builder) {
  std::vector<::ml_drift::GpuModelBuilder::TensorHandle> srcs;
  srcs.reserve(input_ids.size() + 1);
  for (uint32_t id : input_ids) {
    ABSL_ASSIGN_OR_RETURN(auto t, model_builder->GetTensor(id));
    srcs.push_back(t);
  }

  if (type == kHcNormType) {
    if (srcs.size() != 1 || output_ids.size() != 1) {
      return absl::InvalidArgumentError(
          "odml.hc_norm expects 1 input and 1 output.");
    }
    ABSL_ASSIGN_OR_RETURN(auto out_ref,
                          model_builder->GetTensor(output_ids[0]));
    const int channels = out_ref.tensor_desc.GetBHWCShape().c;
    if (static_cast<int>(attr.weight.size()) != channels) {
      return absl::InvalidArgumentError(
          "odml.hc_norm weight size mismatch with output channels.");
    }
    ::ml_drift::TensorFloat32 w_tensor;
    w_tensor.shape = ::ml_drift::BHWC(1, 1, 1, channels);
    w_tensor.data = attr.weight;
    auto w_handle = model_builder->AddConstantTensor(
        w_tensor, ::ml_drift::DataType::kFloat32);
    srcs.push_back(w_handle);

    ::ml_drift::TensorDescriptor dst_desc = out_ref.tensor_desc;
    auto dst = model_builder->AddTensor(dst_desc);
    auto op = CreateHcNormOp(srcs[0].tensor_desc, w_handle.tensor_desc,
                             dst.tensor_desc, attr.hc_count, attr.epsilon);
    model_builder->AddGpuOperation(srcs, {dst}, std::move(op), "hc_norm");
    return model_builder->UpdateOutputTensor(dst, output_ids[0]);
  }

  if (type == kHcScaledSwishSliceType) {
    if (srcs.size() != 1 || output_ids.size() != 1) {
      return absl::InvalidArgumentError(
          "odml.hc_scaled_swish_slice expects 1 input and 1 output.");
    }
    ABSL_ASSIGN_OR_RETURN(auto out_ref,
                          model_builder->GetTensor(output_ids[0]));
    auto dst = model_builder->AddTensor(out_ref.tensor_desc);
    auto op = CreateHcScaledSwishSliceOp(srcs[0].tensor_desc, dst.tensor_desc,
                                         attr.scale);
    model_builder->AddGpuOperation(srcs, {dst}, std::move(op),
                                   "hc_scaled_swish_slice");
    return model_builder->UpdateOutputTensor(dst, output_ids[0]);
  }

  if (type == kHcMixMeanType) {
    if (srcs.size() != 2 || output_ids.size() != 1) {
      return absl::InvalidArgumentError(
          "odml.hc_mix_mean expects 2 inputs and 1 output.");
    }
    ABSL_ASSIGN_OR_RETURN(auto out_ref,
                          model_builder->GetTensor(output_ids[0]));
    auto dst = model_builder->AddTensor(out_ref.tensor_desc);
    auto op = CreateHcMixMeanOp(srcs[0].tensor_desc, srcs[1].tensor_desc,
                                dst.tensor_desc, attr.hc_count);
    model_builder->AddGpuOperation(srcs, {dst}, std::move(op), "hc_mix_mean");
    return model_builder->UpdateOutputTensor(dst, output_ids[0]);
  }

  if (type == kHcInjectAddType) {
    if (srcs.size() != 3 || output_ids.size() != 1) {
      return absl::InvalidArgumentError(
          "odml.hc_inject_add expects 3 inputs and 1 output.");
    }
    ABSL_ASSIGN_OR_RETURN(auto out_ref,
                          model_builder->GetTensor(output_ids[0]));
    auto dst = model_builder->AddTensor(out_ref.tensor_desc);
    auto op =
        CreateHcInjectAddOp(srcs[0].tensor_desc, srcs[1].tensor_desc,
                            srcs[2].tensor_desc, dst.tensor_desc, attr.hc_count,
                            attr.inject_offset, attr.scale, attr.gate_scale);
    model_builder->AddGpuOperation(srcs, {dst}, std::move(op), "hc_inject_add");
    return model_builder->UpdateOutputTensor(dst, output_ids[0]);
  }

  if (type == kHcInjectAddNormType) {
    if (srcs.size() != 3 || output_ids.size() != 2) {
      return absl::InvalidArgumentError(
          "odml.hc_inject_add_norm expects 3 inputs and 2 outputs.");
    }
    ABSL_ASSIGN_OR_RETURN(auto h_next_ref,
                          model_builder->GetTensor(output_ids[0]));
    ABSL_ASSIGN_OR_RETURN(auto norm_out_ref,
                          model_builder->GetTensor(output_ids[1]));
    const int channels = norm_out_ref.tensor_desc.GetBHWCShape().c;
    if (static_cast<int>(attr.weight.size()) != channels) {
      return absl::InvalidArgumentError(
          "odml.hc_inject_add_norm weight size mismatch with output channels.");
    }
    ::ml_drift::TensorFloat32 w_tensor;
    w_tensor.shape = ::ml_drift::BHWC(1, 1, 1, channels);
    w_tensor.data = attr.weight;
    auto w_handle = model_builder->AddConstantTensor(
        w_tensor, ::ml_drift::DataType::kFloat32);
    srcs.push_back(w_handle);

    auto h_next = model_builder->AddTensor(h_next_ref.tensor_desc);
    auto norm_out = model_builder->AddTensor(norm_out_ref.tensor_desc);
    auto op = CreateHcInjectAddNormOp(
        srcs[0].tensor_desc, srcs[1].tensor_desc, srcs[2].tensor_desc,
        w_handle.tensor_desc, h_next.tensor_desc, norm_out.tensor_desc,
        attr.hc_count, attr.inject_offset, attr.scale, attr.gate_scale,
        attr.epsilon);
    model_builder->AddGpuOperation(srcs, {h_next, norm_out}, std::move(op),
                                   "hc_inject_add_norm");
    ABSL_RETURN_IF_ERROR(
        model_builder->UpdateOutputTensor(h_next, output_ids[0]));
    return model_builder->UpdateOutputTensor(norm_out, output_ids[1]);
  }

  return absl::InvalidArgumentError(absl::StrCat("Unknown HC op ", type));
}

}  // namespace

absl::Status CreateHcFromNode(const std::vector<::ml_drift::Value*>& inputs,
                              const std::vector<::ml_drift::Value*>& outputs,
                              const ::ml_drift::Node& node,
                              ::ml_drift::GpuModelBuilder* model_builder) {
  const HcAttributes& attr =
      std::any_cast<const HcAttributes&>(node.operation.attributes);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) input_ids.push_back(input->id);
  std::vector<uint32_t> output_ids;
  output_ids.reserve(outputs.size());
  for (const auto* output : outputs) output_ids.push_back(output->id);
  return BuildHcGpuGraph(node.operation.type, input_ids, output_ids, attr,
                         model_builder);
}

absl::Status CreateHcFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder) {
  const HcAttributes& attr = std::any_cast<const HcAttributes&>(node.attr);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) input_ids.push_back(input->id);
  std::vector<uint32_t> output_ids;
  output_ids.reserve(outputs.size());
  for (const auto* output : outputs) output_ids.push_back(output->id);
  return BuildHcGpuGraph(node.name, input_ids, output_ids, attr, model_builder);
}

}  // namespace litert::ml_drift
