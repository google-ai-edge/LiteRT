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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_MATCH_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_MATCH_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/mamba2_plugin_fields.h"
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"

namespace litert::nvidia {

struct Mamba2BlockMatch {
  LiteRtOp anchor = nullptr;
  LiteRtOp conv_reader = nullptr;
  LiteRtOp ssm_reader = nullptr;
  std::vector<LiteRtOp> members;
  LiteRtTensor projected = nullptr;
  LiteRtTensor valid = nullptr;
  LiteRtTensor conv_state_in = nullptr;
  LiteRtTensor ssm_state_in = nullptr;
  LiteRtTensor output = nullptr;
  LiteRtTensor conv_state_out = nullptr;
  LiteRtTensor ssm_state_out = nullptr;
  LiteRtNvidiaMamba2BlockShape shape{};
  std::vector<float> conv_weight;
  std::vector<float> params;  // conv bias | dt bias | A | D | norm weight

  LiteRtNvidiaMamba2BlockWeights Weights() const {
    const int h = shape.heads;
    const int channels = h * shape.head_dim + 2 * shape.groups * shape.state_size;
    const float* dt = params.data() + channels;
    return {conv_weight.data(), params.data(), dt, dt + h, dt + 2 * h,
            dt + 3 * h};
  }
};

struct Mamba2LoweringPlan {
  Mamba2PluginFields fields;
  // Dynamic operands in plugin order; slots 3 and 4 are the two constants.
  std::array<LiteRtTensor, 6> inputs;
  std::array<LiteRtTensor, 3> outputs;
};

inline std::optional<Mamba2LoweringPlan> PlanMamba2Lowering(
    const Mamba2BlockMatch& m, int32_t type) {
  const auto f = Mamba2PluginFields::FromShape(m.shape, type, type);
  if (!f.Valid(m.shape.rows) || !m.projected || !m.conv_state_in ||
      !m.ssm_state_in || !m.output || !m.conv_state_out || !m.ssm_state_out ||
      (m.valid != nullptr) != (f.NumInputs() == 6) ||
      m.conv_weight.size() != static_cast<size_t>(f.conv_kernel) * f.Channels() ||
      m.params.size() != static_cast<size_t>(f.Channels() + 3 * f.heads + f.Inner())) {
    return std::nullopt;
  }
  return Mamba2LoweringPlan{
      f, {m.projected, m.conv_state_in, m.ssm_state_in, nullptr, nullptr, m.valid},
      {m.output, m.conv_state_out, m.ssm_state_out}};
}

namespace mamba2_internal {
using compiler::Op;
using compiler::Subgraph;
using compiler::Tensor;
using T = LiteRtTensor;
using Dims = std::vector<int32_t>;
using Order = std::unordered_map<LiteRtOp, size_t>;

inline Dims ShapeOf(const Tensor& t) {
  if (!t.Get()) return {};
  const auto type = t.RankedTensorType();
  if (!type) return {};
  const auto dims = type->Layout().Dimensions();
  return {dims.begin(), dims.end()};
}

inline bool IsFloat(const Tensor& t) {
  return t.Get() && t.ElementType() == ElementType::Float32 &&
         !t.HasQuantization();
}

inline bool Integers(const Tensor& t, const Dims& values) {
  if (!t.Get() || !t.IsConstant() || t.ElementType() != ElementType::Int32 ||
      t.HasQuantization()) return false;
  const auto bytes = t.Weights().Bytes();
  return bytes.size() == values.size() * sizeof(int32_t) &&
         std::memcmp(bytes.data(), values.data(), bytes.size()) == 0;
}

inline std::vector<float> Floats(const Tensor& t, int count) {
  if (!IsFloat(t) || !t.IsConstant() || count <= 0) return {};
  const auto bytes = t.Weights().Bytes();
  if (bytes.size() != count * sizeof(float)) return {};
  std::vector<float> result(count);
  std::memcpy(result.data(), bytes.data(), bytes.size());
  for (float v : result) {
    if (!std::isfinite(v)) return {};
  }
  return result;
}

inline bool IsLutLinearCustom(const Op& op) {
  if (!op.Is(kLiteRtOpCodeTflCustom)) return false;
  const auto code = op.CustomCode();
  return code && *code == "odml.lut_linear";
}

inline bool IsProjection(const Op& op) {
  return op.Is(kLiteRtOpCodeTflFullyConnected) ||
         op.Is(kLiteRtOpCodeTflBatchMatmul) || IsLutLinearCustom(op);
}

// Follow edges rather than tensor names or operator positions. A successful
// match accounts for each operation, including the constant causal masks and
// the state-only branches that aren't reachable from the projection. Partial
// matches live only in this object; no builder state is changed on failure.
class Matcher {
 public:
  Matcher(const LiteRtCompilerContext* ctx, const Order& order,
          const std::unordered_set<T>& inputs,
          const std::unordered_set<T>& outputs)
      : ctx_(ctx), order_(order), inputs_(inputs), outputs_(outputs) {}

  std::optional<Mamba2BlockMatch> Match(const Tensor& conv, std::string* reason) {
    if (!Seed(conv)) {
      if (reason) *reason = "incompatible projections, convolution or state inputs";
      return std::nullopt;
    }
    const T gate = Slice(m_.projected, {0, 0, 0}, {1, rows_, inner_});
    const T raw = Slice(m_.projected, {0, 0, inner_}, {1, rows_, channels_});
    const T delta = Slice(m_.projected, {0, 0, inner_ + channels_},
                          {1, rows_, heads_});
    const T window = Concat({m_.conv_state_in, raw}, 1,
                            {1, rows_ + history_, channels_});
    const T activated = rows_ == 1 ? StepConv(window) : ChunkConv(window);
    const T x = Slice(activated, {0, 0, 0}, {1, rows_, inner_});
    const T b = Slice(activated, {0, 0, inner_}, {1, rows_, groups_ * n_});
    const T c = Slice(activated, {0, 0, inner_ + groups_ * n_},
                      {1, rows_, groups_ * n_});
    const T dt = Softplus(delta);
    if (!ok_) return Reject(reason, "convolution, mask or softplus mismatch");
    const T y = rows_ == 1 ? Step(x, b, c, dt) : Chunk(x, b, c, dt);
    if (!ok_) return Reject(reason, "state update does not implement the scan");
    const T gated = Mul(y, Silu(gate), {1, rows_, inner_});
    if (!Norm(gated) || !ok_) return Reject(reason, "gated norm mismatch");
    if (!Closed()) return Reject(reason, "shared or misordered region boundary");
    for (const auto& p : {&bias_, &dt_bias_, &a_, &d_, &norm_}) {
      m_.params.insert(m_.params.end(), p->begin(), p->end());
    }
    if (!PlanMamba2Lowering(m_, 0)) return Reject(reason, "invalid plugin shape");
    return std::move(m_);
  }

 private:
  static std::nullopt_t Reject(std::string* out, const char* why) {
    if (out) *out = why;
    return std::nullopt;
  }
  Tensor View(T t) const { return Tensor(ctx_, t); }
  Op Producer(T t) const {
    if (t) {
      const auto def = View(t).DefiningOp();
      if (def) return Op(ctx_, def->op);
    }
    return {};
  }
  T Arg(T result, int i) const {
    const Op op = Producer(result);
    if (!op.Get()) return nullptr;
    const auto input = op.Input(i);
    return input ? input->Get() : nullptr;
  }
  bool HasUser(T t, LiteRtOpCode code) const {
    if (t) {
      for (const auto& use : View(t).Uses()) {
        if (use.user.Is(code)) return true;
      }
    }
    return false;
  }

  // Cut the forward cone at this mixer's output projection. In particular,
  // don't follow a residual edge into a second mixer with identical states.
  // The only unseen rank-4 input to the scan is reached through up to two
  // state views (transpose, reshape) in the chunked form.
  bool Seed(const Tensor& conv) {
    const auto uses = conv.Uses();
    const auto dims = ShapeOf(conv);
    if (!IsFloat(conv) || dims.size() != 3 || dims[0] != 1 || dims[1] < 1 ||
        dims[1] > 7 || dims[2] < 1 || uses.size() != 1 ||
        !uses[0].user.Is(kLiteRtOpCodeTflConcatenation) ||
        uses[0].user_arg_ind != 0) return false;
    m_.conv_state_in = conv.Get();
    m_.conv_reader = uses[0].user.Get();
    const auto raw = uses[0].user.Input(1);
    if (!raw || !Producer(raw->Get()).Is(kLiteRtOpCodeTflSlice)) return false;
    m_.projected = Arg(raw->Get(), 0);
    const auto proj = ShapeOf(View(m_.projected));
    const auto begin = View(Arg(raw->Get(), 1));
    if (proj.size() != 3 || proj[0] != 1 || proj[1] < 1 || proj[1] > 4096 ||
        !IsFloat(View(m_.projected)) || !IsProjection(Producer(m_.projected)) ||
        !begin.Get() || !begin.IsConstant() ||
        begin.Weights().Bytes().size() != 3 * sizeof(int32_t)) {
      return false;
    }
    std::memcpy(&inner_, begin.Weights().Bytes().data() + 2 * sizeof(int32_t),
                sizeof(inner_));
    channels_ = dims[2];
    history_ = dims[1];
    rows_ = proj[1];
    if (inner_ < 1 || inner_ > 1024 * 128 || channels_ <= inner_ ||
        channels_ > inner_ + 2 * 1024 * 128 || proj[2] <= inner_ + channels_) {
      return false;
    }
    heads_ = proj[2] - inner_ - channels_;
    if (heads_ > 1024 || inner_ % heads_) return false;
    p_ = inner_ / heads_;
    std::vector<T> work{m_.projected};
    std::unordered_set<LiteRtOp> seen;
    for (size_t i = 0; i < work.size(); ++i) {
      for (const auto& use : View(work[i]).Uses()) {
        const Op op = use.user;
        if (!seen.insert(op.Get()).second) continue;
        // At most two group expansions, plus the fixed scan and norm.
        if (seen.size() > 160 + 2 * static_cast<size_t>(heads_)) return false;
        const auto in = op.Inputs();
        if (IsProjection(op) && in.size() >= 2 &&
            ShapeOf(in[0]) == Dims{1, rows_, inner_}) {
          const auto w = ShapeOf(in[1]);
          const bool lut_packed_4bit =
              IsLutLinearCustom(op) && w.size() == 2 && w[1] * 2 == inner_;
          if (out_proj_ || w.size() != 2 ||
              (w[0] != inner_ && w[1] != inner_ && !lut_packed_4bit)) {
            return false;
          }
          out_proj_ = op.Get();
          continue;
        }
        for (const auto& t : in) {
          T source = t.Get();
          for (int j = 0; j < 2; ++j) {
            const Op def = Producer(source);
            if (!def.Is(kLiteRtOpCodeTflReshape) &&
                !def.Is(kLiteRtOpCodeTflTranspose)) break;
            source = Arg(source, 0);
          }
          if (!inputs_.count(source)) continue;
          const auto state = ShapeOf(View(source));
          if (state.size() != 4 || state[0] != 1 || state[1] != heads_ ||
              state[2] != p_) continue;
          if ((m_.ssm_state_in && m_.ssm_state_in != source) ||
              !IsFloat(View(source)) || View(source).Uses().size() != 1) {
            return false;
          }
          m_.ssm_state_in = source;
          m_.ssm_reader = View(source).Uses()[0].user.Get();
          n_ = state[3];
        }
        if (op.Is(kLiteRtOpCodeTflCumsum)) {
          if (in.empty()) return false;
          const auto shape = ShapeOf(in[0]);
          if (shape.size() != 2 || shape[1] < 1) return false;
          if (!chunk_) chunk_ = shape[1];
        }
        for (const auto& out : op.Outputs()) work.push_back(out.Get());
      }
    }
    if (!out_proj_ || n_ < 1 || n_ > 128 || (channels_ - inner_) % (2 * n_)) {
      return false;
    }
    groups_ = (channels_ - inner_) / (2 * n_);
    m_.shape = {rows_, heads_, p_, n_, groups_, 1, history_ + 1, 0,
                1.0f, 0.0f, 0.0f, 20.0f};
    return LiteRtNvidiaMamba2BlockSupports(&m_.shape);
  }

  // Take a unique consumer at a specified input slot. Wildcard operands are
  // checked separately (e.g. a transpose permutation or a weight). Failure is
  // sticky, so a missing edge cannot turn into a wildcard in another match.
  template <class Check>
  T Take(LiteRtOpCode code, const std::vector<T>& args, const Dims& shape,
         Check check, int slot = 0) {
    if (!ok_ || !args[slot]) return Fail();
    T result = nullptr;
    LiteRtOp found = nullptr;
    for (const auto& use : View(args[slot]).Uses()) {
      const Op op = use.user;
      if (!op.Is(code) || use.user_arg_ind != static_cast<LiteRtParamIndex>(slot)) {
        continue;
      }
      const auto in = op.Inputs();
      const auto out = op.Outputs();
      if (in.size() != args.size() || out.size() != 1 ||
          (!shape.empty() && ShapeOf(out[0]) != shape)) continue;
      bool equal = true;
      for (size_t j = 0; j < args.size(); ++j) {
        if (!in[j].Get() || (args[j] && in[j].Get() != args[j])) equal = false;
      }
      if (!equal || !check(op, in)) continue;
      if (found || (code == kLiteRtOpCodeTflGreater
                        ? out[0].ElementType() != ElementType::Bool
                        : !IsFloat(out[0]))) return Fail();
      found = op.Get();
      result = out[0].Get();
    }
    if (!found || !members_.insert(found).second) return Fail();
    return result;
  }

  T Fail() {
    ok_ = false;
    return nullptr;
  }
  T Unary(LiteRtOpCode code, T x) {
    return Take(code, {x}, ShapeOf(View(x)),
                [](const Op&, const auto&) { return true; });
  }
  T Reshape(T x, const Dims& shape) {
    return Take(kLiteRtOpCodeTflReshape, {x, nullptr}, shape,
                [&](const Op&, const auto& in) { return Integers(in[1], shape); });
  }
  T Transpose(T x, const Dims& axes) {
    const auto shape = ShapeOf(View(x));
    if (shape.size() != axes.size()) return Fail();
    Dims out;
    for (int axis : axes) out.push_back(shape[axis]);
    return Take(kLiteRtOpCodeTflTranspose, {x, nullptr}, out,
                [&](const Op&, const auto& in) { return Integers(in[1], axes); });
  }
  T Slice(T x, const Dims& start, const Dims& size) {
    return Take(kLiteRtOpCodeTflSlice, {x, nullptr, nullptr}, size,
                [&](const Op&, const auto& in) {
                  return Integers(in[1], start) && Integers(in[2], size);
                });
  }
  T Concat(const std::vector<T>& args, int axis, const Dims& shape, int slot = 0) {
    return Take(kLiteRtOpCodeTflConcatenation, args, shape,
                [&](const Op& op, const auto&) {
                  int32_t actual = 0;
                  uint32_t act = 0;
                  return ctx_->get_concatenation_axis_option(op.Get(), &actual) ==
                             kLiteRtStatusOk && actual == axis &&
                         ctx_->get_concatenation_fused_activation_option(
                             op.Get(), &act) == kLiteRtStatusOk &&
                         act == kActivationFunctionTypeNone;
                }, slot);
  }
  T Reduce(T x, int axis, const Dims& shape, bool mean = false,
           bool keep_dims = false) {
    return Take(mean ? kLiteRtOpCodeTflMean : kLiteRtOpCodeTflSum, {x, nullptr},
                shape, [&](const Op& op, const auto& in) {
                  bool keep = false;
                  auto get = mean ? ctx_->get_mean_keep_dims_option
                                  : ctx_->get_sum_keep_dims_option;
                  return Integers(in[1], {axis}) &&
                         get(op.Get(), &keep) == kLiteRtStatusOk &&
                         keep == keep_dims;
                });
  }
  T Binary(LiteRtOpCode code, T x, T y, const Dims& shape, int slot = 0,
           uint32_t activation = kActivationFunctionTypeNone) {
    return Take(code, {x, y}, shape, [&](const Op& op, const auto&) {
      auto get = code == kLiteRtOpCodeTflMul ? ctx_->get_mul_fused_activation_option
                 : code == kLiteRtOpCodeTflAdd ? ctx_->get_add_fused_activation_option
                                               : ctx_->get_sub_fused_activation_option;
      uint32_t act = 0;
      return get(op.Get(), &act) == kLiteRtStatusOk && act == activation;
    }, slot);
  }
  T Mul(T x, T y, const Dims& shape) {
    return Binary(kLiteRtOpCodeTflMul, x, y, shape);
  }
  T Add(T x, T y, const Dims& shape) {
    return Binary(kLiteRtOpCodeTflAdd, x, y, shape);
  }
  T Silu(T x) {
    return Mul(x, Unary(kLiteRtOpCodeTflLogistic, x), ShapeOf(View(x)));
  }
  T Matmul(T x, T y, const Dims& shape, bool adj_x = false, bool adj_y = false) {
    return Take(kLiteRtOpCodeTflBatchMatmul, {x, y}, shape,
                [&](const Op& op, const auto&) {
                  bool a, b;
                  return ctx_->get_batch_matmul_adj_x_option(op.Get(), &a) ==
                             kLiteRtStatusOk && a == adj_x &&
                         ctx_->get_batch_matmul_adj_y_option(op.Get(), &b) ==
                             kLiteRtStatusOk && b == adj_y;
                });
  }

  // Read a trained constant. Match the broadcast shape as well as its byte
  // count; the wrong singleton axis changes the meaning of D and A.
  T Parameter(LiteRtOpCode code, T x, const Dims& dims, const Dims& out,
              std::vector<float>& values) {
    const T result = Take(code, {x, nullptr}, out,
                          [&](const Op& op, const auto& in) {
      if (!in[1].IsConstant() || ShapeOf(in[1]) != dims) return false;
      uint32_t act = 0;
      auto get = code == kLiteRtOpCodeTflAdd ? ctx_->get_add_fused_activation_option
                                            : ctx_->get_mul_fused_activation_option;
      return get(op.Get(), &act) == kLiteRtStatusOk &&
             act == kActivationFunctionTypeNone;
    });
    int count = 1;
    for (int dim : dims) count *= dim;
    values = Floats(View(Arg(result, 1)), count);
    return values.empty() ? Fail() : result;
  }

  T StepConv(T window) {
    const Dims dims{1, history_ + 1, channels_};
    const T products = Parameter(kLiteRtOpCodeTflMul, window, dims, dims,
                                 m_.conv_weight);
    T v = Reduce(products, 1, {1, channels_});
    const Dims output{1, 1, channels_};
    if (HasUser(v, kLiteRtOpCodeTflAdd)) {
      v = Parameter(kLiteRtOpCodeTflAdd, v, output, output, bias_);
    } else {
      bias_.assign(channels_, 0);
      v = Reshape(v, output);
    }
    m_.conv_state_out = Slice(window, {0, 1, 0}, {1, history_, channels_});
    return Silu(v);
  }

  bool DepthwiseOptions(const Op& op) const {
    uint32_t padding = 0, act = 0;
    for (auto get : {ctx_->get_depthwise_conv_2d_stride_w_option,
                     ctx_->get_depthwise_conv_2d_stride_h_option,
                     ctx_->get_depthwise_conv_2d_dilation_w_option,
                     ctx_->get_depthwise_conv_2d_dilation_h_option,
                     ctx_->get_depthwise_conv_2d_depth_multiplier_option}) {
      int32_t value;
      if (get(op.Get(), &value) != kLiteRtStatusOk || value != 1) return false;
    }
    return ctx_->get_depthwise_conv_2d_padding_option(op.Get(), &padding) ==
               kLiteRtStatusOk && padding == 1 &&  // VALID
           ctx_->get_depthwise_conv_2d_fused_activation_option(op.Get(), &act) ==
               kLiteRtStatusOk && act == kActivationFunctionTypeNone;
  }

  // The chunked export uses a VALID depthwise convolution with singleton
  // height. The trained bias may follow the transpose rather than being an
  // operand of DEPTHWISE_CONV_2D (whose fused bias is then zero).
  T ChunkConv(T window) {
    const int length = history_ + rows_;
    T image = Transpose(window, {0, 2, 1});
    image = Reshape(image, {1, channels_, 1, length});
    image = Transpose(image, {0, 2, 3, 1});
    T v = Take(kLiteRtOpCodeTflDepthwiseConv2d, {image, nullptr, nullptr},
               {1, 1, rows_, channels_}, [&](const Op& op, const auto& in) {
      return DepthwiseOptions(op) &&
             ShapeOf(in[1]) == Dims{1, 1, history_ + 1, channels_} &&
             ShapeOf(in[2]) == Dims{channels_};
    });
    m_.conv_weight = Floats(View(Arg(v, 1)), (history_ + 1) * channels_);
    bias_ = Floats(View(Arg(v, 2)), channels_);
    if (m_.conv_weight.empty() || bias_.empty()) return Fail();
    v = Transpose(v, {0, 3, 1, 2});
    if (HasUser(v, kLiteRtOpCodeTflAdd)) {
      if (std::any_of(bias_.begin(), bias_.end(), [](float x) { return x != 0; })) {
        return Fail();
      }
      v = Parameter(kLiteRtOpCodeTflAdd, v, {1, channels_, 1, 1},
                    {1, channels_, 1, rows_}, bias_);
    }
    v = Silu(Transpose(Reshape(v, {1, channels_, rows_}), {0, 2, 1}));
    if (!HasUser(v, kLiteRtOpCodeTflMul)) {
      m_.conv_state_out = Slice(window, {0, rows_, 0}, {1, history_, channels_});
      return v;
    }
    v = Mul(v, nullptr, {1, rows_, channels_});
    broadcast_mask_ = Arg(v, 1);
    m_.valid = Arg(broadcast_mask_, 0);
    if (!Producer(broadcast_mask_).Is(kLiteRtOpCodeTflReshape) ||
        ShapeOf(View(broadcast_mask_)) != Dims{1, rows_, 1} ||
        !IsFloat(View(broadcast_mask_)) || !IsFloat(View(m_.valid)) ||
        ShapeOf(View(m_.valid)) != Dims{1, rows_} ||
        !Integers(View(Arg(broadcast_mask_, 1)), {1, rows_, 1})) return Fail();
    // Validity must be binary: only fold a float mask derived from a bool.
    T bits = Arg(m_.valid, 0);
    if (!Producer(m_.valid).Is(kLiteRtOpCodeTflCast) || !bits ||
        View(bits).ElementType() != ElementType::Bool) return Fail();
    m_.shape.flags |= kLiteRtNvidiaMamba2HasValid;
    // relu(1 - abs(arange(length) - (sum(mask) + arange(history))))
    // selects exactly the contiguous window starting at the valid count.
    const T count = Reduce(m_.valid, 1, {1, 1}, false, true);
    T indices = Add(count, nullptr, {1, history_});
    if (!Iota(Arg(indices, 1), history_)) return Fail();
    indices = Reshape(indices, {1, history_, 1});
    const Dims shape{1, history_, length};
    const T diff = Binary(kLiteRtOpCodeTflSub, nullptr, indices, shape, 1);
    if (!Iota(Arg(diff, 0), length)) return Fail();
    const T selector = Binary(kLiteRtOpCodeTflSub, nullptr,
                              Unary(kLiteRtOpCodeTflAbs, diff), shape, 1,
                              kActivationFunctionTypeRelu);
    if (Scalar(Arg(selector, 0)) != 1) return Fail();
    m_.conv_state_out = Matmul(selector, Reshape(window, {length, channels_}),
                               {1, history_, channels_});
    return v;
  }

  bool Iota(T tensor, int count) const {
    const auto values = Floats(View(tensor), count);
    if (values.empty()) return false;
    for (int i = 0; i < count; ++i) {
      if (values[i] != i) return false;
    }
    return true;
  }
  float Scalar(T tensor) {
    const auto values = Floats(View(tensor), 1);
    if (values.empty()) {
      ok_ = false;
      return 0;
    }
    return values[0];
  }

  T Softplus(T delta) {
    const Dims shape = rows_ == 1 ? Dims{1, heads_} : Dims{1, rows_, heads_};
    T z = Parameter(kLiteRtOpCodeTflAdd, delta,
                    rows_ == 1 ? Dims{1, heads_} : Dims{1, 1, heads_},
                    {1, rows_, heads_}, dt_bias_);
    if (rows_ == 1) z = Reshape(z, shape);
    const T sum = Add(Unary(kLiteRtOpCodeTflExp, z), nullptr, shape);
    if (Scalar(Arg(sum, 1)) != 1) return Fail();
    const auto any = [](const Op&, const auto&) { return true; };
    const T test = Take(kLiteRtOpCodeTflGreater, {z, nullptr}, shape, any);
    m_.shape.softplus_threshold = Scalar(Arg(test, 1));
    T dt = Take(kLiteRtOpCodeTflSelect,
                {test, z, Unary(kLiteRtOpCodeTflLog, sum)}, shape, any);
    if (rows_ == 1) return dt;
    if (HasUser(dt, kLiteRtOpCodeTflMaximum)) {
      dt = Take(kLiteRtOpCodeTflMaximum, {dt, nullptr}, shape, any);
      m_.shape.flags |= kLiteRtNvidiaMamba2ClampMin;
      m_.shape.dt_min = Scalar(Arg(dt, 1));
    }
    if (HasUser(dt, kLiteRtOpCodeTflMinimum)) {
      dt = Take(kLiteRtOpCodeTflMinimum, {dt, nullptr}, shape, any);
      m_.shape.flags |= kLiteRtNvidiaMamba2ClampMax;
      m_.shape.dt_max = Scalar(Arg(dt, 1));
    }
    return m_.valid ? Mul(dt, broadcast_mask_, shape) : dt;
  }

  // The single-step export repeats each group's N values by multiplying
  // by a vector of ones, then moving the repeat axis before N.
  T StepGroups(T x) {
    const int repeat = heads_ / groups_;
    if (repeat > 1) {
      T grouped = Reshape(x, {groups_, n_, 1});
      T rep = Mul(grouped, nullptr, {groups_, n_, repeat});
      const auto ones = Floats(View(Arg(rep, 1)), repeat);
      if (ones.empty() ||
          !std::all_of(ones.begin(), ones.end(), [](float v) { return v == 1; })) {
        return Fail();
      }
      x = Transpose(rep, {0, 2, 1});
    }
    return Reshape(x, {1, heads_, 1, n_});
  }

  T Step(T x, T b, T c, T dt) {
    const Dims state{1, heads_, p_, n_}, row{1, heads_, p_};
    const T log_decay = Parameter(kLiteRtOpCodeTflMul, dt, {1, heads_},
                                  {1, heads_}, a_);
    const T decay = Reshape(Unary(kLiteRtOpCodeTflExp, log_decay),
                            {1, heads_, 1, 1});
    const T db = Mul(Reshape(dt, {1, heads_, 1, 1}), StepGroups(b),
                     {1, heads_, 1, n_});
    const T update = Mul(db, Reshape(x, {1, heads_, p_, 1}), state);
    m_.ssm_state_out = Add(Mul(m_.ssm_state_in, decay, state), update, state);
    const T product = Mul(m_.ssm_state_out, StepGroups(c), state);
    const T skip = Parameter(kLiteRtOpCodeTflMul, Reshape(x, row),
                             {1, heads_, 1}, row, d_);
    return Reshape(Add(Reduce(product, 3, row), skip, row), {1, 1, inner_});
  }

  T ChunkGroups(T x) {
    T grouped = Reshape(x, {1, rows_, groups_, n_});
    if (groups_ == heads_) return grouped;
    std::vector<T> parts;
    for (int g = 0; g < groups_; ++g) {
      T part = Slice(grouped, {0, 0, g, 0}, {1, rows_, 1, n_});
      parts.insert(parts.end(), heads_ / groups_, part);
    }
    return Concat(parts, 2, {1, rows_, heads_, n_});
  }
  T CumSum(T x, const Dims& dims) {
    return Take(kLiteRtOpCodeTflCumsum, {x, nullptr}, dims,
                [&](const Op& op, const auto& in) {
      bool exclusive, reverse;
      return Integers(in[1], {1}) &&
             LITERT_ABI_HAS_API(ctx_, 1, get_cumsum_exclusive_option) &&
             LITERT_ABI_HAS_API(ctx_, 1, get_cumsum_reverse_option) &&
             ctx_->get_cumsum_exclusive_option(op.Get(), &exclusive) ==
                 kLiteRtStatusOk && !exclusive &&
             ctx_->get_cumsum_reverse_option(op.Get(), &reverse) ==
                 kLiteRtStatusOk && !reverse;
    });
  }

  // exp(prefix[t] - prefix[j]) on and below the diagonal, zero above.
  // The two applications of the same mask avoid exp of a large positive
  // difference above the diagonal. Its SELECT_V2 has only constant operands.
  T SegmentDecay(T prefix, int batch, int size) {
    const Dims matrix{batch, size, size};
    const T delta = Binary(kLiteRtOpCodeTflSub,
                           Reshape(prefix, {batch, size, 1}),
                           Reshape(prefix, {batch, 1, size}), matrix);
    T masked = Mul(delta, nullptr, matrix);
    const T mask = Arg(masked, 1);
    const Op select = Producer(mask);
    if (!select.Is(kLiteRtOpCodeTflSelectV2) || select.Inputs().size() != 3 ||
        ShapeOf(View(mask)) != Dims{size, size} || !IsFloat(View(mask)) ||
        Scalar(Arg(mask, 1)) != 1 || Scalar(Arg(mask, 2)) != 0) return Fail();
    const Tensor lower = View(Arg(mask, 0));
    if (select.Outputs().size() != 1 || !lower.Get() ||
        lower.ElementType() != ElementType::Bool ||
        !lower.IsConstant() || ShapeOf(lower) != Dims{size, size}) return Fail();
    const auto bytes = lower.Weights().Bytes();
    if (bytes.size() != static_cast<size_t>(size) * size) return Fail();
    for (int i = 0; i < size; ++i) {
      for (int j = 0; j < size; ++j) {
        if (bytes[i * size + j] != (i >= j)) return Fail();
      }
    }
    members_.insert(select.Get());
    return Mul(Unary(kLiteRtOpCodeTflExp, masked), mask, matrix);
  }

  // Match the diagonal, terminal state, inter-chunk and off-diagonal
  // contractions separately. Counting matmuls alone would also admit, e.g.,
  // swapped B/C inputs or a transposed state with equal P and N.
  T Chunk(T x, T b, T c, T dt) {
    const int l = chunk_;
    if (l < 2 || rows_ % l != 0) return Fail();  // No explicit tail padding.
    const int chunks = rows_ / l, batch = heads_ * chunks;
    const int np = n_ * p_;
    const Dims row{1, rows_, heads_, p_};
    const T values = Reshape(x, row);
    const T skip = Parameter(kLiteRtOpCodeTflMul, values, {1, 1, heads_, 1},
                             row, d_);
    const T dx = Mul(values, Reshape(dt, {1, rows_, heads_, 1}), row);
    const T da = Parameter(kLiteRtOpCodeTflMul, dt, {1, 1, heads_},
                           {1, rows_, heads_}, a_);
    const auto fold = [&](T tensor, int last) {
      return Reshape(Transpose(tensor, {0, 2, 1, 3}), {batch, l, last});
    };
    const T xf = fold(dx, p_);
    const T bf = fold(ChunkGroups(b), n_);
    const T cf = fold(ChunkGroups(c), n_);
    const T prefix = CumSum(Reshape(Transpose(da, {0, 2, 1}), {batch, l}),
                            {batch, l});
    const T scores = Matmul(cf, bf, {batch, l, l}, false, true);
    const T decay = SegmentDecay(prefix, batch, l);
    const T diag = Matmul(Mul(scores, decay, {batch, l, l}), xf, {batch, l, p_});
    const T last = Slice(prefix, {0, l - 1}, {batch, 1});
    const T to_end = Unary(kLiteRtOpCodeTflExp,
                           Binary(kLiteRtOpCodeTflSub, last, prefix, {batch, l}));
    const T weighted = Mul(bf, Reshape(to_end, {batch, l, 1}), {batch, l, n_});
    const T terminal = Matmul(weighted, xf, {batch, n_, p_}, true);
    const T old = Transpose(m_.ssm_state_in, {0, 1, 3, 2});
    const T states = Concat({Reshape(old, {heads_, 1, np}),
                             Reshape(terminal, {heads_, chunks, np})},
                            1, {heads_, chunks + 1, np});
    const T totals = Concat({nullptr, Reshape(last, {heads_, chunks})},
                            1, {heads_, chunks + 1}, 1);
    const auto zeros = Floats(View(Arg(totals, 0)), heads_);
    if (zeros.empty() || ShapeOf(View(Arg(totals, 0))) != Dims{heads_, 1} ||
        !std::all_of(zeros.begin(), zeros.end(), [](float v) { return v == 0; })) {
      return Fail();
    }
    const T inter = SegmentDecay(CumSum(totals, {heads_, chunks + 1}),
                                 heads_, chunks + 1);
    const T all = Matmul(inter, states, {heads_, chunks + 1, np});
    const T previous = Slice(all, {0, 0, 0}, {heads_, chunks, np});
    const T final = Slice(all, {0, chunks, 0}, {heads_, 1, np});
    m_.ssm_state_out = Transpose(Reshape(final, {1, heads_, n_, p_}), {0, 1, 3, 2});
    const Dims folded{batch, l, p_};
    const T cross = Matmul(cf, Reshape(previous, {batch, n_, p_}), folded);
    const T off = Mul(cross, Reshape(Unary(kLiteRtOpCodeTflExp, prefix),
                                     {batch, l, 1}), folded);
    const T mix = Reshape(Add(diag, off, folded), {1, heads_, rows_, p_});
    return Reshape(Add(Transpose(mix, {0, 2, 1, 3}), skip, row),
                   {1, rows_, inner_});
  }

  bool Norm(T gated) {
    const T grouped = Take(kLiteRtOpCodeTflReshape, {gated, nullptr}, {},
                           [](const Op&, const auto&) { return true; });
    const auto dims = ShapeOf(View(grouped));
    if (dims.size() != 4 || dims[0] != 1 || dims[1] != rows_ || dims[2] <= 0 ||
        dims[3] <= 0 || int64_t{dims[2]} * dims[3] != inner_ ||
        !Integers(View(Arg(grouped, 1)), dims)) return false;
    const int groups = dims[2];
    m_.shape.norm_groups = groups;
    const T mean = Reduce(Mul(grouped, grouped, dims), 3, {1, rows_, groups}, true);
    const T sum = Add(mean, nullptr, {1, rows_, groups});
    m_.shape.eps = Scalar(Arg(sum, 1));
    const T inv = Unary(kLiteRtOpCodeTflRsqrt, Reshape(sum, {1, rows_, groups, 1}));
    const Dims out{1, rows_, inner_};
    const T normalized = Reshape(Mul(grouped, inv, dims), out);
    m_.output = Parameter(kLiteRtOpCodeTflMul, normalized, {1, 1, inner_}, out,
                          norm_);
    m_.anchor = Producer(m_.output).Get();
    return m_.anchor != nullptr;
  }

  bool Closed() {
    const auto anchor = order_.find(m_.anchor);
    if (anchor == order_.end() || !outputs_.count(m_.conv_state_out) ||
        !outputs_.count(m_.ssm_state_out)) return false;
    const auto out = Op(ctx_, out_proj_).Input(0);
    if (!out || out->Get() != m_.output) return false;
    for (LiteRtOp handle : members_) {
      if (!order_.count(handle)) return false;
      const Op op(ctx_, handle);
      for (const Tensor& t : op.Inputs()) {
        const auto def = t.DefiningOp();
        if (t.IsConstant() || (def && members_.count(def->op))) continue;
        const T v = t.Get();
        if (v != m_.projected && v != m_.conv_state_in && v != m_.ssm_state_in &&
            v != m_.valid && v != broadcast_mask_) return false;
        if (def && (!order_.count(def->op) || order_.at(def->op) >= anchor->second)) {
          return false;
        }
      }
      for (const Tensor& t : op.Outputs()) {
        if (outputs_.count(t.Get()) && t.Get() != m_.conv_state_out &&
            t.Get() != m_.ssm_state_out) return false;
        for (const auto& use : t.Uses()) {
          const LiteRtOp user = use.user.Get();
          if (members_.count(user)) continue;
          if (t.Get() != m_.output || user != out_proj_ ||
              !order_.count(user) || order_.at(user) <= anchor->second) return false;
        }
      }
    }
    m_.members.assign(members_.begin(), members_.end());
    std::sort(m_.members.begin(), m_.members.end(), [&](LiteRtOp a, LiteRtOp b) {
      return order_.at(a) < order_.at(b);
    });
    return true;
  }

  const LiteRtCompilerContext* ctx_;
  const Order& order_;
  const std::unordered_set<T>& inputs_;
  const std::unordered_set<T>& outputs_;
  bool ok_ = true;
  Mamba2BlockMatch m_;
  LiteRtOp out_proj_ = nullptr;
  std::unordered_set<LiteRtOp> members_;
  T broadcast_mask_ = nullptr;
  std::vector<float> bias_, dt_bias_, a_, d_, norm_;
  int rows_ = 0, history_ = 0, channels_ = 0, inner_ = 0;
  int heads_ = 0, p_ = 0, n_ = 0, groups_ = 0, chunk_ = 0;
};

}  // namespace mamba2_internal

// A complete, disjoint plan or no claim for a candidate. Callers may inspect
// a rejection without depending on the builder's TensorRT or CUDA libraries.
template <typename IsClaimed>
std::vector<Mamba2BlockMatch> FindMamba2Matches(
    const compiler::Subgraph& graph,
    const std::unordered_map<LiteRtOp, size_t>& order, IsClaimed is_claimed,
    std::string* rejection = nullptr) {
  std::unordered_set<LiteRtTensor> inputs, outputs;
  std::unordered_set<LiteRtOp> reserved;
  std::vector<Mamba2BlockMatch> result;
  for (const auto& t : graph.Inputs()) inputs.insert(t.Get());
  for (const auto& t : graph.Outputs()) outputs.insert(t.Get());
  if (rejection) *rejection = "no convolution state input";
  for (const auto& t : graph.Inputs()) {
    const auto dims = mamba2_internal::ShapeOf(t);
    if (dims.size() != 3 || dims[0] != 1 || dims[1] < 1 || dims[1] > 7) continue;
    mamba2_internal::Matcher candidate(graph.ctx(), order, inputs, outputs);
    auto match = candidate.Match(t, rejection);
    if (!match) continue;
    if (std::any_of(match->members.begin(), match->members.end(), [&](LiteRtOp op) {
          return reserved.count(op) || is_claimed(op);
        })) {
      if (rejection) *rejection = "another lowering claimed a member";
      continue;
    }
    reserved.insert(match->members.begin(), match->members.end());
    result.push_back(std::move(*match));
  }
  if (!result.empty() && rejection) rejection->clear();
  return result;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_MATCH_H_
