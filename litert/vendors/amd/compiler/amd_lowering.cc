#include "litert/vendors/amd/compiler/amd_lowering.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "litert/vendors/amd/amd_common.h"
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/litert_op_code.h"

namespace amd {
namespace {

using mgx::CHandle;
using mgx::Handle;
using mgx::Owned;
using mgx::kSuccess;

// Values the option getters return (cc/internal/litert_tfl_types.h).
constexpr uint32_t kActNone = 0, kActRelu = 1, kActReluN1To1 = 2, kActRelu6 = 3, kActTanh = 4;
constexpr uint32_t kPaddingSame = 0, kPaddingValid = 1;

using Dims = std::vector<int64_t>;

constexpr size_t kAllFloat = ~size_t{0};  // LoadTensors: every input is floating point

// Constants at least this large go to the WeightSink; smaller ones stay literals so that MIGraphX
// can still fold them.
constexpr size_t kSharedWeightBytes = 16 * 1024;

// Reads an op option through a getter that an older host may not provide.
#define AMD_OPTION(ctx, getter, op, out) \
  (LITERT_ABI_HAS_API(ctx, 1, getter) && (ctx)->getter(op, out) == kLiteRtStatusOk)

enum class Kind {
  kUnary, kBinary, kFullyConnected, kConv, kPool, kSoftmax, kReshape, kConcat, kReduce, kTranspose,
  kPad, kBatchMatmul, kSlice, kBroadcastTo, kDynUpdateSlice,
  kCast, kCompare, kLogicalAnd, kSelect, kReduceAll, kGatherNd, kEmbeddingLookup, kPack
};

// Everything the lowering needs about one op, validated once so that the partitioner and the
// lowerer cannot disagree about what is supported.
struct Plan {
  Kind kind = Kind::kUnary;
  const char* mgx_op = nullptr;  // kUnary (nullptr: activation only) and kBinary
  uint32_t activation = kActNone;
  std::vector<LiteRtTensor> inputs;
  LiteRtTensor output = nullptr;
  LiteRtElementType type = kLiteRtElementTypeFloat32;
  LiteRtElementType in_type = kLiteRtElementTypeFloat32;  // type of the data inputs (kCast, kCompare)
  Dims out;
  std::vector<Dims> in;  // dims of the data inputs; a rank-0 tensor is reported as [1]
  // Window ops work on NHWC tensors. pad is {top, left, bottom, right}.
  bool depthwise = false, average = false, has_bias = false, keep_dims = false;
  int64_t groups = 1;
  int64_t stride[2] = {1, 1}, dilation[2] = {1, 1}, window[2] = {1, 1}, pad[4] = {0, 0, 0, 0};
  int64_t axis = 0;
  Dims axes;  // reduce axes, transpose permutation, or pad amounts {begin..., end...}
  bool adj_x = false, adj_y = false;
  bool negate = false, or_equal = false;  // kCompare: not-equal, and less/greater-or-equal
  Dims starts;  // kSlice: begin offset per axis
};

size_t Elements(const Dims& d) {
  size_t n = 1;
  for (int64_t v : d) n *= static_cast<size_t>(v);
  return n;
}

std::string List(const Dims& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

// Element types a tensor may have, as a mask.
constexpr unsigned kTypeFloat = 1, kTypeInt32 = 2, kTypeInt64 = 4, kTypeBool = 8;
constexpr unsigned kTypeAny = kTypeFloat | kTypeInt32 | kTypeInt64 | kTypeBool;

bool TypeAllowed(LiteRtElementType type, unsigned mask) {
  switch (type) {
    case kLiteRtElementTypeFloat32:
    case kLiteRtElementTypeFloat16: return mask & kTypeFloat;
    case kLiteRtElementTypeInt32: return mask & kTypeInt32;
    case kLiteRtElementTypeInt64: return mask & kTypeInt64;
    case kLiteRtElementTypeBool: return mask & kTypeBool;
    default: return false;
  }
}

// A static tensor whose element type is in `mask`. A rank-0 tensor is reported as shape [1] when
// `scalar_ok`, which is how MIGraphX represents a scalar.
bool TypedTensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, bool scalar_ok,
                 unsigned mask, LiteRtRankedTensorType* type) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  size_t n = 0;
  if (ctx->get_tensor_type_id(tensor, &id) != kLiteRtStatusOk || id != kLiteRtRankedTensorType ||
      ctx->get_ranked_tensor_type(tensor, type) != kLiteRtStatusOk ||
      !TypeAllowed(type->element_type, mask) || type->layout.has_strides) {
    return false;
  }
  if (type->layout.rank == 0 && scalar_ok) {
    type->layout.rank = 1;
    type->layout.dimensions[0] = 1;
  }
  return type->layout.rank >= 1 && NumElements(*type, &n) && n > 0;
}

// A static int32 tensor: an index vector, or a program parameter that carries one.
bool Int32Tensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, LiteRtRankedTensorType* type) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  size_t n = 0;
  return ctx->get_tensor_type_id(tensor, &id) == kLiteRtStatusOk && id == kLiteRtRankedTensorType &&
         ctx->get_ranked_tensor_type(tensor, type) == kLiteRtStatusOk &&
         type->element_type == kLiteRtElementTypeInt32 && !type->layout.has_strides &&
         type->layout.rank >= 1 && NumElements(*type, &n) && n > 0;
}

// What a program parameter or a constant operand may be: fp32/fp16, int32, int64 or bool.
bool ValueTensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, LiteRtRankedTensorType* type) {
  return TypedTensor(ctx, tensor, true, kTypeAny, type);
}

Dims DimsOf(const LiteRtRankedTensorType& t) {
  return Dims(t.layout.dimensions, t.layout.dimensions + t.layout.rank);
}

// Checks the op's arity and loads its single output, whose type must be in `out_mask`.
bool LoadOutput(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t min_in, size_t max_in,
                bool scalar_ok, unsigned out_mask, Plan* p) {
  LiteRtParamIndex n_in = 0, n_out = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk ||
      ctx->get_num_op_outputs(op, &n_out) != kLiteRtStatusOk || n_out != 1 || n_in < min_in ||
      n_in > max_in) {
    return false;
  }
  LiteRtRankedTensorType out_type;
  if (ctx->get_op_output(op, 0, &p->output) != kLiteRtStatusOk ||
      !TypedTensor(ctx, p->output, scalar_ok, out_mask, &out_type)) {
    return false;
  }
  p->type = out_type.element_type;
  p->out = DimsOf(out_type);
  return true;
}

// Appends input `i` as a data input: its tensor goes to `inputs` and its dims to `in`. Data inputs
// must be added first and in order, since the lowering resolves the first in.size() inputs.
bool AddDataInput(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t i, bool scalar_ok,
                  unsigned mask, Plan* p, LiteRtElementType* type = nullptr) {
  LiteRtTensor t = nullptr;
  LiteRtRankedTensorType t_type;
  if (p->inputs.size() != i || p->in.size() != i ||
      ctx->get_op_input(op, i, &t) != kLiteRtStatusOk ||
      !TypedTensor(ctx, t, scalar_ok, mask, &t_type)) {
    return false;
  }
  p->inputs.push_back(t);
  p->in.push_back(DimsOf(t_type));
  if (type) *type = t_type.element_type;
  return true;
}

// Appends the remaining inputs (constants that are read while planning, shape tensors, ...).
bool AddOtherInputs(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
  for (size_t i = p->inputs.size(); i < n_in; ++i) {
    LiteRtTensor t = nullptr;
    if (ctx->get_op_input(op, i, &t) != kLiteRtStatusOk) return false;
    p->inputs.push_back(t);
  }
  return true;
}

// Loads the output and the first `n_data` inputs, which must all share the output's type, in
// `mask`.
bool LoadTensors(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t min_in, size_t max_in,
                 size_t n_data, bool scalar_ok, Plan* p, unsigned mask = kTypeFloat) {
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
  if (n_data == kAllFloat) n_data = n_in;
  if (n_data > n_in || !LoadOutput(ctx, op, min_in, max_in, scalar_ok, mask, p)) return false;
  for (size_t i = 0; i < n_data; ++i) {
    LiteRtElementType type;
    if (!AddDataInput(ctx, op, i, scalar_ok, mask, p, &type) || type != p->type) return false;
  }
  p->in_type = p->type;
  return AddOtherInputs(ctx, op, p);
}

// True if `in` broadcasts to `out` with numpy rules.
bool Broadcastable(const Dims& in, const Dims& out) {
  if (in.size() > out.size()) return false;
  for (size_t i = 0; i < in.size(); ++i) {
    const int64_t a = in[in.size() - 1 - i], b = out[out.size() - 1 - i];
    if (a != b && a != 1) return false;
  }
  return true;
}

bool FusedActivation(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
                     uint32_t* act) {
  *act = ~0u;
  bool ok = false;
  switch (code) {
    case kLiteRtOpCodeTflAdd: ok = AMD_OPTION(ctx, get_add_fused_activation_option, op, act); break;
    case kLiteRtOpCodeTflSub: ok = AMD_OPTION(ctx, get_sub_fused_activation_option, op, act); break;
    case kLiteRtOpCodeTflMul: ok = AMD_OPTION(ctx, get_mul_fused_activation_option, op, act); break;
    case kLiteRtOpCodeTflDiv: ok = AMD_OPTION(ctx, get_div_fused_activation_option, op, act); break;
    case kLiteRtOpCodeTflConv2d:
      ok = AMD_OPTION(ctx, get_conv_2d_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflDepthwiseConv2d:
      ok = AMD_OPTION(ctx, get_depthwise_conv_2d_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflFullyConnected:
      ok = AMD_OPTION(ctx, get_fully_connected_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflAveragePool2d:
      ok = AMD_OPTION(ctx, get_average_pool_2d_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflMaxPool2d:
      ok = AMD_OPTION(ctx, get_max_pool_2d_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflConcatenation:
      ok = AMD_OPTION(ctx, get_concatenation_fused_activation_option, op, act);
      break;
    default: return false;
  }
  return ok && (*act == kActNone || *act == kActRelu || *act == kActReluN1To1 ||
                *act == kActRelu6 || *act == kActTanh);
}

// Output size and explicit padding of one spatial axis, with TFLite SAME and VALID semantics.
bool ComputeWindow(uint32_t padding, int64_t in, int64_t kernel, int64_t stride, int64_t dilation,
                   int64_t expected_out, int64_t* begin, int64_t* end) {
  if (in < 1 || kernel < 1 || stride < 1 || dilation < 1) return false;
  const int64_t span = (kernel - 1) * dilation + 1;
  int64_t out = 0, total = 0;
  if (padding == kPaddingSame) {
    out = (in + stride - 1) / stride;
    total = std::max<int64_t>((out - 1) * stride + span - in, 0);
  } else if (padding == kPaddingValid) {
    if (in < span) return false;
    out = (in - span) / stride + 1;
  } else {
    return false;
  }
  if (out != expected_out) return false;
  *begin = total / 2;
  *end = total - *begin;
  return true;
}

// Reads a small constant int32 or int64 tensor, e.g. the axes of a mean or the paddings of a pad.
bool ReadInts(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, Dims* values) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  LiteRtRankedTensorType t;
  LiteRtWeights weights = nullptr;
  const void* data = nullptr;
  size_t size = 0, n = 0;
  if (ctx->get_tensor_type_id(tensor, &id) != kLiteRtStatusOk || id != kLiteRtRankedTensorType ||
      ctx->get_ranked_tensor_type(tensor, &t) != kLiteRtStatusOk || t.layout.rank < 1 ||
      t.layout.rank > 2 || t.layout.has_strides || !NumElements(t, &n) || n < 1 || n > 16 ||
      (t.element_type != kLiteRtElementTypeInt32 && t.element_type != kLiteRtElementTypeInt64) ||
      ctx->get_tensor_weights(tensor, &weights) != kLiteRtStatusOk ||
      ctx->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk || !data) {
    return false;
  }
  const size_t elem = ElementByteSize(t.element_type);
  if (size != n * elem) return false;
  for (size_t i = 0; i < n; ++i) {
    if (elem == 4) {
      int32_t v;
      std::memcpy(&v, static_cast<const char*>(data) + i * 4, 4);
      values->push_back(v);
    } else {
      int64_t v;
      std::memcpy(&v, static_cast<const char*>(data) + i * 8, 8);
      values->push_back(v);
    }
  }
  return true;
}

bool PlanUnary(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kUnary;
  switch (code) {
    case kLiteRtOpCodeTflRelu: p->mgx_op = "relu"; break;
    case kLiteRtOpCodeTflLogistic: p->mgx_op = "sigmoid"; break;
    case kLiteRtOpCodeTflTanh: p->mgx_op = "tanh"; break;
    case kLiteRtOpCodeTflExp: p->mgx_op = "exp"; break;
    case kLiteRtOpCodeTflLog: p->mgx_op = "log"; break;
    case kLiteRtOpCodeTflSqrt: p->mgx_op = "sqrt"; break;
    case kLiteRtOpCodeTflRsqrt: p->mgx_op = "rsqrt"; break;
    case kLiteRtOpCodeTflNeg: p->mgx_op = "neg"; break;
    case kLiteRtOpCodeTflAbs: p->mgx_op = "abs"; break;
    case kLiteRtOpCodeTflSin: p->mgx_op = "sin"; break;
    case kLiteRtOpCodeTflCos: p->mgx_op = "cos"; break;
    case kLiteRtOpCodeTflRelu6: p->activation = kActRelu6; break;
    case kLiteRtOpCodeTflReluN1To1: p->activation = kActReluN1To1; break;
    default: return false;
  }
  return LoadTensors(ctx, op, 1, 1, 1, false, p) && p->in[0] == p->out;
}

bool PlanBinary(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kBinary;
  bool has_activation = true;
  switch (code) {
    case kLiteRtOpCodeTflAdd: p->mgx_op = "add"; break;
    case kLiteRtOpCodeTflSub: p->mgx_op = "sub"; break;
    case kLiteRtOpCodeTflMul: p->mgx_op = "mul"; break;
    case kLiteRtOpCodeTflMaximum: p->mgx_op = "max"; has_activation = false; break;
    case kLiteRtOpCodeTflMinimum: p->mgx_op = "min"; has_activation = false; break;
    default: p->mgx_op = "div"; break;
  }
  // int32 is supported for the operators that have the same result in integers (TFLite's integer
  // div truncates, so it is left out), without a fused activation. This is index arithmetic.
  LiteRtTensor y = nullptr;
  LiteRtRankedTensorType y_type;
  if (ctx->get_op_output(op, 0, &y) != kLiteRtStatusOk ||
      ctx->get_ranked_tensor_type(y, &y_type) != kLiteRtStatusOk) {
    return false;
  }
  const bool integer = y_type.element_type == kLiteRtElementTypeInt32;
  if (integer && code == kLiteRtOpCodeTflDiv) return false;
  return LoadTensors(ctx, op, 2, 2, 2, true, p, integer ? kTypeInt32 : kTypeFloat) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out) &&
         (!has_activation || FusedActivation(ctx, op, code, &p->activation)) &&
         (!integer || p->activation == kActNone);
}

bool PlanFullyConnected(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kFullyConnected;
  uint32_t format = ~0u;
  bool keep = false;
  if (!LoadTensors(ctx, op, 2, 3, kAllFloat, false, p) ||
      !FusedActivation(ctx, op, kLiteRtOpCodeTflFullyConnected, &p->activation) ||
      !AMD_OPTION(ctx, get_fully_connected_weights_format_option, op, &format) || format != 0 ||
      !AMD_OPTION(ctx, get_fully_connected_keep_num_dims_option, op, &keep)) {
    return false;
  }
  const Dims &x = p->in[0], &w = p->in[1];
  if (x.size() < 2 || w.size() != 2 || w[1] != x.back()) return false;
  const int64_t n = w[0];
  const int64_t m = static_cast<int64_t>(Elements(x)) / x.back();
  Dims expected = {m, n};
  if (keep) {
    expected = x;
    expected.back() = n;
  }
  p->has_bias = p->inputs.size() == 3;
  if (p->has_bias && p->in[2] != Dims{n}) return false;
  p->keep_dims = keep;
  return p->out == expected;
}

bool PlanConv(const LiteRtCompilerContext* ctx, LiteRtOp op, bool depthwise, Plan* p) {
  p->kind = Kind::kConv;
  p->depthwise = depthwise;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0, dw = 0, dh = 0, multiplier = 1;
  const LiteRtOpCode code = depthwise ? kLiteRtOpCodeTflDepthwiseConv2d : kLiteRtOpCodeTflConv2d;
  const bool options =
      depthwise ? (AMD_OPTION(ctx, get_depthwise_conv_2d_padding_option, op, &padding) &&
                   AMD_OPTION(ctx, get_depthwise_conv_2d_stride_w_option, op, &sw) &&
                   AMD_OPTION(ctx, get_depthwise_conv_2d_stride_h_option, op, &sh) &&
                   AMD_OPTION(ctx, get_depthwise_conv_2d_dilation_w_option, op, &dw) &&
                   AMD_OPTION(ctx, get_depthwise_conv_2d_dilation_h_option, op, &dh) &&
                   AMD_OPTION(ctx, get_depthwise_conv_2d_depth_multiplier_option, op, &multiplier))
                : (AMD_OPTION(ctx, get_conv_2d_padding_option, op, &padding) &&
                   AMD_OPTION(ctx, get_conv_2d_stride_w_option, op, &sw) &&
                   AMD_OPTION(ctx, get_conv_2d_stride_h_option, op, &sh) &&
                   AMD_OPTION(ctx, get_conv_2d_dilation_w_option, op, &dw) &&
                   AMD_OPTION(ctx, get_conv_2d_dilation_h_option, op, &dh));
  if (!options || !LoadTensors(ctx, op, 2, 3, kAllFloat, false, p) ||
      !FusedActivation(ctx, op, code, &p->activation)) {
    return false;
  }
  const Dims &x = p->in[0], &w = p->in[1];
  if (x.size() != 4 || w.size() != 4 || p->out.size() != 4 || p->out[0] != x[0]) return false;
  if (depthwise) {
    // TFLite stores the filter as [1, H, W, C * multiplier].
    if (multiplier < 1 || w[0] != 1 || w[3] != x[3] * multiplier) return false;
    p->groups = x[3];
  } else {
    // Filter [O, H, W, I]; I < C means a grouped convolution.
    if (w[3] < 1 || x[3] % w[3] != 0) return false;
    p->groups = x[3] / w[3];
    if (w[0] % p->groups != 0) return false;
  }
  if (p->out[3] != w[depthwise ? 3 : 0]) return false;
  p->has_bias = p->inputs.size() == 3;
  if (p->has_bias && p->in[2] != Dims{p->out[3]}) return false;
  p->stride[0] = sh, p->stride[1] = sw, p->dilation[0] = dh, p->dilation[1] = dw;
  return ComputeWindow(padding, x[1], w[1], sh, dh, p->out[1], &p->pad[0], &p->pad[2]) &&
         ComputeWindow(padding, x[2], w[2], sw, dw, p->out[2], &p->pad[1], &p->pad[3]);
}

bool PlanPool(const LiteRtCompilerContext* ctx, LiteRtOp op, bool average, Plan* p) {
  p->kind = Kind::kPool;
  p->average = average;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0, fw = 0, fh = 0;
  const bool options =
      average ? (AMD_OPTION(ctx, get_average_pool_2d_padding_option, op, &padding) &&
                 AMD_OPTION(ctx, get_average_pool_2d_stride_w_option, op, &sw) &&
                 AMD_OPTION(ctx, get_average_pool_2d_stride_h_option, op, &sh) &&
                 AMD_OPTION(ctx, get_average_pool_2d_filter_width_option, op, &fw) &&
                 AMD_OPTION(ctx, get_average_pool_2d_filter_height_option, op, &fh))
              : (AMD_OPTION(ctx, get_max_pool_2d_padding_option, op, &padding) &&
                 AMD_OPTION(ctx, get_max_pool_2d_stride_w_option, op, &sw) &&
                 AMD_OPTION(ctx, get_max_pool_2d_stride_h_option, op, &sh) &&
                 AMD_OPTION(ctx, get_max_pool_2d_filter_width_option, op, &fw) &&
                 AMD_OPTION(ctx, get_max_pool_2d_filter_height_option, op, &fh));
  const LiteRtOpCode code = average ? kLiteRtOpCodeTflAveragePool2d : kLiteRtOpCodeTflMaxPool2d;
  if (!options || !LoadTensors(ctx, op, 1, 1, 1, false, p) ||
      !FusedActivation(ctx, op, code, &p->activation)) {
    return false;
  }
  const Dims& x = p->in[0];
  if (x.size() != 4 || p->out.size() != 4 || p->out[0] != x[0] || p->out[3] != x[3]) return false;
  p->stride[0] = sh, p->stride[1] = sw, p->window[0] = fh, p->window[1] = fw;
  return ComputeWindow(padding, x[1], fh, sh, 1, p->out[1], &p->pad[0], &p->pad[2]) &&
         ComputeWindow(padding, x[2], fw, sw, 1, p->out[2], &p->pad[1], &p->pad[3]);
}

bool PlanSoftmax(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kSoftmax;
  float beta = 0.f;
  if (!LoadTensors(ctx, op, 1, 1, 1, false, p) || p->in[0] != p->out ||
      !AMD_OPTION(ctx, get_softmax_beta_option, op, &beta) || beta != 1.0f) {
    return false;
  }
  p->axis = static_cast<int64_t>(p->out.size()) - 1;  // TFLite normalizes the last axis
  return true;
}

bool PlanReshape(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kReshape;
  // Any element type: this is how index and mask tensors are reshaped. Scalars are allowed.
  return LoadTensors(ctx, op, 1, 2, 1, true, p, kTypeAny) && Elements(p->in[0]) == Elements(p->out);
}

bool PlanConcat(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kConcat;
  int32_t axis = 0;
  if (!LoadTensors(ctx, op, 1, 32, kAllFloat, false, p) ||
      !FusedActivation(ctx, op, kLiteRtOpCodeTflConcatenation, &p->activation) ||
      !AMD_OPTION(ctx, get_concatenation_axis_option, op, &axis)) {
    return false;
  }
  const int64_t rank = static_cast<int64_t>(p->out.size());
  p->axis = axis < 0 ? axis + rank : axis;
  if (p->axis < 0 || p->axis >= rank) return false;
  int64_t total = 0;
  for (const Dims& d : p->in) {
    if (d.size() != p->out.size()) return false;
    for (int64_t i = 0; i < rank; ++i) {
      if (i != p->axis && d[i] != p->out[i]) return false;
    }
    total += d[p->axis];
  }
  return total == p->out[p->axis];
}

bool PlanReduce(const LiteRtCompilerContext* ctx, LiteRtOp op, bool sum, Plan* p) {
  p->kind = Kind::kReduce;
  p->mgx_op = sum ? "reduce_sum" : "reduce_mean";
  bool keep = false;
  Dims axes;
  const bool keep_option = sum ? AMD_OPTION(ctx, get_sum_keep_dims_option, op, &keep)
                               : AMD_OPTION(ctx, get_mean_keep_dims_option, op, &keep);
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p) || !ReadInts(ctx, p->inputs[1], &axes) ||
      !keep_option) {
    return false;
  }
  const int64_t rank = static_cast<int64_t>(p->in[0].size());
  Dims expected;
  for (int64_t& a : axes) {
    if (a < -rank || a >= rank) return false;
    if (a < 0) a += rank;
  }
  std::sort(axes.begin(), axes.end());
  if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) return false;
  for (int64_t i = 0; i < rank; ++i) {
    if (!std::binary_search(axes.begin(), axes.end(), i)) {
      expected.push_back(p->in[0][i]);
    } else if (keep) {
      expected.push_back(1);
    }
  }
  p->axes = axes;
  p->keep_dims = keep;
  return !expected.empty() && p->out == expected;
}

bool PlanTranspose(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTranspose;
  Dims perm;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p) || !ReadInts(ctx, p->inputs[1], &perm)) return false;
  const size_t rank = p->in[0].size();
  if (rank < 2 || perm.size() != rank || p->out.size() != rank) return false;
  std::vector<bool> seen(rank, false);
  for (size_t i = 0; i < rank; ++i) {
    if (perm[i] < 0 || perm[i] >= static_cast<int64_t>(rank) || seen[perm[i]]) return false;
    seen[perm[i]] = true;
    if (p->out[i] != p->in[0][perm[i]]) return false;
  }
  p->axes = perm;
  return true;
}

// The paddings tensor is [rank, 2] of (begin, end) per axis; MIGraphX wants {begins..., ends...}.
bool PlanPad(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kPad;
  Dims pads;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p) || !ReadInts(ctx, p->inputs[1], &pads)) return false;
  const size_t rank = p->in[0].size();
  if (pads.size() != 2 * rank || p->out.size() != rank) return false;
  p->axes.assign(2 * rank, 0);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t begin = pads[2 * i], end = pads[2 * i + 1];
    if (begin < 0 || end < 0 || p->out[i] != p->in[0][i] + begin + end) return false;
    p->axes[i] = begin;
    p->axes[rank + i] = end;
  }
  return true;
}

// MIGraphX's dot has no batch broadcasting, so both operands need the same leading dims.
bool PlanBatchMatmul(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBatchMatmul;
  if (!LoadTensors(ctx, op, 2, 2, kAllFloat, false, p) ||
      !AMD_OPTION(ctx, get_batch_matmul_adj_x_option, op, &p->adj_x) ||
      !AMD_OPTION(ctx, get_batch_matmul_adj_y_option, op, &p->adj_y)) {
    return false;
  }
  const Dims &x = p->in[0], &y = p->in[1];
  const size_t rank = x.size();
  if (rank < 2 || y.size() != rank || p->out.size() != rank) return false;
  for (size_t i = 0; i + 2 < rank; ++i) {
    if (x[i] != y[i] || p->out[i] != x[i]) return false;
  }
  const int64_t m = p->adj_x ? x[rank - 1] : x[rank - 2], k = p->adj_x ? x[rank - 2] : x[rank - 1];
  const int64_t k2 = p->adj_y ? y[rank - 1] : y[rank - 2], n = p->adj_y ? y[rank - 2] : y[rank - 1];
  return k == k2 && p->out[rank - 2] == m && p->out[rank - 1] == n;
}

// begin/size are constants; a size of -1 keeps the rest of the axis.
bool PlanSlice(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kSlice;
  Dims begin, size;
  if (!LoadTensors(ctx, op, 3, 3, 1, false, p, kTypeAny) || !ReadInts(ctx, p->inputs[1], &begin) ||
      !ReadInts(ctx, p->inputs[2], &size)) {
    return false;
  }
  const Dims& x = p->in[0];
  const size_t rank = x.size();
  if (begin.size() != rank || size.size() != rank || p->out.size() != rank) return false;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t len = size[i] < 0 ? x[i] - begin[i] : size[i];
    if (begin[i] < 0 || len < 1 || begin[i] + len > x[i] || len != p->out[i]) return false;
  }
  p->starts = begin;
  return true;
}

bool PlanBroadcastTo(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBroadcastTo;
  Dims shape;
  return LoadTensors(ctx, op, 2, 2, 1, false, p) && ReadInts(ctx, p->inputs[1], &shape) &&
         shape == p->out && Broadcastable(p->in[0], p->out);
}

// The start vector may be a runtime tensor. Only one axis may be partially updated (the KV-cache
// pattern), so the offsets of the other axes are always 0 and only start[axis] is read.
bool PlanDynamicUpdateSlice(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kDynUpdateSlice;
  if (!LoadTensors(ctx, op, 3, 3, 2, false, p)) return false;
  const Dims &x = p->in[0], &u = p->in[1];
  const size_t rank = x.size();
  LiteRtRankedTensorType start;
  if (u.size() != rank || p->out != x || !Int32Tensor(ctx, p->inputs[2], &start) ||
      DimsOf(start) != Dims{static_cast<int64_t>(rank)}) {
    return false;
  }
  p->axis = -1;  // -1: the update replaces the whole operand
  for (size_t i = 0; i < rank; ++i) {
    if (u[i] > x[i]) return false;
    if (u[i] == x[i]) continue;
    if (p->axis >= 0) return false;
    p->axis = static_cast<int64_t>(i);
  }
  return true;
}

// CAST between fp32, fp16, int32, int64 and bool.
bool PlanCast(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kCast;
  return LoadOutput(ctx, op, 1, 1, true, kTypeAny, p) &&
         AddDataInput(ctx, op, 0, true, kTypeAny, p, &p->in_type) && p->in_type != p->type &&
         p->in[0] == p->out;
}

// LESS, GREATER, EQUAL, NOT_EQUAL, LESS_EQUAL and GREATER_EQUAL over fp, int32 and int64, with
// numpy broadcasting. The result is bool.
bool PlanCompare(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kCompare;
  switch (code) {
    case kLiteRtOpCodeTflLess: p->mgx_op = "less"; break;
    case kLiteRtOpCodeTflGreater: p->mgx_op = "greater"; break;
    case kLiteRtOpCodeTflEqual: p->mgx_op = "equal"; break;
    case kLiteRtOpCodeTflNotEqual: p->mgx_op = "equal"; p->negate = true; break;
    case kLiteRtOpCodeTflLessEqual: p->mgx_op = "less"; p->or_equal = true; break;
    default: p->mgx_op = "greater"; p->or_equal = true; break;  // kLiteRtOpCodeTflGreaterEqual
  }
  constexpr unsigned kNumeric = kTypeFloat | kTypeInt32 | kTypeInt64;
  LiteRtElementType b = kLiteRtElementTypeFloat32;
  if (!LoadOutput(ctx, op, 2, 2, true, kTypeBool, p) ||
      !AddDataInput(ctx, op, 0, true, kNumeric, p, &p->in_type) ||
      !AddDataInput(ctx, op, 1, true, kNumeric, p, &b) || b != p->in_type) {
    return false;
  }
  return Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

bool PlanLogicalAnd(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLogicalAnd;
  return LoadTensors(ctx, op, 2, 2, 2, true, p, kTypeBool) && Broadcastable(p->in[0], p->out) &&
         Broadcastable(p->in[1], p->out);
}

// SELECT and SELECT_V2: bool condition, fp or int32 values. TFLite's SELECT with a vector
// condition picks whole rows, so it must have the output's shape; SELECT_V2 broadcasts.
bool PlanSelect(const LiteRtCompilerContext* ctx, LiteRtOp op, bool v2, Plan* p) {
  p->kind = Kind::kSelect;
  constexpr unsigned kValues = kTypeFloat | kTypeInt32;
  LiteRtElementType x = kLiteRtElementTypeFloat32, y = kLiteRtElementTypeFloat32;
  if (!LoadOutput(ctx, op, 3, 3, true, kValues, p) ||
      !AddDataInput(ctx, op, 0, true, kTypeBool, p) ||
      !AddDataInput(ctx, op, 1, true, kValues, p, &x) ||
      !AddDataInput(ctx, op, 2, true, kValues, p, &y) || x != p->type || y != p->type) {
    return false;
  }
  for (const Dims& d : p->in) {
    if (v2 ? !Broadcastable(d, p->out) : d != p->out) return false;
  }
  return true;
}

// REDUCE_ALL of a bool tensor over constant axes.
bool PlanReduceAll(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kReduceAll;
  bool keep = false;
  Dims axes;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeBool) ||
      !AMD_OPTION(ctx, get_reduce_all_keep_dims_option, op, &keep) ||
      !ReadInts(ctx, p->inputs[1], &axes)) {
    return false;
  }
  const int64_t rank = static_cast<int64_t>(p->in[0].size());
  for (int64_t& a : axes) {
    if (a < -rank || a >= rank) return false;
    if (a < 0) a += rank;
  }
  std::sort(axes.begin(), axes.end());
  if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) return false;
  Dims expected;
  for (int64_t i = 0; i < rank; ++i) {
    if (!std::binary_search(axes.begin(), axes.end(), i)) {
      expected.push_back(p->in[0][i]);
    } else if (keep) {
      expected.push_back(1);
    }
  }
  p->axes = axes;
  p->keep_dims = keep;
  return !expected.empty() && p->out == expected;
}

// GATHER_ND: the last dimension of the (int32 or int64) indices indexes the first dims of params.
bool PlanGatherNd(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kGatherNd;
  constexpr unsigned kMovable = kTypeFloat | kTypeInt32;
  if (!LoadOutput(ctx, op, 2, 2, false, kMovable, p) ||
      !AddDataInput(ctx, op, 0, false, kMovable, p, &p->in_type) || p->in_type != p->type ||
      !AddDataInput(ctx, op, 1, false, kTypeInt32 | kTypeInt64, p)) {
    return false;
  }
  const Dims &params = p->in[0], &indices = p->in[1];
  const size_t last = static_cast<size_t>(indices.back());
  if (last < 1 || last > params.size()) return false;
  Dims expected(indices.begin(), indices.end() - 1);
  expected.insert(expected.end(), params.begin() + last, params.end());
  return expected == p->out;
}

// EMBEDDING_LOOKUP: rows of the table (input 1) selected by the int32 ids (input 0).
bool PlanEmbeddingLookup(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kEmbeddingLookup;
  if (!LoadOutput(ctx, op, 2, 2, false, kTypeFloat, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeInt32, p) ||
      !AddDataInput(ctx, op, 1, false, kTypeFloat, p, &p->in_type) || p->in_type != p->type) {
    return false;
  }
  const Dims &ids = p->in[0], &table = p->in[1];
  if (table.size() < 2) return false;
  Dims expected = ids;
  expected.insert(expected.end(), table.begin() + 1, table.end());
  return expected == p->out;
}

// PACK: each input gets a new axis of size 1 and the results are concatenated. Rank-0 inputs (the
// scalars of a shape vector) are supported.
bool PlanPack(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kPack;
  int32_t axis = 0, values_count = 0;
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk || n_in < 1 || n_in > 32 ||
      !AMD_OPTION(ctx, get_pack_axis_option, op, &axis) ||
      !AMD_OPTION(ctx, get_pack_values_count_option, op, &values_count) ||
      values_count != static_cast<int32_t>(n_in) ||
      !LoadOutput(ctx, op, 1, 32, false, kTypeFloat | kTypeInt32 | kTypeInt64, p)) {
    return false;
  }
  const int64_t rank = static_cast<int64_t>(p->out.size());
  p->axis = axis < 0 ? axis + rank : axis;
  if (p->axis < 0 || p->axis >= rank || p->out[p->axis] != static_cast<int64_t>(n_in)) return false;
  Dims expected = p->out;
  expected.erase(expected.begin() + p->axis);
  for (size_t i = 0; i < n_in; ++i) {
    LiteRtElementType type;
    if (!AddDataInput(ctx, op, i, true, kTypeFloat | kTypeInt32 | kTypeInt64, p, &type) ||
        type != p->type) {
      return false;
    }
    // A scalar is [1] here, which is also the shape of a one-element part of a vector output.
    if (!(expected.empty() ? p->in[i] == Dims{1} : p->in[i] == expected)) return false;
  }
  p->axes = expected;  // the part's dims: empty for scalars
  return true;
}

bool MakePlan(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  LiteRtOpCode code = kLiteRtOpCodeTflCustom;
  if (ctx->get_op_code(op, &code) != kLiteRtStatusOk) return false;
  switch (code) {
    case kLiteRtOpCodeTflRelu:
    case kLiteRtOpCodeTflLogistic:
    case kLiteRtOpCodeTflTanh:
    case kLiteRtOpCodeTflRelu6:
    case kLiteRtOpCodeTflReluN1To1:
    case kLiteRtOpCodeTflExp:
    case kLiteRtOpCodeTflLog:
    case kLiteRtOpCodeTflSqrt:
    case kLiteRtOpCodeTflRsqrt:
    case kLiteRtOpCodeTflNeg:
    case kLiteRtOpCodeTflAbs:
    case kLiteRtOpCodeTflSin:
    case kLiteRtOpCodeTflCos: return PlanUnary(ctx, op, code, p);
    case kLiteRtOpCodeTflAdd:
    case kLiteRtOpCodeTflSub:
    case kLiteRtOpCodeTflMul:
    case kLiteRtOpCodeTflDiv:
    case kLiteRtOpCodeTflMaximum:
    case kLiteRtOpCodeTflMinimum: return PlanBinary(ctx, op, code, p);
    case kLiteRtOpCodeTflFullyConnected: return PlanFullyConnected(ctx, op, p);
    case kLiteRtOpCodeTflConv2d: return PlanConv(ctx, op, false, p);
    case kLiteRtOpCodeTflDepthwiseConv2d: return PlanConv(ctx, op, true, p);
    case kLiteRtOpCodeTflAveragePool2d: return PlanPool(ctx, op, true, p);
    case kLiteRtOpCodeTflMaxPool2d: return PlanPool(ctx, op, false, p);
    case kLiteRtOpCodeTflSoftmax: return PlanSoftmax(ctx, op, p);
    case kLiteRtOpCodeTflReshape:
    case kLiteRtOpCodeTflSqueeze:
    case kLiteRtOpCodeTflExpandDims: return PlanReshape(ctx, op, p);
    case kLiteRtOpCodeTflConcatenation: return PlanConcat(ctx, op, p);
    case kLiteRtOpCodeTflMean: return PlanReduce(ctx, op, false, p);
    case kLiteRtOpCodeTflSum: return PlanReduce(ctx, op, true, p);
    case kLiteRtOpCodeTflTranspose: return PlanTranspose(ctx, op, p);
    case kLiteRtOpCodeTflPad: return PlanPad(ctx, op, p);
    case kLiteRtOpCodeTflBatchMatmul: return PlanBatchMatmul(ctx, op, p);
    case kLiteRtOpCodeTflSlice: return PlanSlice(ctx, op, p);
    case kLiteRtOpCodeTflBroadcastTo: return PlanBroadcastTo(ctx, op, p);
    case kLiteRtOpCodeTflDynamicUpdateSlice: return PlanDynamicUpdateSlice(ctx, op, p);
    case kLiteRtOpCodeTflCast: return PlanCast(ctx, op, p);
    case kLiteRtOpCodeTflLess:
    case kLiteRtOpCodeTflGreater:
    case kLiteRtOpCodeTflEqual:
    case kLiteRtOpCodeTflNotEqual:
    case kLiteRtOpCodeTflLessEqual:
    case kLiteRtOpCodeTflGreaterEqual: return PlanCompare(ctx, op, code, p);
    case kLiteRtOpCodeTflLogicalAnd: return PlanLogicalAnd(ctx, op, p);
    case kLiteRtOpCodeTflSelect: return PlanSelect(ctx, op, false, p);
    case kLiteRtOpCodeTflSelectV2: return PlanSelect(ctx, op, true, p);
    case kLiteRtOpCodeTflReduceAll: return PlanReduceAll(ctx, op, p);
    case kLiteRtOpCodeTflGatherNd: return PlanGatherNd(ctx, op, p);
    case kLiteRtOpCodeTflEmbeddingLookup: return PlanEmbeddingLookup(ctx, op, p);
    case kLiteRtOpCodeTflPack: return PlanPack(ctx, op, p);
    default: return false;
  }
}

// Float16 bit patterns of the clip bounds used by the fused activations.
uint16_t HalfBits(float v) {
  if (v == 6.f) return 0x4600;
  if (v == -1.f) return 0xBC00;
  if (v == 1.f) return 0x3C00;
  return 0;
}

// Instruction handles are owned here and released with the builder.
class Builder {
 public:
  Builder(const LiteRtCompilerContext* ctx, const mgx::Api& api, Handle module, WeightSink* sink,
          std::vector<uint32_t>* weights)
      : ctx_(ctx), api_(api), module_(module), sink_(sink), weights_(weights) {}

  bool AddParameter(LiteRtTensor tensor, const std::string& name) {
    LiteRtRankedTensorType type;
    Owned shape(api_.shape_destroy);
    if (!ValueTensor(ctx_, tensor, &type) || !MakeShapeFor(type, &shape)) return false;
    Owned ins(api_.instruction_destroy);
    if (api_.module_add_parameter(ins.out(), module_, name.c_str(), shape.get()) != kSuccess) {
      return false;
    }
    values_[tensor] = Remember(std::move(ins));
    return true;
  }

  // Resolves an op input: an earlier result, or a constant emitted as a literal.
  bool Resolve(LiteRtTensor tensor, CHandle* out) {
    if (auto it = values_.find(tensor); it != values_.end()) {
      *out = it->second;
      return true;
    }
    LiteRtWeights weights = nullptr;
    const void* data = nullptr;
    size_t size = 0, expected = 0;
    LiteRtRankedTensorType type;
    Owned shape(api_.shape_destroy);
    if (!ValueTensor(ctx_, tensor, &type) || !PackedByteSize(type, &expected) ||
        ctx_->get_tensor_weights(tensor, &weights) != kLiteRtStatusOk ||
        ctx_->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk || !data ||
        size != expected || !MakeShapeFor(type, &shape)) {
      return false;
    }
    if (sink_ && size >= kSharedWeightBytes) {
      CHandle shared = nullptr;
      if (SharedWeight(type, data, size, &shared)) {
        *out = values_[tensor] = shared;
        return true;
      }
    }
    Owned ins(api_.instruction_destroy);
    if (api_.module_add_literal(ins.out(), module_, shape.get(), static_cast<const char*>(data)) !=
        kSuccess) {
      return false;
    }
    *out = values_[tensor] = Remember(std::move(ins));
    return true;
  }

  bool AddReturn(const std::vector<LiteRtTensor>& outputs) {
    std::vector<CHandle> args;
    for (LiteRtTensor t : outputs) {
      auto it = values_.find(t);
      if (it == values_.end()) return false;
      args.push_back(it->second);
    }
    Owned arg_list(api_.instructions_destroy);
    Owned ret(api_.instruction_destroy);
    return api_.instructions_create(arg_list.out(), args.data(), args.size()) == kSuccess &&
           api_.module_add_return(ret.out(), module_, arg_list.get()) == kSuccess;
  }

  bool Lower(const Plan& p) {
    std::vector<CHandle> in(p.inputs.size(), nullptr);
    for (size_t i = 0; i < p.in.size(); ++i) {
      if (!Resolve(p.inputs[i], &in[i])) return false;
    }
    CHandle y = nullptr;
    switch (p.kind) {
      case Kind::kUnary:
        y = p.mgx_op ? Emit(p.mgx_op, "", {in[0]}) : Activate(in[0], p.activation, p.type, p.out);
        break;
      case Kind::kBinary:
        y = Activate(Emit(p.mgx_op, "", {Broadcast(in[0], p.in[0], p.out),
                                         Broadcast(in[1], p.in[1], p.out)}),
                     p.activation, p.type, p.out);
        break;
      case Kind::kFullyConnected: {
        const int64_t k = p.in[0].back(), n = p.in[1][0];
        const Dims flat = {static_cast<int64_t>(Elements(p.in[0])) / k, n};
        CHandle x = p.in[0].size() == 2 ? in[0] : Reshape(in[0], {flat[0], k});
        y = Emit("dot", "", {x, Emit("transpose", "{permutation: [1, 0]}", {in[1]})});
        if (p.has_bias) y = Emit("add", "", {y, Broadcast(in[2], p.in[2], flat)});
        y = Activate(y, p.activation, p.type, flat);
        if (p.out != flat) y = Reshape(y, p.out);
        break;
      }
      case Kind::kConv: {
        const Dims nchw = {p.out[0], p.out[3], p.out[1], p.out[2]};
        CHandle x = Transpose(in[0], {0, 3, 1, 2});
        CHandle w = Transpose(in[1], p.depthwise ? Dims{3, 0, 1, 2} : Dims{0, 3, 1, 2});
        y = Emit("convolution",
                 "{padding: " + List({p.pad[0], p.pad[1], p.pad[2], p.pad[3]}) +
                     ", stride: " + List({p.stride[0], p.stride[1]}) +
                     ", dilation: " + List({p.dilation[0], p.dilation[1]}) +
                     ", group: " + std::to_string(p.groups) + "}",
                 {x, w});
        if (p.has_bias) {
          y = Emit("add", "", {y, Emit("broadcast", "{axis: 1, out_lens: " + List(nchw) + "}", {in[2]})});
        }
        y = Transpose(Activate(y, p.activation, p.type, nchw), {0, 2, 3, 1});
        break;
      }
      case Kind::kPool: {
        const Dims nchw = {p.out[0], p.out[3], p.out[1], p.out[2]};
        y = Emit("pooling",
                 std::string("{mode: ") + (p.average ? "0" : "1") +  // pooling_mode: average, max
                     ", padding: " + List({p.pad[0], p.pad[1], p.pad[2], p.pad[3]}) +
                     ", stride: " + List({p.stride[0], p.stride[1]}) +
                     ", lengths: " + List({p.window[0], p.window[1]}) + "}",
                 {Transpose(in[0], {0, 3, 1, 2})});
        y = Transpose(Activate(y, p.activation, p.type, nchw), {0, 2, 3, 1});
        break;
      }
      case Kind::kSoftmax: y = Emit("softmax", "{axis: " + std::to_string(p.axis) + "}", {in[0]}); break;
      case Kind::kReshape: y = Reshape(in[0], p.out); break;
      case Kind::kConcat:
        y = Activate(Emit("concat", "{axis: " + std::to_string(p.axis) + "}", in), p.activation,
                     p.type, p.out);
        break;
      case Kind::kReduce:
        y = Emit(p.mgx_op, "{axes: " + List(p.axes) + "}", {in[0]});
        if (y && !p.keep_dims) y = Reshape(y, p.out);
        break;
      case Kind::kTranspose: y = Transpose(in[0], p.axes); break;
      case Kind::kPad: y = Emit("pad", "{pads: " + List(p.axes) + "}", {in[0]}); break;
      case Kind::kBatchMatmul: {
        Dims swap(p.in[0].size());
        for (size_t i = 0; i < swap.size(); ++i) swap[i] = static_cast<int64_t>(i);
        std::swap(swap[swap.size() - 1], swap[swap.size() - 2]);
        y = Emit("dot", "", {p.adj_x ? Transpose(in[0], swap) : in[0],
                             p.adj_y ? Transpose(in[1], swap) : in[1]});
        break;
      }
      case Kind::kSlice: {
        Dims axes, starts, ends;
        for (size_t i = 0; i < p.out.size(); ++i) {
          if (p.out[i] == p.in[0][i]) continue;
          axes.push_back(static_cast<int64_t>(i));
          starts.push_back(p.starts[i]);
          ends.push_back(p.starts[i] + p.out[i]);
        }
        y = axes.empty() ? in[0]
                         : Emit("contiguous", "",
                                {Emit("slice", "{axes: " + List(axes) + ", starts: " + List(starts) +
                                                   ", ends: " + List(ends) + "}", {in[0]})});
        break;
      }
      case Kind::kBroadcastTo: y = Emit("contiguous", "", {Broadcast(in[0], p.in[0], p.out)}); break;
      case Kind::kDynUpdateSlice: y = DynamicUpdateSlice(p, in); break;
      case Kind::kCast:
        if (p.type == kLiteRtElementTypeBool) {
          // TFLite casts to bool as x != 0, but MIGraphX's convert truncates to the low byte
          // (0.5 -> 0, 256 -> 0), so this is not(equal(x, 0)).
          y = AsBool(Emit("not", "", {AsBool(Emit("equal", "", {in[0], Broadcast(Zero(p.in_type), {1}, p.in[0])}))}));
        } else {
          y = Convert(in[0], p.type);
        }
        break;
      case Kind::kCompare: {
        CHandle a = Broadcast(in[0], p.in[0], p.out), b = Broadcast(in[1], p.in[1], p.out);
        y = AsBool(Emit(p.mgx_op, "", {a, b}));
        if (p.or_equal) {
          // MIGraphX has no <= or >=. Building them as not(>) would make NaN compare true, so they
          // are logical_or(<, ==).
          y = AsBool(Emit("logical_or", "", {y, AsBool(Emit("equal", "", {a, b}))}));
        } else if (p.negate) {
          y = AsBool(Emit("not", "", {y}));
        }
        break;
      }
      case Kind::kLogicalAnd:
        y = AsBool(Emit("logical_and", "", {Broadcast(in[0], p.in[0], p.out),
                                            Broadcast(in[1], p.in[1], p.out)}));
        break;
      case Kind::kSelect:
        y = Emit("where", "", {Broadcast(in[0], p.in[0], p.out), Broadcast(in[1], p.in[1], p.out),
                               Broadcast(in[2], p.in[2], p.out)});
        break;
      case Kind::kReduceAll:
        // A bool reduce over a pointwise bool (the Cast-to-bool of an int tensor) makes MIGraphX
        // fuse them into a fused_reduce that fails to compile on the Qwen graph. The input is 0/1,
        // so reduce_min over float gives the same mask, and the convert back to bool is exact.
        y = AsBool(Emit("reduce_min", "{axes: " + List(p.axes) + "}",
                        {Convert(in[0], kLiteRtElementTypeFloat32)}));
        if (y && !p.keep_dims) y = Reshape(y, p.out);
        break;
      case Kind::kGatherNd: y = Emit("gathernd", "{batch_dims: 0}", {in[0], in[1]}); break;
      case Kind::kEmbeddingLookup: y = Emit("gather", "{axis: 0}", {in[1], in[0]}); break;
      case Kind::kPack: {
        std::vector<CHandle> parts;
        for (CHandle x : in) {
          // A scalar is already a [1] in MIGraphX, which is the part's shape.
          parts.push_back(p.axes.empty() ? x : Emit("unsqueeze", "{axes: [" + std::to_string(p.axis) + "]}", {x}));
        }
        y = parts.size() == 1 ? parts[0]
                              : Emit("concat", "{axis: " + std::to_string(p.axis) + "}", parts);
        break;
      }
    }
    if (!y) return false;
    values_[p.output] = y;
    return true;
  }

 private:
  bool MakeShapeFor(const LiteRtRankedTensorType& type, Owned* shape) {
    *shape = Owned(api_.shape_destroy);
    return mgx::MakeShape(api_, type.element_type, type.layout.dimensions,
                          static_cast<int>(type.layout.rank), shape);
  }

  CHandle Remember(Owned ins) {
    CHandle h = ins.get();
    owned_.push_back(std::move(ins));
    return h;
  }

  // One MIGraphX instruction. `attrs` is MIGraphX's relaxed JSON, e.g. "{axis: 1}".
  CHandle Emit(const char* name, const std::string& attrs, const std::vector<CHandle>& args) {
    for (CHandle a : args) {
      if (!a) return nullptr;
    }
    Owned op(api_.operation_destroy);
    Owned arg_list(api_.instructions_destroy);
    Owned ins(api_.instruction_destroy);
    if (api_.operation_create(op.out(), name, attrs.empty() ? nullptr : attrs.c_str()) != kSuccess ||
        api_.instructions_create(arg_list.out(), args.data(), args.size()) != kSuccess ||
        api_.module_add_instruction(ins.out(), module_, op.get(), arg_list.get()) != kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  // Broadcasts a view; element-wise ops accept the stride-0 result directly.
  CHandle Broadcast(CHandle x, const Dims& from, const Dims& to) {
    return from == to ? x : Emit("multibroadcast", "{out_lens: " + List(to) + "}", {x});
  }

  // The result is made dense so that later reshapes and the program outputs are packed.
  CHandle Transpose(CHandle x, const Dims& perm) {
    return Emit("contiguous", "", {Emit("transpose", "{permutation: " + List(perm) + "}", {x})});
  }

  // MIGraphX's convert; its attribute is the shape::type_t value.
  CHandle Convert(CHandle x, LiteRtElementType type) {
    int index = 0;
    if (!x || !mgx::ToMigraphxTypeIndex(api_, type, &index)) return nullptr;
    return Emit("convert", "{target_type: " + std::to_string(index) + "}", {x});
  }

  // MIGraphX comparisons and logical operators are not guaranteed to return bool on every release
  // (some return the input type), so the result is converted; this is free when it already is.
  CHandle AsBool(CHandle x) { return Convert(x, kLiteRtElementTypeBool); }

  CHandle Reshape(CHandle x, const Dims& dims) {
    return Emit("reshape", "{dims: " + List(dims) + "}", {x});
  }

  // A [1] literal holding zero of `type`.
  CHandle Zero(LiteRtElementType type) {
    const int32_t one = 1;
    const char zero[8] = {};
    Owned shape(api_.shape_destroy);
    Owned ins(api_.instruction_destroy);
    if (!mgx::MakeShape(api_, type, &one, 1, &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(), zero) != kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  CHandle Scalar(float v, LiteRtElementType type) {
    const uint16_t half = HalfBits(v);
    const char* data = type == kLiteRtElementTypeFloat16 ? reinterpret_cast<const char*>(&half)
                                                          : reinterpret_cast<const char*>(&v);
    const int32_t one = 1;
    Owned shape(api_.shape_destroy);
    Owned ins(api_.instruction_destroy);
    if (!mgx::MakeShape(api_, type, &one, 1, &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(), data) != kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  // The constant becomes the parameter "w<index>". False (use a literal) if another tensor of this
  // program already took that index with a different type or shape.
  bool SharedWeight(const LiteRtRankedTensorType& type, const void* data, size_t size, CHandle* out) {
    uint32_t index = 0;
    if (!sink_->Add(data, size, &index)) return false;
    std::vector<int32_t> key(type.layout.dimensions, type.layout.dimensions + type.layout.rank);
    key.push_back(static_cast<int32_t>(type.element_type));
    if (auto it = weight_params_.find(index); it != weight_params_.end()) {
      if (it->second.key != key) return false;
      *out = it->second.handle;
      return true;
    }
    Owned shape(api_.shape_destroy), ins(api_.instruction_destroy);
    if (!MakeShapeFor(type, &shape) ||
        api_.module_add_parameter(ins.out(), module_, ("w" + std::to_string(index)).c_str(),
                                  shape.get()) != kSuccess) {
      return false;
    }
    *out = Remember(std::move(ins));
    weight_params_[index] = {*out, std::move(key)};
    weights_->push_back(index);
    return true;
  }

  CHandle IntLiteral(const std::vector<int32_t>& values, const Dims& dims) {
    const std::vector<int32_t> d(dims.begin(), dims.end());
    Owned shape(api_.shape_destroy);
    Owned ins(api_.instruction_destroy);
    if (!mgx::MakeShape(api_, kLiteRtElementTypeInt32, d.data(), static_cast<int>(d.size()), &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(),
                                reinterpret_cast<const char*>(values.data())) != kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  // A scatter along `axis` at start[axis] clamped to [0, dim - n] as TFLite does; the indices are
  // start + 0..n-1 broadcast over the update.
  CHandle DynamicUpdateSlice(const Plan& p, const std::vector<CHandle>& in) {
    if (p.axis < 0) return in[1];
    CHandle start_vec = nullptr;
    if (!Resolve(p.inputs[2], &start_vec)) return nullptr;
    const size_t axis = static_cast<size_t>(p.axis);
    const int64_t dim = p.in[0][axis], n = p.in[1][axis];
    const Dims ones(p.out.size(), 1);
    const std::string at = std::to_string(p.axis);
    CHandle start = Emit("contiguous", "",
                         {Emit("slice", "{axes: [0], starts: [" + at + "], ends: [" + std::to_string(p.axis + 1) + "]}",
                               {start_vec})});
    start = Emit("min", "", {Emit("max", "", {start, IntLiteral({0}, {1})}),
                             IntLiteral({static_cast<int32_t>(dim - n)}, {1})});
    CHandle index = Broadcast(Reshape(start, ones), ones, p.in[1]);
    if (n > 1) {
      std::vector<int32_t> offsets(static_cast<size_t>(n));
      for (size_t i = 0; i < offsets.size(); ++i) offsets[i] = static_cast<int32_t>(i);
      Dims along = ones;
      along[axis] = n;
      index = Emit("add", "", {index, Broadcast(IntLiteral(offsets, along), along, p.in[1])});
    }
    return Emit("scatter_none", "{axis: " + at + "}", {in[0], Emit("contiguous", "", {index}), in[1]});
  }

  CHandle Clip(CHandle x, float lo, float hi, LiteRtElementType type, const Dims& dims) {
    const Dims one = {1};
    return Emit("clip", "", {x, Broadcast(Scalar(lo, type), one, dims),
                             Broadcast(Scalar(hi, type), one, dims)});
  }

  CHandle Activate(CHandle x, uint32_t act, LiteRtElementType type, const Dims& dims) {
    if (!x) return nullptr;
    switch (act) {
      case kActNone: return x;
      case kActRelu: return Emit("relu", "", {x});
      case kActTanh: return Emit("tanh", "", {x});
      case kActRelu6: return Clip(x, 0.f, 6.f, type, dims);
      case kActReluN1To1: return Clip(x, -1.f, 1.f, type, dims);
      default: return nullptr;
    }
  }

  const LiteRtCompilerContext* ctx_;
  const mgx::Api& api_;
  Handle module_;
  WeightSink* sink_;
  std::vector<uint32_t>* weights_;
  struct WeightParam {
    CHandle handle;
    std::vector<int32_t> key;  // dims and element type
  };
  std::unordered_map<uint32_t, WeightParam> weight_params_;
  std::unordered_map<LiteRtTensor, CHandle> values_;
  std::vector<Owned> owned_;
};

}  // namespace

bool IsOpSupported(const LiteRtCompilerContext* ctx, LiteRtOp op) {
  Plan plan;
  return MakePlan(ctx, op, &plan);
}

bool LowerSubgraph(const LiteRtCompilerContext* ctx, const mgx::Api& api, LiteRtSubgraph subgraph,
                   LoweredProgram* out, WeightSink* weights) {
  Owned program(api.program_destroy);
  Handle module = nullptr;  // borrowed from the program
  if (api.program_create(program.out()) != kSuccess ||
      api.program_get_main_module(&module, program.get()) != kSuccess) {
    return false;
  }
  Builder builder(ctx, api, module, weights, &out->weights);

  LiteRtParamIndex n_inputs = 0, n_outputs = 0, n_ops = 0;
  if (ctx->get_num_subgraph_inputs(subgraph, &n_inputs) != kLiteRtStatusOk ||
      ctx->get_num_subgraph_outputs(subgraph, &n_outputs) != kLiteRtStatusOk ||
      ctx->get_num_subgraph_ops(subgraph, &n_ops) != kLiteRtStatusOk || n_outputs == 0) {
    return false;
  }
  for (LiteRtParamIndex i = 0; i < n_inputs; ++i) {
    LiteRtTensor t = nullptr;
    if (ctx->get_subgraph_input(subgraph, i, &t) != kLiteRtStatusOk ||
        !builder.AddParameter(t, "in" + std::to_string(i))) {
      AMD_LOG("cannot lower subgraph input %zu", static_cast<size_t>(i));
      return false;
    }
  }
  for (LiteRtParamIndex k = 0; k < n_ops; ++k) {
    LiteRtOp op = nullptr;
    Plan plan;
    if (ctx->get_subgraph_op(subgraph, k, &op) != kLiteRtStatusOk || !MakePlan(ctx, op, &plan) ||
        !builder.Lower(plan)) {
      AMD_LOG("cannot lower op %zu", static_cast<size_t>(k));
      return false;
    }
  }
  std::vector<LiteRtTensor> outputs(n_outputs);
  for (LiteRtParamIndex j = 0; j < n_outputs; ++j) {
    if (ctx->get_subgraph_output(subgraph, j, &outputs[j]) != kLiteRtStatusOk) return false;
  }
  if (!builder.AddReturn(outputs)) return false;

  out->program = std::move(program);
  out->num_inputs = static_cast<uint32_t>(n_inputs);
  out->num_outputs = static_cast<uint32_t>(n_outputs);
  return true;
}

}  // namespace amd
