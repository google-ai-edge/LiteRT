#include "litert/vendors/amd/compiler/amd_lowering.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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
constexpr uint32_t kActRelu0To1 = 100;  // RELU_0_TO_1; never a fused activation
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
  kCast, kCompare, kLogicalAnd, kSelect, kReduceAll, kGatherNd, kEmbeddingLookup, kPack,
  kMath, kFloorDivMod, kAddN, kFill, kLiteral, kArgReduce, kCumsum, kTopK, kStridedSlice, kSplit,
  kTile, kReverse, kMirrorPad, kGather, kOneHot, kScatterNd, kSegment, kTransposeConv, kResize,
  kSpaceDepth, kSpaceBatch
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
  LiteRtOpCode code = kLiteRtOpCodeTflCustom;  // the TFLite op, for kinds that cover several
  std::string attrs;  // kUnary: attributes of mgx_op
  // Ops with several results (TOPK_V2, SPLIT, SPLIT_V, UNPACK); `output` and `out` are the first.
  std::vector<LiteRtTensor> outputs;
  std::vector<Dims> outs;
  std::vector<LiteRtElementType> out_types;
  Dims sizes, steps;  // kStridedSlice: elements and step per axis; kSplit: length of each part
  std::vector<Dims> tables;  // kMirrorPad: the source index of every output position, per axis
  double value = 0;  // kPad: PADV2's padding value; kSegment: the reduction's identity
  std::string bytes;  // kLiteral: the result's data
  LiteRtElementType index_type = kLiteRtElementTypeInt32;  // kScatterNd
  bool exclusive = false, reverse = false;  // kCumsum
  bool approximate = false;  // kMath: GELU
  bool l2 = false;  // kPool: L2 pooling
  bool align_corners = false, half_pixel = false, nearest = false;  // kResize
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
    case kLiteRtOpCodeTflL2Pool2d:
      ok = AMD_OPTION(ctx, get_l2_pool_2d_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflTransposeConv:
      ok = AMD_OPTION(ctx, get_transpose_conv_fused_activation_option, op, act);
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

// A float attribute in MIGraphX's relaxed JSON.
std::string Num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  return buf;
}

bool NormalizeAxis(int64_t axis, size_t rank, int64_t* out) {
  const int64_t r = static_cast<int64_t>(rank);
  if (axis < -r || axis >= r) return false;
  *out = axis < 0 ? axis + r : axis;
  return true;
}

// The constant data of a tensor of a supported element type; a rank-0 tensor has one element.
bool ConstantData(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, LiteRtRankedTensorType* t,
                  const void** data, size_t* n) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  LiteRtWeights weights = nullptr;
  size_t size = 0;
  return ctx->get_tensor_type_id(tensor, &id) == kLiteRtStatusOk && id == kLiteRtRankedTensorType &&
         ctx->get_ranked_tensor_type(tensor, t) == kLiteRtStatusOk && !t->layout.has_strides &&
         NumElements(*t, n) && ElementByteSize(t->element_type) != 0 &&
         ctx->get_tensor_weights(tensor, &weights) == kLiteRtStatusOk &&
         ctx->get_weights_bytes(weights, data, &size) == kLiteRtStatusOk && *data &&
         size == *n * ElementByteSize(t->element_type);
}

// A constant scalar (rank 0 or one element) of fp32, int32, int64 or bool.
bool ReadScalar(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, double* v,
                LiteRtElementType* type = nullptr) {
  LiteRtRankedTensorType t;
  const void* data = nullptr;
  size_t n = 0;
  if (!ConstantData(ctx, tensor, &t, &data, &n) || n != 1) return false;
  switch (t.element_type) {
    case kLiteRtElementTypeFloat32: {
      float f;
      std::memcpy(&f, data, 4);
      *v = f;
      break;
    }
    case kLiteRtElementTypeInt32: {
      int32_t i;
      std::memcpy(&i, data, 4);
      *v = i;
      break;
    }
    case kLiteRtElementTypeInt64: {
      int64_t i;
      std::memcpy(&i, data, 8);
      *v = static_cast<double>(i);
      break;
    }
    case kLiteRtElementTypeBool: *v = *static_cast<const uint8_t*>(data) != 0; break;
    default: return false;
  }
  if (type) *type = t.element_type;
  return true;
}

// A constant int32 or int64 axis of a rank-`rank` tensor, normalized to [0, rank).
bool ReadAxis(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, size_t rank, int64_t* axis) {
  double v = 0;
  LiteRtElementType type;
  return ReadScalar(ctx, tensor, &v, &type) &&
         (type == kLiteRtElementTypeInt32 || type == kLiteRtElementTypeInt64) &&
         NormalizeAxis(static_cast<int64_t>(v), rank, axis);
}

// Float16 bits of `v`, rounded to nearest even.
uint16_t HalfBits(float v) {
  uint32_t f;
  std::memcpy(&f, &v, 4);
  const uint32_t sign = (f >> 16) & 0x8000, field = (f >> 23) & 0xff;
  uint32_t mant = f & 0x7fffff;
  if (field == 0xff) return static_cast<uint16_t>(sign | 0x7c00 | (mant ? 0x200 : 0));
  const int32_t exp = static_cast<int32_t>(field) - 127 + 15;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00);
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exp), rem = mant & ((1u << shift) - 1),
                   mid = 1u << (shift - 1);
    uint32_t half = mant >> shift;
    if (rem > mid || (rem == mid && (half & 1))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) ++half;
  return static_cast<uint16_t>(half);
}

// The bytes of `values` as elements of `type` (fp32, fp16, int32, int64 or bool).
std::string Encode(LiteRtElementType type, const std::vector<double>& values) {
  std::string out;
  for (double v : values) {
    char b[8] = {};
    size_t n = ElementByteSize(type);
    switch (type) {
      case kLiteRtElementTypeFloat32: {
        const float f = static_cast<float>(v);
        std::memcpy(b, &f, 4);
        break;
      }
      case kLiteRtElementTypeFloat16: {
        const uint16_t h = HalfBits(static_cast<float>(v));
        std::memcpy(b, &h, 2);
        break;
      }
      case kLiteRtElementTypeInt32: {
        const int32_t i = static_cast<int32_t>(v);
        std::memcpy(b, &i, 4);
        break;
      }
      case kLiteRtElementTypeInt64: {
        const int64_t i = static_cast<int64_t>(v);
        std::memcpy(b, &i, 8);
        break;
      }
      default: b[0] = v != 0; n = 1; break;
    }
    out.append(b, n);
  }
  return out;
}

// Normalizes and sorts reduce axes and computes the dims of the result.
bool ReduceDims(const Dims& in, bool keep, Dims* axes, Dims* out) {
  const int64_t rank = static_cast<int64_t>(in.size());
  for (int64_t& a : *axes) {
    if (a < -rank || a >= rank) return false;
    if (a < 0) a += rank;
  }
  std::sort(axes->begin(), axes->end());
  if (std::adjacent_find(axes->begin(), axes->end()) != axes->end()) return false;
  out->clear();
  for (int64_t i = 0; i < rank; ++i) {
    if (!std::binary_search(axes->begin(), axes->end(), i)) {
      out->push_back(in[i]);
    } else if (keep) {
      out->push_back(1);
    }
  }
  return true;
}

// Loads every output of an op with several results; the caller checks their types.
bool LoadOutputs(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t min_in, size_t max_in,
                 bool scalar_ok, Plan* p) {
  LiteRtParamIndex n_in = 0, n_out = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk ||
      ctx->get_num_op_outputs(op, &n_out) != kLiteRtStatusOk || n_out < 1 || n_out > 64 ||
      n_in < min_in || n_in > max_in) {
    return false;
  }
  for (size_t j = 0; j < n_out; ++j) {
    LiteRtTensor t = nullptr;
    LiteRtRankedTensorType type;
    if (ctx->get_op_output(op, j, &t) != kLiteRtStatusOk ||
        !TypedTensor(ctx, t, scalar_ok, kTypeAny, &type)) {
      return false;
    }
    p->outputs.push_back(t);
    p->outs.push_back(DimsOf(type));
    p->out_types.push_back(type.element_type);
  }
  p->output = p->outputs[0];
  p->out = p->outs[0];
  p->type = p->out_types[0];
  return true;
}

// The dims of a tensor as the model declares them (empty for rank 0).
bool DeclaredDims(const LiteRtCompilerContext* ctx, LiteRtTensor tensor, Dims* dims) {
  LiteRtRankedTensorType t;
  if (ctx->get_ranked_tensor_type(tensor, &t) != kLiteRtStatusOk) return false;
  *dims = DimsOf(t);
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
    case kLiteRtOpCodeTflRelu0To1: p->activation = kActRelu0To1; break;
    case kLiteRtOpCodeTflFloor: p->mgx_op = "floor"; break;
    case kLiteRtOpCodeTflCeil: p->mgx_op = "ceil"; break;
    case kLiteRtOpCodeTflRound: p->mgx_op = "nearbyint"; break;  // half to even, as TFLite
    case kLiteRtOpCodeTflSign: p->mgx_op = "sign"; break;
    case kLiteRtOpCodeTflElu: p->mgx_op = "elu"; break;  // MIGraphX's default alpha 1 is TFLite's
    case kLiteRtOpCodeTflLogSoftmax: p->mgx_op = "logsoftmax"; break;
    case kLiteRtOpCodeTflLeakyRelu: {
      float alpha = 0.f;
      if (!AMD_OPTION(ctx, get_leaky_relu_alpha_option, op, &alpha) || !std::isfinite(alpha)) {
        return false;
      }
      p->mgx_op = "leaky_relu";
      p->attrs = "{alpha: " + Num(alpha) + "}";
      break;
    }
    default: return false;
  }
  if (!LoadTensors(ctx, op, 1, 1, 1, false, p) || p->in[0] != p->out) return false;
  if (code == kLiteRtOpCodeTflLogSoftmax) p->attrs = "{axis: " + std::to_string(p->out.size() - 1) + "}";
  return true;
}

// SQUARE, HARD_SWISH, GELU, L2_NORMALIZATION (over the last axis) and LOGICAL_NOT.
bool PlanMath(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kMath;
  p->code = code;
  unsigned mask = kTypeFloat;
  if (code == kLiteRtOpCodeTflSquare) mask |= kTypeInt32;
  if (code == kLiteRtOpCodeTflLogicalNot) mask = kTypeBool;
  if (code == kLiteRtOpCodeTflGelu && !AMD_OPTION(ctx, get_gelu_approximate_option, op, &p->approximate)) {
    return false;
  }
  return LoadTensors(ctx, op, 1, 1, 1, code == kLiteRtOpCodeTflLogicalNot, p, mask) && p->in[0] == p->out;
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
    case kLiteRtOpCodeTflPow: p->mgx_op = "pow"; has_activation = false; break;
    case kLiteRtOpCodeTflSquaredDifference: p->mgx_op = "sqdiff"; has_activation = false; break;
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
  if (integer && (code == kLiteRtOpCodeTflDiv || code == kLiteRtOpCodeTflPow ||
                  code == kLiteRtOpCodeTflSquaredDifference)) {
    return false;
  }
  return LoadTensors(ctx, op, 2, 2, 2, true, p, integer ? kTypeInt32 : kTypeFloat) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out) &&
         (!has_activation || FusedActivation(ctx, op, code, &p->activation)) &&
         (!integer || p->activation == kActNone);
}

// PRELU: alpha broadcasts to the input's shape.
bool PlanPrelu(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBinary;
  p->mgx_op = "prelu";
  return LoadTensors(ctx, op, 2, 2, 2, false, p) && p->in[0] == p->out && Broadcastable(p->in[1], p->out);
}

// FLOOR_DIV and FLOOR_MOD over fp or int32, with numpy broadcasting.
bool PlanFloorDivMod(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kFloorDivMod;
  p->code = code;
  LiteRtTensor y = nullptr;
  LiteRtRankedTensorType y_type;
  if (ctx->get_op_output(op, 0, &y) != kLiteRtStatusOk ||
      ctx->get_ranked_tensor_type(y, &y_type) != kLiteRtStatusOk) {
    return false;
  }
  const bool integer = y_type.element_type == kLiteRtElementTypeInt32;
  return LoadTensors(ctx, op, 2, 2, 2, true, p, integer ? kTypeInt32 : kTypeFloat) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

bool PlanAddN(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kAddN;
  if (!LoadTensors(ctx, op, 2, 32, kAllFloat, false, p, kTypeFloat | kTypeInt32)) return false;
  for (const Dims& d : p->in) {
    if (d != p->out) return false;
  }
  return true;
}

// ZEROS_LIKE, and FILL (the dims operand is not read: the output's static shape is the result's).
bool PlanFill(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kFill;
  p->code = code;
  if (code == kLiteRtOpCodeTflZerosLike) {
    return LoadTensors(ctx, op, 1, 1, 1, true, p, kTypeAny) && p->in[0] == p->out;
  }
  LiteRtElementType value = kLiteRtElementTypeFloat32;
  return LoadOutput(ctx, op, 2, 2, true, kTypeAny, p) &&
         AddDataInput(ctx, op, 0, false, kTypeInt32 | kTypeInt64, p) &&
         AddDataInput(ctx, op, 1, true, kTypeAny, p, &value) && value == p->type && p->in[1] == Dims{1};
}

// SHAPE: the input's static dims as an int32 or int64 vector.
bool PlanShape(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiteral;
  LiteRtTensor x = nullptr;
  LiteRtRankedTensorType x_type;
  if (!LoadOutput(ctx, op, 1, 1, false, kTypeInt32 | kTypeInt64, p) ||
      ctx->get_op_input(op, 0, &x) != kLiteRtStatusOk || !TypedTensor(ctx, x, false, kTypeAny, &x_type) ||
      p->out != Dims{static_cast<int64_t>(x_type.layout.rank)}) {
    return false;
  }
  const Dims dims = DimsOf(x_type);
  p->bytes = Encode(p->type, std::vector<double>(dims.begin(), dims.end()));
  return AddOtherInputs(ctx, op, p);
}

// RANGE with constant start, limit and delta; the values accumulate as TFLite's kernel does.
bool PlanRange(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiteral;
  if (!LoadOutput(ctx, op, 3, 3, false, kTypeFloat | kTypeInt32, p) ||
      p->type == kLiteRtElementTypeFloat16 || p->out.size() != 1 || !AddOtherInputs(ctx, op, p)) {
    return false;
  }
  double v[3];
  for (size_t i = 0; i < 3; ++i) {
    LiteRtElementType type;
    if (!ReadScalar(ctx, p->inputs[i], &v[i], &type) || type != p->type) return false;
  }
  const double start = v[0], limit = v[1], delta = v[2];
  if (delta == 0) return false;
  std::vector<double> values;
  if (p->type == kLiteRtElementTypeInt32) {
    const int64_t size = (static_cast<int64_t>(std::fabs(limit - start)) + static_cast<int64_t>(std::fabs(delta)) - 1) /
                         static_cast<int64_t>(std::fabs(delta));
    if ((limit - start) * delta < 0 || size != p->out[0]) return false;
    for (int64_t k = 0; k < size; ++k) values.push_back(start + static_cast<double>(k) * delta);
  } else {
    const float fs = static_cast<float>(start), fl = static_cast<float>(limit), fd = static_cast<float>(delta);
    const double size = std::ceil(std::fabs((fl - fs) / fd));
    if ((fl - fs) * fd < 0 || size != static_cast<double>(p->out[0])) return false;
    float value = fs;
    for (int64_t k = 0; k < p->out[0]; ++k, value += fd) values.push_back(value);
  }
  p->bytes = Encode(p->type, values);
  return true;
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

// AVERAGE_POOL_2D, MAX_POOL_2D, and L2_POOL_2D (the root of the average of the squares).
bool PlanPool(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kPool;
  p->average = code != kLiteRtOpCodeTflMaxPool2d;
  p->l2 = code == kLiteRtOpCodeTflL2Pool2d;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0, fw = 0, fh = 0;
  bool options = false;
  switch (code) {
    case kLiteRtOpCodeTflAveragePool2d:
      options = AMD_OPTION(ctx, get_average_pool_2d_padding_option, op, &padding) &&
                AMD_OPTION(ctx, get_average_pool_2d_stride_w_option, op, &sw) &&
                AMD_OPTION(ctx, get_average_pool_2d_stride_h_option, op, &sh) &&
                AMD_OPTION(ctx, get_average_pool_2d_filter_width_option, op, &fw) &&
                AMD_OPTION(ctx, get_average_pool_2d_filter_height_option, op, &fh);
      break;
    case kLiteRtOpCodeTflMaxPool2d:
      options = AMD_OPTION(ctx, get_max_pool_2d_padding_option, op, &padding) &&
                AMD_OPTION(ctx, get_max_pool_2d_stride_w_option, op, &sw) &&
                AMD_OPTION(ctx, get_max_pool_2d_stride_h_option, op, &sh) &&
                AMD_OPTION(ctx, get_max_pool_2d_filter_width_option, op, &fw) &&
                AMD_OPTION(ctx, get_max_pool_2d_filter_height_option, op, &fh);
      break;
    default:
      options = AMD_OPTION(ctx, get_l2_pool_2d_padding_option, op, &padding) &&
                AMD_OPTION(ctx, get_l2_pool_2d_stride_w_option, op, &sw) &&
                AMD_OPTION(ctx, get_l2_pool_2d_stride_h_option, op, &sh) &&
                AMD_OPTION(ctx, get_l2_pool_2d_filter_width_option, op, &fw) &&
                AMD_OPTION(ctx, get_l2_pool_2d_filter_height_option, op, &fh);
      break;
  }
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

// MEAN, SUM, REDUCE_MAX, REDUCE_MIN and REDUCE_PROD over constant axes. The host has no keep_dims
// getter for REDUCE_PROD; there it is read from the output's rank.
bool PlanReduce(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kReduce;
  bool keep = false, keep_option = true;
  unsigned mask = kTypeFloat | kTypeInt32;
  switch (code) {
    case kLiteRtOpCodeTflMean:
      p->mgx_op = "reduce_mean";
      mask = kTypeFloat;
      keep_option = AMD_OPTION(ctx, get_mean_keep_dims_option, op, &keep);
      break;
    case kLiteRtOpCodeTflSum:
      p->mgx_op = "reduce_sum";
      mask = kTypeFloat;
      keep_option = AMD_OPTION(ctx, get_sum_keep_dims_option, op, &keep);
      break;
    case kLiteRtOpCodeTflReduceMax:
      p->mgx_op = "reduce_max";
      keep_option = AMD_OPTION(ctx, get_reduce_max_keep_dims_option, op, &keep);
      break;
    case kLiteRtOpCodeTflReduceMin:
      p->mgx_op = "reduce_min";
      keep_option = AMD_OPTION(ctx, get_reduce_min_keep_dims_option, op, &keep);
      break;
    default: p->mgx_op = "reduce_prod"; break;
  }
  Dims axes, expected;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, mask) || !ReadInts(ctx, p->inputs[1], &axes) ||
      !keep_option) {
    return false;
  }
  if (code == kLiteRtOpCodeTflReduceProd) keep = p->out.size() == p->in[0].size();
  if (!ReduceDims(p->in[0], keep, &axes, &expected)) return false;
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
// PADV2's value is a constant scalar, and it also pads int32 tensors.
bool PlanPad(const LiteRtCompilerContext* ctx, LiteRtOp op, bool v2, Plan* p) {
  p->kind = Kind::kPad;
  p->code = v2 ? kLiteRtOpCodeTflPadv2 : kLiteRtOpCodeTflPad;
  Dims pads;
  if (!LoadTensors(ctx, op, v2 ? 3 : 2, v2 ? 3 : 2, 1, false, p, v2 ? kTypeFloat | kTypeInt32 : kTypeFloat) ||
      !ReadInts(ctx, p->inputs[1], &pads)) {
    return false;
  }
  LiteRtElementType value_type;
  if (v2 && (!ReadScalar(ctx, p->inputs[2], &p->value, &value_type) || value_type != p->type ||
             !std::isfinite(p->value))) {
    return false;
  }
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

// LOGICAL_AND and LOGICAL_OR.
bool PlanLogical(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kLogicalAnd;
  p->mgx_op = code == kLiteRtOpCodeTflLogicalOr ? "logical_or" : "logical_and";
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

// REDUCE_ALL and REDUCE_ANY of a bool tensor over constant axes.
bool PlanReduceAll(const LiteRtCompilerContext* ctx, LiteRtOp op, bool any, Plan* p) {
  p->kind = Kind::kReduceAll;
  p->mgx_op = any ? "reduce_max" : "reduce_min";
  bool keep = false;
  Dims axes, expected;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeBool) ||
      !(any ? AMD_OPTION(ctx, get_reduce_any_keep_dims_option, op, &keep)
            : AMD_OPTION(ctx, get_reduce_all_keep_dims_option, op, &keep)) ||
      !ReadInts(ctx, p->inputs[1], &axes) || !ReduceDims(p->in[0], keep, &axes, &expected)) {
    return false;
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

// ARG_MAX and ARG_MIN over a constant axis; the result is int32 or int64.
bool PlanArgReduce(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kArgReduce;
  p->mgx_op = code == kLiteRtOpCodeTflArgMax ? "argmax" : "argmin";
  if (!LoadOutput(ctx, op, 2, 2, true, kTypeInt32 | kTypeInt64, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeFloat | kTypeInt32, p, &p->in_type) ||
      !AddOtherInputs(ctx, op, p) || !ReadAxis(ctx, p->inputs[1], p->in[0].size(), &p->axis)) {
    return false;
  }
  Dims expected = p->in[0];
  expected.erase(expected.begin() + p->axis);
  if (expected.empty()) expected = {1};
  return expected == p->out;
}

bool PlanCumsum(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kCumsum;
  return LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeFloat | kTypeInt32) && p->in[0] == p->out &&
         ReadAxis(ctx, p->inputs[1], p->out.size(), &p->axis) &&
         AMD_OPTION(ctx, get_cumsum_exclusive_option, op, &p->exclusive) &&
         AMD_OPTION(ctx, get_cumsum_reverse_option, op, &p->reverse);
}

// TOPK_V2 over the last axis with a constant k: values and int32 (or int64) indices.
bool PlanTopK(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTopK;
  double k = 0;
  LiteRtElementType k_type;
  if (!LoadOutputs(ctx, op, 2, 2, false, p) || p->outputs.size() != 2 ||
      !AddDataInput(ctx, op, 0, false, kTypeFloat | kTypeInt32, p, &p->in_type) ||
      p->in_type != p->type || !TypeAllowed(p->out_types[1], kTypeInt32 | kTypeInt64) ||
      !AddOtherInputs(ctx, op, p) || !ReadScalar(ctx, p->inputs[1], &k, &k_type) ||
      !TypeAllowed(k_type, kTypeInt32 | kTypeInt64) || k < 1 || k > p->in[0].back()) {
    return false;
  }
  Dims expected = p->in[0];
  expected.back() = static_cast<int64_t>(k);
  return p->outs[0] == expected && p->outs[1] == expected;
}

// STRIDED_SLICE with constant begin, end and strides, and the begin, end and shrink-axis masks.
bool PlanStridedSlice(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kStridedSlice;
  int32_t begin_mask = 0, end_mask = 0, shrink_mask = 0, ellipsis_mask = 0, new_axis_mask = 0;
  bool offset = false;
  if (!AMD_OPTION(ctx, get_strided_slice_begin_mask_option, op, &begin_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_end_mask_option, op, &end_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_shrink_axis_mask_option, op, &shrink_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_ellipsis_mask_option, op, &ellipsis_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_new_axis_mask_option, op, &new_axis_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_offset_option, op, &offset) || ellipsis_mask != 0 ||
      new_axis_mask != 0 || offset) {
    return false;
  }
  Dims begin, end, strides;
  if (!LoadOutput(ctx, op, 4, 4, true, kTypeAny, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeAny, p, &p->in_type) || p->in_type != p->type ||
      !AddOtherInputs(ctx, op, p) || !ReadInts(ctx, p->inputs[1], &begin) ||
      !ReadInts(ctx, p->inputs[2], &end) || !ReadInts(ctx, p->inputs[3], &strides)) {
    return false;
  }
  const size_t rank = p->in[0].size();
  if (begin.size() != rank || end.size() != rank || strides.size() != rank) return false;
  Dims expected;
  for (size_t d = 0; d < rank; ++d) {
    const int64_t dim = p->in[0][d], s = strides[d];
    int64_t start = 0, count = 1;
    if (s == 0) return false;
    if ((shrink_mask >> d) & 1) {
      start = begin[d] < 0 ? begin[d] + dim : begin[d];
      if (start < 0 || start >= dim) return false;
    } else {
      auto clamp = [](int64_t v, int64_t lo, int64_t hi) { return std::min(std::max(v, lo), hi); };
      const bool begin_masked = (begin_mask >> d) & 1, end_masked = (end_mask >> d) & 1;
      int64_t b = begin[d], e = end[d];
      if (s > 0) {
        b = begin_masked ? 0 : clamp(b < 0 ? b + dim : b, 0, dim);
        e = end_masked ? dim : clamp(e < 0 ? e + dim : e, 0, dim);
        count = e > b ? (e - b + s - 1) / s : 0;
      } else {
        b = begin_masked ? dim - 1 : clamp(b < 0 ? b + dim : b, -1, dim - 1);
        e = end_masked ? -1 : clamp(e < 0 ? e + dim : e, -1, dim - 1);
        count = b > e ? (b - e - s - 1) / -s : 0;
      }
      if (count < 1) return false;
      start = b;
      expected.push_back(count);
    }
    p->starts.push_back(start);
    p->sizes.push_back(count);
    p->steps.push_back(s);
  }
  if (expected.empty()) expected = {1};
  return p->out == expected;
}

// SPLIT (axis, value), SPLIT_V (value, sizes, axis) and UNPACK: slices along a constant axis.
bool PlanSplit(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kSplit;
  p->code = code;
  const size_t data = code == kLiteRtOpCodeTflSplit ? 1 : 0;
  int32_t num = 0, axis = 0;
  const bool unpack = code == kLiteRtOpCodeTflUnpack;
  bool options = false;
  switch (code) {
    case kLiteRtOpCodeTflSplit: options = AMD_OPTION(ctx, get_split_num_splits_option, op, &num); break;
    case kLiteRtOpCodeTflSplitV: options = AMD_OPTION(ctx, get_split_v_num_splits_option, op, &num); break;
    default:
      options = AMD_OPTION(ctx, get_unpack_num_option, op, &num) &&
                AMD_OPTION(ctx, get_unpack_axis_option, op, &axis);
      break;
  }
  const size_t n_in = unpack ? 1 : code == kLiteRtOpCodeTflSplit ? 2 : 3;
  if (!options || !LoadOutputs(ctx, op, n_in, n_in, unpack, p) ||
      num != static_cast<int32_t>(p->outputs.size()) ||
      (data == 1 && !AddDataInput(ctx, op, 0, true, kTypeInt32, p)) ||
      !AddDataInput(ctx, op, data, false, kTypeAny, p, &p->in_type) || !AddOtherInputs(ctx, op, p)) {
    return false;
  }
  const Dims& x = p->in[data];
  const bool axis_ok = unpack ? NormalizeAxis(axis, x.size(), &p->axis)
                              : ReadAxis(ctx, p->inputs[code == kLiteRtOpCodeTflSplit ? 0 : 2], x.size(), &p->axis);
  if (!axis_ok) return false;
  const int64_t dim = x[p->axis];
  Dims sizes;
  if (code == kLiteRtOpCodeTflSplitV && (!ReadInts(ctx, p->inputs[1], &sizes) || sizes.size() != p->outputs.size())) {
    return false;
  }
  int64_t start = 0;
  for (size_t i = 0; i < p->outputs.size(); ++i) {
    Dims expected = x;
    int64_t len = 1;
    if (unpack) {
      expected.erase(expected.begin() + p->axis);
      if (expected.empty()) expected = {1};
    } else {
      len = code == kLiteRtOpCodeTflSplit ? dim / num : p->outs[i][p->axis];
      if (code == kLiteRtOpCodeTflSplitV && sizes[i] != -1 && sizes[i] != len) return false;
      expected[p->axis] = len;
    }
    if (p->out_types[i] != p->in_type || p->outs[i] != expected || len < 1) return false;
    p->starts.push_back(start);
    p->sizes.push_back(len);
    start += len;
  }
  return start == dim;
}

bool PlanTile(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTile;
  Dims multiples;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeAny) || !ReadInts(ctx, p->inputs[1], &multiples) ||
      multiples.size() != p->in[0].size() || p->out.size() != multiples.size()) {
    return false;
  }
  for (size_t d = 0; d < multiples.size(); ++d) {
    if (multiples[d] < 1 || p->out[d] != p->in[0][d] * multiples[d]) return false;
  }
  p->axes = multiples;
  return true;
}

// REVERSE_V2 over constant axes.
bool PlanReverse(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kReverse;
  Dims axes;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeFloat | kTypeInt32 | kTypeInt64) ||
      p->in[0] != p->out || !ReadInts(ctx, p->inputs[1], &axes)) {
    return false;
  }
  for (int64_t& a : axes) {
    if (!NormalizeAxis(a, p->out.size(), &a)) return false;
  }
  std::sort(axes.begin(), axes.end());
  if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) return false;
  p->axes = axes;
  return true;
}

// MIRROR_PAD, REFLECT (0) or SYMMETRIC (1), with constant paddings: a gather per padded axis.
bool PlanMirrorPad(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kMirrorPad;
  uint32_t mode = ~0u;
  Dims pads;
  if (!AMD_OPTION(ctx, get_mirror_pad_mode_option, op, &mode) || mode > 1 ||
      !LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeFloat | kTypeInt32 | kTypeInt64) ||
      !ReadInts(ctx, p->inputs[1], &pads)) {
    return false;
  }
  const bool reflect = mode == 0;
  const size_t rank = p->in[0].size();
  if (pads.size() != 2 * rank || p->out.size() != rank) return false;
  p->tables.resize(rank);
  for (size_t d = 0; d < rank; ++d) {
    const int64_t n = p->in[0][d], before = pads[2 * d], after = pads[2 * d + 1];
    if (before < 0 || after < 0 || p->out[d] != n + before + after) return false;
    if (before == 0 && after == 0) continue;
    if (reflect ? (n < 2 || before >= n || after >= n) : (before > n || after > n)) return false;
    const int64_t period = reflect ? 2 * (n - 1) : 2 * n;
    for (int64_t k = 0; k < p->out[d]; ++k) {
      int64_t i = (((k - before) % period) + period) % period;
      if (i >= n) i = reflect ? period - i : period - 1 - i;
      p->tables[d].push_back(i);
    }
  }
  return true;
}

// GATHER with batch_dims 0: params[:axis] + indices + params[axis + 1:].
bool PlanGather(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kGather;
  int32_t axis = 0, batch_dims = 0;
  Dims indices;
  if (!AMD_OPTION(ctx, get_gather_axis_option, op, &axis) ||
      !AMD_OPTION(ctx, get_gather_batch_dims_option, op, &batch_dims) || batch_dims != 0 ||
      !LoadOutput(ctx, op, 2, 2, true, kTypeAny, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeAny, p, &p->in_type) || p->in_type != p->type ||
      !AddDataInput(ctx, op, 1, true, kTypeInt32 | kTypeInt64, p) ||
      !DeclaredDims(ctx, p->inputs[1], &indices) || !NormalizeAxis(axis, p->in[0].size(), &p->axis)) {
    return false;
  }
  const Dims& params = p->in[0];
  Dims expected(params.begin(), params.begin() + p->axis);
  expected.insert(expected.end(), indices.begin(), indices.end());
  expected.insert(expected.end(), params.begin() + p->axis + 1, params.end());
  if (expected.empty()) expected = {1};
  return expected == p->out;
}

// ONE_HOT: `on` where the index equals the position along the new axis, `off` elsewhere (also for
// indices out of range, as in TFLite).
bool PlanOneHot(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kOneHot;
  int32_t axis = -1;
  double depth = 0;
  LiteRtElementType on = kLiteRtElementTypeFloat32, off = kLiteRtElementTypeFloat32;
  Dims indices;
  if (!AMD_OPTION(ctx, get_one_hot_axis_option, op, &axis) ||
      !LoadOutput(ctx, op, 4, 4, false, kTypeAny, p) ||
      !AddDataInput(ctx, op, 0, true, kTypeInt32 | kTypeInt64, p, &p->in_type) ||
      !AddDataInput(ctx, op, 1, true, kTypeInt32, p) || !AddDataInput(ctx, op, 2, true, kTypeAny, p, &on) ||
      !AddDataInput(ctx, op, 3, true, kTypeAny, p, &off) || on != p->type || off != p->type ||
      p->in[2] != Dims{1} || p->in[3] != Dims{1} || !ReadScalar(ctx, p->inputs[1], &depth) || depth < 1 ||
      !DeclaredDims(ctx, p->inputs[0], &indices) || !NormalizeAxis(axis, indices.size() + 1, &p->axis)) {
    return false;
  }
  Dims expected = indices;
  expected.insert(expected.begin() + p->axis, static_cast<int64_t>(depth));
  return expected == p->out;
}

// SCATTER_ND: the updates are added into zeros of the constant shape. Index tuples outside the
// output are dropped (TFLite fails the run; a GPU kernel would write out of bounds).
bool PlanScatterNd(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kScatterNd;
  Dims shape;
  if (!LoadOutput(ctx, op, 3, 3, false, kTypeFloat | kTypeInt32, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeInt32 | kTypeInt64, p, &p->index_type) ||
      !AddDataInput(ctx, op, 1, false, kTypeFloat | kTypeInt32, p, &p->in_type) || p->in_type != p->type ||
      !AddOtherInputs(ctx, op, p) || !ReadInts(ctx, p->inputs[2], &shape) || shape != p->out) {
    return false;
  }
  const Dims &indices = p->in[0], &updates = p->in[1];
  const int64_t k = indices.back();
  if (k < 1 || k >= static_cast<int64_t>(p->out.size()) + 1) return false;
  Dims expected(indices.begin(), indices.end() - 1);
  expected.insert(expected.end(), p->out.begin() + k, p->out.end());
  return !expected.empty() && expected == updates;
}

// SEGMENT_SUM (sorted ids) and UNSORTED_SEGMENT_{SUM,MAX,MIN,PROD}: each row of the data goes into
// the output row named by its id, starting from the reduction's identity. Rows whose id is not in
// [0, rows) are dropped. num_segments is not read: the static output shape fixes it.
bool PlanSegment(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kSegment;
  p->code = code;
  switch (code) {
    case kLiteRtOpCodeTflUnsortedSegmentMax:
      p->mgx_op = "scatter_max";
      p->value = std::numeric_limits<float>::lowest();
      break;
    case kLiteRtOpCodeTflUnsortedSegmentMin:
      p->mgx_op = "scatter_min";
      p->value = std::numeric_limits<float>::max();
      break;
    case kLiteRtOpCodeTflUnsortedSegmentProd:
      p->mgx_op = "scatter_mul";
      p->value = 1;
      break;
    default: p->mgx_op = "scatter_add"; break;
  }
  const size_t n_in = code == kLiteRtOpCodeTflSegmentSum ? 2 : 3;
  if (!LoadOutput(ctx, op, n_in, n_in, false, kTypeFloat, p) || p->type != kLiteRtElementTypeFloat32 ||
      !AddDataInput(ctx, op, 0, false, kTypeFloat, p, &p->in_type) || p->in_type != p->type ||
      !AddDataInput(ctx, op, 1, false, kTypeInt32, p) || !AddOtherInputs(ctx, op, p)) {
    return false;
  }
  const Dims &data = p->in[0], &ids = p->in[1];
  if (ids != Dims{data[0]} || p->out.size() != data.size()) return false;
  for (size_t d = 1; d < data.size(); ++d) {
    if (p->out[d] != data[d]) return false;
  }
  return true;
}

// TRANSPOSE_CONV (output_shape, filter [O, kh, kw, I], input, optional bias). The padding is
// TFLite's: the result is the window [pad, pad + out) of the full transposed convolution, with
// zeros past its end.
bool PlanTransposeConv(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTransposeConv;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0;
  LiteRtElementType w_type = kLiteRtElementTypeFloat32, x_type = kLiteRtElementTypeFloat32,
                    b_type = kLiteRtElementTypeFloat32;
  if (!AMD_OPTION(ctx, get_transpose_conv_padding_option, op, &padding) ||
      !AMD_OPTION(ctx, get_transpose_conv_stride_w_option, op, &sw) ||
      !AMD_OPTION(ctx, get_transpose_conv_stride_h_option, op, &sh) || sw < 1 || sh < 1 ||
      (padding != kPaddingSame && padding != kPaddingValid) ||
      !FusedActivation(ctx, op, kLiteRtOpCodeTflTransposeConv, &p->activation) ||
      !LoadOutput(ctx, op, 3, 4, false, kTypeFloat, p) || !AddDataInput(ctx, op, 0, false, kTypeInt32, p) ||
      !AddDataInput(ctx, op, 1, false, kTypeFloat, p, &w_type) ||
      !AddDataInput(ctx, op, 2, false, kTypeFloat, p, &x_type) || w_type != p->type || x_type != p->type) {
    return false;
  }
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
  p->has_bias = n_in == 4;
  if (p->has_bias && (!AddDataInput(ctx, op, 3, false, kTypeFloat, p, &b_type) || b_type != p->type)) {
    return false;
  }
  const Dims &w = p->in[1], &x = p->in[2], &out = p->out;
  if (w.size() != 4 || x.size() != 4 || out.size() != 4 || w[3] != x[3] || out[0] != x[0] ||
      out[3] != w[0] || (p->has_bias && p->in[3] != Dims{w[0]})) {
    return false;
  }
  p->stride[0] = sh, p->stride[1] = sw, p->window[0] = w[1], p->window[1] = w[2];
  for (int i = 0; i < 2; ++i) {
    const int64_t o = out[1 + i], k = w[1 + i], s = p->stride[i];
    const int64_t conv_out = padding == kPaddingSame ? (o + s - 1) / s : (o - k + s) / s;
    p->pad[i] = std::max<int64_t>((conv_out - 1) * s + k - o, 0) / 2;
    if ((x[1 + i] - 1) * s + k - p->pad[i] < 1) return false;
  }
  return true;
}

// RESIZE_BILINEAR and RESIZE_NEAREST_NEIGHBOR on NHWC; the size operand is not read (the static
// output shape gives it).
bool PlanResize(const LiteRtCompilerContext* ctx, LiteRtOp op, bool nearest, Plan* p) {
  p->kind = Kind::kResize;
  p->nearest = nearest;
  const bool options =
      nearest ? AMD_OPTION(ctx, get_resize_nearest_neighbor_align_corners_option, op, &p->align_corners) &&
                    AMD_OPTION(ctx, get_resize_nearest_neighbor_half_pixel_center_option, op, &p->half_pixel)
              : AMD_OPTION(ctx, get_resize_bilinear_align_corners_option, op, &p->align_corners) &&
                    AMD_OPTION(ctx, get_resize_bilinear_half_pixel_center_option, op, &p->half_pixel);
  if (!options || (p->align_corners && p->half_pixel) || !LoadTensors(ctx, op, 2, 2, 1, false, p)) return false;
  const Dims& x = p->in[0];
  return x.size() == 4 && p->out.size() == 4 && p->out[0] == x[0] && p->out[3] == x[3];
}

// SPACE_TO_DEPTH and DEPTH_TO_SPACE on NHWC; the channel order is (offset_h * block + offset_w) * C + c.
bool PlanSpaceDepth(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kSpaceDepth;
  p->code = code;
  int32_t block = 0;
  const bool to_depth = code == kLiteRtOpCodeTflSpaceToDepth;
  if (!(to_depth ? AMD_OPTION(ctx, get_space_to_depth_block_size_option, op, &block)
                 : AMD_OPTION(ctx, get_depth_to_space_block_size_option, op, &block)) ||
      block < 1 || !LoadTensors(ctx, op, 1, 1, 1, false, p, kTypeFloat | kTypeInt32 | kTypeInt64)) {
    return false;
  }
  const Dims& x = p->in[0];
  if (x.size() != 4) return false;
  const int64_t b = block;
  p->window[0] = b;
  if (to_depth) return x[1] % b == 0 && x[2] % b == 0 && p->out == Dims{x[0], x[1] / b, x[2] / b, x[3] * b * b};
  return x[3] % (b * b) == 0 && p->out == Dims{x[0], x[1] * b, x[2] * b, x[3] / (b * b)};
}

// SPACE_TO_BATCH_ND (constant block shape and paddings) and BATCH_TO_SPACE_ND (constant block
// shape and crops).
bool PlanSpaceBatch(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kSpaceBatch;
  p->code = code;
  Dims block, pads;
  if (!LoadTensors(ctx, op, 3, 3, 1, false, p, kTypeFloat | kTypeInt32 | kTypeInt64) ||
      !ReadInts(ctx, p->inputs[1], &block) || !ReadInts(ctx, p->inputs[2], &pads)) {
    return false;
  }
  const Dims& x = p->in[0];
  const size_t m = block.size(), rank = x.size();
  if (m == 0 || rank < m + 1 || pads.size() != 2 * m || p->out.size() != rank) return false;
  int64_t factor = 1;
  for (int64_t b : block) {
    if (b < 1) return false;
    factor *= b;
  }
  for (int64_t v : pads) {
    if (v < 0) return false;
  }
  Dims expected = x;
  if (code == kLiteRtOpCodeTflSpaceToBatchNd) {
    expected[0] = x[0] * factor;
    for (size_t i = 0; i < m; ++i) {
      const int64_t padded = x[1 + i] + pads[2 * i] + pads[2 * i + 1];
      if (padded % block[i] != 0) return false;
      expected[1 + i] = padded / block[i];
    }
  } else {
    if (x[0] % factor != 0) return false;
    expected[0] = x[0] / factor;
    for (size_t i = 0; i < m; ++i) {
      expected[1 + i] = x[1 + i] * block[i] - pads[2 * i] - pads[2 * i + 1];
      if (expected[1 + i] < 1) return false;
    }
  }
  p->axes = block;
  p->starts = pads;
  return p->out == expected;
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
    case kLiteRtOpCodeTflCos:
    case kLiteRtOpCodeTflRelu0To1:
    case kLiteRtOpCodeTflFloor:
    case kLiteRtOpCodeTflCeil:
    case kLiteRtOpCodeTflRound:
    case kLiteRtOpCodeTflSign:
    case kLiteRtOpCodeTflElu:
    case kLiteRtOpCodeTflLeakyRelu:
    case kLiteRtOpCodeTflLogSoftmax: return PlanUnary(ctx, op, code, p);
    case kLiteRtOpCodeTflSquare:
    case kLiteRtOpCodeTflHardSwish:
    case kLiteRtOpCodeTflGelu:
    case kLiteRtOpCodeTflL2Normalization:
    case kLiteRtOpCodeTflLogicalNot: return PlanMath(ctx, op, code, p);
    case kLiteRtOpCodeTflAdd:
    case kLiteRtOpCodeTflSub:
    case kLiteRtOpCodeTflMul:
    case kLiteRtOpCodeTflDiv:
    case kLiteRtOpCodeTflMaximum:
    case kLiteRtOpCodeTflMinimum:
    case kLiteRtOpCodeTflPow:
    case kLiteRtOpCodeTflSquaredDifference: return PlanBinary(ctx, op, code, p);
    case kLiteRtOpCodeTflPrelu: return PlanPrelu(ctx, op, p);
    case kLiteRtOpCodeTflFloorDiv:
    case kLiteRtOpCodeTflFloorMod: return PlanFloorDivMod(ctx, op, code, p);
    case kLiteRtOpCodeTflAddN: return PlanAddN(ctx, op, p);
    case kLiteRtOpCodeTflZerosLike:
    case kLiteRtOpCodeTflFill: return PlanFill(ctx, op, code, p);
    case kLiteRtOpCodeTflShape: return PlanShape(ctx, op, p);
    case kLiteRtOpCodeTflRange: return PlanRange(ctx, op, p);
    case kLiteRtOpCodeTflFullyConnected: return PlanFullyConnected(ctx, op, p);
    case kLiteRtOpCodeTflConv2d: return PlanConv(ctx, op, false, p);
    case kLiteRtOpCodeTflDepthwiseConv2d: return PlanConv(ctx, op, true, p);
    case kLiteRtOpCodeTflAveragePool2d:
    case kLiteRtOpCodeTflMaxPool2d:
    case kLiteRtOpCodeTflL2Pool2d: return PlanPool(ctx, op, code, p);
    case kLiteRtOpCodeTflSoftmax: return PlanSoftmax(ctx, op, p);
    case kLiteRtOpCodeTflReshape:
    case kLiteRtOpCodeTflSqueeze:
    case kLiteRtOpCodeTflExpandDims: return PlanReshape(ctx, op, p);
    case kLiteRtOpCodeTflConcatenation: return PlanConcat(ctx, op, p);
    case kLiteRtOpCodeTflMean:
    case kLiteRtOpCodeTflSum:
    case kLiteRtOpCodeTflReduceMax:
    case kLiteRtOpCodeTflReduceMin:
    case kLiteRtOpCodeTflReduceProd: return PlanReduce(ctx, op, code, p);
    case kLiteRtOpCodeTflTranspose: return PlanTranspose(ctx, op, p);
    case kLiteRtOpCodeTflPad: return PlanPad(ctx, op, false, p);
    case kLiteRtOpCodeTflPadv2: return PlanPad(ctx, op, true, p);
    case kLiteRtOpCodeTflMirrorPad: return PlanMirrorPad(ctx, op, p);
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
    case kLiteRtOpCodeTflLogicalAnd:
    case kLiteRtOpCodeTflLogicalOr: return PlanLogical(ctx, op, code, p);
    case kLiteRtOpCodeTflSelect: return PlanSelect(ctx, op, false, p);
    case kLiteRtOpCodeTflSelectV2: return PlanSelect(ctx, op, true, p);
    case kLiteRtOpCodeTflReduceAll: return PlanReduceAll(ctx, op, false, p);
    case kLiteRtOpCodeTflReduceAny: return PlanReduceAll(ctx, op, true, p);
    case kLiteRtOpCodeTflGatherNd: return PlanGatherNd(ctx, op, p);
    case kLiteRtOpCodeTflEmbeddingLookup: return PlanEmbeddingLookup(ctx, op, p);
    case kLiteRtOpCodeTflPack: return PlanPack(ctx, op, p);
    case kLiteRtOpCodeTflArgMax:
    case kLiteRtOpCodeTflArgMin: return PlanArgReduce(ctx, op, code, p);
    case kLiteRtOpCodeTflCumsum: return PlanCumsum(ctx, op, p);
    case kLiteRtOpCodeTflTopkV2: return PlanTopK(ctx, op, p);
    case kLiteRtOpCodeTflStridedSlice: return PlanStridedSlice(ctx, op, p);
    case kLiteRtOpCodeTflSplit:
    case kLiteRtOpCodeTflSplitV:
    case kLiteRtOpCodeTflUnpack: return PlanSplit(ctx, op, code, p);
    case kLiteRtOpCodeTflTile: return PlanTile(ctx, op, p);
    case kLiteRtOpCodeTflReverseV2: return PlanReverse(ctx, op, p);
    case kLiteRtOpCodeTflGather: return PlanGather(ctx, op, p);
    case kLiteRtOpCodeTflOneHot: return PlanOneHot(ctx, op, p);
    case kLiteRtOpCodeTflScatterNd: return PlanScatterNd(ctx, op, p);
    case kLiteRtOpCodeTflSegmentSum:
    case kLiteRtOpCodeTflUnsortedSegmentSum:
    case kLiteRtOpCodeTflUnsortedSegmentMax:
    case kLiteRtOpCodeTflUnsortedSegmentMin:
    case kLiteRtOpCodeTflUnsortedSegmentProd: return PlanSegment(ctx, op, code, p);
    case kLiteRtOpCodeTflTransposeConv: return PlanTransposeConv(ctx, op, p);
    case kLiteRtOpCodeTflResizeBilinear: return PlanResize(ctx, op, false, p);
    case kLiteRtOpCodeTflResizeNearestNeighbor: return PlanResize(ctx, op, true, p);
    case kLiteRtOpCodeTflSpaceToDepth:
    case kLiteRtOpCodeTflDepthToSpace: return PlanSpaceDepth(ctx, op, code, p);
    case kLiteRtOpCodeTflSpaceToBatchNd:
    case kLiteRtOpCodeTflBatchToSpaceNd: return PlanSpaceBatch(ctx, op, code, p);
    default: return false;
  }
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
    std::vector<CHandle> ys;  // ops with several results
    switch (p.kind) {
      case Kind::kUnary:
        y = p.mgx_op ? Emit(p.mgx_op, p.attrs, {in[0]}) : Activate(in[0], p.activation, p.type, p.out);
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
        CHandle x = Transpose(in[0], {0, 3, 1, 2});
        if (p.l2) x = Emit("mul", "", {x, x});
        y = Emit("pooling",
                 std::string("{mode: ") + (p.average ? "0" : "1") +  // pooling_mode: average, max
                     ", padding: " + List({p.pad[0], p.pad[1], p.pad[2], p.pad[3]}) +
                     ", stride: " + List({p.stride[0], p.stride[1]}) +
                     ", lengths: " + List({p.window[0], p.window[1]}) + "}",
                 {x});
        if (p.l2) y = Emit("sqrt", "", {y});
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
      case Kind::kPad:
        y = Emit("pad",
                 "{pads: " + List(p.axes) +
                     (p.code == kLiteRtOpCodeTflPadv2 ? ", value: " + Num(p.value) : std::string()) + "}",
                 {in[0]});
        break;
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
        y = AsBool(Emit(p.mgx_op, "", {Broadcast(in[0], p.in[0], p.out),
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
        y = AsBool(Emit(p.mgx_op, "{axes: " + List(p.axes) + "}",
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
      case Kind::kMath: y = Math(p, in[0]); break;
      case Kind::kFloorDivMod: y = FloorDivMod(p, in); break;
      case Kind::kAddN:
        y = in[0];
        for (size_t i = 1; i < in.size(); ++i) y = Emit("add", "", {y, in[i]});
        break;
      case Kind::kFill:
        y = Emit("contiguous", "",
                 {Broadcast(p.code == kLiteRtOpCodeTflZerosLike ? Zero(p.type) : in[1], {1}, p.out)});
        break;
      case Kind::kLiteral: y = Literal(p.type, p.out, p.bytes.data()); break;
      case Kind::kArgReduce:
        // MIGraphX keeps the axis (size 1) and returns int64.
        y = Reshape(Emit(p.mgx_op, "{axis: " + std::to_string(p.axis) + "}", {in[0]}), p.out);
        if (p.type != kLiteRtElementTypeInt64) y = Convert(y, p.type);
        break;
      case Kind::kCumsum:
        y = Emit("prefix_scan_sum", "{axis: " + std::to_string(p.axis) +
                                        ", exclusive: " + (p.exclusive ? "1" : "0") +
                                        ", reverse: " + (p.reverse ? "1" : "0") + "}",
                 {in[0]});
        break;
      case Kind::kTopK: {
        // A tuple of the values and int64 indices.
        CHandle t = Emit("topk", "{axis: " + std::to_string(p.out.size() - 1) +
                                     ", k: " + std::to_string(p.out.back()) + ", largest: 1}",
                         {in[0]});
        CHandle indices = Emit("get_tuple_elem", "{index: 1}", {t});
        ys = {Emit("get_tuple_elem", "{index: 0}", {t}),
              p.out_types[1] == kLiteRtElementTypeInt64 ? indices : Convert(indices, p.out_types[1])};
        break;
      }
      case Kind::kStridedSlice: y = StridedSlice(p, in[0]); break;
      case Kind::kSplit: ys = Split(p, in[p.code == kLiteRtOpCodeTflSplit ? 1 : 0]); break;
      case Kind::kTile: {
        Dims split, tiled;
        for (size_t d = 0; d < p.out.size(); ++d) {
          split.insert(split.end(), {1, p.in[0][d]});
          tiled.insert(tiled.end(), {p.axes[d], p.in[0][d]});
        }
        y = Reshape(Emit("contiguous", "", {Broadcast(Reshape(in[0], split), split, tiled)}), p.out);
        break;
      }
      case Kind::kReverse: y = Emit("reverse", "{axes: " + List(p.axes) + "}", {in[0]}); break;
      case Kind::kMirrorPad:
        y = in[0];
        for (size_t d = 0; d < p.tables.size(); ++d) {
          if (!p.tables[d].empty()) y = Emit("gather", "{axis: " + std::to_string(d) + "}", {y, Indices(p.tables[d])});
        }
        break;
      case Kind::kGather: {
        y = Emit("gather", "{axis: " + std::to_string(p.axis) + "}", {in[0], in[1]});
        Dims natural(p.in[0].begin(), p.in[0].begin() + p.axis);
        natural.insert(natural.end(), p.in[1].begin(), p.in[1].end());
        natural.insert(natural.end(), p.in[0].begin() + p.axis + 1, p.in[0].end());
        if (natural != p.out) y = Reshape(y, p.out);
        break;
      }
      case Kind::kOneHot: y = OneHot(p, in); break;
      case Kind::kScatterNd: y = ScatterNd(p, in); break;
      case Kind::kSegment: y = Segment(p, in); break;
      case Kind::kTransposeConv: y = TransposeConv(p, in); break;
      case Kind::kResize: {
        Dims dims = p.in[0];
        y = in[0];
        for (int axis = 1; axis <= 2; ++axis) y = ResizeAxis(p, y, axis, &dims);
        break;
      }
      case Kind::kSpaceDepth: {
        const Dims& x = p.in[0];
        const int64_t b = p.window[0];
        const Dims split = p.code == kLiteRtOpCodeTflSpaceToDepth
                               ? Dims{x[0], x[1] / b, b, x[2] / b, b, x[3]}
                               : Dims{x[0], x[1], x[2], b, b, x[3] / (b * b)};
        y = Reshape(Transpose(Reshape(in[0], split), {0, 1, 3, 2, 4, 5}), p.out);
        break;
      }
      case Kind::kSpaceBatch: y = SpaceBatch(p, in[0]); break;
    }
    if (!p.outputs.empty()) {
      if (ys.size() != p.outputs.size()) return false;
      for (size_t i = 0; i < ys.size(); ++i) {
        if (!ys[i]) return false;
        values_[p.outputs[i]] = ys[i];
      }
      return true;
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
      case kActRelu0To1: return Clip(x, 0.f, 1.f, type, dims);
      default: return nullptr;
    }
  }

  CHandle Literal(LiteRtElementType type, const Dims& dims, const char* data) {
    const std::vector<int32_t> d(dims.begin(), dims.end());
    Owned shape(api_.shape_destroy);
    Owned ins(api_.instruction_destroy);
    if (!mgx::MakeShape(api_, type, d.data(), static_cast<int>(d.size()), &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(), data) != kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  CHandle Values(LiteRtElementType type, const Dims& dims, const std::vector<double>& values) {
    const std::string bytes = Encode(type, values);
    return Literal(type, dims, bytes.data());
  }

  // `v` broadcast to `dims`.
  CHandle Constant(double v, LiteRtElementType type, const Dims& dims) {
    return Broadcast(Values(type, {1}, {v}), {1}, dims);
  }

  // An int32 index vector, for gather.
  CHandle Indices(const Dims& v) {
    return Values(kLiteRtElementTypeInt32, {static_cast<int64_t>(v.size())}, std::vector<double>(v.begin(), v.end()));
  }

  // 0 <= x < limit, element-wise; `limit` has x's dims.
  CHandle InRange(CHandle x, const Dims& dims, CHandle limit, LiteRtElementType type) {
    return AsBool(Emit("logical_and", "",
                       {AsBool(Emit("not", "", {AsBool(Emit("less", "", {x, Constant(0, type, dims)}))})),
                        AsBool(Emit("less", "", {x, limit}))}));
  }

  CHandle Math(const Plan& p, CHandle x) {
    const Dims& d = p.out;
    const LiteRtElementType t = p.type;
    switch (p.code) {
      case kLiteRtOpCodeTflSquare: return Emit("mul", "", {x, x});
      case kLiteRtOpCodeTflHardSwish:  // x * relu6(x + 3) / 6
        return Emit("div", "", {Emit("mul", "", {x, Clip(Emit("add", "", {x, Constant(3, t, d)}), 0.f, 6.f, t, d)}),
                                Constant(6, t, d)});
      case kLiteRtOpCodeTflGelu: {
        CHandle inner = nullptr;
        if (p.approximate) {  // tanh(sqrt(2 / pi) * (x + 0.044715 x^3))
          CHandle cube = Emit("mul", "", {Emit("mul", "", {x, x}), x});
          inner = Emit("tanh", "", {Emit("mul", "", {Constant(0.7978845608028654, t, d),
                                                     Emit("add", "", {x, Emit("mul", "", {Constant(0.044715, t, d), cube})})})});
        } else {  // erf(x / sqrt(2))
          inner = Emit("erf", "", {Emit("mul", "", {x, Constant(0.7071067811865476, t, d)})});
        }
        return Emit("mul", "", {Emit("mul", "", {x, Constant(0.5, t, d)}),
                                Emit("add", "", {inner, Constant(1, t, d)})});
      }
      case kLiteRtOpCodeTflL2Normalization: {  // x / max(|x|, 1e-6) over the last axis
        Dims norm_dims = d;
        norm_dims.back() = 1;
        CHandle norm = Emit("sqrt", "", {Emit("reduce_sum", "{axes: [" + std::to_string(d.size() - 1) + "]}",
                                              {Emit("mul", "", {x, x})})});
        norm = Emit("max", "", {norm, Constant(1e-6, t, norm_dims)});
        return Emit("div", "", {x, Broadcast(norm, norm_dims, d)});
      }
      default: return AsBool(Emit("not", "", {x}));  // kLiteRtOpCodeTflLogicalNot
    }
  }

  // MIGraphX's mod takes the divisor's sign, as FLOOR_MOD does. An integer divisor of 0 gives 0
  // (TFLite fails the run).
  CHandle FloorDivMod(const Plan& p, const std::vector<CHandle>& in) {
    CHandle a = Broadcast(in[0], p.in[0], p.out), b = Broadcast(in[1], p.in[1], p.out);
    const bool div = p.code == kLiteRtOpCodeTflFloorDiv;
    if (p.type != kLiteRtElementTypeInt32) {
      return div ? Emit("floor", "", {Emit("div", "", {a, b})}) : Emit("mod", "", {a, b});
    }
    CHandle zero = Constant(0, p.type, p.out);
    CHandle is_zero = AsBool(Emit("equal", "", {b, zero}));
    CHandle safe = Emit("where", "", {is_zero, Constant(1, p.type, p.out), b});
    CHandle r = Emit("mod", "", {a, safe});
    return Emit("where", "", {is_zero, zero, div ? Emit("div", "", {Emit("sub", "", {a, r}), safe}) : r});
  }

  // Step-1 axes are sliced; the others are gathered.
  CHandle StridedSlice(const Plan& p, CHandle x) {
    const Dims& in = p.in[0];
    Dims axes, starts, ends;
    for (size_t d = 0; d < in.size(); ++d) {
      if ((p.steps[d] != 1 && p.sizes[d] > 1) || (p.starts[d] == 0 && p.sizes[d] == in[d])) continue;
      axes.push_back(static_cast<int64_t>(d));
      starts.push_back(p.starts[d]);
      ends.push_back(p.starts[d] + p.sizes[d]);
    }
    CHandle y = x;
    if (!axes.empty()) {
      y = Emit("contiguous", "", {Emit("slice", "{axes: " + List(axes) + ", starts: " + List(starts) +
                                                    ", ends: " + List(ends) + "}", {y})});
    }
    for (size_t d = 0; d < in.size(); ++d) {
      if (p.steps[d] == 1 || p.sizes[d] == 1) continue;
      Dims table;
      for (int64_t k = 0; k < p.sizes[d]; ++k) table.push_back(p.starts[d] + k * p.steps[d]);
      y = Emit("gather", "{axis: " + std::to_string(d) + "}", {y, Indices(table)});
    }
    return Reshape(y, p.out);
  }

  std::vector<CHandle> Split(const Plan& p, CHandle x) {
    std::vector<CHandle> ys;
    const std::string axis = std::to_string(p.axis);
    for (size_t i = 0; i < p.outputs.size(); ++i) {
      CHandle s = Emit("contiguous", "",
                       {Emit("slice", "{axes: [" + axis + "], starts: [" + std::to_string(p.starts[i]) +
                                          "], ends: [" + std::to_string(p.starts[i] + p.sizes[i]) + "]}",
                             {x})});
      ys.push_back(p.code == kLiteRtOpCodeTflUnpack ? Reshape(s, p.outs[i]) : s);
    }
    return ys;
  }

  CHandle OneHot(const Plan& p, const std::vector<CHandle>& in) {
    const size_t axis = static_cast<size_t>(p.axis);
    Dims index_dims = p.out, along(p.out.size(), 1);
    index_dims[axis] = 1;
    along[axis] = p.out[axis];
    std::vector<double> positions(static_cast<size_t>(p.out[axis]));
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<double>(i);
    CHandle hit = AsBool(Emit("equal", "", {Broadcast(Reshape(in[0], index_dims), index_dims, p.out),
                                            Broadcast(Values(p.in_type, along, positions), along, p.out)}));
    return Emit("where", "", {hit, Broadcast(in[2], {1}, p.out), Broadcast(in[3], {1}, p.out)});
  }

  // Tuples with a component outside the output scatter a zero update to index 0.
  CHandle ScatterNd(const Plan& p, const std::vector<CHandle>& in) {
    const Dims &indices = p.in[0], &updates = p.in[1];
    const size_t k = static_cast<size_t>(indices.back());
    const Dims bound_dims = {static_cast<int64_t>(k)};
    Dims ok_dims(indices.begin(), indices.end() - 1);
    ok_dims.push_back(1);
    CHandle bound = Broadcast(Values(p.index_type, bound_dims, std::vector<double>(p.out.begin(), p.out.begin() + k)),
                              bound_dims, indices);
    CHandle ok = InRange(in[0], indices, bound, p.index_type);
    ok = AsBool(Emit("reduce_min", "{axes: [" + std::to_string(indices.size() - 1) + "]}",
                     {Convert(ok, kLiteRtElementTypeFloat32)}));
    CHandle index = Emit("where", "", {Broadcast(ok, ok_dims, indices), in[0], Constant(0, p.index_type, indices)});
    Dims row_dims(indices.begin(), indices.end() - 1);
    row_dims.resize(updates.size(), 1);
    CHandle update = Emit("where", "", {Broadcast(Reshape(ok, row_dims), row_dims, updates), in[1],
                                        Constant(0, p.type, updates)});
    return Emit("scatternd_add", "", {Emit("contiguous", "", {Constant(0, p.type, p.out)}),
                                      Emit("contiguous", "", {index}), Emit("contiguous", "", {update})});
  }

  // Rows whose id is out of range scatter the identity to row 0.
  CHandle Segment(const Plan& p, const std::vector<CHandle>& in) {
    const Dims &data = p.in[0], &ids = p.in[1];
    const int64_t rows = p.out[0];
    CHandle ok = InRange(in[1], ids, Constant(static_cast<double>(rows), kLiteRtElementTypeInt32, ids),
                         kLiteRtElementTypeInt32);
    CHandle safe = Emit("where", "", {ok, in[1], Constant(0, kLiteRtElementTypeInt32, ids)});
    Dims column(data.size(), 1);
    column[0] = data[0];
    CHandle update = Emit("where", "", {Broadcast(Reshape(ok, column), column, data), in[0],
                                        Constant(p.value, p.type, data)});
    CHandle index = Emit("contiguous", "", {Broadcast(Reshape(safe, column), column, data)});
    return Emit(p.mgx_op, "{axis: 0}", {Emit("contiguous", "", {Constant(p.value, p.type, p.out)}), index,
                                        Emit("contiguous", "", {update})});
  }

  CHandle TransposeConv(const Plan& p, const std::vector<CHandle>& in) {
    const Dims &w = p.in[1], &x = p.in[2], &out = p.out;
    CHandle y = Emit("convolution_backwards",
                     "{padding: [0, 0], stride: " + List({p.stride[0], p.stride[1]}) +
                         ", dilation: [1, 1], group: 1}",
                     {Transpose(in[2], {0, 3, 1, 2}), Transpose(in[1], {3, 0, 1, 2})});  // NCHW, [I, O, kh, kw]
    int64_t keep[2], missing[2];
    for (int i = 0; i < 2; ++i) {
      const int64_t full = (x[1 + i] - 1) * p.stride[i] + w[1 + i];
      keep[i] = std::min(out[1 + i], full - p.pad[i]);
      missing[i] = out[1 + i] - keep[i];
    }
    y = Emit("contiguous", "", {Emit("slice", "{axes: [2, 3], starts: " + List({p.pad[0], p.pad[1]}) +
                                                  ", ends: " + List({p.pad[0] + keep[0], p.pad[1] + keep[1]}) + "}",
                                     {y})});
    if (missing[0] || missing[1]) y = Emit("pad", "{pads: " + List({0, 0, 0, 0, 0, 0, missing[0], missing[1]}) + "}", {y});
    const Dims nchw = {out[0], out[3], out[1], out[2]};
    if (p.has_bias) y = Emit("add", "", {y, Emit("broadcast", "{axis: 1, out_lens: " + List(nchw) + "}", {in[3]})});
    return Transpose(Activate(y, p.activation, p.type, nchw), {0, 2, 3, 1});
  }

  // One spatial axis of a resize, with TFLite's float32 source coordinates. Bilinear is separable:
  // lo + (hi - lo) * w along each axis.
  CHandle ResizeAxis(const Plan& p, CHandle x, int axis, Dims* dims) {
    const int64_t in = (*dims)[axis], out = p.out[axis];
    const float scale = p.align_corners && out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1)
                                                   : static_cast<float>(in) / static_cast<float>(out);
    Dims lo, hi;
    std::vector<double> weight;
    bool identity = in == out;
    for (int64_t k = 0; k < out; ++k) {
      const float kf = static_cast<float>(k);
      if (p.nearest) {
        const float v = (kf + (p.half_pixel ? 0.5f : 0.f)) * scale;
        int64_t i = std::min<int64_t>(static_cast<int64_t>(p.align_corners ? std::round(v) : std::floor(v)), in - 1);
        if (p.half_pixel) i = std::max<int64_t>(i, 0);
        lo.push_back(i);
      } else {
        const float f = std::max(p.half_pixel ? (kf + 0.5f) * scale - 0.5f : kf * scale, 0.f);
        const int64_t l = static_cast<int64_t>(std::floor(f));
        lo.push_back(l);
        hi.push_back(std::min<int64_t>(static_cast<int64_t>(std::ceil(f)), in - 1));
        weight.push_back(f - static_cast<float>(l));
        identity = identity && weight.back() == 0;
      }
      identity = identity && lo.back() == k;
    }
    if (identity) return x;
    Dims next = *dims;
    next[axis] = out;
    const std::string at = "{axis: " + std::to_string(axis) + "}";
    CHandle a = Emit("gather", at, {x, Indices(lo)});
    if (!p.nearest) {
      Dims along(next.size(), 1);
      along[axis] = out;
      CHandle b = Emit("gather", at, {x, Indices(hi)});
      a = Emit("add", "", {a, Emit("mul", "", {Emit("sub", "", {b, a}),
                                               Broadcast(Values(p.type, along, weight), along, next)})});
    }
    *dims = next;
    return a;
  }

  // SPACE_TO_BATCH_ND: pad, split each spatial dim into (dim / block, block), move the blocks in
  // front of the batch. BATCH_TO_SPACE_ND is the reverse followed by the crop.
  CHandle SpaceBatch(const Plan& p, CHandle x) {
    const Dims& in = p.in[0];
    const Dims& block = p.axes;
    const size_t m = block.size(), rank = in.size();
    Dims split, perm;
    if (p.code == kLiteRtOpCodeTflSpaceToBatchNd) {
      Dims pads(2 * rank, 0);
      bool padded = false;
      for (size_t i = 0; i < m; ++i) {
        pads[1 + i] = p.starts[2 * i];
        pads[rank + 1 + i] = p.starts[2 * i + 1];
        padded = padded || pads[1 + i] || pads[rank + 1 + i];
      }
      CHandle y = padded ? Emit("pad", "{pads: " + List(pads) + "}", {x}) : x;
      split = {in[0]};
      for (size_t i = 0; i < m; ++i) {
        split.push_back((in[1 + i] + pads[1 + i] + pads[rank + 1 + i]) / block[i]);
        split.push_back(block[i]);
      }
      split.insert(split.end(), in.begin() + 1 + m, in.end());
      for (size_t i = 0; i < m; ++i) perm.push_back(static_cast<int64_t>(2 + 2 * i));
      perm.push_back(0);
      for (size_t i = 0; i < m; ++i) perm.push_back(static_cast<int64_t>(1 + 2 * i));
      for (size_t j = 1 + m; j < rank; ++j) perm.push_back(static_cast<int64_t>(m + j));
      return Reshape(Transpose(Reshape(y, split), perm), p.out);
    }
    int64_t factor = 1;
    for (int64_t b : block) factor *= b;
    split = block;
    split.push_back(in[0] / factor);
    split.insert(split.end(), in.begin() + 1, in.end());
    perm = {static_cast<int64_t>(m)};
    Dims full = {in[0] / factor};
    for (size_t i = 0; i < m; ++i) {
      perm.push_back(static_cast<int64_t>(m + 1 + i));
      perm.push_back(static_cast<int64_t>(i));
      full.push_back(in[1 + i] * block[i]);
    }
    for (size_t j = 1 + m; j < rank; ++j) {
      perm.push_back(static_cast<int64_t>(m + j));
      full.push_back(in[j]);
    }
    CHandle y = Reshape(Transpose(Reshape(x, split), perm), full);
    Dims axes, starts, ends;
    for (size_t i = 0; i < m; ++i) {
      const int64_t begin = p.starts[2 * i], end = p.starts[2 * i + 1];
      if (begin == 0 && end == 0) continue;
      axes.push_back(static_cast<int64_t>(1 + i));
      starts.push_back(begin);
      ends.push_back(full[1 + i] - end);
    }
    if (axes.empty()) return y;
    return Emit("contiguous", "", {Emit("slice", "{axes: " + List(axes) + ", starts: " + List(starts) +
                                                     ", ends: " + List(ends) + "}", {y})});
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
