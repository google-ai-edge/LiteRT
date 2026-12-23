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

#include "litert/vendors/amd/compiler/amd_lowering.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/litert_op_code.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/amd_int4_gemv_op.h"
#include "litert/vendors/amd/amd_kv_ops.h"

namespace amd {
namespace {

using mgx::CHandle;
using mgx::Handle;
using mgx::kSuccess;
using mgx::Owned;

// Values the option getters return (cc/internal/litert_tfl_types.h).
constexpr uint32_t kActNone = 0, kActRelu = 1, kActReluN1To1 = 2, kActRelu6 = 3,
                   kActTanh = 4;
constexpr uint32_t kActRelu0To1 = 100;  // RELU_0_TO_1; never a fused activation
constexpr uint32_t kPaddingSame = 0, kPaddingValid = 1;

using Dims = std::vector<int64_t>;

constexpr size_t kAllFloat =
    ~size_t{0};  // LoadTensors: every input is floating point

// Constants at least this large go to the WeightSink; smaller ones stay
// literals so that MIGraphX can still fold them.
constexpr size_t kSharedWeightBytes = 16 * 1024;

// Reads an op option through a getter that an older host may not provide.
#define AMD_OPTION(ctx, getter, op, out) \
  (LITERT_ABI_HAS_API(ctx, 1, getter) && \
   (ctx)->getter(op, out) == kLiteRtStatusOk)

enum class Kind {
  kUnary,
  kBinary,
  kFullyConnected,
  kConv,
  kPool,
  kSoftmax,
  kReshape,
  kConcat,
  kReduce,
  kTranspose,
  kPad,
  kBatchMatmul,
  kSlice,
  kBroadcastTo,
  kDynUpdateSlice,
  kCast,
  kCompare,
  kLogicalAnd,
  kSelect,
  kReduceAll,
  kGatherNd,
  kEmbeddingLookup,
  kPack,
  kMath,
  kFloorDivMod,
  kAddN,
  kFill,
  kLiteral,
  kArgReduce,
  kCumsum,
  kTopK,
  kStridedSlice,
  kSplit,
  kTile,
  kReverse,
  kMirrorPad,
  kGather,
  kOneHot,
  kScatterNd,
  kSegment,
  kTransposeConv,
  kResize,
  kSpaceDepth,
  kSpaceBatch,
  kGatedDelta,
  kTrilInv,
  kBroadcastArgs,
  kAtan2,
  kIntBits,
  kBitcast,
  kMatrixDiag,
  kLrn,
  kDilate,
  kConv3d,
  kConv3dTranspose,
  kSparseToDense,
  kLiterals,
  kShlo,
  kNms,
  kComposite
};

// The quantization of a tensor: real = (q - zero_point) * scale. Per-tensor has
// one scale; per-channel one per index of `axis`; block-wise (along the last
// axis) one per `block` elements, laid out with the tensor's dims, the last
// divided by `block`.
struct Quant {
  std::vector<float> scales;  // empty: not quantized
  std::vector<int64_t> zero_points;
  int64_t axis = -1;
  int64_t block = 0;
  bool present() const { return !scales.empty(); }
  bool operator==(const Quant& o) const {
    return scales == o.scales && zero_points == o.zero_points &&
           axis == o.axis && block == o.block;
  }
};

// Everything the lowering needs about one op, validated once so that the
// partitioner and the lowerer cannot disagree about what is supported.
struct Plan {
  Kind kind = Kind::kUnary;
  const char* mgx_op =
      nullptr;  // kUnary (nullptr: activation only) and kBinary
  uint32_t activation = kActNone;
  std::vector<LiteRtTensor> inputs;
  LiteRtTensor output = nullptr;
  LiteRtElementType type = kLiteRtElementTypeFloat32;
  LiteRtElementType in_type =
      kLiteRtElementTypeFloat32;  // type of the data inputs (kCast, kCompare)
  Dims out;
  std::vector<Dims>
      in;  // dims of the data inputs; a rank-0 tensor is reported as [1]
  // Window ops work on NHWC tensors. pad is {top, left, bottom, right}.
  bool depthwise = false, average = false, has_bias = false, keep_dims = false;
  int64_t groups = 1;
  int64_t stride[2] = {1, 1}, dilation[2] = {1, 1}, window[2] = {1, 1},
          pad[4] = {0, 0, 0, 0};
  int64_t axis = 0;
  Dims axes;  // reduce axes, transpose permutation, or pad amounts {begin...,
              // end...}
  bool adj_x = false, adj_y = false;
  bool negate = false,
       or_equal = false;  // kCompare: not-equal, and less/greater-or-equal
  Dims starts;            // kSlice: begin offset per axis
  LiteRtOpCode code =
      kLiteRtOpCodeTflCustom;  // the TFLite op, for kinds that cover several
  std::string attrs;           // kUnary: attributes of mgx_op
  // Ops with several results (TOPK_V2, SPLIT, SPLIT_V, UNPACK); `output` and
  // `out` are the first.
  std::vector<LiteRtTensor> outputs;
  std::vector<Dims> outs;
  std::vector<LiteRtElementType> out_types;
  Dims sizes, steps;  // kStridedSlice: elements and step per axis; kSplit:
                      // length of each part
  std::vector<Dims> tables;  // kMirrorPad: the source index of every output
                             // position, per axis
  double value =
      0;  // kPad: PADV2's padding value; kSegment: the reduction's identity
  std::string bytes;  // kLiteral: the result's data
  LiteRtElementType index_type = kLiteRtElementTypeInt32;  // kScatterNd
  bool exclusive = false, reverse = false;                 // kCumsum
  bool approximate = false;                                // kMath: GELU
  bool l2 = false;                                         // kPool: L2 pooling
  bool align_corners = false, half_pixel = false, nearest = false;  // kResize
  int64_t mode = 0;            // kGatedDelta: 0 recurrent, 1 chunked
  bool has_valid_len = false;  // kGatedDelta
  // kComposite (odml.*). `attrs` is the composite name. `groups` is a gate
  // width or a conv length, `l2` is use_silu, `approximate` is has_v_norm,
  // `exclusive` selects a sigmoid output gate.
  double proportion = 1;
  int64_t heads = 0, kv_heads = 0, head_dim = 0;
  int64_t ts[4] = {2, 3, 2,
                   2};  // cache k/v time axes, then the update's k/v time axes
  double scale = 0, exponent = 0;  // kLrn: alpha and beta (value is the bias)
  std::vector<std::string> blobs;  // kLiterals: the data of each result
  // Element type and quantization of each data input and of each output (filled
  // by AddDataInput, LoadOutput and LoadOutputs).
  std::vector<LiteRtElementType> in_types;
  std::vector<Quant> in_q, out_q;
  // kLiteRtElementTypeNone: the op runs on the stored values. Otherwise it runs
  // in this floating point type: quantized inputs are dequantized, inputs of
  // the op's type converted, and results converted back or quantized
  // (ResolveCompute decides, LowerTyped applies it).
  LiteRtElementType compute = kLiteRtElementTypeNone;
};

size_t Elements(const Dims& d) {
  size_t n = 1;
  for (int64_t v : d) n *= static_cast<size_t>(v);
  return n;
}

std::string List(const Dims& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i)
    s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

// Element types a tensor may have, as a mask. kTypeFloat is fp32 and fp16. A
// quantized tensor (an integer tensor with quantization parameters) is
// kTypeQuant whatever its element type.
constexpr unsigned kTypeFloat = 1, kTypeInt32 = 2, kTypeInt64 = 4,
                   kTypeBool = 8;
constexpr unsigned kTypeBf16 = 16, kTypeF64 = 32, kTypeInt8 = 64,
                   kTypeUInt8 = 128, kTypeInt16 = 256, kTypeUInt16 = 512,
                   kTypeUInt32 = 1024, kTypeUInt64 = 2048, kTypeFp8 = 4096,
                   kTypeQuant = 8192;
constexpr unsigned kTypeReal = kTypeFloat | kTypeBf16 | kTypeF64;
constexpr unsigned kTypeSigned =
    kTypeInt8 | kTypeInt16 | kTypeInt32 | kTypeInt64;
constexpr unsigned kTypeInteger =
    kTypeSigned | kTypeUInt8 | kTypeUInt16 | kTypeUInt32 | kTypeUInt64;
constexpr unsigned kTypeAny =
    kTypeReal | kTypeInteger | kTypeBool | kTypeFp8 | kTypeQuant;

unsigned TypeBit(LiteRtElementType type) {
  switch (type) {
    case kLiteRtElementTypeFloat32:
    case kLiteRtElementTypeFloat16:
      return kTypeFloat;
    case kLiteRtElementTypeBFloat16:
      return kTypeBf16;
    case kLiteRtElementTypeFloat64:
      return kTypeF64;
    case kLiteRtElementTypeInt32:
      return kTypeInt32;
    case kLiteRtElementTypeInt64:
      return kTypeInt64;
    case kLiteRtElementTypeBool:
      return kTypeBool;
    case kLiteRtElementTypeInt8:
      return kTypeInt8;
    case kLiteRtElementTypeUInt8:
      return kTypeUInt8;
    case kLiteRtElementTypeInt16:
      return kTypeInt16;
    case kLiteRtElementTypeUInt16:
      return kTypeUInt16;
    case kLiteRtElementTypeUInt32:
      return kTypeUInt32;
    case kLiteRtElementTypeUInt64:
      return kTypeUInt64;
    case kLiteRtElementTypeFloat8E4M3FN:
    case kLiteRtElementTypeFloat8E5M2:
      return kTypeFp8;
    default:
      return 0;
  }
}

bool TypeAllowed(LiteRtElementType type, unsigned mask) {
  return (mask & TypeBit(type)) != 0;
}

bool IsIntegerType(LiteRtElementType type) {
  return (TypeBit(type) & kTypeInteger) != 0 || IsSubByteType(type);
}

bool IsRealType(LiteRtElementType type) {
  return (TypeBit(type) & kTypeReal) != 0;
}

// An integer tensor with quantization parameters.
bool IsQuantized(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                 LiteRtElementType type) {
  LiteRtQuantizationTypeId id = kLiteRtQuantizationNone;
  return IsIntegerType(type) &&
         LITERT_ABI_HAS_API(ctx, 1, get_quantization_type_id) &&
         ctx->get_quantization_type_id(tensor, &id) == kLiteRtStatusOk &&
         id != kLiteRtQuantizationNone;
}

bool ReadQuant(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
               const LiteRtRankedTensorType& type, Quant* q);

// A static tensor whose element type is in `mask`. A rank-0 tensor is reported
// as shape [1] when `scalar_ok`, which is how MIGraphX represents a scalar.
// int4 and uint4 tensors are accepted only as quantized constants whose last
// dim is even (they are unpacked along it).
bool TypedTensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                 bool scalar_ok, unsigned mask, LiteRtRankedTensorType* type) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  size_t n = 0;
  if (ctx->get_tensor_type_id(tensor, &id) != kLiteRtStatusOk ||
      id != kLiteRtRankedTensorType ||
      ctx->get_ranked_tensor_type(tensor, type) != kLiteRtStatusOk ||
      type->layout.has_strides) {
    return false;
  }
  const bool quantized = IsQuantized(ctx, tensor, type->element_type);
  if (!(mask & (quantized ? kTypeQuant : TypeBit(type->element_type))))
    return false;
  if (IsSubByteType(type->element_type)) {
    LiteRtWeights weights = nullptr;
    const void* data = nullptr;
    size_t size = 0, packed = 0;
    if (!quantized || type->layout.rank < 1 ||
        type->layout.dimensions[type->layout.rank - 1] % 2 != 0 ||
        !PackedByteSize(*type, &packed) ||
        ctx->get_tensor_weights(tensor, &weights) != kLiteRtStatusOk ||
        ctx->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk ||
        !data || size != packed) {
      return false;
    }
  }
  if (type->layout.rank == 0 && scalar_ok) {
    type->layout.rank = 1;
    type->layout.dimensions[0] = 1;
  }
  return type->layout.rank >= 1 && NumElements(*type, &n) && n > 0;
}

// A static int32 tensor: an index vector, or a program parameter that carries
// one.
bool Int32Tensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                 LiteRtRankedTensorType* type) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  size_t n = 0;
  return ctx->get_tensor_type_id(tensor, &id) == kLiteRtStatusOk &&
         id == kLiteRtRankedTensorType &&
         ctx->get_ranked_tensor_type(tensor, type) == kLiteRtStatusOk &&
         type->element_type == kLiteRtElementTypeInt32 &&
         !type->layout.has_strides && type->layout.rank >= 1 &&
         NumElements(*type, &n) && n > 0;
}

// What a program parameter or a constant operand may be: fp32/fp16, int32,
// int64 or bool.
bool ValueTensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                 LiteRtRankedTensorType* type) {
  return TypedTensor(ctx, tensor, true, kTypeAny, type);
}

Dims DimsOf(const LiteRtRankedTensorType& t) {
  return Dims(t.layout.dimensions, t.layout.dimensions + t.layout.rank);
}

// Checks the op's arity and loads its single output, whose type must be in
// `out_mask`.
bool LoadOutput(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t min_in,
                size_t max_in, bool scalar_ok, unsigned out_mask, Plan* p) {
  LiteRtParamIndex n_in = 0, n_out = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk ||
      ctx->get_num_op_outputs(op, &n_out) != kLiteRtStatusOk || n_out != 1 ||
      n_in < min_in || n_in > max_in) {
    return false;
  }
  LiteRtRankedTensorType out_type;
  p->out_q.assign(1, Quant());
  if (ctx->get_op_output(op, 0, &p->output) != kLiteRtStatusOk ||
      !TypedTensor(ctx, p->output, scalar_ok, out_mask, &out_type) ||
      !ReadQuant(ctx, p->output, out_type, &p->out_q[0])) {
    return false;
  }
  p->type = out_type.element_type;
  p->out = DimsOf(out_type);
  return true;
}

// Appends input `i` as a data input: its tensor goes to `inputs` and its dims
// to `in`. Data inputs must be added first and in order, since the lowering
// resolves the first in.size() inputs.
bool AddDataInput(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t i,
                  bool scalar_ok, unsigned mask, Plan* p,
                  LiteRtElementType* type = nullptr) {
  LiteRtTensor t = nullptr;
  LiteRtRankedTensorType t_type;
  Quant q;
  if (p->inputs.size() != i || p->in.size() != i ||
      ctx->get_op_input(op, i, &t) != kLiteRtStatusOk ||
      !TypedTensor(ctx, t, scalar_ok, mask, &t_type) ||
      !ReadQuant(ctx, t, t_type, &q)) {
    return false;
  }
  p->inputs.push_back(t);
  p->in.push_back(DimsOf(t_type));
  p->in_types.resize(i, kLiteRtElementTypeNone);
  p->in_q.resize(i);
  p->in_types.push_back(t_type.element_type);
  p->in_q.push_back(std::move(q));
  if (type) *type = t_type.element_type;
  return true;
}

// Appends the remaining inputs (constants that are read while planning, shape
// tensors, ...).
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

// Loads the output and the first `n_data` inputs, which must all share the
// output's type, in `mask`.
bool LoadTensors(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t min_in,
                 size_t max_in, size_t n_data, bool scalar_ok, Plan* p,
                 unsigned mask = kTypeFloat) {
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
  if (n_data == kAllFloat) n_data = n_in;
  if (n_data > n_in || !LoadOutput(ctx, op, min_in, max_in, scalar_ok, mask, p))
    return false;
  for (size_t i = 0; i < n_data; ++i) {
    LiteRtElementType type;
    // A quantized operand may differ in type: it is dequantized (e.g. the int8
    // weights of a float FULLY_CONNECTED, or an int32 bias).
    if (!AddDataInput(ctx, op, i, scalar_ok, mask, p, &type) ||
        (type != p->type && !p->in_q.back().present() &&
         !p->out_q[0].present())) {
      return false;
    }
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

bool FusedActivation(const LiteRtCompilerContext* ctx, LiteRtOp op,
                     LiteRtOpCode code, uint32_t* act) {
  *act = ~0u;
  bool ok = false;
  switch (code) {
    case kLiteRtOpCodeTflAdd:
      ok = AMD_OPTION(ctx, get_add_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflSub:
      ok = AMD_OPTION(ctx, get_sub_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflMul:
      ok = AMD_OPTION(ctx, get_mul_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflDiv:
      ok = AMD_OPTION(ctx, get_div_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflConv2d:
      ok = AMD_OPTION(ctx, get_conv_2d_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflDepthwiseConv2d:
      ok = AMD_OPTION(ctx, get_depthwise_conv_2d_fused_activation_option, op,
                      act);
      break;
    case kLiteRtOpCodeTflFullyConnected:
      ok =
          AMD_OPTION(ctx, get_fully_connected_fused_activation_option, op, act);
      break;
    case kLiteRtOpCodeTflAveragePool2d:
      ok =
          AMD_OPTION(ctx, get_average_pool_2d_fused_activation_option, op, act);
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
    default:
      return false;
  }
  return ok && (*act == kActNone || *act == kActRelu || *act == kActReluN1To1 ||
                *act == kActRelu6 || *act == kActTanh);
}

// Output size and explicit padding of one spatial axis, with TFLite SAME and
// VALID semantics.
bool ComputeWindow(uint32_t padding, int64_t in, int64_t kernel, int64_t stride,
                   int64_t dilation, int64_t expected_out, int64_t* begin,
                   int64_t* end) {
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

// Reads a small constant int32 or int64 tensor, e.g. the axes of a mean or the
// paddings of a pad.
bool ReadInts(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
              Dims* values) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  LiteRtRankedTensorType t;
  LiteRtWeights weights = nullptr;
  const void* data = nullptr;
  size_t size = 0, n = 0;
  if (ctx->get_tensor_type_id(tensor, &id) != kLiteRtStatusOk ||
      id != kLiteRtRankedTensorType ||
      ctx->get_ranked_tensor_type(tensor, &t) != kLiteRtStatusOk ||
      t.layout.rank < 1 || t.layout.rank > 2 || t.layout.has_strides ||
      !NumElements(t, &n) || n < 1 || n > 16 ||
      (t.element_type != kLiteRtElementTypeInt32 &&
       t.element_type != kLiteRtElementTypeInt64) ||
      ctx->get_tensor_weights(tensor, &weights) != kLiteRtStatusOk ||
      ctx->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk ||
      !data) {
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

// The constant data of a tensor of a supported element type; a rank-0 tensor
// has one element.
bool ConstantData(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                  LiteRtRankedTensorType* t, const void** data, size_t* n) {
  LiteRtTensorTypeId id = kLiteRtUnrankedTensorType;
  LiteRtWeights weights = nullptr;
  size_t size = 0;
  return ctx->get_tensor_type_id(tensor, &id) == kLiteRtStatusOk &&
         id == kLiteRtRankedTensorType &&
         ctx->get_ranked_tensor_type(tensor, t) == kLiteRtStatusOk &&
         !t->layout.has_strides && NumElements(*t, n) &&
         ElementByteSize(t->element_type) != 0 &&
         ctx->get_tensor_weights(tensor, &weights) == kLiteRtStatusOk &&
         ctx->get_weights_bytes(weights, data, &size) == kLiteRtStatusOk &&
         *data && size == *n * ElementByteSize(t->element_type);
}

float HalfValue(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16,
                 exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
  float f = 0.f;
  if (exp == 0) {
    f = std::ldexp(static_cast<float>(mant), -24);
  } else if (exp == 31) {
    f = mant ? std::numeric_limits<float>::quiet_NaN()
             : std::numeric_limits<float>::infinity();
  } else {
    f = std::ldexp(static_cast<float>(mant | 0x400),
                   static_cast<int>(exp) - 25);
  }
  return sign ? -f : f;
}

// Element `i` of `data`, an array of `type` (any type ElementByteSize knows
// except fp8).
bool Decode(LiteRtElementType type, const void* data, size_t i, double* v) {
  const char* p = static_cast<const char*>(data) + i * ElementByteSize(type);
  auto get = [&](auto x) {
    std::memcpy(&x, p, sizeof(x));
    *v = static_cast<double>(x);
    return true;
  };
  switch (type) {
    case kLiteRtElementTypeFloat32:
      return get(float());
    case kLiteRtElementTypeFloat64:
      return get(double());
    case kLiteRtElementTypeInt8:
      return get(int8_t());
    case kLiteRtElementTypeUInt8:
      return get(uint8_t());
    case kLiteRtElementTypeInt16:
      return get(int16_t());
    case kLiteRtElementTypeUInt16:
      return get(uint16_t());
    case kLiteRtElementTypeInt32:
      return get(int32_t());
    case kLiteRtElementTypeUInt32:
      return get(uint32_t());
    case kLiteRtElementTypeInt64:
      return get(int64_t());
    case kLiteRtElementTypeUInt64:
      return get(uint64_t());
    case kLiteRtElementTypeBool:
      *v = *p != 0;
      return true;
    case kLiteRtElementTypeFloat16: {
      uint16_t h;
      std::memcpy(&h, p, 2);
      *v = HalfValue(h);
      return true;
    }
    case kLiteRtElementTypeBFloat16: {
      uint16_t h;
      std::memcpy(&h, p, 2);
      const uint32_t bits = static_cast<uint32_t>(h) << 16;
      float f;
      std::memcpy(&f, &bits, 4);
      *v = f;
      return true;
    }
    default:
      return false;
  }
}

// A constant scalar (rank 0 or one element) of any type but fp8.
bool ReadScalar(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                double* v, LiteRtElementType* type = nullptr) {
  LiteRtRankedTensorType t;
  const void* data = nullptr;
  size_t n = 0;
  if (!ConstantData(ctx, tensor, &t, &data, &n) || n != 1 ||
      !Decode(t.element_type, data, 0, v))
    return false;
  if (type) *type = t.element_type;
  return true;
}

// Every element of a constant of any type but fp8.
bool ReadValues(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                std::vector<double>* values) {
  LiteRtRankedTensorType t;
  const void* data = nullptr;
  size_t n = 0;
  if (!ConstantData(ctx, tensor, &t, &data, &n)) return false;
  values->resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (!Decode(t.element_type, data, i, &(*values)[i])) return false;
  }
  return true;
}

// The range of an integer type's values.
void IntRange(LiteRtElementType type, double* lo, double* hi) {
  switch (type) {
    case kLiteRtElementTypeInt4:
      *lo = -8, *hi = 7;
      return;
    case kLiteRtElementTypeUInt4:
      *lo = 0, *hi = 15;
      return;
    case kLiteRtElementTypeInt8:
      *lo = -128, *hi = 127;
      return;
    case kLiteRtElementTypeUInt8:
      *lo = 0, *hi = 255;
      return;
    case kLiteRtElementTypeInt16:
      *lo = -32768, *hi = 32767;
      return;
    case kLiteRtElementTypeUInt16:
      *lo = 0, *hi = 65535;
      return;
    case kLiteRtElementTypeInt32:
      *lo = -2147483648.0, *hi = 2147483647.0;
      return;
    case kLiteRtElementTypeUInt32:
      *lo = 0, *hi = 4294967295.0;
      return;
    case kLiteRtElementTypeUInt64:
      *lo = 0, *hi = 18446744073709551615.0;
      return;
    default:
      *lo = -9223372036854775808.0, *hi = 9223372036854775807.0;
      return;
  }
}

bool ReadQuant(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
               const LiteRtRankedTensorType& type, Quant* q) {
  *q = Quant();
  if (!IsQuantized(ctx, tensor, type.element_type)) return true;
  LiteRtQuantizationTypeId id = kLiteRtQuantizationNone;
  const int64_t rank = static_cast<int64_t>(type.layout.rank);
  size_t n = 0;
  if (ctx->get_quantization_type_id(tensor, &id) != kLiteRtStatusOk ||
      !NumElements(type, &n))
    return false;
  switch (id) {
    case kLiteRtQuantizationPerTensor: {
      LiteRtQuantizationPerTensor t;
      if (!LITERT_ABI_HAS_API(ctx, 1, get_per_tensor_quantization) ||
          ctx->get_per_tensor_quantization(tensor, &t) != kLiteRtStatusOk) {
        return false;
      }
      q->scales = {t.scale};
      q->zero_points = {t.zero_point};
      break;
    }
    case kLiteRtQuantizationPerChannel: {
      LiteRtQuantizationPerChannel c;
      if (!LITERT_ABI_HAS_API(ctx, 1, get_per_channel_quantization) ||
          ctx->get_per_channel_quantization(tensor, &c) != kLiteRtStatusOk ||
          !c.scales || rank < 1 ||
          !NormalizeAxis(c.quantized_dimension, static_cast<size_t>(rank),
                         &q->axis) ||
          c.num_channels !=
              static_cast<uint64_t>(type.layout.dimensions[q->axis])) {
        return false;
      }
      q->scales.assign(c.scales, c.scales + c.num_channels);
      q->zero_points.assign(c.num_channels, 0);
      if (c.zero_points)
        q->zero_points.assign(c.zero_points, c.zero_points + c.num_channels);
      break;
    }
    case kLiteRtQuantizationBlockWise: {
      LiteRtQuantizationBlockWise b;
      std::vector<double> scales, zero_points;
      if (!LITERT_ABI_HAS_API(ctx, 1, get_block_wise_quantization) ||
          ctx->get_block_wise_quantization(tensor, &b) != kLiteRtStatusOk ||
          b.block_size < 1 || rank < 1 ||
          type.layout.dimensions[rank - 1] % b.block_size != 0 || !b.scales ||
          !ReadValues(ctx, b.scales, &scales) ||
          scales.size() != n / static_cast<size_t>(b.block_size) ||
          (b.zero_points && (!ReadValues(ctx, b.zero_points, &zero_points) ||
                             zero_points.size() != scales.size()))) {
        return false;
      }
      q->block = b.block_size;
      q->scales.assign(scales.begin(), scales.end());
      q->zero_points.assign(scales.size(), 0);
      for (size_t i = 0; i < zero_points.size(); ++i)
        q->zero_points[i] = static_cast<int64_t>(zero_points[i]);
      break;
    }
    default:
      return false;
  }
  double lo = 0, hi = 0;
  IntRange(type.element_type, &lo, &hi);
  for (size_t i = 0; i < q->scales.size(); ++i) {
    const double zp = static_cast<double>(q->zero_points[i]);
    // A block-wise weight has a zero scale where a whole block is zero (unused
    // vocabulary rows).
    const bool zero_ok = q->block > 0;
    if (!std::isfinite(q->scales[i]) || q->scales[i] < 0.f ||
        (q->scales[i] == 0.f && !zero_ok) || zp < lo || zp > hi) {
      return false;
    }
  }
  return true;
}

// A constant int32 or int64 axis of a rank-`rank` tensor, normalized to [0,
// rank).
bool ReadAxis(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
              size_t rank, int64_t* axis) {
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
  if (field == 0xff)
    return static_cast<uint16_t>(sign | 0x7c00 | (mant ? 0x200 : 0));
  const int32_t exp = static_cast<int32_t>(field) - 127 + 15;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00);
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exp),
                   rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
    uint32_t half = mant >> shift;
    if (rem > mid || (rem == mid && (half & 1))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) ++half;
  return static_cast<uint16_t>(half);
}

// bfloat16 bits of `v`, rounded to nearest even.
uint16_t Bf16Bits(float v) {
  uint32_t f;
  std::memcpy(&f, &v, 4);
  if ((f & 0x7fffffff) > 0x7f800000)
    return static_cast<uint16_t>((f >> 16) | 0x40);
  f += 0x7fff + ((f >> 16) & 1);
  return static_cast<uint16_t>(f >> 16);
}

// The bytes of `values` as elements of `type` (any type but fp8; integers wrap
// like a C cast).
std::string Encode(LiteRtElementType type, const std::vector<double>& values) {
  std::string out;
  for (double v : values) {
    char b[8] = {};
    size_t n = ElementByteSize(type);
    auto put = [&](auto x) { std::memcpy(b, &x, sizeof(x)); };
    switch (type) {
      case kLiteRtElementTypeFloat64:
        put(v);
        break;
      case kLiteRtElementTypeBFloat16:
        put(Bf16Bits(static_cast<float>(v)));
        break;
      case kLiteRtElementTypeInt8:
        put(static_cast<int8_t>(static_cast<int64_t>(v)));
        break;
      case kLiteRtElementTypeUInt8:
        put(static_cast<uint8_t>(static_cast<int64_t>(v)));
        break;
      case kLiteRtElementTypeInt16:
        put(static_cast<int16_t>(static_cast<int64_t>(v)));
        break;
      case kLiteRtElementTypeUInt16:
        put(static_cast<uint16_t>(static_cast<int64_t>(v)));
        break;
      case kLiteRtElementTypeUInt32:
        put(static_cast<uint32_t>(static_cast<int64_t>(v)));
        break;
      case kLiteRtElementTypeUInt64:
        put(v < 0 ? static_cast<uint64_t>(static_cast<int64_t>(v))
                  : static_cast<uint64_t>(v));
        break;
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
      default:
        b[0] = v != 0;
        n = 1;
        break;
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
  if (std::adjacent_find(axes->begin(), axes->end()) != axes->end())
    return false;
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

// Loads every output of an op with several results; the caller checks their
// types.
bool LoadOutputs(const LiteRtCompilerContext* ctx, LiteRtOp op, size_t min_in,
                 size_t max_in, bool scalar_ok, Plan* p) {
  LiteRtParamIndex n_in = 0, n_out = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk ||
      ctx->get_num_op_outputs(op, &n_out) != kLiteRtStatusOk || n_out < 1 ||
      n_out > 64 || n_in < min_in || n_in > max_in) {
    return false;
  }
  for (size_t j = 0; j < n_out; ++j) {
    LiteRtTensor t = nullptr;
    LiteRtRankedTensorType type;
    p->out_q.emplace_back();
    if (ctx->get_op_output(op, j, &t) != kLiteRtStatusOk ||
        !TypedTensor(ctx, t, scalar_ok, kTypeAny, &type) ||
        !ReadQuant(ctx, t, type, &p->out_q.back())) {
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
bool DeclaredDims(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                  Dims* dims) {
  LiteRtRankedTensorType t;
  if (ctx->get_ranked_tensor_type(tensor, &t) != kLiteRtStatusOk) return false;
  *dims = DimsOf(t);
  return true;
}

bool PlanUnary(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
               Plan* p) {
  p->kind = Kind::kUnary;
  switch (code) {
    case kLiteRtOpCodeTflRelu:
      p->mgx_op = "relu";
      break;
    case kLiteRtOpCodeTflLogistic:
      p->mgx_op = "sigmoid";
      break;
    case kLiteRtOpCodeTflTanh:
      p->mgx_op = "tanh";
      break;
    case kLiteRtOpCodeTflExp:
      p->mgx_op = "exp";
      break;
    case kLiteRtOpCodeTflLog:
      p->mgx_op = "log";
      break;
    case kLiteRtOpCodeTflSqrt:
      p->mgx_op = "sqrt";
      break;
    case kLiteRtOpCodeTflRsqrt:
      p->mgx_op = "rsqrt";
      break;
    case kLiteRtOpCodeTflNeg:
      p->mgx_op = "neg";
      break;
    case kLiteRtOpCodeTflAbs:
      p->mgx_op = "abs";
      break;
    case kLiteRtOpCodeTflSin:
      p->mgx_op = "sin";
      break;
    case kLiteRtOpCodeTflCos:
      p->mgx_op = "cos";
      break;
    case kLiteRtOpCodeTflRelu6:
      p->activation = kActRelu6;
      break;
    case kLiteRtOpCodeTflReluN1To1:
      p->activation = kActReluN1To1;
      break;
    case kLiteRtOpCodeTflRelu0To1:
      p->activation = kActRelu0To1;
      break;
    case kLiteRtOpCodeTflFloor:
      p->mgx_op = "floor";
      break;
    case kLiteRtOpCodeTflCeil:
      p->mgx_op = "ceil";
      break;
    case kLiteRtOpCodeTflRound:
      p->mgx_op = "nearbyint";
      break;  // half to even, as TFLite
    case kLiteRtOpCodeTflSign:
      p->mgx_op = "sign";
      break;
    case kLiteRtOpCodeTflElu:
      p->mgx_op = "elu";
      break;  // MIGraphX's default alpha 1 is TFLite's
    case kLiteRtOpCodeTflLogSoftmax:
      p->mgx_op = "logsoftmax";
      break;
    case kLiteRtOpCodeTflLeakyRelu: {
      float alpha = 0.f;
      if (!AMD_OPTION(ctx, get_leaky_relu_alpha_option, op, &alpha) ||
          !std::isfinite(alpha)) {
        return false;
      }
      p->mgx_op = "leaky_relu";
      p->attrs = "{alpha: " + Num(alpha) + "}";
      break;
    }
    default:
      return false;
  }
  const bool signed_ok = code == kLiteRtOpCodeTflNeg ||
                         code == kLiteRtOpCodeTflAbs ||
                         code == kLiteRtOpCodeTflSign;
  if (!LoadTensors(ctx, op, 1, 1, 1, false, p,
                   kTypeReal | kTypeQuant | (signed_ok ? kTypeSigned : 0)) ||
      p->in[0] != p->out) {
    return false;
  }
  if (code == kLiteRtOpCodeTflLogSoftmax)
    p->attrs = "{axis: " + std::to_string(p->out.size() - 1) + "}";
  return true;
}

// SQUARE, HARD_SWISH, GELU, L2_NORMALIZATION (over the last axis) and
// LOGICAL_NOT.
bool PlanMath(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
              Plan* p) {
  p->kind = Kind::kMath;
  p->code = code;
  unsigned mask = kTypeReal | kTypeQuant;
  if (code == kLiteRtOpCodeTflSquare) mask |= kTypeInteger;
  if (code == kLiteRtOpCodeTflLogicalNot) mask = kTypeBool;
  if (code == kLiteRtOpCodeTflGelu &&
      !AMD_OPTION(ctx, get_gelu_approximate_option, op, &p->approximate)) {
    return false;
  }
  return LoadTensors(ctx, op, 1, 1, 1, code == kLiteRtOpCodeTflLogicalNot, p,
                     mask) &&
         p->in[0] == p->out;
}

bool PlanBinary(const LiteRtCompilerContext* ctx, LiteRtOp op,
                LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kBinary;
  bool has_activation = true;
  switch (code) {
    case kLiteRtOpCodeTflAdd:
      p->mgx_op = "add";
      break;
    case kLiteRtOpCodeTflSub:
      p->mgx_op = "sub";
      break;
    case kLiteRtOpCodeTflMul:
      p->mgx_op = "mul";
      break;
    case kLiteRtOpCodeTflMaximum:
      p->mgx_op = "max";
      has_activation = false;
      break;
    case kLiteRtOpCodeTflMinimum:
      p->mgx_op = "min";
      has_activation = false;
      break;
    case kLiteRtOpCodeTflPow:
      p->mgx_op = "pow";
      has_activation = false;
      break;
    case kLiteRtOpCodeTflSquaredDifference:
      p->mgx_op = "sqdiff";
      has_activation = false;
      break;
    default:
      p->mgx_op = "div";
      break;
  }
  // int32 is supported for the operators that have the same result in integers
  // (TFLite's integer div truncates, so it is left out), without a fused
  // activation. This is index arithmetic.
  LiteRtTensor y = nullptr;
  LiteRtRankedTensorType y_type;
  if (ctx->get_op_output(op, 0, &y) != kLiteRtStatusOk ||
      ctx->get_ranked_tensor_type(y, &y_type) != kLiteRtStatusOk) {
    return false;
  }
  // Every integer type that is not quantized; a quantized op runs on
  // dequantized values.
  const bool integer = IsIntegerType(y_type.element_type) &&
                       !IsQuantized(ctx, y, y_type.element_type);
  if (integer && (code == kLiteRtOpCodeTflDiv || code == kLiteRtOpCodeTflPow ||
                  code == kLiteRtOpCodeTflSquaredDifference)) {
    return false;
  }
  return LoadTensors(ctx, op, 2, 2, 2, true, p,
                     integer ? kTypeInteger : kTypeReal | kTypeQuant) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out) &&
         (!has_activation || FusedActivation(ctx, op, code, &p->activation)) &&
         (!integer || p->activation == kActNone);
}

// PRELU: alpha broadcasts to the input's shape.
bool PlanPrelu(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBinary;
  p->mgx_op = "prelu";
  return LoadTensors(ctx, op, 2, 2, 2, false, p, kTypeReal | kTypeQuant) &&
         p->in[0] == p->out && Broadcastable(p->in[1], p->out);
}

// FLOOR_DIV and FLOOR_MOD over fp or int32, with numpy broadcasting.
bool PlanFloorDivMod(const LiteRtCompilerContext* ctx, LiteRtOp op,
                     LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kFloorDivMod;
  p->code = code;
  LiteRtTensor y = nullptr;
  LiteRtRankedTensorType y_type;
  if (ctx->get_op_output(op, 0, &y) != kLiteRtStatusOk ||
      ctx->get_ranked_tensor_type(y, &y_type) != kLiteRtStatusOk) {
    return false;
  }
  const bool integer = IsIntegerType(y_type.element_type) &&
                       !IsQuantized(ctx, y, y_type.element_type);
  return LoadTensors(ctx, op, 2, 2, 2, true, p,
                     integer ? kTypeInteger : kTypeReal | kTypeQuant) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

bool PlanAddN(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kAddN;
  if (!LoadTensors(ctx, op, 2, 32, kAllFloat, false, p,
                   kTypeReal | kTypeQuant | kTypeInteger))
    return false;
  for (const Dims& d : p->in) {
    if (d != p->out) return false;
  }
  return true;
}

// ZEROS_LIKE, and FILL (the dims operand is not read: the output's static shape
// is the result's).
bool PlanFill(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
              Plan* p) {
  p->kind = Kind::kFill;
  p->code = code;
  if (code == kLiteRtOpCodeTflZerosLike) {
    return LoadTensors(ctx, op, 1, 1, 1, true, p, kTypeAny) &&
           p->in[0] == p->out;
  }
  LiteRtElementType value = kLiteRtElementTypeFloat32;
  return LoadOutput(ctx, op, 2, 2, true, kTypeAny, p) &&
         AddDataInput(ctx, op, 0, false, kTypeInt32 | kTypeInt64, p) &&
         AddDataInput(ctx, op, 1, true, kTypeAny, p, &value) &&
         value == p->type && p->in[1] == Dims{1};
}

// SHAPE: the input's static dims as an int32 or int64 vector.
bool PlanShape(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiteral;
  LiteRtTensor x = nullptr;
  LiteRtRankedTensorType x_type;
  if (!LoadOutput(ctx, op, 1, 1, false, kTypeInt32 | kTypeInt64, p) ||
      ctx->get_op_input(op, 0, &x) != kLiteRtStatusOk ||
      !TypedTensor(ctx, x, false, kTypeAny, &x_type) ||
      p->out != Dims{static_cast<int64_t>(x_type.layout.rank)}) {
    return false;
  }
  const Dims dims = DimsOf(x_type);
  p->bytes = Encode(p->type, std::vector<double>(dims.begin(), dims.end()));
  return AddOtherInputs(ctx, op, p);
}

// RANGE with constant start, limit and delta; the values accumulate as TFLite's
// kernel does.
bool PlanRange(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiteral;
  if (!LoadOutput(ctx, op, 3, 3, false, kTypeFloat | kTypeInt32, p) ||
      p->type == kLiteRtElementTypeFloat16 || p->out.size() != 1 ||
      !AddOtherInputs(ctx, op, p)) {
    return false;
  }
  double v[3];
  for (size_t i = 0; i < 3; ++i) {
    LiteRtElementType type;
    if (!ReadScalar(ctx, p->inputs[i], &v[i], &type) || type != p->type)
      return false;
  }
  const double start = v[0], limit = v[1], delta = v[2];
  if (delta == 0) return false;
  std::vector<double> values;
  if (p->type == kLiteRtElementTypeInt32) {
    const int64_t size = (static_cast<int64_t>(std::fabs(limit - start)) +
                          static_cast<int64_t>(std::fabs(delta)) - 1) /
                         static_cast<int64_t>(std::fabs(delta));
    if ((limit - start) * delta < 0 || size != p->out[0]) return false;
    for (int64_t k = 0; k < size; ++k)
      values.push_back(start + static_cast<double>(k) * delta);
  } else {
    const float fs = static_cast<float>(start), fl = static_cast<float>(limit),
                fd = static_cast<float>(delta);
    const double size = std::ceil(std::fabs((fl - fs) / fd));
    if ((fl - fs) * fd < 0 || size != static_cast<double>(p->out[0]))
      return false;
    float value = fs;
    for (int64_t k = 0; k < p->out[0]; ++k, value += fd)
      values.push_back(value);
  }
  p->bytes = Encode(p->type, values);
  return true;
}

bool PlanFullyConnected(const LiteRtCompilerContext* ctx, LiteRtOp op,
                        Plan* p) {
  p->kind = Kind::kFullyConnected;
  uint32_t format = ~0u;
  bool keep = false;
  if (!LoadTensors(ctx, op, 2, 3, kAllFloat, false, p,
                   kTypeReal | kTypeQuant) ||
      !FusedActivation(ctx, op, kLiteRtOpCodeTflFullyConnected,
                       &p->activation) ||
      !AMD_OPTION(ctx, get_fully_connected_weights_format_option, op,
                  &format) ||
      format != 0 ||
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

bool PlanConv(const LiteRtCompilerContext* ctx, LiteRtOp op, bool depthwise,
              Plan* p) {
  p->kind = Kind::kConv;
  p->depthwise = depthwise;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0, dw = 0, dh = 0, multiplier = 1;
  const LiteRtOpCode code =
      depthwise ? kLiteRtOpCodeTflDepthwiseConv2d : kLiteRtOpCodeTflConv2d;
  const bool options =
      depthwise
          ? (AMD_OPTION(ctx, get_depthwise_conv_2d_padding_option, op,
                        &padding) &&
             AMD_OPTION(ctx, get_depthwise_conv_2d_stride_w_option, op, &sw) &&
             AMD_OPTION(ctx, get_depthwise_conv_2d_stride_h_option, op, &sh) &&
             AMD_OPTION(ctx, get_depthwise_conv_2d_dilation_w_option, op,
                        &dw) &&
             AMD_OPTION(ctx, get_depthwise_conv_2d_dilation_h_option, op,
                        &dh) &&
             AMD_OPTION(ctx, get_depthwise_conv_2d_depth_multiplier_option, op,
                        &multiplier))
          : (AMD_OPTION(ctx, get_conv_2d_padding_option, op, &padding) &&
             AMD_OPTION(ctx, get_conv_2d_stride_w_option, op, &sw) &&
             AMD_OPTION(ctx, get_conv_2d_stride_h_option, op, &sh) &&
             AMD_OPTION(ctx, get_conv_2d_dilation_w_option, op, &dw) &&
             AMD_OPTION(ctx, get_conv_2d_dilation_h_option, op, &dh));
  if (!options ||
      !LoadTensors(ctx, op, 2, 3, kAllFloat, false, p,
                   kTypeReal | kTypeQuant) ||
      !FusedActivation(ctx, op, code, &p->activation)) {
    return false;
  }
  const Dims &x = p->in[0], &w = p->in[1];
  if (x.size() != 4 || w.size() != 4 || p->out.size() != 4 || p->out[0] != x[0])
    return false;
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
  p->stride[0] = sh, p->stride[1] = sw, p->dilation[0] = dh,
  p->dilation[1] = dw;
  return ComputeWindow(padding, x[1], w[1], sh, dh, p->out[1], &p->pad[0],
                       &p->pad[2]) &&
         ComputeWindow(padding, x[2], w[2], sw, dw, p->out[2], &p->pad[1],
                       &p->pad[3]);
}

// AVERAGE_POOL_2D, MAX_POOL_2D, and L2_POOL_2D (the root of the average of the
// squares).
bool PlanPool(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
              Plan* p) {
  p->kind = Kind::kPool;
  p->average = code != kLiteRtOpCodeTflMaxPool2d;
  p->l2 = code == kLiteRtOpCodeTflL2Pool2d;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0, fw = 0, fh = 0;
  bool options = false;
  switch (code) {
    case kLiteRtOpCodeTflAveragePool2d:
      options =
          AMD_OPTION(ctx, get_average_pool_2d_padding_option, op, &padding) &&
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
  if (!options ||
      !LoadTensors(ctx, op, 1, 1, 1, false, p, kTypeReal | kTypeQuant) ||
      !FusedActivation(ctx, op, code, &p->activation)) {
    return false;
  }
  const Dims& x = p->in[0];
  if (x.size() != 4 || p->out.size() != 4 || p->out[0] != x[0] ||
      p->out[3] != x[3])
    return false;
  p->stride[0] = sh, p->stride[1] = sw, p->window[0] = fh, p->window[1] = fw;
  return ComputeWindow(padding, x[1], fh, sh, 1, p->out[1], &p->pad[0],
                       &p->pad[2]) &&
         ComputeWindow(padding, x[2], fw, sw, 1, p->out[2], &p->pad[1],
                       &p->pad[3]);
}

bool PlanSoftmax(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kSoftmax;
  float beta = 0.f;
  if (!LoadTensors(ctx, op, 1, 1, 1, false, p, kTypeReal | kTypeQuant) ||
      p->in[0] != p->out ||
      !AMD_OPTION(ctx, get_softmax_beta_option, op, &beta) || beta != 1.0f) {
    return false;
  }
  p->axis = static_cast<int64_t>(p->out.size()) -
            1;  // TFLite normalizes the last axis
  return true;
}

bool PlanReshape(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kReshape;
  // Any element type: this is how index and mask tensors are reshaped. Scalars
  // are allowed.
  return LoadTensors(ctx, op, 1, 2, 1, true, p, kTypeAny) &&
         Elements(p->in[0]) == Elements(p->out);
}

bool PlanConcat(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kConcat;
  int32_t axis = 0;
  if (!LoadTensors(ctx, op, 1, 32, kAllFloat, false, p, kTypeAny) ||
      !FusedActivation(ctx, op, kLiteRtOpCodeTflConcatenation,
                       &p->activation) ||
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

// MEAN, SUM, REDUCE_MAX, REDUCE_MIN and REDUCE_PROD over constant axes. The
// host has no keep_dims getter for REDUCE_PROD; there it is read from the
// output's rank.
bool PlanReduce(const LiteRtCompilerContext* ctx, LiteRtOp op,
                LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kReduce;
  bool keep = false, keep_option = true;
  unsigned mask = kTypeReal | kTypeQuant | kTypeInteger;
  switch (code) {
    case kLiteRtOpCodeTflMean:
      p->mgx_op = "reduce_mean";
      mask = kTypeReal | kTypeQuant;
      keep_option = AMD_OPTION(ctx, get_mean_keep_dims_option, op, &keep);
      break;
    case kLiteRtOpCodeTflSum:
      p->mgx_op = "reduce_sum";
      mask = kTypeReal | kTypeQuant | kTypeInt32 | kTypeInt64;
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
    default:
      p->mgx_op = "reduce_prod";
      break;
  }
  Dims axes, expected;
  // A full reduction without keep_dims gives a scalar, which the lowering holds
  // as shape [1].
  if (!LoadTensors(ctx, op, 2, 2, 1, true, p, mask) ||
      !ReadInts(ctx, p->inputs[1], &axes) || !keep_option) {
    return false;
  }
  if (code == kLiteRtOpCodeTflReduceProd)
    keep = p->out.size() == p->in[0].size();
  if (!ReduceDims(p->in[0], keep, &axes, &expected)) return false;
  p->axes = axes;
  p->keep_dims = keep;
  if (expected.empty()) return p->out == Dims{1};
  return p->out == expected;
}

bool PlanTranspose(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTranspose;
  Dims perm;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeAny) ||
      !ReadInts(ctx, p->inputs[1], &perm))
    return false;
  const size_t rank = p->in[0].size();
  if (rank < 2 || perm.size() != rank || p->out.size() != rank) return false;
  std::vector<bool> seen(rank, false);
  for (size_t i = 0; i < rank; ++i) {
    if (perm[i] < 0 || perm[i] >= static_cast<int64_t>(rank) || seen[perm[i]])
      return false;
    seen[perm[i]] = true;
    if (p->out[i] != p->in[0][perm[i]]) return false;
  }
  p->axes = perm;
  return true;
}

// The paddings tensor is [rank, 2] of (begin, end) per axis; MIGraphX wants
// {begins..., ends...}. PADV2's value is a constant scalar, and it also pads
// int32 tensors.
bool PlanPad(const LiteRtCompilerContext* ctx, LiteRtOp op, bool v2, Plan* p) {
  p->kind = Kind::kPad;
  p->code = v2 ? kLiteRtOpCodeTflPadv2 : kLiteRtOpCodeTflPad;
  Dims pads;
  if (!LoadTensors(ctx, op, v2 ? 3 : 2, v2 ? 3 : 2, 1, false, p, kTypeAny) ||
      !ReadInts(ctx, p->inputs[1], &pads)) {
    return false;
  }
  LiteRtElementType value_type;
  if (v2 && (!ReadScalar(ctx, p->inputs[2], &p->value, &value_type) ||
             value_type != p->type || !std::isfinite(p->value))) {
    return false;
  }
  const size_t rank = p->in[0].size();
  if (pads.size() != 2 * rank || p->out.size() != rank) return false;
  p->axes.assign(2 * rank, 0);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t begin = pads[2 * i], end = pads[2 * i + 1];
    if (begin < 0 || end < 0 || p->out[i] != p->in[0][i] + begin + end)
      return false;
    p->axes[i] = begin;
    p->axes[rank + i] = end;
  }
  return true;
}

// MIGraphX's dot has no batch broadcasting, so both operands need the same
// leading dims.
bool PlanBatchMatmul(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBatchMatmul;
  if (!LoadTensors(ctx, op, 2, 2, kAllFloat, false, p,
                   kTypeReal | kTypeQuant) ||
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
  const int64_t m = p->adj_x ? x[rank - 1] : x[rank - 2],
                k = p->adj_x ? x[rank - 2] : x[rank - 1];
  const int64_t k2 = p->adj_y ? y[rank - 1] : y[rank - 2],
                n = p->adj_y ? y[rank - 2] : y[rank - 1];
  return k == k2 && p->out[rank - 2] == m && p->out[rank - 1] == n;
}

// begin/size are constants; a size of -1 keeps the rest of the axis.
bool PlanSlice(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kSlice;
  Dims begin, size;
  if (!LoadTensors(ctx, op, 3, 3, 1, false, p, kTypeAny) ||
      !ReadInts(ctx, p->inputs[1], &begin) ||
      !ReadInts(ctx, p->inputs[2], &size)) {
    return false;
  }
  const Dims& x = p->in[0];
  const size_t rank = x.size();
  if (begin.size() != rank || size.size() != rank || p->out.size() != rank)
    return false;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t len = size[i] < 0 ? x[i] - begin[i] : size[i];
    if (begin[i] < 0 || len < 1 || begin[i] + len > x[i] || len != p->out[i])
      return false;
  }
  p->starts = begin;
  return true;
}

bool PlanBroadcastTo(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBroadcastTo;
  Dims shape;
  return LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeAny) &&
         ReadInts(ctx, p->inputs[1], &shape) && shape == p->out &&
         Broadcastable(p->in[0], p->out);
}

// The start vector may be a runtime tensor. Only one axis may be partially
// updated (the KV-cache pattern), so the offsets of the other axes are always 0
// and only start[axis] is read.
bool PlanDynamicUpdateSlice(const LiteRtCompilerContext* ctx, LiteRtOp op,
                            Plan* p) {
  p->kind = Kind::kDynUpdateSlice;
  if (!LoadTensors(ctx, op, 3, 3, 2, false, p, kTypeAny)) return false;
  const Dims &x = p->in[0], &u = p->in[1];
  const size_t rank = x.size();
  LiteRtRankedTensorType start;
  if (u.size() != rank || p->out != x ||
      !Int32Tensor(ctx, p->inputs[2], &start) ||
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
         AddDataInput(ctx, op, 0, true, kTypeAny, p, &p->in_type) &&
         p->in_type != p->type && p->in[0] == p->out;
}

// LESS, GREATER, EQUAL, NOT_EQUAL, LESS_EQUAL and GREATER_EQUAL over fp, int32
// and int64, with numpy broadcasting. The result is bool.
bool PlanCompare(const LiteRtCompilerContext* ctx, LiteRtOp op,
                 LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kCompare;
  switch (code) {
    case kLiteRtOpCodeTflLess:
      p->mgx_op = "less";
      break;
    case kLiteRtOpCodeTflGreater:
      p->mgx_op = "greater";
      break;
    case kLiteRtOpCodeTflEqual:
      p->mgx_op = "equal";
      break;
    case kLiteRtOpCodeTflNotEqual:
      p->mgx_op = "equal";
      p->negate = true;
      break;
    case kLiteRtOpCodeTflLessEqual:
      p->mgx_op = "less";
      p->or_equal = true;
      break;
    default:
      p->mgx_op = "greater";
      p->or_equal = true;
      break;  // kLiteRtOpCodeTflGreaterEqual
  }
  const unsigned kNumeric =
      kTypeReal | kTypeInteger | kTypeQuant |
      (code == kLiteRtOpCodeTflEqual || code == kLiteRtOpCodeTflNotEqual
           ? kTypeBool
           : 0);
  LiteRtElementType b = kLiteRtElementTypeFloat32;
  if (!LoadOutput(ctx, op, 2, 2, true, kTypeBool, p) ||
      !AddDataInput(ctx, op, 0, true, kNumeric, p, &p->in_type) ||
      !AddDataInput(ctx, op, 1, true, kNumeric, p, &b) || b != p->in_type) {
    return false;
  }
  return Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

// LOGICAL_AND and LOGICAL_OR.
bool PlanLogical(const LiteRtCompilerContext* ctx, LiteRtOp op,
                 LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kLogicalAnd;
  p->mgx_op = code == kLiteRtOpCodeTflLogicalOr ? "logical_or" : "logical_and";
  return LoadTensors(ctx, op, 2, 2, 2, true, p, kTypeBool) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

// SELECT and SELECT_V2: bool condition, fp or int32 values. TFLite's SELECT
// with a vector condition picks whole rows, so it must have the output's shape;
// SELECT_V2 broadcasts.
bool PlanSelect(const LiteRtCompilerContext* ctx, LiteRtOp op, bool v2,
                Plan* p) {
  p->kind = Kind::kSelect;
  constexpr unsigned kValues = kTypeAny;
  LiteRtElementType x = kLiteRtElementTypeFloat32,
                    y = kLiteRtElementTypeFloat32;
  if (!LoadOutput(ctx, op, 3, 3, true, kValues, p) ||
      !AddDataInput(ctx, op, 0, true, kTypeBool, p) ||
      !AddDataInput(ctx, op, 1, true, kValues, p, &x) ||
      !AddDataInput(ctx, op, 2, true, kValues, p, &y) || x != p->type ||
      y != p->type) {
    return false;
  }
  for (const Dims& d : p->in) {
    if (v2 ? !Broadcastable(d, p->out) : d != p->out) return false;
  }
  return true;
}

// REDUCE_ALL and REDUCE_ANY of a bool tensor over constant axes.
bool PlanReduceAll(const LiteRtCompilerContext* ctx, LiteRtOp op, bool any,
                   Plan* p) {
  p->kind = Kind::kReduceAll;
  p->mgx_op = any ? "reduce_max" : "reduce_min";
  bool keep = false;
  Dims axes, expected;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeBool) ||
      !(any ? AMD_OPTION(ctx, get_reduce_any_keep_dims_option, op, &keep)
            : AMD_OPTION(ctx, get_reduce_all_keep_dims_option, op, &keep)) ||
      !ReadInts(ctx, p->inputs[1], &axes) ||
      !ReduceDims(p->in[0], keep, &axes, &expected)) {
    return false;
  }
  p->axes = axes;
  p->keep_dims = keep;
  return !expected.empty() && p->out == expected;
}

// GATHER_ND: the last dimension of the (int32 or int64) indices indexes the
// first dims of params.
bool PlanGatherNd(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kGatherNd;
  constexpr unsigned kMovable = kTypeAny;
  if (!LoadOutput(ctx, op, 2, 2, false, kMovable, p) ||
      !AddDataInput(ctx, op, 0, false, kMovable, p, &p->in_type) ||
      p->in_type != p->type ||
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

// EMBEDDING_LOOKUP: rows of the table (input 1) selected by the int32 ids
// (input 0).
bool PlanEmbeddingLookup(const LiteRtCompilerContext* ctx, LiteRtOp op,
                         Plan* p) {
  p->kind = Kind::kEmbeddingLookup;
  // A quantized table with a float result is the hybrid lookup: the gathered
  // rows are dequantized.
  if (!LoadOutput(ctx, op, 2, 2, false, kTypeReal | kTypeQuant, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeInt32, p) ||
      !AddDataInput(ctx, op, 1, false, kTypeReal | kTypeQuant, p,
                    &p->in_type) ||
      (p->in_type != p->type && !p->in_q[1].present())) {
    return false;
  }
  const Dims &ids = p->in[0], &table = p->in[1];
  if (table.size() < 2) return false;
  Dims expected = ids;
  expected.insert(expected.end(), table.begin() + 1, table.end());
  return expected == p->out;
}

// PACK: each input gets a new axis of size 1 and the results are concatenated.
// Rank-0 inputs (the scalars of a shape vector) are supported.
bool PlanPack(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kPack;
  int32_t axis = 0, values_count = 0;
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk || n_in < 1 ||
      n_in > 32 || !AMD_OPTION(ctx, get_pack_axis_option, op, &axis) ||
      !AMD_OPTION(ctx, get_pack_values_count_option, op, &values_count) ||
      values_count != static_cast<int32_t>(n_in) ||
      !LoadOutput(ctx, op, 1, 32, false, kTypeAny, p)) {
    return false;
  }
  const int64_t rank = static_cast<int64_t>(p->out.size());
  p->axis = axis < 0 ? axis + rank : axis;
  if (p->axis < 0 || p->axis >= rank ||
      p->out[p->axis] != static_cast<int64_t>(n_in))
    return false;
  Dims expected = p->out;
  expected.erase(expected.begin() + p->axis);
  for (size_t i = 0; i < n_in; ++i) {
    LiteRtElementType type;
    if (!AddDataInput(ctx, op, i, true, kTypeAny, p, &type) ||
        type != p->type) {
      return false;
    }
    // A scalar is [1] here, which is also the shape of a one-element part of a
    // vector output.
    if (!(expected.empty() ? p->in[i] == Dims{1} : p->in[i] == expected))
      return false;
  }
  p->axes = expected;  // the part's dims: empty for scalars
  return true;
}

// ARG_MAX and ARG_MIN over a constant axis; the result is int32 or int64.
bool PlanArgReduce(const LiteRtCompilerContext* ctx, LiteRtOp op,
                   LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kArgReduce;
  p->mgx_op = code == kLiteRtOpCodeTflArgMax ? "argmax" : "argmin";
  if (!LoadOutput(ctx, op, 2, 2, true, kTypeInt32 | kTypeInt64, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeReal | kTypeInteger | kTypeQuant, p,
                    &p->in_type) ||
      !AddOtherInputs(ctx, op, p) ||
      !ReadAxis(ctx, p->inputs[1], p->in[0].size(), &p->axis)) {
    return false;
  }
  Dims expected = p->in[0];
  expected.erase(expected.begin() + p->axis);
  if (expected.empty()) expected = {1};
  return expected == p->out;
}

bool PlanCumsum(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kCumsum;
  return LoadTensors(ctx, op, 2, 2, 1, false, p,
                     kTypeReal | kTypeInt32 | kTypeInt64) &&
         p->in[0] == p->out &&
         ReadAxis(ctx, p->inputs[1], p->out.size(), &p->axis) &&
         AMD_OPTION(ctx, get_cumsum_exclusive_option, op, &p->exclusive) &&
         AMD_OPTION(ctx, get_cumsum_reverse_option, op, &p->reverse);
}

// TOPK_V2 over the last axis with a constant k: values and int32 (or int64)
// indices.
bool PlanTopK(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTopK;
  double k = 0;
  LiteRtElementType k_type;
  if (!LoadOutputs(ctx, op, 2, 2, false, p) || p->outputs.size() != 2 ||
      !AddDataInput(ctx, op, 0, false, kTypeReal | kTypeInteger | kTypeQuant, p,
                    &p->in_type) ||
      p->in_type != p->type ||
      !TypeAllowed(p->out_types[1], kTypeInt32 | kTypeInt64) ||
      !AddOtherInputs(ctx, op, p) ||
      !ReadScalar(ctx, p->inputs[1], &k, &k_type) ||
      !TypeAllowed(k_type, kTypeInt32 | kTypeInt64) || k < 1 ||
      k > p->in[0].back()) {
    return false;
  }
  Dims expected = p->in[0];
  expected.back() = static_cast<int64_t>(k);
  return p->outs[0] == expected && p->outs[1] == expected;
}

// STRIDED_SLICE with constant begin, end and strides, and the begin, end and
// shrink-axis masks.
bool PlanStridedSlice(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kStridedSlice;
  int32_t begin_mask = 0, end_mask = 0, shrink_mask = 0, ellipsis_mask = 0,
          new_axis_mask = 0;
  bool offset = false;
  if (!AMD_OPTION(ctx, get_strided_slice_begin_mask_option, op, &begin_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_end_mask_option, op, &end_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_shrink_axis_mask_option, op,
                  &shrink_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_ellipsis_mask_option, op,
                  &ellipsis_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_new_axis_mask_option, op,
                  &new_axis_mask) ||
      !AMD_OPTION(ctx, get_strided_slice_offset_option, op, &offset) ||
      ellipsis_mask != 0 || new_axis_mask != 0 || offset) {
    return false;
  }
  Dims begin, end, strides;
  if (!LoadOutput(ctx, op, 4, 4, true, kTypeAny, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeAny, p, &p->in_type) ||
      p->in_type != p->type || !AddOtherInputs(ctx, op, p) ||
      !ReadInts(ctx, p->inputs[1], &begin) ||
      !ReadInts(ctx, p->inputs[2], &end) ||
      !ReadInts(ctx, p->inputs[3], &strides)) {
    return false;
  }
  const size_t rank = p->in[0].size();
  if (begin.size() != rank || end.size() != rank || strides.size() != rank)
    return false;
  Dims expected;
  for (size_t d = 0; d < rank; ++d) {
    const int64_t dim = p->in[0][d], s = strides[d];
    int64_t start = 0, count = 1;
    if (s == 0) return false;
    if ((shrink_mask >> d) & 1) {
      start = begin[d] < 0 ? begin[d] + dim : begin[d];
      if (start < 0 || start >= dim) return false;
    } else {
      auto clamp = [](int64_t v, int64_t lo, int64_t hi) {
        return std::min(std::max(v, lo), hi);
      };
      const bool begin_masked = (begin_mask >> d) & 1,
                 end_masked = (end_mask >> d) & 1;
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

// SPLIT (axis, value), SPLIT_V (value, sizes, axis) and UNPACK: slices along a
// constant axis.
bool PlanSplit(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
               Plan* p) {
  p->kind = Kind::kSplit;
  p->code = code;
  const size_t data = code == kLiteRtOpCodeTflSplit ? 1 : 0;
  int32_t num = 0, axis = 0;
  const bool unpack = code == kLiteRtOpCodeTflUnpack;
  bool options = false;
  switch (code) {
    case kLiteRtOpCodeTflSplit:
      options = AMD_OPTION(ctx, get_split_num_splits_option, op, &num);
      break;
    case kLiteRtOpCodeTflSplitV:
      options = AMD_OPTION(ctx, get_split_v_num_splits_option, op, &num);
      break;
    default:
      options = AMD_OPTION(ctx, get_unpack_num_option, op, &num) &&
                AMD_OPTION(ctx, get_unpack_axis_option, op, &axis);
      break;
  }
  const size_t n_in = unpack ? 1 : code == kLiteRtOpCodeTflSplit ? 2 : 3;
  if (!options || !LoadOutputs(ctx, op, n_in, n_in, unpack, p) ||
      num != static_cast<int32_t>(p->outputs.size()) ||
      (data == 1 && !AddDataInput(ctx, op, 0, true, kTypeInt32, p)) ||
      !AddDataInput(ctx, op, data, false, kTypeAny, p, &p->in_type) ||
      !AddOtherInputs(ctx, op, p)) {
    return false;
  }
  const Dims& x = p->in[data];
  const bool axis_ok =
      unpack ? NormalizeAxis(axis, x.size(), &p->axis)
             : ReadAxis(ctx, p->inputs[code == kLiteRtOpCodeTflSplit ? 0 : 2],
                        x.size(), &p->axis);
  if (!axis_ok) return false;
  const int64_t dim = x[p->axis];
  Dims sizes;
  if (code == kLiteRtOpCodeTflSplitV && (!ReadInts(ctx, p->inputs[1], &sizes) ||
                                         sizes.size() != p->outputs.size())) {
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
      if (code == kLiteRtOpCodeTflSplitV && sizes[i] != -1 && sizes[i] != len)
        return false;
      expected[p->axis] = len;
    }
    if (p->out_types[i] != p->in_type || p->outs[i] != expected || len < 1)
      return false;
    p->starts.push_back(start);
    p->sizes.push_back(len);
    start += len;
  }
  return start == dim;
}

bool PlanTile(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTile;
  Dims multiples;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeAny) ||
      !ReadInts(ctx, p->inputs[1], &multiples) ||
      multiples.size() != p->in[0].size() ||
      p->out.size() != multiples.size()) {
    return false;
  }
  for (size_t d = 0; d < multiples.size(); ++d) {
    if (multiples[d] < 1 || p->out[d] != p->in[0][d] * multiples[d])
      return false;
  }
  p->axes = multiples;
  return true;
}

// REVERSE_V2 over constant axes.
bool PlanReverse(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kReverse;
  Dims axes;
  if (!LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeAny) ||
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

// MIRROR_PAD, REFLECT (0) or SYMMETRIC (1), with constant paddings: a gather
// per padded axis.
bool PlanMirrorPad(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kMirrorPad;
  uint32_t mode = ~0u;
  Dims pads;
  if (!AMD_OPTION(ctx, get_mirror_pad_mode_option, op, &mode) || mode > 1 ||
      !LoadTensors(ctx, op, 2, 2, 1, false, p, kTypeAny) ||
      !ReadInts(ctx, p->inputs[1], &pads)) {
    return false;
  }
  const bool reflect = mode == 0;
  const size_t rank = p->in[0].size();
  if (pads.size() != 2 * rank || p->out.size() != rank) return false;
  p->tables.resize(rank);
  for (size_t d = 0; d < rank; ++d) {
    const int64_t n = p->in[0][d], before = pads[2 * d],
                  after = pads[2 * d + 1];
    if (before < 0 || after < 0 || p->out[d] != n + before + after)
      return false;
    if (before == 0 && after == 0) continue;
    if (reflect ? (n < 2 || before >= n || after >= n)
                : (before > n || after > n))
      return false;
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
      !AMD_OPTION(ctx, get_gather_batch_dims_option, op, &batch_dims) ||
      batch_dims != 0 || !LoadOutput(ctx, op, 2, 2, true, kTypeAny, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeAny, p, &p->in_type) ||
      p->in_type != p->type ||
      !AddDataInput(ctx, op, 1, true, kTypeInt32 | kTypeInt64, p) ||
      !DeclaredDims(ctx, p->inputs[1], &indices) ||
      !NormalizeAxis(axis, p->in[0].size(), &p->axis)) {
    return false;
  }
  const Dims& params = p->in[0];
  Dims expected(params.begin(), params.begin() + p->axis);
  expected.insert(expected.end(), indices.begin(), indices.end());
  expected.insert(expected.end(), params.begin() + p->axis + 1, params.end());
  if (expected.empty()) expected = {1};
  return expected == p->out;
}

// ONE_HOT: `on` where the index equals the position along the new axis, `off`
// elsewhere (also for indices out of range, as in TFLite).
bool PlanOneHot(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kOneHot;
  int32_t axis = -1;
  double depth = 0;
  LiteRtElementType on = kLiteRtElementTypeFloat32,
                    off = kLiteRtElementTypeFloat32;
  Dims indices;
  if (!AMD_OPTION(ctx, get_one_hot_axis_option, op, &axis) ||
      !LoadOutput(ctx, op, 4, 4, false, kTypeAny, p) ||
      !AddDataInput(ctx, op, 0, true, kTypeInt32 | kTypeInt64, p,
                    &p->in_type) ||
      !AddDataInput(ctx, op, 1, true, kTypeInt32, p) ||
      !AddDataInput(ctx, op, 2, true, kTypeAny, p, &on) ||
      !AddDataInput(ctx, op, 3, true, kTypeAny, p, &off) || on != p->type ||
      off != p->type || p->in[2] != Dims{1} || p->in[3] != Dims{1} ||
      !ReadScalar(ctx, p->inputs[1], &depth) || depth < 1 ||
      !DeclaredDims(ctx, p->inputs[0], &indices) ||
      !NormalizeAxis(axis, indices.size() + 1, &p->axis)) {
    return false;
  }
  Dims expected = indices;
  expected.insert(expected.begin() + p->axis, static_cast<int64_t>(depth));
  return expected == p->out;
}

// SCATTER_ND: the updates are added into zeros of the constant shape. Index
// tuples outside the output are dropped (TFLite fails the run; a GPU kernel
// would write out of bounds).
bool PlanScatterNd(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kScatterNd;
  Dims shape;
  if (!LoadOutput(ctx, op, 3, 3, false, kTypeReal | kTypeInt32 | kTypeInt64,
                  p) ||
      !AddDataInput(ctx, op, 0, false, kTypeInt32 | kTypeInt64, p,
                    &p->index_type) ||
      !AddDataInput(ctx, op, 1, false, kTypeReal | kTypeInt32 | kTypeInt64, p,
                    &p->in_type) ||
      p->in_type != p->type || !AddOtherInputs(ctx, op, p) ||
      !ReadInts(ctx, p->inputs[2], &shape) || shape != p->out) {
    return false;
  }
  const Dims &indices = p->in[0], &updates = p->in[1];
  const int64_t k = indices.back();
  if (k < 1 || k >= static_cast<int64_t>(p->out.size()) + 1) return false;
  Dims expected(indices.begin(), indices.end() - 1);
  expected.insert(expected.end(), p->out.begin() + k, p->out.end());
  return !expected.empty() && expected == updates;
}

// SEGMENT_SUM (sorted ids) and UNSORTED_SEGMENT_{SUM,MAX,MIN,PROD}: each row of
// the data goes into the output row named by its id, starting from the
// reduction's identity. Rows whose id is not in [0, rows) are dropped.
// num_segments is not read: the static output shape fixes it.
bool PlanSegment(const LiteRtCompilerContext* ctx, LiteRtOp op,
                 LiteRtOpCode code, Plan* p) {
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
    default:
      p->mgx_op = "scatter_add";
      break;
  }
  const size_t n_in = code == kLiteRtOpCodeTflSegmentSum ? 2 : 3;
  if (!LoadOutput(ctx, op, n_in, n_in, false, kTypeFloat, p) ||
      p->type != kLiteRtElementTypeFloat32 ||
      !AddDataInput(ctx, op, 0, false, kTypeFloat, p, &p->in_type) ||
      p->in_type != p->type ||
      !AddDataInput(ctx, op, 1, false, kTypeInt32, p) ||
      !AddOtherInputs(ctx, op, p)) {
    return false;
  }
  const Dims &data = p->in[0], &ids = p->in[1];
  if (ids != Dims{data[0]} || p->out.size() != data.size()) return false;
  for (size_t d = 1; d < data.size(); ++d) {
    if (p->out[d] != data[d]) return false;
  }
  return true;
}

// TRANSPOSE_CONV (output_shape, filter [O, kh, kw, I], input, optional bias).
// The padding is TFLite's: the result is the window [pad, pad + out) of the
// full transposed convolution, with zeros past its end.
bool PlanTransposeConv(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTransposeConv;
  uint32_t padding = ~0u;
  int32_t sw = 0, sh = 0;
  LiteRtElementType w_type = kLiteRtElementTypeFloat32,
                    x_type = kLiteRtElementTypeFloat32,
                    b_type = kLiteRtElementTypeFloat32;
  if (!AMD_OPTION(ctx, get_transpose_conv_padding_option, op, &padding) ||
      !AMD_OPTION(ctx, get_transpose_conv_stride_w_option, op, &sw) ||
      !AMD_OPTION(ctx, get_transpose_conv_stride_h_option, op, &sh) || sw < 1 ||
      sh < 1 || (padding != kPaddingSame && padding != kPaddingValid) ||
      !FusedActivation(ctx, op, kLiteRtOpCodeTflTransposeConv,
                       &p->activation) ||
      !LoadOutput(ctx, op, 3, 4, false, kTypeReal | kTypeQuant, p) ||
      !AddDataInput(ctx, op, 0, false, kTypeInt32, p) ||
      !AddDataInput(ctx, op, 1, false, kTypeReal | kTypeQuant, p, &w_type) ||
      !AddDataInput(ctx, op, 2, false, kTypeReal | kTypeQuant, p, &x_type) ||
      (w_type != p->type && !p->in_q[1].present()) ||
      (x_type != p->type && !p->in_q[2].present())) {
    return false;
  }
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
  p->has_bias = n_in == 4;
  if (p->has_bias &&
      (!AddDataInput(ctx, op, 3, false, kTypeReal | kTypeQuant, p, &b_type) ||
       (b_type != p->type && !p->in_q[3].present()))) {
    return false;
  }
  const Dims &w = p->in[1], &x = p->in[2], &out = p->out;
  if (w.size() != 4 || x.size() != 4 || out.size() != 4 || w[3] != x[3] ||
      out[0] != x[0] || out[3] != w[0] ||
      (p->has_bias && p->in[3] != Dims{w[0]})) {
    return false;
  }
  p->stride[0] = sh, p->stride[1] = sw, p->window[0] = w[1],
  p->window[1] = w[2];
  for (int i = 0; i < 2; ++i) {
    const int64_t o = out[1 + i], k = w[1 + i], s = p->stride[i];
    const int64_t conv_out =
        padding == kPaddingSame ? (o + s - 1) / s : (o - k + s) / s;
    p->pad[i] = std::max<int64_t>((conv_out - 1) * s + k - o, 0) / 2;
    if ((x[1 + i] - 1) * s + k - p->pad[i] < 1) return false;
  }
  return true;
}

// RESIZE_BILINEAR and RESIZE_NEAREST_NEIGHBOR on NHWC; the size operand is not
// read (the static output shape gives it).
bool PlanResize(const LiteRtCompilerContext* ctx, LiteRtOp op, bool nearest,
                Plan* p) {
  p->kind = Kind::kResize;
  p->nearest = nearest;
  const bool options =
      nearest
          ? AMD_OPTION(ctx, get_resize_nearest_neighbor_align_corners_option,
                       op, &p->align_corners) &&
                AMD_OPTION(ctx,
                           get_resize_nearest_neighbor_half_pixel_center_option,
                           op, &p->half_pixel)
          : AMD_OPTION(ctx, get_resize_bilinear_align_corners_option, op,
                       &p->align_corners) &&
                AMD_OPTION(ctx, get_resize_bilinear_half_pixel_center_option,
                           op, &p->half_pixel);
  if (!options || (p->align_corners && p->half_pixel) ||
      !LoadTensors(ctx, op, 2, 2, 1, false, p,
                   nearest ? kTypeAny : kTypeReal | kTypeQuant)) {
    return false;
  }
  const Dims& x = p->in[0];
  return x.size() == 4 && p->out.size() == 4 && p->out[0] == x[0] &&
         p->out[3] == x[3];
}

// SPACE_TO_DEPTH and DEPTH_TO_SPACE on NHWC; the channel order is (offset_h *
// block + offset_w) * C + c.
bool PlanSpaceDepth(const LiteRtCompilerContext* ctx, LiteRtOp op,
                    LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kSpaceDepth;
  p->code = code;
  int32_t block = 0;
  const bool to_depth = code == kLiteRtOpCodeTflSpaceToDepth;
  if (!(to_depth
            ? AMD_OPTION(ctx, get_space_to_depth_block_size_option, op, &block)
            : AMD_OPTION(ctx, get_depth_to_space_block_size_option, op,
                         &block)) ||
      block < 1 || !LoadTensors(ctx, op, 1, 1, 1, false, p, kTypeAny)) {
    return false;
  }
  const Dims& x = p->in[0];
  if (x.size() != 4) return false;
  const int64_t b = block;
  p->window[0] = b;
  if (to_depth)
    return x[1] % b == 0 && x[2] % b == 0 &&
           p->out == Dims{x[0], x[1] / b, x[2] / b, x[3] * b * b};
  return x[3] % (b * b) == 0 &&
         p->out == Dims{x[0], x[1] * b, x[2] * b, x[3] / (b * b)};
}

// SPACE_TO_BATCH_ND (constant block shape and paddings) and BATCH_TO_SPACE_ND
// (constant block shape and crops).
bool PlanSpaceBatch(const LiteRtCompilerContext* ctx, LiteRtOp op,
                    LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kSpaceBatch;
  p->code = code;
  Dims block, pads;
  if (!LoadTensors(ctx, op, 3, 3, 1, false, p, kTypeAny) ||
      !ReadInts(ctx, p->inputs[1], &block) ||
      !ReadInts(ctx, p->inputs[2], &pads)) {
    return false;
  }
  const Dims& x = p->in[0];
  const size_t m = block.size(), rank = x.size();
  if (m == 0 || rank < m + 1 || pads.size() != 2 * m || p->out.size() != rank)
    return false;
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

// Element types of plain (not quantized, not sub-byte) values.
constexpr unsigned kTypePlain = kTypeAny & ~(kTypeQuant | kTypeFp8);

// Little-endian unsigned and signed reads, and offset dereferences, of a
// FlexBuffer.
struct FlexBuffer {
  const uint8_t* data;
  size_t size;
  bool UInt(size_t at, size_t width, uint64_t* v) const {
    if ((width != 1 && width != 2 && width != 4 && width != 8) || at > size ||
        width > size - at)
      return false;
    uint64_t r = 0;
    for (size_t i = 0; i < width; ++i)
      r |= static_cast<uint64_t>(data[at + i]) << (8 * i);
    *v = r;
    return true;
  }
  bool Int(size_t at, size_t width, int64_t* v) const {
    uint64_t u = 0;
    if (!UInt(at, width, &u)) return false;
    if (width < 8 && ((u >> (8 * width - 1)) & 1))
      u |= ~uint64_t{0} << (8 * width);
    *v = static_cast<int64_t>(u);
    return true;
  }
  bool Float(size_t at, size_t width, double* v) const {
    if (width == 4 && at <= size && 4 <= size - at) {
      float f = 0;
      std::memcpy(&f, data + at, 4);
      *v = f;
      return true;
    }
    if (width == 8 && at <= size && 8 <= size - at) {
      std::memcpy(v, data + at, 8);
      return true;
    }
    return false;
  }
  bool Deref(size_t at, size_t width, size_t* target) const {
    uint64_t offset = 0;
    if (!UInt(at, width, &offset) || offset > at) return false;
    *target = at - static_cast<size_t>(offset);
    return true;
  }
};

// The value of `key` in the FlexBuffer map that custom options are: an integer
// (or bool) into `num`, a float into `real`, a string into `str`. False if the
// key is missing or has another type.
bool FlexLookup(const uint8_t* data, size_t size, const char* key, int64_t* num,
                std::string* str, double* real = nullptr) {
  constexpr int kInt = 1, kUInt = 2, kFloat = 3, kString = 5, kIndirectInt = 6,
                kIndirectUInt = 7, kIndirectFloat = 8, kMap = 9, kBool = 26;
  const FlexBuffer f{data, size};
  if (!data || size < 3) return false;
  const size_t root_width = data[size - 1];
  const uint8_t root_type = data[size - 2];
  const size_t width = size_t{1} << (root_type & 3);
  size_t map = 0, keys = 0;
  uint64_t count = 0, key_width = 0;
  if ((root_type >> 2) != kMap || root_width > size - 2 ||
      !f.Deref(size - 2 - root_width, root_width, &map) || map < 3 * width ||
      !f.UInt(map - width, width, &count) ||
      !f.UInt(map - 2 * width, width, &key_width) ||
      !f.Deref(map - 3 * width, width, &keys) || count > size) {
    return false;
  }
  const size_t key_len = std::strlen(key);
  for (size_t i = 0; i < count; ++i) {
    size_t name = 0;
    if (!f.Deref(keys + i * key_width, key_width, &name)) return false;
    if (name > size || key_len >= size - name ||
        std::memcmp(data + name, key, key_len + 1) != 0)
      continue;
    const size_t at = map + i * width, type_at = map + count * width + i;
    if (type_at >= size) return false;
    const int type = data[type_at] >> 2;
    const size_t child_width = size_t{1} << (data[type_at] & 3);
    size_t target = 0;
    uint64_t u = 0;
    auto set_int = [&](int64_t i) {
      if (num) *num = i;
      if (real) *real = static_cast<double>(i);
      return num || real;
    };
    auto set_real = [&](double r) {
      if (real) *real = r;
      if (num) *num = static_cast<int64_t>(r);
      return num || real;
    };
    switch (type) {
      case kInt: {
        int64_t i = 0;
        return f.Int(at, width, &i) && set_int(i);
      }
      case kUInt:
      case kBool:
        if (!f.UInt(at, width, &u)) return false;
        return set_int(static_cast<int64_t>(u));
      case kFloat: {
        double r = 0;
        return f.Float(at, width, &r) && set_real(r);
      }
      case kIndirectInt: {
        int64_t i = 0;
        return f.Deref(at, width, &target) && f.Int(target, child_width, &i) &&
               set_int(i);
      }
      case kIndirectUInt:
        if (!f.Deref(at, width, &target) || !f.UInt(target, child_width, &u))
          return false;
        return set_int(static_cast<int64_t>(u));
      case kIndirectFloat: {
        double r = 0;
        return f.Deref(at, width, &target) &&
               f.Float(target, child_width, &r) && set_real(r);
      }
      case kString:
        if (!str || !f.Deref(at, width, &target) || target < child_width ||
            !f.UInt(target - child_width, child_width, &u) ||
            u > size - target) {
          return false;
        }
        str->assign(reinterpret_cast<const char*>(data + target),
                    static_cast<size_t>(u));
        return true;
      default:
        return false;
    }
  }
  return false;
}

// Tokens per chunk of GATED_DELTA_UPDATE's chunked form (the reference kernel's
// chunk size), and the longest sequence that the recurrent form unrolls.
constexpr int64_t kGdnChunk = 64;
constexpr int64_t kGdnMaxRecurrent = 256;

// gated_delta_update (Qwen3.5 linear attention): q and k [B, Hk, N, Dk], v [B,
// H, N, Dv], beta and g with B * H * N elements, the state [B, H, Dk, Dv] and
// an optional valid_len [B] (int32, or float truncated); results are the output
// (v's shape) and the new state. fp32 only.
bool PlanGatedDelta(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kGatedDelta;
  constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32;
  const uint8_t* options = nullptr;
  int32_t options_size = 0;
  int64_t mode = 0;
  std::string state_dtype = "float32";
  if (LITERT_ABI_HAS_API(ctx, 1, get_custom_options) &&
      ctx->get_custom_options(op, &options, &options_size) == kLiteRtStatusOk &&
      options && options_size > 0) {
    FlexLookup(options, static_cast<size_t>(options_size), "mode", &mode,
               nullptr);
    FlexLookup(options, static_cast<size_t>(options_size), "state_dtype",
               nullptr, &state_dtype);
  }
  LiteRtParamIndex n_in = 0;
  if ((mode != 0 && mode != 1) || state_dtype != "float32" ||
      !LoadOutputs(ctx, op, 6, 7, false, p) || p->outputs.size() != 2 ||
      ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) {
    return false;
  }
  for (size_t i = 0; i < 6; ++i) {
    LiteRtElementType type;
    if (!AddDataInput(ctx, op, i, false, kTypeFloat, p, &type) || type != f32)
      return false;
  }
  p->has_valid_len = n_in == 7;
  p->in_type = f32;
  if (p->has_valid_len &&
      (!AddDataInput(ctx, op, 6, true, kTypeFloat | kTypeInt32, p,
                     &p->in_type) ||
       p->in_type == kLiteRtElementTypeFloat16)) {
    return false;
  }
  const Dims &q = p->in[0], &v = p->in[2], &s = p->in[5];
  if (q.size() != 4 || p->in[1] != q || v.size() != 4) return false;
  const int64_t b = v[0], h = v[1], n = v[2], dv = v[3], hk = q[1], dk = q[3];
  const size_t steps = static_cast<size_t>(b * h * n);
  if (q[0] != b || q[2] != n || h % hk != 0 || s != Dims{b, h, dk, dv} ||
      Elements(p->in[3]) != steps || Elements(p->in[4]) != steps ||
      (p->has_valid_len && Elements(p->in[6]) != static_cast<size_t>(b)) ||
      p->outs[0] != v || p->outs[1] != s || p->out_types[0] != f32 ||
      p->out_types[1] != f32 || (mode == 0 && n > kGdnMaxRecurrent)) {
    return false;
  }
  p->mode = mode;
  p->axes = {b, h, hk, n, dk, dv};
  return true;
}

// gdn_tril_inv: fp32 [..., C, C].
bool PlanTrilInv(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kTrilInv;
  if (!LoadTensors(ctx, op, 1, 1, 1, false, p, kTypeFloat) ||
      p->type != kLiteRtElementTypeFloat32 || p->in[0] != p->out) {
    return false;
  }
  const Dims& x = p->out;
  return x.size() >= 2 && x[x.size() - 1] == x[x.size() - 2] &&
         x.back() <= 1024;
}

// CUSTOM ops by custom code (litert-torch may prefix it with "custom_call.").
bool PlanCustom(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  const char* raw = nullptr;
  if (!LITERT_ABI_HAS_API(ctx, 1, get_custom_code) ||
      ctx->get_custom_code(op, &raw) != kLiteRtStatusOk || !raw) {
    return false;
  }
  std::string code = raw;
  const std::string prefix = "custom_call.";
  if (code.compare(0, prefix.size(), prefix) == 0) code.erase(0, prefix.size());
  if (code == "gated_delta_update") return PlanGatedDelta(ctx, op, p);
  if (code == "gdn_tril_inv") return PlanTrilInv(ctx, op, p);
  return false;
}

// RANK: the input's declared rank, an int32 scalar.
bool PlanRank(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiteral;
  LiteRtTensor x = nullptr;
  LiteRtRankedTensorType t;
  Dims dims;
  if (!LoadOutput(ctx, op, 1, 1, true, kTypeInt32, p) || p->out != Dims{1} ||
      ctx->get_op_input(op, 0, &x) != kLiteRtStatusOk ||
      !TypedTensor(ctx, x, true, kTypePlain, &t) ||
      !DeclaredDims(ctx, x, &dims)) {
    return false;
  }
  p->bytes = Encode(p->type, {static_cast<double>(dims.size())});
  return AddOtherInputs(ctx, op, p);
}

// BROADCAST_ARGS of two int32 or int64 shape vectors.
bool PlanBroadcastArgs(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBroadcastArgs;
  if (!LoadTensors(ctx, op, 2, 2, 2, false, p, kTypeInt32 | kTypeInt64))
    return false;
  const Dims &a = p->in[0], &b = p->in[1];
  return a.size() == 1 && b.size() == 1 && p->out == Dims{std::max(a[0], b[0])};
}

// ATAN2 of fp tensors, with numpy broadcasting.
bool PlanAtan2(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kAtan2;
  return LoadTensors(ctx, op, 2, 2, 2, true, p, kTypeFloat) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

// BITWISE_XOR, RIGHT_SHIFT and StableHLO's SHIFT_LEFT on int32.
bool PlanIntBits(const LiteRtCompilerContext* ctx, LiteRtOp op,
                 LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kIntBits;
  p->code = code;
  return LoadTensors(ctx, op, 2, 2, 2, true, p, kTypeInt32) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

// BITCAST between element types of the same size (MIGraphX's bit_cast keeps the
// shape).
bool PlanBitcast(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kBitcast;
  constexpr unsigned kCastable = kTypePlain & ~kTypeBool;
  return LoadOutput(ctx, op, 1, 1, true, kCastable, p) &&
         AddDataInput(ctx, op, 0, true, kCastable, p, &p->in_type) &&
         p->in[0] == p->out &&
         ElementByteSize(p->in_type) == ElementByteSize(p->type) &&
         ElementByteSize(p->type) > 0;
}

// MATRIX_DIAG ([..., N] -> [..., N, N]) and MATRIX_SET_DIAG ([..., M, N] with
// [..., min(M, N)]).
bool PlanMatrixDiag(const LiteRtCompilerContext* ctx, LiteRtOp op,
                    LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kMatrixDiag;
  p->code = code;
  if (code == kLiteRtOpCodeTflMatrixDiag) {
    if (!LoadTensors(ctx, op, 1, 1, 1, false, p, kTypePlain)) return false;
    Dims expected = p->in[0];
    expected.push_back(p->in[0].back());
    return p->out == expected;
  }
  if (!LoadTensors(ctx, op, 2, 2, 2, false, p, kTypePlain)) return false;
  const Dims &x = p->in[0], &diag = p->in[1];
  if (x.size() < 2 || p->out != x) return false;
  Dims expected(x.begin(), x.end() - 2);
  expected.push_back(std::min(x[x.size() - 2], x.back()));
  return diag == expected;
}

// LOCAL_RESPONSE_NORMALIZATION of an fp NHWC tensor.
bool PlanLrn(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLrn;
  int32_t radius = -1;
  float bias = 0.f, alpha = 0.f, beta = 0.f;
  if (!AMD_OPTION(ctx, get_local_response_normalization_radius_option, op,
                  &radius) ||
      !AMD_OPTION(ctx, get_local_response_normalization_bias_option, op,
                  &bias) ||
      !AMD_OPTION(ctx, get_local_response_normalization_alpha_option, op,
                  &alpha) ||
      !AMD_OPTION(ctx, get_local_response_normalization_beta_option, op,
                  &beta) ||
      radius < 0 || !std::isfinite(bias) || !std::isfinite(alpha) ||
      !std::isfinite(beta) ||
      !LoadTensors(ctx, op, 1, 1, 1, false, p, kTypeFloat) ||
      p->in[0] != p->out || p->out.size() != 4) {
    return false;
  }
  p->window[0] = std::min<int64_t>(
      radius, p->out.back() - 1);  // wider windows add only zeros
  p->value = bias;
  p->scale = alpha;
  p->exponent = beta;
  return true;
}

// DILATE with constant dilations; the padding value may be computed.
bool PlanDilate(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kDilate;
  constexpr unsigned kValues = kTypeFloat | kTypeInt32 | kTypeInt64;
  LiteRtRankedTensorType value;
  Dims dilations;
  if (!LoadOutput(ctx, op, 3, 3, false, kValues, p) ||
      !AddDataInput(ctx, op, 0, false, kValues, p, &p->in_type) ||
      p->in_type != p->type || !AddOtherInputs(ctx, op, p) ||
      !ReadInts(ctx, p->inputs[1], &dilations) ||
      !TypedTensor(ctx, p->inputs[2], true, kValues, &value) ||
      value.element_type != p->type || DimsOf(value) != Dims{1} ||
      dilations.size() != p->in[0].size()) {
    return false;
  }
  for (size_t i = 0; i < dilations.size(); ++i) {
    if (dilations[i] < 1 || p->out[i] != (p->in[0][i] - 1) * dilations[i] + 1)
      return false;
  }
  p->axes = dilations;
  return true;
}

// CONV_3D (filter [D, H, W, in, out]) and CONV_3D_TRANSPOSE (output shape,
// filter [D, H, W, out, in], input, optional bias), fp32/fp16 NDHWC without
// groups.
bool PlanConv3d(const LiteRtCompilerContext* ctx, LiteRtOp op, bool transpose,
                Plan* p) {
  p->kind = transpose ? Kind::kConv3dTranspose : Kind::kConv3d;
  uint32_t padding = ~0u, act = ~0u;
  int32_t s[3] = {0, 0, 0}, dl[3] = {0, 0, 0};  // depth, height, width
  const bool options =
      transpose
          ? AMD_OPTION(ctx, get_conv_3d_transpose_padding_option, op,
                       &padding) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_stride_d_option, op,
                           &s[0]) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_stride_h_option, op,
                           &s[1]) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_stride_w_option, op,
                           &s[2]) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_dilation_d_option, op,
                           &dl[0]) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_dilation_h_option, op,
                           &dl[1]) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_dilation_w_option, op,
                           &dl[2]) &&
                AMD_OPTION(ctx, get_conv_3d_transpose_fused_activation_option,
                           op, &act)
          : AMD_OPTION(ctx, get_conv_3d_padding_option, op, &padding) &&
                AMD_OPTION(ctx, get_conv_3d_stride_d_option, op, &s[0]) &&
                AMD_OPTION(ctx, get_conv_3d_stride_h_option, op, &s[1]) &&
                AMD_OPTION(ctx, get_conv_3d_stride_w_option, op, &s[2]) &&
                AMD_OPTION(ctx, get_conv_3d_dilation_d_option, op, &dl[0]) &&
                AMD_OPTION(ctx, get_conv_3d_dilation_h_option, op, &dl[1]) &&
                AMD_OPTION(ctx, get_conv_3d_dilation_w_option, op, &dl[2]) &&
                AMD_OPTION(ctx, get_conv_3d_fused_activation_option, op, &act);
  if (!options || (act != kActNone && act != kActRelu && act != kActReluN1To1 &&
                   act != kActRelu6 && act != kActTanh)) {
    return false;
  }
  p->activation = act;
  const size_t first = transpose ? 1 : 0;  // the filter is input first + 1
  LiteRtParamIndex n_in = 0;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk ||
      !LoadOutput(ctx, op, transpose ? 3 : 2, transpose ? 4 : 3, false,
                  kTypeFloat, p) ||
      (transpose && !AddDataInput(ctx, op, 0, false, kTypeInt32, p))) {
    return false;
  }
  for (size_t i = first; i < n_in; ++i) {
    LiteRtElementType type;
    if (!AddDataInput(ctx, op, i, false, kTypeFloat, p, &type) ||
        type != p->type)
      return false;
  }
  p->has_bias = n_in == first + 3;
  const Dims &x = p->in[transpose ? 2 : 0], &w = p->in[1], &out = p->out;
  const int64_t out_ch = transpose ? w[3] : w[4],
                in_ch = transpose ? w[4] : w[3];
  if (x.size() != 5 || w.size() != 5 || out.size() != 5 || x[4] != in_ch ||
      out[0] != x[0] || out[4] != out_ch ||
      (p->has_bias && p->in[first + 2] != Dims{out_ch})) {
    return false;
  }
  p->steps = {s[0], s[1], s[2]};
  p->sizes = {dl[0], dl[1], dl[2]};
  p->starts.assign(transpose ? 3 : 6, 0);
  for (size_t i = 0; i < 3; ++i) {
    int64_t begin = 0, end = 0;
    if (!transpose) {
      if (!ComputeWindow(padding, x[1 + i], w[i], s[i], dl[i], out[1 + i],
                         &begin, &end))
        return false;
      p->starts[i] = begin;
      p->starts[3 + i] = end;
    } else {
      // The forward convolution of the output must give the input.
      if (!ComputeWindow(padding, out[1 + i], w[i], s[i], dl[i], x[1 + i],
                         &begin, &end) ||
          (x[1 + i] - 1) * s[i] + (w[i] - 1) * dl[i] + 1 - begin < 1) {
        return false;
      }
      p->starts[i] = begin;
    }
  }
  return true;
}

// SPARSE_TO_DENSE with a constant output shape: indices [N, R], [N] or a
// scalar, values [N] or a scalar, and a scalar default. Out-of-range indices
// are dropped.
bool PlanSparseToDense(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kSparseToDense;
  constexpr unsigned kValues = kTypeFloat | kTypeInt32 | kTypeInt64;
  LiteRtElementType values = kLiteRtElementTypeFloat32,
                    fill = kLiteRtElementTypeFloat32;
  Dims shape, indices;
  if (!LoadOutput(ctx, op, 4, 4, true, kValues, p) ||
      !AddDataInput(ctx, op, 0, true, kTypeInt32 | kTypeInt64, p,
                    &p->index_type) ||
      !AddDataInput(ctx, op, 1, false, kTypeInt32 | kTypeInt64, p) ||
      !AddDataInput(ctx, op, 2, true, kValues, p, &values) ||
      !AddDataInput(ctx, op, 3, true, kValues, p, &fill) || values != p->type ||
      fill != p->type || Elements(p->in[3]) != 1 ||
      !ReadInts(ctx, p->inputs[1], &shape) || shape != p->out ||
      !DeclaredDims(ctx, p->inputs[0], &indices) || indices.size() > 2) {
    return false;
  }
  const int64_t n = indices.empty() ? 1 : indices[0];
  const int64_t r = indices.size() == 2 ? indices[1] : 1;
  if (r != static_cast<int64_t>(p->out.size()) ||
      (Elements(p->in[2]) != 1 && p->in[2] != Dims{n}) ||
      Elements(p->out) >= (size_t{1} << 31)) {
    return false;
  }
  p->axes = {n, r};
  return true;
}

// The coordinates of each nonzero element of a constant, for WHERE.
bool NonzeroCoords(const LiteRtRankedTensorType& t, const void* data, size_t n,
                   std::vector<double>* coords, int64_t* count) {
  const Dims dims = DimsOf(t);
  *count = 0;
  for (size_t i = 0; i < n; ++i) {
    bool hit = false;
    switch (t.element_type) {
      case kLiteRtElementTypeFloat32:
        hit = static_cast<const float*>(data)[i] != 0.f;
        break;
      case kLiteRtElementTypeFloat16:
        hit = (static_cast<const uint16_t*>(data)[i] & 0x7fff) != 0;
        break;
      case kLiteRtElementTypeInt32:
        hit = static_cast<const int32_t*>(data)[i] != 0;
        break;
      case kLiteRtElementTypeInt64:
        hit = static_cast<const int64_t*>(data)[i] != 0;
        break;
      case kLiteRtElementTypeBool:
        hit = static_cast<const uint8_t*>(data)[i] != 0;
        break;
      default:
        return false;
    }
    if (!hit) continue;
    ++*count;
    std::vector<double> c(dims.size());
    size_t rest = i;
    for (size_t a = dims.size(); a-- > 0;) {
      c[a] = static_cast<double>(rest % static_cast<size_t>(dims[a]));
      rest /= static_cast<size_t>(dims[a]);
    }
    coords->insert(coords->end(), c.begin(), c.end());
  }
  return true;
}

// WHERE (the coordinates of true elements) of a constant: its output shape
// depends on the data.
bool PlanWhere(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiteral;
  LiteRtTensor x = nullptr;
  LiteRtRankedTensorType t;
  const void* data = nullptr;
  size_t n = 0;
  std::vector<double> coords;
  int64_t count = 0;
  if (!LoadOutput(ctx, op, 1, 1, false, kTypeInt64, p) ||
      ctx->get_op_input(op, 0, &x) != kLiteRtStatusOk ||
      !ConstantData(ctx, x, &t, &data, &n) || t.layout.rank < 1 ||
      !NonzeroCoords(t, data, n, &coords, &count) ||
      p->out != Dims{count, static_cast<int64_t>(t.layout.rank)}) {
    return false;
  }
  p->bytes = Encode(p->type, coords);
  return AddOtherInputs(ctx, op, p);
}

// UNIQUE of a constant 1-D tensor: the distinct values in order of first
// appearance and the index of each element among them.
bool PlanUnique(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kLiterals;
  LiteRtTensor x = nullptr;
  LiteRtRankedTensorType t;
  const void* data = nullptr;
  size_t n = 0;
  if (!LoadOutputs(ctx, op, 1, 1, false, p) || p->outputs.size() != 2 ||
      ctx->get_op_input(op, 0, &x) != kLiteRtStatusOk ||
      !ConstantData(ctx, x, &t, &data, &n) || t.layout.rank != 1 ||
      t.element_type != p->out_types[0] ||
      (p->out_types[1] != kLiteRtElementTypeInt32 &&
       p->out_types[1] != kLiteRtElementTypeInt64)) {
    return false;
  }
  std::vector<double> all(n), distinct, index(n);
  for (size_t i = 0; i < n; ++i) {
    switch (t.element_type) {
      case kLiteRtElementTypeFloat32:
        all[i] = static_cast<const float*>(data)[i];
        break;
      case kLiteRtElementTypeInt32:
        all[i] = static_cast<const int32_t*>(data)[i];
        break;
      case kLiteRtElementTypeInt64:
        all[i] = static_cast<double>(static_cast<const int64_t*>(data)[i]);
        break;
      default:
        return false;
    }
    const auto it = std::find(distinct.begin(), distinct.end(), all[i]);
    index[i] = static_cast<double>(it - distinct.begin());
    if (it == distinct.end()) distinct.push_back(all[i]);
  }
  if (p->outs[0] != Dims{static_cast<int64_t>(distinct.size())} ||
      p->outs[1] != Dims{static_cast<int64_t>(n)}) {
    return false;
  }
  p->blobs = {Encode(p->out_types[0], distinct),
              Encode(p->out_types[1], index)};
  return AddOtherInputs(ctx, op, p);
}

// NON_MAX_SUPPRESSION_V4 and V5 with a constant max_output_size; V5 only as
// hard NMS (a constant soft_nms_sigma <= 0). Results are padded with zeros to
// max_output_size as TFLite does.
bool PlanNms(const LiteRtCompilerContext* ctx, LiteRtOp op, bool v5, Plan* p) {
  p->kind = Kind::kNms;
  p->code = v5 ? kLiteRtOpCodeTflNonMaxSuppressionV5
               : kLiteRtOpCodeTflNonMaxSuppressionV4;
  constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32,
                              i32 = kLiteRtElementTypeInt32;
  const size_t n_in = v5 ? 6 : 5, n_out = v5 ? 3 : 2;
  LiteRtElementType boxes = f32, scores = f32;
  LiteRtRankedTensorType iou, score;
  double max_out = 0, sigma = 0;
  if (!LoadOutputs(ctx, op, n_in, n_in, true, p) ||
      p->outputs.size() != n_out ||
      !AddDataInput(ctx, op, 0, false, kTypeFloat, p, &boxes) ||
      !AddDataInput(ctx, op, 1, false, kTypeFloat, p, &scores) ||
      boxes != f32 || scores != f32 || !AddOtherInputs(ctx, op, p) ||
      !ReadScalar(ctx, p->inputs[2], &max_out) ||
      !TypedTensor(ctx, p->inputs[3], true, kTypeFloat, &iou) ||
      !TypedTensor(ctx, p->inputs[4], true, kTypeFloat, &score) ||
      iou.element_type != f32 || score.element_type != f32 ||
      DimsOf(iou) != Dims{1} || DimsOf(score) != Dims{1} ||
      (v5 && (!ReadScalar(ctx, p->inputs[5], &sigma) || sigma > 0))) {
    return false;
  }
  const int64_t n = p->in[1][0], m = static_cast<int64_t>(max_out);
  if (p->in[0] != Dims{n, 4} || p->in[1].size() != 1 || m < 1 || m > 512 ||
      n > 4096 || p->outs[0] != Dims{m} || p->out_types[0] != i32 ||
      p->outs.back() != Dims{1} || p->out_types.back() != i32 ||
      (v5 && (p->outs[1] != Dims{m} || p->out_types[1] != f32))) {
    return false;
  }
  return true;
}

// StableHLO element-wise ops onto the TFLite kinds (no fused activation).
bool PlanShloElementwise(const LiteRtCompilerContext* ctx, LiteRtOp op,
                         LiteRtOpCode code, Plan* p) {
  const char* unary = nullptr;
  const char* binary = nullptr;
  unsigned mask = kTypeFloat;
  switch (code) {
    case kLiteRtOpCodeShloLogistic:
      unary = "sigmoid";
      break;
    case kLiteRtOpCodeShloCosine:
      unary = "cos";
      break;
    case kLiteRtOpCodeShloExponential:
      unary = "exp";
      break;
    case kLiteRtOpCodeShloFloor:
      unary = "floor";
      break;
    case kLiteRtOpCodeShloLog:
      unary = "log";
      break;
    case kLiteRtOpCodeShloRsqrt:
      unary = "rsqrt";
      break;
    case kLiteRtOpCodeShloTanh:
      unary = "tanh";
      break;
    case kLiteRtOpCodeShloAbs:
      unary = "abs";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    case kLiteRtOpCodeShloNegate:
      unary = "neg";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    case kLiteRtOpCodeShloDivide:
      binary = "div";
      break;
    case kLiteRtOpCodeShloPower:
      binary = "pow";
      break;
    case kLiteRtOpCodeShloAdd:
      binary = "add";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    case kLiteRtOpCodeShloSubtract:
      binary = "sub";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    case kLiteRtOpCodeShloMultiply:
      binary = "mul";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    case kLiteRtOpCodeShloMaximum:
      binary = "max";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    case kLiteRtOpCodeShloMinimum:
      binary = "min";
      mask |= kTypeInt32 | kTypeInt64;
      break;
    default:
      return false;
  }
  p->activation = kActNone;
  if (unary) {
    p->kind = Kind::kUnary;
    p->mgx_op = unary;
    return LoadTensors(ctx, op, 1, 1, 1, true, p, mask) && p->in[0] == p->out;
  }
  p->kind = Kind::kBinary;
  p->mgx_op = binary;
  return LoadTensors(ctx, op, 2, 2, 2, true, p, mask) &&
         Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
}

// CONCATENATE: the axis attribute is not reachable, so it is the one axis where
// the parts differ from the output.
bool PlanShloConcat(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kConcat;
  p->activation = kActNone;
  if (!LoadTensors(ctx, op, 2, 32, kAllFloat, false, p, kTypePlain))
    return false;
  const int64_t rank = static_cast<int64_t>(p->out.size());
  int64_t axis = -1, total = 0;
  for (const Dims& d : p->in) {
    if (d.size() != p->out.size()) return false;
    for (int64_t i = 0; i < rank; ++i) {
      if (d[i] == p->out[i]) continue;
      if (axis >= 0 && axis != i) return false;
      axis = i;
    }
  }
  if (axis < 0) return false;
  for (const Dims& d : p->in) total += d[axis];
  p->axis = axis;
  return total == p->out[axis];
}

// DYNAMIC_SLICE (operand, one scalar start per axis; the output shape gives the
// sizes) and DYNAMIC_UPDATE_SLICE (operand, update, one scalar start per axis;
// one partial axis at most).
bool PlanShloDynamicSlice(const LiteRtCompilerContext* ctx, LiteRtOp op,
                          bool update, Plan* p) {
  p->kind = Kind::kShlo;
  LiteRtParamIndex n_in = 0;
  LiteRtElementType type = kLiteRtElementTypeFloat32;
  const size_t first = update ? 2 : 1;
  if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk ||
      !LoadOutput(ctx, op, first + 1, first + 8, false, kTypePlain, p) ||
      !AddDataInput(ctx, op, 0, false, kTypePlain, p, &type) ||
      type != p->type ||
      (update && (!AddDataInput(ctx, op, 1, false, kTypePlain, p, &type) ||
                  type != p->type)) ||
      n_in != first + p->in[0].size() || p->out.size() != p->in[0].size()) {
    return false;
  }
  for (size_t i = first; i < n_in; ++i) {
    if (!AddDataInput(ctx, op, i, true, kTypeInt32 | kTypeInt64, p, &type) ||
        p->in[i] != Dims{1} || (i > first && type != p->index_type)) {
      return false;
    }
    p->index_type = type;
  }
  const Dims& x = p->in[0];
  const Dims& part = update ? p->in[1] : p->out;
  if (update && p->out != x) return false;
  p->axis = -1;
  for (size_t a = 0; a < x.size(); ++a) {
    if (part.size() != x.size() || part[a] > x[a]) return false;
    if (part[a] == x[a]) continue;
    if (update && p->axis >= 0) return false;
    p->axis = static_cast<int64_t>(a);
  }
  return true;
}

// The other StableHLO ops whose semantics do not depend on unreachable
// attributes.
bool PlanShlo(const LiteRtCompilerContext* ctx, LiteRtOp op, LiteRtOpCode code,
              Plan* p) {
  p->code = code;
  switch (code) {
    case kLiteRtOpCodeShloSelect:
      return PlanSelect(ctx, op, true, p);
    case kLiteRtOpCodeShloReshape:
      return PlanReshape(ctx, op, p);
    case kLiteRtOpCodeShloConvert:
      if (PlanCast(ctx, op, p)) return true;
      *p = Plan();  // a conversion to the same type
      return PlanReshape(ctx, op, p) && p->in[0] == p->out &&
             !p->in_q[0].present() && !p->out_q[0].present();
    case kLiteRtOpCodeShloConcatenate:
      return PlanShloConcat(ctx, op, p);
    case kLiteRtOpCodeShloShiftLeft:
      return PlanIntBits(ctx, op, code, p);
    case kLiteRtOpCodeShloIota: {  // rank 1 only: the iota dimension is not
                                   // reachable
      p->kind = Kind::kLiteral;
      if (!LoadOutput(ctx, op, 0, 0, false,
                      kTypeFloat | kTypeInt32 | kTypeInt64, p) ||
          p->out.size() != 1) {
        return false;
      }
      std::vector<double> values(static_cast<size_t>(p->out[0]));
      for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<double>(i);
      p->bytes = Encode(p->type, values);
      return true;
    }
    case kLiteRtOpCodeShloDynamicSlice:
      return PlanShloDynamicSlice(ctx, op, false, p);
    case kLiteRtOpCodeShloDynamicUpdateSlice:
      return PlanShloDynamicSlice(ctx, op, true, p);
    case kLiteRtOpCodeShloCbrt:
      p->kind = Kind::kShlo;
      return LoadTensors(ctx, op, 1, 1, 1, true, p, kTypeFloat) &&
             p->in[0] == p->out;
    case kLiteRtOpCodeShloRemainder:
    case kLiteRtOpCodeShloAnd:
    case kLiteRtOpCodeShloOr: {
      p->kind = Kind::kShlo;
      const unsigned mask = code == kLiteRtOpCodeShloRemainder
                                ? kTypeFloat | kTypeInt32
                                : kTypeBool | kTypeInt32;
      p->code = code;
      return LoadTensors(ctx, op, 2, 2, 2, true, p, mask) &&
             Broadcastable(p->in[0], p->out) && Broadcastable(p->in[1], p->out);
    }
    case kLiteRtOpCodeShloClamp: {  // min, operand, max; the bounds are scalars
                                    // or full tensors
      p->kind = Kind::kShlo;
      if (!LoadTensors(ctx, op, 3, 3, 3, true, p,
                       kTypeFloat | kTypeInt32 | kTypeInt64) ||
          p->in[1] != p->out) {
        return false;
      }
      return (Elements(p->in[0]) == 1 || p->in[0] == p->out) &&
             (Elements(p->in[2]) == 1 || p->in[2] == p->out);
    }
    default:
      return PlanShloElementwise(ctx, op, code, p);
  }
}

// odml.* composites from a Qwen3.5 export. Selecting one drops its
// decomposition, so only names whose formula is implemented here are accepted;
// anything else stays unselected and LiteRT inlines it. Attributes that this
// lowering does not implement (a ring-buffer cache, a gated short conv, a
// soft-capped attention) are rejected the same way.
bool PlanComposite(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  p->kind = Kind::kComposite;
  constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32;
  const char* name = nullptr;
  if (!LITERT_ABI_HAS_API(ctx, 1, get_shlo_composite_op_name) ||
      ctx->get_shlo_composite_op_name(op, &name) != kLiteRtStatusOk || !name ||
      !name[0]) {
    return false;
  }
  p->attrs = name;
  const uint8_t* attr = nullptr;
  int32_t attr_n = 0;
  if (LITERT_ABI_HAS_API(ctx, 1, get_shlo_composite_op_attributes)) {
    ctx->get_shlo_composite_op_attributes(op, &attr, &attr_n);
  }
  const bool has_attr = attr && attr_n > 0;
  auto ival = [&](const char* key, int64_t* v) {
    return has_attr &&
           FlexLookup(attr, static_cast<size_t>(attr_n), key, v, nullptr);
  };
  auto rval = [&](const char* key, double* v) {
    return has_attr && FlexLookup(attr, static_cast<size_t>(attr_n), key,
                                  nullptr, nullptr, v);
  };
  auto flag = [&](const char* key, bool* present, bool* v) {
    int64_t i = 0;
    *present = ival(key, &i);
    if (*present) *v = i != 0;
    return *present;
  };
  // The exports keep bf16 around the composites (casts to bf16 before and
  // after). The lowering computes in fp32: Lower widens the inputs and narrows
  // the results to their declared types.
  auto fp32_in = [&](size_t i) {
    LiteRtElementType t;
    return AddDataInput(ctx, op, i, false, kTypeFloat | kTypeBf16, p, &t) &&
           !p->in_q.back().present();
  };
  auto real_out = [&](size_t i) {
    const LiteRtElementType t = p->out_types[i];
    return t == f32 || t == kLiteRtElementTypeFloat16 ||
           t == kLiteRtElementTypeBFloat16;
  };
  const std::string& n = p->attrs;
  if (n == "odml.rms_norm") {
    double eps = 1e-6;
    rval("epsilon", &eps);
    if (!(eps > 0) || !LoadOutputs(ctx, op, 2, 2, false, p) ||
        p->outputs.size() != 1 || !fp32_in(0) || !fp32_in(1) || !real_out(0) ||
        p->in[0] != p->out || p->in[0].empty() || p->in[1].empty() ||
        p->in[1].back() != p->in[0].back() ||
        !Broadcastable(p->in[1], p->out)) {
      return false;
    }
    p->value = eps;
    return AddOtherInputs(ctx, op, p);
  }
  if (n == "odml.swiglu") {
    int64_t gate = 0;
    if (!ival("gate_size", &gate) || gate < 1 ||
        !LoadOutputs(ctx, op, 1, 1, false, p) || p->outputs.size() != 1 ||
        !fp32_in(0) || !real_out(0) || p->in[0].size() != p->out.size()) {
      return false;
    }
    for (size_t i = 0; i + 1 < p->out.size(); ++i) {
      if (p->in[0][i] != p->out[i]) return false;
    }
    if (p->in[0].back() != gate * 2 || p->out.back() != gate) return false;
    p->groups = gate;
    return AddOtherInputs(ctx, op, p);
  }
  if (n == "odml.short_conv_step") {
    bool seen = false, gated = true, silu = false;
    flag("is_gated", &seen, &gated);
    flag("use_silu", &seen, &silu);
    int64_t taps = 0;
    const bool have_taps = ival("conv_L_cache", &taps);
    // The gated form is a different formula; leave it inlined. A prefill chunk
    // passes x [B, T, C] and the number of valid tokens (int32 [1]): the new
    // state is then the last taps - 1 values of the state followed by those
    // valid tokens.
    LiteRtParamIndex n_in = 0;
    if (gated || !LoadOutputs(ctx, op, 3, 4, false, p) ||
        p->outputs.size() != 2 || !fp32_in(0) || !fp32_in(1) || !fp32_in(2) ||
        ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) {
      return false;
    }
    LiteRtElementType valid_t;
    p->has_valid_len = n_in == 4;
    if (p->has_valid_len &&
        (!AddDataInput(ctx, op, 3, false, kTypeInt32, p, &valid_t) ||
         p->in[3] != Dims{1})) {
      return false;
    }
    const Dims &x = p->in[0], &state = p->in[1], &w = p->in[2];
    if (x.size() != 3 || state.size() != 3 || w.size() != 3 || x[1] < 1 ||
        x[0] != state[0] || x[2] != state[2] || x[2] != w[2] ||
        (w[0] != x[0] && w[0] != 1) || w[1] < 2 || w[1] > 8 ||
        state[1] != w[1] - 1 || (have_taps && taps != w[1]) || !real_out(0) ||
        !real_out(1) || p->outs[0] != x || p->outs[1] != state) {
      return false;
    }
    p->groups = w[1];
    p->l2 = silu;
    return AddOtherInputs(ctx, op, p);
  }
  if (n == "odml.cache_update") {
    bool seen = false, ring = false;
    flag("is_ring_buffer", &seen, &ring);
    if (ring || !LoadOutputs(ctx, op, 7, 7, false, p) || p->outputs.size() != 2)
      return false;
    LiteRtElementType rt, ik, iv;
    if (!fp32_in(0) || !fp32_in(1) ||
        !AddDataInput(ctx, op, 2, true, kTypeInt32, p, &rt) ||
        rt != kLiteRtElementTypeInt32 || !fp32_in(3) || !fp32_in(4) ||
        !AddDataInput(ctx, op, 5, false, kTypeInt32, p, &ik) ||
        ik != kLiteRtElementTypeInt32 ||
        !AddDataInput(ctx, op, 6, false, kTypeInt32, p, &iv) ||
        iv != kLiteRtElementTypeInt32) {
      return false;
    }
    for (int i = 0; i < 4; ++i) {
      int64_t v = p->ts[i];
      const char* keys[] = {"k_cache_ts_idx", "v_cache_ts_idx",
                            "k_update_ts_idx", "v_update_ts_idx"};
      // Absent means the historical layout: key time on axis 2, value time on
      // axis 3, both updates carrying time on axis 2 (the value update is
      // transposed onto the cache).
      if (ival(keys[i], &v) && v != 2 && v != 3) return false;
      p->ts[i] = v;
    }
    const Dims &ku = p->in[0], &vu = p->in[1], &kc = p->in[3], &vc = p->in[4];
    auto matches = [](const Dims& cache, int64_t cache_ts, Dims upd,
                      int64_t upd_ts) {
      if (cache.size() != 4 || upd.size() != 4 || cache_ts > 3 || upd_ts > 3)
        return false;
      if (upd_ts != cache_ts) std::swap(upd[2], upd[3]);
      int axis = -1;
      for (size_t i = 0; i < 4; ++i) {
        if (upd[i] > cache[i]) return false;
        if (upd[i] == cache[i]) continue;
        if (axis >= 0) return false;
        axis = static_cast<int>(i);
      }
      return axis < 0 || axis == cache_ts;
    };
    int64_t cache_size = 0, head = 0;
    const bool have_cache = ival("cache_size", &cache_size),
               have_head = ival("head_size", &head);
    if (!matches(kc, p->ts[0], ku, p->ts[2]) ||
        !matches(vc, p->ts[1], vu, p->ts[3]) || p->in[5] != Dims{4} ||
        p->in[6] != Dims{4} || !real_out(0) || !real_out(1) ||
        p->outs[0] != kc || p->outs[1] != vc ||
        (have_cache &&
         (cache_size != kc[p->ts[0]] || cache_size != vc[p->ts[1]])) ||
        (have_head && (head != kc[p->ts[0] == 2 ? 3 : 2] ||
                       head != vc[p->ts[1] == 3 ? 2 : 3]))) {
      return false;
    }
    return AddOtherInputs(ctx, op, p);
  }
  if (n == "odml.sdpa_transposed") {
    double softcap = 0;
    if (rval("softcap", &softcap) || !LoadOutputs(ctx, op, 4, 5, false, p) ||
        p->outputs.size() != 1) {
      return false;
    }
    LiteRtElementType mask_t, param_t;
    if (!fp32_in(0) || !fp32_in(1) || !fp32_in(2) ||
        !AddDataInput(ctx, op, 3, false, kTypeBool | kTypeFloat, p, &mask_t)) {
      return false;
    }
    LiteRtParamIndex n_in = 0;
    if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
    if (n_in == 5 &&
        !AddDataInput(ctx, op, 4, true, kTypeInt32 | kTypeFloat, p, &param_t))
      return false;
    int64_t k_ts = 2, v_ts = 3;
    if ((ival("k_ts_idx", &k_ts) && k_ts != 2) ||
        (ival("v_ts_idx", &v_ts) && v_ts != 3))
      return false;
    const Dims &q = p->in[0], &k = p->in[1], &v = p->in[2], &mask = p->in[3];
    if (q.size() != 4 || k.size() != 4 || v.size() != 4 || q[0] != k[0] ||
        k[0] != v[0] || q[3] != k[3] || k[1] < 1 || q[1] % k[1] != 0 ||
        k[2] != v[3] || v[2] != q[3] || v[1] != k[1] || !real_out(0) ||
        p->out != q) {
      return false;
    }
    const int64_t groups = q[1] / k[1], packed = groups * q[2];
    const Dims logits = {q[0], k[1], packed, k[2]};
    // A mask over the T query rows ([B, 1, T, S]) is repeated for the query
    // heads of a kv head, which are stacked on the row axis: row g * T + t is
    // head g of row t.
    const bool per_row =
        mask.size() == 4 && groups > 1 && q[2] > 1 && mask[2] == q[2];
    if (mask.size() != 4 ||
        !Broadcastable(per_row ? Dims{mask[0], mask[1], packed, mask[3]} : mask,
                       logits)) {
      return false;
    }
    p->heads = q[1];
    p->kv_heads = k[1];
    p->head_dim = q[3];
    return AddOtherInputs(ctx, op, p);
  }
  if (n == "odml.gated_delta_block") {
    double eps = 1e-6, norm_eps = 1e-6;
    int64_t mode = 0;
    rval("eps", &eps);
    rval("norm_eps", &norm_eps);
    ival("mode", &mode);
    std::string gate = "silu";
    if (has_attr)
      FlexLookup(attr, static_cast<size_t>(attr_n), "output_gate_type", nullptr,
                 &gate);
    if ((mode != 0 && mode != 1) || !(eps > 0) || !(norm_eps > 0) ||
        (gate != "silu" && gate != "sigmoid") ||
        !LoadOutputs(ctx, op, 6, 7, false, p) || p->outputs.size() != 2) {
      return false;
    }
    for (size_t i = 0; i < 6; ++i) {
      if (!fp32_in(i)) return false;
    }
    LiteRtParamIndex n_in = 0;
    LiteRtElementType mask_t;
    if (ctx->get_num_op_inputs(op, &n_in) != kLiteRtStatusOk) return false;
    p->has_valid_len = n_in == 7;
    if (p->has_valid_len &&
        !AddDataInput(ctx, op, 6, false, kTypeBool | kTypeFloat, p, &mask_t))
      return false;
    const Dims &conv = p->in[0], &zba = p->in[1], &state = p->in[5];
    if (conv.size() != 3 || zba.size() != 3 || state.size() != 4 ||
        conv[0] != zba[0] || conv[1] != zba[1] || conv[0] != state[0] ||
        state[1] < 1 || state[2] < 1 || state[3] < 1) {
      return false;
    }
    const int64_t b = conv[0], nseq = conv[1], h = state[1], dk = state[2],
                  dv = state[3];
    const int64_t value_dim = h * dv;
    if ((mode == 0 && nseq > kGdnMaxRecurrent) || value_dim >= conv[2] ||
        (conv[2] - value_dim) % 2 != 0) {
      return false;
    }
    const int64_t key_dim = (conv[2] - value_dim) / 2;
    if (key_dim % dk != 0 || zba[2] != value_dim + 2 * h) return false;
    const int64_t hk = key_dim / dk;
    if (hk < 1 || h % hk != 0) return false;
    auto vec = [&](const Dims& d) {
      return d == Dims{h} || (d.size() == 1 && d[0] == h) ||
             Broadcastable(d, Dims{b, nseq, h});
    };
    if (!vec(p->in[2]) || !vec(p->in[3]) ||
        !Broadcastable(p->in[4], Dims{dv}) || !real_out(0) || !real_out(1) ||
        p->outs[0] != Dims{b, nseq, value_dim} || p->outs[1] != state) {
      return false;
    }
    if (p->has_valid_len) {
      const Dims& m = p->in[6];
      const bool ok = (m.size() == 2 && Broadcastable(m, Dims{b, nseq})) ||
                      (m.size() == 1 && (m[0] == nseq || m[0] == b));
      if (!ok) return false;
    }
    p->value = eps;
    p->exponent = norm_eps;
    p->mode = mode;
    p->heads = h;
    p->kv_heads = hk;
    p->head_dim = dk;
    p->groups = dv;
    p->exclusive = gate == "sigmoid";
    return AddOtherInputs(ctx, op, p);
  }
  if (n == "odml.qkv_norm_rope") {
    double eps = 1e-6, min_t = 1, max_t = 1e6, prop = 1;
    int64_t heads = 0, kv = 0, dim = 0;
    bool seen = false, vnorm = false;
    rval("epsilon", &eps);
    rval("min_timescale", &min_t);
    rval("max_timescale", &max_t);
    rval("proportion", &prop);
    flag("has_v_norm", &seen, &vnorm);
    if (!ival("num_heads", &heads) || !ival("num_kv_heads", &kv) ||
        !ival("head_dim", &dim) || heads < 1 || kv < 1 || dim < 2 ||
        dim % 2 != 0 || !(eps > 0) || !(min_t > 0) || max_t < min_t ||
        prop < 0 || prop > 1 ||
        std::fabs(prop * static_cast<double>(dim / 2) -
                  std::round(prop * static_cast<double>(dim / 2))) > 1e-4 ||
        !LoadOutputs(ctx, op, 4, 4, false, p) || p->outputs.size() != 3) {
      return false;
    }
    LiteRtElementType pos_t;
    if (!fp32_in(0) ||
        !AddDataInput(ctx, op, 1, false, kTypeInt32 | kTypeFloat, p, &pos_t) ||
        !fp32_in(2) || !fp32_in(3) || !real_out(0) || !real_out(1) ||
        !real_out(2)) {
      return false;
    }
    const Dims& x = p->in[0];
    if (x.size() != 3 || x[2] != (heads + 2 * kv) * dim) return false;
    const int64_t b = x[0], seq = x[1];
    const Dims& pos = p->in[1];
    const bool pos_ok = (pos.size() == 1 && (pos[0] == seq || pos[0] == 1)) ||
                        (pos.size() == 2 && Broadcastable(pos, Dims{b, seq}));
    if (!pos_ok || !Broadcastable(p->in[2], Dims{dim}) ||
        !Broadcastable(p->in[3], Dims{dim}) ||
        p->outs[0] != Dims{b, heads, seq, dim} ||
        p->outs[1] != Dims{b, kv, seq, dim} ||
        p->outs[2] != Dims{b, kv, seq, dim}) {
      return false;
    }
    p->value = eps;
    p->scale = min_t;
    p->exponent = max_t;
    p->proportion = prop;
    p->heads = heads;
    p->kv_heads = kv;
    p->head_dim = dim;
    p->approximate = vnorm;
    return AddOtherInputs(ctx, op, p);
  }
  return false;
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
    case kLiteRtOpCodeTflLogSoftmax:
      return PlanUnary(ctx, op, code, p);
    case kLiteRtOpCodeTflSquare:
    case kLiteRtOpCodeTflHardSwish:
    case kLiteRtOpCodeTflGelu:
    case kLiteRtOpCodeTflL2Normalization:
    case kLiteRtOpCodeTflLogicalNot:
      return PlanMath(ctx, op, code, p);
    case kLiteRtOpCodeTflAdd:
    case kLiteRtOpCodeTflSub:
    case kLiteRtOpCodeTflMul:
    case kLiteRtOpCodeTflDiv:
    case kLiteRtOpCodeTflMaximum:
    case kLiteRtOpCodeTflMinimum:
    case kLiteRtOpCodeTflPow:
    case kLiteRtOpCodeTflSquaredDifference:
      return PlanBinary(ctx, op, code, p);
    case kLiteRtOpCodeTflPrelu:
      return PlanPrelu(ctx, op, p);
    case kLiteRtOpCodeTflFloorDiv:
    case kLiteRtOpCodeTflFloorMod:
      return PlanFloorDivMod(ctx, op, code, p);
    case kLiteRtOpCodeTflAddN:
      return PlanAddN(ctx, op, p);
    case kLiteRtOpCodeTflZerosLike:
    case kLiteRtOpCodeTflFill:
      return PlanFill(ctx, op, code, p);
    case kLiteRtOpCodeTflShape:
      return PlanShape(ctx, op, p);
    case kLiteRtOpCodeTflRange:
      return PlanRange(ctx, op, p);
    case kLiteRtOpCodeTflFullyConnected:
      return PlanFullyConnected(ctx, op, p);
    case kLiteRtOpCodeTflConv2d:
      return PlanConv(ctx, op, false, p);
    case kLiteRtOpCodeTflDepthwiseConv2d:
      return PlanConv(ctx, op, true, p);
    case kLiteRtOpCodeTflAveragePool2d:
    case kLiteRtOpCodeTflMaxPool2d:
    case kLiteRtOpCodeTflL2Pool2d:
      return PlanPool(ctx, op, code, p);
    case kLiteRtOpCodeTflSoftmax:
      return PlanSoftmax(ctx, op, p);
    case kLiteRtOpCodeTflReshape:
    case kLiteRtOpCodeTflSqueeze:
    case kLiteRtOpCodeTflExpandDims:
      return PlanReshape(ctx, op, p);
    case kLiteRtOpCodeTflConcatenation:
      return PlanConcat(ctx, op, p);
    case kLiteRtOpCodeTflMean:
    case kLiteRtOpCodeTflSum:
    case kLiteRtOpCodeTflReduceMax:
    case kLiteRtOpCodeTflReduceMin:
    case kLiteRtOpCodeTflReduceProd:
      return PlanReduce(ctx, op, code, p);
    case kLiteRtOpCodeTflTranspose:
      return PlanTranspose(ctx, op, p);
    case kLiteRtOpCodeTflPad:
      return PlanPad(ctx, op, false, p);
    case kLiteRtOpCodeTflPadv2:
      return PlanPad(ctx, op, true, p);
    case kLiteRtOpCodeTflMirrorPad:
      return PlanMirrorPad(ctx, op, p);
    case kLiteRtOpCodeTflBatchMatmul:
      return PlanBatchMatmul(ctx, op, p);
    case kLiteRtOpCodeTflSlice:
      return PlanSlice(ctx, op, p);
    case kLiteRtOpCodeTflBroadcastTo:
      return PlanBroadcastTo(ctx, op, p);
    case kLiteRtOpCodeTflDynamicUpdateSlice:
      return PlanDynamicUpdateSlice(ctx, op, p);
    case kLiteRtOpCodeTflCast:
      return PlanCast(ctx, op, p);
    case kLiteRtOpCodeTflLess:
    case kLiteRtOpCodeTflGreater:
    case kLiteRtOpCodeTflEqual:
    case kLiteRtOpCodeTflNotEqual:
    case kLiteRtOpCodeTflLessEqual:
    case kLiteRtOpCodeTflGreaterEqual:
      return PlanCompare(ctx, op, code, p);
    case kLiteRtOpCodeTflLogicalAnd:
    case kLiteRtOpCodeTflLogicalOr:
      return PlanLogical(ctx, op, code, p);
    case kLiteRtOpCodeTflSelect:
      return PlanSelect(ctx, op, false, p);
    case kLiteRtOpCodeTflSelectV2:
      return PlanSelect(ctx, op, true, p);
    case kLiteRtOpCodeTflReduceAll:
      return PlanReduceAll(ctx, op, false, p);
    case kLiteRtOpCodeTflReduceAny:
      return PlanReduceAll(ctx, op, true, p);
    case kLiteRtOpCodeTflGatherNd:
      return PlanGatherNd(ctx, op, p);
    case kLiteRtOpCodeTflEmbeddingLookup:
      return PlanEmbeddingLookup(ctx, op, p);
    case kLiteRtOpCodeTflPack:
      return PlanPack(ctx, op, p);
    case kLiteRtOpCodeTflArgMax:
    case kLiteRtOpCodeTflArgMin:
      return PlanArgReduce(ctx, op, code, p);
    case kLiteRtOpCodeTflCumsum:
      return PlanCumsum(ctx, op, p);
    case kLiteRtOpCodeTflTopkV2:
      return PlanTopK(ctx, op, p);
    case kLiteRtOpCodeTflStridedSlice:
      return PlanStridedSlice(ctx, op, p);
    case kLiteRtOpCodeTflSplit:
    case kLiteRtOpCodeTflSplitV:
    case kLiteRtOpCodeTflUnpack:
      return PlanSplit(ctx, op, code, p);
    case kLiteRtOpCodeTflTile:
      return PlanTile(ctx, op, p);
    case kLiteRtOpCodeTflReverseV2:
      return PlanReverse(ctx, op, p);
    case kLiteRtOpCodeTflGather:
      return PlanGather(ctx, op, p);
    case kLiteRtOpCodeTflOneHot:
      return PlanOneHot(ctx, op, p);
    case kLiteRtOpCodeTflScatterNd:
      return PlanScatterNd(ctx, op, p);
    case kLiteRtOpCodeTflSegmentSum:
    case kLiteRtOpCodeTflUnsortedSegmentSum:
    case kLiteRtOpCodeTflUnsortedSegmentMax:
    case kLiteRtOpCodeTflUnsortedSegmentMin:
    case kLiteRtOpCodeTflUnsortedSegmentProd:
      return PlanSegment(ctx, op, code, p);
    case kLiteRtOpCodeTflTransposeConv:
      return PlanTransposeConv(ctx, op, p);
    case kLiteRtOpCodeTflResizeBilinear:
      return PlanResize(ctx, op, false, p);
    case kLiteRtOpCodeTflResizeNearestNeighbor:
      return PlanResize(ctx, op, true, p);
    case kLiteRtOpCodeTflSpaceToDepth:
    case kLiteRtOpCodeTflDepthToSpace:
      return PlanSpaceDepth(ctx, op, code, p);
    case kLiteRtOpCodeTflSpaceToBatchNd:
    case kLiteRtOpCodeTflBatchToSpaceNd:
      return PlanSpaceBatch(ctx, op, code, p);
    case kLiteRtOpCodeTflCustom:
      return PlanCustom(ctx, op, p);
    case kLiteRtOpCodeTflRank:
      return PlanRank(ctx, op, p);
    case kLiteRtOpCodeTflBroadcastArgs:
      return PlanBroadcastArgs(ctx, op, p);
    case kLiteRtOpCodeTflAtan2:
      return PlanAtan2(ctx, op, p);
    case kLiteRtOpCodeTflBitwiseXor:
    case kLiteRtOpCodeTflRightShift:
      return PlanIntBits(ctx, op, code, p);
    case kLiteRtOpCodeTflBitcast:
      return PlanBitcast(ctx, op, p);
    case kLiteRtOpCodeTflMatrixDiag:
    case kLiteRtOpCodeTflMatrixSetDiag:
      return PlanMatrixDiag(ctx, op, code, p);
    case kLiteRtOpCodeTflLocalResponseNormalization:
      return PlanLrn(ctx, op, p);
    case kLiteRtOpCodeTflDilate:
      return PlanDilate(ctx, op, p);
    case kLiteRtOpCodeTflConv3d:
      return PlanConv3d(ctx, op, false, p);
    case kLiteRtOpCodeTflConv3dTranspose:
      return PlanConv3d(ctx, op, true, p);
    case kLiteRtOpCodeTflSparseToDense:
      return PlanSparseToDense(ctx, op, p);
    case kLiteRtOpCodeTflWhere:
      return PlanWhere(ctx, op, p);
    case kLiteRtOpCodeTflUnique:
      return PlanUnique(ctx, op, p);
    case kLiteRtOpCodeTflNonMaxSuppressionV4:
      return PlanNms(ctx, op, false, p);
    case kLiteRtOpCodeTflNonMaxSuppressionV5:
      return PlanNms(ctx, op, true, p);
    case kLiteRtOpCodeShloLogistic:
    case kLiteRtOpCodeShloAdd:
    case kLiteRtOpCodeShloDivide:
    case kLiteRtOpCodeShloMultiply:
    case kLiteRtOpCodeShloMaximum:
    case kLiteRtOpCodeShloMinimum:
    case kLiteRtOpCodeShloSubtract:
    case kLiteRtOpCodeShloPower:
    case kLiteRtOpCodeShloAbs:
    case kLiteRtOpCodeShloCosine:
    case kLiteRtOpCodeShloExponential:
    case kLiteRtOpCodeShloFloor:
    case kLiteRtOpCodeShloLog:
    case kLiteRtOpCodeShloNegate:
    case kLiteRtOpCodeShloRsqrt:
    case kLiteRtOpCodeShloTanh:
    case kLiteRtOpCodeShloSelect:
    case kLiteRtOpCodeShloReshape:
    case kLiteRtOpCodeShloConvert:
    case kLiteRtOpCodeShloConcatenate:
    case kLiteRtOpCodeShloShiftLeft:
    case kLiteRtOpCodeShloIota:
    case kLiteRtOpCodeShloDynamicSlice:
    case kLiteRtOpCodeShloDynamicUpdateSlice:
    case kLiteRtOpCodeShloCbrt:
    case kLiteRtOpCodeShloRemainder:
    case kLiteRtOpCodeShloAnd:
    case kLiteRtOpCodeShloOr:
    case kLiteRtOpCodeShloClamp:
      return PlanShlo(ctx, op, code, p);
    case kLiteRtOpCodeShloComposite:
      return PlanComposite(ctx, op, p);
    default:
      return false;
  }
}

// QUANTIZE (fp to quantized, or requantize) and DEQUANTIZE (quantized or fp16
// to fp), lowered with quantizelinear and dequantizelinear by LowerTyped.
// FAKE_QUANT is not offered: the host has no getter for its min/max/num_bits
// options.
bool PlanQuantize(const LiteRtCompilerContext* ctx, LiteRtOp op,
                  LiteRtOpCode code, Plan* p) {
  p->kind = Kind::kCast;
  p->code = code;
  const bool quantize = code == kLiteRtOpCodeTflQuantize;
  return LoadOutput(ctx, op, 1, 1, true, quantize ? kTypeQuant : kTypeReal,
                    p) &&
         AddDataInput(
             ctx, op, 0, true,
             quantize ? kTypeReal | kTypeQuant : kTypeQuant | kTypeFloat, p,
             &p->in_type) &&
         p->in[0] == p->out &&
         (p->in_q[0].present() || p->out_q[0].present() ||
          p->in_type != p->type);
}

bool AnyQuant(const std::vector<Quant>& q) {
  for (const Quant& v : q) {
    if (v.present()) return true;
  }
  return false;
}

bool IsQuantOp(const Plan& p) {
  return p.kind == Kind::kCast && (p.code == kLiteRtOpCodeTflQuantize ||
                                   p.code == kLiteRtOpCodeTflDequantize);
}

// Kinds that only move, select or compare stored values: with one per-tensor
// quantization shared by all their quantized operands they run on the stored
// integers.
bool MovesValues(const Plan& p) {
  switch (p.kind) {
    case Kind::kReshape:
    case Kind::kTranspose:
    case Kind::kPad:
    case Kind::kSlice:
    case Kind::kBroadcastTo:
    case Kind::kDynUpdateSlice:
    case Kind::kSelect:
    case Kind::kGatherNd:
    case Kind::kEmbeddingLookup:
    case Kind::kPack:
    case Kind::kFill:
    case Kind::kStridedSlice:
    case Kind::kSplit:
    case Kind::kTile:
    case Kind::kReverse:
    case Kind::kMirrorPad:
    case Kind::kGather:
    case Kind::kOneHot:
    case Kind::kSpaceDepth:
    case Kind::kSpaceBatch:
    case Kind::kTopK:
    case Kind::kCompare:
    case Kind::kArgReduce:
      return true;
    case Kind::kConcat:
      return p.activation == kActNone;
    case Kind::kReduce:
      return std::string(p.mgx_op) == "reduce_max" ||
             std::string(p.mgx_op) == "reduce_min";
    case Kind::kResize:
      return p.nearest;
    default:
      return false;
  }
}

// Kinds that know about quantized operands (as raw values or through the
// compute type).
bool QuantAware(Kind kind) {
  switch (kind) {
    case Kind::kUnary:
    case Kind::kBinary:
    case Kind::kFullyConnected:
    case Kind::kConv:
    case Kind::kPool:
    case Kind::kSoftmax:
    case Kind::kReshape:
    case Kind::kConcat:
    case Kind::kReduce:
    case Kind::kTranspose:
    case Kind::kPad:
    case Kind::kBatchMatmul:
    case Kind::kSlice:
    case Kind::kBroadcastTo:
    case Kind::kDynUpdateSlice:
    case Kind::kCast:
    case Kind::kCompare:
    case Kind::kSelect:
    case Kind::kGatherNd:
    case Kind::kEmbeddingLookup:
    case Kind::kPack:
    case Kind::kMath:
    case Kind::kFloorDivMod:
    case Kind::kAddN:
    case Kind::kFill:
    case Kind::kArgReduce:
    case Kind::kTopK:
    case Kind::kStridedSlice:
    case Kind::kSplit:
    case Kind::kTile:
    case Kind::kReverse:
    case Kind::kMirrorPad:
    case Kind::kGather:
    case Kind::kOneHot:
    case Kind::kTransposeConv:
    case Kind::kResize:
    case Kind::kSpaceDepth:
    case Kind::kSpaceBatch:
      return true;
    default:
      return false;
  }
}

// Kinds that take packed int4 weights (dequantized before use).
bool TakesInt4(const Plan& p) {
  switch (p.kind) {
    case Kind::kFullyConnected:
    case Kind::kConv:
    case Kind::kBatchMatmul:
    case Kind::kEmbeddingLookup:
    case Kind::kTransposeConv:
      return true;
    case Kind::kCast:
      return p.code == kLiteRtOpCodeTflDequantize;
    default:
      return false;
  }
}

// Kinds that run in fp32 when their type is bf16 or fp64 (MIGraphX's GEMM,
// convolution and pooling kernels do not cover these types on every target).
bool WidensToF32(Kind kind) {
  switch (kind) {
    case Kind::kFullyConnected:
    case Kind::kConv:
    case Kind::kPool:
    case Kind::kBatchMatmul:
    case Kind::kTransposeConv:
    case Kind::kResize:
      return true;
    default:
      return false;
  }
}

// The element type the values of an op are compared and moved in.
LiteRtElementType DataType(const Plan& p) {
  return p.kind == Kind::kCompare || p.kind == Kind::kArgReduce ||
                 p.kind == Kind::kCast
             ? p.in_type
             : p.type;
}

std::vector<LiteRtElementType> OutTypes(const Plan& p) {
  return p.outputs.empty() ? std::vector<LiteRtElementType>{p.type}
                           : p.out_types;
}

// True if every operand of the data type carries the same per-tensor
// quantization.
bool SharesQuant(const Plan& p, Quant* shared) {
  const LiteRtElementType data = DataType(p);
  const Quant* ref = nullptr;
  auto check = [&](LiteRtElementType t, const Quant& q) {
    if (t != data) return true;  // indices, conditions, bool results
    if (!q.present()) return false;
    if (!ref) ref = &q;
    return q == *ref;
  };
  for (size_t i = 0; i < p.in_types.size(); ++i) {
    if (!check(p.in_types[i], p.in_q[i])) return false;
  }
  const std::vector<LiteRtElementType> outs = OutTypes(p);
  for (size_t i = 0; i < outs.size(); ++i) {
    if (!check(outs[i], i < p.out_q.size() ? p.out_q[i] : Quant()))
      return false;
  }
  if (!ref || ref->axis >= 0 || ref->block > 0) return false;
  *shared = *ref;
  return true;
}

// Chooses how the op handles its element types (see Plan::compute).
bool ResolveCompute(Plan* p) {
  bool sub_byte = false;
  for (LiteRtElementType t : p->in_types) sub_byte |= IsSubByteType(t);
  if (sub_byte && !TakesInt4(*p)) return false;
  if (p->kind == Kind::kCast && !IsQuantOp(*p)) {
    // CAST converts the stored values.
    if (sub_byte) return false;
    p->in_q.assign(p->in_q.size(), Quant());
    p->out_q.assign(p->out_q.size(), Quant());
    return true;
  }
  if (!AnyQuant(p->in_q) && !AnyQuant(p->out_q)) {
    if (WidensToF32(p->kind) && (p->type == kLiteRtElementTypeBFloat16 ||
                                 p->type == kLiteRtElementTypeFloat64)) {
      p->compute = kLiteRtElementTypeFloat32;
    }
    static const bool attn_fp16 = [] {
      const char* e = std::getenv("LITERT_AMD_ATTN_FP16");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (attn_fp16 && p->kind == Kind::kBatchMatmul &&
        p->type == kLiteRtElementTypeFloat32) {
      p->compute = kLiteRtElementTypeFloat16;
    }
    return true;
  }
  if (!QuantAware(p->kind)) return false;
  Quant shared;
  if (!sub_byte && MovesValues(*p) && SharesQuant(*p, &shared)) {
    if (p->kind == Kind::kPad && p->code == kLiteRtOpCodeTflPad)
      p->value = static_cast<double>(shared.zero_points[0]);
    return true;
  }
  // The op runs in floating point. Every operand of its data type must then be
  // quantized or real.
  const LiteRtElementType data = DataType(*p);
  for (size_t i = 0; i < p->in_types.size(); ++i) {
    if (p->in_types[i] == data && !p->in_q[i].present() && !IsRealType(data))
      return false;
  }
  const std::vector<LiteRtElementType> outs = OutTypes(*p);
  for (size_t i = 0; i < outs.size(); ++i) {
    const bool q = i < p->out_q.size() && p->out_q[i].present();
    if (q && IsSubByteType(outs[i])) return false;
    if (outs[i] == data && !q && !IsRealType(data)) return false;
  }
  // PADV2's value is a stored value of the input's quantization.
  if (p->kind == Kind::kPad && p->code == kLiteRtOpCodeTflPadv2) return false;
  p->compute = kLiteRtElementTypeFloat32;
  if (!p->out_q[0].present() && (p->type == kLiteRtElementTypeFloat32 ||
                                 p->type == kLiteRtElementTypeFloat16)) {
    p->compute = p->type;
  }
  // LITERT_AMD_FC_FP16=1: hybrid (quantized weight) FULLY_CONNECTED runs in
  // fp16 -- activations converted, weights dequantized to fp16, results
  // converted back -- while every other op keeps its own type.
  static const bool fc_fp16 = [] {
    const char* e = std::getenv("LITERT_AMD_FC_FP16");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  if (fc_fp16 && p->kind == Kind::kFullyConnected &&
      p->compute == kLiteRtElementTypeFloat32 && !p->out_q[0].present() &&
      p->type == kLiteRtElementTypeFloat32) {
    p->compute = kLiteRtElementTypeFloat16;
  }
  return true;
}

// MakePlan, plus the ops that only exist through quantization, and the compute
// type.
bool MakeTypedPlan(const LiteRtCompilerContext* ctx, LiteRtOp op, Plan* p) {
  LiteRtOpCode code = kLiteRtOpCodeTflCustom;
  if (ctx->get_op_code(op, &code) != kLiteRtStatusOk) return false;
  const bool ok =
      code == kLiteRtOpCodeTflQuantize || code == kLiteRtOpCodeTflDequantize
          ? PlanQuantize(ctx, op, code, p)
          : MakePlan(ctx, op, p);
  return ok && ResolveCompute(p);
}

// Set by the plugin before lowering, on the lowering thread: the program will
// be compiled for MIGraphX's gpu target.
thread_local bool g_gemv_target_gpu = false;

// Instruction handles are owned here and released with the builder.
class Builder {
 public:
  Builder(const LiteRtCompilerContext* ctx, const mgx::Api& api, Handle module,
          WeightSink* sink, std::vector<uint32_t>* weights)
      : ctx_(ctx), api_(api), module_(module), sink_(sink), weights_(weights) {}

  bool AddParameter(LiteRtTensor tensor, const std::string& name) {
    LiteRtRankedTensorType type;
    Owned shape(api_.shape_destroy);
    if (!ValueTensor(ctx_, tensor, &type) || !MakeShapeFor(type, &shape))
      return false;
    Owned ins(api_.instruction_destroy);
    if (api_.module_add_parameter(ins.out(), module_, name.c_str(),
                                  shape.get()) != kSuccess) {
      return false;
    }
    values_[tensor] = Remember(std::move(ins));
    params_.insert(tensor);
    return true;
  }

  // The custom attention, KV cache and GDN operators exist and their kernels
  // load on this GPU. Otherwise the generic lowering is used, instead of a
  // program that compiles and then fails at run time.
  bool KvOpsUsable() const {
    return g_gemv_target_gpu && mgx::KvOpsAvailable() &&
           mgx::PrepareKvOpsKernels(api_);
  }

  // LITERT_AMD_KV_INPLACE=1: odml.cache_update writes the new entries into the
  // cache it is given (amd_kv_update) instead of producing a full copy. The
  // program then modifies its cache inputs, so the caller should bind the same
  // buffer as input and output. Only for a cache that is a subgraph input with
  // no other reader.
  bool KvInplaceEligible(LiteRtTensor cache) const {
    static const bool on = [] {
      const char* e = std::getenv("LITERT_AMD_KV_INPLACE");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    LiteRtParamIndex uses = 0;
    return on && KvOpsUsable() && params_.count(cache) != 0 &&
           overrides_.count(cache) == 0 &&
           ctx_->get_num_tensor_uses(cache, &uses) == kLiteRtStatusOk &&
           uses == 1;
  }

  // Resolves an op input: an earlier result, or a constant emitted as a
  // literal.
  bool Resolve(LiteRtTensor tensor, CHandle* out) {
    if (auto it = overrides_.find(tensor); it != overrides_.end()) {
      *out = it->second;
      return true;
    }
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
        ctx_->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk ||
        !data || size != expected) {
      return false;
    }
    if (IsSubByteType(type.element_type))
      return ResolvePacked(tensor, type, data, size, out);
    if (!MakeShapeFor(type, &shape)) return false;
    if (sink_ && size >= kSharedWeightBytes) {
      CHandle shared = nullptr;
      if (SharedWeight(type, data, size, &shared)) {
        *out = values_[tensor] = shared;
        return true;
      }
    }
    Owned ins(api_.instruction_destroy);
    if (api_.module_add_literal(ins.out(), module_, shape.get(),
                                static_cast<const char*>(data)) != kSuccess) {
      return false;
    }
    *out = values_[tensor] = Remember(std::move(ins));
    return true;
  }

  // An int4 or uint4 constant: its bytes (two values each, the low nibble
  // first, packed along the last axis since that dim is even) become an int8 or
  // uint8 tensor that unpack_int4 widens.
  bool ResolvePacked(LiteRtTensor tensor, LiteRtRankedTensorType type,
                     const void* data, size_t size, CHandle* out) {
    const uint32_t last = type.layout.rank - 1;
    CHandle packed = nullptr;
    if (!PackedLiteral(type, data, size, &packed)) return false;
    CHandle y =
        Emit("unpack_int4", "{axis: " + std::to_string(last) + "}", {packed});
    if (!y) return false;
    *out = values_[tensor] = y;
    return true;
  }

  // The packed bytes of an int4 or uint4 constant as an int8 or uint8 literal
  // (two values per byte along the last axis).
  bool PackedLiteral(LiteRtRankedTensorType type, const void* data, size_t size,
                     CHandle* packed) {
    const uint32_t last = type.layout.rank - 1;
    type.element_type = type.element_type == kLiteRtElementTypeInt4
                            ? kLiteRtElementTypeInt8
                            : kLiteRtElementTypeUInt8;
    type.layout.dimensions[last] /= 2;
    *packed = nullptr;
    if (!sink_ || size < kSharedWeightBytes ||
        !SharedWeight(type, data, size, packed)) {
      *packed = Literal(type.element_type, DimsOf(type),
                        static_cast<const char*>(data));
    }
    return *packed != nullptr;
  }

  // Gathers the rows `ids` of a packed int4 constant table first and unpacks
  // only those rows, so the whole table is never widened. Returns false, with
  // nothing emitted, when the table is not such a constant or was already
  // resolved; the caller then uses the general path.
  bool GatherPackedRows(LiteRtTensor tensor, CHandle ids, int64_t ids_rank,
                        CHandle* rows) {
    if (overrides_.count(tensor) || values_.count(tensor)) return false;
    LiteRtRankedTensorType type;
    if (!ValueTensor(ctx_, tensor, &type) || !IsSubByteType(type.element_type))
      return false;
    size_t expected = 0;
    if (!PackedByteSize(type, &expected)) return false;
    LiteRtWeights weights = nullptr;
    const void* data = nullptr;
    size_t size = 0;
    if (ctx_->get_tensor_weights(tensor, &weights) != kLiteRtStatusOk ||
        ctx_->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk ||
        !data || size != expected) {
      return false;
    }
    CHandle packed = nullptr;
    if (!PackedLiteral(type, data, size, &packed)) return false;
    CHandle gathered = Emit("gather", "{axis: 0}", {packed, ids});
    if (!gathered) return false;
    *rows = Emit("unpack_int4", "{axis: " + std::to_string(ids_rank) + "}",
                 {gathered});
    return *rows != nullptr;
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
    return api_.instructions_create(arg_list.out(), args.data(), args.size()) ==
               kSuccess &&
           api_.module_add_return(ret.out(), module_, arg_list.get()) ==
               kSuccess;
  }

  // Keeps `extra` live (a composite input the formula does not otherwise read)
  // without changing `y`: the comparison against a huge constant is true for
  // every value a model actually stores.
  CHandle Anchor(CHandle y, const Dims& dims, CHandle extra,
                 const Dims& extra_dims,
                 LiteRtElementType y_type = kLiteRtElementTypeFloat32) {
    constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32;
    CHandle flat = Reshape(Convert(extra, f32),
                           {static_cast<int64_t>(Elements(extra_dims))});
    CHandle sum = Emit("reduce_sum", "{axes: [0]}", {flat});
    CHandle cond = AsBool(Emit(
        "less", "", {Broadcast(sum, {1}, dims), Constant(1e30, f32, dims)}));
    CHandle alt = Cast(sum, f32, y_type);
    return Emit("where", "", {cond, y, Broadcast(alt, {1}, dims)});
  }

  // TFLite dynamic_update_slice along one axis: start[axis] is clamped so the
  // update fits.
  CHandle ScatterAxis(CHandle cache, const Dims& cache_dims, CHandle upd,
                      const Dims& upd_dims, CHandle start_vec, int64_t axis) {
    if (axis < 0) return upd;
    const int64_t dim = cache_dims[static_cast<size_t>(axis)],
                  n = upd_dims[static_cast<size_t>(axis)];
    const Dims ones(cache_dims.size(), 1);
    const std::string at = std::to_string(axis);
    CHandle start = Emit("contiguous", "",
                         {Emit("slice",
                               "{axes: [0], starts: [" + at + "], ends: [" +
                                   std::to_string(axis + 1) + "]}",
                               {start_vec})});
    start = Emit("min", "",
                 {Emit("max", "", {start, IntLiteral({0}, {1})}),
                  IntLiteral({static_cast<int32_t>(dim - n)}, {1})});
    CHandle index = Broadcast(Reshape(start, ones), ones, upd_dims);
    if (n > 1) {
      std::vector<int32_t> offsets(static_cast<size_t>(n));
      for (size_t i = 0; i < offsets.size(); ++i)
        offsets[i] = static_cast<int32_t>(i);
      Dims along = ones;
      along[static_cast<size_t>(axis)] = n;
      index =
          Emit("add", "",
               {index, Broadcast(IntLiteral(offsets, along), along, upd_dims)});
    }
    return Emit("scatter_none", "{axis: " + at + "}",
                {cache, Emit("contiguous", "", {index}), upd});
  }

  // odml.rms_norm, odml.swiglu, odml.short_conv_step, odml.cache_update,
  // odml.sdpa_transposed, odml.gated_delta_block and odml.qkv_norm_rope. See
  // PlanComposite for the shapes each accepts.
  std::vector<CHandle> Composite(const Plan& p,
                                 const std::vector<CHandle>& in) {
    constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32;
    auto rms = [&](CHandle x, CHandle w, const Dims& xdims, const Dims& wdims,
                   double eps) {
      Dims red = xdims;
      red.back() = 1;
      CHandle mean = Emit("reduce_mean",
                          "{axes: [" + std::to_string(xdims.size() - 1) + "]}",
                          {Emit("mul", "", {x, x})});
      CHandle inv =
          Emit("rsqrt", "", {Emit("add", "", {mean, Constant(eps, f32, red)})});
      return Emit("mul", "",
                  {Emit("mul", "", {x, Broadcast(inv, red, xdims)}),
                   Broadcast(w, wdims, xdims)});
    };
    auto silu = [&](CHandle x) {
      return Emit("mul", "", {x, Emit("sigmoid", "", {x})});
    };
    const std::string& n = p.attrs;
    if (n == "odml.rms_norm")
      return std::vector<CHandle>{rms(in[0], in[1], p.in[0], p.in[1], p.value)};
    if (n == "odml.swiglu") {
      const int64_t axis = static_cast<int64_t>(p.in[0].size()) - 1;
      return std::vector<CHandle>{
          Emit("mul", "",
               {silu(Cut(in[0], axis, 0, p.groups)),
                Cut(in[0], axis, p.groups, p.groups * 2)})};
    }
    if (n == "odml.short_conv_step" && (p.in[0][1] > 1 || p.has_valid_len)) {
      // A chunk of T tokens: y[t] = sum over taps of w[i] * ext[t + i] for ext
      // = [state; x], then the new state is the taps - 1 values of ext that
      // follow the valid tokens.
      const int64_t b = p.in[0][0], t = p.in[0][1], c = p.in[0][2],
                    k = p.groups;
      const Dims full = {b, t, c}, tap = {p.in[2][0], 1, c};
      CHandle ext = Emit("concat", "{axis: 1}", {in[1], in[0]});
      CHandle acc = nullptr;
      for (int64_t i = 0; i < k; ++i) {
        CHandle term = Emit("mul", "",
                            {Cut(ext, 1, i, i + t),
                             Broadcast(Cut(in[2], 1, i, i + 1), tap, full)});
        acc = acc ? Emit("add", "", {acc, term}) : term;
      }
      CHandle nxt = nullptr;
      if (p.has_valid_len) {
        std::vector<int32_t> offsets(static_cast<size_t>(k - 1));
        std::iota(offsets.begin(), offsets.end(), 0);
        const Dims taps = {k - 1};
        CHandle index =
            Emit("add", "",
                 {Broadcast(in[3], {1}, taps), IntLiteral(offsets, taps)});
        index = Emit(
            "min", "",
            {Emit("max", "",
                  {index,
                   IntLiteral(std::vector<int32_t>(offsets.size(), 0), taps)}),
             IntLiteral(std::vector<int32_t>(offsets.size(),
                                             static_cast<int32_t>(t + k - 2)),
                        taps)});
        nxt =
            Emit("gather", "{axis: 1}", {ext, Emit("contiguous", "", {index})});
      } else {
        nxt = Cut(ext, 1, t, t + k - 1);
      }
      return {p.l2 ? silu(acc) : acc, nxt};
    }
    if (n == "odml.short_conv_step") {
      const int64_t b = p.in[0][0], c = p.in[0][2], k = p.groups;
      const Dims one = {b, 1, c}, tap = {p.in[2][0], 1, c};
      CHandle acc = nullptr;
      for (int64_t i = 0; i < k; ++i) {
        CHandle src = i + 1 == k ? in[0] : Cut(in[1], 1, i, i + 1);
        const Dims src_dims = i + 1 == k ? p.in[0] : one;
        CHandle term = Emit("mul", "",
                            {Broadcast(src, src_dims, one),
                             Broadcast(Cut(in[2], 1, i, i + 1), tap, one)});
        acc = acc ? Emit("add", "", {acc, term}) : term;
      }
      CHandle nxt = k == 2 ? in[0]
                           : Emit("concat", "{axis: 1}",
                                  {Cut(in[1], 1, 1, k - 1), in[0]});
      return {p.l2 ? silu(acc) : acc, nxt};
    }
    if (n == "odml.cache_update") {
      auto laid = [&](bool key, CHandle upd, Dims dims, int64_t from,
                      int64_t to) {
        if (from != to) {
          std::swap(dims[2], dims[3]);
          upd = Transpose(upd, {0, 1, 3, 2});
        }
        const Dims& cache = key ? p.in[3] : p.in[4];
        int64_t axis = -1;
        for (size_t i = 0; i < dims.size(); ++i) {
          if (dims[i] != cache[i]) axis = static_cast<int64_t>(i);
        }
        const LiteRtElementType ct = p.in_types[key ? 3 : 4];
        if (axis >= 0 && ct == p.out_types[key ? 0 : 1] &&
            (ct == kLiteRtElementTypeFloat16 || ct == f32) &&
            KvInplaceEligible(p.inputs[key ? 3 : 4])) {
          CHandle start =
              Emit("contiguous", "",
                   {Emit("slice",
                         "{axes: [0], starts: [" + std::to_string(axis) +
                             "], ends: [" + std::to_string(axis + 1) + "]}",
                         {key ? in[5] : in[6]})});
          return Emit(
              mgx::kKvUpdateOpName, "",
              {key ? in[3] : in[4], Emit("contiguous", "", {upd}), start});
        }
        return ScatterAxis(key ? in[3] : in[4], cache, upd, dims,
                           key ? in[5] : in[6], axis);
      };
      const LiteRtElementType k_type =
          p.in_types[0] == p.in_types[3] && p.in_types[3] == p.out_types[0]
              ? p.in_types[0]
              : f32;
      CHandle k = laid(true, Anchor(in[0], p.in[0], in[2], p.in[2], k_type),
                       p.in[0], p.ts[2], p.ts[0]);
      CHandle v = laid(false, in[1], p.in[1], p.ts[3], p.ts[1]);
      return {k, v};
    }
    if (n == "odml.sdpa_transposed") {
      constexpr LiteRtElementType f16 = kLiteRtElementTypeFloat16;
      const bool kv_fp16 = p.in_types[1] == f16 && p.in_types[2] == f16;
      static const bool attn_fp16 = [] {
        const char* e = std::getenv("LITERT_AMD_ATTN_FP16");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
      }();
      auto sdpa_dot = [&](CHandle a, CHandle b) {
        if (!attn_fp16) return Emit("dot", "", {a, b});
        return Convert(Emit("dot", "", {Convert(a, f16), Convert(b, f16)}),
                       f32);
      };
      const int64_t b = p.in[0][0], hq = p.heads, hkv = p.kv_heads,
                    t = p.in[0][2], d = p.head_dim, s = p.in[1][2];
      const int64_t packed = (hq / hkv) * t;
      const Dims qdims = {b, hkv, packed, d}, logits = {b, hkv, packed, s};
      CHandle q_in = in[0];
      if (kv_fp16 && in.size() >= 5) {
        const LiteRtElementType qt = p.in_types[0] == f16 ? f16 : f32;
        q_in = Anchor(q_in, p.in[0], in[4], p.in[4], qt);
      }
      static const bool sdpa_decode_on = [] {
        const char* e = std::getenv("LITERT_AMD_SDPA_DECODE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
      }();
      if (sdpa_decode_on && KvOpsUsable() && kv_fp16 && b == 1 && t == 1 &&
          hq / hkv <= 8 && d <= 256 &&
          p.in_types[3] == kLiteRtElementTypeBool &&
          p.in[3] == Dims{1, 1, 1, s} &&
          (p.out_types[0] == f16 || p.out_types[0] == f32)) {
        CHandle q_f32 = p.in_types[0] == f16 ? Convert(q_in, f32) : q_in;
        const int64_t num_blocks =
            (s + mgx::kSdpaDecodeBlockSlots - 1) / mgx::kSdpaDecodeBlockSlots;
        const int64_t sc_len = hq * num_blocks * (d + 2);
        static std::atomic<int64_t> sdpa_alloc_serial{0};
        const int64_t s1 = sdpa_alloc_serial.fetch_add(2);
        const int32_t sc_dims[2] = {1, static_cast<int32_t>(sc_len)};
        const int64_t sc_strides[2] = {sc_len + 1 + s1, 1};
        const int32_t o_dims[4] = {1, static_cast<int32_t>(hq), 1,
                                   static_cast<int32_t>(d)};
        const int64_t o_strides[4] = {hq * d + 1 + s1 + 1, d, d, 1};
        Owned sc_shape(api_.shape_destroy), sc_alloc(api_.instruction_destroy),
            o_shape(api_.shape_destroy), o_alloc(api_.instruction_destroy);
        if (q_f32 &&
            mgx::MakeShapeStrided(api_, f32, sc_dims, sc_strides, 2,
                                  &sc_shape) &&
            api_.module_add_allocation(sc_alloc.out(), module_,
                                       sc_shape.get()) == kSuccess &&
            mgx::MakeShapeStrided(api_, p.out_types[0], o_dims, o_strides, 4,
                                  &o_shape) &&
            api_.module_add_allocation(o_alloc.out(), module_, o_shape.get()) ==
                kSuccess) {
          CHandle sc_h = Remember(std::move(sc_alloc));
          CHandle o_h = Remember(std::move(o_alloc));
          CHandle y = Emit(mgx::kSdpaDecodeOpName, "",
                           {q_f32, in[1], in[2], in[3], sc_h, o_h});
          if (y) return {y};
        }
      }
      // LITERT_AMD_SDPA_PREFILL=1: multi-query (T > 1) attention that skips the
      // 256-slot blocks no query of a tile can see, instead of scoring all S
      // slots. Needs the bool mask [1, 1, T, S].
      static const bool sdpa_prefill_on = [] {
        const char* e = std::getenv("LITERT_AMD_SDPA_PREFILL");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
      }();
      if (sdpa_prefill_on && KvOpsUsable() && kv_fp16 && b == 1 && t > 1 &&
          d == 256 && s <= mgx::kSdpaPrefillMaxSlots && hq / hkv <= 8 &&
          p.in_types[3] == kLiteRtElementTypeBool &&
          p.in[3] == Dims{1, 1, t, s} &&
          (p.out_types[0] == f16 || p.out_types[0] == f32)) {
        CHandle q_f32 = p.in_types[0] == f16 ? Convert(q_in, f32) : q_in;
        static std::atomic<int64_t> prefill_alloc_serial{0};
        const int64_t s1 = prefill_alloc_serial.fetch_add(1);
        const int32_t o_dims[4] = {1, static_cast<int32_t>(hq),
                                   static_cast<int32_t>(t),
                                   static_cast<int32_t>(d)};
        const int64_t o_strides[4] = {hq * t * d + 1 + s1, t * d, d, 1};
        Owned o_shape(api_.shape_destroy), o_alloc(api_.instruction_destroy);
        if (q_f32 &&
            mgx::MakeShapeStrided(api_, p.out_types[0], o_dims, o_strides, 4,
                                  &o_shape) &&
            api_.module_add_allocation(o_alloc.out(), module_, o_shape.get()) ==
                kSuccess) {
          CHandle o_h = Remember(std::move(o_alloc));
          CHandle y = Emit(mgx::kSdpaPrefillOpName, "",
                           {q_f32, in[1], in[2], in[3], o_h});
          if (y) return {y};
        }
      }
      CHandle scores =
          kv_fp16
              ? Convert(
                    Emit("dot", "",
                         {Reshape(
                              Cast(q_in, p.in_types[0] == f16 ? f16 : f32, f16),
                              qdims),
                          Transpose(in[1], {0, 1, 3, 2})}),
                    f32)
              : sdpa_dot(Reshape(q_in, qdims), Transpose(in[1], {0, 1, 3, 2}));
      CHandle mask_in = in[3];
      Dims md = p.in[3];
      if (md[2] != 1 &&
          md[2] !=
              packed) {  // [B, 1, T, S]: repeated for the stacked query heads
        const Dims split = {md[0], md[1], 1, t, md[3]},
                   tiled = {md[0], md[1], hq / hkv, t, md[3]};
        md = {md[0], md[1], packed, md[3]};
        mask_in =
            Reshape(Emit("contiguous", "",
                         {Broadcast(Reshape(mask_in, split), split, tiled)}),
                    md);
      }
      CHandle mask = Broadcast(mask_in, md, logits);
      CHandle filled =
          p.in_types[3] == kLiteRtElementTypeBool
              ? Emit("where", "",
                     {mask, scores, Constant(-10000.0, f32, logits)})
              : Emit("add", "", {scores, mask});
      CHandle probs = Emit("softmax", "{axis: 3}", {filled});
      if (kv_fp16) {
        CHandle y_h =
            Reshape(Emit("dot", "",
                         {Convert(probs, f16), Transpose(in[2], {0, 1, 3, 2})}),
                    p.out);
        return {Cast(y_h, f16, p.out_types[0])};
      }
      CHandle y =
          Reshape(sdpa_dot(probs, Transpose(in[2], {0, 1, 3, 2})), p.out);
      if (in.size() >= 5) y = Anchor(y, p.out, in[4], p.in[4]);
      return {y};
    }
    if (n == "odml.qkv_norm_rope") {
      const int64_t b = p.in[0][0], t = p.in[0][1], d = p.head_dim,
                    hq = p.heads, hkv = p.kv_heads, half = d / 2;
      const int64_t rotary = static_cast<int64_t>(
          std::llround(p.proportion * static_cast<double>(half)));
      const int64_t qn = hq * d, kv = hkv * d;
      CHandle q = rms(Reshape(Cut(in[0], 2, 0, qn), {b, t, hq, d}), in[2],
                      {b, t, hq, d}, p.in[2], p.value);
      CHandle k = rms(Reshape(Cut(in[0], 2, qn, qn + kv), {b, t, hkv, d}),
                      in[3], {b, t, hkv, d}, p.in[3], p.value);
      CHandle v = Reshape(Cut(in[0], 2, qn + kv, qn + 2 * kv), {b, t, hkv, d});
      if (p.approximate) {
        const Dims red = {b, t, hkv, 1}, full = {b, t, hkv, d};
        CHandle mean =
            Emit("reduce_mean", "{axes: [3]}", {Emit("mul", "", {v, v})});
        v = Emit(
            "mul", "",
            {v, Broadcast(Emit("rsqrt", "",
                               {Emit("add", "",
                                     {mean, Constant(p.value, f32, red)})}),
                          red, full)});
      }
      CHandle pos = p.in_types[1] == f32 ? in[1] : Convert(in[1], f32);
      Dims pd = p.in[1].size() == 1 ? Dims{1, p.in[1][0]} : p.in[1];
      if (p.in[1].size() == 1) pos = Reshape(pos, pd);
      pos = Reshape(Broadcast(pos, pd, {b, t}), {b, t, 1});
      std::vector<double> freq(static_cast<size_t>(half)),
          use(static_cast<size_t>(half), 0.0),
          ones(static_cast<size_t>(half), 1.0);
      for (int64_t i = 0; i < half; ++i) {
        freq[static_cast<size_t>(i)] =
            p.scale *
            std::pow(p.exponent / p.scale,
                     (2.0 * static_cast<double>(i)) / static_cast<double>(d));
        if (i < rotary) use[static_cast<size_t>(i)] = 1.0;
      }
      const Dims bh = {b, t, half};
      CHandle rad = Emit("div", "",
                         {Broadcast(pos, {b, t, 1}, bh),
                          Broadcast(Values(f32, {half}, freq), {half}, bh)});
      CHandle gate = Broadcast(Values(f32, {half}, use), {half}, bh);
      CHandle one = Broadcast(Values(f32, {half}, ones), {half}, bh);
      CHandle c = Emit("add", "",
                       {Emit("mul", "", {Emit("cos", "", {rad}), gate}),
                        Emit("mul", "", {one, Emit("sub", "", {one, gate})})});
      CHandle s = Emit("mul", "", {Emit("sin", "", {rad}), gate});
      auto rope = [&](CHandle x, int64_t heads_n) {
        const Dims hd = {b, t, heads_n, half}, wide = {b, t, 1, half};
        CHandle cb = Broadcast(Reshape(c, wide), wide, hd),
                sb = Broadcast(Reshape(s, wide), wide, hd);
        CHandle left = Cut(x, 3, 0, half), right = Cut(x, 3, half, d);
        CHandle lo =
            Emit("sub", "",
                 {Emit("mul", "", {left, cb}), Emit("mul", "", {right, sb})});
        CHandle hi =
            Emit("add", "",
                 {Emit("mul", "", {right, cb}), Emit("mul", "", {left, sb})});
        return Transpose(Emit("concat", "{axis: 3}", {lo, hi}), {0, 2, 1, 3});
      };
      return {rope(q, hq), rope(k, hkv), Transpose(v, {0, 2, 1, 3})};
    }
    // odml.gated_delta_block. q/k are L2-normalized (q also scaled by
    // 1/sqrt(Dk)); beta is sigmoid and g is -exp(a_log) * softplus(a +
    // dt_bias). The recurrence is gated_delta_update.
    const int64_t b = p.in[0][0], seq = p.in[0][1], h = p.heads,
                  hk = p.kv_heads, dk = p.head_dim, dv = p.groups;
    const int64_t key_dim = hk * dk, value_dim = h * dv;
    const Dims qdims = {b, seq, hk, dk}, vdims = {b, seq, h, dv},
               bnh = {b, seq, h};
    // LITERT_AMD_GDN=1: the whole block as one custom kernel. Two results share
    // one launch: the op returns `out`, and amd_after exposes the state buffer
    // it also wrote.
    static const bool gdn_on = [] {
      const char* e = std::getenv("LITERT_AMD_GDN");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    bool gdn_f32 = true;
    for (size_t i = 0; i < 6; ++i) gdn_f32 = gdn_f32 && p.in_types[i] == f32;
    if (gdn_on && gdn_f32 && p.out_types[0] == f32 && p.out_types[1] == f32 &&
        KvOpsUsable() && b == 1 && seq <= 256 && dk == 128 && dv == 128 &&
        p.in[2] == Dims{h} && p.in[3] == Dims{h} && p.in[4] == Dims{dv}) {
      static std::atomic<int64_t> gdn_alloc_serial{0};
      auto alloc = [&](const std::vector<int32_t>& dims) -> CHandle {
        std::vector<int64_t> strides(dims.size(), 1);
        for (size_t i = dims.size() - 1; i > 0; --i)
          strides[i - 1] = strides[i] * dims[i];
        strides[0] += 1 + gdn_alloc_serial.fetch_add(
                              1);  // unique, so that CSE keeps them apart
        Owned shape(api_.shape_destroy), ins(api_.instruction_destroy);
        if (!mgx::MakeShapeStrided(api_, f32, dims.data(), strides.data(),
                                   static_cast<int>(dims.size()), &shape) ||
            api_.module_add_allocation(ins.out(), module_, shape.get()) !=
                kSuccess)
          return nullptr;
        return Remember(std::move(ins));
      };
      CHandle valid = nullptr;
      if (p.has_valid_len) {
        const Dims md = p.in[6].size() == 1
                            ? (p.in[6][0] == seq ? Dims{1, seq} : Dims{b, 1})
                            : p.in[6];
        valid = Reshape(
            Broadcast(p.in_types[6] == f32 ? in[6] : Convert(in[6], f32), md,
                      {b, seq}),
            {seq});
      } else {
        valid = Constant(1, f32, {seq});
      }
      CHandle cfg = Values(
          f32, {3},
          std::vector<double>{p.value, p.exponent, p.exclusive ? 1.0 : 0.0});
      // The kernel reads the whole state before it writes it, so with
      // LITERT_AMD_KV_INPLACE it updates a state input in place, like the KV
      // caches.
      CHandle s_out =
          KvInplaceEligible(p.inputs[5])
              ? in[5]
              : alloc({1, static_cast<int32_t>(h), static_cast<int32_t>(dk),
                       static_cast<int32_t>(dv)});
      CHandle y_out = alloc(
          {1, static_cast<int32_t>(seq), static_cast<int32_t>(value_dim)});
      if (valid && cfg && s_out && y_out) {
        CHandle y = Emit(mgx::kGatedDeltaOpName, "",
                         {in[0], in[1], in[2], in[3], in[4], cfg, valid, in[5],
                          s_out, y_out});
        CHandle s = y ? Emit(mgx::kAfterOpName, "", {s_out, y}) : nullptr;
        if (s) return {y, s};
      }
    }
    CHandle q = Reshape(Cut(in[0], 2, 0, key_dim), qdims);
    CHandle k = Reshape(Cut(in[0], 2, key_dim, 2 * key_dim), qdims);
    CHandle v =
        Reshape(Cut(in[0], 2, 2 * key_dim, 2 * key_dim + value_dim), vdims);
    CHandle z = Cut(in[1], 2, 0, value_dim);
    CHandle beta =
        Emit("sigmoid", "", {Cut(in[1], 2, value_dim, value_dim + h)});
    CHandle a = Emit("add", "",
                     {Cut(in[1], 2, value_dim + h, value_dim + 2 * h),
                      Broadcast(in[3], p.in[3], bnh)});
    CHandle soft =
        Emit("add", "",
             {Emit("relu", "", {a}),
              Emit("log", "",
                   {Emit("add", "",
                         {Constant(1, f32, bnh),
                          Emit("exp", "",
                               {Emit("neg", "", {Emit("abs", "", {a})})})})})});
    CHandle g = Emit(
        "mul", "",
        {Emit("neg", "", {Emit("exp", "", {Broadcast(in[2], p.in[2], bnh)})}),
         soft});
    CHandle mask = nullptr;
    if (p.has_valid_len) {
      Dims md = p.in[6].size() == 1
                    ? (p.in[6][0] == seq ? Dims{1, seq} : Dims{b, 1})
                    : p.in[6];
      mask = Broadcast(p.in_types[6] == f32 ? in[6] : Convert(in[6], f32), md,
                       {b, seq});
      const Dims m4 = {b, seq, 1, 1}, m3 = {b, seq, 1};
      q = Emit("mul", "", {q, Broadcast(Reshape(mask, m4), m4, qdims)});
      beta = Emit("mul", "", {beta, Broadcast(Reshape(mask, m3), m3, bnh)});
      g = Emit("mul", "", {g, Broadcast(Reshape(mask, m3), m3, bnh)});
    }
    auto l2 = [&](CHandle x, const Dims& dims, double scale) {
      const double inv_dim = 1.0 / static_cast<double>(dims.back());
      Dims red = dims;
      red.back() = 1;
      CHandle mean = Emit("reduce_mean",
                          "{axes: [" + std::to_string(dims.size() - 1) + "]}",
                          {Emit("mul", "", {x, x})});
      CHandle inv = Emit(
          "rsqrt", "",
          {Emit("add", "", {mean, Constant(p.value * inv_dim, f32, red)})});
      return Emit("mul", "",
                  {Emit("mul", "", {x, Broadcast(inv, red, dims)}),
                   Constant(scale * std::sqrt(inv_dim), f32, dims)});
    };
    q = l2(q, qdims, 1.0 / std::sqrt(static_cast<double>(dk)));
    k = l2(k, qdims, 1.0);
    Plan rec = p;
    rec.axes = {b, h, hk, seq, dk, dv};
    rec.mode = p.mode;
    rec.in_type = f32;
    rec.has_valid_len = p.has_valid_len && seq > 1;
    rec.outs = {{b, h, seq, dv}, {b, h, dk, dv}};
    std::vector<CHandle> args = {
        Transpose(q, {0, 2, 1, 3}), Transpose(k, {0, 2, 1, 3}),
        Transpose(v, {0, 2, 1, 3}), Transpose(beta, {0, 2, 1}),
        Transpose(g, {0, 2, 1}),    in[5]};
    if (rec.has_valid_len) {
      std::vector<double> pos(static_cast<size_t>(seq));
      for (int64_t i = 0; i < seq; ++i)
        pos[static_cast<size_t>(i)] = static_cast<double>(i + 1);
      CHandle weighted = Emit(
          "mul", "",
          {mask, Broadcast(Values(f32, {1, seq}, pos), {1, seq}, {b, seq})});
      CHandle mx = Cut(weighted, 1, 0, 1);
      for (int64_t t = 1; t < seq; ++t)
        mx = Emit("max", "", {mx, Cut(weighted, 1, t, t + 1)});
      args.push_back(Reshape(mx, {b}));
    }
    const std::vector<CHandle> core = GatedDelta(rec, args);
    const Dims nh = {b, seq, h, dv};
    CHandle out = Transpose(core.empty() ? nullptr : core[0], {0, 2, 1, 3});
    CHandle zw = Reshape(z, nh);
    CHandle gate = p.exclusive ? Emit("sigmoid", "", {zw}) : silu(zw);
    out = Emit("mul", "", {rms(out, in[4], nh, p.in[4], p.exponent), gate});
    if (mask) {
      CHandle nz = Convert(
          AsBool(Emit(
              "not", "",
              {AsBool(Emit("equal", "", {mask, Constant(0, f32, {b, seq})}))})),
          f32);
      const Dims m4 = {b, seq, 1, 1};
      out = Emit("mul", "", {out, Broadcast(Reshape(nz, m4), m4, nh)});
    }
    return {Reshape(out, {b, seq, value_dim}),
            core.size() < 2 ? nullptr : core[1]};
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
        y = p.mgx_op ? Emit(p.mgx_op, p.attrs, {in[0]})
                     : Activate(in[0], p.activation, p.type, p.out);
        break;
      case Kind::kBinary:
        y = Activate(Emit(p.mgx_op, "",
                          {Broadcast(in[0], p.in[0], p.out),
                           Broadcast(in[1], p.in[1], p.out)}),
                     p.activation, p.type, p.out);
        break;
      case Kind::kFullyConnected: {
        const int64_t k = p.in[0].back(), n = p.in[1][0];
        const Dims flat = {static_cast<int64_t>(Elements(p.in[0])) / k, n};
        CHandle x = p.in[0].size() == 2 ? in[0] : Reshape(in[0], {flat[0], k});
        y = Emit("dot", "",
                 {x, Emit("transpose", "{permutation: [1, 0]}", {in[1]})});
        if (p.has_bias)
          y = Emit("add", "", {y, Broadcast(in[2], p.in[2], flat)});
        y = Activate(y, p.activation, p.type, flat);
        if (p.out != flat) y = Reshape(y, p.out);
        break;
      }
      case Kind::kConv: {
        const Dims nchw = {p.out[0], p.out[3], p.out[1], p.out[2]};
        CHandle x = Transpose(in[0], {0, 3, 1, 2});
        CHandle w =
            Transpose(in[1], p.depthwise ? Dims{3, 0, 1, 2} : Dims{0, 3, 1, 2});
        y = Emit("convolution",
                 "{padding: " + List({p.pad[0], p.pad[1], p.pad[2], p.pad[3]}) +
                     ", stride: " + List({p.stride[0], p.stride[1]}) +
                     ", dilation: " + List({p.dilation[0], p.dilation[1]}) +
                     ", group: " + std::to_string(p.groups) + "}",
                 {x, w});
        if (p.has_bias) {
          y = Emit(
              "add", "",
              {y, Emit("broadcast", "{axis: 1, out_lens: " + List(nchw) + "}",
                       {in[2]})});
        }
        y = Transpose(Activate(y, p.activation, p.type, nchw), {0, 2, 3, 1});
        break;
      }
      case Kind::kPool: {
        const Dims nchw = {p.out[0], p.out[3], p.out[1], p.out[2]};
        CHandle x = Transpose(in[0], {0, 3, 1, 2});
        if (p.l2) x = Emit("mul", "", {x, x});
        y = Emit(
            "pooling",
            std::string("{mode: ") +
                (p.average ? "0" : "1") +  // pooling_mode: average, max
                ", padding: " + List({p.pad[0], p.pad[1], p.pad[2], p.pad[3]}) +
                ", stride: " + List({p.stride[0], p.stride[1]}) +
                ", lengths: " + List({p.window[0], p.window[1]}) + "}",
            {x});
        if (p.l2) y = Emit("sqrt", "", {y});
        y = Transpose(Activate(y, p.activation, p.type, nchw), {0, 2, 3, 1});
        break;
      }
      case Kind::kSoftmax:
        y = Emit("softmax", "{axis: " + std::to_string(p.axis) + "}", {in[0]});
        break;
      case Kind::kReshape:
        y = Reshape(in[0], p.out);
        break;
      case Kind::kConcat:
        y = Activate(
            Emit("concat", "{axis: " + std::to_string(p.axis) + "}", in),
            p.activation, p.type, p.out);
        break;
      case Kind::kReduce:
        y = Emit(p.mgx_op, "{axes: " + List(p.axes) + "}", {in[0]});
        if (y && !p.keep_dims) y = Reshape(y, p.out);
        break;
      case Kind::kTranspose:
        y = Transpose(in[0], p.axes);
        break;
      case Kind::kPad:
        y = Emit("pad",
                 "{pads: " + List(p.axes) +
                     (p.code == kLiteRtOpCodeTflPadv2 || p.value != 0
                          ? ", value: " + Num(p.value)
                          : std::string()) +
                     "}",
                 {in[0]});
        break;
      case Kind::kBatchMatmul: {
        Dims swap(p.in[0].size());
        for (size_t i = 0; i < swap.size(); ++i)
          swap[i] = static_cast<int64_t>(i);
        std::swap(swap[swap.size() - 1], swap[swap.size() - 2]);
        y = Emit("dot", "",
                 {p.adj_x ? Transpose(in[0], swap) : in[0],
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
        y = axes.empty()
                ? in[0]
                : Emit("contiguous", "",
                       {Emit("slice",
                             "{axes: " + List(axes) + ", starts: " +
                                 List(starts) + ", ends: " + List(ends) + "}",
                             {in[0]})});
        break;
      }
      case Kind::kBroadcastTo:
        y = Emit("contiguous", "", {Broadcast(in[0], p.in[0], p.out)});
        break;
      case Kind::kDynUpdateSlice:
        y = DynamicUpdateSlice(p, in);
        break;
      case Kind::kCast:
        if (p.type == kLiteRtElementTypeBool) {
          // TFLite casts to bool as x != 0, but MIGraphX's convert truncates to
          // the low byte (0.5 -> 0, 256 -> 0), so this is not(equal(x, 0)).
          y = AsBool(Emit("not", "",
                          {AsBool(Emit("equal", "",
                                       {in[0], Broadcast(Zero(p.in_type), {1},
                                                         p.in[0])}))}));
        } else {
          y = Convert(in[0], p.type);
        }
        break;
      case Kind::kCompare: {
        CHandle a = Broadcast(in[0], p.in[0], p.out),
                b = Broadcast(in[1], p.in[1], p.out);
        y = AsBool(Emit(p.mgx_op, "", {a, b}));
        if (p.or_equal) {
          // MIGraphX has no <= or >=. Building them as not(>) would make NaN
          // compare true, so they are logical_or(<, ==).
          y = AsBool(
              Emit("logical_or", "", {y, AsBool(Emit("equal", "", {a, b}))}));
        } else if (p.negate) {
          y = AsBool(Emit("not", "", {y}));
        }
        break;
      }
      case Kind::kLogicalAnd:
        y = AsBool(Emit(p.mgx_op, "",
                        {Broadcast(in[0], p.in[0], p.out),
                         Broadcast(in[1], p.in[1], p.out)}));
        break;
      case Kind::kSelect:
        y = Emit(
            "where", "",
            {Broadcast(in[0], p.in[0], p.out), Broadcast(in[1], p.in[1], p.out),
             Broadcast(in[2], p.in[2], p.out)});
        break;
      case Kind::kReduceAll:
        // A bool reduce over a pointwise bool (the Cast-to-bool of an int
        // tensor) makes MIGraphX fuse them into a fused_reduce that fails to
        // compile on the Qwen graph. The input is 0/1, so reduce_min over float
        // gives the same mask, and the convert back to bool is exact.
        y = AsBool(Emit(p.mgx_op, "{axes: " + List(p.axes) + "}",
                        {Convert(in[0], kLiteRtElementTypeFloat32)}));
        if (y && !p.keep_dims) y = Reshape(y, p.out);
        break;
      case Kind::kGatherNd:
        y = Emit("gathernd", "{batch_dims: 0}", {in[0], in[1]});
        break;
      case Kind::kEmbeddingLookup:
        y = Emit("gather", "{axis: 0}", {in[1], in[0]});
        break;
      case Kind::kPack: {
        std::vector<CHandle> parts;
        for (CHandle x : in) {
          // A scalar is already a [1] in MIGraphX, which is the part's shape.
          parts.push_back(p.axes.empty()
                              ? x
                              : Emit("unsqueeze",
                                     "{axes: [" + std::to_string(p.axis) + "]}",
                                     {x}));
        }
        y = parts.size() == 1
                ? parts[0]
                : Emit("concat", "{axis: " + std::to_string(p.axis) + "}",
                       parts);
        break;
      }
      case Kind::kMath:
        y = Math(p, in[0]);
        break;
      case Kind::kFloorDivMod:
        y = FloorDivMod(p, in);
        break;
      case Kind::kAddN:
        y = in[0];
        for (size_t i = 1; i < in.size(); ++i) y = Emit("add", "", {y, in[i]});
        break;
      case Kind::kFill:
        y = Emit("contiguous", "",
                 {Broadcast(
                     p.code == kLiteRtOpCodeTflZerosLike ? Zero(p.type) : in[1],
                     {1}, p.out)});
        break;
      case Kind::kLiteral:
        y = Literal(p.type, p.out, p.bytes.data());
        break;
      case Kind::kArgReduce:
        // MIGraphX keeps the axis (size 1) and returns int64.
        y = Reshape(
            Emit(p.mgx_op, "{axis: " + std::to_string(p.axis) + "}", {in[0]}),
            p.out);
        if (p.type != kLiteRtElementTypeInt64) y = Convert(y, p.type);
        break;
      case Kind::kCumsum:
        y = Emit("prefix_scan_sum",
                 "{axis: " + std::to_string(p.axis) +
                     ", exclusive: " + (p.exclusive ? "1" : "0") +
                     ", reverse: " + (p.reverse ? "1" : "0") + "}",
                 {in[0]});
        break;
      case Kind::kTopK: {
        // A tuple of the values and int64 indices.
        CHandle t =
            Emit("topk",
                 "{axis: " + std::to_string(p.out.size() - 1) +
                     ", k: " + std::to_string(p.out.back()) + ", largest: 1}",
                 {in[0]});
        CHandle indices = Emit("get_tuple_elem", "{index: 1}", {t});
        ys = {Emit("get_tuple_elem", "{index: 0}", {t}),
              p.out_types[1] == kLiteRtElementTypeInt64
                  ? indices
                  : Convert(indices, p.out_types[1])};
        break;
      }
      case Kind::kStridedSlice:
        y = StridedSlice(p, in[0]);
        break;
      case Kind::kSplit:
        ys = Split(p, in[p.code == kLiteRtOpCodeTflSplit ? 1 : 0]);
        break;
      case Kind::kTile: {
        Dims split, tiled;
        for (size_t d = 0; d < p.out.size(); ++d) {
          split.insert(split.end(), {1, p.in[0][d]});
          tiled.insert(tiled.end(), {p.axes[d], p.in[0][d]});
        }
        y = Reshape(Emit("contiguous", "",
                         {Broadcast(Reshape(in[0], split), split, tiled)}),
                    p.out);
        break;
      }
      case Kind::kReverse:
        y = Emit("reverse", "{axes: " + List(p.axes) + "}", {in[0]});
        break;
      case Kind::kMirrorPad:
        y = in[0];
        for (size_t d = 0; d < p.tables.size(); ++d) {
          if (!p.tables[d].empty())
            y = Emit("gather", "{axis: " + std::to_string(d) + "}",
                     {y, Indices(p.tables[d])});
        }
        break;
      case Kind::kGather: {
        y = Emit("gather", "{axis: " + std::to_string(p.axis) + "}",
                 {in[0], in[1]});
        Dims natural(p.in[0].begin(), p.in[0].begin() + p.axis);
        natural.insert(natural.end(), p.in[1].begin(), p.in[1].end());
        natural.insert(natural.end(), p.in[0].begin() + p.axis + 1,
                       p.in[0].end());
        if (natural != p.out) y = Reshape(y, p.out);
        break;
      }
      case Kind::kOneHot:
        y = OneHot(p, in);
        break;
      case Kind::kScatterNd:
        y = ScatterNd(p, in);
        break;
      case Kind::kSegment:
        y = Segment(p, in);
        break;
      case Kind::kTransposeConv:
        y = TransposeConv(p, in);
        break;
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
        y = Reshape(Transpose(Reshape(in[0], split), {0, 1, 3, 2, 4, 5}),
                    p.out);
        break;
      }
      case Kind::kSpaceBatch:
        y = SpaceBatch(p, in[0]);
        break;
      case Kind::kGatedDelta:
        ys = GatedDelta(p, in);
        break;
      case Kind::kComposite: {
        // Keep native fp16 KV cache in cache_update and sdpa_transposed
        // without widening the whole cache to fp32.
        const bool native_cache =
            p.attrs == "odml.cache_update" && p.in_types.size() >= 5 &&
            p.out_types.size() >= 2 && p.in_types[0] == p.in_types[3] &&
            p.in_types[3] == p.out_types[0] && p.in_types[1] == p.in_types[4] &&
            p.in_types[4] == p.out_types[1];
        const bool native_sdpa_kv =
            p.attrs == "odml.sdpa_transposed" && p.in_types.size() >= 3 &&
            p.in_types[1] == kLiteRtElementTypeFloat16 &&
            p.in_types[2] == kLiteRtElementTypeFloat16;
        if (native_cache) {
          ys = Composite(p, in);
          break;
        }
        // The formulas run in fp32; bf16 and fp16 operands are widened and the
        // results narrowed (except fp16 K/V caches in sdpa_transposed).
        std::vector<CHandle> wide = in;
        for (size_t i = 0; i < wide.size() && i < p.in_types.size(); ++i) {
          if (native_sdpa_kv &&
              (i == 1 || i == 2 ||
               (i == 0 && p.in_types[0] == kLiteRtElementTypeFloat16))) {
            continue;
          }
          const LiteRtElementType t = p.in_types[i];
          if (t == kLiteRtElementTypeBFloat16 ||
              t == kLiteRtElementTypeFloat16) {
            wide[i] = Convert(in[i], kLiteRtElementTypeFloat32);
            if (!wide[i]) return false;
          }
        }
        ys = Composite(p, wide);
        if (!native_sdpa_kv) {
          for (size_t i = 0; i < ys.size() && i < p.out_types.size(); ++i) {
            ys[i] = Cast(ys[i], kLiteRtElementTypeFloat32, p.out_types[i]);
          }
        }
        break;
      }
      case Kind::kTrilInv:
        y = TrilInv(p, in[0]);
        break;
      case Kind::kBroadcastArgs:
        y = BroadcastArgs(p, in);
        break;
      case Kind::kAtan2:
        y = Atan2(p, in);
        break;
      case Kind::kIntBits:
        y = IntBits(p, in);
        break;
      case Kind::kBitcast: {
        int index = 0;
        if (p.type == p.in_type) {
          y = in[0];
        } else if (mgx::ToMigraphxTypeIndex(api_, p.type, &index)) {
          y = Emit("bit_cast", "{target_type: " + std::to_string(index) + "}",
                   {in[0]});
        }
        break;
      }
      case Kind::kMatrixDiag:
        y = MatrixDiag(p, in);
        break;
      case Kind::kLrn:
        y = Lrn(p, in[0]);
        break;
      case Kind::kDilate:
        y = Dilate(p, in[0]);
        break;
      case Kind::kConv3d:
      case Kind::kConv3dTranspose:
        y = Conv3d(p, in);
        break;
      case Kind::kSparseToDense:
        y = SparseToDense(p, in);
        break;
      case Kind::kLiterals:
        for (size_t i = 0; i < p.outputs.size(); ++i) {
          ys.push_back(Literal(p.out_types[i], p.outs[i], p.blobs[i].data()));
        }
        break;
      case Kind::kShlo:
        y = Shlo(p, in);
        break;
      case Kind::kNms:
        ys = Nms(p, in);
        break;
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

  // ---- amd_int4_gemv (opt-in) ----------------------------------------------
  // LITERT_AMD_INT4_GEMV=1: a FULLY_CONNECTED with a block-32 symmetric int4
  // constant weight and a single activation row (decode) becomes one
  // `amd_int4_gemv` custom operator (a hand-written GEMV kernel) instead of
  // unpack_int4/dequantizelinear/transpose/dot. The scales are stored in fp16.
  static bool GemvEnvOn() {
    static const bool on = [] {
      const char* e = std::getenv("LITERT_AMD_INT4_GEMV");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
  }

  bool Int4GemvEligible(const Plan& p) const {
    if (!GemvEnvOn() || !g_gemv_target_gpu || !mgx::Int4GemvOpAvailable() ||
        !mgx::PrepareInt4GemvKernels(api_))
      return false;
    if (p.in.size() < 2 || p.in[0].empty() || p.in[1].size() != 2) return false;
    if (p.in_types[1] != kLiteRtElementTypeInt4 || !p.in_q[1].present() ||
        p.in_q[1].block != 32)
      return false;
    if (p.in_q[0].present() || p.out_q[0].present()) return false;
    if (p.activation != kActNone) return false;
    const int64_t n = p.in[1][0], k = p.in[1][1];
    if (k % 32 != 0 || k > 8192 || n <= 0 || p.in[0].back() != k) return false;
    if (static_cast<int64_t>(Elements(p.in[0])) != k)
      return false;  // M == 1 only
    const LiteRtElementType xt = p.in_types[0];
    if ((xt != kLiteRtElementTypeFloat32 && xt != kLiteRtElementTypeFloat16) ||
        p.type != xt)
      return false;
    for (int64_t z : p.in_q[1].zero_points)
      if (z != 0) return false;
    return static_cast<int64_t>(p.in_q[1].scales.size()) == n * (k / 32);
  }

  bool LowerInt4Gemv(const Plan& p) {
    const int64_t n = p.in[1][0], k = p.in[1][1];
    const LiteRtElementType xt = p.in_types[0];
    CHandle x = nullptr;
    if (!Resolve(p.inputs[0], &x)) return false;
    x = Emit("contiguous", "", {Reshape(x, {1, k})});
    // packed weight [N, K/2] (int8)
    LiteRtWeights weights = nullptr;
    const void* data = nullptr;
    size_t size = 0, expected = 0;
    LiteRtRankedTensorType wtype;
    if (!ValueTensor(ctx_, p.inputs[1], &wtype) ||
        !PackedByteSize(wtype, &expected) ||
        ctx_->get_tensor_weights(p.inputs[1], &weights) != kLiteRtStatusOk ||
        ctx_->get_weights_bytes(weights, &data, &size) != kLiteRtStatusOk ||
        !data || size != expected) {
      return false;
    }
    CHandle packed = nullptr;
    if (!PackedLiteral(wtype, data, size, &packed)) return false;
    // scales [N, K/32]
    const LiteRtElementType st = kLiteRtElementTypeFloat16;
    const Dims sdims = {n, k / 32};
    const std::vector<double> sv(p.in_q[1].scales.begin(),
                                 p.in_q[1].scales.end());
    // The weight sink keeps a pointer until the module is built, so it also
    // owns the encoded bytes.
    std::string encoded = Encode(st, sv);
    const std::string& sbytes =
        sink_ ? sink_->Keep(std::move(encoded)) : encoded;
    CHandle scales = nullptr;
    if (sink_ && sbytes.size() >= kSharedWeightBytes) {
      LiteRtRankedTensorType stype{};
      stype.element_type = st;
      stype.layout.rank = 2;
      stype.layout.dimensions[0] = static_cast<int32_t>(n);
      stype.layout.dimensions[1] = static_cast<int32_t>(k / 32);
      if (!SharedWeight(stype, sbytes.data(), sbytes.size(), &scales))
        scales = nullptr;
    }
    if (!scales) scales = Literal(st, sdims, sbytes.data());
    // output allocation [1, N]
    const std::vector<int32_t> od = {1, static_cast<int32_t>(n)};
    Owned oshape(api_.shape_destroy), alloc(api_.instruction_destroy);
    // Every output allocation must be a distinct instruction: MIGraphX's
    // eliminate_common_subexpression merges identical `allocate`s, and a merged
    // buffer is written by the gemv of every layer, so a late consumer (kv
    // cache / recurrent state updates) would read another layer's result. A
    // unique row stride (irrelevant for a 1-row tensor, the shape stays packed
    // and standard) keeps them apart.
    static std::atomic<int64_t> alloc_serial{0};
    const int64_t ostrides[2] = {n + 1 + alloc_serial.fetch_add(1), 1};
    if (!scales ||
        !mgx::MakeShapeStrided(api_, xt, od.data(), ostrides, 2, &oshape) ||
        api_.module_add_allocation(alloc.out(), module_, oshape.get()) !=
            kSuccess)
      return false;
    CHandle a = Remember(std::move(alloc));
    CHandle y = Emit(mgx::kInt4GemvOpName, "", {x, packed, scales, a});
    if (!y) return false;
    if (p.has_bias) {
      CHandle b = nullptr;
      if (!Resolve(p.inputs[2], &b)) return false;
      y = Emit("add", "", {y, Broadcast(b, p.in[2], {1, n})});
    }
    if (p.out != Dims{1, n}) y = Reshape(y, p.out);
    if (!y) return false;
    values_[p.output] = y;
    return true;
  }

  // Lower, in the compute type when there is one (see Plan::compute).
  bool LowerTyped(const Plan& p) {
    if (p.kind == Kind::kFullyConnected && Int4GemvEligible(p)) {
      if (LowerInt4Gemv(p)) return true;
      AMD_LOG("amd_int4_gemv lowering failed; using the generic int4 path");
    }
    if (p.compute == kLiteRtElementTypeNone) return Lower(p);
    const LiteRtElementType c = p.compute;
    if (IsQuantOp(p)) {
      CHandle x = nullptr;
      if (!Resolve(p.inputs[0], &x)) return false;
      x = p.in_q[0].present()
              ? Dequantize(x, p.in_q[0], p.in_types[0], p.in[0], c)
              : Cast(x, p.in_type, c);
      x = p.out_q[0].present() ? Quantize(x, c, p.out_q[0], p.out, p.type)
                               : Cast(x, c, p.type);
      if (!x) return false;
      values_[p.output] = x;
      return true;
    }
    if (p.kind == Kind::kEmbeddingLookup && p.in_q[1].present() &&
        !p.out_q[0].present()) {
      return QuantizedLookup(p);
    }
    Plan q = p;
    q.compute = kLiteRtElementTypeNone;
    bool in_type_lifted = IsRealType(p.in_type);
    for (size_t i = 0; i < p.in.size(); ++i) {
      const LiteRtElementType t = p.in_types[i];
      const bool quantized = p.in_q[i].present();
      if (!quantized && !(IsRealType(t) && (t == p.type || t == p.in_type)))
        continue;
      in_type_lifted |= t == p.in_type;
      if (!quantized && t == c) continue;
      CHandle x = nullptr;
      if (!Resolve(p.inputs[i], &x)) return false;
      x = quantized ? Dequantize(x, p.in_q[i], t, p.in[i], c) : Convert(x, c);
      if (!x) return false;
      overrides_[p.inputs[i]] = x;
    }
    if (in_type_lifted) q.in_type = c;
    auto lifted = [&](LiteRtElementType t, size_t i) {
      return (i < p.out_q.size() && p.out_q[i].present()) || IsRealType(t) ? c
                                                                           : t;
    };
    q.type = lifted(p.type, 0);
    for (size_t i = 0; i < q.out_types.size(); ++i)
      q.out_types[i] = lifted(p.out_types[i], i);
    const bool ok = Lower(q);
    overrides_.clear();
    if (!ok) return false;
    auto finish = [&](LiteRtTensor t, LiteRtElementType inner,
                      LiteRtElementType type, const Quant& quant,
                      const Dims& dims) {
      CHandle& y = values_[t];
      y = quant.present() ? Quantize(y, inner, quant, dims, type)
                          : Cast(y, inner, type);
      return y != nullptr;
    };
    if (p.outputs.empty())
      return finish(p.output, q.type, p.type, p.out_q[0], p.out);
    for (size_t i = 0; i < p.outputs.size(); ++i) {
      if (!finish(p.outputs[i], q.out_types[i], p.out_types[i],
                  i < p.out_q.size() ? p.out_q[i] : Quant(), p.outs[i])) {
        return false;
      }
    }
    return true;
  }

 private:
  // A hybrid EMBEDDING_LOOKUP: the selected rows are gathered with the scales
  // and zero points that belong to them and dequantized, so the table is never
  // dequantized whole.
  bool QuantizedLookup(const Plan& p) {
    CHandle ids = nullptr, table_rows = nullptr;
    if (!Resolve(p.inputs[0], &ids)) return false;
    if (!GatherPackedRows(p.inputs[1], ids,
                          static_cast<int64_t>(p.in[0].size()), &table_rows)) {
      CHandle table = nullptr;
      if (!Resolve(p.inputs[1], &table)) return false;
      table_rows = Emit("gather", "{axis: 0}", {table, ids});
    }
    if (!table_rows) return false;
    const Quant& q = p.in_q[1];
    const LiteRtElementType stored = StorageType(p.in_types[1]);
    CHandle scale =
        CompactValues(q, p.in[1], kLiteRtElementTypeFloat32, q.scales);
    CHandle zero = CompactValues(q, p.in[1], stored, q.zero_points);
    int64_t axis = q.axis;
    if (q.block > 0 || q.axis == 0) {
      scale = Emit("gather", "{axis: 0}", {scale, ids});
      zero = Emit("gather", "{axis: 0}", {zero, ids});
    } else if (q.axis > 0) {
      axis += static_cast<int64_t>(p.in[0].size()) - 1;
    }
    const Dims& rows = p.out;
    if (!ExpandQuant(q, axis, rows, &scale, &zero)) return false;
    CHandle y = Cast(Emit("dequantizelinear", "", {table_rows, scale, zero}),
                     kLiteRtElementTypeFloat32, p.type);
    if (!y) return false;
    values_[p.output] = y;
    return true;
  }

  static LiteRtElementType StorageType(LiteRtElementType type) {
    switch (type) {
      case kLiteRtElementTypeInt4:
        return kLiteRtElementTypeInt8;
      case kLiteRtElementTypeUInt4:
        return kLiteRtElementTypeUInt8;
      default:
        return type;
    }
  }

  CHandle Cast(CHandle x, LiteRtElementType from, LiteRtElementType to) {
    return from == to ? x : Convert(x, to);
  }

  // Scales or zero points of `q` for a tensor of `dims` in compact form: [1]
  // per-tensor, [C] per-channel, and `dims` with the last divided by the block
  // size block-wise.
  template <typename T>
  CHandle CompactValues(const Quant& q, const Dims& dims,
                        LiteRtElementType type, const std::vector<T>& v) {
    Dims compact = {static_cast<int64_t>(v.size())};
    if (q.block > 0) {
      compact = dims;
      compact.back() /= q.block;
    }
    return Values(type, compact, std::vector<double>(v.begin(), v.end()));
  }

  // Broadcasts compact scales and zero points to `dims`; a per-channel axis is
  // `axis` of `dims`.
  bool ExpandQuant(const Quant& q, int64_t axis, const Dims& dims,
                   CHandle* scale, CHandle* zero) {
    auto expand = [&](CHandle h) -> CHandle {
      if (q.block > 0) {
        Dims col = dims, wide = dims;
        col.back() /= q.block;
        wide.back() /= q.block;
        col.push_back(1);
        wide.push_back(q.block);
        return Reshape(
            Emit("contiguous", "", {Broadcast(Reshape(h, col), col, wide)}),
            dims);
      }
      if (q.axis >= 0) {
        return Emit("broadcast",
                    "{axis: " + std::to_string(axis) +
                        ", out_lens: " + List(dims) + "}",
                    {h});
      }
      return Broadcast(h, {1}, dims);
    };
    *scale = expand(*scale);
    *zero = expand(*zero);
    return *scale && *zero;
  }

  // (x - zero_point) * scale in `type`; x holds `stored` values (int4 ones
  // already unpacked).
  CHandle Dequantize(CHandle x, const Quant& q, LiteRtElementType stored,
                     const Dims& dims, LiteRtElementType type) {
    bool symmetric = true;
    for (int64_t z : q.zero_points) {
      if (z != 0) {
        symmetric = false;
        break;
      }
    }
    if (q.block > 0) {
      // Block-wise: x is viewed as [..., K / block, block] and the compact
      // scales and zero points are broadcast over the block, so nothing of the
      // weight's size is materialized. A dense [N, K] scale would be folded
      // into a large constant that MIGraphX keeps on the host and copies to the
      // device on every run.
      Dims compact = dims;
      compact.back() /= q.block;
      Dims col = compact, wide = compact;
      col.push_back(1);
      wide.push_back(q.block);
      // For fp16 the compact scales are emitted directly as fp16, so the
      // dequantize itself produces fp16 without converting a full-size weight.
      const bool half = type == kLiteRtElementTypeFloat16;
      CHandle scale = CompactValues(
          q, dims, half ? type : kLiteRtElementTypeFloat32, q.scales);
      CHandle xb = Reshape(x, wide);
      CHandle sb = Broadcast(Reshape(scale, col), col, wide);
      if (!xb || !sb) return nullptr;
      CHandle y = nullptr;
      if (symmetric) {
        y = Emit("dequantizelinear", "", {xb, sb});
      } else {
        CHandle zero =
            CompactValues(q, dims, StorageType(stored), q.zero_points);
        CHandle zb = Broadcast(Reshape(zero, col), col, wide);
        if (!zb) return nullptr;
        y = Emit("dequantizelinear", "", {xb, sb, zb});
      }
      if (!half) y = Cast(y, kLiteRtElementTypeFloat32, type);
      return y ? Reshape(y, dims) : nullptr;
    }
    CHandle scale = CompactValues(q, dims, kLiteRtElementTypeFloat32, q.scales);
    CHandle zero = CompactValues(q, dims, StorageType(stored), q.zero_points);
    if (!ExpandQuant(q, q.axis, dims, &scale, &zero)) return nullptr;
    return Cast(Emit("dequantizelinear", "", {x, scale, zero}),
                kLiteRtElementTypeFloat32, type);
  }

  // round(x / scale) + zero_point, saturated to `type`. MIGraphX rounds halves
  // to even where TFLite rounds them away from zero.
  CHandle Quantize(CHandle x, LiteRtElementType from, const Quant& q,
                   const Dims& dims, LiteRtElementType type) {
    CHandle scale = CompactValues(q, dims, kLiteRtElementTypeFloat32, q.scales);
    CHandle zero = CompactValues(q, dims, type, q.zero_points);
    if (!ExpandQuant(q, q.axis, dims, &scale, &zero)) return nullptr;
    return Emit("quantizelinear", "",
                {Cast(x, from, kLiteRtElementTypeFloat32), scale, zero});
  }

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

  // One MIGraphX instruction. `attrs` is MIGraphX's relaxed JSON, e.g. "{axis:
  // 1}".
  CHandle Emit(const char* name, const std::string& attrs,
               const std::vector<CHandle>& args) {
    for (CHandle a : args) {
      if (!a) return nullptr;
    }
    Owned op(api_.operation_destroy);
    Owned arg_list(api_.instructions_destroy);
    Owned ins(api_.instruction_destroy);
    if (api_.operation_create(op.out(), name,
                              attrs.empty() ? nullptr : attrs.c_str()) !=
            kSuccess ||
        api_.instructions_create(arg_list.out(), args.data(), args.size()) !=
            kSuccess ||
        api_.module_add_instruction(ins.out(), module_, op.get(),
                                    arg_list.get()) != kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  // Broadcasts a view; element-wise ops accept the stride-0 result directly.
  CHandle Broadcast(CHandle x, const Dims& from, const Dims& to) {
    return from == to
               ? x
               : Emit("multibroadcast", "{out_lens: " + List(to) + "}", {x});
  }

  // The result is made dense so that later reshapes and the program outputs are
  // packed.
  CHandle Transpose(CHandle x, const Dims& perm) {
    return Emit("contiguous", "",
                {Emit("transpose", "{permutation: " + List(perm) + "}", {x})});
  }

  // MIGraphX's convert; its attribute is the shape::type_t value.
  CHandle Convert(CHandle x, LiteRtElementType type) {
    int index = 0;
    if (!x || !mgx::ToMigraphxTypeIndex(api_, type, &index)) return nullptr;
    return Emit("convert", "{target_type: " + std::to_string(index) + "}", {x});
  }

  // MIGraphX comparisons and logical operators are not guaranteed to return
  // bool on every release (some return the input type), so the result is
  // converted; this is free when it already is.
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
        api_.module_add_literal(ins.out(), module_, shape.get(), zero) !=
            kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  CHandle Scalar(float v, LiteRtElementType type) {
    const std::string bytes = Encode(type, {v});
    const char* data = bytes.data();
    const int32_t one = 1;
    Owned shape(api_.shape_destroy);
    Owned ins(api_.instruction_destroy);
    if (!mgx::MakeShape(api_, type, &one, 1, &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(), data) !=
            kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  // The constant becomes the parameter "w<index>". False (use a literal) if
  // another tensor of this program already took that index with a different
  // type or shape.
  bool SharedWeight(const LiteRtRankedTensorType& type, const void* data,
                    size_t size, CHandle* out) {
    uint32_t index = 0;
    if (!sink_->Add(data, size, &index)) return false;
    std::vector<int32_t> key(type.layout.dimensions,
                             type.layout.dimensions + type.layout.rank);
    key.push_back(static_cast<int32_t>(type.element_type));
    if (auto it = weight_params_.find(index); it != weight_params_.end()) {
      if (it->second.key != key) return false;
      *out = it->second.handle;
      return true;
    }
    Owned shape(api_.shape_destroy), ins(api_.instruction_destroy);
    if (!MakeShapeFor(type, &shape) ||
        api_.module_add_parameter(ins.out(), module_,
                                  ("w" + std::to_string(index)).c_str(),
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
    if (!mgx::MakeShape(api_, kLiteRtElementTypeInt32, d.data(),
                        static_cast<int>(d.size()), &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(),
                                reinterpret_cast<const char*>(values.data())) !=
            kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  // A scatter along `axis` at start[axis] clamped to [0, dim - n] as TFLite
  // does; the indices are start + 0..n-1 broadcast over the update.
  CHandle DynamicUpdateSlice(const Plan& p, const std::vector<CHandle>& in) {
    if (p.axis < 0) return in[1];
    CHandle start_vec = nullptr;
    if (!Resolve(p.inputs[2], &start_vec)) return nullptr;
    const size_t axis = static_cast<size_t>(p.axis);
    const int64_t dim = p.in[0][axis], n = p.in[1][axis];
    const Dims ones(p.out.size(), 1);
    const std::string at = std::to_string(p.axis);
    CHandle start = Emit("contiguous", "",
                         {Emit("slice",
                               "{axes: [0], starts: [" + at + "], ends: [" +
                                   std::to_string(p.axis + 1) + "]}",
                               {start_vec})});
    start = Emit("min", "",
                 {Emit("max", "", {start, IntLiteral({0}, {1})}),
                  IntLiteral({static_cast<int32_t>(dim - n)}, {1})});
    CHandle index = Broadcast(Reshape(start, ones), ones, p.in[1]);
    if (n > 1) {
      std::vector<int32_t> offsets(static_cast<size_t>(n));
      for (size_t i = 0; i < offsets.size(); ++i)
        offsets[i] = static_cast<int32_t>(i);
      Dims along = ones;
      along[axis] = n;
      index =
          Emit("add", "",
               {index, Broadcast(IntLiteral(offsets, along), along, p.in[1])});
    }
    return Emit("scatter_none", "{axis: " + at + "}",
                {in[0], Emit("contiguous", "", {index}), in[1]});
  }

  CHandle Clip(CHandle x, float lo, float hi, LiteRtElementType type,
               const Dims& dims) {
    const Dims one = {1};
    return Emit("clip", "",
                {x, Broadcast(Scalar(lo, type), one, dims),
                 Broadcast(Scalar(hi, type), one, dims)});
  }

  CHandle Activate(CHandle x, uint32_t act, LiteRtElementType type,
                   const Dims& dims) {
    if (!x) return nullptr;
    switch (act) {
      case kActNone:
        return x;
      case kActRelu:
        return Emit("relu", "", {x});
      case kActTanh:
        return Emit("tanh", "", {x});
      case kActRelu6:
        return Clip(x, 0.f, 6.f, type, dims);
      case kActReluN1To1:
        return Clip(x, -1.f, 1.f, type, dims);
      case kActRelu0To1:
        return Clip(x, 0.f, 1.f, type, dims);
      default:
        return nullptr;
    }
  }

  CHandle Literal(LiteRtElementType type, const Dims& dims, const char* data) {
    const std::vector<int32_t> d(dims.begin(), dims.end());
    Owned shape(api_.shape_destroy);
    Owned ins(api_.instruction_destroy);
    if (!mgx::MakeShape(api_, type, d.data(), static_cast<int>(d.size()),
                        &shape) ||
        api_.module_add_literal(ins.out(), module_, shape.get(), data) !=
            kSuccess) {
      return nullptr;
    }
    return Remember(std::move(ins));
  }

  CHandle Values(LiteRtElementType type, const Dims& dims,
                 const std::vector<double>& values) {
    const std::string bytes = Encode(type, values);
    return Literal(type, dims, bytes.data());
  }

  // `v` broadcast to `dims`.
  CHandle Constant(double v, LiteRtElementType type, const Dims& dims) {
    return Broadcast(Values(type, {1}, {v}), {1}, dims);
  }

  // An int32 index vector, for gather.
  CHandle Indices(const Dims& v) {
    return Values(kLiteRtElementTypeInt32, {static_cast<int64_t>(v.size())},
                  std::vector<double>(v.begin(), v.end()));
  }

  // 0 <= x < limit, element-wise; `limit` has x's dims.
  CHandle InRange(CHandle x, const Dims& dims, CHandle limit,
                  LiteRtElementType type) {
    return AsBool(Emit(
        "logical_and", "",
        {AsBool(Emit("not", "",
                     {AsBool(Emit("less", "", {x, Constant(0, type, dims)}))})),
         AsBool(Emit("less", "", {x, limit}))}));
  }

  // [lo, hi) of `axis`, made dense.
  CHandle Cut(CHandle x, int64_t axis, int64_t lo, int64_t hi) {
    return Emit(
        "contiguous", "",
        {Emit("slice",
              "{axes: [" + std::to_string(axis) + "], starts: [" +
                  std::to_string(lo) + "], ends: [" + std::to_string(hi) + "]}",
              {x})});
  }

  // A c x c fp32 mask broadcast to `dims`: 1 where column - row is in [lo, hi].
  CHandle Band(int64_t c, int64_t lo, int64_t hi, const Dims& dims) {
    std::vector<double> m(static_cast<size_t>(c * c));
    for (int64_t i = 0; i < c; ++i) {
      for (int64_t j = 0; j < c; ++j)
        m[i * c + j] = j - i >= lo && j - i <= hi ? 1 : 0;
    }
    return Broadcast(Values(kLiteRtElementTypeFloat32, {c, c}, m), {c, c},
                     dims);
  }

  // Batched matmul [b, m, k] x [b, k, n] of the chunked gated delta rule (a
  // triangular inverse by repeated squaring and products with the recurrent
  // state). It must stay in fp32, so FP16 is never requested through the global
  // LITERT_AMD_FP16 list together with this path; LITERT_AMD_FC_FP16 lowers the
  // fully connected layers to fp16 instead (see ResolveCompute).
  CHandle DotF32(CHandle x, CHandle y, int64_t, int64_t, int64_t, int64_t) {
    return Emit("dot", "", {x, y});
  }

  // (I - L)^-1 for strictly lower triangular fp32 L [..., c, c]: the product of
  // (I + L^(2^k)) for 2^k < c, since L^c = 0.
  CHandle TrilInverse(CHandle lower, const Dims& dims) {
    const int64_t b = dims[0], c = dims.back();
    CHandle prod = Emit("add", "", {lower, Band(c, 0, 0, dims)});
    CHandle power = lower;
    for (int64_t span = 2; span < c; span *= 2) {
      power = DotF32(power, power, b, c, c, c);
      prod = Emit("add", "", {prod, DotF32(prod, power, b, c, c, c)});
    }
    return prod;
  }

  // gdn_tril_inv: (I - strictly_lower(x))^-1 + upper_with_diagonal(x).
  CHandle TrilInv(const Plan& p, CHandle x) {
    const int64_t c = p.out.back();
    const Dims dims = {static_cast<int64_t>(Elements(p.out)) / (c * c), c, c};
    CHandle m = Reshape(x, dims);
    CHandle lower = Emit("mul", "", {m, Band(c, -c, -1, dims)});
    return Reshape(Emit("add", "",
                        {TrilInverse(lower, dims),
                         Emit("mul", "", {m, Band(c, 0, c, dims)})}),
                   p.out);
  }

  // One token of the gated delta rule; `state` is [bh, dk, dv], the others [bh,
  // n, ...].
  CHandle GatedDeltaStep(CHandle q, CHandle k, CHandle v, CHandle beta,
                         CHandle decay, int64_t t, CHandle* state, int64_t bh,
                         int64_t dk, int64_t dv) {
    const Dims one = {bh, 1, 1}, row = {bh, 1, dv}, sd = {bh, dk, dv};
    CHandle kt = Cut(k, 1, t, t + 1);  // [bh, 1, dk]
    CHandle s = Emit(
        "mul", "",
        {*state, Broadcast(Reshape(Cut(decay, 1, t, t + 1), one), one, sd)});
    CHandle delta =
        Emit("mul", "",
             {Emit("sub", "", {Cut(v, 1, t, t + 1), Emit("dot", "", {kt, s})}),
              Broadcast(Reshape(Cut(beta, 1, t, t + 1), one), one, row)});
    *state = Emit("add", "",
                  {s, Emit("dot", "", {Reshape(kt, {bh, dk, 1}), delta})});
    return Emit("dot", "", {Cut(q, 1, t, t + 1), *state});
  }

  // kGdnChunk tokens from t0 at once, as the reference kernel's chunked form: a
  // WY representation of the in-chunk updates through a triangular inverse,
  // then one state update.
  CHandle GatedDeltaChunk(CHandle q, CHandle k, CHandle v, CHandle beta,
                          CHandle g, int64_t t0, CHandle* state, int64_t bh,
                          int64_t dk, int64_t dv) {
    constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32;
    const int64_t c = kGdnChunk;
    const Dims cc = {bh, c, c}, ck = {bh, c, dk}, cv = {bh, c, dv},
               col = {bh, c, 1}, row = {bh, 1, c}, one = {bh, 1, 1};
    CHandle qc = Cut(q, 1, t0, t0 + c), kc = Cut(k, 1, t0, t0 + c),
            vc = Cut(v, 1, t0, t0 + c);
    CHandle bc = Reshape(Cut(beta, 1, t0, t0 + c), col);
    CHandle cum = Emit("prefix_scan_sum", "{axis: 1, exclusive: 0, reverse: 0}",
                       {Cut(g, 1, t0, t0 + c)});
    // exp(G_i - G_j) for j <= i; above the diagonal the difference is capped at
    // 0, then masked.
    CHandle diff = Emit("sub", "",
                        {Broadcast(Reshape(cum, col), col, cc),
                         Broadcast(Reshape(cum, row), row, cc)});
    CHandle decay =
        Emit("mul", "",
             {Emit("exp", "", {Emit("min", "", {diff, Constant(0, f32, cc)})}),
              Band(c, -c, 0, cc)});
    CHandle kb = Emit("mul", "", {kc, Broadcast(bc, col, ck)});
    CHandle vb = Emit("mul", "", {vc, Broadcast(bc, col, cv)});
    CHandle kt = Transpose(kc, {0, 2, 1});
    CHandle lower =
        Emit("neg", "",
             {Emit("mul", "",
                   {Emit("mul", "", {DotF32(kb, kt, bh, c, dk, c), decay}),
                    Band(c, -c, -1, cc)})});
    CHandle inv = TrilInverse(lower, cc);
    CHandle eg = Broadcast(Reshape(Emit("exp", "", {cum}), col), col, ck);
    CHandle v_new =
        Emit("sub", "",
             {DotF32(inv, vb, bh, c, c, dv),
              DotF32(DotF32(inv, Emit("mul", "", {kb, eg}), bh, c, c, dk),
                     *state, bh, c, dk, dv)});
    CHandle out =
        Emit("add", "",
             {DotF32(Emit("mul", "", {qc, eg}), *state, bh, c, dk, dv),
              DotF32(Emit("mul", "", {DotF32(qc, kt, bh, c, dk, c), decay}),
                     v_new, bh, c, c, dv)});
    CHandle last = Reshape(Cut(cum, 1, c - 1, c), one);
    CHandle tail =
        Emit("exp", "",
             {Emit("sub", "", {Broadcast(last, one, col), Reshape(cum, col)})});
    CHandle k_scaled =
        Transpose(Emit("mul", "", {kc, Broadcast(tail, col, ck)}), {0, 2, 1});
    *state = Emit(
        "add", "",
        {Emit("mul", "",
              {*state, Broadcast(Emit("exp", "", {last}), one, {bh, dk, dv})}),
         DotF32(k_scaled, v_new, bh, dk, c, dv)});
    return out;
  }

  // GATED_DELTA_UPDATE over the B * H heads; key heads are repeated for grouped
  // heads.
  std::vector<CHandle> GatedDelta(const Plan& p,
                                  const std::vector<CHandle>& in) {
    constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32;
    const int64_t b = p.axes[0], h = p.axes[1], hk = p.axes[2], n = p.axes[3],
                  dk = p.axes[4], dv = p.axes[5];
    const int64_t bh = b * h;
    auto heads = [&](CHandle x) {
      if (hk == h) return Reshape(x, {bh, n, dk});
      const Dims one = {b, hk, 1, n, dk}, many = {b, hk, h / hk, n, dk};
      return Reshape(
          Emit("contiguous", "", {Broadcast(Reshape(x, one), one, many)}),
          {bh, n, dk});
    };
    CHandle q = heads(in[0]), k = heads(in[1]), v = Reshape(in[2], {bh, n, dv});
    const Dims seq = {bh, n};
    // Padding sentinels (g > 0, beta < 0) neither decay nor update the state.
    CHandle g = Emit("min", "", {Reshape(in[4], seq), Constant(0, f32, seq)});
    CHandle beta =
        Emit("max", "", {Reshape(in[3], seq), Constant(0, f32, seq)});
    CHandle mask = nullptr;
    if (p.has_valid_len) {  // 1 for t < valid_len[b] (truncated), else 0
      const Dims bhn = {b, h, n}, lens = {b, 1, 1};
      CHandle len =
          Emit("floor", "", {p.in_type == f32 ? in[6] : Convert(in[6], f32)});
      std::vector<double> pos(static_cast<size_t>(n));
      std::iota(pos.begin(), pos.end(), 0.0);
      CHandle left =
          Emit("sub", "",
               {Broadcast(Reshape(len, lens), lens, bhn),
                Broadcast(Values(f32, {1, 1, n}, pos), {1, 1, n}, bhn)});
      mask = Reshape(Emit("clip", "",
                          {left, Constant(0, f32, bhn), Constant(1, f32, bhn)}),
                     seq);
      g = Emit("mul", "", {g, mask});
      beta = Emit("mul", "", {beta, mask});
    }
    CHandle state = Reshape(in[5], {bh, dk, dv});
    std::vector<CHandle> parts;
    int64_t t = 0;
    if (p.mode == 1 && n >= kGdnChunk) {
      const int64_t c = kGdnChunk;
      const int64_t nc = n / c;
      const int64_t n_full = nc * c;
      const int64_t bnc = bh * nc;
      CHandle qf = n_full == n ? q : Cut(q, 1, 0, n_full);
      CHandle kf = n_full == n ? k : Cut(k, 1, 0, n_full);
      CHandle vf = n_full == n ? v : Cut(v, 1, 0, n_full);
      CHandle bf = n_full == n ? beta : Cut(beta, 1, 0, n_full);
      CHandle gf = n_full == n ? g : Cut(g, 1, 0, n_full);

      const Dims cc = {bnc, c, c}, ck = {bnc, c, dk}, cv = {bnc, c, dv},
                 col = {bnc, c, 1}, row = {bnc, 1, c}, one = {bnc, 1, 1};
      CHandle qc = Reshape(qf, ck);
      CHandle kc = Reshape(kf, ck);
      CHandle vc = Reshape(vf, cv);
      CHandle bc = Reshape(bf, col);
      CHandle cum =
          Emit("prefix_scan_sum", "{axis: 1, exclusive: 0, reverse: 0}",
               {Reshape(gf, {bnc, c})});
      // exp(G_i - G_j) for j <= i; above the diagonal the difference is capped
      // at 0, then masked.
      CHandle diff = Emit("sub", "",
                          {Broadcast(Reshape(cum, col), col, cc),
                           Broadcast(Reshape(cum, row), row, cc)});
      CHandle decay = Emit(
          "mul", "",
          {Emit("exp", "", {Emit("min", "", {diff, Constant(0, f32, cc)})}),
           Band(c, -c, 0, cc)});
      CHandle kb = Emit("mul", "", {kc, Broadcast(bc, col, ck)});
      CHandle vb = Emit("mul", "", {vc, Broadcast(bc, col, cv)});
      CHandle kt = Transpose(kc, {0, 2, 1});
      CHandle lower =
          Emit("neg", "",
               {Emit("mul", "",
                     {Emit("mul", "", {DotF32(kb, kt, bnc, c, dk, c), decay}),
                      Band(c, -c, -1, cc)})});
      CHandle inv = TrilInverse(lower, cc);
      CHandle eg = Broadcast(Reshape(Emit("exp", "", {cum}), col), col, ck);
      CHandle u_all = DotF32(inv, vb, bnc, c, c, dv);
      CHandle w_all = DotF32(inv, Emit("mul", "", {kb, eg}), bnc, c, c, dk);
      CHandle q_eg_all = Emit("mul", "", {qc, eg});
      CHandle attn_all =
          Emit("mul", "", {DotF32(qc, kt, bnc, c, dk, c), decay});
      CHandle last = Reshape(Cut(cum, 1, c - 1, c), one);
      CHandle exp_last_all = Emit("exp", "", {last});
      CHandle tail = Emit(
          "exp", "",
          {Emit("sub", "", {Broadcast(last, one, col), Reshape(cum, col)})});
      CHandle k_scaled_all =
          Transpose(Emit("mul", "", {kc, Broadcast(tail, col, ck)}), {0, 2, 1});

      auto chunk_slice = [&](CHandle x, int64_t ci, const Dims& tail_dims) {
        if (nc == 1) return x;
        Dims grouped = {bh, nc};
        for (int64_t d : tail_dims) grouped.push_back(d);
        CHandle sl = Emit("slice",
                          "{axes: [1], starts: [" + std::to_string(ci) +
                              "], ends: [" + std::to_string(ci + 1) + "]}",
                          {Reshape(x, grouped)});
        return Emit("squeeze", "{axes: [1]}", {sl});
      };
      for (int64_t ci = 0; ci < nc; ++ci) {
        CHandle u_i = chunk_slice(u_all, ci, {c, dv});
        CHandle w_i = chunk_slice(w_all, ci, {c, dk});
        CHandle q_eg_i = chunk_slice(q_eg_all, ci, {c, dk});
        CHandle attn_i = chunk_slice(attn_all, ci, {c, c});
        CHandle exp_last_i = chunk_slice(exp_last_all, ci, {1, 1});
        CHandle k_scaled_i = chunk_slice(k_scaled_all, ci, {dk, c});

        CHandle v_new =
            Emit("sub", "", {u_i, DotF32(w_i, state, bh, c, dk, dv)});
        CHandle out_i = Emit("add", "",
                             {DotF32(q_eg_i, state, bh, c, dk, dv),
                              DotF32(attn_i, v_new, bh, c, c, dv)});
        state = Emit(
            "add", "",
            {Emit("mul", "",
                  {state, Broadcast(exp_last_i, {bh, 1, 1}, {bh, dk, dv})}),
             DotF32(k_scaled_i, v_new, bh, dk, c, dv)});
        parts.push_back(out_i);
      }
      t = n_full;
    }
    if (t < n) {
      CHandle decay = Emit("exp", "", {g});
      for (; t < n; ++t)
        parts.push_back(
            GatedDeltaStep(q, k, v, beta, decay, t, &state, bh, dk, dv));
    }
    CHandle out =
        parts.size() == 1 ? parts[0] : Emit("concat", "{axis: 1}", parts);
    if (mask) {
      const Dims m = {bh, n, 1};
      out = Emit("mul", "", {out, Broadcast(Reshape(mask, m), m, {bh, n, dv})});
    }
    return {Reshape(out, p.outs[0]), Reshape(state, p.outs[1])};
  }

  // BROADCAST_ARGS: the shorter shape is padded with leading 1s, then 1s take
  // the other's dim.
  CHandle BroadcastArgs(const Plan& p, const std::vector<CHandle>& in) {
    const int64_t n = p.out[0];
    auto widen = [&](CHandle x, int64_t len) {
      return len == n ? x
                      : Emit("concat", "{axis: 0}",
                             {Values(p.type, {n - len},
                                     std::vector<double>(n - len, 1)),
                              x});
    };
    CHandle a = widen(in[0], p.in[0][0]), b = widen(in[1], p.in[1][0]);
    return Emit(
        "where", "",
        {AsBool(Emit("equal", "", {a, Constant(1, p.type, p.out)})), b, a});
  }

  CHandle Atan2(const Plan& p, const std::vector<CHandle>& in) {
    constexpr double kPi = 3.14159265358979323846;
    const Dims& d = p.out;
    const LiteRtElementType t = p.type;
    CHandle y = Broadcast(in[0], p.in[0], d), x = Broadcast(in[1], p.in[1], d),
            zero = Constant(0, t, d);
    CHandle base = Emit("atan", "", {Emit("div", "", {y, x})});
    CHandle turn = Emit("where", "",
                        {AsBool(Emit("less", "", {y, zero})),
                         Constant(-kPi, t, d), Constant(kPi, t, d)});
    base = Emit("where", "",
                {AsBool(Emit("less", "", {x, zero})),
                 Emit("add", "", {base, turn}), base});
    CHandle origin = AsBool(Emit("logical_and", "",
                                 {AsBool(Emit("equal", "", {x, zero})),
                                  AsBool(Emit("equal", "", {y, zero}))}));
    return Emit("where", "", {origin, zero, base});
  }

  // BITWISE_XOR, RIGHT_SHIFT and SHIFT_LEFT on int32, through exact int64
  // arithmetic.
  CHandle IntBits(const Plan& p, const std::vector<CHandle>& in) {
    constexpr LiteRtElementType i64 = kLiteRtElementTypeInt64;
    const Dims& d = p.out;
    CHandle a = Broadcast(in[0], p.in[0], d), b = Broadcast(in[1], p.in[1], d);
    CHandle x = Convert(a, i64);
    if (p.code == kLiteRtOpCodeTflBitwiseXor) {  // a + b - 2 (a & b)
      CHandle both = Convert(Emit("bitwise_and", "", {a, b}), i64);
      return Convert(Emit("sub", "",
                          {Emit("add", "", {x, Convert(b, i64)}),
                           Emit("add", "", {both, both})}),
                     p.type);
    }
    std::vector<double> powers;
    for (int i = 0; i < 32; ++i) powers.push_back(std::ldexp(1.0, i));
    if (p.code == kLiteRtOpCodeTflRightShift) {  // floor(a / 2^s), s clamped to
                                                 // [0, 31] as TFLite does
      CHandle s = Emit("clip", "",
                       {b, Constant(0, p.type, d), Constant(31, p.type, d)});
      CHandle scale =
          Emit("gather", "{axis: 0}", {Values(i64, {32}, powers), s});
      return Convert(
          Emit("div", "",
               {Emit("sub", "", {x, Emit("mod", "", {x, scale})}), scale}),
          p.type);
    }
    // SHIFT_LEFT: a * 2^s wrapped to 32 bits; shifts outside [0, 32) give 0.
    powers.push_back(0);
    CHandle out_of_range = Constant(32, p.type, d);
    CHandle s = Emit("where", "",
                     {InRange(b, d, out_of_range, p.type), b, out_of_range});
    CHandle wrap = Constant(4294967296.0, i64, d);
    CHandle low = Emit(
        "mod", "",
        {Emit("mul", "",
              {x, Emit("gather", "{axis: 0}", {Values(i64, {33}, powers), s})}),
         wrap});
    CHandle high =
        AsBool(Emit("less", "", {Constant(2147483647.0, i64, d), low}));
    return Convert(Emit("where", "", {high, Emit("sub", "", {low, wrap}), low}),
                   p.type);
  }

  // MATRIX_DIAG and MATRIX_SET_DIAG: the diagonal is broadcast along the longer
  // matrix dim.
  CHandle MatrixDiag(const Plan& p, const std::vector<CHandle>& in) {
    constexpr LiteRtElementType i32 = kLiteRtElementTypeInt32;
    const Dims& d = p.out;
    const size_t r = d.size();
    const int64_t rows = d[r - 2], cols = d[r - 1], m = p.in.back().back();
    Dims row_dims(r, 1), col_dims(r, 1);
    row_dims[r - 2] = rows;
    col_dims[r - 1] = cols;
    std::vector<double> row_ids(static_cast<size_t>(rows)),
        col_ids(static_cast<size_t>(cols));
    std::iota(row_ids.begin(), row_ids.end(), 0.0);
    std::iota(col_ids.begin(), col_ids.end(), 0.0);
    CHandle eye =
        AsBool(Emit("equal", "",
                    {Broadcast(Values(i32, row_dims, row_ids), row_dims, d),
                     Broadcast(Values(i32, col_dims, col_ids), col_dims, d)}));
    Dims along(d.begin(), d.end() - 2);
    along.push_back(m == cols ? 1 : m);
    along.push_back(m == cols ? m : 1);
    CHandle diag = Broadcast(Reshape(in[p.in.size() - 1], along), along, d);
    CHandle base =
        p.code == kLiteRtOpCodeTflMatrixDiag ? Constant(0, p.type, d) : in[0];
    return Emit("where", "", {eye, diag, base});
  }

  // LOCAL_RESPONSE_NORMALIZATION over the last axis: x * (bias + alpha *
  // window_sum(x^2))^-beta.
  CHandle Lrn(const Plan& p, CHandle x) {
    const Dims& d = p.out;
    const LiteRtElementType t = p.type;
    const int64_t r = p.window[0], c = d.back(),
                  last = static_cast<int64_t>(d.size()) - 1;
    CHandle squares = Emit("mul", "", {x, x}), sum = squares;
    if (r > 0) {
      Dims pads(2 * d.size(), 0);
      pads[last] = r;
      pads[d.size() + last] = r;
      CHandle padded = Emit("pad", "{pads: " + List(pads) + "}", {squares});
      sum = Cut(padded, last, 0, c);
      for (int64_t i = 1; i <= 2 * r; ++i)
        sum = Emit("add", "", {sum, Cut(padded, last, i, i + c)});
    }
    CHandle base = Emit("add", "",
                        {Constant(p.value, t, d),
                         Emit("mul", "", {Constant(p.scale, t, d), sum})});
    return Emit("mul", "",
                {x, Emit("pow", "", {base, Constant(-p.exponent, t, d)})});
  }

  // DILATE: k - 1 slots after each element of every dilated axis, then the
  // padding value placed where no element landed.
  CHandle Dilate(const Plan& p, CHandle x) {
    constexpr LiteRtElementType i32 = kLiteRtElementTypeInt32;
    CHandle value = nullptr;
    if (!Resolve(p.inputs[2], &value)) return nullptr;
    Dims dims = p.in[0];
    CHandle y = x, keep = nullptr;
    for (size_t a = 0; a < dims.size(); ++a) {
      const int64_t k = p.axes[a], n = dims[a];
      if (k == 1 || n == 1) continue;
      Dims split = dims, wide = dims;
      split.insert(split.begin() + a + 1, 1);
      wide[a] = n * k;
      Dims pads(2 * split.size(), 0);
      pads[split.size() + a + 1] = k - 1;
      y = Cut(Reshape(Emit("pad", "{pads: " + List(pads) + "}",
                           {Reshape(y, split)}),
                      wide),
              a, 0, (n - 1) * k + 1);
      dims[a] = (n - 1) * k + 1;
      Dims along(dims.size(), 1);
      along[a] = dims[a];
      std::vector<double> hit(static_cast<size_t>(dims[a]));
      for (int64_t i = 0; i < dims[a]; ++i) hit[i] = i % k == 0 ? 1 : 0;
      CHandle on = AsBool(Broadcast(Values(i32, along, hit), along, p.out));
      keep = keep ? AsBool(Emit("logical_and", "", {keep, on})) : on;
    }
    return keep ? Emit("where", "", {keep, y, Broadcast(value, {1}, p.out)})
                : y;
  }

  // CONV_3D and CONV_3D_TRANSPOSE on NDHWC tensors, through MIGraphX's NCDHW
  // convolutions.
  CHandle Conv3d(const Plan& p, const std::vector<CHandle>& in) {
    const bool transpose = p.kind == Kind::kConv3dTranspose;
    const Dims ncdhw = {p.out[0], p.out[4], p.out[1], p.out[2], p.out[3]};
    const std::string window = ", stride: " + List(p.steps) +
                               ", dilation: " + List(p.sizes) + ", group: 1}";
    CHandle w = Transpose(in[1], {4, 3, 0, 1, 2});
    CHandle y = nullptr;
    if (!transpose) {
      y = Emit("convolution", "{padding: " + List(p.starts) + window,
               {Transpose(in[0], {0, 4, 1, 2, 3}), w});
    } else {
      // The full transposed convolution, cropped by the leading padding;
      // positions it does not reach stay 0.
      const Dims& x = p.in[2];
      y = Emit("convolution_backwards", "{padding: [0, 0, 0]" + window,
               {Transpose(in[2], {0, 4, 1, 2, 3}), w});
      Dims ends(3), missing(10, 0);
      for (size_t i = 0; i < 3; ++i) {
        const int64_t full =
            (x[1 + i] - 1) * p.steps[i] + (p.in[1][i] - 1) * p.sizes[i] + 1;
        const int64_t keep = std::min(p.out[1 + i], full - p.starts[i]);
        ends[i] = p.starts[i] + keep;
        missing[7 + i] = p.out[1 + i] - keep;
      }
      y = Emit("contiguous", "",
               {Emit("slice",
                     "{axes: [2, 3, 4], starts: " + List(p.starts) +
                         ", ends: " + List(ends) + "}",
                     {y})});
      if (missing != Dims(10, 0))
        y = Emit("pad", "{pads: " + List(missing) + "}", {y});
    }
    if (p.has_bias) {
      y = Emit("add", "",
               {y, Emit("broadcast", "{axis: 1, out_lens: " + List(ncdhw) + "}",
                        {in[transpose ? 3 : 2]})});
    }
    return Transpose(Activate(y, p.activation, p.type, ncdhw), {0, 2, 3, 4, 1});
  }

  // SPARSE_TO_DENSE: scatter into the flattened output plus one slot that takes
  // the updates of out-of-range indices.
  CHandle SparseToDense(const Plan& p, const std::vector<CHandle>& in) {
    const int64_t n = p.axes[0], r = p.axes[1],
                  total = static_cast<int64_t>(Elements(p.out));
    const LiteRtElementType it = p.index_type;
    const Dims nr = {n, r}, one_r = {1, r}, flat = {n};
    std::vector<double> strides(static_cast<size_t>(r), 1),
        limits(p.out.begin(), p.out.end());
    for (int64_t i = r - 2; i >= 0; --i)
      strides[i] = strides[i + 1] * static_cast<double>(p.out[i + 1]);
    CHandle idx = Reshape(in[0], nr);
    CHandle linear = Reshape(
        Emit("reduce_sum", "{axes: [1]}",
             {Emit("mul", "",
                   {idx, Broadcast(Values(it, one_r, strides), one_r, nr)})}),
        flat);
    CHandle ok =
        InRange(idx, nr, Broadcast(Values(it, one_r, limits), one_r, nr), it);
    if (r > 1)
      ok = AsBool(Emit("reduce_min", "{axes: [1]}",
                       {Convert(ok, kLiteRtElementTypeFloat32)}));
    linear = Emit("where", "",
                  {Reshape(ok, flat), linear,
                   Constant(static_cast<double>(total), it, flat)});
    CHandle values = Elements(p.in[2]) == 1
                         ? Emit("contiguous", "",
                                {Broadcast(Reshape(in[2], {1}), {1}, flat)})
                         : Reshape(in[2], flat);
    const Dims slots = {total + 1};
    CHandle base =
        Emit("contiguous", "", {Broadcast(Reshape(in[3], {1}), {1}, slots)});
    CHandle y = Emit("scatter_none", "{axis: 0}", {base, linear, values});
    return Reshape(Cut(y, 0, 0, total), p.out);
  }

  // Greedy hard NMS, one step per result: the best remaining candidate is
  // picked, then every candidate whose IoU with it reaches the threshold is
  // dropped.
  std::vector<CHandle> Nms(const Plan& p, const std::vector<CHandle>& in) {
    constexpr LiteRtElementType f32 = kLiteRtElementTypeFloat32,
                                i32 = kLiteRtElementTypeInt32,
                                i64 = kLiteRtElementTypeInt64;
    CHandle iou_limit = nullptr, score_limit = nullptr;
    if (!Resolve(p.inputs[3], &iou_limit) ||
        !Resolve(p.inputs[4], &score_limit))
      return {};
    const int64_t n = p.in[1][0], m = p.outs[0][0];
    const Dims nn = {n, n}, col = {n, 1}, row = {1, n}, vec = {n}, one = {1};
    auto corner = [&](int64_t a, int64_t b, bool high) {
      return Emit(high ? "max" : "min", "",
                  {Cut(in[0], 1, a, a + 1), Cut(in[0], 1, b, b + 1)});
    };
    CHandle y_lo = corner(0, 2, false), y_hi = corner(0, 2, true),
            x_lo = corner(1, 3, false), x_hi = corner(1, 3, true);
    auto as_col = [&](CHandle c) { return Broadcast(c, col, nn); };
    auto as_row = [&](CHandle c) {
      return Broadcast(Reshape(c, row), row, nn);
    };
    auto overlap = [&](CHandle lo, CHandle hi) {
      CHandle d = Emit("sub", "",
                       {Emit("min", "", {as_col(hi), as_row(hi)}),
                        Emit("max", "", {as_col(lo), as_row(lo)})});
      return Emit("max", "", {d, Constant(0, f32, nn)});
    };
    CHandle area =
        Emit("mul", "",
             {Emit("sub", "", {y_hi, y_lo}), Emit("sub", "", {x_hi, x_lo})});
    CHandle inter = Emit("mul", "", {overlap(y_lo, y_hi), overlap(x_lo, x_hi)});
    CHandle a_i = as_col(area), a_j = as_row(area), zero = Constant(0, f32, nn);
    CHandle iou =
        Emit("div", "",
             {inter, Emit("sub", "", {Emit("add", "", {a_i, a_j}), inter})});
    CHandle boxes_ok = AsBool(Emit("logical_and", "",
                                   {AsBool(Emit("greater", "", {a_i, zero})),
                                    AsBool(Emit("greater", "", {a_j, zero}))}));
    iou = Emit("where", "", {boxes_ok, iou, zero});
    CHandle scores = in[1];
    CHandle active = Convert(
        Emit("greater", "", {scores, Broadcast(score_limit, one, vec)}), f32);
    std::vector<double> ids(static_cast<size_t>(n));
    std::iota(ids.begin(), ids.end(), 0.0);
    CHandle positions = Values(i64, vec, ids),
            lowest = Constant(-3.0e38, f32, vec);
    std::vector<CHandle> picks, kept, found;
    for (int64_t k = 0; k < m; ++k) {
      CHandle best =
          Emit("argmax", "{axis: 0}",
               {Emit("where", "", {AsBool(active), scores, lowest})});
      CHandle any = Emit("reduce_max", "{axes: [0]}", {active});
      picks.push_back(Emit("mul", "", {Convert(best, i32), Convert(any, i32)}));
      if (p.code == kLiteRtOpCodeTflNonMaxSuppressionV5) {
        kept.push_back(Emit(
            "mul", "", {Emit("gather", "{axis: 0}", {scores, best}), any}));
      }
      found.push_back(any);
      if (k + 1 == m) break;
      CHandle overlaps = Reshape(Emit("gather", "{axis: 0}", {iou, best}), vec);
      CHandle chosen =
          AsBool(Emit("equal", "", {positions, Broadcast(best, one, vec)}));
      CHandle keep = AsBool(Emit(
          "logical_and", "",
          {AsBool(Emit("less", "", {overlaps, Broadcast(iou_limit, one, vec)})),
           AsBool(Emit("not", "", {chosen}))}));
      active = Emit("mul", "", {active, Convert(keep, f32)});
    }
    auto join = [&](const std::vector<CHandle>& parts) {
      return parts.size() == 1 ? parts[0] : Emit("concat", "{axis: 0}", parts);
    };
    CHandle count =
        Convert(Emit("reduce_sum", "{axes: [0]}", {join(found)}), i32);
    if (p.code == kLiteRtOpCodeTflNonMaxSuppressionV5)
      return {join(picks), join(kept), count};
    return {join(picks), count};
  }

  // StableHLO ops without a TFLite twin that the existing kinds cover.
  CHandle Shlo(const Plan& p, const std::vector<CHandle>& in) {
    const Dims& d = p.out;
    const LiteRtElementType t = p.type;
    switch (p.code) {
      case kLiteRtOpCodeShloCbrt: {
        CHandle root = Emit(
            "pow", "", {Emit("abs", "", {in[0]}), Constant(1.0 / 3, t, d)});
        return Emit("where", "",
                    {AsBool(Emit("less", "", {in[0], Constant(0, t, d)})),
                     Emit("neg", "", {root}), root});
      }
      case kLiteRtOpCodeShloRemainder: {  // the sign of the dividend
        CHandle a = Broadcast(in[0], p.in[0], d),
                b = Broadcast(in[1], p.in[1], d);
        if (IsRealType(t)) return Emit("fmod", "", {a, b});
        return Emit("sub", "",
                    {a, Emit("mul", "", {Emit("div", "", {a, b}), b})});
      }
      case kLiteRtOpCodeShloAnd:
      case kLiteRtOpCodeShloOr: {
        const bool is_and = p.code == kLiteRtOpCodeShloAnd;
        CHandle a = Broadcast(in[0], p.in[0], d),
                b = Broadcast(in[1], p.in[1], d);
        if (t == kLiteRtElementTypeBool)
          return AsBool(
              Emit(is_and ? "logical_and" : "logical_or", "", {a, b}));
        CHandle both = Emit("bitwise_and", "", {a, b});
        if (is_and) return both;
        constexpr LiteRtElementType i64 =
            kLiteRtElementTypeInt64;  // a | b = a + b - (a & b)
        return Convert(
            Emit("sub", "",
                 {Emit("add", "", {Convert(a, i64), Convert(b, i64)}),
                  Convert(both, i64)}),
            t);
      }
      case kLiteRtOpCodeShloClamp:
        return Emit("clip", "",
                    {in[1], Broadcast(in[0], p.in[0], d),
                     Broadcast(in[2], p.in[2], d)});
      case kLiteRtOpCodeShloDynamicSlice: {  // starts are clamped so that the
                                             // slice fits
        const LiteRtElementType it = p.index_type;
        CHandle y = in[0];
        for (size_t a = 0; a < d.size(); ++a) {
          const int64_t n = d[a], dim = p.in[0][a];
          if (n == dim) continue;
          std::vector<double> offsets(static_cast<size_t>(n));
          std::iota(offsets.begin(), offsets.end(), 0.0);
          CHandle start =
              Emit("clip", "",
                   {in[1 + a], Values(it, {1}, {0}),
                    Values(it, {1}, {static_cast<double>(dim - n)})});
          CHandle index =
              Emit("add", "",
                   {Broadcast(start, {1}, {n}), Values(it, {n}, offsets)});
          y = Emit("gather", "{axis: " + std::to_string(a) + "}", {y, index});
        }
        return y;
      }
      default: {  // kLiteRtOpCodeShloDynamicUpdateSlice, with at most one
                  // partial axis
        if (p.axis < 0) return in[1];
        const LiteRtElementType it = p.index_type;
        const Dims& u = p.in[1];
        const int64_t a = p.axis, n = u[a];
        std::vector<double> offsets(static_cast<size_t>(n));
        std::iota(offsets.begin(), offsets.end(), 0.0);
        CHandle start =
            Emit("clip", "",
                 {in[2 + a], Values(it, {1}, {0}),
                  Values(it, {1}, {static_cast<double>(d[a] - n)})});
        Dims along(d.size(), 1);
        along[a] = n;
        CHandle index = Reshape(
            Emit("add", "",
                 {Broadcast(start, {1}, {n}), Values(it, {n}, offsets)}),
            along);
        return Emit(
            "scatter_none", "{axis: " + std::to_string(a) + "}",
            {in[0], Emit("contiguous", "", {Broadcast(index, along, u)}),
             in[1]});
      }
    }
  }

  CHandle Math(const Plan& p, CHandle x) {
    const Dims& d = p.out;
    const LiteRtElementType t = p.type;
    switch (p.code) {
      case kLiteRtOpCodeTflSquare:
        return Emit("mul", "", {x, x});
      case kLiteRtOpCodeTflHardSwish:  // x * relu6(x + 3) / 6
        return Emit("div", "",
                    {Emit("mul", "",
                          {x, Clip(Emit("add", "", {x, Constant(3, t, d)}), 0.f,
                                   6.f, t, d)}),
                     Constant(6, t, d)});
      case kLiteRtOpCodeTflGelu: {
        CHandle inner = nullptr;
        if (p.approximate) {  // tanh(sqrt(2 / pi) * (x + 0.044715 x^3))
          CHandle cube = Emit("mul", "", {Emit("mul", "", {x, x}), x});
          inner =
              Emit("tanh", "",
                   {Emit("mul", "",
                         {Constant(0.7978845608028654, t, d),
                          Emit("add", "",
                               {x, Emit("mul", "",
                                        {Constant(0.044715, t, d), cube})})})});
        } else {  // erf(x / sqrt(2))
          inner =
              Emit("erf", "",
                   {Emit("mul", "", {x, Constant(0.7071067811865476, t, d)})});
        }
        return Emit("mul", "",
                    {Emit("mul", "", {x, Constant(0.5, t, d)}),
                     Emit("add", "", {inner, Constant(1, t, d)})});
      }
      case kLiteRtOpCodeTflL2Normalization: {  // x / max(|x|, 1e-6) over the
                                               // last axis
        Dims norm_dims = d;
        norm_dims.back() = 1;
        CHandle norm =
            Emit("sqrt", "",
                 {Emit("reduce_sum",
                       "{axes: [" + std::to_string(d.size() - 1) + "]}",
                       {Emit("mul", "", {x, x})})});
        norm = Emit("max", "", {norm, Constant(1e-6, t, norm_dims)});
        return Emit("div", "", {x, Broadcast(norm, norm_dims, d)});
      }
      default:
        return AsBool(Emit("not", "", {x}));  // kLiteRtOpCodeTflLogicalNot
    }
  }

  // MIGraphX's mod takes the divisor's sign, as FLOOR_MOD does. An integer
  // divisor of 0 gives 0 (TFLite fails the run).
  CHandle FloorDivMod(const Plan& p, const std::vector<CHandle>& in) {
    CHandle a = Broadcast(in[0], p.in[0], p.out),
            b = Broadcast(in[1], p.in[1], p.out);
    const bool div = p.code == kLiteRtOpCodeTflFloorDiv;
    if (!IsIntegerType(p.type)) {
      return div ? Emit("floor", "", {Emit("div", "", {a, b})})
                 : Emit("mod", "", {a, b});
    }
    CHandle zero = Constant(0, p.type, p.out);
    CHandle is_zero = AsBool(Emit("equal", "", {b, zero}));
    CHandle safe = Emit("where", "", {is_zero, Constant(1, p.type, p.out), b});
    CHandle r = Emit("mod", "", {a, safe});
    return Emit("where", "",
                {is_zero, zero,
                 div ? Emit("div", "", {Emit("sub", "", {a, r}), safe}) : r});
  }

  // Step-1 axes are sliced; the others are gathered.
  CHandle StridedSlice(const Plan& p, CHandle x) {
    const Dims& in = p.in[0];
    Dims axes, starts, ends;
    for (size_t d = 0; d < in.size(); ++d) {
      if ((p.steps[d] != 1 && p.sizes[d] > 1) ||
          (p.starts[d] == 0 && p.sizes[d] == in[d]))
        continue;
      axes.push_back(static_cast<int64_t>(d));
      starts.push_back(p.starts[d]);
      ends.push_back(p.starts[d] + p.sizes[d]);
    }
    CHandle y = x;
    if (!axes.empty()) {
      y = Emit("contiguous", "",
               {Emit("slice",
                     "{axes: " + List(axes) + ", starts: " + List(starts) +
                         ", ends: " + List(ends) + "}",
                     {y})});
    }
    for (size_t d = 0; d < in.size(); ++d) {
      if (p.steps[d] == 1 || p.sizes[d] == 1) continue;
      Dims table;
      for (int64_t k = 0; k < p.sizes[d]; ++k)
        table.push_back(p.starts[d] + k * p.steps[d]);
      y = Emit("gather", "{axis: " + std::to_string(d) + "}",
               {y, Indices(table)});
    }
    return Reshape(y, p.out);
  }

  std::vector<CHandle> Split(const Plan& p, CHandle x) {
    std::vector<CHandle> ys;
    const std::string axis = std::to_string(p.axis);
    for (size_t i = 0; i < p.outputs.size(); ++i) {
      CHandle s =
          Emit("contiguous", "",
               {Emit("slice",
                     "{axes: [" + axis + "], starts: [" +
                         std::to_string(p.starts[i]) + "], ends: [" +
                         std::to_string(p.starts[i] + p.sizes[i]) + "]}",
                     {x})});
      ys.push_back(p.code == kLiteRtOpCodeTflUnpack ? Reshape(s, p.outs[i])
                                                    : s);
    }
    return ys;
  }

  CHandle OneHot(const Plan& p, const std::vector<CHandle>& in) {
    const size_t axis = static_cast<size_t>(p.axis);
    Dims index_dims = p.out, along(p.out.size(), 1);
    index_dims[axis] = 1;
    along[axis] = p.out[axis];
    std::vector<double> positions(static_cast<size_t>(p.out[axis]));
    for (size_t i = 0; i < positions.size(); ++i)
      positions[i] = static_cast<double>(i);
    CHandle hit = AsBool(
        Emit("equal", "",
             {Broadcast(Reshape(in[0], index_dims), index_dims, p.out),
              Broadcast(Values(p.in_type, along, positions), along, p.out)}));
    return Emit(
        "where", "",
        {hit, Broadcast(in[2], {1}, p.out), Broadcast(in[3], {1}, p.out)});
  }

  // Tuples with a component outside the output scatter a zero update to index
  // 0.
  CHandle ScatterNd(const Plan& p, const std::vector<CHandle>& in) {
    const Dims &indices = p.in[0], &updates = p.in[1];
    const size_t k = static_cast<size_t>(indices.back());
    const Dims bound_dims = {static_cast<int64_t>(k)};
    Dims ok_dims(indices.begin(), indices.end() - 1);
    ok_dims.push_back(1);
    CHandle bound =
        Broadcast(Values(p.index_type, bound_dims,
                         std::vector<double>(p.out.begin(), p.out.begin() + k)),
                  bound_dims, indices);
    CHandle ok = InRange(in[0], indices, bound, p.index_type);
    ok = AsBool(Emit("reduce_min",
                     "{axes: [" + std::to_string(indices.size() - 1) + "]}",
                     {Convert(ok, kLiteRtElementTypeFloat32)}));
    CHandle index = Emit("where", "",
                         {Broadcast(ok, ok_dims, indices), in[0],
                          Constant(0, p.index_type, indices)});
    Dims row_dims(indices.begin(), indices.end() - 1);
    row_dims.resize(updates.size(), 1);
    CHandle update = Emit("where", "",
                          {Broadcast(Reshape(ok, row_dims), row_dims, updates),
                           in[1], Constant(0, p.type, updates)});
    return Emit(
        "scatternd_add", "",
        {Emit("contiguous", "", {Constant(0, p.type, p.out)}),
         Emit("contiguous", "", {index}), Emit("contiguous", "", {update})});
  }

  // Rows whose id is out of range scatter the identity to row 0.
  CHandle Segment(const Plan& p, const std::vector<CHandle>& in) {
    const Dims &data = p.in[0], &ids = p.in[1];
    const int64_t rows = p.out[0];
    CHandle ok = InRange(
        in[1], ids,
        Constant(static_cast<double>(rows), kLiteRtElementTypeInt32, ids),
        kLiteRtElementTypeInt32);
    CHandle safe = Emit("where", "",
                        {ok, in[1], Constant(0, kLiteRtElementTypeInt32, ids)});
    Dims column(data.size(), 1);
    column[0] = data[0];
    CHandle update = Emit("where", "",
                          {Broadcast(Reshape(ok, column), column, data), in[0],
                           Constant(p.value, p.type, data)});
    CHandle index = Emit("contiguous", "",
                         {Broadcast(Reshape(safe, column), column, data)});
    return Emit(p.mgx_op, "{axis: 0}",
                {Emit("contiguous", "", {Constant(p.value, p.type, p.out)}),
                 index, Emit("contiguous", "", {update})});
  }

  CHandle TransposeConv(const Plan& p, const std::vector<CHandle>& in) {
    const Dims &w = p.in[1], &x = p.in[2], &out = p.out;
    CHandle y =
        Emit("convolution_backwards",
             "{padding: [0, 0], stride: " + List({p.stride[0], p.stride[1]}) +
                 ", dilation: [1, 1], group: 1}",
             {Transpose(in[2], {0, 3, 1, 2}),
              Transpose(in[1], {3, 0, 1, 2})});  // NCHW, [I, O, kh, kw]
    int64_t keep[2], missing[2];
    for (int i = 0; i < 2; ++i) {
      const int64_t full = (x[1 + i] - 1) * p.stride[i] + w[1 + i];
      keep[i] = std::min(out[1 + i], full - p.pad[i]);
      missing[i] = out[1 + i] - keep[i];
    }
    y = Emit("contiguous", "",
             {Emit("slice",
                   "{axes: [2, 3], starts: " + List({p.pad[0], p.pad[1]}) +
                       ", ends: " +
                       List({p.pad[0] + keep[0], p.pad[1] + keep[1]}) + "}",
                   {y})});
    if (missing[0] || missing[1])
      y = Emit(
          "pad",
          "{pads: " + List({0, 0, 0, 0, 0, 0, missing[0], missing[1]}) + "}",
          {y});
    const Dims nchw = {out[0], out[3], out[1], out[2]};
    if (p.has_bias)
      y = Emit("add", "",
               {y, Emit("broadcast", "{axis: 1, out_lens: " + List(nchw) + "}",
                        {in[3]})});
    return Transpose(Activate(y, p.activation, p.type, nchw), {0, 2, 3, 1});
  }

  // One spatial axis of a resize, with TFLite's float32 source coordinates.
  // Bilinear is separable: lo + (hi - lo) * w along each axis.
  CHandle ResizeAxis(const Plan& p, CHandle x, int axis, Dims* dims) {
    const int64_t in = (*dims)[axis], out = p.out[axis];
    const float scale =
        p.align_corners && out > 1
            ? static_cast<float>(in - 1) / static_cast<float>(out - 1)
            : static_cast<float>(in) / static_cast<float>(out);
    Dims lo, hi;
    std::vector<double> weight;
    bool identity = in == out;
    for (int64_t k = 0; k < out; ++k) {
      const float kf = static_cast<float>(k);
      if (p.nearest) {
        const float v = (kf + (p.half_pixel ? 0.5f : 0.f)) * scale;
        int64_t i = std::min<int64_t>(
            static_cast<int64_t>(p.align_corners ? std::round(v)
                                                 : std::floor(v)),
            in - 1);
        if (p.half_pixel) i = std::max<int64_t>(i, 0);
        lo.push_back(i);
      } else {
        const float f = std::max(
            p.half_pixel ? (kf + 0.5f) * scale - 0.5f : kf * scale, 0.f);
        const int64_t l = static_cast<int64_t>(std::floor(f));
        lo.push_back(l);
        hi.push_back(
            std::min<int64_t>(static_cast<int64_t>(std::ceil(f)), in - 1));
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
      a = Emit(
          "add", "",
          {a, Emit("mul", "",
                   {Emit("sub", "", {b, a}),
                    Broadcast(Values(p.type, along, weight), along, next)})});
    }
    *dims = next;
    return a;
  }

  // SPACE_TO_BATCH_ND: pad, split each spatial dim into (dim / block, block),
  // move the blocks in front of the batch. BATCH_TO_SPACE_ND is the reverse
  // followed by the crop.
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
        split.push_back((in[1 + i] + pads[1 + i] + pads[rank + 1 + i]) /
                        block[i]);
        split.push_back(block[i]);
      }
      split.insert(split.end(), in.begin() + 1 + m, in.end());
      for (size_t i = 0; i < m; ++i)
        perm.push_back(static_cast<int64_t>(2 + 2 * i));
      perm.push_back(0);
      for (size_t i = 0; i < m; ++i)
        perm.push_back(static_cast<int64_t>(1 + 2 * i));
      for (size_t j = 1 + m; j < rank; ++j)
        perm.push_back(static_cast<int64_t>(m + j));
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
    return Emit("contiguous", "",
                {Emit("slice",
                      "{axes: " + List(axes) + ", starts: " + List(starts) +
                          ", ends: " + List(ends) + "}",
                      {y})});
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
  std::unordered_set<LiteRtTensor> params_;  // subgraph inputs
  // Inputs as LowerTyped presents them to Lower (dequantized or converted);
  // checked first.
  std::unordered_map<LiteRtTensor, CHandle> overrides_;
  std::vector<Owned> owned_;
};

}  // namespace

void SetLoweringTargetGpu(bool gpu) { g_gemv_target_gpu = gpu; }

bool IsOpSupported(const LiteRtCompilerContext* ctx, LiteRtOp op) {
  Plan plan;
  return MakeTypedPlan(ctx, op, &plan);
}

bool LowerSubgraph(const LiteRtCompilerContext* ctx, const mgx::Api& api,
                   LiteRtSubgraph subgraph, LoweredProgram* out,
                   WeightSink* weights) {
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
      ctx->get_num_subgraph_ops(subgraph, &n_ops) != kLiteRtStatusOk ||
      n_outputs == 0) {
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
    if (ctx->get_subgraph_op(subgraph, k, &op) != kLiteRtStatusOk ||
        !MakeTypedPlan(ctx, op, &plan) || !builder.LowerTyped(plan)) {
      AMD_LOG("cannot lower op %zu", static_cast<size_t>(k));
      return false;
    }
  }
  std::vector<LiteRtTensor> outputs(n_outputs);
  for (LiteRtParamIndex j = 0; j < n_outputs; ++j) {
    if (ctx->get_subgraph_output(subgraph, j, &outputs[j]) != kLiteRtStatusOk)
      return false;
  }
  if (!builder.AddReturn(outputs)) return false;

  out->program = std::move(program);
  out->num_inputs = static_cast<uint32_t>(n_inputs);
  out->num_outputs = static_cast<uint32_t>(n_outputs);
  return true;
}

}  // namespace amd
