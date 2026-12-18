// Copyright 2026 The LiteRT Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
// <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0
//

#include "litert/vendors/arm_vulkan_ml/compiler/portable_ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "tosa-for-spirv-codegen/tosa/Graph.hpp"  // from @tosa_for_spirv_codegen
#include "tosa-for-spirv-codegen/tosa/OperatorEnum.hpp"  // from @tosa_for_spirv_codegen
#include "tosa-for-spirv-codegen/tosa/Tensor.hpp"  // from @tosa_for_spirv_codegen
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_op_options.h"
#include "litert/cc/internal/litert_extended_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_model_types.h"
#include "litert/core/model/model.h"
#include "litert/vendors/arm_vulkan_ml/compiler/conv2d.h"
#include "litert/vendors/arm_vulkan_ml/compiler/emission.h"
#include "litert/vendors/arm_vulkan_ml/compiler/op_registry.h"
namespace litert::arm_vulkan_ml {
namespace {
using ::tfsc::tosa::Attribute;
using ::tfsc::tosa::DataType;
using ::tfsc::tosa::OperatorEnum;
using ::tfsc::tosa::ResId;
using TosaTensor = ::tfsc::tosa::Tensor;
using Shape = std::vector<uint32_t>;
bool ShapeOf(const Tensor& t, Shape& shape, DataType data_type) {
  auto type = t.RankedTensorType();
  const auto expected = data_type == DataType::int16_t  ? ElementType::Int16
                        : data_type == DataType::int8_t ? ElementType::Int8
                                                        : ElementType::Float32;
  if (!type || type->ElementType() != expected || type->Layout().HasStrides())
    return false;
  uint64_t count = 1;
  for (int dim : type->Layout().Dimensions()) {
    if (dim <= 0 || dim > 8192 || count > uint64_t{INT32_MAX} / dim)
      return false;
    count *= dim;
    shape.push_back(dim);
  }
  if (shape.empty() && t.HasWeights()) shape.push_back(1);
  // TODO(b/586703968): 5D/6D elementwise binary ops fail dispatch invocation
  // context creation; either reject rank > 4 or flatten to <= 4D.
  return !shape.empty() && shape.size() <= 6;
}
bool Ints(const Tensor& t, std::vector<int32_t>& values,
          bool allow_int64, int input_rank) {
  auto type = t.RankedTensorType();
  if (!type || type->Layout().HasStrides()) return false;
  uint64_t count = 1;
  for (int dim : type->Layout().Dimensions()) {
    if (dim <= 0 || count > uint64_t{INT32_MAX} / dim) return false;
    count *= dim;
  }
  if (type->ElementType() == ElementType::Int32) {
    auto data = t.WeightsData<int32_t>();
    if (!data || count != data->size()) return false;
    values.assign(data->begin(), data->end());
    return true;
  }
  if (!allow_int64 || type->ElementType() != ElementType::Int64) return false;
  const auto dims = type->Layout().Dimensions();
  if (dims.size() != 2 || dims[0] != input_rank || dims[1] != 2)
    return false;
  auto data = t.WeightsData<int64_t>();
  if (!data || count != data->size()) return false;
  std::vector<int32_t> converted;
  converted.reserve(data->size());
  for (int64_t value : *data) {
    if (value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max())
      return false;
    converted.push_back(static_cast<int32_t>(value));
  }
  values = std::move(converted);
  return true;
}
uint64_t Count(const Shape& s) {
  return std::accumulate(s.begin(), s.end(), uint64_t{1},
                         std::multiplies<uint64_t>());
}
}  // namespace
std::shared_ptr<PortablePlan> AnalyzePortableOperation(const Op& op,
                                                       std::string& reason) {
  auto reject = [&](const char* message) -> std::shared_ptr<PortablePlan> {
    reason = message;
    return nullptr;
  };
  auto p = std::make_shared<PortablePlan>();
  p->code = op.Code();
  const auto out_elem = op.Outputs().empty() ? ElementType::Float32
                                             : op.Outputs()[0].ElementType();
  p->data_type = out_elem == ElementType::Int16  ? DataType::int16_t
                 : out_elem == ElementType::Int8 ? DataType::int8_t
                                                 : DataType::float32_t;
  p->quantized = p->data_type != DataType::float32_t;
  const auto* registration = FindOperationRegistration(p->code);
  if (!registration || op.Outputs().empty() ||
      registration->data_input >= op.Inputs().size())
    return reject("Missing registered portable data operands");
  const auto* variant = FindOperationVariant(
      *registration,
      static_cast<LiteRtElementType>(
          op.Inputs()[registration->data_input].ElementType()),
      static_cast<LiteRtElementType>(op.Outputs()[0].ElementType()));
  if (!variant || variant->route != LoweringRoute::kPortable)
    return reject("Type pair is not registered for portable lowering");
  if (p->quantized) {
    const auto output = op.Outputs()[0];
    if (output.QTypeId() != QuantizationTypeId::PerTensor)
      return reject("Quantized shape op requires per-tensor quantization");
    auto q = output.PerTensorQuantization();
    const bool wide = p->data_type == DataType::int16_t;
    if (!std::isfinite(q.scale) || q.scale <= 0 ||
        (wide ? q.zero_point != 0
              : (q.zero_point < -128 || q.zero_point > 127)))
      return reject("Invalid shape-op quantization");
    for (const auto& t : op.Inputs()) {
      if (t.ElementType() == ElementType::Int8 ||
          t.ElementType() == ElementType::Int16) {
        if (t.ElementType() != out_elem ||
            t.QTypeId() != QuantizationTypeId::PerTensor)
          return reject("Shape-op quantization differs");
        auto iq = t.PerTensorQuantization();
        if (iq.scale != q.scale || iq.zero_point != q.zero_point)
          return reject("Shape-op quantization differs");
      }
    }
    for (const auto& t : op.Outputs()) {
      if (t.ElementType() != out_elem ||
          t.QTypeId() != QuantizationTypeId::PerTensor)
        return reject("Shape-op output type differs");
      auto oq = t.PerTensorQuantization();
      if (oq.scale != q.scale || oq.zero_point != q.zero_point)
        return reject("Shape-op output quantization differs");
    }
  }
  auto shape_of = [&](const Tensor& t, Shape& s) {
    return ShapeOf(t, s, p->data_type);
  };
  const auto in = op.Inputs();
  const auto out = op.Outputs();
  const int first = p->code == kLiteRtOpCodeTflSplit ? 1 : 0;
  if (in.size() <= first || out.empty()) return reject("Missing data operands");
  Shape source;
  if (!shape_of(in[first], source))
    return reject(
        "Portable lowering requires supported static dense non-scalar data");
  p->inputs = {first};
  p->shapes = {source};
  for (const auto& t : out) {
    Shape s;
    if (!shape_of(t, s)) return reject("Invalid FP32 output shape");
    p->outputs.push_back(s);
  }
  const int rank = source.size();
  Shape expected = source;
  auto axis = [&](int limit) {
    if (p->axis < 0) p->axis += limit;
    return p->axis >= 0 && p->axis < limit;
  };
  auto ints = [&](int i, std::vector<int32_t>& v) {
    return i < in.size() &&
           Ints(in[i], v, p->code == kLiteRtOpCodeTflPadv2, rank);
  };
  const auto code = p->code;
  if (code == kLiteRtOpCodeTflConv3d) {
    Shape weight, bias;
    if (in.size() != 3 || rank != 5 || !shape_of(in[1], weight) ||
        weight.size() != 5 || !shape_of(in[2], bias) || bias.size() != 1 ||
        !in[1].HasWeights() || !in[2].HasWeights() || weight[3] != source[4] ||
        bias[0] != weight[4])
      return reject("CONV3D requires constant DHWIO weights and bias");
    for (int i : {1, 2}) {
      auto data = in[i].WeightsData<float>();
      if (!data || data->size() != Count(i == 1 ? weight : bias))
        return reject("Invalid CONV3D constants");
      for (float v : *data)
        if (!std::isfinite(v)) return reject("Nonfinite CONV3D constants");
    }
    uint32_t pad;
    p->strides.resize(3);
    p->sizes.resize(3);
    p->padding.resize(6);
    if (LiteRtGetConv3dPaddingOption(op.Get(), &pad) != kLiteRtStatusOk ||
        pad > 1 ||
        LiteRtGetConv3dStrideDOption(op.Get(), &p->strides[0]) !=
            kLiteRtStatusOk ||
        LiteRtGetConv3dStrideHOption(op.Get(), &p->strides[1]) !=
            kLiteRtStatusOk ||
        LiteRtGetConv3dStrideWOption(op.Get(), &p->strides[2]) !=
            kLiteRtStatusOk ||
        LiteRtGetConv3dDilationDOption(op.Get(), &p->sizes[0]) !=
            kLiteRtStatusOk ||
        LiteRtGetConv3dDilationHOption(op.Get(), &p->sizes[1]) !=
            kLiteRtStatusOk ||
        LiteRtGetConv3dDilationWOption(op.Get(), &p->sizes[2]) !=
            kLiteRtStatusOk ||
        LiteRtGetConv3dFusedActivationOption(op.Get(), &p->activation) !=
            kLiteRtStatusOk ||
        (p->activation != 0 && p->activation != 1 && p->activation != 3))
      return reject("Invalid CONV3D options");
    expected[4] = weight[4];
    for (int a = 0; a < 3; ++a) {
      int64_t n = source[a + 1], st = p->strides[a], d = p->sizes[a];
      if (st <= 0 || st > 8192 || d <= 0 || d > 8192)
        return reject("Invalid CONV3D stride/dilation");
      int64_t k = (weight[a] - 1) * d + 1;
      if (pad == 1 && n < k) return reject("Invalid CONV3D geometry");
      int64_t count = pad == 0 ? (n + st - 1) / st : (n - k) / st + 1;
      int64_t total =
          pad == 0 ? std::max(int64_t{0}, (count - 1) * st + k - n) : 0;
      if (total > INT32_MAX) return reject("CONV3D padding overflow");
      p->padding[2 * a] = total / 2;
      p->padding[2 * a + 1] = total - total / 2;
      expected[a + 1] = static_cast<uint32_t>(count);
    }
    p->inputs = {0, 1, 2};
    p->shapes = {source, weight, bias};
  } else if (code == kLiteRtOpCodeTflReverseV2) {
    if (in.size() != 2 || !ints(1, p->parameters))
      return reject("REVERSE requires constant axes");
    std::set<int32_t> seen;
    for (auto& a : p->parameters) {
      if (a < 0) a += rank;
      if (a < 0 || a >= rank || !seen.insert(a).second)
        return reject("Invalid or duplicate REVERSE axis");
    }
  } else if (code == kLiteRtOpCodeTflGelu) {
    bool approximate;
    if (in.size() != 1 || LiteRtGetGeluApproximateOption(
                              op.Get(), &approximate) != kLiteRtStatusOk)
      return reject("GELU requires valid approximation options");
    p->parameters = {approximate ? 1 : 0};
  } else if (code == kLiteRtOpCodeTflBatchMatmul) {
    Shape rhs;
    if (in.size() != 2 || !shape_of(in[1], rhs) || rank < 2 || rhs.size() < 2 ||
        LiteRtGetBatchMatmulAdjXOption(op.Get(), &p->adj_x) !=
            kLiteRtStatusOk ||
        LiteRtGetBatchMatmulAdjYOption(op.Get(), &p->adj_y) != kLiteRtStatusOk)
      return reject("Invalid BATCH_MATMUL operands/options");
    auto lhs = source;
    if (p->adj_x) std::swap(lhs[lhs.size() - 1], lhs[lhs.size() - 2]);
    if (p->adj_y) std::swap(rhs[rhs.size() - 1], rhs[rhs.size() - 2]);
    size_t r = std::max(lhs.size(), rhs.size());
    lhs.insert(lhs.begin(), r - lhs.size(), 1);
    rhs.insert(rhs.begin(), r - rhs.size(), 1);
    if (lhs[r - 1] != rhs[r - 2])
      return reject("BATCH_MATMUL contraction mismatch");
    expected.assign(r, 1);
    for (size_t i = 0; i + 2 < r; ++i) {
      if (lhs[i] != rhs[i] && lhs[i] != 1 && rhs[i] != 1)
        return reject("Batch broadcast mismatch");
      expected[i] = std::max(lhs[i], rhs[i]);
    }
    expected[r - 2] = lhs[r - 2];
    expected[r - 1] = rhs[r - 1];
    if (Count(Shape(expected.begin(), expected.end() - 2)) > 8192)
      return reject("Flattened batch exceeds limit");
    p->inputs.push_back(1);
    p->shapes.push_back({});
    if (!shape_of(in[1], p->shapes[1])) return reject("Invalid rhs");
    auto expanded = expected;
    expanded[r - 1] = lhs[r - 1];
    if (Count(expanded) > 64 * 1024 * 1024)
      return reject("Batch materialization exceeds 256 MiB");
    expanded[r - 2] = rhs[r - 2];
    expanded[r - 1] = rhs[r - 1];
    if (Count(expanded) > 64 * 1024 * 1024)
      return reject("Batch materialization exceeds 256 MiB");
  } else if (code == kLiteRtOpCodeTflMaxPool2d ||
             code == kLiteRtOpCodeTflAveragePool2d) {
    bool avg = code == kLiteRtOpCodeTflAveragePool2d;
    uint32_t pad;
    auto gp = avg ? LiteRtGetAveragePool2dPaddingOption
                  : LiteRtGetMaxPool2dPaddingOption;
    auto gh = avg ? LiteRtGetAveragePool2dFilterHeightOption
                  : LiteRtGetMaxPool2dFilterHeightOption;
    auto gw = avg ? LiteRtGetAveragePool2dFilterWidthOption
                  : LiteRtGetMaxPool2dFilterWidthOption;
    auto sh = avg ? LiteRtGetAveragePool2dStrideHOption
                  : LiteRtGetMaxPool2dStrideHOption;
    auto sw = avg ? LiteRtGetAveragePool2dStrideWOption
                  : LiteRtGetMaxPool2dStrideWOption;
    auto ga = avg ? LiteRtGetAveragePool2dFusedActivationOption
                  : LiteRtGetMaxPool2dFusedActivationOption;
    p->kernel.resize(2);
    p->strides.resize(2);
    p->padding.resize(4);
    if (in.size() != 1 || rank != 4 || gp(op.Get(), &pad) != kLiteRtStatusOk ||
        pad > 1 || gh(op.Get(), &p->kernel[0]) != kLiteRtStatusOk ||
        gw(op.Get(), &p->kernel[1]) != kLiteRtStatusOk ||
        sh(op.Get(), &p->strides[0]) != kLiteRtStatusOk ||
        sw(op.Get(), &p->strides[1]) != kLiteRtStatusOk ||
        ga(op.Get(), &p->activation) != kLiteRtStatusOk ||
        (p->activation != 0 && p->activation != 1 && p->activation != 3))
      return reject("Invalid FP32 pooling options");
    for (int i = 0; i < 2; ++i) {
      int n = source[i + 1], k = p->kernel[i], stride = p->strides[i];
      if (k <= 0 || k > 8192 || stride <= 0 || stride > 8192 ||
          (pad == 1 && n < k))
        return reject("Invalid pool geometry");
      int count = pad == 0 ? (n + stride - 1) / stride : (n - k) / stride + 1;
      expected[i + 1] = count;
      int total = pad == 0 ? std::max(0, (count - 1) * stride + k - n) : 0;
      p->padding[2 * i] = total / 2;
      p->padding[2 * i + 1] = total - total / 2;
    }
  } else if (code == kLiteRtOpCodeTflStridedSlice) {
    int32_t begin_mask, end_mask, ellipsis, new_axis, shrink;
    bool offset;
    if (in.size() != 4 || !ints(1, p->parameters) || !ints(2, p->sizes) ||
        !ints(3, p->strides) || p->parameters.size() != rank ||
        p->sizes.size() != rank || p->strides.size() != rank ||
        LiteRtGetStridedSliceBeginMaskOption(op.Get(), &begin_mask) !=
            kLiteRtStatusOk ||
        LiteRtGetStridedSliceEndMaskOption(op.Get(), &end_mask) !=
            kLiteRtStatusOk ||
        LiteRtGetStridedSliceEllipsisMaskOption(op.Get(), &ellipsis) !=
            kLiteRtStatusOk ||
        LiteRtGetStridedSliceNewAxisMaskOption(op.Get(), &new_axis) !=
            kLiteRtStatusOk ||
        LiteRtGetStridedSliceShrinkAxisMaskOption(op.Get(), &shrink) !=
            kLiteRtStatusOk ||
        LiteRtGetStridedSliceOffsetOption(op.Get(), &offset) !=
            kLiteRtStatusOk ||
        ellipsis || new_axis || offset)
      return reject("Unsupported STRIDED_SLICE masks/options");
    expected.clear();
    for (int i = 0; i < rank; ++i) {
      int n = source[i], b = p->parameters[i], e = p->sizes[i],
          st = p->strides[i];
      if (st <= 0 || st > 8192)
        return reject("STRIDED_SLICE requires positive strides");
      if (b < 0) b += n;
      if (e < 0) e += n;
      b = (begin_mask & (1 << i)) ? 0 : std::clamp(b, 0, n);
      e = (end_mask & (1 << i)) ? n : std::clamp(e, 0, n);
      if (shrink & (1 << i)) {
        if (b >= n) return reject("Shrink index out of range");
        e = b + 1;
        st = 1;
      }
      int size = (e - b + st - 1) / st;
      if (size <= 0) return reject("Empty slices unsupported");
      p->parameters[i] = b;
      p->sizes[i] = size;
      p->strides[i] = st;
      if (!(shrink & (1 << i))) expected.push_back(size);
    }
  } else if (code == kLiteRtOpCodeTflPow || code == kLiteRtOpCodeTflSub ||
             code == kLiteRtOpCodeTflDiv || code == kLiteRtOpCodeTflMaximum ||
             code == kLiteRtOpCodeTflMinimum) {
    Shape rhs;
    if (in.size() != 2 || !shape_of(in[1], rhs))
      return reject("Binary op requires two FP32 operands");
    size_t r = std::max(source.size(), rhs.size());
    source.insert(source.begin(), r - source.size(), 1);
    rhs.insert(rhs.begin(), r - rhs.size(), 1);
    expected.resize(r);
    for (size_t i = 0; i < r; ++i) {
      if (source[i] != rhs[i] && source[i] != 1 && rhs[i] != 1)
        return reject("Broadcast mismatch");
      expected[i] = std::max(source[i], rhs[i]);
    }
    p->inputs.push_back(1);
    p->shapes = {source, rhs};
    if (code == kLiteRtOpCodeTflSub || code == kLiteRtOpCodeTflDiv) {
      auto get = code == kLiteRtOpCodeTflSub
                     ? LiteRtGetSubFusedActivationOption
                     : LiteRtGetDivFusedActivationOption;
      if (get(op.Get(), &p->activation) != kLiteRtStatusOk ||
          (p->activation != 0 && p->activation != 1 && p->activation != 3))
        return reject("Unsupported fused activation");
    }
  } else if (code == kLiteRtOpCodeTflSlice) {
    if (in.size() != 3 || !ints(1, p->parameters) || !ints(2, p->sizes) ||
        p->parameters.size() != rank || p->sizes.size() != rank)
      return reject("SLICE requires constant rank-sized bounds");
    for (int i = 0; i < rank; ++i) {
      if (p->sizes[i] == -1) p->sizes[i] = source[i] - p->parameters[i];
      if (p->parameters[i] < 0 || p->sizes[i] <= 0 ||
          uint64_t{static_cast<uint32_t>(p->parameters[i])} + p->sizes[i] >
              source[i])
        return reject("Invalid SLICE bounds");
      expected[i] = p->sizes[i];
    }
  } else if (code == kLiteRtOpCodeTflSqueeze ||
             code == kLiteRtOpCodeTflExpandDims) {
    if (code == kLiteRtOpCodeTflExpandDims) {
      if (in.size() != 2 || !ints(1, p->parameters) ||
          p->parameters.size() != 1)
        return reject("EXPAND_DIMS requires constant axis");
      p->axis = p->parameters[0];
      if (!axis(rank + 1)) return reject("Invalid axis");
      expected.insert(expected.begin() + p->axis, 1);
    } else {
      const int32_t* dims = nullptr;
      int n = 0;
      if (in.size() != 1 ||
          LiteRtGetSqueezeDimsOption(op.Get(), &dims, &n) != kLiteRtStatusOk)
        return reject("Invalid SQUEEZE options");
      std::set<int> axes;
      for (int i = 0; i < n; ++i) {
        int a = dims[i] < 0 ? dims[i] + rank : dims[i];
        if (a < 0 || a >= rank || source[a] != 1)
          return reject("Invalid squeeze axis");
        axes.insert(a);
      }
      expected.clear();
      for (int i = 0; i < rank; ++i)
        if (!(n == 0 ? source[i] == 1 : axes.count(i)))
          expected.push_back(source[i]);
    }
  } else if (code == kLiteRtOpCodeTflTile) {
    if (in.size() != 2 || !ints(1, p->parameters) ||
        p->parameters.size() != rank)
      return reject("TILE requires constant multiples");
    for (int i = 0; i < rank; ++i) {
      if (p->parameters[i] <= 0 ||
          uint64_t{source[i]} * p->parameters[i] > 8192)
        return reject("Invalid TILE extent");
      expected[i] *= p->parameters[i];
    }
  } else if (code == kLiteRtOpCodeTflPack ||
             code == kLiteRtOpCodeTflConcatenation) {
    auto get = code == kLiteRtOpCodeTflPack ? LiteRtGetPackAxisOption
                                            : LiteRtGetConcatenationAxisOption;
    if (get(op.Get(), &p->axis) != kLiteRtStatusOk ||
        !axis(rank + (code == kLiteRtOpCodeTflPack)))
      return reject("Invalid axis");
    p->inputs.clear();
    p->shapes.clear();
    if (code == kLiteRtOpCodeTflPack)
      expected.insert(expected.begin() + p->axis, in.size());
    else
      expected[p->axis] = 0;
    for (size_t i = 0; i < in.size(); ++i) {
      Shape s;
      if (!shape_of(in[i], s) || s.size() != source.size())
        return reject("Invalid concatenated shape");
      for (int j = 0; j < rank; ++j)
        if ((code == kLiteRtOpCodeTflPack || j != p->axis) && s[j] != source[j])
          return reject("Concatenated shape mismatch");
      if (code != kLiteRtOpCodeTflPack) expected[p->axis] += s[p->axis];
      p->inputs.push_back(i);
      p->shapes.push_back(s);
    }
    if (code == kLiteRtOpCodeTflConcatenation &&
        (LiteRtGetConcatenationFusedActivationOption(
             op.Get(), &p->activation) != kLiteRtStatusOk ||
         p->activation != 0))
      return reject("CONCAT activation unsupported");
  } else if (code == kLiteRtOpCodeTflUnpack || code == kLiteRtOpCodeTflSplit ||
             code == kLiteRtOpCodeTflSplitV) {
    if (code == kLiteRtOpCodeTflUnpack) {
      if (LiteRtGetUnpackAxisOption(op.Get(), &p->axis) != kLiteRtStatusOk)
        return reject("Invalid UNPACK axis");
    } else {
      std::vector<int32_t> a;
      if (!ints(code == kLiteRtOpCodeTflSplit ? 0 : 2, a) || a.size() != 1)
        return reject("SPLIT requires constant axis");
      p->axis = a[0];
    }
    if (!axis(rank)) return reject("Invalid split axis");
    if (code == kLiteRtOpCodeTflSplitV) {
      if (!ints(1, p->sizes) || p->sizes.size() != out.size())
        return reject("SPLIT_V sizes mismatch");
      int missing = -1;
      int64_t total = 0;
      for (size_t i = 0; i < p->sizes.size(); ++i) {
        if (p->sizes[i] == -1) {
          if (missing >= 0) return reject("Multiple inferred split sizes");
          missing = i;
        } else {
          if (p->sizes[i] <= 0) return reject("Invalid split size");
          total += p->sizes[i];
        }
      }
      if (missing >= 0) {
        if (total >= source[p->axis])
          return reject("Invalid inferred split extent");
        p->sizes[missing] = source[p->axis] - total;
      }
    } else {
      int size =
          code == kLiteRtOpCodeTflUnpack ? 1 : source[p->axis] / out.size();
      p->sizes.assign(out.size(), size);
    }
    int64_t total = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      if (p->sizes[i] <= 0) return reject("Invalid split size");
      total += p->sizes[i];
      Shape s = source;
      s[p->axis] = p->sizes[i];
      if (code == kLiteRtOpCodeTflUnpack) s.erase(s.begin() + p->axis);
      if (s != p->outputs[i]) return reject("Split output mismatch");
    }
    if (total != source[p->axis]) return reject("Split extents mismatch");
    reason.clear();
    return p;
  } else if (code == kLiteRtOpCodeTflMean ||
             code == kLiteRtOpCodeTflReduceProd) {
    bool keep = false;
    const auto* opts = internal::GetTflOptions(*op.Get()).AsReducerOptions();
    if (!opts) return reject("Missing reducer options");
    keep = opts->keep_dims;
    if (in.size() != 2 || !ints(1, p->parameters) || p->parameters.empty())
      return reject("Reduction requires constant axes");
    std::set<int32_t> axes;
    for (auto a : p->parameters) {
      if (a < 0) a += rank;
      if (a < 0 || a >= rank) return reject("Invalid reduction axis");
      axes.insert(a);
    }
    p->parameters.assign(axes.begin(), axes.end());
    expected.clear();
    p->scalar = 1;
    for (int i = 0; i < rank; ++i) {
      if (axes.count(i)) {
        p->scalar *= source[i];
        if (keep) expected.push_back(1);
      } else {
        expected.push_back(source[i]);
      }
    }
  } else if (code == kLiteRtOpCodeTflSoftmax) {
    if (in.size() != 1 ||
        LiteRtGetSoftmaxBetaOption(op.Get(), &p->scalar) != kLiteRtStatusOk ||
        !std::isfinite(p->scalar) || p->scalar <= 0) {
      return reject("SOFTMAX requires finite positive beta");
    }
  } else if (code == kLiteRtOpCodeTflPadv2) {
    if (rank > 5) return reject("PADV2 input rank exceeds supported limit");
    if (in.size() != 3 || !ints(1, p->parameters) ||
        p->parameters.size() != 2 * rank) {
      return reject("PADV2 requires constant padding");
    }
    auto fill = in[2].WeightsData<float>();
    if (!fill || fill->size() != 1 || !std::isfinite((*fill)[0])) {
      return reject("PADV2 requires finite constant FP32 fill");
    }
    p->scalar = (*fill)[0];
    for (int i = 0; i < rank; ++i) {
      if (p->parameters[2 * i] < 0 || p->parameters[2 * i + 1] < 0) {
        return reject("Negative padding");
      }
      uint64_t dim =
          uint64_t{source[i]} + p->parameters[2 * i] + p->parameters[2 * i + 1];
      if (dim > 8192) return reject("PADV2 extent exceeds limit");
      expected[i] = dim;
    }
  } else if (in.size() != 1) {
    return reject("Unary op requires one operand");
  }
  if (out.size() != 1 || expected != p->outputs[0] || expected.empty()) {
    return reject("FP32 output shape mismatch or scalar output");
  }
  reason.clear();
  return p;
}
std::vector<ResId> EmitPortableOperation(tfsc::tosa::Graph& graph,
                                         std::vector<ResId> inputs,
                                         const PortablePlan& plan,
                                         GraphConstantPool& constants) {
  auto type = [&](const Shape& s) { return TosaTensor(plan.data_type, s); };
  auto reshape = [&](ResId x, const Shape& s) {
    return ReshapeTensor(graph, x, graph.AddTensorConstant(Attribute(s)),
                         type(s));
  };
  auto constant = [&](float x, const Shape& s) {
    return BroadcastScalar(graph, x, s.size(), constants);
  };
  const Shape& out = plan.outputs[0];
  const TosaTensor t = type(out);
  ResId x = inputs[0];
  auto clamp = [&](ResId z, float lo, float hi) {
    return graph.AddClampOperator(z, Attribute(lo), Attribute(hi),
                                  Attribute(uint32_t{0}), t);
  };
  auto binary = [&](OperatorEnum op) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      inputs[i] = reshape(inputs[i], plan.shapes[i]);
    }
    return graph.AddOperator(op, inputs, {t})[0];
  };
  // TOSA Level 8K limits Concat tensor lists to 64 inputs, so reduce larger
  // lists in balanced chunks rather than emitting an oversized Concat node.
  constexpr size_t kMaxTosaTensorListSize = 64;
  auto concat_tensors = [&](std::vector<ResId> tensors,
                            std::vector<uint32_t> extents, int32_t axis,
                            const Shape& result_shape) -> ResId {
    if (tensors.size() == 1) return tensors[0];
    while (tensors.size() > kMaxTosaTensorListSize) {
      std::vector<ResId> next;
      std::vector<uint32_t> next_extents;
      for (size_t i = 0; i < tensors.size(); i += kMaxTosaTensorListSize) {
        const size_t count =
            std::min(kMaxTosaTensorListSize, tensors.size() - i);
        if (count == 1) {
          next.push_back(tensors[i]);
          next_extents.push_back(extents[i]);
          continue;
        }
        uint32_t chunk_extent = 0;
        for (size_t k = 0; k < count; ++k) chunk_extent += extents[i + k];
        Shape chunk_shape = result_shape;
        chunk_shape[axis] = chunk_extent;
        std::vector<ResId> chunk(tensors.begin() + i,
                                 tensors.begin() + i + count);
        next.push_back(
            graph.AddConcatOperator(chunk, Attribute(axis), type(chunk_shape)));
        next_extents.push_back(chunk_extent);
      }
      tensors = std::move(next);
      extents = std::move(next_extents);
    }
    return graph.AddConcatOperator(tensors, Attribute(axis),
                                   type(result_shape));
  };
  switch (plan.code) {
    case kLiteRtOpCodeTflConv3d: {
      // LiteRT DHWIO -> TOSA ODHWI.
      Shape w = plan.shapes[1];
      Shape tw = {w[4], w[0], w[1], w[2], w[3]};
      ResId weight = graph.AddTransposeOperator(
          inputs[1], Attribute(std::vector<int32_t>{4, 0, 1, 2, 3}), type(tw));
      Shape cropped = plan.shapes[0];
      for (size_t a = 0; a < 3; ++a) {
        uint64_t k = (static_cast<uint64_t>(w[a]) - 1) * plan.sizes[a] + 1;
        cropped[a + 1] -= (cropped[a + 1] + plan.padding[2 * a] +
                           plan.padding[2 * a + 1] - k) %
                          plan.strides[a];
      }
      if (cropped != plan.shapes[0]) {
        x = graph.AddSliceOperator(
            x, graph.AddTensorConstant(Attribute(std::vector<int32_t>(5, 0))),
            graph.AddTensorConstant(Attribute(cropped)), type(cropped));
      }
      ResId zero = graph.AddTensorConstant(Attribute(0.0f));
      x = graph.AddConv3dOperator(
          x, weight, inputs[2], zero, zero, Attribute(plan.padding),
          Attribute(plan.strides), Attribute(plan.sizes), Attribute(int32_t{3}),
          Attribute(false), t);
      break;
    }
    case kLiteRtOpCodeTflReverseV2:
      for (int32_t a : plan.parameters) {
        x = graph.AddReverseOperator(x, Attribute(a), t);
      }
      return {x};
    case kLiteRtOpCodeTflGelu: {
      ResId zero = graph.AddTensorConstant(Attribute(int8_t{0}));
      ResId z;
      if (!plan.parameters.empty() && plan.parameters[0]) {
        ResId square = graph.AddMulOperator(x, x, zero, t);
        ResId cube = graph.AddMulOperator(x, square, zero, t);
        ResId corrected = graph.AddAddOperator(
            x, graph.AddMulOperator(cube, constant(.044715f, out), zero, t), t);
        z = graph.AddTanhOperator(
            graph.AddMulOperator(corrected, constant(.7978845608028654f, out),
                                 zero, t),
            t);
      } else {
        z = graph.AddMulOperator(x, constant(0.7071067811865475f, out), zero,
                                 t);
        z = graph.AddErfOperator(z, t);
      }
      z = graph.AddAddOperator(z, constant(1.0f, out), t);
      z = graph.AddMulOperator(z, constant(0.5f, out), zero, t);
      return {graph.AddMulOperator(x, z, zero, t)};
    }
    case kLiteRtOpCodeTflPow:
      x = binary(OperatorEnum::Pow);
      break;
    case kLiteRtOpCodeTflBatchMatmul: {
      size_t rank = out.size();
      Shape batch = out;
      batch.resize(rank - 2);
      uint32_t n = Count(batch);
      for (size_t i = 0; i < 2; ++i) {
        Shape shape = plan.shapes[i];
        bool adj = i == 0 ? plan.adj_x : plan.adj_y;
        if (adj) {
          std::vector<uint32_t> perm(shape.size());
          std::iota(perm.begin(), perm.end(), 0);
          std::swap(perm[perm.size() - 1], perm[perm.size() - 2]);
          std::swap(shape[shape.size() - 1], shape[shape.size() - 2]);
          inputs[i] = graph.AddTransposeOperator(inputs[i], Attribute(perm),
                                                 type(shape));
        }
        shape.insert(shape.begin(), rank - shape.size(), 1);
        inputs[i] = reshape(inputs[i], shape);
        Shape mult(rank, 1), full = shape;
        for (size_t j = 0; j + 2 < rank; ++j) {
          mult[j] = out[j] / shape[j];
          full[j] = out[j];
        }
        if (full != shape) {
          inputs[i] = graph.AddTileOperator(
              inputs[i], graph.AddTensorConstant(Attribute(mult)), type(full));
        }
        inputs[i] = reshape(inputs[i], {n, full[rank - 2], full[rank - 1]});
      }
      ResId zero = graph.AddTensorConstant(Attribute(0.0f));
      return {
          reshape(graph.AddMatmulOperator(inputs[0], inputs[1], zero, zero,
                                          type({n, out[rank - 2], out.back()})),
                  out)};
    }
    case kLiteRtOpCodeTflMaxPool2d:
    case kLiteRtOpCodeTflAveragePool2d: {
      Shape cropped = plan.shapes[0];
      for (int a = 0; a < 2; ++a) {
        cropped[a + 1] -= (cropped[a + 1] + plan.padding[2 * a] +
                           plan.padding[2 * a + 1] - plan.kernel[a]) %
                          plan.strides[a];
      }
      if (cropped != plan.shapes[0]) {
        x = graph.AddSliceOperator(
            x, graph.AddTensorConstant(Attribute(std::vector<int32_t>(4, 0))),
            graph.AddTensorConstant(Attribute(cropped)), type(cropped));
      }
      if (plan.code == kLiteRtOpCodeTflMaxPool2d) {
        x = graph.AddMaxPool2dOperator(
            x, Attribute(plan.kernel), Attribute(plan.strides),
            Attribute(plan.padding), Attribute(uint32_t{0}), t);
      } else {
        ResId zero = graph.AddTensorConstant(Attribute(0.0f));
        x = graph.AddAvgPool2dOperator(
            x, zero, zero, Attribute(plan.kernel), Attribute(plan.strides),
            Attribute(plan.padding), Attribute(int32_t{3}), t);
      }
      break;
    }
    case kLiteRtOpCodeTflStridedSlice: {
      // TODO(b/586703853): FP32 StridedSlice with shrink_axis_mask=1 produces
      // incorrect values on the Arm Vulkan ML backend while i8/i16 pass.
      Shape shape = plan.shapes[0];
      // Lower all unit-stride axes together via a single contiguous SLICE first
      // so large unit-stride slices do not fan out into Slice+Concat chains.
      std::vector<int32_t> contiguous_begin(shape.size(), 0);
      Shape contiguous_size = shape;
      bool needs_contiguous_slice = false;
      for (size_t a = 0; a < shape.size(); ++a) {
        if (plan.strides[a] == 1) {
          contiguous_begin[a] = plan.parameters[a];
          contiguous_size[a] = plan.sizes[a];
          if (contiguous_begin[a] != 0 || contiguous_size[a] != shape[a]) {
            needs_contiguous_slice = true;
          }
        }
      }
      if (needs_contiguous_slice) {
        shape = contiguous_size;
        x = graph.AddSliceOperator(
            x, graph.AddTensorConstant(Attribute(contiguous_begin)),
            graph.AddTensorConstant(Attribute(shape)), type(shape));
      }
      for (size_t a = 0; a < shape.size(); ++a) {
        if (plan.strides[a] == 1) continue;
        std::vector<ResId> slices;
        Shape part = shape;
        part[a] = 1;
        for (int j = 0; j < plan.sizes[a]; ++j) {
          std::vector<int32_t> begin(shape.size(), 0);
          begin[a] = plan.parameters[a] + j * plan.strides[a];
          slices.push_back(graph.AddSliceOperator(
              x, graph.AddTensorConstant(Attribute(begin)),
              graph.AddTensorConstant(Attribute(part)), type(part)));
        }
        shape[a] = plan.sizes[a];
        x = concat_tensors(std::move(slices),
                           std::vector<uint32_t>(plan.sizes[a], 1),
                           static_cast<int32_t>(a), shape);
      }
      return {reshape(x, out)};
    }
    case kLiteRtOpCodeTflRelu:
      return {clamp(x, 0, std::numeric_limits<float>::infinity())};
    case kLiteRtOpCodeTflRelu6:
      return {clamp(x, 0, 6)};
    case kLiteRtOpCodeTflSub:
      x = binary(OperatorEnum::Sub);
      break;
    case kLiteRtOpCodeTflDiv:
      inputs[1] = reshape(inputs[1], plan.shapes[1]);
      inputs[1] = graph.AddReciprocalOperator(inputs[1], type(plan.shapes[1]));
      inputs[0] = reshape(inputs[0], plan.shapes[0]);
      x = graph.AddMulOperator(inputs[0], inputs[1],
                               graph.AddTensorConstant(Attribute(int8_t{0})),
                               t);
      break;
    case kLiteRtOpCodeTflMaximum:
    case kLiteRtOpCodeTflMinimum:
      for (size_t i = 0; i < inputs.size(); ++i) {
        inputs[i] = reshape(inputs[i], plan.shapes[i]);
      }
      if (plan.quantized) {
        for (size_t i = 0; i < inputs.size(); ++i) {
          inputs[i] = graph.AddCastOperator(
              inputs[i], TosaTensor(DataType::int32_t, plan.shapes[i]));
        }
        ResId z = graph.AddOperator(
            plan.code == kLiteRtOpCodeTflMaximum ? OperatorEnum::Maximum
                                                 : OperatorEnum::Minimum,
            inputs, {TosaTensor(DataType::int32_t, out)},
            {Attribute(uint32_t{1})})[0];
        return {graph.AddCastOperator(z, t)};
      }
      return {graph.AddOperator(plan.code == kLiteRtOpCodeTflMaximum
                                    ? OperatorEnum::Maximum
                                    : OperatorEnum::Minimum,
                                inputs, {t}, {Attribute(uint32_t{0})})[0]};
    case kLiteRtOpCodeTflSin:
      return {graph.AddSinOperator(x, t)};
    case kLiteRtOpCodeTflCos:
      return {graph.AddCosOperator(x, t)};
    case kLiteRtOpCodeTflAbs:
      return {graph.AddAbsOperator(x, t)};
    case kLiteRtOpCodeTflRsqrt:
      return {graph.AddRsqrtOperator(x, t)};
    case kLiteRtOpCodeTflExp:
      return {graph.AddExpOperator(x, t)};
    case kLiteRtOpCodeTflLog:
      return {graph.AddLogOperator(x, t)};
    case kLiteRtOpCodeTflFloor:
      return {graph.AddFloorOperator(x, t)};
    case kLiteRtOpCodeTflCeil:
      return {graph.AddCeilOperator(x, t)};
    case kLiteRtOpCodeTflTanh:
      return {graph.AddTanhOperator(x, t)};
    case kLiteRtOpCodeTflNeg:
      return {
          graph.AddNegateOperator(x, graph.AddTensorConstant(Attribute(0.0f)),
                                  graph.AddTensorConstant(Attribute(0.0f)), t)};
    case kLiteRtOpCodeTflSqrt:
      return {graph.AddReciprocalOperator(graph.AddRsqrtOperator(x, t), t)};
    case kLiteRtOpCodeTflSquare:
      return {graph.AddMulOperator(
          x, x, graph.AddTensorConstant(Attribute(int8_t{0})), t)};
    case kLiteRtOpCodeTflSqueeze:
    case kLiteRtOpCodeTflExpandDims:
      return {reshape(x, out)};
    case kLiteRtOpCodeTflTile:
      return {graph.AddTileOperator(
          x, graph.AddTensorConstant(Attribute(plan.parameters)), t)};
    case kLiteRtOpCodeTflSlice:
      return {graph.AddSliceOperator(
          x, graph.AddTensorConstant(Attribute(plan.parameters)),
          graph.AddTensorConstant(Attribute(plan.sizes)), t)};
    case kLiteRtOpCodeTflPadv2:
      return {graph.AddPadOperator(
          x, graph.AddTensorConstant(Attribute(plan.parameters)),
          graph.AddTensorConstant(Attribute(plan.scalar)), t)};
    case kLiteRtOpCodeTflPack:
    case kLiteRtOpCodeTflConcatenation: {
      std::vector<uint32_t> extents;
      extents.reserve(inputs.size());
      if (plan.code == kLiteRtOpCodeTflPack) {
        for (size_t i = 0; i < inputs.size(); ++i) {
          Shape s = plan.shapes[i];
          s.insert(s.begin() + plan.axis, 1);
          inputs[i] = reshape(inputs[i], s);
        }
        extents.assign(inputs.size(), 1);
      } else {
        for (size_t i = 0; i < inputs.size(); ++i) {
          extents.push_back(plan.shapes[i][plan.axis]);
        }
      }
      return {concat_tensors(std::move(inputs), std::move(extents), plan.axis,
                             out)};
    }
    case kLiteRtOpCodeTflUnpack:
    case kLiteRtOpCodeTflSplit:
    case kLiteRtOpCodeTflSplitV: {
      std::vector<ResId> result;
      int start = 0;
      for (size_t i = 0; i < plan.outputs.size(); ++i) {
        Shape s = plan.shapes[0];
        s[plan.axis] = plan.sizes[i];
        std::vector<int32_t> begin(s.size(), 0);
        begin[plan.axis] = start;
        start += plan.sizes[i];
        ResId z = graph.AddSliceOperator(
            x, graph.AddTensorConstant(Attribute(begin)),
            graph.AddTensorConstant(Attribute(s)), type(s));
        result.push_back(reshape(z, plan.outputs[i]));
      }
      return result;
    }
    case kLiteRtOpCodeTflMean:
    case kLiteRtOpCodeTflReduceProd: {
      Shape s = plan.shapes[0];
      for (int32_t a : plan.parameters) {
        s[a] = 1;
        x = plan.code == kLiteRtOpCodeTflMean
                ? graph.AddReduceSumOperator(x, Attribute(a), type(s))
                : graph.AddReduceProductOperator(x, Attribute(a), type(s));
      }
      x = reshape(x, out);
      if (plan.code == kLiteRtOpCodeTflMean) {
        x = graph.AddMulOperator(x, constant(1 / plan.scalar, out),
                                 graph.AddTensorConstant(Attribute(int8_t{0})),
                                 t);
      }
      return {x};
    }
    case kLiteRtOpCodeTflSoftmax: {
      int a = out.size() - 1;
      Shape s = out;
      s[a] = 1;
      if (plan.scalar != 1) {
        x = graph.AddMulOperator(x, constant(plan.scalar, out),
                                 graph.AddTensorConstant(Attribute(int8_t{0})),
                                 t);
      }
      ResId max = graph.AddReduceMaxOperator(x, Attribute(a),
                                             Attribute(uint32_t{0}), type(s));
      x = graph.AddExpOperator(graph.AddSubOperator(x, max, t), t);
      ResId sum = graph.AddReduceSumOperator(x, Attribute(a), type(s));
      return {graph.AddMulOperator(
          x, graph.AddReciprocalOperator(sum, type(s)),
          graph.AddTensorConstant(Attribute(int8_t{0})), t)};
    }
    default:
      return {};
  }
  if (plan.activation == 1) {
    x = clamp(x, 0, std::numeric_limits<float>::infinity());
  }
  if (plan.activation == 3) x = clamp(x, 0, 6);
  return {x};
}
}  // namespace litert::arm_vulkan_ml
