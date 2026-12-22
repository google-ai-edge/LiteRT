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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PARTITION_FILTER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PARTITION_FILTER_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"

// Compute-density checks for the partition filter (compiler_plugin.cc): an
// island holding a tiny BATCH_MATMUL, CONV_2D or FULLY_CONNECTED (a few
// elements of arithmetic) is not exempt from small-partition filtering on
// account of that op alone.
//
// Plain functions over the graph, without TensorRT or CUDA, so that a host
// test holds them.
namespace litert::nvidia {

// Default multiply-add threshold for a dense op to exempt an island from
// small-partition dropping. Setting
// LITERT_NVIDIA_TENSORRT_MIN_DENSE_MULTIPLY_ADDS to 0 restores the rule that
// any dense op exempts its island.
inline constexpr uint64_t kDefaultMinDenseMultiplyAdds = 65536;

// Whether `op` is one of the compute-dense op codes the partition filter
// tracks (BATCH_MATMUL, CONV_2D, FULLY_CONNECTED).
inline bool IsComputeDenseOp(const litert::compiler::Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflBatchMatmul:
    case kLiteRtOpCodeTflConv2d:
    case kLiteRtOpCodeTflFullyConnected:
      return true;
    default:
      return false;
  }
}

namespace partition_filter_internal {

inline uint64_t SaturatingMul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) {
    return 0;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a * b;
}

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a + b;
}

// Product of a ranked tensor's static positive dimensions, saturating on
// 64-bit overflow; nullopt when unranked or any dimension is non-positive.
inline std::optional<uint64_t> StaticNumElements(
    const litert::compiler::Tensor& tensor) {
  const auto type = tensor.RankedTensorType();
  if (!type) {
    return std::nullopt;
  }
  uint64_t count = 1;
  for (const int32_t dim : type->Layout().Dimensions()) {
    if (dim <= 0) {
      return std::nullopt;
    }
    count = SaturatingMul(count, static_cast<uint64_t>(dim));
  }
  return count;
}

}  // namespace partition_filter_internal

// Multiply-adds of a BATCH_MATMUL, CONV_2D or FULLY_CONNECTED op from its
// static shapes, saturating on 64-bit overflow; nullopt ("unknown") when the
// shapes or required op options are missing or dynamic, or when `op` is not
// one of those three ops.
//  - FULLY_CONNECTED: output elements * input depth (weights dim 1).
//  - BATCH_MATMUL: output elements * contracted dimension of LHS.
//  - CONV_2D: output elements * filter elements per output channel
//    (filter dims 1 * 2 * 3, NHWC filter [O, Kh, Kw, I]).
inline std::optional<uint64_t> DenseOpMultiplyAdds(
    const litert::compiler::Op& op) {
  namespace internal = partition_filter_internal;
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (inputs.size() < 2 || outputs.empty()) {
    return std::nullopt;
  }
  const auto output_elements = internal::StaticNumElements(outputs[0]);
  if (!output_elements.has_value()) {
    return std::nullopt;
  }

  switch (op.Code()) {
    case kLiteRtOpCodeTflFullyConnected: {
      const auto weights_type = inputs[1].RankedTensorType();
      if (!weights_type || weights_type->Layout().Rank() != 2) {
        return std::nullopt;
      }
      const auto dims = weights_type->Layout().Dimensions();
      if (dims[0] <= 0 || dims[1] <= 0) {
        return std::nullopt;
      }
      return internal::SaturatingMul(*output_elements,
                                     static_cast<uint64_t>(dims[1]));
    }
    case kLiteRtOpCodeTflBatchMatmul: {
      const auto lhs_type = inputs[0].RankedTensorType();
      const LiteRtCompilerContext* ctx = op.ctx();
      if (!lhs_type || lhs_type->Layout().Rank() < 2 || ctx == nullptr) {
        return std::nullopt;
      }
      bool adj_x = false;
      if (ctx->get_batch_matmul_adj_x_option(op.Get(), &adj_x) !=
          kLiteRtStatusOk) {
        return std::nullopt;
      }
      const auto dims = lhs_type->Layout().Dimensions();
      const int32_t contracted =
          adj_x ? dims[dims.size() - 2] : dims[dims.size() - 1];
      if (contracted <= 0) {
        return std::nullopt;
      }
      return internal::SaturatingMul(*output_elements,
                                     static_cast<uint64_t>(contracted));
    }
    case kLiteRtOpCodeTflConv2d: {
      const auto filter_type = inputs[1].RankedTensorType();
      if (!filter_type || filter_type->Layout().Rank() != 4) {
        return std::nullopt;
      }
      const auto dims = filter_type->Layout().Dimensions();
      if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 || dims[3] <= 0) {
        return std::nullopt;
      }
      const uint64_t per_channel = internal::SaturatingMul(
          internal::SaturatingMul(static_cast<uint64_t>(dims[1]),
                                  static_cast<uint64_t>(dims[2])),
          static_cast<uint64_t>(dims[3]));
      return internal::SaturatingMul(*output_elements, per_channel);
    }
    default:
      return std::nullopt;
  }
}

// Dense-op summary of a candidate partition island.
struct IslandDenseCost {
  bool has_dense_op = false;
  bool has_unknown_cost = false;
  uint64_t known_multiply_adds = 0;

  // Whether the island is exempt from small-partition dropping for its dense
  // ops under `min_multiply_adds` (0 restores the rule that any dense op
  // exempts its island).
  bool ExemptsIsland(uint64_t min_multiply_adds) const {
    return has_dense_op &&
           (has_unknown_cost || known_multiply_adds >= min_multiply_adds);
  }
};

// Summarizes the compute-dense ops in `partition`.
inline IslandDenseCost ComputeIslandDenseCost(
    const LiteRtCompilerContext* ctx, const std::vector<LiteRtOp>& partition) {
  IslandDenseCost cost;
  for (LiteRtOp raw_op : partition) {
    const litert::compiler::Op op(ctx, raw_op);
    if (!IsComputeDenseOp(op)) {
      continue;
    }
    cost.has_dense_op = true;
    const auto macs = DenseOpMultiplyAdds(op);
    if (!macs.has_value()) {
      cost.has_unknown_cost = true;
    } else {
      cost.known_multiply_adds = partition_filter_internal::SaturatingAdd(
          cost.known_multiply_adds, *macs);
    }
  }
  return cost;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PARTITION_FILTER_H_
