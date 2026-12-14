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

#include "tensor/backends/ynnpack/conversion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/conversion.h"
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/ynnpack/graph.h"
#include "tensor/backends/ynnpack/utils.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {
namespace {

// Appends `values` to the graph's constant buffers and returns a stable pointer
// to the copy. YNNPACK keeps a view over constant data, so the backing storage
// has to outlive the subgraph.
template <class T>
const void* KeepAlive(NnpackGraph& graph, absl::Span<const T> values) {
  const char* begin = reinterpret_cast<const char*>(values.data());
  graph.constant_buffers().emplace_back(begin,
                                        begin + values.size() * sizeof(T));
  return graph.constant_buffers().back().data();
}

graph::Tensor UnwrapViewInput(graph::Tensor t) {
  while (true) {
    absl::StatusOr<std::shared_ptr<graph::Operation>> prod =
        graph::GetProducer(t);
    if (!prod.ok() || *prod == nullptr || (*prod)->inputs.empty()) {
      break;
    }
    const absl::string_view name = (*prod)->GetName();
    if (name != "Reshape" && name != "Squeeze" && name != "ExpandDims") {
      break;
    }
    t = (*prod)->inputs[0];
  }
  return t;
}

}  // namespace

ynn_type ToYnnType(Type type) {
  switch (type) {
    case Type::kI2:
      return ynn_type_int2;
    case Type::kI4:
      return ynn_type_int4;
    case Type::kI8:
      return ynn_type_int8;
    case Type::kI32:
      return ynn_type_int32;
    case Type::kU2:
      return ynn_type_uint2;
    case Type::kU4:
      return ynn_type_uint4;
    case Type::kU8:
    case Type::kBOOL:
      return ynn_type_uint8;
    case Type::kFP16:
      return ynn_type_fp16;
    case Type::kFP32:
      return ynn_type_fp32;
    case Type::kFP64:
      return ynn_type_fp64;
    case Type::kBF16:
      return ynn_type_bf16;
    case Type::kUnknown:
    case Type::kI16:
    case Type::kI64:
    case Type::kU16:
    case Type::kU32:
    case Type::kU64:
      return ynn_type_invalid;
  }
  return ynn_type_invalid;
}

absl::Status YnnpackBuildContext::EnsureInitialized() {
  // YNNPACK has no global initialization entry point.
  return absl::OkStatus();
}

std::unique_ptr<NnpackGraph> YnnpackBuildContext::CreateEmptyGraph() {
  return std::make_unique<YnnpackGraph>();
}

absl::Status YnnpackBuildContext::CreateSubgraph(size_t external_value_ids,
                                                 uint32_t flags) {
  LRT_TENSOR_RETURN_IF_ERROR(static_cast<YnnpackGraph*>(graph_.get())
                                 ->ResetSubgraph(external_value_ids, flags));
  return absl::OkStatus();
}

ynn_type YnnpackBuildContext::GetQuantizedStorageType(
    const graph::TensorInformation& info) {
  return ToYnnType(info.type);
}

size_t YnnpackBuildContext::GetBlockSize(const Quantization& quantization) {
  absl::StatusOr<const BlockwiseQuantization&> bwq =
      quantization.As<const BlockwiseQuantization>();
  return bwq.ok() ? static_cast<size_t>(bwq->block_size) : 0;
}

int YnnpackBuildContext::GetQuantizedDimension(
    const Quantization& quantization) {
  if (absl::StatusOr<const BlockwiseQuantization&> bwq =
          quantization.As<const BlockwiseQuantization>();
      bwq.ok()) {
    return bwq->quantized_dimension;
  }
  if (absl::StatusOr<const PerChannelAffineQuantization&> pcq =
          quantization.As<const PerChannelAffineQuantization>();
      pcq.ok() && pcq->scales.size() != 1) {
    return pcq->quantized_dimension;
  }
  return -1;
}

absl::StatusOr<std::vector<float>> YnnpackBuildContext::GetScales(
    const Quantization& quantization) {
  if (absl::StatusOr<const BlockwiseQuantization&> bwq =
          quantization.As<const BlockwiseQuantization>();
      bwq.ok()) {
    bwq->EnsureMaterialized();
    std::vector<float> scales_copy;
    if (!bwq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints&) {
              scales_copy.assign(scales.begin(), scales.end());
            })) {
      return absl::FailedPreconditionError(
          "Blockwise quantization parameters could not be materialized.");
    }
    return scales_copy;
  }
  if (absl::StatusOr<const PerChannelAffineQuantization&> pcq =
          quantization.As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    return pcq->scales;
  }
  return std::vector<float>{};
}

absl::StatusOr<std::vector<int32_t>> YnnpackBuildContext::GetZeroPoints(
    const Quantization& quantization) {
  if (absl::StatusOr<const BlockwiseQuantization&> bwq =
          quantization.As<const BlockwiseQuantization>();
      bwq.ok()) {
    bwq->EnsureMaterialized();
    absl::StatusOr<std::vector<int32_t>> zero_points;
    if (!bwq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints& zps) {
              zero_points = zps.CopyAs<int32_t>(scales.size());
            })) {
      return absl::FailedPreconditionError(
          "Blockwise quantization parameters could not be materialized.");
    }
    return zero_points;
  }
  if (absl::StatusOr<const PerChannelAffineQuantization&> pcq =
          quantization.As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    return pcq->zero_points.CopyAs<int32_t>(pcq->scales.size());
  }
  return std::vector<int32_t>{};
}

bool YnnpackBuildContext::IsSymmetric(const Quantization& quantization) {
  if (absl::StatusOr<const BlockwiseQuantization&> bwq =
          quantization.As<const BlockwiseQuantization>();
      bwq.ok()) {
    bwq->EnsureMaterialized();
    bool is_symmetric = false;
    if (!bwq->WithMaterializedParams(
            [&](absl::Span<const float>, const ZeroPoints& zps) {
              is_symmetric = zps.IsSymmetric();
            })) {
      return false;
    }
    return is_symmetric;
  }
  if (absl::StatusOr<const PerChannelAffineQuantization&> pcq =
          quantization.As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    return pcq->zero_points.IsSymmetric();
  }
  return true;
}

size_t YnnpackBuildContext::ElementsPerByte(ynn_type type) {
  switch (type) {
    case ynn_type_int2:
    case ynn_type_uint2:
      return 4;
    case ynn_type_int4:
    case ynn_type_uint4:
      return 2;
    case ynn_type_int8:
    case ynn_type_uint8:
      return 1;
    default:
      return 0;
  }
}

absl::Status YnnpackBuildContext::ValidateQuantization(
    const graph::TensorInformation& info) {
  if (info.quantization == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat(info.name, ": the tensor isn't quantized."));
  }
  if (GetQuantizedStorageType(info) == ynn_type_invalid) {
    return absl::InvalidArgumentError(
        absl::StrCat(info.name, ": unsupported quantized storage type."));
  }
  const graph::Shape& dims = info.shape;

  if (absl::StatusOr<const BlockwiseQuantization&> bwq =
          info.quantization->As<const BlockwiseQuantization>();
      bwq.ok()) {
    if (bwq->block_size <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(info.name, ": block_size must be > 0."));
    }
    if (dims.size() != 2) {
      return absl::UnimplementedError(absl::StrCat(
          info.name, ": blockwise quantization requires a rank 2 tensor."));
    }
    if (dims[0] <= 0 || dims[1] <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          info.name, ": blockwise quantized tensor dimensions must be > 0."));
    }
    const int quantized_dimension = bwq->quantized_dimension;
    if (quantized_dimension != 0 && quantized_dimension != 1) {
      return absl::InvalidArgumentError(
          absl::StrCat(info.name, ": quantized_dimension is out of range."));
    }
    const size_t block_size = static_cast<size_t>(bwq->block_size);
    const size_t channels = static_cast<size_t>(dims[quantized_dimension]);
    const size_t reduction = static_cast<size_t>(dims[1 - quantized_dimension]);
    if (reduction % block_size != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          info.name, ": the blocked dimension (", reduction,
          ") must be a multiple of block_size (", block_size, ")."));
    }
    const size_t num_blocks = reduction / block_size;
    if (num_blocks > 0 &&
        channels > std::numeric_limits<size_t>::max() / num_blocks) {
      return absl::InvalidArgumentError(absl::StrCat(
          info.name, ": blockwise expected block count overflows size_t."));
    }
    const size_t expected_blocks = channels * num_blocks;
    bwq->EnsureMaterialized();
    absl::Status status;
    if (!bwq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints& zps) {
              if (scales.size() != expected_blocks) {
                status = absl::InvalidArgumentError(absl::StrCat(
                    info.name, ": blockwise scale count (", scales.size(),
                    ") doesn't match the expected block count (",
                    expected_blocks, ")."));
                return;
              }
              status = zps.Validate<float>(scales.size());
            })) {
      return absl::FailedPreconditionError(absl::StrCat(
          info.name,
          ": blockwise quantization parameters could not be materialized."));
    }
    return status;
  }

  if (absl::StatusOr<const PerChannelAffineQuantization&> pcq =
          info.quantization->As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    // A single scale is per-tensor quantization, which applies to any rank.
    if (pcq->scales.size() != 1) {
      const int quantized_dimension = pcq->quantized_dimension;
      if (quantized_dimension < 0 ||
          static_cast<size_t>(quantized_dimension) >= dims.size()) {
        return absl::InvalidArgumentError(
            absl::StrCat(info.name, ": quantized_dimension is out of range."));
      }
      if (pcq->scales.size() !=
          static_cast<size_t>(dims[quantized_dimension])) {
        return absl::InvalidArgumentError(absl::StrCat(
            info.name, ": per-channel scale count (", pcq->scales.size(),
            ") doesn't match the quantized dimension size (",
            dims[quantized_dimension], ")."));
      }
    }
    return pcq->zero_points.Validate<int32_t>(pcq->scales.size());
  }

  return absl::UnimplementedError(
      absl::StrCat(info.name, ": unsupported quantization type."));
}

absl::StatusOr<uint32_t> YnnpackBuildContext::DefineDequantizedValue(
    const graph::Tensor& tensor, uint32_t data_id, uint32_t fp32_id) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(tensor));
  LRT_TENSOR_RETURN_IF_ERROR(ValidateQuantization(info));
  if (GetBlockSize(*info.quantization) > 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        fp32_id, DefineBlockwiseDequantize(info, data_id, fp32_id));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        fp32_id, DefinePerChannelDequantize(info, data_id, fp32_id));
  }
  quantized_data_ids_[tensor] = data_id;
  return fp32_id;
}

absl::Status YnnpackBuildContext::DefineTensorValue(const graph::Tensor& tensor,
                                                    NnpackValue& value) {
  const graph::TensorInformation& info = value.info;
  const bool is_external =
      (value.flags & (FlagExternalInput() | FlagExternalOutput())) != 0;

  if (info.buffer && !is_external) {
    value.data = info.buffer->Lock();
    graph_->keep_alive_buffers().push_back(info.buffer);
    if (const size_t expected_bytes = BufferSize(info.type, info.GetSize());
        value.data.size() < expected_bytes) {
      return absl::InvalidArgumentError(
          absl::StrCat(info.name, ": the buffer holds ", value.data.size(),
                       " bytes, but the tensor needs ", expected_bytes, "."));
    }
  }

  const std::vector<size_t> dims(info.shape.begin(), info.shape.end());
  const size_t* dims_ptr = dims.empty() ? nullptr : dims.data();
  const void* data_ptr = value.data.data();
  ynn_subgraph_t sg = subgraph();

  // Only external values may reuse a pre-assigned id; everything else is an
  // internal value that YNNPACK allocates an id for.
  const bool is_external_input = (value.flags & FlagExternalInput()) != 0;
  uint32_t id = is_external ? value.id : kInferredValueId;

  // YNNPACK doesn't support tensors that are both an external input and an
  // external output. We declare the value as an input only to work around this.
  // The runner still treats the tensor as an output: the same host buffer is
  // shared between the input and the output and `ynn_get_external_value_shape`
  // reports the shape from the input's buffer descriptor. Reading the output
  // therefore yields the passthrough data.
  uint32_t ynn_flags = value.flags;
  if (is_external_input) {
    ynn_flags &= ~FlagExternalOutput();
  }

  // An extent declared here is static for the lifetime of the subgraph. By
  // default every dimension of an external input is declared dynamic (0) to let
  // the runner reshape it; when `options_.static_external_inputs` is enabled,
  // external input dimensions use `info.shape` except for axes explicitly
  // listed in `options_.dynamic_external_input_axes`.
  std::vector<size_t> external_input_dims;
  if (is_external_input) {
    if (options_.static_external_inputs) {
      external_input_dims = dims;
      if (auto it = options_.dynamic_external_input_axes.find(tensor);
          it != options_.dynamic_external_input_axes.end()) {
        for (int32_t axis : it->second) {
          if (axis < 0 ||
              static_cast<size_t>(axis) >= external_input_dims.size()) {
            return absl::InvalidArgumentError(absl::StrCat(
                info.name, ": dynamic_external_input_axes entry ", axis,
                " is out of range for rank ", external_input_dims.size()));
          }
          external_input_dims[axis] = 0;
        }
      }
    } else {
      external_input_dims.assign(dims.size(), 0);
    }
    dims_ptr =
        external_input_dims.empty() ? nullptr : external_input_dims.data();
  }

  if (info.quantization == nullptr) {
    const ynn_type type = ToYnnType(info.type);
    if (type == ynn_type_invalid) {
      return absl::InvalidArgumentError(
          absl::StrCat(info.name, ": unsupported tensor type ",
                       static_cast<int>(info.type)));
    }
    LRT_TENSOR_RETURN_IF_ERROR(ynn_define_tensor(
        sg, type, dims.size(), dims_ptr, data_ptr, ynn_flags, &id))
        << "Could not define a new tensor value.";
    value.id = id;
    return absl::OkStatus();
  }

  if (is_external) {
    return absl::UnimplementedError(
        absl::StrCat(info.name,
                     ": quantized external values are not supported by the "
                     "YNNPACK backend."));
  }

  // YNNPACK doesn't carry quantization parameters on values, so the backend
  // works on the fp32 value of quantized tensors, and keeps the id of their
  // integer data on the side for the lowerings that can use it (see
  // `FindQuantizedDataId`).
  //
  // A quantized tensor that an op produces (e.g. `Transpose` propagates the
  // quantization of its input) is defined as a plain fp32 value that its
  // producer writes. If the producer can move the integers instead, it records
  // the integer data itself with `DefineDequantizedValue`.
  if (info.buffer == nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(ynn_define_tensor(sg, ynn_type_fp32, dims.size(),
                                                 dims_ptr, /*data=*/nullptr,
                                                 /*flags=*/0, &id))
        << "Could not define the value of a quantized tensor.";
    value.id = id;
    return absl::OkStatus();
  }

  // A quantized constant is defined as its integer data plus a dequantize
  // producing the fp32 value. The dot lowerings consume the data directly, in
  // which case YNNPACK removes the unused dequantize. Other consumers read the
  // fp32 value: YNNPACK doesn't constant fold the dequantize because its output
  // is larger than its input, so it runs on every invoke.
  LRT_TENSOR_RETURN_IF_ERROR(ValidateQuantization(info));
  uint32_t data_id = kInferredValueId;
  LRT_TENSOR_RETURN_IF_ERROR(ynn_define_tensor(
      sg, GetQuantizedStorageType(info), dims.size(), dims_ptr, data_ptr,
      /*flags=*/0, &data_id))
      << "Could not define the integer data of a quantized tensor.";
  LRT_TENSOR_ASSIGN_OR_RETURN(value.id,
                              DefineDequantizedValue(tensor, data_id));
  return absl::OkStatus();
}

absl::StatusOr<uint32_t> YnnpackBuildContext::DefineQuantizationScales(
    absl::Span<const float> scales, absl::Span<const size_t> dims) {
  const void* data = KeepAlive(*graph_, scales);
  uint32_t scale_id = kInferredValueId;
  LRT_TENSOR_RETURN_IF_ERROR(ynn_define_tensor(
      subgraph(), ynn_type_fp32, dims.size(),
      dims.empty() ? nullptr : dims.data(), data, /*flags=*/0, &scale_id))
      << "Could not define quantization scales.";
  return scale_id;
}

absl::StatusOr<uint32_t> YnnpackBuildContext::DefineQuantizationZeroPoints(
    absl::Span<const int32_t> zero_points, absl::Span<const size_t> dims) {
  // A symmetric quantization scheme doesn't need a zero point node at all, and
  // YNNPACK has a faster path for that case.
  const bool all_zeros = std::all_of(zero_points.begin(), zero_points.end(),
                                     [](int32_t zp) { return zp == 0; });
  if (all_zeros) {
    return static_cast<uint32_t>(YNN_INVALID_VALUE_ID);
  }

  const void* data = KeepAlive(*graph_, zero_points);
  uint32_t zero_point_id = kInferredValueId;
  LRT_TENSOR_RETURN_IF_ERROR(ynn_define_tensor(
      subgraph(), ynn_type_int32, dims.size(),
      dims.empty() ? nullptr : dims.data(), data, /*flags=*/0, &zero_point_id))
      << "Could not define quantization zero points.";
  return zero_point_id;
}

absl::StatusOr<uint32_t> YnnpackBuildContext::DefinePerChannelDequantize(
    const graph::TensorInformation& info, uint32_t data_id, uint32_t fp32_id) {
  const Quantization& quantization = *info.quantization;
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> scales,
                              GetScales(quantization));
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<int32_t> zero_points,
                              GetZeroPoints(quantization));

  // The scales apply along the quantized dimension; every other dimension is
  // declared with extent 1, which makes it a broadcast dimension, so the scale
  // tensor is elementwise-compatible with the weights. A per-tensor scale is a
  // scalar, which broadcasts in every dimension.
  std::vector<size_t> param_dims;
  if (const int quantized_dimension = GetQuantizedDimension(quantization);
      quantized_dimension >= 0) {
    param_dims.assign(info.shape.size(), 1);
    param_dims[quantized_dimension] = scales.size();
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const uint32_t scale_id,
      DefineQuantizationScales(absl::MakeConstSpan(scales), param_dims));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const uint32_t zero_point_id,
      DefineQuantizationZeroPoints(absl::MakeConstSpan(zero_points),
                                   param_dims));

  LRT_TENSOR_RETURN_IF_ERROR(
      ynn_define_dequantize(subgraph(), data_id, zero_point_id, scale_id,
                            ynn_type_fp32, &fp32_id, /*flags=*/0))
      << info.name
      << ": could not define the dequantize node of a quantized tensor.";
  return fp32_id;
}

absl::StatusOr<uint32_t> YnnpackBuildContext::DefineBlockwiseDequantize(
    const graph::TensorInformation& info, uint32_t data_id, uint32_t fp32_id) {
  const Quantization& quantization = *info.quantization;
  LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bwq,
                              quantization.As<const BlockwiseQuantization>());
  const int quantized_dimension = GetQuantizedDimension(quantization);
  const size_t block_size = GetBlockSize(quantization);
  const size_t channels = info.shape[quantized_dimension];
  const size_t num_blocks = info.shape[1 - quantized_dimension] / block_size;
  const absl::string_view name = info.name;
  ynn_subgraph_t sg = subgraph();

  bwq.EnsureMaterialized();
  std::vector<float> scales;
  std::vector<float> float_mins;
  std::vector<int32_t> int_zero_points;
  bool has_float_mins = false;
  absl::Status param_status;
  if (!bwq.WithMaterializedParams([&](absl::Span<const float> bwq_scales,
                                      const ZeroPoints& zps) {
        scales.assign(bwq_scales.begin(), bwq_scales.end());
        if (!zps.IsSymmetric() && zps.Data<float>().ok()) {
          has_float_mins = true;
          float_mins.resize(bwq_scales.size());
          param_status = zps.Visit(bwq_scales.size(), [&](auto zp_view) {
            for (size_t i = 0; i < bwq_scales.size(); ++i) {
              float_mins[i] = -bwq_scales[i] * static_cast<float>(zp_view[i]);
            }
          });
        } else {
          absl::StatusOr<std::vector<int32_t>> copied =
              zps.CopyAs<int32_t>(bwq_scales.size());
          if (!copied.ok()) {
            param_status = copied.status();
          } else {
            int_zero_points = std::move(*copied);
          }
        }
      })) {
    return absl::FailedPreconditionError(absl::StrCat(
        name,
        ": blockwise quantization parameters could not be materialized."));
  }
  LRT_TENSOR_RETURN_IF_ERROR(param_status);

  // To dequantize using blocks, we split the quantization axis using the block
  // size, this allows `ynn_define_dequantize` to broadcast the scales/zero
  // points along the created axis. We then fuse back the output tensor to the
  // orginal shape.
  //
  // Example:
  // ```
  // block size of 4, quantized axis = 1
  // data [2, 8]         scales [2, 2]
  //       ┌──┤ split               │ extend last dimension to broadcast
  //   [2, 2, 4]                [2, 2, 1]
  //       └────── dequantize ──────┘
  //                    │
  //                [2, 2, 4]
  //                    └──┤ fuse
  //                   [2, 8]
  // ```
  //
  // The parameters are stored as [channels, num_blocks]. When the weights are
  // [reduction, channels], the blocks run along dimension 0, so the data is
  // split into [num_blocks, block_size, channels], and the parameters are
  // transposed to [num_blocks, 1, channels].
  const int32_t blocked_axis = quantized_dimension == 0 ? 1 : 0;
  // The extent 1 dimension of the parameters is a broadcast dimension.
  const size_t param_dims[] = {channels, num_blocks, 1};
  // Moves the channels of [channels, num_blocks, 1] parameters last.
  auto to_param_layout = [&](uint32_t param_id) -> absl::StatusOr<uint32_t> {
    if (quantized_dimension == 0 || param_id == YNN_INVALID_VALUE_ID) {
      return param_id;
    }
    const int32_t axes[] = {1, 2, 0};
    uint32_t transposed_id = kInferredValueId;
    LRT_TENSOR_RETURN_IF_ERROR(ynn_define_static_transpose(
        sg, /*num_axes=*/3, axes, param_id, &transposed_id, /*flags=*/0))
        << name << ": could not transpose a blockwise quantization parameter.";
    return transposed_id;
  };

  // Splitting the innermost dimension of sub-byte data requires the blocks to
  // fill whole bytes.
  const size_t elements_per_byte =
      ElementsPerByte(GetQuantizedStorageType(info));
  if (quantized_dimension == 0 && elements_per_byte > 1 &&
      block_size % elements_per_byte != 0) {
    return absl::UnimplementedError(absl::StrCat(
        name, ": the blocks of sub-byte weights must fill whole bytes."));
  }
  const size_t splits[] = {num_blocks, block_size};
  uint32_t split_id = kInferredValueId;
  LRT_TENSOR_RETURN_IF_ERROR(ynn_define_split_dim(sg, blocked_axis,
                                                  /*num_splits=*/2, splits,
                                                  data_id, &split_id,
                                                  /*flags=*/0))
      << name << ": could not split the blocks of blockwise quantized data.";

  LRT_TENSOR_ASSIGN_OR_RETURN(
      uint32_t scale_id,
      DefineQuantizationScales(absl::MakeConstSpan(scales), param_dims));
  LRT_TENSOR_ASSIGN_OR_RETURN(scale_id, to_param_layout(scale_id));

  uint32_t dequantized_id = kInferredValueId;
  if (has_float_mins) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        uint32_t min_id,
        DefineQuantizationScales(absl::MakeConstSpan(float_mins), param_dims));
    LRT_TENSOR_ASSIGN_OR_RETURN(min_id, to_param_layout(min_id));
    uint32_t scaled_id = kInferredValueId;
    LRT_TENSOR_RETURN_IF_ERROR(ynn_define_dequantize(
        sg, split_id, /*zero_point_id=*/YNN_INVALID_VALUE_ID, scale_id,
        ynn_type_fp32, &scaled_id, /*flags=*/0))
        << name
        << ": could not define the dequantize node of a blockwise quantized "
           "tensor.";
    LRT_TENSOR_RETURN_IF_ERROR(ynn_define_binary(
        sg, ynn_binary_add, scaled_id, min_id, &dequantized_id, /*flags=*/0))
        << name
        << ": could not add floating-point zero-point offsets for blockwise "
           "dequantize.";
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        uint32_t zero_point_id,
        DefineQuantizationZeroPoints(absl::MakeConstSpan(int_zero_points),
                                     param_dims));
    LRT_TENSOR_ASSIGN_OR_RETURN(zero_point_id, to_param_layout(zero_point_id));

    LRT_TENSOR_RETURN_IF_ERROR(
        ynn_define_dequantize(sg, split_id, zero_point_id, scale_id,
                              ynn_type_fp32, &dequantized_id, /*flags=*/0))
        << name
        << ": could not define the dequantize node of a blockwise quantized "
           "tensor.";
  }

  LRT_TENSOR_RETURN_IF_ERROR(ynn_define_fuse_dim(sg, blocked_axis,
                                                 /*axes_count=*/2,
                                                 dequantized_id, &fp32_id,
                                                 /*flags=*/0))
      << name << ": could not fuse the blocks of dequantized values.";
  return fp32_id;
}

absl::Status YnnpackBuildContext::DefineConstantTensor(
    Type datatype, absl::Span<const size_t> shape, const void* data,
    uint32_t* id) {
  const ynn_type type = ToYnnType(datatype);
  if (type == ynn_type_invalid) {
    return absl::InvalidArgumentError("Unsupported constant datatype");
  }
  *id = kInferredValueId;
  return YnnStatusToAbsl(
      ynn_define_tensor(subgraph(), type, shape.size(),
                        shape.empty() ? nullptr : shape.data(), data,
                        /*flags=*/0, id),
      "ynn_define_tensor");
}

absl::Status YnnpackBuildContext::LowerOp(const graph::Operation& op) {
  const YnnpackOperation* op_ext = op.GetExtension<YnnpackOperation>();
  if (op_ext == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Operation ", op.GetName(), " does not implement YNNPACK operation."));
  }
  return op_ext->ToYnnpack(op, *this);
}

bool YnnpackBuildContext::ShouldCanonicalizeToBlock16(
    const graph::Tensor& input) const {
  const auto it = input_block_sizes_.find(UnwrapViewInput(input));
  return it != input_block_sizes_.end() && it->second == 0;
}

bool YnnpackBuildContext::HasStaticShape(const graph::Tensor& tensor) const {
  if (static_shape_tensors_.contains(tensor)) {
    return true;
  }
  absl::StatusOr<graph::TensorInformation> info = graph::GetInfo(tensor);
  return info.ok() && info->buffer != nullptr;
}

absl::StatusOr<std::unique_ptr<YnnpackGraph>> BuildYnnpackGraph(
    std::vector<TensorHandle> outputs, const YnnpackGraphOptions& options) {
  if (!options.static_external_inputs &&
      !options.dynamic_external_input_axes.empty()) {
    return absl::InvalidArgumentError(
        "YnnpackGraphOptions::dynamic_external_input_axes requires "
        "static_external_inputs to be true.");
  }
  uint32_t next_id = 0;
  absl::flat_hash_map<graph::Tensor, uint32_t> external_ids;
  for (const TensorHandle& out : outputs) {
    auto [it, inserted] = external_ids.insert({out.GetRaw(), next_id});
    next_id += inserted;
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<const graph::Operation*> plan,
                              GetExecutionPlan(outputs));
  absl::flat_hash_map<graph::Tensor, size_t> input_block_sizes;
  absl::flat_hash_set<graph::Tensor> static_shape_tensors;
  absl::flat_hash_set<graph::Tensor> non_fc_filter_uses;
  for (const TensorHandle& out : outputs) {
    non_fc_filter_uses.insert(out.GetRaw());
  }
  for (const graph::Operation* op : plan) {
    const absl::string_view op_name = op->GetName();
    if ((op_name == "FullyConnected" || op_name == "BatchMatMul") &&
        op->inputs.size() >= 2) {
      if (absl::StatusOr<graph::TensorInformation> w_info =
              graph::GetInfo(op->inputs[1]);
          w_info.ok() && w_info->quantization != nullptr) {
        const size_t bs =
            YnnpackBuildContext::GetBlockSize(*w_info->quantization);
        if (bs > 0 && bs % 16 == 0) {
          const graph::Tensor root = UnwrapViewInput(op->inputs[0]);
          auto [it, inserted] = input_block_sizes.insert({root, bs});
          if (!inserted && it->second != bs) {
            it->second = 0;
          }
        }
      }
    }
    bool all_inputs_static = options.static_external_inputs;
    const bool is_fc = op_name == "FullyConnected" && op->inputs.size() >= 2;
    for (size_t i = 0; i < op->inputs.size(); ++i) {
      const graph::Tensor& t = op->inputs[i];
      if (!is_fc || i != 1) {
        non_fc_filter_uses.insert(t);
      }
      if (!graph::GetStatus(t).ok()) {
        continue;
      }
      absl::StatusOr<graph::TensorInformation> info = graph::GetInfo(t);
      if (!info.ok()) {
        all_inputs_static = false;
        continue;
      }
      if (info->buffer != nullptr) {
        continue;
      }
      if (absl::StatusOr<std::shared_ptr<graph::Operation>> producer_or =
              graph::GetProducer(t);
          producer_or.ok() && *producer_or != nullptr) {
        if (!static_shape_tensors.contains(t)) {
          all_inputs_static = false;
        }
        continue;
      }
      auto [it, inserted] = external_ids.insert({t, next_id});
      next_id += inserted;
      if (options.static_external_inputs) {
        const auto dyn_it = options.dynamic_external_input_axes.find(t);
        if (dyn_it == options.dynamic_external_input_axes.end() ||
            dyn_it->second.empty()) {
          static_shape_tensors.insert(t);
        } else {
          all_inputs_static = false;
        }
      }
    }
    if (all_inputs_static) {
      if (absl::StatusOr<std::vector<graph::Tensor>> op_outputs =
              graph::GetOutputs(*op);
          op_outputs.ok()) {
        for (const graph::Tensor& out_t : *op_outputs) {
          static_shape_tensors.insert(out_t);
        }
      }
    }
  }

  YnnpackBuildContext ctx(std::move(outputs), std::move(external_ids));
  ctx.SetInputBlockSizes(std::move(input_block_sizes));
  ctx.SetGraphOptions(options);
  ctx.SetStaticShapeTensors(std::move(static_shape_tensors));
  LRT_TENSOR_RETURN_IF_ERROR(BuildNnpackGraph(ctx));
  LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<NnpackGraph> graph,
                              ctx.Finalize());
  for (const graph::Tensor& filter : ctx.packed_weight_candidates()) {
    if (non_fc_filter_uses.contains(filter) ||
        ctx.non_packed_weight_uses().contains(filter)) {
      continue;
    }
    auto it = graph->tensor_index().find(filter);
    if (it != graph->tensor_index().end() &&
        it->second < graph->mutable_values().size()) {
      NnpackValue& val = graph->mutable_values()[it->second];
      if (val.flags == 0) {
        val.packed_only = true;
      }
    }
  }
  return std::unique_ptr<YnnpackGraph>(
      static_cast<YnnpackGraph*>(graph.release()));
}

}  // namespace litert::tensor
