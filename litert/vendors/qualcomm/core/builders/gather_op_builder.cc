// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/builders/gather_op_builder.h"

#include <cstdint>
#include <vector>

#include "QnnOpDef.h"  // from @qairt
#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace qnn {

std::vector<OpWrapper> BuildGatherOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, const std::int32_t axis,
    const std::int32_t batch_dims, const BackendType backend_type) {
  std::vector<OpWrapper> res;

  if (batch_dims != 0) {
    QNN_LOG_ERROR("The batch dimension of Gather OP is not equal to 0.");
    return res;
  }

  if (inputs.size() < 2 || outputs.empty()) {
    QNN_LOG_ERROR("Gather OP expects at least 2 inputs and 1 output.");
    return res;
  }

  const TensorWrapper& params = inputs[0].get();
  const TensorWrapper& indices = inputs[1].get();
  const TensorWrapper& output = outputs[0].get();
  const std::int32_t adjusted_axis =
      axis >= 0 ? axis : axis + static_cast<std::int32_t>(params.GetRank());

  // Workaround for a QNN HTP bug where 8-bit quantized Gather with 3D params
  // [D0, D1, D2], axis=2, and 2D indices [1, K] (producing 4D output
  // [D0, D1, 1, K]) miscomputes outer-dimension strides and leaves trailing
  // elements uninitialized. Lower via 1D indices [K] -> 3D Gather [D0, D1, K]
  // -> Reshape to [D0, D1, 1, K].
  if (backend_type == BackendType::kHtpBackend &&
      (params.IsQuantI8() || params.IsQuantU8()) &&
      !output.IsPerChannelQuant() && params.GetRank() == 3 &&
      adjusted_axis == 2 && indices.GetRank() == 2 &&
      indices.GetDimension(0) == 1 && output.GetRank() == 4) {
    const std::uint32_t num_indices = indices.GetDimension(1);
    TensorWrapper* flat_indices = nullptr;
    if (indices.IsTensorStatic()) {
      flat_indices = &tensor_pool.CloneStaticTensorFrom(indices, {num_indices});
    } else {
      flat_indices = &tensor_pool.CloneNativeTensorFrom(indices, {num_indices});
      auto& reshape_indices_op = CreateOpWrapper(res, QNN_OP_RESHAPE);
      reshape_indices_op.AddInputTensor(indices);
      reshape_indices_op.AddOutputTensor(*flat_indices);
    }

    const std::vector<std::uint32_t> gather_out_dims = {
        params.GetDimension(0), params.GetDimension(1), num_indices};
    TensorWrapper& gather_out =
        tensor_pool.CloneNativeTensorFrom(output, gather_out_dims);

    auto& gather_op = CreateOpWrapper(res, QNN_OP_GATHER);
    gather_op.AddInputTensor(params);
    gather_op.AddInputTensor(*flat_indices);
    gather_op.AddOutputTensor(gather_out);
    gather_op.AddScalarParam<std::int32_t>(QNN_OP_GATHER_PARAM_AXIS,
                                           adjusted_axis);

    auto& reshape_out_op = CreateOpWrapper(res, QNN_OP_RESHAPE);
    reshape_out_op.AddInputTensor(gather_out);
    reshape_out_op.AddOutputTensor(output);
    return res;
  }

  auto& gather_op = CreateOpWrapper(res, QNN_OP_GATHER);
  for (const auto& input : inputs) {
    gather_op.AddInputTensor(input);
  }
  for (const auto& output_tensor : outputs) {
    gather_op.AddOutputTensor(output_tensor);
  }
  gather_op.AddScalarParam<std::int32_t>(QNN_OP_GATHER_PARAM_AXIS,
                                         adjusted_axis);

  return res;
}

}  // namespace qnn
