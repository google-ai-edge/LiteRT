// Copyright (c) Qualcomm Innovation Center, Inc.
// All Rights Reserved.

#include "litert/vendors/qualcomm/core/builders/pack_op_builder.h"

#include <cstdint>
#include <vector>

#include "litert/vendors/qualcomm/core/builders/concatenation_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/builders/reshape_op_builder.h"
#include "litert/vendors/qualcomm/core/op_code.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "QnnOpDef.h"  // from @qairt

namespace qnn {

std::vector<OpWrapper> BuildPackOp(TensorPool& tensor_pool,
                                   const std::vector<TensorWrapperRef>& inputs,
                                   const std::vector<TensorWrapperRef>& outputs,
                                   const int32_t axis) {
  std::vector<OpWrapper> res;

  // pack op with only one input would violate op definition of qnn
  // we'll replace it with reshape op
  if (inputs.size() == 1) {
    res.emplace_back(CreateReshapeOp(inputs[0], outputs[0]));
    return res;
  }

  if (outputs[0].get().GetRank() != inputs[0].get().GetRank() + 1) {
    auto& concat_op = CreateOpWrapper(res, QNN_OP_CONCAT);
    for (const auto& input : inputs) {
      concat_op.AddInputTensor(input);
    }
    concat_op.AddOutputTensor(outputs[0]);
  } else {
    // TFLite PACK axis is relative to the output rank (input rank + 1), since
    // PACK inserts a new stacked dimension. For a negative axis, add the output
    // rank. e.g. axis=-2, inputs rank=4: correct adjusted = -2+5=3; wrong (bug)
    // = -2+4=2, which made QNN report "Expected 2 but got 32" on output[2].
    std::uint32_t adjusted_axis =
        axis < 0 ? axis + outputs[0].get().GetRank() : axis;
    // Match QTLD's workaround for high-rank Pack on HTP.
    if (inputs[0].get().GetRank() > 3 &&
        adjusted_axis < inputs[0].get().GetRank()) {
      auto concat_dims = inputs[0].get().GetDimensions();
      concat_dims[adjusted_axis] *= inputs.size();
      auto& concat_output =
          tensor_pool.CloneNativeTensorFrom(outputs[0], concat_dims);
      res.emplace_back(CreateConcatenationOp(
          std::vector<ConstTensorWrapperRef>(inputs.begin(), inputs.end()),
          concat_output, adjusted_axis));
      res.emplace_back(CreateReshapeOp(concat_output, outputs[0]));
    } else {
      res.emplace_back(CreatePackOp(
          std::vector<ConstTensorWrapperRef>(inputs.begin(), inputs.end()),
          outputs[0], adjusted_axis));
    }
  }

  return res;
}

OpWrapper CreatePackOp(const std::vector<ConstTensorWrapperRef>& inputs,
                       const TensorWrapper& output_0, std::uint32_t axis) {
  OpWrapper op(GetUniqueOpName(QNN_OP_PACK), QNN_OP_PACK, QnnOpCode::kPack);
  for (const auto& input : inputs) {
    op.AddInputTensor(input);
  }
  op.AddOutputTensor(output_0);
  op.AddScalarParam<uint32_t>(QNN_OP_PACK_PARAM_AXIS, axis);
  return op;
}

}  // namespace qnn
