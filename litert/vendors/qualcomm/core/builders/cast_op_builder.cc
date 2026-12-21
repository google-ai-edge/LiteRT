// Copyright (c) Qualcomm Innovation Center, Inc.
// All Rights Reserved.

#include "litert/vendors/qualcomm/core/builders/cast_op_builder.h"

#include <cstdint>
#include <vector>

#include "QnnOpDef.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "litert/vendors/qualcomm/core/builders/elementwise_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/op_code.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace qnn {

OpWrapper CreateCastOp(const TensorWrapper& input,
                       const TensorWrapper& output) {
  OpWrapper op(GetUniqueOpName(QNN_OP_CAST), QNN_OP_CAST, QnnOpCode::kCast);
  op.AddInputTensor(input);
  op.AddOutputTensor(output);
  return op;
}

std::vector<OpWrapper> BuildCastOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, BackendType backend_type) {
  std::vector<OpWrapper> res;
  if (inputs.empty() || outputs.empty()) {
    return res;
  }

  const TensorWrapper& input = inputs[0].get();
  const TensorWrapper& output = outputs[0].get();

  // QNN HTP's QNN_OP_CAST for INT32 -> BOOL_8 miscomputes non-zero inputs
  // (truncating/saturating instead of evaluating x != 0 ? 1 : 0). On HTP, lower
  // to ElementWiseNotEqual(x, 0) so every non-zero input maps to canonical
  // boolean 1 and zero maps to 0.
  if (backend_type == BackendType::kHtpBackend &&
      input.GetDataType() == QNN_DATATYPE_INT_32 &&
      output.GetDataType() == QNN_DATATYPE_BOOL_8) {
    constexpr std::int32_t kZero = 0;
    TensorWrapper& zero_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_INT_32, {}, {1}, sizeof(kZero), &kZero);
    res.emplace_back(CreateElementWiseNotEqualOp(input, zero_tensor, output));
    return res;
  }

  res.emplace_back(CreateCastOp(input, output));
  return res;
}

}  // namespace qnn
