/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#include "tflite/delegates/gpu/common/tasks/gather.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tflite/delegates/gpu/common/data_type.h"
#include "tflite/delegates/gpu/common/gpu_info.h"
#include "tflite/delegates/gpu/common/operations.h"
#include "tflite/delegates/gpu/common/shape.h"
#include "tflite/delegates/gpu/common/task/gpu_operation.h"
#include "tflite/delegates/gpu/common/task/tensor_desc.h"

namespace tflite {
namespace gpu {

namespace {
std::string GetGatherCode(const OperationDef& op_def, GatherAttributes attr) {
  // Source of gathered values: the constant "params" object or the runtime
  // "src_tensor" graph input.
  const std::string src =
      attr.weights_as_attribute ? "args.params" : "args.src_tensor";
  std::string c;
  c += "MAIN_FUNCTION($0) {\n";
  if (op_def.IsBatchSupported()) {
    c += "  int linear_id = GLOBAL_ID_0;\n";
    c += "  int X = linear_id / args.dst_tensor.Batch();\n";
    c += "  int B = linear_id % args.dst_tensor.Batch();\n";
    c += "  args.dst_tensor.SetBatchRef(B);\n";
    if (!attr.weights_as_attribute) {
      c += "  args.src_tensor.SetBatchRef(B);\n";
    }
  } else {
    c += "  int X = GLOBAL_ID_0;\n";
  }
  c += "  int Y = GLOBAL_ID_1;\n";
  c += "  int S = GLOBAL_ID_2;\n";
  c += "  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height() || "
       "S >= args.dst_tensor.Slices()) { \n";
  c += "    return; \n";
  c += "  } \n";
  c += "  int idx;\n";
  c += "  " + src + "::type result;\n";
  switch (attr.axis) {
    case Axis::BATCH:
      if (attr.indices_width > 0) {
        // Embedding lookup: rank-2 indices [batch, width], output
        // [batch, width, C]. The index for (b, x) sits at logical
        // (channel = x, batch = b) of the BHWC(batch, 1, 1, width)
        // indices tensor.
        if (op_def.IsBatchSupported()) {
          c += "  args.indices.ReadPerChannel(idx, 0, 0, X, B);\n";
        } else {
          c += "  args.indices.ReadPerChannel(idx, 0, 0, X, 0);\n";
        }
        c += "  result = " + src + ".Read(0, 0, S, idx);\n";
      } else {
        c += "  idx = args.indices.Read<int>(0, 0, 0, B).x;\n";
        c += "  result = " + src +
             ".Read(X, Y, "
             "S, idx);\n";
      }
      break;
    case Axis::HEIGHT:
      c += "  idx = args.indices.Read<int>(0, 0, 0, Y).x;\n";
      c += "  result = " + src +
           ".Read(X, idx, "
           "S, B);\n";
      break;
    case Axis::WIDTH:
      c += "  idx = args.indices.Read<int>(0, 0, 0, X).x;\n";
      c += "  result = " + src + ".Read(idx, Y, S, B);\n";
      break;
    case Axis::CHANNELS:
      c += "  idx = args.indices.Read<int>(0, 0, 0, S * 4).x;\n";
      c += "  " + src + ".ReadPerChannel(result.x, X, Y, idx, B);\n";
      c += "  idx = args.indices.Read<int>(0, 0, 0, S * 4 + 1).x;\n";
      c += "  " + src + ".ReadPerChannel(result.y, X, Y, idx, B);\n";
      c += "  idx = args.indices.Read<int>(0, 0, 0, S * 4 + 2).x;\n";
      c += "  " + src + ".ReadPerChannel(result.z, X, Y, idx, B);\n";
      c += "  idx = args.indices.Read<int>(0, 0, 0, S * 4 + 3).x;\n";
      c += "  " + src + ".ReadPerChannel(result.w, X, Y, idx, B);\n";
      break;
    default:
      c += "  return;\n";
  }
  c += "  args.dst_tensor.Write(result, X, Y, S);\n";
  c += "}\n";
  return c;
}
}  // namespace

GPUOperation CreateGather(const GpuInfo& gpu_info, const OperationDef& op_def,
                          const GatherAttributes& attr) {
  GPUOperation op(op_def);
  op.AddDstTensor("dst_tensor", op_def.dst_tensors[0]);
  if (attr.weights_as_attribute) {
    // Embedding table [v, c], uploaded as a BHWC(v, 1, 1, c) constant
    // buffer. Use the op definition's data type: a FLOAT32 descriptor in
    // an fp16 op produces illegal implicit vector conversions in the
    // generated kernel. UploadData converts the data as needed.
    Tensor<BHWC, DataType::FLOAT32> params_data;
    params_data.shape = BHWC(attr.weights.shape.h, 1, 1, attr.weights.shape.w);
    params_data.data = attr.weights.data;
    TensorDescriptor params = CreateBhwcTensorDescriptor(
        op_def.dst_tensors[0].GetDataType(), TensorStorageType::BUFFER,
        params_data.shape);
    params.UploadData(params_data);
    op.args_.AddObject("params",
                       std::make_unique<TensorDescriptor>(std::move(params)));
  } else {
    op.AddSrcTensor("src_tensor", op_def.src_tensors[0]);
  }
  const bool runtime_indices =
      attr.weights_as_attribute || op_def.src_tensors.size() == 2;
  if (runtime_indices) {
    // Runtime indices are the last (or only) source graph tensor.
    op.AddSrcTensor("indices", op_def.src_tensors.back());
  } else {  // Constant indices
    BHWC shape = BHWC(attr.indices.shape.v, 1, 1, 1);
    TensorStorageType storage_type = GetStorageTypeForLinearTensor(
        gpu_info, DataType::INT32, attr.indices.shape);
    TensorDescriptor indices =
        CreateBhwcTensorDescriptor(DataType::INT32, storage_type, shape);
    indices.UploadData(attr.indices);
    op.args_.AddObject("indices",
                       std::make_unique<TensorDescriptor>(std::move(indices)));
  }
  op.code_ = GetGatherCode(op_def, attr);
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  return op;
}

}  // namespace gpu
}  // namespace tflite
