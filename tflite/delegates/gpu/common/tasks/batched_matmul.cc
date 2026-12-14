/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tflite/delegates/gpu/common/tasks/batched_matmul.h"

#include <string>
#include <vector>

#include "tflite/delegates/gpu/common/precision.h"
#include "tflite/delegates/gpu/common/task/gpu_operation.h"
#include "tflite/delegates/gpu/common/task/tensor_desc.h"
#include "tflite/delegates/gpu/common/util.h"

namespace tflite {
namespace gpu {

BatchedMatMul::BatchedMatMul(const OperationDef& definition,
                             const BHWC& first_shape, const BHWC& second_shape,
                             bool adj_x, bool adj_y)
    : GPUOperation(definition), adj_x_(adj_x), adj_y_(adj_y) {
  work_group_size_ = int3(8, 1, 1);
  code_ = GetBatchedMatMulKernelCode(definition_, second_shape);
}

BatchedMatMul::BatchedMatMul(BatchedMatMul&& kernel)
    : GPUOperation(std::move(kernel)),
      adj_x_(kernel.adj_x_),
      adj_y_(kernel.adj_y_) {}

BatchedMatMul& BatchedMatMul::operator=(BatchedMatMul&& kernel) {
  if (this != &kernel) {
    GPUOperation::operator=(std::move(kernel));
    adj_x_ = kernel.adj_x_;
    adj_y_ = kernel.adj_y_;
  }
  return *this;
}

std::string BatchedMatMul::GetBatchedMatMulKernelCode(
    const OperationDef& op_def, const BHWC& second_shape) {
  AddSrcTensor("src_tensor", op_def.src_tensors[0]);
  AddSrcTensor("second_tensor", op_def.src_tensors[1]);
  AddDstTensor("dst_tensor", op_def.dst_tensors[0]);

  const std::string kComponents[4] = {"x", "y", "z", "w"};
  // Output columns come from the spatial width of the second operand when it
  // is transposed, so the last (partial) vec4 of columns may read out of
  // bounds and needs a guard.
  const bool guard_second_x = adj_y_ && second_shape.w % 4 != 0;

  std::string c;
  // The batch and height coordinates are folded into the third grid
  // dimension; both operands use the same coordinates (no broadcasting).
  c += R"(MAIN_FUNCTION($0) {
  int X = GLOBAL_ID_0;
  int S = GLOBAL_ID_1;
  int BS = GLOBAL_ID_2;
  int B = BS % args.dst_tensor.Batch();
  int Y = BS / args.dst_tensor.Batch();
)";
  if (adj_x_) {
    // X is a block of 4 output rows; the rows are channels of the first
    // operand.
    c += "  if (X >= (args.dst_tensor.Width() + 3) / 4) return;\n";
  } else {
    c += "  if (X >= args.dst_tensor.Width()) return;\n";
  }
  c += R"(  if (S >= args.dst_tensor.Slices()) return;
  if (BS >= args.dst_tensor.Batch() * args.dst_tensor.Height()) return;
)";

  // Loop over the reduction dimension in blocks of 4. With adj_x == 0 the
  // reduction runs over the channels of the first operand; with adj_x == 1
  // over its spatial width.
  const std::string reduction_slices =
      adj_x_ ? "(args.src_tensor.Width() + 3) / 4" : "args.src_tensor.Slices()";

  if (!adj_x_) {
    c += "  ACCUM_FLT4 acc = INIT_ACCUM_FLT4(0.0f);\n";
    c += "  for (int s = 0; s < " + reduction_slices + "; ++s) {\n";
    c += "    FLT4 v = args.src_tensor.Read(X, Y, s, B);\n";
    if (!adj_y_) {
      // out[X, p] += v[d] * second[d, p]; the second operand is read with the
      // reduction over its spatial width, one vec4 per reduction element.
      c += R"(
    FLT4 b0 = args.second_tensor.Read(4 * s + 0, Y, S, B);
    FLT4 b1 = args.second_tensor.Read(4 * s + 1, Y, S, B);
    FLT4 b2 = args.second_tensor.Read(4 * s + 2, Y, S, B);
    FLT4 b3 = args.second_tensor.Read(4 * s + 3, Y, S, B);
    FLT4 partial = v.x * b0 + v.y * b1 + v.z * b2 + v.w * b3;
    acc += TO_ACCUM_TYPE(partial);
)";
    } else {
      // out[X, p] += v[d] * second[p, d]; the components of the output vec4
      // are columns p, read from the spatial width of the second operand.
      for (int j = 0; j < 4; ++j) {
        const std::string& comp = kComponents[j];
        if (guard_second_x) {
          c += "    if (4 * S + " + std::to_string(j) +
               " < args.second_tensor.Width()) {\n";
        }
        c += "    FLT4 b" + std::to_string(j) +
             " = args.second_tensor.Read(4 * S + " + std::to_string(j) +
             ", Y, s, B);\n";
        c += "    FLT4 partial" + std::to_string(j) + " = v * b" +
             std::to_string(j) + ";\n";
        c += "    acc." + comp + " += TO_ACCUM_FLT(partial" +
             std::to_string(j) + ".x + partial" + std::to_string(j) +
             ".y + partial" + std::to_string(j) + ".z + partial" +
             std::to_string(j) + ".w);\n";
        if (guard_second_x) {
          c += "    }\n";
        }
      }
    }
    c += "  }\n";
    // Write through a plain identifier: when an elementwise op is fused onto
    // this node, the linking pass derives a variable name from the first
    // Write argument, so a macro invocation here would produce invalid code.
    // The name must not be "out_value", a placeholder token the linking pass
    // rewrites.
    c += "  FLT4 result = TO_FLT4(acc);\n";
    c += "  args.dst_tensor.Write(result, X, Y, S, B);\n";
  } else {
    // X is a block of 4 output rows (channels of the first operand); every
    // work item accumulates a 4(row) x 4(column) tile of the output.
    for (int r = 0; r < 4; ++r) {
      c += "  ACCUM_FLT4 acc" + std::to_string(r) +
           " = INIT_ACCUM_FLT4(0.0f);\n";
    }
    c += "  for (int s = 0; s < " + reduction_slices + "; ++s) {\n";
    // First operand: reduction over its spatial width, rows over channels.
    for (int i = 0; i < 4; ++i) {
      c += "    FLT4 a" + std::to_string(i) +
           " = args.src_tensor.Read(4 * s + " + std::to_string(i) +
           ", Y, X, B);\n";
    }
    if (!adj_y_) {
      // out[r, p] += first[d, r] * second[d, p].
      for (int i = 0; i < 4; ++i) {
        c += "    FLT4 b" + std::to_string(i) +
             " = args.second_tensor.Read(4 * s + " + std::to_string(i) +
             ", Y, S, B);\n";
      }
      for (int r = 0; r < 4; ++r) {
        const std::string& row_comp = kComponents[r];
        c += "    acc" + std::to_string(r) + " += TO_ACCUM_TYPE(";
        for (int i = 0; i < 4; ++i) {
          c += "a" + std::to_string(i) + "." + row_comp + " * b" +
               std::to_string(i);
          c += (i < 3) ? " + " : ");\n";
        }
      }
    } else {
      // out[r, p] += first[d, r] * second[p, d].
      for (int j = 0; j < 4; ++j) {
        const std::string& col_comp = kComponents[j];
        if (guard_second_x) {
          c += "    if (4 * S + " + std::to_string(j) +
               " < args.second_tensor.Width()) {\n";
        }
        c += "    FLT4 b" + std::to_string(j) +
             " = args.second_tensor.Read(4 * S + " + std::to_string(j) +
             ", Y, s, B);\n";
        for (int r = 0; r < 4; ++r) {
          const std::string& row_comp = kComponents[r];
          c += "    acc" + std::to_string(r) + "." + col_comp +
               " += TO_ACCUM_FLT(";
          for (int i = 0; i < 4; ++i) {
            c += "a" + std::to_string(i) + "." + row_comp + " * b" +
                 std::to_string(j) + "." + kComponents[i];
            c += (i < 3) ? " + " : ");\n";
          }
        }
        if (guard_second_x) {
          c += "    }\n";
        }
      }
    }
    c += "  }\n";
    // The last row block may be partial when the number of rows (channels of
    // the first operand) is not a multiple of 4.
    for (int r = 0; r < 4; ++r) {
      c += "  if (4 * X + " + std::to_string(r) +
           " < args.dst_tensor.Width()) {\n";
      // Plain identifier as the Write value; see the single-accumulator path.
      c += "  FLT4 result = TO_FLT4(acc" + std::to_string(r) + ");\n";
      c += "  args.dst_tensor.Write(result, 4 * X + " + std::to_string(r) +
           ", Y, S, B);\n";
      c += "  }\n";
    }
  }
  c += "}\n";
  return c;
}

int3 BatchedMatMul::GetGridSize() const {
  const int dst_x =
      adj_x_ ? DivideRoundUp(dst_[0]->Width(), 4) : dst_[0]->Width();
  return int3(dst_x, dst_[0]->Slices(), dst_[0]->Batch() * dst_[0]->Height());
}

BatchedMatMul CreateBatchedMatMul(const OperationDef& definition,
                                  const BHWC& first_shape,
                                  const BHWC& second_shape, bool adj_x,
                                  bool adj_y) {
  BatchedMatMul result(definition, first_shape, second_shape, adj_x, adj_y);
  return result;
}

}  // namespace gpu
}  // namespace tflite
