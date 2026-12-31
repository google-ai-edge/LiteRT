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

#include "tflite/delegates/gpu/common/tasks/batched_matmul_test_util.h"

#include <cmath>
#include <memory>
#include <vector>

#include "tflite/delegates/gpu/common/precision.h"
#include "tflite/delegates/gpu/common/shape.h"
#include "tflite/delegates/gpu/common/status.h"
#include "tflite/delegates/gpu/common/task/gpu_operation.h"
#include "tflite/delegates/gpu/common/tasks/batched_matmul.h"
#include "tflite/delegates/gpu/common/tensor.h"

namespace tflite {
namespace gpu {
namespace {

// Reference batched matmul on BHWC tensors: the two innermost dimensions of
// each operand form the matrix, transposed according to the adj flags.
std::vector<float> ReferenceBatchedMatMul(const TensorFloat32& first,
                                          const TensorFloat32& second,
                                          bool adj_x, bool adj_y,
                                          const BHWC& dst_shape) {
  const int reduction = adj_x ? first.shape.w : first.shape.c;
  std::vector<float> expected(
      dst_shape.DimensionsProduct());  // (b, y, x, c) layout
  for (int b = 0; b < dst_shape.b; ++b) {
    for (int y = 0; y < dst_shape.h; ++y) {
      for (int x = 0; x < dst_shape.w; ++x) {
        for (int c = 0; c < dst_shape.c; ++c) {
          float acc = 0.0f;
          for (int d = 0; d < reduction; ++d) {
            const float a =
                adj_x
                    ? first.data[((b * first.shape.h + y) * first.shape.w + d) *
                                     first.shape.c +
                                 x]
                    : first.data[((b * first.shape.h + y) * first.shape.w + x) *
                                     first.shape.c +
                                 d];
            const float s =
                adj_y ? second.data[((b * second.shape.h + y) * second.shape.w +
                                     c) *
                                        second.shape.c +
                                    d]
                      : second.data[((b * second.shape.h + y) * second.shape.w +
                                     d) *
                                        second.shape.c +
                                    c];
            acc += a * s;
          }
          expected[((b * dst_shape.h + y) * dst_shape.w + x) * dst_shape.c +
                   c] = acc;
        }
      }
    }
  }
  return expected;
}

void FillWithDeterministicValues(TensorFloat32* tensor) {
  for (int i = 0; i < tensor->data.size(); ++i) {
    tensor->data[i] = std::sin(static_cast<float>(i) * 0.35f);
  }
}

absl::Status RunBatchedMatMulTest(TestExecutionEnvironment* env,
                                  TensorFloat32 first, TensorFloat32 second,
                                  bool adj_x, bool adj_y,
                                  const BHWC& dst_shape) {
  const std::vector<float> expected =
      ReferenceBatchedMatMul(first, second, adj_x, adj_y, dst_shape);
  for (auto precision : env->GetSupportedPrecisions()) {
    auto data_type = DeduceDataTypeFromPrecision(precision);
    for (auto storage : env->GetSupportedStorages(data_type)) {
      const float eps = precision == CalculationsPrecision::F32 ? 1e-5f : 2e-2f;
      OperationDef op_def;
      op_def.precision = precision;
      op_def.src_tensors = {
          {data_type, storage, Layout::BHWC},
          {data_type, storage, Layout::BHWC},
      };
      op_def.dst_tensors = {{data_type, storage, Layout::BHWC}};
      BatchedMatMul operation =
          CreateBatchedMatMul(op_def, first.shape, second.shape, adj_x, adj_y);
      TensorFloat32 dst_tensor;
      RETURN_IF_ERROR(env->ExecuteGPUOperation(
          {first, second},
          std::make_unique<BatchedMatMul>(std::move(operation)), dst_shape,
          &dst_tensor));
      RETURN_IF_ERROR(PointWiseNear(expected, dst_tensor.data, eps));
    }
  }
  return absl::OkStatus();
}

}  // namespace

// out[b, y, x, c] = sum_d first[b, y, x, d] * second[b, y, c, d]
// The 3-column output exercises the partial vec4 guard on the reads of the
// transposed second operand.
absl::Status BatchedMatMulTransposedSecondTest(TestExecutionEnvironment* env) {
  TensorFloat32 first;
  first.shape = BHWC(1, 1, 2, 4);
  first.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  TensorFloat32 second;
  second.shape = BHWC(1, 1, 3, 4);
  second.data = {1.0f, 2.0f,  3.0f,  4.0f,  //
                 5.0f, 6.0f,  7.0f,  8.0f,  //
                 9.0f, 10.0f, 11.0f, 12.0f};
  return RunBatchedMatMulTest(env, first, second, /*adj_x=*/false,
                              /*adj_y=*/true, BHWC(1, 1, 2, 3));
}

// Batched rank-4 operands with several batch and height coordinates.
absl::Status BatchedMatMulBatchedTest(TestExecutionEnvironment* env) {
  TensorFloat32 first;
  first.shape = BHWC(2, 3, 4, 8);
  first.data.resize(first.shape.DimensionsProduct());
  FillWithDeterministicValues(&first);
  TensorFloat32 second;
  second.shape = BHWC(2, 3, 8, 6);
  second.data.resize(second.shape.DimensionsProduct());
  FillWithDeterministicValues(&second);
  return RunBatchedMatMulTest(env, first, second, /*adj_x=*/false,
                              /*adj_y=*/false, BHWC(2, 3, 4, 6));
}

// out[b, y, x, c] = sum_d first[b, y, d, x] * second[b, y, d, c]
// The 3-row output exercises the partial row block of the transposed first
// operand.
absl::Status BatchedMatMulTransposedFirstTest(TestExecutionEnvironment* env) {
  TensorFloat32 first;
  first.shape = BHWC(1, 2, 8, 3);
  first.data.resize(first.shape.DimensionsProduct());
  FillWithDeterministicValues(&first);
  TensorFloat32 second;
  second.shape = BHWC(1, 2, 8, 5);
  second.data.resize(second.shape.DimensionsProduct());
  FillWithDeterministicValues(&second);
  return RunBatchedMatMulTest(env, first, second, /*adj_x=*/true,
                              /*adj_y=*/false, BHWC(1, 2, 3, 5));
}

absl::Status BatchedMatMulTransposedBothTest(TestExecutionEnvironment* env) {
  TensorFloat32 first;
  first.shape = BHWC(1, 1, 8, 4);
  first.data.resize(first.shape.DimensionsProduct());
  FillWithDeterministicValues(&first);
  TensorFloat32 second;
  second.shape = BHWC(1, 1, 6, 8);
  second.data.resize(second.shape.DimensionsProduct());
  FillWithDeterministicValues(&second);
  return RunBatchedMatMulTest(env, first, second, /*adj_x=*/true,
                              /*adj_y=*/true, BHWC(1, 1, 4, 6));
}

}  // namespace gpu
}  // namespace tflite
