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

#ifndef TENSORFLOW_LITE_DELEGATES_GPU_COMMON_TASKS_BATCHED_MATMUL_H_
#define TENSORFLOW_LITE_DELEGATES_GPU_COMMON_TASKS_BATCHED_MATMUL_H_

#include <stdint.h>

#include <string>
#include <utility>
#include <vector>

#include "tflite/delegates/gpu/common/gpu_info.h"
#include "tflite/delegates/gpu/common/kernel_info.h"
#include "tflite/delegates/gpu/common/precision.h"
#include "tflite/delegates/gpu/common/shape.h"
#include "tflite/delegates/gpu/common/status.h"
#include "tflite/delegates/gpu/common/task/gpu_operation.h"
#include "tflite/delegates/gpu/common/task/tuning_type.h"
#include "tflite/delegates/gpu/common/types.h"
#include "tflite/delegates/gpu/common/util.h"

namespace tflite {
namespace gpu {

// Computes out = matmul(A, B) where the two innermost dimensions of each
// operand form the matrix (transposed when the corresponding adj flag is
// set) and the outer dimensions are batch coordinates that must match
// between the operands. The operands are expected in BHWC layout:
//   adj_x == 0: A[b, y, x, c] is the matrix (x, c)
//   adj_x == 1: A[b, y, x, c] is the matrix (c, x) transposed to (x, c)
//   adj_y == 0: B[b, y, x, c] is the matrix (x, c)
//   adj_y == 1: B[b, y, x, c] is the matrix (c, x) transposed to (x, c)
// so the output[b, y, x, c] matrix is (A rows) x (B columns) with the
// reduction over the inner dimension, which must be a multiple of 4.
class BatchedMatMul : public GPUOperation {
 public:
  BatchedMatMul() = default;
  void GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info,
      std::vector<int3>* work_groups) const override {
    work_groups->push_back(work_group_size_);
  }
  int3 GetGridSize() const override;

  // Move only
  BatchedMatMul(BatchedMatMul&& kernel);
  BatchedMatMul& operator=(BatchedMatMul&& kernel);
  BatchedMatMul(const BatchedMatMul&) = delete;
  BatchedMatMul& operator=(const BatchedMatMul&) = delete;

 private:
  BatchedMatMul(const OperationDef& definition, const BHWC& first_shape,
                const BHWC& second_shape, bool adj_x, bool adj_y);
  friend BatchedMatMul CreateBatchedMatMul(const OperationDef& definition,
                                           const BHWC& first_shape,
                                           const BHWC& second_shape, bool adj_x,
                                           bool adj_y);

  std::string GetBatchedMatMulKernelCode(const OperationDef& op_def,
                                         const BHWC& second_shape);

  bool adj_x_ = false;
  bool adj_y_ = false;
};

BatchedMatMul CreateBatchedMatMul(const OperationDef& definition,
                                  const BHWC& first_shape,
                                  const BHWC& second_shape, bool adj_x,
                                  bool adj_y);

}  // namespace gpu
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_GPU_COMMON_TASKS_BATCHED_MATMUL_H_
