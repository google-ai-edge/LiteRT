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

#include "ml_drift_delegate/delegate/quantization_util.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "tflite/core/c/common.h"

namespace ml_drift::delegate {
namespace {

using ::absl_testing::IsOk;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;

struct TfLiteIntArrayDeleter {
  void operator()(TfLiteIntArray* a) { TfLiteIntArrayFree(a); }
};

std::unique_ptr<TfLiteIntArray, TfLiteIntArrayDeleter> BuildDims(
    const std::vector<int>& dims) {
  std::unique_ptr<TfLiteIntArray, TfLiteIntArrayDeleter> array(
      TfLiteIntArrayCreate(dims.size()));
  absl::c_copy(dims, static_cast<int*>(array->data));
  return array;
}

TfLiteTensor MakeFloatTensor(float* data, TfLiteIntArray* dims, int elements) {
  TfLiteTensor tensor{};
  tensor.type = kTfLiteFloat32;
  tensor.data.f = data;
  tensor.dims = dims;
  tensor.bytes = elements * sizeof(float);
  tensor.allocation_type = kTfLiteMemNone;
  return tensor;
}

TfLiteTensor MakeInt8Tensor(int8_t* data, TfLiteIntArray* dims, int elements,
                            float scale, int32_t zero_point) {
  TfLiteTensor tensor{};
  tensor.type = kTfLiteInt8;
  tensor.data.int8 = data;
  tensor.dims = dims;
  tensor.params = {scale, zero_point};
  tensor.bytes = elements * sizeof(int8_t);
  tensor.allocation_type = kTfLiteMemNone;
  return tensor;
}

TfLiteTensor MakeUInt8Tensor(uint8_t* data, TfLiteIntArray* dims, int elements,
                             float scale, int32_t zero_point) {
  TfLiteTensor tensor{};
  tensor.type = kTfLiteUInt8;
  tensor.data.uint8 = data;
  tensor.dims = dims;
  tensor.params = {scale, zero_point};
  tensor.bytes = elements * sizeof(uint8_t);
  tensor.allocation_type = kTfLiteMemNone;
  return tensor;
}

TEST(QuantizationUtilTest, DequantizeInputsInt8) {
  auto dims = BuildDims({1, 4});
  std::vector<int8_t> quant_data = {-2, -1, 0, 2};
  std::vector<float> float_data(4, 0.0f);
  std::vector<TfLiteTensor> tensors = {
      MakeInt8Tensor(quant_data.data(), dims.get(), 4, /*scale=*/0.5f,
                     /*zero_point=*/0),
      MakeFloatTensor(float_data.data(), dims.get(), 4),
  };
  TfLiteContext context{};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  absl::flat_hash_map<int, int> quant_conversion_map = {{1, 0}, {0, 1}};
  ASSERT_THAT(
      DequantizeInputs(&context, /*input_indices=*/{1}, quant_conversion_map),
      IsOk());
  EXPECT_THAT(float_data,
              Pointwise(FloatNear(1e-5f), {-1.0f, -0.5f, 0.0f, 1.0f}));
}

TEST(QuantizationUtilTest, QuantizeOutputsInt8AndUInt8) {
  auto dims = BuildDims({1, 4});
  std::vector<int8_t> int8_out(4, 0);
  std::vector<uint8_t> uint8_out(4, 0);
  std::vector<float> float_in = {-1.0f, -0.5f, 0.0f, 1.0f};
  std::vector<TfLiteTensor> tensors = {
      MakeInt8Tensor(int8_out.data(), dims.get(), 4, /*scale=*/0.5f,
                     /*zero_point=*/0),
      MakeFloatTensor(float_in.data(), dims.get(), 4),
      MakeUInt8Tensor(uint8_out.data(), dims.get(), 4, /*scale=*/0.5f,
                      /*zero_point=*/128),
      MakeFloatTensor(float_in.data(), dims.get(), 4),
  };
  TfLiteContext context{};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  absl::flat_hash_map<int, int> quant_conversion_map = {
      {1, 0}, {0, 1}, {3, 2}, {2, 3}};
  ASSERT_THAT(QuantizeOutputs(&context, /*output_indices=*/{1, 3},
                              quant_conversion_map),
              IsOk());
  EXPECT_THAT(int8_out, ElementsAre(-2, -1, 0, 2));
  EXPECT_THAT(uint8_out, ElementsAre(126, 127, 128, 130));
}

TEST(QuantizationUtilTest, QuantizeOutputsSkipsNullBuffers) {
  auto dims = BuildDims({1, 4});
  std::vector<float> float_in = {0.5f, 1.0f, -0.5f, 0.0f};
  std::vector<int8_t> int8_out(4, 42);
  std::vector<TfLiteTensor> tensors = {
      // Original quantized tensor has nullptr buffer (e.g. unallocated dead
      // tensor).
      MakeInt8Tensor(/*data=*/nullptr, dims.get(), 4, /*scale=*/0.5f,
                     /*zero_point=*/0),
      MakeFloatTensor(float_in.data(), dims.get(), 4),
      // Dequantized float tensor has nullptr buffer.
      MakeInt8Tensor(int8_out.data(), dims.get(), 4, /*scale=*/0.5f,
                     /*zero_point=*/0),
      MakeFloatTensor(/*data=*/nullptr, dims.get(), 4),
  };
  TfLiteContext context{};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  absl::flat_hash_map<int, int> quant_conversion_map = {
      {1, 0}, {0, 1}, {3, 2}, {2, 3}};
  EXPECT_THAT(QuantizeOutputs(&context, /*output_indices=*/{1, 3},
                              quant_conversion_map),
              IsOk());
  // int8_out must remain untouched when source float buffer is null.
  EXPECT_THAT(int8_out, ElementsAre(42, 42, 42, 42));
}

TEST(QuantizationUtilTest, DequantizeInputsSkipsNullBuffers) {
  auto dims = BuildDims({1, 4});
  std::vector<int8_t> int8_in = {-2, -1, 0, 2};
  std::vector<float> float_out(4, 7.0f);
  std::vector<TfLiteTensor> tensors = {
      // Original quantized input has nullptr buffer.
      MakeInt8Tensor(/*data=*/nullptr, dims.get(), 4, /*scale=*/0.5f,
                     /*zero_point=*/0),
      MakeFloatTensor(float_out.data(), dims.get(), 4),
      // Dequantized float destination has nullptr buffer.
      MakeInt8Tensor(int8_in.data(), dims.get(), 4, /*scale=*/0.5f,
                     /*zero_point=*/0),
      MakeFloatTensor(/*data=*/nullptr, dims.get(), 4),
  };
  TfLiteContext context{};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  absl::flat_hash_map<int, int> quant_conversion_map = {
      {1, 0}, {0, 1}, {3, 2}, {2, 3}};
  EXPECT_THAT(DequantizeInputs(&context, /*input_indices=*/{1, 3},
                               quant_conversion_map),
              IsOk());
  EXPECT_THAT(float_out, ElementsAre(7.0f, 7.0f, 7.0f, 7.0f));
}

}  // namespace
}  // namespace ml_drift::delegate
