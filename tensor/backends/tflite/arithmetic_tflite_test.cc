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

#include "tensor/backends/tflite/arithmetic_tflite.h"

#include <type_traits>
#include <utility>

#include <gtest/gtest.h>
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor {
namespace {

// Intentionally rely on the backend header to expose the generic Clamp.
template <class T, class = void>
struct CanClamp : std::false_type {};

template <class T>
struct CanClamp<T, std::void_t<decltype(Clamp(std::declval<T>(), -2, 2))>>
    : std::true_type {};

TEST(ArithmeticTfLiteTest, ClampPreservesXnnpackTag) {
  Tensor<XnnpackMixinTag> input({.type = Type::kFP32, .shape = {4}});
  static_assert(!CanClamp<TensorHandle>::value);
  static_assert(!CanClamp<decltype(input.SetName("in"))>::value);
  static_assert(!CanClamp<decltype(input.SetShape({4}))>::value);

  auto output = Clamp(input, -2, 2);
  static_assert(std::is_same_v<decltype(output), Tensor<XnnpackMixinTag>>);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto op, GetProducer(output.GetRaw()));
  ASSERT_NE(op, nullptr);
  EXPECT_NE(op->GetExtension<XnnpackOperation>(), nullptr);
  EXPECT_EQ(op->GetExtension<graph::TfLiteOperation>(), nullptr);
}

}  // namespace
}  // namespace litert::tensor
