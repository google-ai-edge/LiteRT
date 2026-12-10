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

#include "litert_compiler/export/types.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/ir/tfl_types.h"
#include "tflite/converter/schema/mutable/schema_generated.h"

namespace mlir::litert_compiler::tfl::fb_export {
namespace {

using ::absl_testing::IsOkAndHolds;

class GetTensorTypeTest : public ::testing::Test {
 protected:
  GetTensorTypeTest() { context_.loadDialect<TensorFlowLiteDialect>(); }

  MLIRContext context_;
};

TEST_F(GetTensorTypeTest, MapsTflTypes) {
  EXPECT_THAT(GetTensorType(StringType::get(&context_)),
              IsOkAndHolds(tflite::TensorType_STRING));
  EXPECT_THAT(GetTensorType(Quint8Type::get(&context_)),
              IsOkAndHolds(tflite::TensorType_UINT8));
  EXPECT_THAT(GetTensorType(ResourceType::get(&context_)),
              IsOkAndHolds(tflite::TensorType_RESOURCE));
  EXPECT_THAT(GetTensorType(ResourceType::get(
                  &context_,
                  {RankedTensorType::get({2}, Float32Type::get(&context_))})),
              IsOkAndHolds(tflite::TensorType_RESOURCE));
  EXPECT_THAT(GetTensorType(VariantType::get(&context_)),
              IsOkAndHolds(tflite::TensorType_VARIANT));
}

}  // namespace
}  // namespace mlir::litert_compiler::tfl::fb_export
