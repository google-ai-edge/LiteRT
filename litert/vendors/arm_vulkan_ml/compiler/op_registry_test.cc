// Copyright 2026 The LiteRT Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/vendors/arm_vulkan_ml/compiler/op_registry.h"

#include <optional>
#include <set>
#include <utility>

#include <gtest/gtest.h>
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"

namespace litert::arm_vulkan_ml {
namespace {

TEST(OpRegistry, UniqueSortedCodesAndTypePairs) {
  const auto& registrations = GetOperationRegistrations();
  EXPECT_EQ(registrations.size(), 109);
  int previous = -1;
  for (const auto& registration : registrations) {
    EXPECT_GT(registration.code, previous);
    previous = registration.code;
    EXPECT_GE(registration.data_input, 0);
    EXPECT_FALSE(registration.variants.empty());
    EXPECT_EQ(FindOperationRegistration(registration.code), &registration);
    std::set<std::pair<LiteRtElementType, LiteRtElementType>> types;
    for (const auto& variant : registration.variants) {
      EXPECT_TRUE(
          types.emplace(variant.input_type, variant.output_type).second);
      EXPECT_NE(variant.constraints[0], '\0');
      EXPECT_EQ(FindOperationVariant(registration, variant.input_type,
                                     variant.output_type),
                &variant);
    }
  }
}

TEST(OpRegistry, RoutingDependsOnTypesAndUsesTheCorrectDataInput) {
  auto route = [](LiteRtOpCode code,
                  LiteRtElementType type) -> std::optional<LoweringRoute> {
    const OperationRegistration* registration = FindOperationRegistration(code);
    EXPECT_NE(registration, nullptr);
    if (registration == nullptr) return std::nullopt;
    const OperationVariant* variant =
        FindOperationVariant(*registration, type, type);
    EXPECT_NE(variant, nullptr);
    if (variant == nullptr) return std::nullopt;
    return variant->route;
  };
  EXPECT_EQ(route(kLiteRtOpCodeTflSum, kLiteRtElementTypeInt8),
            LoweringRoute::kGeneral);
  EXPECT_EQ(route(kLiteRtOpCodeTflSum, kLiteRtElementTypeFloat32),
            LoweringRoute::kExtended);
  EXPECT_EQ(route(kLiteRtOpCodeTflSub, kLiteRtElementTypeFloat32),
            LoweringRoute::kPortable);
  EXPECT_EQ(route(kLiteRtOpCodeTflAdd, kLiteRtElementTypeFloat32),
            LoweringRoute::kGeneral);
  EXPECT_EQ(FindOperationRegistration(kLiteRtOpCodeTflSplit)->data_input, 1);
  EXPECT_EQ(FindOperationRegistration(kLiteRtOpCodeTflScatterNd)->data_input,
            1);
  EXPECT_EQ(
      FindOperationRegistration(kLiteRtOpCodeTflTransposeConv)->data_input, 2);
}

TEST(OpRegistry, RejectsUnregisteredTypesAndControlFlow) {
  EXPECT_EQ(FindOperationRegistration(kLiteRtOpCodeTflWhile), nullptr);
  const auto* softmax = FindOperationRegistration(kLiteRtOpCodeTflSoftmax);
  ASSERT_NE(softmax, nullptr);
  EXPECT_NE(FindOperationVariant(*softmax, kLiteRtElementTypeInt16,
                                 kLiteRtElementTypeInt16),
            nullptr);
  EXPECT_EQ(FindOperationVariant(*softmax, kLiteRtElementTypeInt8,
                                 kLiteRtElementTypeInt16),
            nullptr);
  EXPECT_EQ(FindOperationVariant(*softmax, kLiteRtElementTypeInt32,
                                 kLiteRtElementTypeInt32),
            nullptr);
  const auto* mean = FindOperationRegistration(kLiteRtOpCodeTflMean);
  ASSERT_NE(mean, nullptr);
  EXPECT_NE(FindOperationVariant(*mean, kLiteRtElementTypeInt8,
                                 kLiteRtElementTypeInt8),
            nullptr);
  EXPECT_NE(FindOperationVariant(*mean, kLiteRtElementTypeInt16,
                                 kLiteRtElementTypeInt16),
            nullptr);
  const auto* quantize = FindOperationRegistration(kLiteRtOpCodeTflQuantize);
  ASSERT_NE(quantize, nullptr);
  EXPECT_NE(FindOperationVariant(*quantize, kLiteRtElementTypeFloat32,
                                 kLiteRtElementTypeInt8),
            nullptr);
  EXPECT_NE(FindOperationVariant(*quantize, kLiteRtElementTypeInt16,
                                 kLiteRtElementTypeInt16),
            nullptr);
  EXPECT_NE(FindOperationVariant(*quantize, kLiteRtElementTypeInt16,
                                 kLiteRtElementTypeInt8),
            nullptr);
  EXPECT_NE(FindOperationVariant(*quantize, kLiteRtElementTypeInt8,
                                 kLiteRtElementTypeInt16),
            nullptr);
  EXPECT_EQ(FindOperationVariant(*quantize, kLiteRtElementTypeInt8,
                                 kLiteRtElementTypeFloat32),
            nullptr);
}

TEST(OpRegistry, Int16CoreAndCompanionVariantsUseExpectedRoutes) {
  auto expect_route = [](LiteRtOpCode code, LoweringRoute expected) {
    const auto* registration = FindOperationRegistration(code);
    ASSERT_NE(registration, nullptr) << code;
    const auto* variant = FindOperationVariant(
        *registration, kLiteRtElementTypeInt16, kLiteRtElementTypeInt16);
    ASSERT_NE(variant, nullptr) << code;
    EXPECT_EQ(variant->route, expected) << code;
  };
  for (LiteRtOpCode code : {kLiteRtOpCodeTflAdd,
                            kLiteRtOpCodeTflSub,
                            kLiteRtOpCodeTflMul,
                            kLiteRtOpCodeTflConv2d,
                            kLiteRtOpCodeTflDepthwiseConv2d,
                            kLiteRtOpCodeTflSoftmax,
                            kLiteRtOpCodeTflLogistic,
                            kLiteRtOpCodeTflTanh,
                            kLiteRtOpCodeTflRelu,
                            kLiteRtOpCodeTflRelu6,
                            kLiteRtOpCodeTflQuantize,
                            kLiteRtOpCodeTflReshape,
                            kLiteRtOpCodeTflTranspose,
                            kLiteRtOpCodeTflSlice,
                            kLiteRtOpCodeTflConcatenation,
                            kLiteRtOpCodeTflPad,
                            kLiteRtOpCodeTflPadv2,
                            kLiteRtOpCodeTflMaxPool2d,
                            kLiteRtOpCodeTflAveragePool2d,
                            kLiteRtOpCodeTflSum}) {
    expect_route(code, LoweringRoute::kGeneral);
  }
  for (LiteRtOpCode code :
       {kLiteRtOpCodeTflBatchMatmul, kLiteRtOpCodeTflGelu, kLiteRtOpCodeTflMean,
        kLiteRtOpCodeTflPrelu, kLiteRtOpCodeTflSelect,
        kLiteRtOpCodeTflSelectV2}) {
    expect_route(code, LoweringRoute::kDecomposed);
  }
  for (LiteRtOpCode code :
       {kLiteRtOpCodeTflStridedSlice, kLiteRtOpCodeTflSqueeze,
        kLiteRtOpCodeTflExpandDims, kLiteRtOpCodeTflPack,
        kLiteRtOpCodeTflUnpack, kLiteRtOpCodeTflSplit, kLiteRtOpCodeTflSplitV,
        kLiteRtOpCodeTflTile, kLiteRtOpCodeTflReverseV2,
        kLiteRtOpCodeTflMaximum, kLiteRtOpCodeTflMinimum}) {
    expect_route(code, LoweringRoute::kPortable);
  }
}

TEST(OpRegistry, FormatsLoweringRouteAndElementTypeNames) {
  EXPECT_STREQ(LoweringRouteName(LoweringRoute::kGeneral), "general");
  EXPECT_STREQ(LoweringRouteName(LoweringRoute::kPortable), "portable");
  EXPECT_STREQ(LoweringRouteName(LoweringRoute::kTyped), "typed");
  EXPECT_STREQ(LoweringRouteName(LoweringRoute::kExtended), "extended");
  EXPECT_STREQ(LoweringRouteName(LoweringRoute::kDecomposed), "decomposed");
  EXPECT_STREQ(LoweringRouteName(static_cast<LoweringRoute>(99)), "invalid");

  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeInt8), "INT8");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeInt16), "INT16");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeInt64), "INT64");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeFloat32), "FLOAT32");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeInt32), "INT32");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeUInt32), "UINT32");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeBool), "BOOL");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeComplex64),
               "COMPLEX64");
  EXPECT_STREQ(RegisteredElementTypeName(kLiteRtElementTypeNone),
               "UNREGISTERED");
}

}  // namespace
}  // namespace litert::arm_vulkan_ml
