// Copyright 2025 Google LLC.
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

#include <array>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <tuple>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/support/stub_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/core/subgraph.h"
#include "tflite/interpreter.h"

// These tests indirectly verify IsNodeSupported through GetOpsToReplace,
// which in turn uses GetSupportedNodes to leverage existing matchers.
//
// Note that the functionality of tflite::delegates::GraphPartitionHelper is
// intentionally NOT tested, as that's an implementation detail and that should
// be covered by its own unit tests.

namespace litert::ml_drift::ir {

extern std::vector<int> GetSupportedNodes(TfLiteContext*,
                                          const IrModelBuilderOptions&);

namespace {

using ::testing::Combine;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::NotNull;
using ::testing::Optional;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::ValuesIn;

constexpr IrModelBuilderOptions kDefaultOptions = {};
constexpr TfLiteType kDefaultDtype = kTfLiteFloat32;
constexpr std::array<int, 4> kDefaultInputDims = {4, 1, 1, 4};
constexpr std::array<int, 4> kDefaultWeightsDims = {4, 1, 1, 4};
constexpr std::array<int, 4> kDefaultOutputDims = {4, 1, 1, 4};

struct VersionTestCase {
  int version = 0;
};

// Test suite for embedding lookup ops x supported version.
using SupportedVersionTest = TestWithParam<VersionTestCase>;

TEST_P(SupportedVersionTest, Supports) {
  StubContextBuilder context_builder;
  const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int weights =
      context_builder.AddTensor(kDefaultDtype, kDefaultWeightsDims);
  const int dst = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, GetParam().version,
                        /*params=*/nullptr,
                        /*inputs=*/{src, weights}, /*outputs=*/{dst});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

// clang-format off
INSTANTIATE_TEST_SUITE_P(
    embLookupOps, SupportedVersionTest,
    ValuesIn<VersionTestCase>({
        {1},  // min
        {2},
        {3},
        {4},
        {5},
        {6},  // max
    }),
    [](const TestParamInfo<SupportedVersionTest::ParamType>& info) {
      return absl::StrCat("V_", info.param.version);
    });
// clang-format on

// Test suite for embedding lookup ops x unsupported version.
using UnsupportedVersionTest = TestWithParam<VersionTestCase>;

TEST_P(UnsupportedVersionTest, Rejects) {
  StubContextBuilder context_builder;
  const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int weights =
      context_builder.AddTensor(kDefaultDtype, kDefaultWeightsDims);
  const int dst = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, GetParam().version,
                        /*params=*/nullptr,
                        /*inputs=*/{src, weights}, /*outputs=*/{dst});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

// clang-format off
INSTANTIATE_TEST_SUITE_P(
    embLookupOps, UnsupportedVersionTest,
    ValuesIn<VersionTestCase>({
        {0},  // min-1
        {7},  // max+1
    }),
    [](const TestParamInfo<UnsupportedVersionTest::ParamType>& info) {
      return absl::StrCat("V_", info.param.version);
    });

// Test suite for embedding lookup ops for different number of I/O tensors.
class NumInputOutputTest : public testing::Test {};
TEST_F(NumInputOutputTest, Supports2Input1Output) {  // without bias
  StubContextBuilder context_builder;
  const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int weights =
      context_builder.AddTensor(kDefaultDtype, kDefaultWeightsDims);
  const int dst = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{src, weights}, /*outputs=*/{dst});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(NumInputOutputTest, Rejects3Input1Output) {
  StubContextBuilder context_builder;
  const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int weights =
      context_builder.AddTensor(kDefaultDtype, kDefaultWeightsDims);
  const int extra = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int dst = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{src, weights, extra}, /*outputs=*/{dst});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(NumInputOutputTest, Rejects1Inputs1Output) {
  StubContextBuilder context_builder;
  const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int dst = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{src}, /*outputs=*/{dst});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(NumInputOutputTest, Rejects0Outputs) {
  StubContextBuilder context_builder;
  const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int weights =
      context_builder.AddTensor(kDefaultDtype, kDefaultWeightsDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{src, weights}, /*outputs=*/{});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(NumInputOutputTest, Rejects2Outputs) {
  StubContextBuilder context_builder;
    const int src = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int weights =
      context_builder.AddTensor(kDefaultDtype, kDefaultWeightsDims);
  const int dst = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const int extra =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{src, weights}, /*outputs=*/{dst, extra});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

// Test suite for embedding lookup ops x supported subject dtypes.
using SupportedDtypeTest = TestWithParam<
    std::tuple</*input_dtype=*/TfLiteType,
               /*weights_dtype=*/TfLiteType,
               /*output_dtype=*/TfLiteType>>;

TEST_P(SupportedDtypeTest, SupportsSupportedDtypes) {
  const auto [src_dtype, weights_dtype, output_dtype] = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(src_dtype, kDefaultInputDims);
  int b;
  if (weights_dtype == kTfLiteInt4 || weights_dtype == kTfLiteInt8) {
    b = context_builder.AddQuantizedTensor(weights_dtype, kDefaultWeightsDims);
  } else {
    b = context_builder.AddTensor(weights_dtype, kDefaultWeightsDims);
  }
  const int c = context_builder.AddTensor(output_dtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_P(SupportedDtypeTest, RejectsUnsupportedInput) {
  const auto [unused, weights_dtype, output_dtype] = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteNoType, kDefaultInputDims);
  int b;
  if (weights_dtype == kTfLiteInt4 || weights_dtype == kTfLiteInt8) {
    b = context_builder.AddQuantizedTensor(weights_dtype, kDefaultWeightsDims);
  } else {
    b = context_builder.AddTensor(weights_dtype, kDefaultWeightsDims);
  }
  const int c = context_builder.AddTensor(output_dtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(SupportedDtypeTest, RejectsUnsupportedWeights) {
  const auto [src_dtype, unused, output_dtype] = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(src_dtype, kDefaultInputDims);
  const int b = context_builder.AddTensor(kTfLiteNoType, kDefaultWeightsDims);
  const int c = context_builder.AddTensor(output_dtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(SupportedDtypeTest, RejectsUnsupportedOutput) {
  const auto [src_dtype, weights_dtype, unused] = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(src_dtype, kDefaultInputDims);
  int b;
  if (weights_dtype == kTfLiteInt4 || weights_dtype == kTfLiteInt8) {
    b = context_builder.AddQuantizedTensor(weights_dtype, kDefaultWeightsDims);
  } else {
    b = context_builder.AddTensor(weights_dtype, kDefaultWeightsDims);
  }
  const int c = context_builder.AddTensor(kTfLiteNoType, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    EmbeddingLookupOps, SupportedDtypeTest,
    Combine(  // input_dtype
            ValuesIn<TfLiteType>({
                // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteFloat16,
                kTfLiteFloat32,
                kTfLiteInt32,
                // go/keep-sorted end
            // clang-format on
        }),
        // weights_dtype
        ValuesIn<TfLiteType>({
            // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteFloat32,
                kTfLiteInt4,
                kTfLiteInt8,
                // go/keep-sorted end
            // clang-format on
        }),
        // output_dtype
        ValuesIn<TfLiteType>({
            // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteFloat16,
                kTfLiteFloat32,
                // go/keep-sorted end
            // clang-format on
        })),
    [](const TestParamInfo<SupportedDtypeTest::ParamType>& info) {
      return absl::StrCat(TfLiteTypeGetName(std::get<0>(info.param)), "_",
                          TfLiteTypeGetName(std::get<1>(info.param)), "_",
                          TfLiteTypeGetName(std::get<2>(info.param)));
    });

// Test suite for embedding lookup ops with different dims.
class DimsTest : public testing::Test {};
TEST_F(DimsTest, Supports4dInput) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(DimsTest, Rejects5dInput) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 1, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(DimsTest, Rejects0dInput) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(DimsTest, RejectsQuantizedBad4DWeights) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  // Only support quantized 4D weights with 1 in the second and third
  // dimensions.
  const int b = context_builder.AddQuantizedTensor(kTfLiteInt8, {4, 1, 2, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(DimsTest, SupportsQuantizedGood4DWeights) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddQuantizedTensor(kTfLiteInt8, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(DimsTest, SupportsQuantized2DWeights) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddQuantizedTensor(kTfLiteInt8, {4, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(DimsTest, SupportsBlockwiseQuantized2DWeights) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddQuantizedTensor(kTfLiteInt4, {4, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  context->tensors[b].quantization.type = kTfLiteBlockwiseQuantization;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

struct BlockwiseV2EmbeddingLookupSpec {
  TfLiteType weights_type = kTfLiteInt2;
  std::vector<int> weights_dims;
  std::vector<int> scale_dims;
  std::vector<int> block_shape_dims;
  std::vector<int> output_dims;
  size_t buffer_identifier = kTfLiteNoBufferIdentifier;
  size_t external_buffer_id = kTfLiteNoBufferIdentifier;
  bool include_zero_point = true;
  bool is_constant = true;
  int scale_tensor_id_override = -1;
};

std::optional<std::vector<int>> GetSupportedNodesForBlockwiseV2EmbeddingLookup(
    const BlockwiseV2EmbeddingLookupSpec& spec) {
  int scale_elements = 1;
  for (int d : spec.scale_dims) scale_elements *= d;
  int weight_elements = 1;
  for (int d : spec.weights_dims) weight_elements *= d;
  const int weight_bytes =
      spec.weights_type == kTfLiteInt2
          ? (weight_elements + 3) / 4
          : (spec.weights_type == kTfLiteInt4 ? (weight_elements + 1) / 2
                                              : weight_elements);
  // Backing buffers must outlive `interpreter`.
  std::vector<float> scales(scale_elements, 0.5f);
  std::vector<float> zps(scale_elements, -0.5f);
  std::vector<char> weights_data(weight_bytes, 0);

  ::tflite::Interpreter interpreter;
  const int num_tensors = spec.include_zero_point ? 5 : 4;
  const int output_idx = num_tensors - 1;
  if (interpreter.AddTensors(num_tensors) != kTfLiteOk ||
      interpreter.SetInputs({0}) != kTfLiteOk ||
      interpreter.SetOutputs({output_idx}) != kTfLiteOk) {
    return std::nullopt;
  }

  TfLiteRegistration reg_op{};
  reg_op.builtin_code = kTfLiteBuiltinEmbeddingLookup;
  reg_op.version = 6;
  if (interpreter.AddNodeWithParameters(
          /*inputs=*/{0, 1}, /*outputs=*/{output_idx},
          /*init_data=*/nullptr, /*init_data_size=*/0,
          /*builtin_data=*/nullptr, /*registration=*/&reg_op) != kTfLiteOk) {
    return std::nullopt;
  }

  TfLiteQuantization no_quantization{};
  no_quantization.type = kTfLiteNoQuantization;
  if (interpreter.SetTensorParametersReadWrite(
          0, kTfLiteInt32, "indices", {1, 1}, no_quantization, false) !=
          kTfLiteOk ||
      interpreter.primary_subgraph().SetTensorParametersReadOnly(
          2, kTfLiteFloat32, "scale", spec.scale_dims, no_quantization,
          reinterpret_cast<const char*>(scales.data()),
          scales.size() * sizeof(float)) != kTfLiteOk) {
    return std::nullopt;
  }

  if (spec.include_zero_point &&
      interpreter.primary_subgraph().SetTensorParametersReadOnly(
          3, kTfLiteFloat32, "zero_point", spec.scale_dims, no_quantization,
          reinterpret_cast<const char*>(zps.data()),
          zps.size() * sizeof(float)) != kTfLiteOk) {
    return std::nullopt;
  }

  TfLiteQuantization bw_quant{};
  bw_quant.type = kTfLiteBlockwiseQuantizationV2;
  auto* bw_params = static_cast<TfLiteBlockwiseQuantizationV2*>(
      std::calloc(1, sizeof(TfLiteBlockwiseQuantizationV2)));
  bw_params->scale =
      spec.scale_tensor_id_override >= 0 ? spec.scale_tensor_id_override : 2;
  bw_params->zero_point = spec.include_zero_point ? 3 : kTfLiteOptionalTensor;
  bw_params->block_shape = TfLiteIntArrayCreate(spec.block_shape_dims.size());
  for (size_t i = 0; i < spec.block_shape_dims.size(); ++i) {
    bw_params->block_shape->data[i] = spec.block_shape_dims[i];
  }
  bw_quant.params = bw_params;

  if (spec.is_constant) {
    if (interpreter.primary_subgraph().SetTensorParametersReadOnly(
            1, spec.weights_type, "weights", spec.weights_dims, bw_quant,
            weights_data.data(), weights_data.size(), /*allocation=*/nullptr,
            /*sparsity=*/nullptr, spec.buffer_identifier,
            spec.external_buffer_id) != kTfLiteOk) {
      return std::nullopt;
    }
  } else {
    if (interpreter.SetTensorParametersReadWrite(
            1, spec.weights_type, "weights", spec.weights_dims, bw_quant,
            false) != kTfLiteOk) {
      return std::nullopt;
    }
  }
  if (interpreter.SetTensorParametersReadWrite(output_idx, kDefaultDtype,
                                               "output", spec.output_dims,
                                               no_quantization, false) !=
      kTfLiteOk) {
    return std::nullopt;
  }

  struct DelegateData {
    std::vector<int> supported_nodes;
  } delegate_data;
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.data_ = &delegate_data;
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* delegate) -> TfLiteStatus {
    auto* data = static_cast<DelegateData*>(delegate->data_);
    data->supported_nodes = GetSupportedNodes(context, kDefaultOptions);
    return kTfLiteOk;
  };
  if (interpreter.ModifyGraphWithDelegate(&delegate) != kTfLiteOk) {
    return std::nullopt;
  }
  return delegate_data.supported_nodes;
}

TEST_F(DimsTest, SupportsBlockwiseV2Quantized2DWeights) {
  for (TfLiteType dtype : {kTfLiteInt2, kTfLiteInt4, kTfLiteInt8}) {
    // Shared via internal buffer identifier.
    EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                    .weights_type = dtype,
                    .weights_dims = {2, 8},
                    .scale_dims = {2, 2},
                    .block_shape_dims = {1, 4},
                    .output_dims = {1, 1, 8},
                    .buffer_identifier = 100,
                }),
                Optional(ElementsAre(0)));
  }
  // Shared via external buffer identifier.
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 4},
                  .scale_dims = {2, 1},
                  .block_shape_dims = {1, 4},
                  .output_dims = {1, 1, 4},
                  .external_buffer_id = 200,
              }),
              Optional(ElementsAre(0)));
  // Non-shared constant symmetric blockwise V2 weights (no zero point).
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 4},
                  .scale_dims = {2, 1},
                  .block_shape_dims = {1, 4},
                  .output_dims = {1, 1, 4},
                  .include_zero_point = false,
              }),
              Optional(ElementsAre(0)));
}

TEST_F(DimsTest, RejectsNonConstantBlockwiseV2Quantized2DWeights) {
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 4},
                  .scale_dims = {2, 1},
                  .block_shape_dims = {1, 4},
                  .output_dims = {1, 1, 4},
                  .is_constant = false,
              }),
              Optional(IsEmpty()));
}

TEST_F(DimsTest, RejectsBlockwiseV2Quantized4DWeights) {
  // 4D [O, 1, 1, I] passes the generic 4D check and genuinely exercises the
  // blockwise V2 2D restriction.
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {1, 1, 1, 4},
                  .scale_dims = {1, 1, 1, 1},
                  .block_shape_dims = {1, 1, 1, 4},
                  .output_dims = {1, 1, 1, 4},
                  .buffer_identifier = 100,
                  .include_zero_point = false,
              }),
              Optional(IsEmpty()));
}

TEST_F(DimsTest, RejectsBlockwiseV2QuantizedUnevenBlocks) {
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 5},
                  .scale_dims = {2, 2},
                  .block_shape_dims = {1, 4},
                  .output_dims = {1, 1, 5},
                  .buffer_identifier = 100,
                  .include_zero_point = false,
              }),
              Optional(IsEmpty()));
}

TEST_F(DimsTest, RejectsBlockwiseV2QuantizedNon4AlignedBlocks) {
  // Grouped blocks with channel block size < 4 or not a multiple of 4 must be
  // rejected to prevent GPU division by zero / OOB scale reads.
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 4},
                  .scale_dims = {2, 2},
                  .block_shape_dims = {1, 2},
                  .output_dims = {1, 1, 4},
                  .buffer_identifier = 100,
              }),
              Optional(IsEmpty()));
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 6},
                  .scale_dims = {2, 2},
                  .block_shape_dims = {1, 3},
                  .output_dims = {1, 1, 6},
                  .buffer_identifier = 100,
              }),
              Optional(IsEmpty()));
}

TEST_F(DimsTest, RejectsBlockwiseV2QuantizedInvalidParams) {
  EXPECT_THAT(GetSupportedNodesForBlockwiseV2EmbeddingLookup({
                  .weights_dims = {2, 4},
                  .scale_dims = {2, 1},
                  .block_shape_dims = {1, 4},
                  .output_dims = {1, 1, 4},
                  .buffer_identifier = 100,
                  .scale_tensor_id_override = 99,
              }),
              Optional(IsEmpty()));
}

TEST_F(DimsTest, RejectsQuantized3DWeights) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddQuantizedTensor(kTfLiteInt8, {4, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(DimsTest, Rejects5dWeights) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(DimsTest, Rejects0dOutput) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(DimsTest, Supports4dOutput) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(DimsTest, Rejects5dOutput) {
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {4, 1, 1, 4});
  const int c = context_builder.AddTensor(kDefaultDtype, {1, 4, 1, 1, 4});
  context_builder.SetOp(kTfLiteBuiltinEmbeddingLookup, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

class ConstantTestSuite : public testing::Test {};
TEST_F(ConstantTestSuite, RejectsAllConstantInputs) {
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
  const int b =
      context_builder.AddConstTensor(kDefaultDtype, kDefaultWeightsDims);
  const int c = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinFullyConnected, /*version=*/1,
                        /*params=*//*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

}  // namespace
}  // namespace litert::ml_drift::ir
