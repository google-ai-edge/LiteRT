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

#include "litert_compiler/python/flatbuffer_to_mlir.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "tflite/converter/schema/mutable/schema_generated.h"

namespace mlir::litert_compiler {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::StartsWith;

// A model with TFLite ops, float and quantized constants, a StableHLO
// composite and extra metadata.
constexpr char kModel[] = R"mlir(
module attributes {tfl.metadata = {extra_key = "extra_value"}} {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32>
      attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
    %cst = "tfl.pseudo_const"() {value = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %0 = "tfl.add"(%arg0, %cst) {fused_activation_function = "NONE"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %q = "tfl.pseudo_qconst"() {qtype = tensor<4x!quant.uniform<i8:f32, 5.000000e-01>>, value = dense<[1, 2, 3, 4]> : tensor<4xi8>} : () -> tensor<4x!quant.uniform<i8:f32, 5.000000e-01>>
    %dq = "tfl.dequantize"(%q) : (tensor<4x!quant.uniform<i8:f32, 5.000000e-01>>) -> tensor<4xf32>
    %1 = "tfl.add"(%0, %dq) {fused_activation_function = "NONE"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %2 = "stablehlo.composite"(%1) {composite_attributes = {k = 1 : i64}, decomposition = @decomposition, name = "odml.test"} : (tensor<4xf32>) -> tensor<4xf32>
    return %2 : tensor<4xf32>
  }
  func.func private @decomposition(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "tfl.abs"(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir";

bool IsValidModel(const std::string& flatbuffer) {
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(flatbuffer.data()), flatbuffer.size());
  return tflite::VerifyModelBuffer(verifier);
}

int CountOccurrences(const std::string& text, const std::string& pattern) {
  std::vector<absl::string_view> parts = absl::StrSplit(text, pattern);
  return static_cast<int>(parts.size()) - 1;
}

TEST(FlatbufferToMlirTest, RoundTrip) {
  absl::StatusOr<std::string> flatbuffer = MlirToFlatbuffer(kModel);
  ASSERT_THAT(flatbuffer, IsOk());
  ASSERT_TRUE(IsValidModel(*flatbuffer));

  absl::StatusOr<std::string> mlir =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/false);
  ASSERT_THAT(mlir, IsOk());
  EXPECT_THAT(*mlir, HasSubstr("tfl.add"));
  EXPECT_THAT(*mlir, HasSubstr("tfl.abs"));
  EXPECT_THAT(*mlir, HasSubstr("!quant.uniform<i8:f32, 5.000000e-01>"));
  EXPECT_THAT(*mlir, HasSubstr("stablehlo.composite \"odml.test\""));
  EXPECT_THAT(*mlir, HasSubstr("extra_key = \"extra_value\""));
  EXPECT_THAT(*mlir, HasSubstr("tf.entry_function"));
  EXPECT_EQ(CountOccurrences(*mlir, "min_runtime_version"), 1);

  // Exporting the imported module again gives the same model.
  absl::StatusOr<std::string> flatbuffer2 = MlirToFlatbuffer(*mlir);
  ASSERT_THAT(flatbuffer2, IsOk());
  ASSERT_TRUE(IsValidModel(*flatbuffer2));
  absl::StatusOr<std::string> mlir2 =
      FlatbufferToMlir(*flatbuffer2, /*bytecode=*/false);
  ASSERT_THAT(mlir2, IsOk());
  EXPECT_EQ(*mlir2, *mlir);
}

TEST(FlatbufferToMlirTest, BytecodeRoundTrip) {
  absl::StatusOr<std::string> flatbuffer = MlirToFlatbuffer(kModel);
  ASSERT_THAT(flatbuffer, IsOk());

  absl::StatusOr<std::string> bytecode =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/true);
  ASSERT_THAT(bytecode, IsOk());
  EXPECT_THAT(*bytecode, StartsWith("ML\xef\x52"));

  absl::StatusOr<std::string> flatbuffer2 = MlirToFlatbuffer(*bytecode);
  ASSERT_THAT(flatbuffer2, IsOk());
  absl::StatusOr<std::string> text2 =
      FlatbufferToMlir(*flatbuffer2, /*bytecode=*/false);
  ASSERT_THAT(text2, IsOk());
  absl::StatusOr<std::string> text =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/false);
  ASSERT_THAT(text, IsOk());
  EXPECT_EQ(*text2, *text);
}

TEST(FlatbufferToMlirTest, PrintOptions) {
  absl::StatusOr<std::string> flatbuffer = MlirToFlatbuffer(kModel);
  ASSERT_THAT(flatbuffer, IsOk());

  MlirPrintOptions options;
  options.elide_elements_attrs_if_larger = 2;
  options.enable_debug_info = true;
  absl::StatusOr<std::string> mlir =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/false, options);
  ASSERT_THAT(mlir, IsOk());
  EXPECT_THAT(*mlir, HasSubstr("__elided__"));
  EXPECT_THAT(*mlir, HasSubstr("loc("));

  absl::StatusOr<std::string> plain =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/false);
  ASSERT_THAT(plain, IsOk());
  EXPECT_THAT(*plain, Not(HasSubstr("__elided__")));
  EXPECT_THAT(*plain, Not(HasSubstr("loc(")));
}

TEST(FlatbufferToMlirTest, InvalidFlatbuffer) {
  EXPECT_THAT(FlatbufferToMlir("not a flatbuffer", /*bytecode=*/false),
              StatusIs(absl::StatusCode::kUnknown,
                       HasSubstr("couldn't parse flatbuffer")));
}

TEST(FlatbufferToMlirTest, BufferOutOfBounds) {
  absl::StatusOr<std::string> flatbuffer = MlirToFlatbuffer(kModel);
  ASSERT_THAT(flatbuffer, IsOk());
  // The constants are stored after the flatbuffer; drop them.
  const tflite::Model* model = tflite::GetModel(flatbuffer->data());
  uint64_t first_offset = flatbuffer->size();
  for (const tflite::Buffer* buffer : *model->buffers()) {
    if (buffer->offset() > 1) {
      first_offset = std::min<uint64_t>(first_offset, buffer->offset());
    }
  }
  ASSERT_LT(first_offset, flatbuffer->size());
  flatbuffer->resize(first_offset);
  EXPECT_THAT(FlatbufferToMlir(*flatbuffer, /*bytecode=*/false),
              StatusIs(testing::_, HasSubstr("Data at offset")));
}

// A model with a constant stored in the flatbuffer.
constexpr char kInlineModel[] = R"mlir(
module attributes {tfl.inline_buffers} {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %cst = "tfl.pseudo_const"() {value = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %0 = "tfl.add"(%arg0, %cst) {fused_activation_function = "NONE"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir";

// Exports `mlir`, applies `mutate` to the model and returns the modified
// flatbuffer.
std::string ExportAndMutate(absl::string_view mlir,
                            absl::FunctionRef<void(tflite::ModelT&)> mutate) {
  absl::StatusOr<std::string> flatbuffer = MlirToFlatbuffer(mlir);
  EXPECT_THAT(flatbuffer, IsOk());
  if (!flatbuffer.ok()) return "";
  std::unique_ptr<tflite::ModelT> model(
      tflite::GetModel(flatbuffer->data())->UnPack());
  mutate(*model);
  flatbuffers::FlatBufferBuilder fbb;
  tflite::FinishModelBuffer(fbb, tflite::Model::Pack(fbb, model.get()));
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

TEST(FlatbufferToMlirTest, InvalidTensorIndex) {
  const std::string flatbuffer =
      ExportAndMutate(kInlineModel, [](tflite::ModelT& model) {
        model.subgraphs[0]->operators[0]->inputs[0] = 1000;
      });
  EXPECT_THAT(
      FlatbufferToMlir(flatbuffer, /*bytecode=*/false),
      StatusIs(testing::_, HasSubstr("invalid op input tensor index: 1000")));
}

TEST(FlatbufferToMlirTest, InvalidOpcodeIndex) {
  const std::string flatbuffer =
      ExportAndMutate(kInlineModel, [](tflite::ModelT& model) {
        model.subgraphs[0]->operators[0]->opcode_index = 1000;
      });
  EXPECT_THAT(FlatbufferToMlir(flatbuffer, /*bytecode=*/false),
              StatusIs(testing::_, HasSubstr("invalid opcode index: 1000")));
}

TEST(FlatbufferToMlirTest, InvalidDebugMetadata) {
  const std::string flatbuffer =
      ExportAndMutate(kInlineModel, [](tflite::ModelT& model) {
        auto buffer = std::make_unique<tflite::BufferT>();
        buffer->data = {0xff, 0xff, 0xff, 0xff, 0x01, 0x02};
        auto metadata = std::make_unique<tflite::MetadataT>();
        metadata->name = "debug_metadata";
        metadata->buffer = model.buffers.size();
        model.buffers.push_back(std::move(buffer));
        model.metadata.push_back(std::move(metadata));
      });
  EXPECT_THAT(FlatbufferToMlir(flatbuffer, /*bytecode=*/false),
              StatusIs(testing::_, HasSubstr("Invalid/corrupt DebugMetadata")));
}

TEST(FlatbufferToMlirTest, InvalidQuantSpec) {
  const std::string flatbuffer =
      ExportAndMutate(kInlineModel, [](tflite::ModelT& model) {
        tflite::FullyConnectedOptionsT options;
        options.quant_spec = {0x01, 0x02, 0x03};
        model.subgraphs[0]->operators[0]->builtin_options.Set(
            std::move(options));
      });
  EXPECT_THAT(FlatbufferToMlir(flatbuffer, /*bytecode=*/false),
              StatusIs(testing::_, HasSubstr("invalid quant_spec")));
}

TEST(FlatbufferToMlirTest, ConstantBufferSizeMismatch) {
  const std::string flatbuffer =
      ExportAndMutate(kInlineModel, [](tflite::ModelT& model) {
        for (auto& buffer : model.buffers) {
          if (buffer->data.size() == 16) buffer->data.resize(3);
        }
      });
  EXPECT_THAT(FlatbufferToMlir(flatbuffer, /*bytecode=*/false),
              StatusIs(testing::_, HasSubstr("3 bytes instead of 16")));
}

TEST(FlatbufferToMlirTest, ConstantSizeOverflow) {
  const std::string flatbuffer =
      ExportAndMutate(kInlineModel, [](tflite::ModelT& model) {
        for (auto& tensor : model.subgraphs[0]->tensors) {
          if (model.buffers[tensor->buffer]->data.size() == 16) {
            tensor->shape = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
          }
        }
      });
  EXPECT_THAT(FlatbufferToMlir(flatbuffer, /*bytecode=*/false),
              StatusIs(testing::_, HasSubstr("Constant is too large")));
}

TEST(FlatbufferToMlirTest, InvalidMlir) {
  EXPECT_THAT(MlirToFlatbuffer("module {"),
              StatusIs(absl::StatusCode::kUnknown,
                       HasSubstr("Failed to parse the MLIR module")));
}

TEST(FlatbufferToMlirTest, UnsupportedOp) {
  constexpr char kUnsupported[] = R"mlir(
module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = arith.negf %arg0 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir";
  EXPECT_THAT(MlirToFlatbuffer(kUnsupported), Not(IsOk()));
}

// Returns `mlir` with `BLOCKWISE` replaced with a `!tfl.blockwise_quant`
// tensor type.
std::string WithBlockwiseType(absl::string_view mlir) {
  return absl::StrReplaceAll(
      mlir,
      {{"BLOCKWISE",
        "tensor<2x4x!tfl.blockwise_quant<i4 -> f32, block_shape = [1, 4], "
        "scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>>>"}});
}

// The `!tfl.blockwise_quant` tensor type of `WithBlockwiseType`, as printed.
constexpr char kPrintedBlockwiseType[] =
    "tensor<2x4x!tfl.blockwise_quant<i4 -> f32, block_shape = [1, 4], "
    "scales = dense<[[5.000000e-01], [2.500000e-01]]> : tensor<2x1xf32>>>";

TEST(FlatbufferToMlirTest, BlockwiseQuantizedWhileResult) {
  // The blockwise quantized constant is a loop-carried value of `tfl.while`.
  constexpr char kBlockwiseWhile[] = R"mlir(
module {
  func.func @main(%arg0: tensor<i32>) -> BLOCKWISE {
    %w = "tfl.pseudo_qconst"() {qtype = BLOCKWISE, value = dense<1> : tensor<2x4xi4>} : () -> BLOCKWISE
    %0:2 = "tfl.while"(%arg0, %w) ({
    ^bb0(%arg1: tensor<i32>, %arg2: BLOCKWISE):
      %cst = "tfl.pseudo_const"() {value = dense<0> : tensor<i32>} : () -> tensor<i32>
      %1 = "tfl.greater"(%arg1, %cst) : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "tfl.yield"(%1) : (tensor<i1>) -> ()
    }, {
    ^bb0(%arg1: tensor<i32>, %arg2: BLOCKWISE):
      %cst = "tfl.pseudo_const"() {value = dense<1> : tensor<i32>} : () -> tensor<i32>
      %1 = "tfl.sub"(%arg1, %cst) {fused_activation_function = "NONE"} : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "tfl.yield"(%1, %arg2) : (tensor<i32>, BLOCKWISE) -> ()
    }) {is_stateless = false} : (tensor<i32>, BLOCKWISE) -> (tensor<i32>, BLOCKWISE)
    return %0#1 : BLOCKWISE
  }
}
)mlir";
  absl::StatusOr<std::string> flatbuffer =
      MlirToFlatbuffer(WithBlockwiseType(kBlockwiseWhile));
  ASSERT_THAT(flatbuffer, IsOk());

  absl::StatusOr<std::string> mlir =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/false);
  ASSERT_THAT(mlir, IsOk());
  // The result of `tfl.while` keeps the blockwise quantized type.
  EXPECT_THAT(*mlir, HasSubstr(absl::StrCat("-> (tensor<i32>, ",
                                            kPrintedBlockwiseType, ")")));
  EXPECT_THAT(*mlir, Not(HasSubstr("tensor<2x4xi4>)")));
}

TEST(FlatbufferToMlirTest, BlockwiseQuantizedComposite) {
  // Regression coverage: a VHLO composite takes a blockwise quantized
  // constant, which has no StableHLO equivalent, and its decomposition takes a
  // blockwise quantized argument.
  constexpr char kBlockwiseComposite[] = R"mlir(
module {
  func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = "tfl.pseudo_qconst"() {qtype = BLOCKWISE, value = dense<1> : tensor<2x4xi4>} : () -> BLOCKWISE
    %0 = "vhlo.composite_v1"(%arg0, %w) <{composite_attributes = #vhlo.dict_v1<{}>, decomposition = #vhlo.string_v1<"decomposition">, name = #vhlo.string_v1<"odml.test_blockwise">, version = #vhlo.integer_v1<0 : i64>}> : (tensor<2x4xf32>, BLOCKWISE) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
  func.func private @decomposition(%arg0: tensor<2x4xf32>, %arg1: BLOCKWISE) -> tensor<2x4xf32> {
    %0 = "tfl.dequantize"(%arg1) : (BLOCKWISE) -> tensor<2x4xf32>
    %1 = "tfl.add"(%arg0, %0) {fused_activation_function = "NONE"} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    return %1 : tensor<2x4xf32>
  }
}
)mlir";
  absl::StatusOr<std::string> flatbuffer =
      MlirToFlatbuffer(WithBlockwiseType(kBlockwiseComposite));
  ASSERT_THAT(flatbuffer, IsOk());

  absl::StatusOr<std::string> mlir =
      FlatbufferToMlir(*flatbuffer, /*bytecode=*/false);
  ASSERT_THAT(mlir, IsOk());
  // The composite stays a VHLO op with the blockwise quantized operand.
  EXPECT_THAT(*mlir, HasSubstr("\"vhlo.composite_v"));
  EXPECT_THAT(
      *mlir, HasSubstr(absl::StrCat("(tensor<2x4xf32>, ", kPrintedBlockwiseType,
                                    ") -> tensor<2x4xf32>")));
  EXPECT_THAT(*mlir,
              HasSubstr(absl::StrCat("func.func private @decomposition(%arg0: "
                                     "tensor<2x4xf32>, %arg1: ",
                                     kPrintedBlockwiseType)));
  EXPECT_THAT(*mlir, Not(HasSubstr("unrealized_conversion_cast")));
}

}  // namespace
}  // namespace mlir::litert_compiler
