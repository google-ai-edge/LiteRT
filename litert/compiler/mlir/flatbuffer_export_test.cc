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

#include "litert/compiler/mlir/flatbuffer_export.h"

#include <cstdint>
#include <cstring>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "tflite/converter/ir/tfl_ops.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert {
namespace {

constexpr absl::string_view kDuplicateResourcesMlir = R"mlir(
module {
func.func @add(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_a> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %1 = "tfl.add"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @add_reuse(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_a> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %1 = "tfl.add"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @sub(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_b> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %1 = "tfl.sub"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @sub_reuse(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_b> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %1 = "tfl.sub"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @mul(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_diff> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %1 = "tfl.mul"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @add_4x1(%arg0: tensor<4x1xf32>) -> tensor<4x1xf32>
    attributes {tf.entry_function = {inputs = "x", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_shape> : tensor<4x1xf32>} : () -> tensor<4x1xf32>
  %1 = "tfl.add"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x1xf32>
  func.return %1 : tensor<4x1xf32>
}

func.func @qconst_s1_a() -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "y"}} {
  %0 = "tfl.pseudo_qconst"() {
    qtype = tensor<2x2x!quant.uniform<i8:f32, 0.5>>,
    value = dense_resource<res_q_a> : tensor<2x2xi8>
  } : () -> tensor<2x2x!quant.uniform<i8:f32, 0.5>>
  %1 = "tfl.dequantize"(%0) : (tensor<2x2x!quant.uniform<i8:f32, 0.5>>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @qconst_s1_b() -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "y"}} {
  %0 = "tfl.pseudo_qconst"() {
    qtype = tensor<2x2x!quant.uniform<i8:f32, 0.5>>,
    value = dense_resource<res_q_b> : tensor<2x2xi8>
  } : () -> tensor<2x2x!quant.uniform<i8:f32, 0.5>>
  %1 = "tfl.dequantize"(%0) : (tensor<2x2x!quant.uniform<i8:f32, 0.5>>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @qconst_s2() -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "y"}} {
  %0 = "tfl.pseudo_qconst"() {
    qtype = tensor<2x2x!quant.uniform<i8:f32, 0.25>>,
    value = dense_resource<res_q_c> : tensor<2x2xi8>
  } : () -> tensor<2x2x!quant.uniform<i8:f32, 0.25>>
  %1 = "tfl.dequantize"(%0) : (tensor<2x2x!quant.uniform<i8:f32, 0.25>>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @qconst_i4_a() -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "y"}} {
  %0 = "tfl.pseudo_qconst"() {
    qtype = tensor<2x2x!quant.uniform<i4:f32, 0.5>>,
    value = dense_resource<res_i4_a> : tensor<2x2xi4>
  } : () -> tensor<2x2x!quant.uniform<i4:f32, 0.5>>
  %1 = "tfl.dequantize"(%0) : (tensor<2x2x!quant.uniform<i4:f32, 0.5>>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @qconst_i4_b() -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "y"}} {
  %0 = "tfl.pseudo_qconst"() {
    qtype = tensor<2x2x!quant.uniform<i4:f32, 0.5>>,
    value = dense_resource<res_i4_b> : tensor<2x2xi4>
  } : () -> tensor<2x2x!quant.uniform<i4:f32, 0.5>>
  %1 = "tfl.dequantize"(%0) : (tensor<2x2x!quant.uniform<i4:f32, 0.5>>) -> tensor<2x2xf32>
  func.return %1 : tensor<2x2xf32>
}

func.func @ret_const() -> tensor<2x2xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "y"}} {
  %0 = "tfl.pseudo_const"() {value = dense_resource<res_ret> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  func.return %0 : tensor<2x2xf32>
}
}

{-#
  dialect_resources: {
    builtin: {
      res_a: "0x040000000000803F000000400000404000008040",
      res_b: "0x040000000000803F000000400000404000008040",
      res_diff: "0x040000000000A0400000C0400000E04000000041",
      res_shape: "0x040000000000803F000000400000404000008040",
      res_ret: "0x040000000000803F000000400000404000008040",
      res_q_a: "0x0100000001020304",
      res_q_b: "0x0100000001020304",
      res_q_c: "0x0100000001020304",
      res_i4_a: "0x0100000001020304",
      res_i4_b: "0x0100000001020304"
    }
  }
#-}
)mlir";

const tflite::SubGraph* FindSubgraph(const tflite::Model& model,
                                     absl::string_view name) {
  for (const tflite::SubGraph* sg : *model.subgraphs()) {
    if (sg->name() != nullptr && sg->name()->str() == name) {
      return sg;
    }
  }
  return nullptr;
}

uint32_t GetFirstOpInputBufferIndex(const tflite::SubGraph& subgraph) {
  if (subgraph.operators() == nullptr || subgraph.operators()->empty()) {
    return 0;
  }
  const tflite::Operator* op = subgraph.operators()->Get(0);
  if (op == nullptr || op->inputs() == nullptr || op->inputs()->empty()) {
    return 0;
  }
  const int32_t tensor_idx = op->inputs()->Get(0);
  if (tensor_idx < 0 || subgraph.tensors() == nullptr ||
      static_cast<uint32_t>(tensor_idx) >= subgraph.tensors()->size()) {
    return 0;
  }
  return subgraph.tensors()->Get(tensor_idx)->buffer();
}

uint32_t GetFirstOutputBufferIndex(const tflite::SubGraph& subgraph) {
  if (subgraph.outputs() == nullptr || subgraph.outputs()->empty()) {
    return 0;
  }
  const int32_t tensor_idx = subgraph.outputs()->Get(0);
  if (tensor_idx < 0 || subgraph.tensors() == nullptr ||
      static_cast<uint32_t>(tensor_idx) >= subgraph.tensors()->size()) {
    return 0;
  }
  return subgraph.tensors()->Get(tensor_idx)->buffer();
}

void ExportMlir(bool use_buffer_offset, bool disable_buffer_deduping,
                llvm::SmallVector<char>* output) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::quant::QuantDialect,
                  mlir::TFL::TensorFlowLiteDialect>();
  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kDuplicateResourcesMlir,
                                              &context);
  ASSERT_TRUE(static_cast<bool>(module));

  FlatbufferExportOptions options;
  options.converter_flags.set_use_buffer_offset(use_buffer_offset);
  options.disable_buffer_deduping = disable_buffer_deduping;

  output->clear();
  llvm::raw_svector_ostream stream(*output);
  absl::Status status =
      MlirToFlatBufferTranslateFunction(*module, options, stream);
  ASSERT_TRUE(status.ok()) << status;

  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(output->data()), output->size());
  ASSERT_TRUE(tflite::VerifyModelBuffer(verifier));
}

TEST(FlatbufferExportTest, DeduplicatesBufferIndicesByContentWithBufferOffset) {
  llvm::SmallVector<char> bytes;
  ASSERT_NO_FATAL_FAILURE(ExportMlir(/*use_buffer_offset=*/true,
                                     /*disable_buffer_deduping=*/false,
                                     &bytes));
  const tflite::Model* model = tflite::GetModel(bytes.data());

  const tflite::SubGraph* sg_add = FindSubgraph(*model, "add");
  const tflite::SubGraph* sg_add_reuse = FindSubgraph(*model, "add_reuse");
  const tflite::SubGraph* sg_sub = FindSubgraph(*model, "sub");
  const tflite::SubGraph* sg_sub_reuse = FindSubgraph(*model, "sub_reuse");
  const tflite::SubGraph* sg_mul = FindSubgraph(*model, "mul");
  const tflite::SubGraph* sg_add_4x1 = FindSubgraph(*model, "add_4x1");
  const tflite::SubGraph* sg_q_s1_a = FindSubgraph(*model, "qconst_s1_a");
  const tflite::SubGraph* sg_q_s1_b = FindSubgraph(*model, "qconst_s1_b");
  const tflite::SubGraph* sg_q_s2 = FindSubgraph(*model, "qconst_s2");
  const tflite::SubGraph* sg_i4_a = FindSubgraph(*model, "qconst_i4_a");
  const tflite::SubGraph* sg_i4_b = FindSubgraph(*model, "qconst_i4_b");
  const tflite::SubGraph* sg_ret = FindSubgraph(*model, "ret_const");
  ASSERT_NE(sg_add, nullptr);
  ASSERT_NE(sg_add_reuse, nullptr);
  ASSERT_NE(sg_sub, nullptr);
  ASSERT_NE(sg_sub_reuse, nullptr);
  ASSERT_NE(sg_mul, nullptr);
  ASSERT_NE(sg_add_4x1, nullptr);
  ASSERT_NE(sg_q_s1_a, nullptr);
  ASSERT_NE(sg_q_s1_b, nullptr);
  ASSERT_NE(sg_q_s2, nullptr);
  ASSERT_NE(sg_i4_a, nullptr);
  ASSERT_NE(sg_i4_b, nullptr);
  ASSERT_NE(sg_ret, nullptr);

  const uint32_t buf_a = GetFirstOpInputBufferIndex(*sg_add);
  const uint32_t buf_a_reuse = GetFirstOpInputBufferIndex(*sg_add_reuse);
  const uint32_t buf_b = GetFirstOpInputBufferIndex(*sg_sub);
  const uint32_t buf_b_reuse = GetFirstOpInputBufferIndex(*sg_sub_reuse);
  const uint32_t buf_diff = GetFirstOpInputBufferIndex(*sg_mul);
  const uint32_t buf_shape = GetFirstOpInputBufferIndex(*sg_add_4x1);
  const uint32_t buf_q_s1_a = GetFirstOpInputBufferIndex(*sg_q_s1_a);
  const uint32_t buf_q_s1_b = GetFirstOpInputBufferIndex(*sg_q_s1_b);
  const uint32_t buf_q_s2 = GetFirstOpInputBufferIndex(*sg_q_s2);
  const uint32_t buf_i4_a = GetFirstOpInputBufferIndex(*sg_i4_a);
  const uint32_t buf_i4_b = GetFirstOpInputBufferIndex(*sg_i4_b);
  const uint32_t buf_ret = GetFirstOutputBufferIndex(*sg_ret);

  EXPECT_GT(buf_a, 0u);
  EXPECT_GT(buf_diff, 0u);
  EXPECT_GT(buf_shape, 0u);
  EXPECT_GT(buf_q_s1_a, 0u);
  EXPECT_GT(buf_q_s2, 0u);
  EXPECT_GT(buf_i4_a, 0u);
  EXPECT_GT(buf_ret, 0u);

  // Distinct DenseResourceElementsAttrs with identical content and type share
  // the same buffer index (not just the same appended file offset), and
  // attribute-identity reuses hit the same index.
  EXPECT_EQ(buf_a, buf_a_reuse);
  EXPECT_EQ(buf_a, buf_b);
  EXPECT_EQ(buf_a, buf_b_reuse);
  // Different data or different tensor shape keep distinct buffer indices.
  EXPECT_NE(buf_a, buf_diff);
  EXPECT_NE(buf_a, buf_shape);
  // Quantized constants with identical storage bytes & type share a buffer
  // index only when their quantized value type also matches.
  EXPECT_EQ(buf_q_s1_a, buf_q_s1_b);
  EXPECT_NE(buf_q_s1_a, buf_q_s2);
  // Low-bit (i4) packed resource constants deduplicate by content and type.
  EXPECT_EQ(buf_i4_a, buf_i4_b);
  // Directly returned constants (`!can_be_deduplicated`) keep their own index.
  EXPECT_NE(buf_a, buf_ret);

  // Verify the appended payload at the shared buffer offset matches {1,2,3,4}.
  const tflite::Buffer* buffer = model->buffers()->Get(buf_a);
  ASSERT_NE(buffer, nullptr);
  ASSERT_EQ(buffer->size(), 4 * sizeof(float));
  ASSERT_LE(buffer->offset() + buffer->size(), bytes.size());
  float vals[4] = {};
  std::memcpy(vals, bytes.data() + buffer->offset(), sizeof(vals));
  EXPECT_THAT(vals, testing::ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(FlatbufferExportTest, RespectsDisableBufferDedupingWithBufferOffset) {
  llvm::SmallVector<char> bytes;
  ASSERT_NO_FATAL_FAILURE(ExportMlir(/*use_buffer_offset=*/true,
                                     /*disable_buffer_deduping=*/true, &bytes));
  const tflite::Model* model = tflite::GetModel(bytes.data());

  const tflite::SubGraph* sg_add = FindSubgraph(*model, "add");
  const tflite::SubGraph* sg_sub = FindSubgraph(*model, "sub");
  ASSERT_NE(sg_add, nullptr);
  ASSERT_NE(sg_sub, nullptr);

  const uint32_t buf_a = GetFirstOpInputBufferIndex(*sg_add);
  const uint32_t buf_b = GetFirstOpInputBufferIndex(*sg_sub);
  EXPECT_GT(buf_a, 0u);
  EXPECT_GT(buf_b, 0u);
  EXPECT_NE(buf_a, buf_b);
  EXPECT_GT(model->buffers()->Get(buf_a)->offset(), 0u);
  EXPECT_GT(model->buffers()->Get(buf_b)->offset(), 0u);
}

TEST(FlatbufferExportTest,
     DoesNotDeduplicateDistinctResourcesWithoutBufferOffset) {
  llvm::SmallVector<char> bytes;
  ASSERT_NO_FATAL_FAILURE(ExportMlir(/*use_buffer_offset=*/false,
                                     /*disable_buffer_deduping=*/false,
                                     &bytes));
  const tflite::Model* model = tflite::GetModel(bytes.data());

  const tflite::SubGraph* sg_add = FindSubgraph(*model, "add");
  const tflite::SubGraph* sg_add_reuse = FindSubgraph(*model, "add_reuse");
  const tflite::SubGraph* sg_sub = FindSubgraph(*model, "sub");
  ASSERT_NE(sg_add, nullptr);
  ASSERT_NE(sg_add_reuse, nullptr);
  ASSERT_NE(sg_sub, nullptr);

  const uint32_t buf_a = GetFirstOpInputBufferIndex(*sg_add);
  const uint32_t buf_a_reuse = GetFirstOpInputBufferIndex(*sg_add_reuse);
  const uint32_t buf_b = GetFirstOpInputBufferIndex(*sg_sub);
  EXPECT_GT(buf_a, 0u);
  EXPECT_GT(buf_b, 0u);
  // Same MLIR attribute still dedupes by identity without buffer offsets, while
  // distinct resource handles keep distinct indices.
  EXPECT_EQ(buf_a, buf_a_reuse);
  EXPECT_NE(buf_a, buf_b);
}

}  // namespace
}  // namespace litert
