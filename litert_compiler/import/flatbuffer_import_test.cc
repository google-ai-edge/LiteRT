/* Copyright 2026 Google LLC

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

#include "litert_compiler/import/flatbuffer_import.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "litert_compiler/flatbuffer_operator.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/utils/diagnostic_status_handler.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"
#include "tflite/converter/schema/mutable/debug_metadata_generated.h"
#include "tflite/converter/schema/mutable/schema_generated.h"
#include "tflite/converter/schema/schema_generated.h"

namespace mlir::litert_compiler {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Pointwise;

std::string SerializeModel(const tflite::ModelT& model) {
  flatbuffers::FlatBufferBuilder fbb;
  auto root = tflite::Model::Pack(fbb, &model);
  tflite::FinishModelBuffer(fbb, root);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

std::unique_ptr<tflite::TensorT> MakeFloatTensor(const std::string& name,
                                                 std::vector<int32_t> shape,
                                                 uint32_t buffer_idx = 0) {
  auto tensor = std::make_unique<tflite::TensorT>();
  tensor->name = name;
  tensor->shape = std::move(shape);
  tensor->type = tflite::TensorType_FLOAT32;
  tensor->buffer = buffer_idx;
  return tensor;
}

std::unique_ptr<tflite::OperatorCodeT> MakeBuiltinOpCode(
    tflite::BuiltinOperator code) {
  auto op_code = std::make_unique<tflite::OperatorCodeT>();
  op_code->builtin_code = code;
  op_code->deprecated_builtin_code = static_cast<int8_t>(
      code < tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES
          ? code
          : tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES);
  return op_code;
}

std::unique_ptr<tflite::OperatorCodeT> MakeCustomOpCode(
    const std::string& name) {
  auto op_code = MakeBuiltinOpCode(tflite::BuiltinOperator_CUSTOM);
  op_code->custom_code = name;
  return op_code;
}

tflite::ModelT MakeBaseModel() {
  tflite::ModelT model;
  model.version = 3;
  // Buffer 0 is the empty sentinel buffer.
  model.buffers.push_back(std::make_unique<tflite::BufferT>());
  auto subgraph = std::make_unique<tflite::SubGraphT>();
  subgraph->name = "main";
  model.subgraphs.push_back(std::move(subgraph));
  return model;
}

mlir::OwningOpRef<mlir::ModuleOp> ImportModel(
    const tflite::ModelT& model, mlir::MLIRContext& context,
    bool disable_vhlo_to_stablehlo = true,
    const std::string& trailing_bytes = "", std::string* diagnostics = nullptr,
    bool use_external_constant = false) {
  std::string serialized = SerializeModel(model);
  serialized.append(trailing_bytes);
  // Suppress expected diagnostic output during negative tests and optionally
  // capture messages so tests can assert the exact rejection reason.
  mlir::ScopedDiagnosticHandler diag_handler(
      &context, [diagnostics](mlir::Diagnostic& diag) {
        if (diagnostics != nullptr) {
          if (!diagnostics->empty()) diagnostics->push_back('\n');
          diagnostics->append(diag.str());
        }
        return mlir::success();
      });
  return FlatBufferToMlir(
      serialized, &context, mlir::UnknownLoc::get(&context),
      use_external_constant, /*ordered_input_arrays=*/{},
      /*ordered_output_arrays=*/{},
      /*experimental_prune_unreachable_nodes_unconditionally=*/false,
      disable_vhlo_to_stablehlo);
}

mlir::Attribute FindAttr(llvm::ArrayRef<mlir::NamedAttribute> attrs,
                         llvm::StringRef name) {
  for (const mlir::NamedAttribute& attr : attrs) {
    if (attr.getName().getValue() == name) {
      return attr.getValue();
    }
  }
  return nullptr;
}

std::vector<uint8_t> MakeStringTensorBuffer(
    const std::vector<std::string>& strings) {
  std::vector<uint8_t> bytes;
  const int32_t count = static_cast<int32_t>(strings.size());
  bytes.resize(sizeof(int32_t));
  std::memcpy(bytes.data(), &count, sizeof(int32_t));
  if (strings.empty()) return bytes;

  const int32_t header_bytes =
      static_cast<int32_t>((strings.size() + 2) * sizeof(int32_t));
  bytes.resize(header_bytes);
  int32_t offset = header_bytes;
  for (size_t i = 0; i < strings.size(); ++i) {
    std::memcpy(bytes.data() + (i + 1) * sizeof(int32_t), &offset,
                sizeof(int32_t));
    offset += static_cast<int32_t>(strings[i].size());
  }
  std::memcpy(bytes.data() + (strings.size() + 1) * sizeof(int32_t), &offset,
              sizeof(int32_t));
  for (const std::string& s : strings) {
    bytes.insert(bytes.end(), s.begin(), s.end());
  }
  return bytes;
}

TEST(FlatBufferImportTest, ImportsValidModelWithInlineBuffer) {
  tflite::ModelT model = MakeBaseModel();
  auto inline_buf = std::make_unique<tflite::BufferT>();
  float one = 1.0f;
  inline_buf->data.resize(sizeof(float));
  std::memcpy(inline_buf->data.data(), &one, sizeof(float));
  model.buffers.push_back(std::move(inline_buf));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("const_in", {1}, /*buffer_idx=*/1));
  sg.tensors.push_back(MakeFloatTensor("out", {1}, /*buffer_idx=*/0));
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  sg.operators.push_back(std::move(op));
  sg.outputs = {1};

  mlir::MLIRContext context;
  auto module = ImportModel(model, context);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, ImportsValidExternalBufferOffsetInBounds) {
  tflite::ModelT model = MakeBaseModel();
  auto ext_buf = std::make_unique<tflite::BufferT>();
  ext_buf->offset = 1024;
  ext_buf->size = sizeof(float);
  model.buffers.push_back(std::move(ext_buf));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("const_in", {1}, /*buffer_idx=*/1));
  sg.tensors.push_back(MakeFloatTensor("out", {1}, /*buffer_idx=*/0));
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  sg.operators.push_back(std::move(op));
  sg.outputs = {1};

  const std::string base = SerializeModel(model);
  model.buffers[1]->offset = base.size();
  model.buffers[1]->size = sizeof(float);
  std::string payload(sizeof(float), '\0');
  float val = 2.0f;
  std::memcpy(payload.data(), &val, sizeof(float));

  mlir::MLIRContext context;
  auto module =
      ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true, payload);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeOpOutputIndices) {
  for (int32_t bad_output : {20, -1, -5}) {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_ADD));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->outputs = {bad_output};
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "bad_output=" << bad_output;
    EXPECT_THAT(diag, HasSubstr("invalid op output tensor index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeSubgraphIOIndices) {
  for (int32_t bad_idx : {5, -2}) {
    {
      tflite::ModelT model = MakeBaseModel();
      model.subgraphs[0]->inputs = {bad_idx};
      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "input bad_idx=" << bad_idx;
      EXPECT_THAT(diag, HasSubstr("invalid input tensor index"));
    }
    {
      tflite::ModelT model = MakeBaseModel();
      model.subgraphs[0]->outputs = {bad_idx};
      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "output bad_idx=" << bad_idx;
      EXPECT_THAT(diag, HasSubstr("invalid output tensor index"));
    }
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeOpInputIndices) {
  for (int32_t bad_input : {5, -2}) {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {bad_input};
    op->outputs = {0};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "bad_input=" << bad_input;
    EXPECT_THAT(diag, HasSubstr("invalid op input tensor index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeIntermediateAndOpcodeIndices) {
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->intermediates = {3};
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("invalid op intermediate tensor index"));
  }
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 99;
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("invalid opcode index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeTensorBufferIndices) {
  // Op input constant tensor with invalid buffer index.
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid buffer index"));
  }
  // Subgraph output constant tensor with invalid buffer index.
  {
    tflite::ModelT model = MakeBaseModel();
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    sg.outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid buffer index"));
  }
  // External constant mode (`use_external_constant=true`) also validates
  // tensor buffer indices.
  {
    tflite::ModelT model = MakeBaseModel();
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    sg.outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag,
                          /*use_external_constant=*/true)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid buffer index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfBoundsAndOverflowingExternalBuffers) {
  const std::vector<std::pair<uint64_t, uint64_t>> bad_ranges = {
      {0x10000, 4},
      {16, std::numeric_limits<uint64_t>::max() - 8},
      {uint64_t{1} << 63, 4},
      {std::numeric_limits<uint64_t>::max(), 4},
  };
  for (const auto& [offset, size] : bad_ranges) {
    // Op input constant tensor external buffer.
    {
      tflite::ModelT model = MakeBaseModel();
      auto buf = std::make_unique<tflite::BufferT>();
      buf->offset = offset;
      buf->size = size;
      model.buffers.push_back(std::move(buf));
      model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
      auto& sg = *model.subgraphs[0];
      sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/1));
      auto op = std::make_unique<tflite::OperatorT>();
      op->opcode_index = 0;
      op->inputs = {0};
      sg.operators.push_back(std::move(op));

      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "input const offset=" << offset << " size=" << size;
      EXPECT_THAT(diag, HasSubstr("out of the model bounds"));
    }
    // Subgraph output constant tensor external buffer.
    {
      tflite::ModelT model = MakeBaseModel();
      auto buf = std::make_unique<tflite::BufferT>();
      buf->offset = offset;
      buf->size = size;
      model.buffers.push_back(std::move(buf));
      auto& sg = *model.subgraphs[0];
      sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/1));
      sg.outputs = {0};

      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "output const offset=" << offset << " size=" << size;
      EXPECT_THAT(diag, HasSubstr("out of the model bounds"));
    }
    // Custom op large_custom_options_offset/size.
    {
      tflite::ModelT model = MakeBaseModel();
      model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
      auto op = std::make_unique<tflite::OperatorT>();
      op->opcode_index = 0;
      op->large_custom_options_offset = offset;
      op->large_custom_options_size = size;
      model.subgraphs[0]->operators.push_back(std::move(op));

      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "large_custom_options offset=" << offset << " size=" << size;
      EXPECT_THAT(diag, HasSubstr("out of the model bounds"));
    }
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeMetadataBufferIndex) {
  tflite::ModelT model = MakeBaseModel();
  auto meta = std::make_unique<tflite::MetadataT>();
  meta->name = "custom_meta";
  meta->buffer = 99;
  model.metadata.push_back(std::move(meta));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("refers to an invalid buffer"));
}

TEST(FlatBufferImportTest, RejectsOutOfRangeExternalBufferGroupIndex) {
  tflite::ModelT model = MakeBaseModel();
  auto ext = std::make_unique<tflite::ExternalBufferT>();
  ext->id = 1;
  ext->group = 42;
  model.external_buffers.push_back(std::move(ext));

  auto& sg = *model.subgraphs[0];
  auto t = MakeFloatTensor("ext_const", {1});
  t->external_buffer = 1;
  sg.tensors.push_back(std::move(t));
  sg.outputs = {0};

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("Invalid external buffer group index"));
}

TEST(FlatBufferImportTest, ImportsValidDebugMetadata) {
  debug_metadata::DebugMetadataT dm;
  auto conv = std::make_unique<debug_metadata::ConversionDebugMetadataT>();

  // Attribute 0: FileLineColLoc("model.py", 12, 4).
  debug_metadata::LocationT file_loc_table;
  debug_metadata::FileLineColLocT file_loc;
  file_loc.filename = "model.py";
  file_loc.line = 12;
  file_loc.column = 4;
  file_loc_table.location.Set(std::move(file_loc));
  debug_metadata::AttributeUnion attr0;
  attr0.Set(std::move(file_loc_table));
  conv->attributes.push_back(std::move(attr0));

  // Attribute 1: NameLoc("my_op", child=0).
  debug_metadata::LocationT name_loc_table;
  debug_metadata::NameLocT name_loc;
  name_loc.name = "my_op";
  name_loc.child_index = 0;
  name_loc_table.location.Set(std::move(name_loc));
  debug_metadata::AttributeUnion attr1;
  attr1.Set(std::move(name_loc_table));
  conv->attributes.push_back(std::move(attr1));

  auto sg_dm = std::make_unique<debug_metadata::SubgraphDebugMetadataT>();
  auto op_dm = std::make_unique<debug_metadata::OperatorDebugMetadataT>();
  op_dm->attribute_metadata_indexes = {1};
  sg_dm->operators_debug_metadata.push_back(std::move(op_dm));
  conv->subgraphs_debug_metadata.push_back(std::move(sg_dm));
  debug_metadata::DebugMetadataTypeUnion entry;
  entry.Set(*conv);
  dm.debug_metadata.push_back(std::move(entry));

  flatbuffers::FlatBufferBuilder fbb;
  auto root = debug_metadata::DebugMetadata::Pack(fbb, &dm);
  debug_metadata::FinishDebugMetadataBuffer(fbb, root);

  tflite::ModelT model = MakeBaseModel();
  auto buf = std::make_unique<tflite::BufferT>();
  buf->data.assign(fbb.GetBufferPointer(),
                   fbb.GetBufferPointer() + fbb.GetSize());
  model.buffers.push_back(std::move(buf));
  auto meta = std::make_unique<tflite::MetadataT>();
  meta->name = "debug_metadata";
  meta->buffer = 1;
  model.metadata.push_back(std::move(meta));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.debug_metadata_index = 0;
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.tensors.push_back(MakeFloatTensor("out", {1}));
  sg.inputs = {0};
  sg.outputs = {1};
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  op->debug_metadata_index = 0;
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  auto module = ImportModel(model, context);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsInvalidDebugMetadataFlatBuffer) {
  // Empty debug_metadata buffer.
  {
    tflite::ModelT model = MakeBaseModel();
    auto meta = std::make_unique<tflite::MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 0;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("empty buffer"));
  }
  // Truncated debug_metadata buffer bytes.
  {
    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data = {0xff, 0xff, 0xff, 0xff, 0x01};
    model.buffers.push_back(std::move(buf));
    auto meta = std::make_unique<tflite::MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid/corrupt DebugMetadata"));
  }
  // Schema-valid debug_metadata FlatBuffer with out-of-range attribute index
  // when attributes vector is empty.
  {
    debug_metadata::DebugMetadataT dm;
    auto conv = std::make_unique<debug_metadata::ConversionDebugMetadataT>();
    auto sg_dm = std::make_unique<debug_metadata::SubgraphDebugMetadataT>();
    auto op_dm = std::make_unique<debug_metadata::OperatorDebugMetadataT>();
    op_dm->attribute_metadata_indexes = {99};
    sg_dm->operators_debug_metadata.push_back(std::move(op_dm));
    conv->subgraphs_debug_metadata.push_back(std::move(sg_dm));
    debug_metadata::DebugMetadataTypeUnion entry;
    entry.Set(*conv);
    dm.debug_metadata.push_back(std::move(entry));

    flatbuffers::FlatBufferBuilder fbb;
    auto root = debug_metadata::DebugMetadata::Pack(fbb, &dm);
    debug_metadata::FinishDebugMetadataBuffer(fbb, root);

    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data.assign(fbb.GetBufferPointer(),
                     fbb.GetBufferPointer() + fbb.GetSize());
    model.buffers.push_back(std::move(buf));
    auto meta = std::make_unique<tflite::MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag,
                HasSubstr("attribute index of an operator is out of range"));
  }
}

TEST(FlatBufferImportTest, ImportsValidStringConstantTensors) {
  auto import_strings = [](std::vector<int32_t> shape,
                           const std::vector<std::string>& strings) {
    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data = MakeStringTensorBuffer(strings);
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "str_const";
    tensor->shape = std::move(shape);
    tensor->type = tflite::TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    return ImportModel(model, context).get() != nullptr;
  };

  EXPECT_TRUE(import_strings({2}, {"hello", "world"}));
  EXPECT_TRUE(import_strings({2, 2}, {"splat"}));
  EXPECT_TRUE(import_strings({0}, {}));
}

TEST(FlatBufferImportTest, RejectsInvalidStringTensorBuffers) {
  auto make_string_model = [](std::vector<uint8_t> raw_bytes,
                              std::vector<int32_t> shape = {1},
                              std::vector<int32_t> shape_sig = {}) {
    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data = std::move(raw_bytes);
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "str_const";
    tensor->shape = std::move(shape);
    tensor->shape_signature = std::move(shape_sig);
    tensor->type = tflite::TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};
    return model;
  };

  // Truncated header (< 4 bytes).
  {
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model({0x01, 0x00}), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("String buffer is too small"));
  }
  // Out-of-bounds string count (1000 strings claimed in 8-byte buffer).
  {
    std::vector<uint8_t> bytes(8, 0);
    int32_t count = 1000;
    std::memcpy(bytes.data(), &count, sizeof(count));
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model(std::move(bytes)), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid string buffer header"));
  }
  // Out-of-bounds offset in string table.
  {
    std::vector<uint8_t> bytes(12, 0);
    int32_t vals[3] = {1, 12, 99999};
    std::memcpy(bytes.data(), vals, sizeof(vals));
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model(std::move(bytes)), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid string buffer offsets"));
  }
  // Dynamic-shape string constant must fail cleanly instead of asserting.
  {
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(
        ImportModel(make_string_model(MakeStringTensorBuffer({"a"}), {1}, {-1}),
                    context, /*disable_vhlo_to_stablehlo=*/true,
                    /*trailing_bytes=*/"", &diag)
            .get(),
        nullptr);
    EXPECT_THAT(diag, HasSubstr("static shape"));
  }
  // Splat string constant whose element count lies between INT64_MAX and
  // UINT64_MAX must fail cleanly instead of overflowing int64_t.
  {
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model(MakeStringTensorBuffer({"splat"}),
                                            {2147483647, 2147483647, 3}),
                          context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Constant is too large"));
  }
}

TEST(FlatBufferImportTest, RejectsDynamicShapeSparseAndInvalidStablehloConst) {
  // Dynamic-shape sparse constant must fail cleanly instead of asserting in
  // DenseIntOrFPElementsAttr::getFromRawBuffer.
  {
    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data.resize(sizeof(float), 0);
    model.buffers.push_back(std::move(buf));

    auto tensor = MakeFloatTensor("sparse_dyn", {1, 2}, /*buffer_idx=*/1);
    tensor->shape_signature = {-1, 2};
    tensor->sparsity = std::make_unique<tflite::SparsityParametersT>();
    tensor->sparsity->traversal_order = {0, 1};
    auto d0 = std::make_unique<tflite::DimensionMetadataT>();
    d0->format = tflite::DimensionType_DENSE;
    d0->dense_size = 1;
    auto d1 = std::make_unique<tflite::DimensionMetadataT>();
    d1->format = tflite::DimensionType_DENSE;
    d1->dense_size = 2;
    tensor->sparsity->dim_metadata.push_back(std::move(d0));
    tensor->sparsity->dim_metadata.push_back(std::move(d1));

    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Sparse constant must have a static shape"));
  }

  // StableHLO constant mode with non-DenseElementType (STRING) must fail
  // cleanly instead of hitting unreachable in getDenseElementBitWidth.
  {
    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data = MakeStringTensorBuffer({"abc"});
    model.buffers.push_back(std::move(buf));

    auto meta = std::make_unique<tflite::MetadataT>();
    meta->name = "keep_stablehlo_constant";
    meta->buffer = 0;
    model.metadata.push_back(std::move(meta));

    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "str_const";
    tensor->shape = {1};
    tensor->type = tflite::TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("not valid for a StableHLO constant"));
  }

  // Dynamic-shape variable constant must fail cleanly instead of asserting.
  {
    tflite::ModelT model = MakeBaseModel();
    auto tensor = MakeFloatTensor("var_dyn", {1});
    tensor->shape_signature = {-1};
    tensor->is_variable = true;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Variable constant must have a static shape"));
  }

  // Variable constant with int64_t-overflowing static shape must fail cleanly.
  {
    tflite::ModelT model = MakeBaseModel();
    auto tensor = MakeFloatTensor("var_overflow", {2147483647, 2147483647, 3});
    tensor->is_variable = true;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Constant is too large"));
  }

  // Overflowing complex constant shape must fail cleanly.
  {
    tflite::ModelT model = MakeBaseModel();
    auto buf = std::make_unique<tflite::BufferT>();
    buf->data.resize(8, 0);
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "complex_overflow";
    tensor->shape = {1 << 30, 1 << 30, 1 << 30};
    tensor->type = tflite::TensorType_COMPLEX64;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Constant is too large"));
  }

  // Invalid negative dimension (< -1) in tensor shape must fail cleanly.
  {
    tflite::ModelT model = MakeBaseModel();
    model.subgraphs[0]->tensors.push_back(MakeFloatTensor("neg_dim", {-2}));
    model.subgraphs[0]->inputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid negative dimension"));
  }

  // Unknown TensorType enum value must fail cleanly instead of UB.
  {
    tflite::ModelT model = MakeBaseModel();
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "bad_type";
    tensor->shape = {1};
    tensor->type = static_cast<tflite::TensorType>(99);
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->inputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Unsupported tensor element type"));
  }

  // Quantized non-integer constant tensor must fail cleanly.
  {
    tflite::ModelT model = MakeBaseModel();
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "quant_str";
    tensor->shape = {1};
    tensor->type = tflite::TensorType_STRING;
    tensor->quantization = std::make_unique<tflite::QuantizationParametersT>();
    tensor->quantization->scale = {1.0f};
    tensor->quantization->zero_point = {0};
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag,
                HasSubstr("Quantized tensors must be stored as integers"));
  }

  // Negative StableHLO subgraph index must fail cleanly.
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_REDUCE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {1};
    tflite::StablehloReduceOptionsT opts;
    opts.body_subgraph_index = -1;
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("subgraph with index not found: -1"));
  }
}

TEST(FlatBufferImportTest, RejectsMissingOptionsAndInvalidCompositeSubgraph) {
  // 1-operand RESHAPE without ReshapeOptions.
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_RESHAPE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {2, 2}));
    sg.tensors.push_back(MakeFloatTensor("out", {4}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {1};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("no reshape options"));
  }
  // STABLEHLO_COMPOSITE without StableHLOCompositeOptions.
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_COMPOSITE));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Missing StableHLOCompositeOptions"));
  }
  // STABLEHLO_COMPOSITE with out-of-range and negative decomposition index.
  for (int32_t bad_idx : {5, -2}) {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_COMPOSITE));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    tflite::StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.decomposition_subgraph_index = bad_idx;
    op->builtin_options_2.Set(std::move(comp_opts));
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "bad_idx=" << bad_idx;
    EXPECT_THAT(diag, HasSubstr("Invalid decomposition subgraph index"));
  }
}

TEST(FlatBufferImportTest, RejectsInvalidLstmIntermediatesWithoutAborting) {
  tflite::ModelT model = MakeBaseModel();
  model.operator_codes.push_back(
      MakeBuiltinOpCode(tflite::BuiltinOperator_LSTM));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("inter0", {1}));
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  op->intermediates = {0};  // LSTM expects 0 or 5 intermediates.
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("not five"));
}

TEST(FlatBufferImportTest, RejectsInvalidSignatureDefIndices) {
  // Invalid signature tensor index.
  {
    tflite::ModelT model = MakeBaseModel();
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {1}));
    sg.inputs = {0};
    sg.outputs = {0};

    auto sig = std::make_unique<tflite::SignatureDefT>();
    sig->signature_key = "serving_default";
    sig->subgraph_index = 0;
    auto sig_in = std::make_unique<tflite::TensorMapT>();
    sig_in->name = "x";
    sig_in->tensor_index = 99;
    sig->inputs.push_back(std::move(sig_in));
    model.signature_defs.push_back(std::move(sig));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("refers to an invalid tensor index"));
  }
  // Invalid signature subgraph index.
  {
    tflite::ModelT model = MakeBaseModel();
    auto sig = std::make_unique<tflite::SignatureDefT>();
    sig->signature_key = "serving_default";
    sig->subgraph_index = 7;
    model.signature_defs.push_back(std::move(sig));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("refers to an invalid subgraph"));
  }
}

TEST(FlatBufferImportTest, HandlesSharedVhloCalleeSubgraphWithoutDoubleErase) {
  tflite::ModelT model = MakeBaseModel();
  auto callee = std::make_unique<tflite::SubGraphT>();
  callee->name = "shared_body";
  callee->tensors.push_back(MakeFloatTensor("a", {1}));
  callee->inputs = {0};
  callee->outputs = {0};
  model.subgraphs.push_back(std::move(callee));

  model.operator_codes.push_back(
      MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_REDUCE));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.tensors.push_back(MakeFloatTensor("out1", {1}));
  sg.tensors.push_back(MakeFloatTensor("out2", {1}));
  sg.inputs = {0};
  sg.outputs = {1, 2};

  for (int out_idx : {1, 2}) {
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {out_idx};
    tflite::StablehloReduceOptionsT opts;
    opts.body_subgraph_index = 1;
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));
  }

  mlir::MLIRContext context;
  EXPECT_NE(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsVhloCaseWithInsufficientOperands) {
  tflite::ModelT model = MakeBaseModel();
  auto branch = std::make_unique<tflite::SubGraphT>();
  branch->name = "branch0";
  branch->tensors.push_back(MakeFloatTensor("a", {1}));
  branch->tensors.push_back(MakeFloatTensor("b", {1}));
  branch->inputs = {0, 1};
  branch->outputs = {0};
  model.subgraphs.push_back(std::move(branch));

  model.operator_codes.push_back(
      MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_CASE));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("idx", {1}));
  sg.tensors.push_back(MakeFloatTensor("out", {1}));
  sg.inputs = {0};
  sg.outputs = {1};
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  // Only 1 operand, while branch expects 2 extra arguments.
  op->inputs = {0};
  op->outputs = {1};
  tflite::StablehloCaseOptionsT opts;
  opts.branch_subgraph_indices = {1};
  op->builtin_options_2.Set(std::move(opts));
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("Insufficient operands on vhlo.case_v1"));
}

TEST(FlatBufferImportTest, RejectsSelfInliningVhloRegions) {
  // vhlo.reduce_v1 referencing its own enclosing subgraph (index 0).
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_REDUCE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {1};
    tflite::StablehloReduceOptionsT opts;
    opts.body_subgraph_index = 0;
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("cannot be an ancestor"));
  }

  // vhlo.case_v1 referencing its own enclosing subgraph (index 0).
  {
    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_STABLEHLO_CASE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("idx", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0, 0};
    op->outputs = {1};
    tflite::StablehloCaseOptionsT opts;
    opts.branch_subgraph_indices = {0};
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("cannot be an ancestor"));
  }
}

TEST(FlatBufferImportTest, RejectsDuplicateAndEmptyKeysInModelQuantSpec) {
  for (bool duplicate : {true, false}) {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      if (duplicate) {
        fbb.Int("dup", 1);
        fbb.Int("dup", 2);
      } else {
        fbb.Int("", 1);
      }
    });
    fbb.Finish();

    tflite::ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(tflite::BuiltinOperator_FULLY_CONNECTED));
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = 0;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    op->builtin_options.Set(std::move(fc_opts));
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("invalid quant_spec"));
  }
}

TEST(FlatBufferOperatorReadersTest, RejectsInvalidFlexBuffersInOptions) {
  mlir::MLIRContext context;
  context.loadDialect<tfl::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // Malformed FlexBuffer with out-of-bounds relative offset.
  const std::vector<uint8_t> bad_flexbuf = {0x08, 0x24, 0x01};

  // 1. FullyConnectedOptions.quant_spec with invalid FlexBuffer.
  {
    tflite::BuiltinOptionsUnion opts_union;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = bad_flexbuf;
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptionsToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "tfl.quant_spec"), nullptr);
  }

  // 2. FullyConnectedOptions.quant_spec with unsupported value type (Vector).
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Vector("bad_key", [&]() { fbb.Int(1); }); });
    fbb.Finish();

    tflite::BuiltinOptionsUnion opts_union;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptionsToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "tfl.quant_spec"), nullptr);
  }

  // 3. StablehloCustomCallOptions.custom_attributes with invalid FlexBuffer
  // and out-of-range api_version.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloCustomCallOptionsT cc_opts;
    cc_opts.call_target_name = "target";
    cc_opts.api_version = 9999;
    cc_opts.custom_attributes = bad_flexbuf;
    opts_union.Set(std::move(cc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "api_version"), nullptr);
    EXPECT_NE(FindAttr(attrs, "call_target_name"), nullptr);
    EXPECT_NE(FindAttr(attrs, "has_side_effect"), nullptr);
  }

  // 4. StableHLOCompositeOptions.composite_attributes with invalid FlexBuffer.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = bad_flexbuf;
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_TRUE(dict.getValue().empty());
  }

  // 5. StableHLOCompositeOptions with malformed _TENSOR_V1_ shape/data
  // mismatch, wrong element types, and unsupported attribute value.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Map("_TENSOR_V1_bad", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(10); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(1);
          fbb.Int(2);
        });
      });
      fbb.Map("_TENSOR_V1_str_shape", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.String("foo"); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {});
      });
      fbb.Map("_TENSOR_V1_str_int32_data", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.String("not_an_int"); });
      });
      fbb.Map("_TENSOR_V1_overflow_int32_data", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(int64_t{std::numeric_limits<int32_t>::max()} + 1);
        });
      });
      fbb.Map("_TENSOR_V1_bad_float_data", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_FLOAT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.String("not_a_float"); });
      });
      fbb.Null("null_entry");
    });
    fbb.Finish();

    tflite::BuiltinOptions2Union opts_union;
    tflite::StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_TRUE(dict.getValue().empty());
  }

  // 6. Nested FlexBuffer map inside a vector attribute is skipped rather than
  // decoded as a nested array.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Vector("mixed_vec", [&]() {
        fbb.Int(1);
        fbb.Map([&]() { fbb.Int("nested_k", 2); });
      });
    });
    fbb.Finish();

    tflite::BuiltinOptions2Union opts_union;
    tflite::StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    ASSERT_EQ(dict.getValue().size(), 1);
    auto arr =
        mlir::dyn_cast<mlir::vhlo::ArrayV1Attr>(dict.getValue()[0].second);
    ASSERT_NE(arr, nullptr);
    EXPECT_EQ(arr.getValue().size(), 1);
  }
}

TEST(FlatBufferOperatorReadersTest,
     RejectsDuplicateKeysAndCollidingAttributesInFlexBuffers) {
  mlir::MLIRContext context;
  context.loadDialect<tfl::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // 1. Duplicate keys in FullyConnectedOptions.quant_spec are rejected before
  // DictionaryAttr construction.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("dup", 1);
      fbb.Int("dup", 2);
    });
    fbb.Finish();

    tflite::BuiltinOptionsUnion opts_union;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptionsToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "tfl.quant_spec"), nullptr);
  }

  // 2. StablehloCustomCallOptions.custom_attributes cannot duplicate fixed
  // attributes like call_target_name or inject reserved api_version.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.String("call_target_name", "override");
      fbb.String("api_version", "bad");
      fbb.Bool("my_flag", true);
    });
    fbb.Finish();

    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloCustomCallOptionsT cc_opts;
    cc_opts.call_target_name = "target";
    cc_opts.api_version = 9999;
    cc_opts.custom_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(cc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);

    int call_target_count = 0;
    for (const mlir::NamedAttribute& attr : attrs) {
      if (attr.getName().getValue() == "call_target_name") {
        ++call_target_count;
        auto val = mlir::dyn_cast<mlir::vhlo::StringV1Attr>(attr.getValue());
        ASSERT_NE(val, nullptr);
        EXPECT_EQ(val.getValue(), "target");
      }
    }
    EXPECT_EQ(call_target_count, 1);
    EXPECT_EQ(FindAttr(attrs, "api_version"), nullptr);
    EXPECT_NE(FindAttr(attrs, "my_flag"), nullptr);
  }

  // 3. StableHLOCompositeOptions deduplicates names that collide after
  // stripping the _TENSOR_V1_ prefix and skips bare `_TENSOR_V1_` keys.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("foo", 7);
      fbb.Map("_TENSOR_V1_foo", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Int(42); });
      });
      fbb.Map("_TENSOR_V1_", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Int(1); });
      });
    });
    fbb.Finish();

    tflite::BuiltinOptions2Union opts_union;
    tflite::StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_EQ(dict.getValue().size(), 1);
  }

  // 4. Empty FlexBuffer map keys are rejected before NamedAttribute creation.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Int("", 1); });
    fbb.Finish();

    tflite::BuiltinOptionsUnion opts_union;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptionsToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "tfl.quant_spec"), nullptr);
  }
}

TEST(FlatBufferOperatorReadersTest, HandlesMismatchedVectorSizesAndBadEnums) {
  mlir::MLIRContext context;
  context.loadDialect<tfl::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // StablehloSliceOptions with mismatched vector lengths.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloSliceOptionsT opts;
    opts.start_indices = {0, 1};
    opts.limit_indices = {1};
    opts.strides = {1, 1, 1};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(attrs.size(), 3);
  }

  // StablehloPadOptions with mismatched vector lengths.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloPadOptionsT opts;
    opts.edge_padding_low = {1, 2};
    opts.edge_padding_high = {1};
    opts.interior_padding = {};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(attrs.size(), 3);
  }

  // StablehloConvolutionOptions with odd padding size and invalid precision
  // entry (must omit precision_config rather than dropping index 0 and shifting
  // HIGHEST to index 0).
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloConvolutionOptionsT opts;
    opts.padding = {1, 2, 3};
    opts.precision_config = {static_cast<tflite::StablehloPrecisionConfig>(99),
                             tflite::StablehloPrecisionConfig_HIGHEST};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "padding"), nullptr);
    EXPECT_EQ(FindAttr(attrs, "precision_config"), nullptr);
    EXPECT_NE(FindAttr(attrs, "window_strides"), nullptr);
  }

  // StablehloDotGeneralOptions with valid vs invalid precision_config.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloDotGeneralOptionsT opts;
    opts.precision_config = {static_cast<tflite::StablehloPrecisionConfig>(99),
                             tflite::StablehloPrecisionConfig_HIGHEST};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "precision_config"), nullptr);
  }
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloDotGeneralOptionsT opts;
    opts.precision_config = {tflite::StablehloPrecisionConfig_DEFAULT,
                             tflite::StablehloPrecisionConfig_HIGHEST};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto precision = mlir::dyn_cast_or_null<mlir::vhlo::ArrayV1Attr>(
        FindAttr(attrs, "precision_config"));
    ASSERT_NE(precision, nullptr);
    EXPECT_EQ(precision.getValue().size(), 2);
  }

  // StablehloCompareOptions with invalid enum values.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloCompareOptionsT opts;
    opts.comparison_direction =
        static_cast<tflite::StablehloComparisonDirection>(99);
    opts.compare_type = static_cast<tflite::StablehloComparisonType>(99);
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_TRUE(attrs.empty());
  }

  // StablehloRngBitGeneratorOptions with invalid enum value falls back cleanly.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloRngBitGeneratorOptionsT opts;
    opts.algorithm = static_cast<tflite::RngAlgorithm>(99);
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto alg = mlir::dyn_cast_or_null<mlir::vhlo::RngAlgorithmV1Attr>(
        FindAttr(attrs, "rng_algorithm"));
    ASSERT_NE(alg, nullptr);
    EXPECT_EQ(alg.getValue(), mlir::vhlo::RngAlgorithmV1::DEFAULT);
  }

  // StablehloReduceWindowOptions with odd padding omits padding cleanly.
  {
    tflite::BuiltinOptions2Union opts_union;
    tflite::StablehloReduceWindowOptionsT opts;
    opts.padding = {1, 2, 3};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "padding"), nullptr);
  }

  // LSTMOptions with invalid kernel_type enum falls back cleanly.
  {
    tflite::BuiltinOptionsUnion opts_union;
    tflite::LSTMOptionsT opts;
    opts.kernel_type = static_cast<tflite::LSTMKernelType>(99);
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptionsToAttributes(opts_union, builder, attrs);
    auto kernel_type = mlir::dyn_cast_or_null<tfl::LSTMKernelTypeAttr>(
        FindAttr(attrs, "kernel_type"));
    ASSERT_NE(kernel_type, nullptr);
    EXPECT_EQ(kernel_type.getValue(), tfl::LSTMKernelType::FULL);
  }
}

TEST(FlatBufferOperatorReadersTest, DecodesValidFlexBuffersInOptions) {
  mlir::MLIRContext context;
  context.loadDialect<tfl::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // Valid FullyConnectedOptions.quant_spec map.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.String("spec", "int4_drq");
      fbb.Bool("flag", true);
      fbb.Int("bits", 4);
      fbb.Float("scale", 1.5f);
    });
    fbb.Finish();

    tflite::BuiltinOptionsUnion opts_union;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptionsToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
        FindAttr(attrs, "tfl.quant_spec"));
    ASSERT_NE(dict, nullptr);
    EXPECT_EQ(dict.size(), 4);
  }

  // Valid StableHLOCompositeOptions with _TENSOR_V1_ maps (INT32, INT64,
  // FLOAT32) and scalar attrs.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("k", 7);
      fbb.Map("_TENSOR_V1_weights", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(2); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(10);
          fbb.Int(20);
        });
      });
      fbb.Map("_TENSOR_V1_indices", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_INT64);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Int(int64_t{1} << 40); });
      });
      fbb.Map("_TENSOR_V1_scales", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", tflite::TensorType_FLOAT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Float(0.25f); });
      });
    });
    fbb.Finish();

    tflite::BuiltinOptions2Union opts_union;
    tflite::StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_EQ(dict.getValue().size(), 4);
    int tensor_attr_count = 0;
    for (const auto& [k, v] : dict.getValue()) {
      auto k_str = mlir::dyn_cast<mlir::vhlo::StringV1Attr>(k);
      if (k_str &&
          (k_str.getValue() == "weights" || k_str.getValue() == "indices" ||
           k_str.getValue() == "scales")) {
        EXPECT_TRUE(mlir::isa<mlir::vhlo::TensorV1Attr>(v));
        ++tensor_attr_count;
      }
    }
    EXPECT_EQ(tensor_attr_count, 3);
  }
}

// Encodes `values` as little-endian IEEE 754 float16 bytes.
std::vector<uint8_t> EncodeFloat16(const std::vector<float>& values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint16_t));
  for (float value : values) {
    const Eigen::half h(value);
    const uint16_t bits = Eigen::numext::bit_cast<uint16_t>(h);
    bytes.push_back(static_cast<uint8_t>(bits & 0xff));
    bytes.push_back(static_cast<uint8_t>((bits >> 8) & 0xff));
  }
  return bytes;
}

// Encodes `values` as little-endian int32 bytes.
std::vector<uint8_t> EncodeInt32(const std::vector<int32_t>& values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint32_t));
  for (int32_t value : values) {
    const uint32_t bits = static_cast<uint32_t>(value);
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      bytes.push_back(static_cast<uint8_t>((bits >> (byte_idx * 8)) & 0xff));
    }
  }
  return bytes;
}

bool HasNonNegativeDims(const std::vector<int32_t>& shape) {
  for (int32_t dim : shape) {
    if (dim < 0) return false;
  }
  return true;
}

int64_t NumElements(const std::vector<int32_t>& shape) {
  int64_t count = 1;
  for (int32_t dim : shape) {
    count *= dim;
  }
  return count;
}

// Allocates a valid packed integer buffer for `type` and `shape`.
std::vector<uint8_t> MakeFilledIntBuffer(tflite::TensorType type,
                                         const std::vector<int32_t>& shape) {
  const int64_t elems = NumElements(shape);
  size_t num_bytes = 0;
  switch (type) {
    case tflite::TensorType_INT2:
      num_bytes = static_cast<size_t>((elems + 3) / 4);
      break;
    case tflite::TensorType_INT4:
    case tflite::TensorType_UINT4:
      num_bytes = static_cast<size_t>((elems + 1) / 2);
      break;
    case tflite::TensorType_INT8:
      num_bytes = static_cast<size_t>(elems);
      break;
    default:
      ABSL_LOG(FATAL) << "Unsupported integer tensor type: "
                      << static_cast<int>(type);
  }
  return std::vector<uint8_t>(num_bytes, 0x11);
}

uint32_t AddBuffer(tflite::ModelT& model, std::vector<uint8_t> data) {
  const uint32_t idx = static_cast<uint32_t>(model.buffers.size());
  auto buf = std::make_unique<tflite::BufferT>();
  buf->data = std::move(data);
  model.buffers.push_back(std::move(buf));
  return idx;
}

struct BufferOffsetOverride {
  uint64_t offset = 0;
  uint64_t size = 0;
};

uint32_t AddOffsetBuffer(tflite::ModelT& model, BufferOffsetOverride range) {
  const uint32_t idx = static_cast<uint32_t>(model.buffers.size());
  auto buf = std::make_unique<tflite::BufferT>();
  buf->offset = range.offset;
  buf->size = range.size;
  model.buffers.push_back(std::move(buf));
  return idx;
}

std::unique_ptr<tflite::OperatorCodeT> MakeOpCode(
    tflite::BuiltinOperator code, int32_t version = 1,
    std::string custom_code = "") {
  auto op_code = std::make_unique<tflite::OperatorCodeT>();
  op_code->deprecated_builtin_code = static_cast<int8_t>(code);
  op_code->builtin_code = code;
  op_code->version = version;
  op_code->custom_code = std::move(custom_code);
  return op_code;
}

std::unique_ptr<tflite::TensorT> MakeTensor(std::string name,
                                            tflite::TensorType type,
                                            std::vector<int32_t> shape,
                                            uint32_t buffer = 0,
                                            bool has_rank = true) {
  auto tensor = std::make_unique<tflite::TensorT>();
  tensor->name = std::move(name);
  tensor->type = type;
  tensor->shape = std::move(shape);
  tensor->buffer = buffer;
  tensor->has_rank = has_rank;
  return tensor;
}

std::unique_ptr<tflite::QuantizationParametersT> MakeBlockwiseQuant(
    int32_t scales_idx, int32_t zero_points_idx, int32_t block_size,
    std::vector<int32_t> block_shape = {},
    bool add_stale_affine_params = false) {
  auto quant = std::make_unique<tflite::QuantizationParametersT>();
  if (add_stale_affine_params) {
    quant->scale = {0.25f};
    quant->zero_point = {3};
  }
  tflite::BlockwiseQuantizationT blockwise;
  blockwise.scales = scales_idx;
  blockwise.zero_points = zero_points_idx;
  blockwise.block_size = block_size;
  blockwise.block_shape = std::move(block_shape);
  quant->details.Set(std::move(blockwise));
  return quant;
}

std::vector<float> ResolveScalesValues(const std::vector<int32_t>& scales_shape,
                                       const std::vector<float>& values) {
  if (!values.empty()) return values;
  return std::vector<float>(static_cast<size_t>(NumElements(scales_shape)),
                            0.5f);
}

struct BlockwiseConstModelSpec {
  std::vector<int32_t> weight_shape;
  std::vector<int32_t> weight_shape_signature;
  tflite::TensorType weight_type = tflite::TensorType_INT4;
  std::optional<std::vector<uint8_t>> weight_buffer_override;
  std::vector<int32_t> scales_shape;
  std::vector<float> scales_values;
  std::optional<BufferOffsetOverride> scales_buffer_offset;
  std::vector<int32_t> zero_points_shape;
  std::vector<int32_t> zero_points_values;
  int32_t block_size = 64;
  std::vector<int32_t> block_shape;
  bool is_variable = false;
  bool is_sparse = false;
  bool add_stale_affine_params = false;
  bool use_fully_connected = false;
  bool use_external_buffer = false;
  bool direct_subgraph_output = false;
};

// Builds a TFLite model containing a blockwise-quantized constant tensor
// configured by `spec` (either consumed by Dequantize/FullyConnected or
// returned directly as the subgraph output).
std::string BuildBlockwiseConstModel(const BlockwiseConstModelSpec& spec) {
  tflite::ModelT model;
  model.version = 3;
  // Buffer 0 is the sentinel empty buffer.
  model.buffers.push_back(std::make_unique<tflite::BufferT>());

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  subgraph->name = "main";

  const std::vector<int32_t>& effective_weight_shape =
      (!spec.weight_shape_signature.empty() &&
       HasNonNegativeDims(spec.weight_shape_signature))
          ? spec.weight_shape_signature
          : spec.weight_shape;

  int32_t input_tensor_idx = -1;
  if (spec.use_fully_connected) {
    input_tensor_idx = static_cast<int32_t>(subgraph->tensors.size());
    subgraph->tensors.push_back(MakeTensor("input", tflite::TensorType_FLOAT32,
                                           {1, effective_weight_shape.back()}));
  }

  const int32_t scales_tensor_idx =
      static_cast<int32_t>(subgraph->tensors.size());
  const uint32_t scales_buffer_idx =
      spec.scales_buffer_offset.has_value()
          ? AddOffsetBuffer(model, *spec.scales_buffer_offset)
          : AddBuffer(model, EncodeFloat16(ResolveScalesValues(
                                 spec.scales_shape, spec.scales_values)));
  subgraph->tensors.push_back(MakeTensor("weight_scales",
                                         tflite::TensorType_FLOAT16,
                                         spec.scales_shape, scales_buffer_idx));

  int32_t zero_points_tensor_idx = -1;
  if (!spec.zero_points_shape.empty()) {
    zero_points_tensor_idx = static_cast<int32_t>(subgraph->tensors.size());
    subgraph->tensors.push_back(MakeTensor(
        "weight_zero_points", tflite::TensorType_INT32, spec.zero_points_shape,
        AddBuffer(model, EncodeInt32(spec.zero_points_values))));
  }

  const int32_t weight_tensor_idx =
      static_cast<int32_t>(subgraph->tensors.size());
  uint32_t weight_buffer_idx = 0;
  if (spec.weight_buffer_override.has_value()) {
    weight_buffer_idx = AddBuffer(model, *spec.weight_buffer_override);
  } else if (!spec.is_variable && !spec.use_external_buffer) {
    weight_buffer_idx = AddBuffer(
        model, MakeFilledIntBuffer(spec.weight_type, effective_weight_shape));
  }
  auto weight = MakeTensor("weight", spec.weight_type, spec.weight_shape,
                           weight_buffer_idx);
  weight->shape_signature = spec.weight_shape_signature;
  weight->is_variable = spec.is_variable;
  if (spec.is_sparse) {
    weight->sparsity = std::make_unique<tflite::SparsityParametersT>();
  }
  if (spec.use_external_buffer) {
    auto group = std::make_unique<tflite::ExternalBufferGroupT>();
    group->name = "weights.bin";
    model.external_buffer_groups.push_back(std::move(group));

    auto ext_buf = std::make_unique<tflite::ExternalBufferT>();
    ext_buf->id = 1;
    ext_buf->group = 0;
    ext_buf->offset = 64;
    ext_buf->length = 128;
    ext_buf->packing = "none";
    model.external_buffers.push_back(std::move(ext_buf));
    weight->external_buffer = 1;
  }
  weight->quantization = MakeBlockwiseQuant(
      scales_tensor_idx, zero_points_tensor_idx, spec.block_size,
      spec.block_shape, spec.add_stale_affine_params);
  subgraph->tensors.push_back(std::move(weight));

  if (spec.direct_subgraph_output) {
    subgraph->outputs = {weight_tensor_idx};
    model.subgraphs.push_back(std::move(subgraph));
    return SerializeModel(model);
  }

  model.operator_codes.push_back(
      spec.use_fully_connected
          ? MakeOpCode(tflite::BuiltinOperator_FULLY_CONNECTED, /*version=*/6)
          : MakeOpCode(tflite::BuiltinOperator_DEQUANTIZE, /*version=*/1));

  const int32_t output_tensor_idx =
      static_cast<int32_t>(subgraph->tensors.size());
  std::vector<int32_t> output_shape =
      spec.use_fully_connected
          ? std::vector<int32_t>{1, effective_weight_shape.front()}
          : effective_weight_shape;
  subgraph->tensors.push_back(MakeTensor("output", tflite::TensorType_FLOAT32,
                                         std::move(output_shape)));

  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  if (spec.use_fully_connected) {
    op->inputs = {input_tensor_idx, weight_tensor_idx, -1};
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.asymmetric_quantize_inputs = true;
    op->builtin_options.Set(std::move(fc_opts));
    subgraph->inputs = {input_tensor_idx};
  } else {
    op->inputs = {weight_tensor_idx};
  }
  op->outputs = {output_tensor_idx};
  subgraph->operators.push_back(std::move(op));
  subgraph->outputs = {output_tensor_idx};

  model.subgraphs.push_back(std::move(subgraph));
  return SerializeModel(model);
}

struct FunctionIoModelSpec {
  std::vector<int32_t> tensor_shape;
  std::vector<int32_t> tensor_shape_signature;
  bool has_rank = true;
  std::vector<int32_t> scales_shape;
  std::vector<float> scales_values;
  int32_t block_size = 64;
  std::vector<int32_t> block_shape;
};

// Builds a model with a single custom pass-through op whose input and output
// tensors share the blockwise quantization settings in `spec`.
std::string BuildBlockwiseFunctionIoModel(const FunctionIoModelSpec& spec) {
  tflite::ModelT model;
  model.version = 3;
  model.buffers.push_back(std::make_unique<tflite::BufferT>());
  const uint32_t scales_buf_idx =
      AddBuffer(model, EncodeFloat16(ResolveScalesValues(spec.scales_shape,
                                                         spec.scales_values)));
  model.operator_codes.push_back(MakeOpCode(tflite::BuiltinOperator_CUSTOM,
                                            /*version=*/1,
                                            "test.blockwise_identity"));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  subgraph->name = "main";
  subgraph->tensors.push_back(MakeTensor("scales", tflite::TensorType_FLOAT16,
                                         spec.scales_shape, scales_buf_idx));

  auto make_io_tensor = [&](std::string name) {
    auto tensor = MakeTensor(std::move(name), tflite::TensorType_INT4,
                             spec.tensor_shape, /*buffer=*/0, spec.has_rank);
    tensor->shape_signature = spec.tensor_shape_signature;
    tensor->quantization = MakeBlockwiseQuant(
        /*scales_idx=*/0, /*zero_points_idx=*/-1, spec.block_size,
        spec.block_shape);
    return tensor;
  };
  subgraph->tensors.push_back(make_io_tensor("arg0"));
  subgraph->tensors.push_back(make_io_tensor("out0"));

  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  op->inputs = {1};
  op->outputs = {2};
  subgraph->operators.push_back(std::move(op));
  subgraph->inputs = {1};
  subgraph->outputs = {2};
  model.subgraphs.push_back(std::move(subgraph));
  return SerializeModel(model);
}

struct ImportResult {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  absl::Status status;
};

// Imports `flatbuffer` into MLIR and runs `mlir::verify` on success, returning
// the captured diagnostics status alongside the owning module.
ImportResult ImportBlockwiseModel(const std::string& flatbuffer,
                                  mlir::MLIRContext& context,
                                  bool use_external_constant = false) {
  tfl::DiagnosticStatusHandler diag_handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      FlatBufferToMlir(flatbuffer, &context, mlir::UnknownLoc::get(&context),
                       use_external_constant);
  if (module && mlir::failed(mlir::verify(*module))) {
    return {nullptr, diag_handler.ConsumeStatus()};
  }
  return {std::move(module), diag_handler.ConsumeStatus()};
}

struct BlockwiseTypeParts {
  mlir::RankedTensorType ranked_type = nullptr;
  tfl::BlockwiseQuantType quant_type = nullptr;
};

BlockwiseTypeParts ExtractBlockwiseType(mlir::Type type) {
  if (!type) return {};
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!ranked) return {};
  return {ranked,
          mlir::dyn_cast<tfl::BlockwiseQuantType>(ranked.getElementType())};
}

std::vector<float> ExtractFloatValues(mlir::ElementsAttr attr) {
  std::vector<float> result;
  for (const llvm::APFloat& val : attr.getValues<llvm::APFloat>()) {
    result.push_back(val.convertToFloat());
  }
  return result;
}

std::vector<int64_t> ExtractIntValues(mlir::ElementsAttr attr) {
  std::vector<int64_t> result;
  for (const llvm::APInt& val : attr.getValues<llvm::APInt>()) {
    result.push_back(val.getSExtValue());
  }
  return result;
}

mlir::FunctionType GetMainFunctionType(mlir::ModuleOp module) {
  mlir::func::FuncOp main_fn = module.lookupSymbol<mlir::func::FuncOp>("main");
  return main_fn ? main_fn.getFunctionType() : nullptr;
}

// Finds the sole op of type `OpT` in `@main`, or returns nullptr if zero or
// more than one match exists.
template <typename OpT>
OpT FindSingleOp(mlir::ModuleOp module) {
  mlir::func::FuncOp main_fn = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main_fn) return nullptr;
  OpT found = nullptr;
  int count = 0;
  main_fn.walk([&](OpT op) {
    found = op;
    ++count;
  });
  return count == 1 ? found : nullptr;
}

template <typename OpT>
BlockwiseTypeParts FindSingleOpBlockwiseType(mlir::ModuleOp module) {
  OpT op = FindSingleOp<OpT>(module);
  return op ? ExtractBlockwiseType(op.getResult().getType())
            : BlockwiseTypeParts{};
}

struct BlockwiseShapeCase {
  std::string name;
  BlockwiseConstModelSpec spec;
  std::vector<int64_t> expected_tensor_shape;
  std::vector<int64_t> expected_block_shape;
  std::vector<int64_t> expected_scales_shape;
  bool expected_unsigned = false;
};

class FlatBufferImportBlockwiseShapeTest
    : public ::testing::TestWithParam<BlockwiseShapeCase> {};

TEST_P(FlatBufferImportBlockwiseShapeTest, ImportsExpectedBlockwiseType) {
  const BlockwiseShapeCase& param = GetParam();
  mlir::MLIRContext context;
  ImportResult imported =
      ImportBlockwiseModel(BuildBlockwiseConstModel(param.spec), context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<tfl::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  if (!param.expected_tensor_shape.empty()) {
    EXPECT_THAT(parts.ranked_type.getShape(),
                ElementsAreArray(param.expected_tensor_shape));
  }
  if (param.expected_unsigned) {
    EXPECT_TRUE(parts.quant_type.getStorageType().isUnsignedInteger(4));
  } else {
    EXPECT_TRUE(parts.quant_type.getStorageType().isSignlessInteger(4));
  }
  EXPECT_THAT(parts.quant_type.getBlockShape(),
              ElementsAreArray(param.expected_block_shape));
  EXPECT_THAT(parts.quant_type.getScales().getShapedType().getShape(),
              ElementsAreArray(param.expected_scales_shape));
}

INSTANTIATE_TEST_SUITE_P(
    BlockwiseShapes, FlatBufferImportBlockwiseShapeTest,
    ::testing::Values(
        BlockwiseShapeCase{
            .name = "Uint4Storage",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = tflite::TensorType_UINT4,
                     .scales_shape = {2, 2},
                     .block_size = 64},
            .expected_block_shape = {1, 64},
            .expected_scales_shape = {2, 2},
            .expected_unsigned = true,
        },
        BlockwiseShapeCase{
            .name = "ShapeSignatureAlignedWithScales",
            .spec = {.weight_shape = {2, 128},
                     .weight_shape_signature = {4, 128},
                     .weight_type = tflite::TensorType_INT4,
                     .scales_shape = {4, 2},
                     .block_size = 64},
            .expected_tensor_shape = {4, 128},
            .expected_block_shape = {1, 64},
            .expected_scales_shape = {4, 2},
        },
        BlockwiseShapeCase{
            .name = "PrecedenceOverStaleAffineFields",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = tflite::TensorType_INT4,
                     .scales_shape = {2, 2},
                     .block_size = 64,
                     .add_stale_affine_params = true},
            .expected_block_shape = {1, 64},
            .expected_scales_shape = {2, 2},
        }),
    [](const ::testing::TestParamInfo<BlockwiseShapeCase>& info) {
      return info.param.name;
    });

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseInt4Constant) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = tflite::TensorType_INT4,
                                .scales_shape = {2, 2},
                                .scales_values = {0.5f, 1.0f, 1.5f, 2.0f},
                                .block_size = 64,
                                .use_fully_connected = true}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<tfl::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.ranked_type.getShape(), ElementsAre(2, 128));
  EXPECT_TRUE(parts.quant_type.getStorageType().isSignlessInteger(4));
  EXPECT_TRUE(parts.quant_type.getExpressedType().isF32());
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_TRUE(parts.quant_type.getScales().getElementType().isF16());
  EXPECT_THAT(parts.quant_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 2));
  EXPECT_THAT(ExtractFloatValues(parts.quant_type.getScales()),
              Pointwise(FloatNear(1e-3f), {0.5f, 1.0f, 1.5f, 2.0f}));
  EXPECT_EQ(parts.quant_type.getZeroPoints(), nullptr);
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1BlockwiseInt2ConstantWithZeroPoints) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 64},
                                .weight_type = tflite::TensorType_INT2,
                                .scales_shape = {2, 1},
                                .scales_values = {0.25f, 0.75f},
                                .zero_points_shape = {1, 1},
                                .zero_points_values = {-1},
                                .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<tfl::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_TRUE(parts.quant_type.getStorageType().isSignlessInteger(2));
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_TRUE(parts.quant_type.getScales().getElementType().isF16());
  EXPECT_THAT(ExtractFloatValues(parts.quant_type.getScales()),
              Pointwise(FloatNear(1e-3f), {0.25f, 0.75f}));
  ASSERT_NE(parts.quant_type.getZeroPoints(), nullptr);
  EXPECT_THAT(parts.quant_type.getZeroPoints().getShapedType().getShape(),
              ElementsAre(1, 1));
  EXPECT_THAT(ExtractIntValues(parts.quant_type.getZeroPoints()),
              ElementsAre(-1));
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1Flattened1DScalesWithFullZeroPoints) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = tflite::TensorType_INT4,
                                .scales_shape = {4},
                                .scales_values = {0.25f, 0.5f, 1.0f, 1.5f},
                                .zero_points_shape = {4},
                                .zero_points_values = {-2, -1, 0, 1},
                                .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<tfl::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_THAT(parts.quant_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 2));
  EXPECT_THAT(ExtractFloatValues(parts.quant_type.getScales()),
              Pointwise(FloatNear(1e-3f), {0.25f, 0.5f, 1.0f, 1.5f}));
  ASSERT_NE(parts.quant_type.getZeroPoints(), nullptr);
  EXPECT_THAT(parts.quant_type.getZeroPoints().getShapedType().getShape(),
              ElementsAre(2, 2));
  EXPECT_THAT(ExtractIntValues(parts.quant_type.getZeroPoints()),
              ElementsAre(-2, -1, 0, 1));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseFunctionIoAndOpOutput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {2, 64},
                                     .scales_shape = {2, 1},
                                     .scales_values = {0.5f, 1.0f},
                                     .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::FunctionType func_type = GetMainFunctionType(*imported.module);
  ASSERT_NE(func_type, nullptr);
  ASSERT_EQ(func_type.getNumInputs(), 1);
  ASSERT_EQ(func_type.getNumResults(), 1);

  BlockwiseTypeParts in_parts = ExtractBlockwiseType(func_type.getInput(0));
  ASSERT_NE(in_parts.quant_type, nullptr);
  EXPECT_THAT(in_parts.quant_type.getBlockShape(), ElementsAre(1, 64));

  BlockwiseTypeParts out_parts = ExtractBlockwiseType(func_type.getResult(0));
  ASSERT_NE(out_parts.quant_type, nullptr);
  EXPECT_THAT(out_parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1NonConstantFromShapeSignatureWithEmptyShape) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {},
                                     .tensor_shape_signature = {2, 128},
                                     .has_rank = false,
                                     .scales_shape = {2, 2},
                                     .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::FunctionType func_type = GetMainFunctionType(*imported.module);
  ASSERT_NE(func_type, nullptr);
  ASSERT_EQ(func_type.getNumInputs(), 1);
  BlockwiseTypeParts in_parts = ExtractBlockwiseType(func_type.getInput(0));
  ASSERT_NE(in_parts.quant_type, nullptr);
  EXPECT_THAT(in_parts.ranked_type.getShape(), ElementsAre(2, 128));
  EXPECT_THAT(in_parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV2BlockwiseDynamicFunctionIo) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {1, -1},
                                     .scales_shape = {1, 2},
                                     .block_size = 0,
                                     .block_shape = {1, 64}}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::FunctionType func_type = GetMainFunctionType(*imported.module);
  ASSERT_NE(func_type, nullptr);
  ASSERT_EQ(func_type.getNumInputs(), 1);
  BlockwiseTypeParts in_parts = ExtractBlockwiseType(func_type.getInput(0));
  ASSERT_NE(in_parts.quant_type, nullptr);
  EXPECT_THAT(in_parts.ranked_type.getShape(),
              ElementsAre(1, mlir::ShapedType::kDynamic));
  EXPECT_THAT(in_parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseExternalConstant) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = tflite::TensorType_INT4,
                                .scales_shape = {2, 2},
                                .block_size = 64}),
      context, /*use_external_constant=*/true);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<tfl::ExternalConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseExternalBufferConstant) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = tflite::TensorType_INT4,
                                .scales_shape = {2, 2},
                                .scales_values = {0.5f, 1.0f, 1.5f, 2.0f},
                                .block_size = 64,
                                .use_external_buffer = true}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  tfl::ExternalConstOp ext_const =
      FindSingleOp<tfl::ExternalConstOp>(*imported.module);
  ASSERT_NE(ext_const, nullptr);
  ASSERT_TRUE(ext_const.getExternalBuffer().has_value());
  EXPECT_EQ(ext_const.getExternalBuffer()->getGroupName().getValue(),
            "weights.bin");
  BlockwiseTypeParts parts =
      ExtractBlockwiseType(ext_const.getResult().getType());
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1BlockwiseDirectConstantSubgraphOutput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 64},
                                .weight_type = tflite::TensorType_INT4,
                                .scales_shape = {2, 1},
                                .scales_values = {0.5f, 1.0f},
                                .block_size = 64,
                                .direct_subgraph_output = true}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<tfl::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

struct BlockwiseRejectCase {
  std::string name;
  BlockwiseConstModelSpec spec;
  std::string expected_error;
};

class FlatBufferImportBlockwiseRejectTest
    : public ::testing::TestWithParam<BlockwiseRejectCase> {};

TEST_P(FlatBufferImportBlockwiseRejectTest, RejectsInvalidModel) {
  const BlockwiseRejectCase& param = GetParam();
  mlir::MLIRContext context;
  ImportResult imported =
      ImportBlockwiseModel(BuildBlockwiseConstModel(param.spec), context);
  EXPECT_EQ(imported.module.get(), nullptr);
  EXPECT_THAT(imported.status, StatusIs(absl::StatusCode::kUnknown,
                                        HasSubstr(param.expected_error)));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidBlockwiseModels, FlatBufferImportBlockwiseRejectTest,
    ::testing::Values(
        BlockwiseRejectCase{
            .name = "ZeroBlockSize",
            .spec = {.weight_shape = {2, 128},
                     .scales_shape = {2, 2},
                     .block_size = 0},
            .expected_error = "positive block_size",
        },
        BlockwiseRejectCase{
            .name = "BlockwiseVariableTensor",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = tflite::TensorType_INT8,
                     .scales_shape = {2, 2},
                     .block_size = 64,
                     .is_variable = true},
            .expected_error = "requires subgraph context",
        },
        BlockwiseRejectCase{
            .name = "SparseV1Constant",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = tflite::TensorType_INT8,
                     .scales_shape = {2, 2},
                     .block_size = 64,
                     .is_sparse = true},
            .expected_error = "requires subgraph context",
        },
        BlockwiseRejectCase{
            .name = "ShapeSignatureRankMismatch",
            .spec = {.weight_shape = {2, 128},
                     .weight_shape_signature = {4, 64, 1},
                     .scales_shape = {2, 2},
                     .block_size = 64},
            .expected_error = "scales rank (2) must match tensor rank (3)",
        },
        BlockwiseRejectCase{
            .name = "V1DynamicConstantShapeSignature",
            .spec = {.weight_shape = {1, 128},
                     .weight_shape_signature = {1, -1},
                     .scales_shape = {1, 2},
                     .block_size = 64},
            .expected_error = "must be statically shaped",
        },
        BlockwiseRejectCase{
            .name = "V2DynamicConstantShapeSignature",
            .spec = {.weight_shape = {1, 128},
                     .weight_shape_signature = {1, -1},
                     .scales_shape = {1, 2},
                     .block_size = 0,
                     .block_shape = {1, 64}},
            .expected_error = "must be statically shaped",
        },
        BlockwiseRejectCase{
            .name = "ConstantBufferSizeMismatch",
            .spec = {.weight_shape = {2, 128},
                     .weight_buffer_override = std::vector<uint8_t>(10, 0x11),
                     .scales_shape = {2, 2},
                     .block_size = 64},
            .expected_error =
                "constant buffer size (10 bytes) does not match expected size "
                "(128 bytes)",
        },
        BlockwiseRejectCase{
            .name = "OutOfBoundsScalesBufferOffset",
            .spec = {.weight_shape = {2, 128},
                     .scales_shape = {2, 2},
                     .scales_buffer_offset = BufferOffsetOverride{
                         .offset = 1000000, .size = 8},
                     .block_size = 64},
            .expected_error = "out of the model bounds",
        }),
    [](const ::testing::TestParamInfo<BlockwiseRejectCase>& info) {
      return info.param.name;
    });

TEST(FlatBufferImportBlockwiseTest, RejectsV1DynamicFunctionInput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {1, 128},
                                     .tensor_shape_signature = {1, -1},
                                     .scales_shape = {1, 2},
                                     .block_size = 64}),
      context);
  EXPECT_EQ(imported.module.get(), nullptr);
  EXPECT_THAT(imported.status,
              StatusIs(absl::StatusCode::kUnknown,
                       HasSubstr("requires positive tensor and scales")));
}

TEST(FlatBufferImportBlockwiseTest, RejectsUnrankedBlockwiseFunctionInput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {},
                                     .tensor_shape_signature = {},
                                     .has_rank = false,
                                     .scales_shape = {2, 2},
                                     .block_size = 64}),
      context);
  EXPECT_EQ(imported.module.get(), nullptr);
  EXPECT_THAT(imported.status, StatusIs(absl::StatusCode::kUnknown,
                                        HasSubstr("must be ranked")));
}

}  // namespace
}  // namespace mlir::litert_compiler
