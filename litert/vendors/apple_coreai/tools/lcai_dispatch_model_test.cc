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

#include "litert/vendors/apple_coreai/tools/lcai_dispatch_model.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/build_stamp.h"
#include "litert/core/dispatch_op_schema.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/test/matchers.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/tools/lcai_test_util.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai {
namespace {

using ::litert::apple_coreai::lcai_testing::BuildLcaiContainer;
using ::litert::apple_coreai::lcai_testing::Float32Port;
using ::litert::apple_coreai::lcai_testing::LcaiTestFile;
using ::litert::internal::DispatchOpOptions;
using ::litert::internal::GetDispatchOpOptions;
using ::litert::internal::LoadModelFromBuffer;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::SizeIs;

const std::vector<LcaiTestFile>& BundleFiles() {
  static const auto* files = new std::vector<LcaiTestFile>{
      {"main.mlirb", "MLIR bytecode"},
      {"weights/w.bin", "abc"},
  };
  return *files;
}

LcaiPortSpec Port(std::string name, std::vector<int64_t> shape,
                  schema::LcaiElementType type) {
  return LcaiPortSpec{std::move(name), std::move(shape), type};
}

// A serialized dispatch model together with the IR loaded from it. The IR
// references the serialized bytes, which therefore live as long as `model`.
struct LoadedModel {
  OwningBufferRef<uint8_t> serialized;
  std::unique_ptr<LiteRtModelT> model;
};

Expected<LoadedModel> BuildAndLoad(absl::Span<const uint8_t> lcai) {
  LITERT_ASSIGN_OR_RETURN(OwningBufferRef<uint8_t> serialized,
                          BuildDispatchModelFromLcai(lcai));
  LITERT_ASSIGN_OR_RETURN(std::unique_ptr<LiteRtModelT> model,
                          LoadModelFromBuffer(BufferRef<uint8_t>(
                              serialized.Data(), serialized.Size())));
  return LoadedModel{std::move(serialized), std::move(model)};
}

void ExpectTensor(const LiteRtTensorT& tensor, absl::string_view name,
                  LiteRtElementType element_type,
                  const std::vector<int32_t>& dims) {
  EXPECT_EQ(tensor.Name(), name);
  auto ranked = tensor.Ranked();
  ASSERT_TRUE(ranked.HasValue()) << name;
  EXPECT_EQ(ranked->element_type, element_type) << name;
  EXPECT_THAT(
      absl::MakeConstSpan(ranked->layout.dimensions, ranked->layout.rank),
      ElementsAreArray(dims))
      << name;
}

void ExpectError(const Expected<OwningBufferRef<uint8_t>>& result,
                 LiteRtStatus status, absl::string_view message) {
  ASSERT_FALSE(result.HasValue());
  EXPECT_EQ(result.Error().Status(), status);
  EXPECT_THAT(result.Error().Message(), HasSubstr(message));
}

TEST(LcaiDispatchModelTest, SingleFunctionLayout) {
  const std::vector<LcaiFunctionSpec> functions = {
      LcaiFunctionSpec{
          "main",
          {Port("x", {1, 2, 3}, schema::LcaiElementType_FLOAT32),
           Port("mask", {4}, schema::LcaiElementType_BOOL)},
          {Port("y", {2}, schema::LcaiElementType_FLOAT16),
           Port("s", {}, schema::LcaiElementType_INT32)},
      },
  };
  const std::vector<uint8_t> lcai =
      BuildLcaiContainer(BundleFiles(), functions);

  LITERT_ASSERT_OK_AND_ASSIGN(LoadedModel loaded, BuildAndLoad(lcai));
  const LiteRtModelT& model = *loaded.model;

  // One subgraph named after the function, whose IO are the ports.
  ASSERT_EQ(model.NumSubgraphs(), 1);
  const LiteRtSubgraphT& subgraph = model.Subgraph(0);
  EXPECT_EQ(subgraph.Name(), "main");
  ASSERT_EQ(subgraph.NumInputs(), 2);
  ASSERT_EQ(subgraph.NumOutputs(), 2);
  ExpectTensor(subgraph.Input(0), "x", kLiteRtElementTypeFloat32, {1, 2, 3});
  ExpectTensor(subgraph.Input(1), "mask", kLiteRtElementTypeBool, {4});
  ExpectTensor(subgraph.Output(0), "y", kLiteRtElementTypeFloat16, {2});
  ExpectTensor(subgraph.Output(1), "s", kLiteRtElementTypeInt32, {});
  EXPECT_THAT(subgraph.Tensors(), SizeIs(4));

  // One signature: key = function name, IO names = port names in port order.
  ASSERT_THAT(model.Signatures(), SizeIs(1));
  const LiteRtSignatureT& signature = *model.Signatures()[0];
  EXPECT_EQ(signature.Key(), "main");
  EXPECT_EQ(&signature.GetSubgraph(), &subgraph);
  EXPECT_THAT(signature.InputNames(), ElementsAre("x", "mask"));
  EXPECT_THAT(signature.OutputNames(), ElementsAre("y", "s"));

  // One custom dispatch op consuming every input and producing every output.
  ASSERT_THAT(subgraph.Ops(), SizeIs(1));
  const LiteRtOpT& op = subgraph.Op(0);
  EXPECT_EQ(op.OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(GetCustomOpCode(model, op),
            std::string(internal::kLiteRtDispatchOpCustomName));
  EXPECT_EQ(op.Inputs(), subgraph.Inputs());
  EXPECT_EQ(op.Outputs(), subgraph.Outputs());
  EXPECT_EQ(subgraph.Output(0).DefiningOp(), &op);
  EXPECT_THAT(subgraph.Input(0).Users(), ElementsAre(&op));

  // The dispatch options locate the LCAI bytes, byte-identical and aligned.
  const DispatchOpOptions options = GetDispatchOpOptions(op.CustomOptions());
  EXPECT_EQ(options.name, "main");
  EXPECT_EQ(options.bytecode_size, lcai.size());
  EXPECT_EQ(options.bytecode_offset % kLcaiAlignment, 0);
  ASSERT_LE(options.bytecode_offset + options.bytecode_size,
            loaded.serialized.Size());
  const uint8_t* embedded = loaded.serialized.Data() + options.bytecode_offset;
  EXPECT_EQ(reinterpret_cast<uintptr_t>(embedded) % kLcaiAlignment, 0);
  EXPECT_EQ(std::memcmp(embedded, lcai.data(), lcai.size()), 0);

  // The embedded container is accepted by the runtime's reader in place.
  LITERT_ASSERT_OK_AND_ASSIGN(
      LcaiContainer container,
      ParseLcaiContainer(absl::MakeConstSpan(embedded, options.bytecode_size)));
  ASSERT_THAT(container.functions, SizeIs(1));
  EXPECT_EQ(container.functions[0].name, "main");
  EXPECT_THAT(container.files, SizeIs(2));

  // Build stamp of the Apple CoreAI dispatch library.
  const auto stamp = GetBuildStamp(model);
  ASSERT_TRUE(stamp.has_value());
  EXPECT_EQ(stamp->soc_manufacturer, kAppleCoreAiSocManufacturer);
  EXPECT_EQ(stamp->soc_model, kAppleCoreAiSocModel);
  EXPECT_TRUE(IsCompiled(model));
}

TEST(LcaiDispatchModelTest, MultipleFunctionsShareOneAsset) {
  const std::vector<LcaiFunctionSpec> functions = {
      LcaiFunctionSpec{
          "zeta", {Float32Port("a", {2})}, {Float32Port("b", {2})}},
      LcaiFunctionSpec{"alpha",
                       {Float32Port("lhs", {3}), Float32Port("rhs", {3})},
                       {Float32Port("prod", {3})}},
      LcaiFunctionSpec{"decode",
                       {},
                       {Port("tokens", {1, 8}, schema::LcaiElementType_INT64)}},
  };
  const std::vector<uint8_t> lcai =
      BuildLcaiContainer(BundleFiles(), functions);

  LITERT_ASSERT_OK_AND_ASSIGN(LoadedModel loaded, BuildAndLoad(lcai));
  const LiteRtModelT& model = *loaded.model;

  ASSERT_EQ(model.NumSubgraphs(), functions.size());
  ASSERT_THAT(model.Signatures(), SizeIs(functions.size()));
  std::optional<DispatchOpOptions> first_options;
  for (size_t i = 0; i < functions.size(); ++i) {
    const LcaiFunctionSpec& function = functions[i];
    const LiteRtSignatureT& signature = *model.Signatures()[i];
    // Manifest order is preserved, and signature i runs subgraph i.
    EXPECT_EQ(signature.Key(), function.name);
    EXPECT_EQ(&signature.GetSubgraph(), &model.Subgraph(i));
    EXPECT_EQ(model.Subgraph(i).Name(), function.name);
    EXPECT_EQ(signature.InputNames().size(), function.inputs.size());
    EXPECT_EQ(signature.OutputNames().size(), function.outputs.size());
    ASSERT_THAT(model.Subgraph(i).Ops(), SizeIs(1));
    const DispatchOpOptions options =
        GetDispatchOpOptions(model.Subgraph(i).Op(0).CustomOptions());
    EXPECT_EQ(options.name, function.name);
    if (!first_options.has_value()) {
      first_options = options;
    }
    // Every dispatch op references the same, single copy of the container.
    EXPECT_EQ(options.bytecode_offset, first_options->bytecode_offset);
    EXPECT_EQ(options.bytecode_size, lcai.size());
  }
  // Nothing but alignment padding and the 128-byte SIMD tail padding added by
  // `SerializeModel` follows the single appended container.
  constexpr size_t kFbTailPadding = 128;
  const size_t end = first_options->bytecode_offset + lcai.size();
  EXPECT_EQ(loaded.serialized.Size(),
            (end + kLcaiAlignment - 1) / kLcaiAlignment * kLcaiAlignment +
                kFbTailPadding);
  EXPECT_EQ(model.Subgraph(2).NumInputs(), 0);
  ExpectTensor(model.Subgraph(2).Output(0), "tokens", kLiteRtElementTypeInt64,
               {1, 8});
}

TEST(LcaiDispatchModelTest, EveryElementTypeMapsToTheMatchingTensorType) {
  const std::vector<std::pair<schema::LcaiElementType, LiteRtElementType>>
      types = {
          {schema::LcaiElementType_FLOAT32, kLiteRtElementTypeFloat32},
          {schema::LcaiElementType_FLOAT16, kLiteRtElementTypeFloat16},
          {schema::LcaiElementType_INT32, kLiteRtElementTypeInt32},
          {schema::LcaiElementType_UINT8, kLiteRtElementTypeUInt8},
          {schema::LcaiElementType_INT64, kLiteRtElementTypeInt64},
          {schema::LcaiElementType_BOOL, kLiteRtElementTypeBool},
          {schema::LcaiElementType_INT16, kLiteRtElementTypeInt16},
          {schema::LcaiElementType_INT8, kLiteRtElementTypeInt8},
          {schema::LcaiElementType_UINT64, kLiteRtElementTypeUInt64},
          {schema::LcaiElementType_UINT32, kLiteRtElementTypeUInt32},
          {schema::LcaiElementType_UINT16, kLiteRtElementTypeUInt16},
          {schema::LcaiElementType_INT4, kLiteRtElementTypeInt4},
          {schema::LcaiElementType_INT2, kLiteRtElementTypeInt2},
      };
  ASSERT_EQ(types.size(), std::size(schema::EnumValuesLcaiElementType()));
  LcaiFunctionSpec function{"main", {}, {}};
  for (size_t i = 0; i < types.size(); ++i) {
    function.inputs.push_back(
        Port("in" + std::to_string(i), {2, 3}, types[i].first));
    function.outputs.push_back(
        Port("out" + std::to_string(i), {4}, types[i].first));
  }
  const std::vector<uint8_t> lcai =
      BuildLcaiContainer(BundleFiles(), std::vector{function});

  LITERT_ASSERT_OK_AND_ASSIGN(LoadedModel loaded, BuildAndLoad(lcai));
  const LiteRtSubgraphT& subgraph = loaded.model->Subgraph(0);
  for (size_t i = 0; i < types.size(); ++i) {
    ExpectTensor(subgraph.Input(i), "in" + std::to_string(i), types[i].second,
                 {2, 3});
    ExpectTensor(subgraph.Output(i), "out" + std::to_string(i), types[i].second,
                 {4});
  }
}

TEST(LcaiDispatchModelTest, PortNamesMayRepeatAcrossDirections) {
  const std::vector<uint8_t> lcai = BuildLcaiContainer(
      BundleFiles(),
      std::vector{LcaiFunctionSpec{
          "main", {Float32Port("x", {1})}, {Float32Port("x", {1})}}});
  LITERT_ASSERT_OK_AND_ASSIGN(LoadedModel loaded, BuildAndLoad(lcai));
  const LiteRtSignatureT& signature = *loaded.model->Signatures()[0];
  EXPECT_THAT(signature.InputNames(), ElementsAre("x"));
  EXPECT_THAT(signature.OutputNames(), ElementsAre("x"));
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtTensor input,
                              signature.FindInputTensor("x"));
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtTensor output,
                              signature.FindOutputTensor("x"));
  EXPECT_NE(input, output);
}

TEST(LcaiDispatchModelTest, AcceptsUnalignedInputAndIsDeterministic) {
  const std::vector<uint8_t> lcai = BuildLcaiContainer(
      BundleFiles(),
      std::vector{LcaiFunctionSpec{
          "main", {Float32Port("x", {2})}, {Float32Port("y", {2})}}});
  std::vector<uint8_t> shifted(lcai.size() + 1);
  std::memcpy(shifted.data() + 1, lcai.data(), lcai.size());
  const absl::Span<const uint8_t> unaligned(shifted.data() + 1, lcai.size());
  ASSERT_NE(reinterpret_cast<uintptr_t>(unaligned.data()) % kLcaiAlignment, 0);

  LITERT_ASSERT_OK_AND_ASSIGN(OwningBufferRef<uint8_t> first,
                              BuildDispatchModelFromLcai(lcai));
  // The model ends with zero padding after the container.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LiteRtModelT> model,
      LoadModelFromBuffer(BufferRef<uint8_t>(first.Data(), first.Size())));
  const DispatchOpOptions options =
      GetDispatchOpOptions(model->Subgraph(0).Op(0).CustomOptions());
  ASSERT_EQ(options.bytecode_size, lcai.size());
  for (size_t i = options.bytecode_offset + lcai.size(); i < first.Size();
       ++i) {
    EXPECT_EQ(first.Data()[i], 0) << i;
  }
  // Repeated conversions, also of an unaligned copy, are byte-identical.
  for (int attempt = 0; attempt < 8; ++attempt) {
    LITERT_ASSERT_OK_AND_ASSIGN(OwningBufferRef<uint8_t> again,
                                BuildDispatchModelFromLcai(unaligned));
    EXPECT_EQ(first.StrView(), again.StrView()) << attempt;
  }
}

TEST(LcaiDispatchModelTest, RejectsEmptyAndMalformedContainers) {
  ExpectError(BuildDispatchModelFromLcai({}), kLiteRtStatusErrorInvalidArgument,
              "empty");

  const std::vector<uint8_t> garbage(64, 0xab);
  EXPECT_THAT(BuildDispatchModelFromLcai(garbage),
              ::testing::litert::IsError(kLiteRtStatusErrorInvalidArgument));

  const std::vector<uint8_t> lcai = BuildLcaiContainer(
      BundleFiles(),
      std::vector{LcaiFunctionSpec{
          "main", {Float32Port("x", {2})}, {Float32Port("y", {2})}}});
  const absl::Span<const uint8_t> truncated(lcai.data(), lcai.size() - 1);
  EXPECT_THAT(BuildDispatchModelFromLcai(truncated),
              ::testing::litert::IsError(kLiteRtStatusErrorInvalidArgument));

  // An element type outside the enumeration is rejected by the reader.
  const std::vector<uint8_t> bad_type = BuildLcaiContainer(
      BundleFiles(),
      std::vector{LcaiFunctionSpec{
          "main",
          {Port("x", {2}, static_cast<schema::LcaiElementType>(5))},
          {Float32Port("y", {2})}}});
  EXPECT_THAT(BuildDispatchModelFromLcai(bad_type),
              ::testing::litert::IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LcaiDispatchModelTest, RejectsContainersWithoutFunctions) {
  ExpectError(BuildDispatchModelFromLcai(
                  BuildLcaiContainer(BundleFiles(), std::nullopt)),
              kLiteRtStatusErrorInvalidArgument, "declares no functions");
  ExpectError(BuildDispatchModelFromLcai(BuildLcaiContainer(
                  BundleFiles(), std::vector<LcaiFunctionSpec>{})),
              kLiteRtStatusErrorInvalidArgument, "declares no functions");
}

TEST(LcaiDispatchModelTest, RejectsFunctionsWithoutOutputs) {
  ExpectError(BuildDispatchModelFromLcai(BuildLcaiContainer(
                  BundleFiles(),
                  std::vector{
                      LcaiFunctionSpec{"ok", {}, {Float32Port("y", {1})}},
                      LcaiFunctionSpec{"sink", {Float32Port("x", {1})}, {}},
                  })),
              kLiteRtStatusErrorInvalidArgument,
              "Function 'sink' has no outputs");
}

TEST(LcaiDispatchModelTest, RejectsPortsTfliteCannotRepresent) {
  ExpectError(
      BuildDispatchModelFromLcai(BuildLcaiContainer(
          BundleFiles(), std::vector{LcaiFunctionSpec{
                             "main",
                             {Float32Port("x", std::vector<int64_t>(9, 1))},
                             {Float32Port("y", {1})}}})),
      kLiteRtStatusErrorInvalidArgument,
      "function \"main\" input \"x\" has rank 9; at most 8 is allowed");
  ExpectError(
      BuildDispatchModelFromLcai(BuildLcaiContainer(
          BundleFiles(), std::vector{LcaiFunctionSpec{
                             "main",
                             {Float32Port("x", {1})},
                             {Float32Port("y", {2, int64_t{1} << 31})}}})),
      kLiteRtStatusErrorInvalidArgument,
      "Function 'main' output 'y' has dimension 1 = 2147483648");
  // The largest representable dimension is accepted.
  EXPECT_THAT(BuildDispatchModelFromLcai(BuildLcaiContainer(
                  BundleFiles(),
                  std::vector{LcaiFunctionSpec{
                      "main",
                      {Float32Port("x", std::vector<int64_t>(8, 1))},
                      {Float32Port("y", {0, (int64_t{1} << 31) - 1})}}})),
              ::testing::litert::IsOk());
}

}  // namespace
}  // namespace litert::apple_coreai
