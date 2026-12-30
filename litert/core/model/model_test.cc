// Copyright 2024 Google LLC.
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

#include "litert/core/model/model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/build_stamp.h"
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/subgraph_refs.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;
using ::testing::litert::IsError;

//
// Model
//

TEST(ModelTest, GetMetadata) {
  static constexpr absl::string_view kMetadata = "VALUE";
  static constexpr absl::string_view kKey = "KEY";

  LiteRtModelT model;
  LITERT_ASSERT_OK(model.PushMetadata(kKey, kMetadata));
  auto found_metadata = model.FindMetadata(kKey);
  ASSERT_TRUE(found_metadata);
  EXPECT_EQ(found_metadata->StrView(), kMetadata);
}

TEST(ModelTest, SetMetadataAddsAndReplaces) {
  static constexpr absl::string_view kKey = "KEY";

  LiteRtModelT model;
  model.SetMetadata(kKey, absl::string_view("FIRST"));
  auto found_metadata = model.FindMetadata(kKey);
  ASSERT_TRUE(found_metadata);
  EXPECT_EQ(found_metadata->StrView(), "FIRST");

  model.SetMetadata(kKey, absl::string_view("SECOND"));
  found_metadata = model.FindMetadata(kKey);
  ASSERT_TRUE(found_metadata);
  EXPECT_EQ(found_metadata->StrView(), "SECOND");

  size_t num_entries = 0;
  for (auto it = model.MetadataBegin(); it != model.MetadataEnd(); ++it) {
    ++num_entries;
  }
  EXPECT_EQ(num_entries, 1);
  EXPECT_EQ(model.PushMetadata(kKey, absl::string_view("THIRD")),
            kLiteRtStatusErrorAlreadyExists);
}

TEST(ModelTest, SetMetadataOverwriteReplacesSlotInPlace) {
  static constexpr absl::string_view kKey = "KEY";
  static constexpr absl::string_view kOtherKey = "OTHER";

  LiteRtModelT model;
  LITERT_ASSERT_OK(model.PushMetadata(kOtherKey, absl::string_view("OTHER")));
  model.SetMetadata(kKey, absl::string_view("FIRST"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto other_view, model.FindMetadata(kOtherKey));
  const size_t num_buffers = model.Buffers()->NumBuffers();

  // Overwriting an existing key reuses its slot, so no buffer is registered
  // and views of other keys stay valid.
  for (int i = 0; i < 16; ++i) {
    const std::string value = absl::StrFormat("VALUE_%d", i);
    model.SetMetadata(kKey, absl::string_view(value));
    LITERT_ASSERT_OK_AND_ASSIGN(auto view, model.FindMetadata(kKey));
    EXPECT_EQ(view.StrView(), value);
  }
  EXPECT_EQ(model.Buffers()->NumBuffers(), num_buffers);
  EXPECT_EQ(other_view.StrView(), "OTHER");
}

TEST(ModelTest, MetadataDNE) {
  LiteRtModelT model;
  auto res = model.FindMetadata("FOO");
  ASSERT_FALSE(res.HasValue());
}

TEST(ModelTest, GetBuildStamp) {
  static constexpr absl::string_view kSocManufacturer = "honda";
  static constexpr absl::string_view kSocModel = "accord";

  LiteRtModelT model;

  LITERT_ASSERT_OK_AND_ASSIGN(auto build_stamp_ref,
                              MakeBuildStamp(kSocManufacturer, kSocModel));
  LITERT_ASSERT_OK(model.PushMetadata(kLiteRtBuildStampKey, build_stamp_ref));
  auto build_stamp = GetBuildStamp(model);
  ASSERT_TRUE(build_stamp);
  EXPECT_TRUE(IsCompiled(model));
  EXPECT_EQ(build_stamp->soc_manufacturer, kSocManufacturer);
  EXPECT_EQ(build_stamp->soc_model, kSocModel);
}

TEST(ModelTest, EmplaceSubgraph) {
  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  EXPECT_EQ(model.Subgraphs().size(), 1);
  auto& tensor = sg.EmplaceTensor();
  EXPECT_EQ(tensor.Weights().GetBufferManager(), model.Buffers());
}

TEST(ModelTest, Signature) {
  static constexpr absl::string_view kSignatureName = "MY_SIGNATURE";

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();

  std::vector<std::string> inputs = {"input_1", "input_2"};
  std::vector<LiteRtTensor> input_tensors;
  input_tensors.reserve(inputs.size());
  for (const auto& name : inputs) {
    auto& tensor = subgraph.EmplaceTensor();
    tensor.SetName(name);
    subgraph.Inputs().push_back(&tensor);
    input_tensors.push_back(&tensor);
  }

  std::vector<std::string> outputs = {"output_1"};
  std::vector<LiteRtTensor> output_tensors;
  output_tensors.reserve(outputs.size());
  for (const auto& name : outputs) {
    auto& tensor = subgraph.EmplaceTensor();
    tensor.SetName(name);
    subgraph.Outputs().push_back(&tensor);
    output_tensors.push_back(&tensor);
  }

  auto& signature =
      model.EmplaceSignature(&subgraph, inputs, input_tensors, outputs,
                             output_tensors, std::string(kSignatureName));

  auto found_signature = model.FindSignature(kSignatureName);
  ASSERT_TRUE(found_signature);
  EXPECT_EQ(found_signature->get(), signature);
}

TEST(ModelTest, SignatureDNE) {
  static constexpr absl::string_view kSignatureName = "MY_SIGNATURE";
  LiteRtModelT model;
  auto found_signature = model.FindSignature(kSignatureName);
  EXPECT_FALSE(found_signature);
  EXPECT_THAT(found_signature.Error().Message(),
              ::testing::HasSubstr("Signature not found: MY_SIGNATURE"));
}

TEST(ModelTest, SignatureAllowsDistinctInputOutputAliases) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();

  auto& tensor = subgraph.EmplaceTensor();
  tensor.SetName("tensor_internal");
  subgraph.Inputs().push_back(&tensor);
  subgraph.Outputs().push_back(&tensor);

  std::vector<std::string> input_names = {"alias_in"};
  std::vector<LiteRtTensor> input_tensors = {&tensor};
  std::vector<std::string> output_names = {"alias_out"};
  std::vector<LiteRtTensor> output_tensors = {&tensor};

  auto& signature = model.EmplaceSignature(
      &subgraph, std::move(input_names), std::move(input_tensors),
      std::move(output_names), std::move(output_tensors), "sig");

  const auto& sig_inputs = signature.InputNames();
  ASSERT_EQ(sig_inputs.size(), 1);
  EXPECT_EQ(sig_inputs[0], "alias_in");
  const auto& sig_outputs = signature.OutputNames();
  ASSERT_EQ(sig_outputs.size(), 1);
  EXPECT_EQ(sig_outputs[0], "alias_out");

  auto input_tensor = signature.FindInputTensor("alias_in");
  ASSERT_TRUE(input_tensor.HasValue());
  auto output_tensor = signature.FindOutputTensor("alias_out");
  ASSERT_TRUE(output_tensor.HasValue());
  EXPECT_EQ(*input_tensor, *output_tensor);
}

TEST(ModelTest, SignatureMaintainsAliasesPerSignature) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();

  auto& tensor = subgraph.EmplaceTensor();
  tensor.SetName("tensor_internal");
  subgraph.Inputs().push_back(&tensor);

  std::vector<std::string> input_names_sig1 = {"alias_sig1"};
  std::vector<LiteRtTensor> input_tensors_sig1 = {&tensor};
  std::vector<std::string> output_names_sig1 = {};
  std::vector<LiteRtTensor> output_tensors_sig1 = {};
  model.EmplaceSignature(
      &subgraph, std::move(input_names_sig1), std::move(input_tensors_sig1),
      std::move(output_names_sig1), std::move(output_tensors_sig1), "sig1");

  std::vector<std::string> input_names_sig2 = {"alias_sig2"};
  std::vector<LiteRtTensor> input_tensors_sig2 = {&tensor};
  std::vector<std::string> output_names_sig2 = {};
  std::vector<LiteRtTensor> output_tensors_sig2 = {};
  model.EmplaceSignature(
      &subgraph, std::move(input_names_sig2), std::move(input_tensors_sig2),
      std::move(output_names_sig2), std::move(output_tensors_sig2), "sig2");

  auto sig1 = model.FindSignature("sig1");
  ASSERT_TRUE(sig1);
  auto sig2 = model.FindSignature("sig2");
  ASSERT_TRUE(sig2);

  const auto& sig1_inputs = sig1->get().InputNames();
  ASSERT_EQ(sig1_inputs.size(), 1);
  EXPECT_EQ(sig1_inputs[0], "alias_sig1");

  const auto& sig2_inputs = sig2->get().InputNames();
  ASSERT_EQ(sig2_inputs.size(), 1);
  EXPECT_EQ(sig2_inputs[0], "alias_sig2");

  auto tensor_sig1 = sig1->get().FindInputTensor("alias_sig1");
  ASSERT_TRUE(tensor_sig1.HasValue());
  auto tensor_sig2 = sig2->get().FindInputTensor("alias_sig2");
  ASSERT_TRUE(tensor_sig2.HasValue());
  EXPECT_EQ(*tensor_sig1, *tensor_sig2);
}

TEST(ModelTest, AttachExternalBufferToOp) {
  static constexpr absl::string_view kBufferData = "BUFFER_DATA";
  static constexpr absl::string_view kOpName = "OP1";
  static constexpr absl::string_view kOp2Name = "OP2";

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  auto& op2 = subgraph.EmplaceOp();

  OwningBufferRef<uint8_t> external_buf(kBufferData);

  auto buf1_id = model.Buffers()->RegisterOwnedBuffer(std::move(external_buf));

  model.AttachAssetToOp(&op, buf1_id, std::string(kOpName));
  model.AttachAssetToOp(&op2, buf1_id, std::string(kOp2Name));

  auto op_1_res = model.FindOpAsset(&op);
  ASSERT_TRUE(op_1_res);
  EXPECT_EQ(op_1_res->second, kOpName);
  EXPECT_EQ(op_1_res->first, buf1_id);

  auto op_2_res = model.FindOpAsset(&op2);
  ASSERT_TRUE(op_2_res);
  EXPECT_EQ(op_2_res->second, kOp2Name);
  EXPECT_EQ(op_2_res->first, buf1_id);
}

TEST(ModelTest, InsertOpAtIndex) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  auto& op2 = subgraph.EmplaceOp();
  auto& op3 = subgraph.EmplaceOpAt(1);

  EXPECT_EQ(subgraph.Ops().size(), 3);
  EXPECT_TRUE(&subgraph.Op(0) == &op);
  EXPECT_TRUE(&subgraph.Op(1) == &op3);
  EXPECT_TRUE(&subgraph.Op(2) == &op2);
}

TEST(ModelTest, ExternalBufferNotFound) {
  LiteRtModelT model;
  LiteRtOpT op;
  ASSERT_FALSE(model.FindOpAsset(&op));
}

//
// Subgraph
//

TEST(ModelSubgraphTest, Input) {
  LiteRtTensorT tensor;
  LiteRtSubgraphT subgraph;
  subgraph.Inputs().push_back(&tensor);
  EXPECT_EQ(&subgraph.Input(0), subgraph.Inputs().front());
  EXPECT_EQ(tensor.NumElements(), 0);
}

TEST(ModelSubgraphTest, Output) {
  LiteRtTensorT tensor;
  LiteRtSubgraphT subgraph;
  subgraph.Outputs().push_back(&tensor);
  EXPECT_EQ(&subgraph.Output(0), subgraph.Outputs().front());
}

TEST(ModelSubgraphTest, EmplaceTensor) {
  LiteRtSubgraphT subgraph;
  auto& tensor = subgraph.EmplaceTensor();
  ASSERT_EQ(subgraph.Tensors().size(), 1);
  EXPECT_THAT(subgraph.Tensors(), ElementsAreArray({&tensor}));
}

TEST(ModelSubgraphTest, EmplaceOp) {
  LiteRtSubgraphT subgraph;
  auto& op = subgraph.EmplaceOp();
  ASSERT_EQ(subgraph.Ops().size(), 1);
  EXPECT_THAT(subgraph.Ops(), ElementsAreArray({&op}));
}

TEST(ModelSubgraphTest, TransferOpsFrom) {
  LiteRtSubgraphT subgraph;
  LiteRtSubgraphT other_subgraph;
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  other_subgraph.TransferOpsFrom(subgraph.OpsAllocation(), 0);
  EXPECT_EQ(subgraph.Ops().size(), 0);
  EXPECT_EQ(other_subgraph.Ops().size(), 1);
  EXPECT_EQ(other_subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflAdd);
}

TEST(ModelSubgraphTest, TransferTensorsFrom) {
  LiteRtSubgraphT subgraph;
  LiteRtSubgraphT other_subgraph;
  auto& tensor = subgraph.EmplaceTensor();
  EXPECT_EQ(tensor.Subgraph(), &subgraph);
  other_subgraph.TransferTensorsFrom(subgraph.TensorsAllocation());
  EXPECT_EQ(subgraph.Tensors().size(), 0);
  EXPECT_EQ(other_subgraph.Tensors().size(), 1);
  EXPECT_EQ(tensor.Subgraph(), &other_subgraph);
}

TEST(ModelSubgraphTest, SubgraphMoveUpdatesTensorParentAndOutputQuery) {
  LiteRtTensorT unattached;
  EXPECT_EQ(unattached.Subgraph(), nullptr);
  EXPECT_FALSE(litert::internal::IsSubgraphOutput(unattached));

  LiteRtSubgraphT subgraph;
  auto& non_out = subgraph.EmplaceTensor();
  auto& out = subgraph.EmplaceTensor();
  subgraph.Outputs().push_back(&out);
  EXPECT_EQ(non_out.Subgraph(), &subgraph);
  EXPECT_EQ(out.Subgraph(), &subgraph);
  EXPECT_FALSE(litert::internal::IsSubgraphOutput(non_out));
  EXPECT_TRUE(litert::internal::IsSubgraphOutput(out));

  LiteRtSubgraphT moved_ctor(std::move(subgraph));
  EXPECT_EQ(non_out.Subgraph(), &moved_ctor);
  EXPECT_EQ(out.Subgraph(), &moved_ctor);
  EXPECT_TRUE(litert::internal::IsSubgraphOutput(out));

  LiteRtSubgraphT moved_assign;
  moved_assign = std::move(moved_ctor);
  EXPECT_EQ(non_out.Subgraph(), &moved_assign);
  EXPECT_EQ(out.Subgraph(), &moved_assign);
  EXPECT_TRUE(litert::internal::IsSubgraphOutput(out));

  LiteRtSubgraphT empty_subgraph;
  LiteRtSubgraphT empty_moved_ctor(std::move(empty_subgraph));
  EXPECT_EQ(empty_moved_ctor.TensorsAllocation().Size(), 0);
  LiteRtSubgraphT empty_moved_assign;
  empty_moved_assign = std::move(empty_moved_ctor);
  EXPECT_EQ(empty_moved_assign.TensorsAllocation().Size(), 0);

  LiteRtSubgraphT sg_with_staged;
  auto& staged_in_sg = sg_with_staged.EmplaceTensor();
  staged_in_sg.SetSubgraph(nullptr);
  LiteRtSubgraphT sg_staged_ctor(std::move(sg_with_staged));
  EXPECT_EQ(staged_in_sg.Subgraph(), nullptr);
  LiteRtSubgraphT sg_staged_assign;
  sg_staged_assign = std::move(sg_staged_ctor);
  EXPECT_EQ(staged_in_sg.Subgraph(), nullptr);

  LiteRtBuilderT builder;
  auto& staged = builder.BuildTensor(non_out);
  EXPECT_EQ(staged.Subgraph(), nullptr);
  EXPECT_FALSE(litert::internal::IsSubgraphOutput(staged));
  auto& built_op = builder.BuildOp(kLiteRtOpCodeTflAbs, {&non_out}, {&staged});
  (void)built_op;
  builder.ApplyChanges(&moved_assign);
  EXPECT_EQ(staged.Subgraph(), &moved_assign);
}

TEST(ModelSubgraphTest, Name) {
  LiteRtSubgraphT subgraph;
  subgraph.SetName("MY_SUBGRAPH_NAME");
  EXPECT_EQ(subgraph.Name(), "MY_SUBGRAPH_NAME");
}

//
// Op
//

TEST(ModelOpTest, Input) {
  LiteRtOpT op;
  LiteRtTensorT tensor;
  op.Inputs().push_back(&tensor);
  EXPECT_EQ(&op.Input(0), op.Inputs().front());
}

TEST(ModelOpTest, Output) {
  LiteRtOpT op;
  LiteRtTensorT tensor;
  op.Outputs().push_back(&tensor);
  EXPECT_EQ(&op.Output(0), op.Outputs().front());
}

TEST(ModelOpTest, CustomOptions) {
  static constexpr absl::string_view kOpts = "OPTIONS";

  LiteRtOpT op;
  op.SetCustomOptions(kOpts);
  EXPECT_EQ(op.CustomOptions().StrView(), kOpts);
}

TEST(ModelOpTest, Options) {
  static constexpr auto kOptsType = ::tflite::BuiltinOptions_AddOptions;

  TflOptions options;
  options.type = kOptsType;
  options.Set(::tflite::AddOptionsT());

  LiteRtOpT op;
  litert::internal::SetTflOptions(op, std::move(options));

  ASSERT_EQ(litert::internal::GetTflOptions(op).type, kOptsType);
}

TEST(ModelOpTest, OpCode) {
  constexpr static auto kOpCode = kLiteRtOpCodeTflMul;

  LiteRtOpT op;
  op.SetOpCode(kOpCode);
  EXPECT_EQ(op.OpCode(), kOpCode);
}

//
// Tensor
//

TEST(ModelTensorTypeTest, MakeRankedTensorType) {
  static constexpr const int32_t kDims[] = {2, 2};
  static constexpr auto kDimsSpan = absl::MakeConstSpan(kDims);
  static constexpr auto kElementType = kLiteRtElementTypeFloat32;
  const auto tensor_type = MakeRankedTensorType(kElementType, kDimsSpan);
  ASSERT_EQ(tensor_type.first, kLiteRtRankedTensorType);
  EXPECT_EQ(tensor_type.second.ranked_tensor_type.element_type, kElementType);
  const auto& layout = tensor_type.second.ranked_tensor_type.layout;
  ASSERT_EQ(layout.rank, kDimsSpan.size());
  EXPECT_THAT(absl::MakeConstSpan(layout.dimensions, kDimsSpan.size()),
              ElementsAreArray(kDimsSpan));
}

TEST(ModelQuantizationTypeTest, MakePerTensor) {
  static constexpr auto kScale = 1.0f;
  static constexpr auto kZero = 1L;
  const auto quant = MakePerTensorQuantization(kScale, kZero);
  ASSERT_EQ(quant.first, kLiteRtQuantizationPerTensor);
  const auto& per_tensor = quant.second.per_tensor;
  EXPECT_EQ(per_tensor.scale, kScale);
  EXPECT_EQ(per_tensor.zero_point, kZero);
}

TEST(ModelQuantizationTypeTest, MakePerChannel) {
  static constexpr std::array kScale = {1.0f, 2.0f};
  static constexpr std::array kZero = {1L, 2L};
  static constexpr int32_t kQdim = 0;

  LiteRtTensorT tensor;
  const auto quant = MakePerChannelQuantization(
      kScale, kZero, kQdim,
      [&tensor](auto s) { return tensor.RequestScratchBuffer(s); });

  ASSERT_EQ(quant.first, kLiteRtQuantizationPerChannel);
  const auto& per_channel = quant.second.per_channel;

  const auto size = per_channel.num_channels;
  ASSERT_EQ(size, 2);
  EXPECT_EQ(per_channel.quantized_dimension, 0);

  auto scales = absl::MakeConstSpan(per_channel.scales, size);
  auto zeros = absl::MakeConstSpan(per_channel.zero_points, size);

  EXPECT_THAT(scales, ElementsAreArray(kScale));
  EXPECT_THAT(zeros, ElementsAreArray(kZero));
}

TEST(ModelWeightsTest, EmptyWeights) {
  LiteRtWeightsT weights;
  EXPECT_EQ(weights.Buffer().Size(), 0);
}

TEST(ModelWeightsTest, WeightsWithExternalBufferManager) {
  static constexpr absl::string_view kData = "some_data";
  BufferManager manager;

  LiteRtWeightsT weights;
  weights.SetBufferManager(&manager);

  BufferRef<uint8_t> buf(kData.data(), kData.size());
  SetWeightsFromUnownedBuffer(weights, buf);

  LITERT_ASSERT_OK_AND_ASSIGN(auto weights_buffer,
                              manager.GetBuffer(weights.GetBufferId()));
  EXPECT_EQ(weights_buffer.StrView(), kData);
  EXPECT_EQ(weights.Buffer().StrView(), kData);
}

TEST(ModelWeightsTest, WeightsFromUnownedBuffer) {
  static constexpr absl::string_view kData = "some_data";

  LiteRtWeightsT weights;
  BufferRef<uint8_t> buf(kData.data(), kData.size());
  SetWeightsFromUnownedBuffer(weights, buf);

  EXPECT_EQ(weights.Buffer().StrView(), kData);
}

TEST(ModelWeightsTest, WeightsFromOwnedBuffer) {
  static constexpr absl::string_view kData = "some_data";

  LiteRtWeightsT weights;

  OwningBufferRef<uint8_t> buf(kData);
  SetWeightsFromUnownedBuffer(weights, std::move(buf));

  EXPECT_EQ(weights.Buffer().StrView(), kData);
}

TEST(ModelWeightsTest, OverwriteBuffer) {
  static constexpr absl::string_view kData = "some_data";
  static constexpr absl::string_view kData2 = "some_data2";

  LiteRtWeightsT weights;

  {
    OwningBufferRef<uint8_t> buf(kData);
    SetWeightsFromOwnedBuffer(weights, std::move(buf));
  }

  {
    OwningBufferRef<uint8_t> buf(kData2);
    SetWeightsFromOwnedBuffer(weights, std::move(buf));
  }

  EXPECT_EQ(weights.Buffer().StrView(), kData2);
}

TEST(ModelTensorTest, Name) {
  static constexpr absl::string_view kName = "TENSOR_NAME";

  LiteRtTensorT tensor;
  tensor.SetName(std::string(kName.begin(), kName.end()));
  EXPECT_EQ(tensor.Name(), kName);
}

TEST(ModelTensorTest, Use) {
  LiteRtTensorT tensor;
  tensor.Users().emplace_back();
  tensor.UserArgInds().push_back(0);
  auto [user, ind] = tensor.GetUse(0);
  EXPECT_EQ(user, tensor.Users().front());
  EXPECT_EQ(ind, 0);
}

TEST(ModelTensorTest, DefiningOp) {
  LiteRtTensorT tensor;
  LiteRtOpT op;
  tensor.SetDefiningOp(op, 0);
  EXPECT_EQ(tensor.DefiningOp(), &op);
  EXPECT_EQ(tensor.DefiningOpOutInd(), 0);
}

TEST(ModelTest, DiscardSubgraphsReindexComposite) {
  LiteRtModelT model;

  auto& subgraph = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& decomp_subgraph = model.EmplaceSubgraph();

  auto& composite = subgraph.EmplaceOp();
  composite.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT opts;
  opts.name = "composite";
  opts.decomposition_subgraph_index = 2;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  options.Set(std::move(opts));
  litert::internal::SetTflOptions2(composite, std::move(options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto old_to_new, model.DiscardSubgraphs({1}));

  EXPECT_THAT(model.Subgraphs(),
              ElementsAreArray({&subgraph, &decomp_subgraph}));
  EXPECT_THAT(old_to_new, ElementsAre(0, -1, 1));

  const auto& new_opts = litert::internal::GetTflOptions2(composite);
  const auto new_decomp_ind =
      new_opts.AsStableHLOCompositeOptions()->decomposition_subgraph_index;
  EXPECT_EQ(new_decomp_ind, 1);
}

TEST(ModelTest, DiscardSubgraphsReindexCompositeNoChange) {
  LiteRtModelT model;

  auto& subgraph = model.EmplaceSubgraph();
  auto& decomp_subgraph = model.EmplaceSubgraph();
  model.EmplaceSubgraph();

  auto& composite = subgraph.EmplaceOp();
  composite.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT opts;
  opts.name = "composite";
  opts.decomposition_subgraph_index = 1;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  ;
  options.Set(std::move(opts));
  litert::internal::SetTflOptions2(composite, std::move(options));

  LITERT_ASSERT_OK(model.DiscardSubgraphs({2}));

  EXPECT_THAT(model.Subgraphs(),
              ElementsAreArray({&subgraph, &decomp_subgraph}));

  const auto& new_opts = litert::internal::GetTflOptions2(composite);
  const auto new_decomp_ind =
      new_opts.AsStableHLOCompositeOptions()->decomposition_subgraph_index;
  EXPECT_EQ(new_decomp_ind, 1);
}

TEST(ModelTest, DiscardSubgraphsReindexCompositeMultiple) {
  LiteRtModelT model;

  auto& subgraph = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& other_subgraph2 = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& decomp_subgraph = model.EmplaceSubgraph();
  model.EmplaceSubgraph();

  auto& composite = subgraph.EmplaceOp();
  composite.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT opts;
  opts.name = "composite";
  opts.decomposition_subgraph_index = 4;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  ;
  options.Set(std::move(opts));
  litert::internal::SetTflOptions2(composite, std::move(options));

  LITERT_ASSERT_OK(model.DiscardSubgraphs({1, 3, 5}));

  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&subgraph, &other_subgraph2,
                                                   &decomp_subgraph}));

  const auto& new_opts = litert::internal::GetTflOptions2(composite);
  const auto new_decomp_ind =
      new_opts.AsStableHLOCompositeOptions()->decomposition_subgraph_index;
  EXPECT_EQ(new_decomp_ind, 2);
}

TEST(ModelTest, DiscardSubgraphsReindexCompositeDuplicateIndices) {
  LiteRtModelT model;

  auto& subgraph = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& other_subgraph2 = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& decomp_subgraph = model.EmplaceSubgraph();

  auto& composite = subgraph.EmplaceOp();
  composite.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT opts;
  opts.name = "composite";
  opts.decomposition_subgraph_index = 4;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  options.Set(std::move(opts));
  litert::internal::SetTflOptions2(composite, std::move(options));

  LITERT_ASSERT_OK(model.DiscardSubgraphs({1, 1, 3}));

  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&subgraph, &other_subgraph2,
                                                   &decomp_subgraph}));

  const auto& new_opts = litert::internal::GetTflOptions2(composite);
  const auto new_decomp_ind =
      new_opts.AsStableHLOCompositeOptions()->decomposition_subgraph_index;
  EXPECT_EQ(new_decomp_ind, 2);
}

TEST(ModelTest, PruneModelToSignaturesRetainsCompositeClosure) {
  LiteRtModelT model;

  auto& decode = model.EmplaceSubgraph();
  auto& unused = model.EmplaceSubgraph();
  auto& decode_decomposition = model.EmplaceSubgraph();

  auto& composite = decode.EmplaceOp();
  composite.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT opts;
  opts.name = "decode_composite";
  opts.decomposition_subgraph_index = 2;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  options.Set(std::move(opts));
  litert::internal::SetTflOptions2(composite, std::move(options));

  model.EmplaceSignature(&decode, std::vector<std::string>{},
                         std::vector<LiteRtTensor>{},
                         std::vector<std::string>{},
                         std::vector<LiteRtTensor>{}, "decode");
  model.EmplaceSignature(&unused, std::vector<std::string>{},
                         std::vector<LiteRtTensor>{},
                         std::vector<std::string>{},
                         std::vector<LiteRtTensor>{}, "verify");

  const std::array<absl::string_view, 1> retained = {"decode"};
  LITERT_ASSERT_OK(PruneModelToSignatures(model, retained));

  EXPECT_THAT(model.Subgraphs(),
              ElementsAreArray({&decode, &decode_decomposition}));
  ASSERT_EQ(model.Signatures().size(), 1);
  EXPECT_EQ(model.Signatures().front()->Key(), "decode");
  const auto& new_opts = litert::internal::GetTflOptions2(composite);
  EXPECT_EQ(new_opts.AsStableHLOCompositeOptions()
                ->decomposition_subgraph_index,
            1);
}

TEST(ModelTest, PruneModelToSignaturesRetainsStablehloCaseBranches) {
  LiteRtModelT model;

  auto& decode = model.EmplaceSubgraph();
  auto& unused = model.EmplaceSubgraph();
  auto& branch = model.EmplaceSubgraph();
  auto& case_op = decode.EmplaceOp();
  case_op.SetOpCode(kLiteRtOpCodeShloCase);
  ::tflite::StablehloCaseOptionsT case_opts;
  case_opts.branch_subgraph_indices = {2};
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StablehloCaseOptions;
  options.Set(std::move(case_opts));
  litert::internal::SetTflOptions2(case_op, std::move(options));

  model.EmplaceSignature(&decode, std::vector<std::string>{},
                         std::vector<LiteRtTensor>{},
                         std::vector<std::string>{},
                         std::vector<LiteRtTensor>{}, "decode");
  model.EmplaceSignature(
      &unused, std::vector<std::string>{}, std::vector<LiteRtTensor>{},
      std::vector<std::string>{}, std::vector<LiteRtTensor>{}, "unused");

  const std::array<absl::string_view, 1> retained = {"decode"};
  LITERT_ASSERT_OK(PruneModelToSignatures(model, retained));

  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&decode, &branch}));
  ASSERT_EQ(model.Signatures().size(), 1);
  EXPECT_THAT(SubgraphRefs(case_op), ElementsAre(1));
}

TEST(ModelTest, PruneModelToSignaturesRejectsMissingSignatureWithoutMutation) {
  LiteRtModelT model;
  auto& decode = model.EmplaceSubgraph();
  model.EmplaceSignature(&decode, std::vector<std::string>{},
                         std::vector<LiteRtTensor>{},
                         std::vector<std::string>{},
                         std::vector<LiteRtTensor>{}, "decode");

  const std::array<absl::string_view, 1> retained = {"missing"};
  auto status = PruneModelToSignatures(model, retained);

  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorNotFound);
  EXPECT_EQ(model.Subgraphs().size(), 1);
  EXPECT_EQ(model.Signatures().size(), 1);
}

//
// Subgraph references across mutations
//

LiteRtOpT& AddWhile(LiteRtSubgraphT& subgraph, int32_t cond, int32_t body) {
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflWhile);
  ::tflite::WhileOptionsT while_opts;
  while_opts.cond_subgraph_index = cond;
  while_opts.body_subgraph_index = body;
  TflOptions options;
  options.type = tflite::BuiltinOptions_WhileOptions;
  options.Set(std::move(while_opts));
  SetTflOptions(op, std::move(options));
  return op;
}

LiteRtOpT& AddReduceWindow(LiteRtSubgraphT& subgraph, int32_t body) {
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeShloWindow);
  ::tflite::StablehloReduceWindowOptionsT reduce_opts;
  reduce_opts.body_subgraph_index = body;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StablehloReduceWindowOptions;
  options.Set(std::move(reduce_opts));
  SetTflOptions2(op, std::move(options));
  return op;
}

LiteRtOpT& AddCallOnce(LiteRtSubgraphT& subgraph, int32_t init) {
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflCallOnce);
  ::tflite::CallOnceOptionsT call_once_opts;
  call_once_opts.init_subgraph_index = init;
  TflOptions options;
  options.type = tflite::BuiltinOptions_CallOnceOptions;
  options.Set(std::move(call_once_opts));
  SetTflOptions(op, std::move(options));
  return op;
}

LiteRtOpT& AddComposite(LiteRtSubgraphT& subgraph, int32_t decomposition) {
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT composite_opts;
  composite_opts.name = "composite";
  composite_opts.decomposition_subgraph_index = decomposition;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  options.Set(std::move(composite_opts));
  SetTflOptions2(op, std::move(options));
  return op;
}

void AddSignature(LiteRtModelT& model, LiteRtSubgraphT& subgraph,
                  std::string key) {
  model.EmplaceSignature(
      &subgraph, std::vector<std::string>{}, std::vector<LiteRtTensor>{},
      std::vector<std::string>{}, std::vector<LiteRtTensor>{}, std::move(key));
}

TEST(ModelTest, YankPreservesRequestedOrderAndRemapsBothSides) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& helper_a = model.EmplaceSubgraph();
  auto& other = model.EmplaceSubgraph();
  auto& helper_b = model.EmplaceSubgraph();
  auto& entry = model.EmplaceSubgraph();
  auto& main_op = AddReduceWindow(main, /*body=*/2);
  auto& helper_op = AddReduceWindow(helper_a, /*body=*/3);
  auto& entry_op = AddWhile(entry, /*cond=*/1, /*body=*/3);

  LITERT_ASSERT_OK_AND_ASSIGN(auto yanked, model.Yank({4, 1, 3}));

  EXPECT_THAT(yanked.Subgraphs(),
              ElementsAreArray({&entry, &helper_a, &helper_b}));
  EXPECT_THAT(SubgraphRefs(entry_op), ElementsAre(1, 2));
  EXPECT_THAT(SubgraphRefs(helper_op), ElementsAre(2));
  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &other}));
  EXPECT_THAT(SubgraphRefs(main_op), ElementsAre(1));
}

TEST(ModelTest, YankRejectsReferenceFromRemainingSubgraph) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& while_op = AddWhile(main, /*cond=*/1, /*body=*/1);

  auto yanked = model.Yank({1});

  EXPECT_THAT(yanked, IsError(kLiteRtStatusErrorInvalidGraphInvariant));
  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &body}));
  EXPECT_THAT(SubgraphRefs(while_op), ElementsAre(1, 1));
}

TEST(ModelTest, YankRejectsReferenceFromMovedSubgraph) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& entry = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& entry_op = AddReduceWindow(entry, /*body=*/2);

  auto yanked = model.Yank({1});

  EXPECT_THAT(yanked, IsError(kLiteRtStatusErrorInvalidGraphInvariant));
  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &entry, &body}));
  EXPECT_THAT(SubgraphRefs(entry_op), ElementsAre(2));
}

TEST(ModelTest, DiscardSubgraphsIgnoresReferencesFromDiscardedSubgraphs) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& dead = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& main_op = AddReduceWindow(main, /*body=*/2);
  AddReduceWindow(dead, /*body=*/2);

  LITERT_ASSERT_OK_AND_ASSIGN(auto old_to_new, model.DiscardSubgraphs({1}));

  EXPECT_THAT(old_to_new, ElementsAre(0, -1, 1));
  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &body}));
  EXPECT_THAT(SubgraphRefs(main_op), ElementsAre(1));
}

TEST(ModelTest, DiscardSubgraphsRejectsDanglingReference) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& main_op = AddReduceWindow(main, /*body=*/1);

  auto status = model.DiscardSubgraphs({1});

  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorInvalidGraphInvariant);
  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &body}));
  EXPECT_THAT(SubgraphRefs(main_op), ElementsAre(1));
}

TEST(ModelTest, AbsorbSubgraphsFromOffsetsReferences) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& entry = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& entry_op = AddWhile(entry, /*cond=*/2, /*body=*/2);

  LITERT_ASSERT_OK_AND_ASSIGN(auto yanked, model.Yank({1, 2}));
  ASSERT_THAT(SubgraphRefs(entry_op), ElementsAre(1, 1));
  LITERT_ASSERT_OK(model.AbsorbSubgraphsFrom(yanked, {0, 1}));

  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &entry, &body}));
  EXPECT_THAT(SubgraphRefs(entry_op), ElementsAre(2, 2));
  EXPECT_THAT(yanked.Subgraphs(), IsEmpty());
}

TEST(ModelTest, AbsorbSubgraphsFromRejectsSelfOrUnrelatedModel) {
  LiteRtModelT model;
  model.EmplaceSubgraph();
  LiteRtModelT other;
  other.EmplaceSubgraph();

  EXPECT_THAT(model.AbsorbSubgraphsFrom(model, {0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(model.AbsorbSubgraphsFrom(other, {0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_EQ(model.NumSubgraphs(), 1);
  EXPECT_EQ(other.NumSubgraphs(), 1);
}

TEST(ModelTest, PruneModelToSignaturesRetainsRegionClosure) {
  LiteRtModelT model;
  auto& decode = model.EmplaceSubgraph();
  auto& unused = model.EmplaceSubgraph();
  auto& cond = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& combiner = model.EmplaceSubgraph();
  auto& while_op = AddWhile(decode, /*cond=*/2, /*body=*/3);
  auto& reduce_op = AddReduceWindow(body, /*body=*/4);
  AddSignature(model, decode, "decode");
  AddSignature(model, unused, "unused");

  const std::array<absl::string_view, 1> retained = {"decode"};
  LITERT_ASSERT_OK(PruneModelToSignatures(model, retained));

  EXPECT_THAT(model.Subgraphs(),
              ElementsAreArray({&decode, &cond, &body, &combiner}));
  EXPECT_THAT(SubgraphRefs(while_op), ElementsAre(1, 2));
  EXPECT_THAT(SubgraphRefs(reduce_op), ElementsAre(3));
}

TEST(ModelTest, PruneModelToSignaturesAllowsCompositeWithoutDecomposition) {
  LiteRtModelT model;
  auto& decode = model.EmplaceSubgraph();
  auto& unused = model.EmplaceSubgraph();
  AddComposite(decode, /*decomposition=*/-1);
  AddSignature(model, decode, "decode");
  AddSignature(model, unused, "unused");

  const std::array<absl::string_view, 1> retained = {"decode"};
  LITERT_ASSERT_OK(PruneModelToSignatures(model, retained));

  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&decode}));
}

TEST(ModelTest, PruneModelToSignaturesRejectsCycleWithoutMutation) {
  LiteRtModelT model;
  auto& decode = model.EmplaceSubgraph();
  auto& body = model.EmplaceSubgraph();
  auto& unused = model.EmplaceSubgraph();
  AddWhile(decode, /*cond=*/1, /*body=*/1);
  AddWhile(body, /*cond=*/0, /*body=*/0);
  AddSignature(model, decode, "decode");
  AddSignature(model, unused, "unused");

  const std::array<absl::string_view, 1> retained = {"decode"};
  auto status = PruneModelToSignatures(model, retained);

  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(model.Subgraphs().size(), 3);
  EXPECT_EQ(model.Signatures().size(), 2);
}

TEST(ModelTest, PruneUnreachableSubgraphsRejectsRootNotOwnedByModel) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  auto& orphan = model.EmplaceSubgraph();
  LiteRtModelT other_model;
  auto& foreign = other_model.EmplaceSubgraph();

  const std::array<LiteRtSubgraph, 2> roots = {&main, &foreign};
  auto status = PruneUnreachableSubgraphs(model, roots);

  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(model.Subgraphs(), ElementsAreArray({&main, &orphan}));
}

TEST(ModelTest, CloneSubgraphCopiesGraphAndSharesWeights) {
  LiteRtModelT model;
  auto& src = model.EmplaceSubgraph();
  src.SetName("src");
  model.EmplaceSubgraph();
  auto& input = src.EmplaceTensor();
  auto& weights = src.EmplaceTensor();
  auto& output = src.EmplaceTensor();
  static constexpr absl::string_view kWeights = "WEIGHTS";
  SetWeightsFromOwnedBuffer(weights.Weights(),
                            OwningBufferRef<uint8_t>(kWeights));
  auto& mul = src.EmplaceOp();
  mul.SetOpCode(kLiteRtOpCodeTflMul);
  AttachInput(&input, mul);
  AttachInput(&weights, mul);
  AttachOutput(&output, mul);
  auto& while_op = AddWhile(src, /*cond=*/1, /*body=*/1);
  src.Inputs().push_back(&input);
  src.Outputs().push_back(&output);

  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtSubgraph clone,
                              CloneSubgraph(model, src, "clone"));

  ASSERT_EQ(model.NumSubgraphs(), 3);
  EXPECT_EQ(model.Subgraphs().back(), clone);
  EXPECT_EQ(clone->Name(), "clone");
  ASSERT_EQ(clone->Tensors().size(), 3);
  ASSERT_EQ(clone->Ops().size(), 2);
  const auto& clone_mul = clone->Op(0);
  EXPECT_EQ(clone_mul.OpCode(), kLiteRtOpCodeTflMul);
  EXPECT_EQ(clone_mul.Inputs()[0], clone->Inputs()[0]);
  EXPECT_EQ(clone_mul.Outputs()[0], clone->Outputs()[0]);
  EXPECT_EQ(clone_mul.Outputs()[0]->DefiningOp(), &clone_mul);
  EXPECT_THAT(clone_mul.Inputs()[0]->Users(), ElementsAre(&clone_mul));
  EXPECT_NE(clone_mul.Inputs()[0], &input);
  const auto& clone_weights = clone_mul.Input(1).Weights();
  EXPECT_EQ(clone_weights.GetBufferId(), weights.Weights().GetBufferId());
  EXPECT_EQ(clone_weights.Buffer().StrView(), kWeights);
  EXPECT_THAT(SubgraphRefs(clone->Op(1)), ElementsAre(1, 1));
  EXPECT_THAT(SubgraphRefs(while_op), ElementsAre(1, 1));
}

TEST(ModelTest, CloneSubgraphClonesBlockWiseTensorsOnce) {
  LiteRtModelT model;
  auto& src = model.EmplaceSubgraph();
  auto& scales = src.EmplaceTensor();
  auto& zero_points = src.EmplaceTensor();
  auto& quantized = src.EmplaceTensor();
  Quantization quantization;
  quantization.first = kLiteRtQuantizationBlockWise;
  quantization.second.block_wise.scales = &scales;
  quantization.second.block_wise.zero_points = &zero_points;
  quantized.SetQarams(quantization);

  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtSubgraph clone,
                              CloneSubgraph(model, src, "clone"));

  ASSERT_EQ(clone->Tensors().size(), 3);
  const auto& block_wise = clone->Tensor(2).Qparams().second.block_wise;
  EXPECT_EQ(block_wise.scales, clone->Tensors()[0]);
  EXPECT_EQ(block_wise.zero_points, clone->Tensors()[1]);
}

TEST(ModelTest, DceKeepsOpWithoutEdgesThatReferencesSubgraph) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& call_once = AddCallOnce(main, /*init=*/1);

  DCE(main);

  EXPECT_THAT(main.Ops(), ElementsAre(&call_once));
}

TEST(ModelTest, MarkDeadClearsOptionsSoDceRemovesRegionOp) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& input = main.EmplaceTensor();
  auto& output = main.EmplaceTensor();
  auto& while_op = AddWhile(main, /*cond=*/1, /*body=*/1);
  AttachInput(&input, while_op);
  AttachOutput(&output, while_op);

  MarkDead(while_op);
  EXPECT_FALSE(HasSubgraphRefs(while_op));
  DCE(main);

  EXPECT_THAT(main.Ops(), IsEmpty());
}

TEST(ModelTest, DropKeepsOptions) {
  LiteRtModelT model;
  auto& main = model.EmplaceSubgraph();
  model.EmplaceSubgraph();
  auto& input = main.EmplaceTensor();
  auto& while_op = AddWhile(main, /*cond=*/1, /*body=*/1);
  AttachInput(&input, while_op);

  Drop(while_op);

  EXPECT_THAT(while_op.Inputs(), IsEmpty());
  EXPECT_THAT(SubgraphRefs(while_op), ElementsAre(1, 1));
}

//
// Misc Ir Containers
//

TEST(ModelOpListTest, Push) {
  LiteRtOpListT op_list;
  LiteRtOpT op;
  op_list.Push(&op);
  auto vec = op_list.Values();
  EXPECT_EQ(vec.front().first, &op);
}

TEST(ModelOpListTest, PushWithIndex) {
  LiteRtOpListT op_list;
  LiteRtOpT op;
  op_list.Push(&op, 1);
  auto vec = op_list.Values();
  EXPECT_EQ(vec.front().first, &op);
  EXPECT_EQ(vec.front().second, 1);
}

//
// Traversal Utils
//

TEST(CcForEachIrTest, OpF3) {
  LiteRtModelT model;
  model.EmplaceSubgraph().EmplaceOp();

  int count = 0;
  ForEachIr(&model, [&](LiteRtSubgraph subgraph, int32_t subgraph_index,
                        LiteRtOp op) { count++; });
  EXPECT_EQ(count, 1);
}

TEST(CcForEachIrTest, OpF1) {
  LiteRtModelT model;
  model.EmplaceSubgraph().EmplaceOp();

  int count = 0;
  ForEachIr(&model, [&](LiteRtOp op) { count++; });
  EXPECT_EQ(count, 1);
}

TEST(CcForEachIrTest, OpF2) {
  LiteRtModelT model;
  model.EmplaceSubgraph().EmplaceOp();

  int count = 0;
  ForEachIr(&model, [&](LiteRtSubgraph subgraph, LiteRtOp op) { count++; });
  EXPECT_EQ(count, 1);
}

TEST(CcForEachIrTest, SgF1) {
  LiteRtModelT model;
  model.EmplaceSubgraph().EmplaceOp();

  int count = 0;
  ForEachIr(&model, [&](LiteRtSubgraph subgraph) { count++; });
  EXPECT_EQ(count, 1);
}

TEST(CcForEachIrTest, SgF2) {
  LiteRtModelT model;
  model.EmplaceSubgraph().EmplaceOp();

  int count = 0;
  ForEachIr(&model,
            [&](LiteRtSubgraph subgraph, int32_t subgraph_index) { count++; });
  EXPECT_EQ(count, 1);
}

//
// Printing
//

TEST(PrintingTest, RankedTensorType) {
  EXPECT_EQ(absl::StrFormat(
                "%v", MakeRankedTensorType(kLiteRtElementTypeInt32, {1, 2})),
            "2d_i32<1x2>");
}

TEST(PrintingTest, Tensor) {
  LiteRtTensorT tensor;
  tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
  EXPECT_EQ(absl::StrFormat("%v", tensor), "3d_i32<2x2x2>");
}

TEST(PrintingTest, ConstTensor) {
  OwningBufferRef<uint8_t> buf(8);
  LiteRtTensorT tensor;
  tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
  SetWeightsFromOwnedBuffer(tensor.Weights(), std::move(buf));
  EXPECT_EQ(absl::StrFormat("%v", tensor), "3d_i32<2x2x2>_cst[8B]");
}

TEST(PrintingTest, TensoVector) {
  LiteRtTensorT tensor;
  tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));

  LiteRtTensorT tensor2;
  tensor2.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));

  std::vector<LiteRtTensor> tensors = {&tensor, &tensor2};
  EXPECT_EQ(absl::StrFormat("%v", tensors), "(3d_i32<2x2x2>,3d_i32<2x2x2>)");
}

TEST(PrintingTest, EmptyTensorVector) {
  std::vector<LiteRtTensor> tensors;
  EXPECT_EQ(absl::StrFormat("%v", tensors), "()");
}

TEST(PrintingTest, Op) {
  LiteRtOpT op;
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  {
    ::tflite::AddOptionsT add_opts;
    add_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU;
    add_opts.pot_scale_int16 = false;
    TflOptions opts;
    opts.type = ::tflite::BuiltinOptions_AddOptions;
    opts.Set(std::move(add_opts));
    litert::internal::SetTflOptions(op, std::move(opts));
  }

  LiteRtTensorT tensor;
  tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
  op.Inputs().push_back(&tensor);

  LiteRtTensorT tensor2;
  tensor2.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
  op.Inputs().push_back(&tensor2);

  LiteRtTensorT tensor3;
  tensor3.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
  op.Outputs().push_back(&tensor3);

  EXPECT_EQ(absl::StrFormat("%v", op),
            "tfl.add{fa=RELU}(3d_i32<2x2x2>,1d_i32<2>)->(3d_i32<2x2x2>)");
}

TEST(PrintingTest, OpNoOptions) {
  LiteRtOpT op;
  op.SetOpCode(kLiteRtOpCodeTflRelu);

  {
    TflOptions opts;
    opts.type = ::tflite::BuiltinOptions_NONE;
    litert::internal::SetTflOptions(op, std::move(opts));
  }

  LiteRtTensorT tensor;
  tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
  op.Inputs().push_back(&tensor);

  LiteRtTensorT tensor3;
  tensor3.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
  op.Outputs().push_back(&tensor3);

  EXPECT_EQ(absl::StrFormat("%v", op),
            "tfl.relu{}(3d_i32<2x2x2>)->(3d_i32<2x2x2>)");
}

TEST(PrintingTest, TflOptions) {
  TflOptions opts;
  opts.type = ::tflite::BuiltinOptions_AddOptions;
  ::tflite::AddOptionsT add_opts;
  add_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU;
  add_opts.pot_scale_int16 = false;
  opts.Set(std::move(add_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts), "{fa=RELU}");
}

TEST(PrintingTest, TflOptionsNoPrinter) {
  TflOptions opts;
  opts.type = ::tflite::BuiltinOptions_NONE;
  ::tflite::CallOptionsT no_opts;
  opts.Set(std::move(no_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts), "{!no_printer}");
}

TEST(PrintingTest, TflOptionsConcatenation) {
  TflOptions opts;
  ::tflite::ConcatenationOptionsT concat_opts;
  concat_opts.axis = 2;
  concat_opts.fused_activation_function =
      ::tflite::ActivationFunctionType_NONE;
  opts.Set(std::move(concat_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts), "{fa=NONE,axis=2}");
}

TEST(PrintingTest, TflOptionsPad) {
  TflOptions opts;
  ::tflite::PadOptionsT pad_opts;
  opts.Set(std::move(pad_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts), "{}");
}

TEST(PrintingTest, TflOptionsReshape) {
  TflOptions opts;
  opts.type = ::tflite::BuiltinOptions_ReshapeOptions;
  ::tflite::ReshapeOptionsT reshape_opts;
  reshape_opts.new_shape = {2, 3};
  opts.Set(std::move(reshape_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts), "{new_shape=[2,3]}");
}

TEST(PrintingTest, TflOptions2Composite) {
  TflOptions2 opts;
  opts.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;

  ::tflite::StableHLOCompositeOptionsT sdpa_transposed_opts;
  sdpa_transposed_opts.name = "odml.sdpa_transposed";
  opts.Set(std::move(sdpa_transposed_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts), "{name=odml.sdpa_transposed}");

  ::tflite::StableHLOCompositeOptionsT sdpa_opts;
  sdpa_opts.name = "odml.scaled_dot_product_attention";
  opts.Set(std::move(sdpa_opts));
  EXPECT_EQ(absl::StrFormat("%v", opts),
            "{name=odml.scaled_dot_product_attention}");
}

TEST(PrintingTest, FusedActivationFunction) {
  EXPECT_EQ(absl::StrFormat("%v", ::tflite::ActivationFunctionType_RELU),
            "RELU");
}

TEST(PrintingTest, TflNullOptions) {
  ::tflite::AddOptionsT* add_opts = nullptr;
  EXPECT_EQ(absl::StrFormat("%v", add_opts), "{null}");
}

TEST(PrintingTest, TflAddOptions) {
  ::tflite::AddOptionsT add_opts;
  add_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU6;
  add_opts.pot_scale_int16 = true;
  EXPECT_EQ(absl::StrFormat("%v", add_opts), "{fa=RELU6,pot=true}");
}

TEST(PrintingTest, TflAddOptionsPointer) {
  ::tflite::AddOptionsT add_opts;
  add_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU6;
  add_opts.pot_scale_int16 = true;
  EXPECT_EQ(absl::StrFormat("%v", &add_opts), "{fa=RELU6,pot=true}");
}

TEST(PrintingTest, TflSubOptions) {
  ::tflite::SubOptionsT sub_opts;
  sub_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU6;
  sub_opts.pot_scale_int16 = true;
  EXPECT_EQ(absl::StrFormat("%v", sub_opts), "{fa=RELU6,pot=true}");
}

TEST(PrintingTest, TflSubOptionsPointer) {
  ::tflite::SubOptionsT sub_opts;
  sub_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU6;
  sub_opts.pot_scale_int16 = true;
  EXPECT_EQ(absl::StrFormat("%v", &sub_opts), "{fa=RELU6,pot=true}");
}

TEST(PrintingTest, Subgraph) {
  LiteRtSubgraphT subgraph;

  {
    auto& op = subgraph.EmplaceOp();

    op.SetOpCode(kLiteRtOpCodeTflAdd);

    ::tflite::AddOptionsT add_opts;
    add_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU;
    add_opts.pot_scale_int16 = false;
    TflOptions opts;
    opts.type = ::tflite::BuiltinOptions_AddOptions;
    opts.Set(std::move(add_opts));
    litert::internal::SetTflOptions(op, std::move(opts));

    auto& tensor = subgraph.EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
    op.Inputs().push_back(&tensor);

    auto& tensor2 = subgraph.EmplaceTensor();
    tensor2.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
    op.Inputs().push_back(&tensor2);

    auto& tensor3 = subgraph.EmplaceTensor();
    tensor3.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
    op.Outputs().push_back(&tensor3);
  }

  {
    auto& op = subgraph.EmplaceOp();

    op.SetOpCode(kLiteRtOpCodeTflAdd);

    ::tflite::AddOptionsT add_opts;
    add_opts.fused_activation_function = ::tflite::ActivationFunctionType_RELU;
    add_opts.pot_scale_int16 = false;
    TflOptions opts;
    opts.type = ::tflite::BuiltinOptions_AddOptions;
    opts.Set(std::move(add_opts));
    litert::internal::SetTflOptions(op, std::move(opts));

    auto& tensor = subgraph.EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
    op.Inputs().push_back(&tensor);

    auto& tensor2 = subgraph.EmplaceTensor();
    tensor2.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
    op.Inputs().push_back(&tensor2);

    auto& tensor3 = subgraph.EmplaceTensor();
    tensor3.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2, 2}));
    op.Outputs().push_back(&tensor3);
  }

  EXPECT_EQ(absl::StrFormat("%v", subgraph.Ops()),
            "tfl.add{fa=RELU}(3d_i32<2x2x2>,1d_i32<2>)->(3d_i32<2x2x2>)/"
            "tfl.add{fa=RELU}(3d_i32<2x2x2>,1d_i32<2>)->(3d_i32<2x2x2>)");
}

std::unique_ptr<::tflite::ExternalBufferT> MakeExternalBuffer(
    uint32_t id, uint32_t group, uint64_t offset, uint64_t length) {
  auto ext = std::make_unique<::tflite::ExternalBufferT>();
  ext->id = id;
  ext->group = group;
  ext->offset = offset;
  ext->length = length;
  return ext;
}

TEST(ModelTest, GetSerializedModelSizeBytesReturnsZeroWithoutFlatbuffer) {
  LiteRtModelT model;

  const uint64_t size_bytes = GetSerializedModelSizeBytes(model);

  EXPECT_EQ(size_bytes, 0u);
}

TEST(ModelTest, GetSerializedModelSizeBytesSumsFlatbufferAndUniqueExternal) {
  ::tflite::ModelT tfl_model;
  tfl_model.external_buffers.push_back(
      MakeExternalBuffer(/*id=*/1, /*group=*/0, /*offset=*/0, /*length=*/128));
  tfl_model.external_buffers.push_back(MakeExternalBuffer(
      /*id=*/2, /*group=*/0, /*offset=*/128, /*length=*/256));
  // Distinct ID referencing the same slice as id=1 must not be double-counted.
  tfl_model.external_buffers.push_back(
      MakeExternalBuffer(/*id=*/3, /*group=*/0, /*offset=*/0, /*length=*/128));
  // Same (offset, length) in a different group is a distinct slice.
  tfl_model.external_buffers.push_back(
      MakeExternalBuffer(/*id=*/4, /*group=*/1, /*offset=*/0, /*length=*/128));
  // Sentinel id=0 is ignored.
  tfl_model.external_buffers.push_back(MakeExternalBuffer(
      /*id=*/0, /*group=*/0, /*offset=*/512, /*length=*/1024));
  OwningBufferRef<uint8_t> bytes = SerializeFlatbuffer(tfl_model);
  const uint64_t flatbuffer_size = bytes.Size();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto wrapper, FlatbufferWrapper::CreateFromBuffer(std::move(bytes)));
  LiteRtModelT model;
  SetTflFlatbuffer(model, std::move(*wrapper));

  const uint64_t size_bytes = GetSerializedModelSizeBytes(model);

  EXPECT_EQ(size_bytes, flatbuffer_size + 128u + 256u + 128u);
}

TEST(ModelTest, GetSerializedModelSizeBytesSaturatesOnOverflow) {
  constexpr uint64_t kHalfPlusOne =
      (std::numeric_limits<uint64_t>::max() / 2) + 1;
  ::tflite::ModelT tfl_model;
  tfl_model.external_buffers.push_back(MakeExternalBuffer(
      /*id=*/1, /*group=*/0, /*offset=*/0, /*length=*/kHalfPlusOne));
  tfl_model.external_buffers.push_back(MakeExternalBuffer(
      /*id=*/2, /*group=*/0, /*offset=*/1, /*length=*/kHalfPlusOne));
  OwningBufferRef<uint8_t> bytes = SerializeFlatbuffer(tfl_model);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto wrapper, FlatbufferWrapper::CreateFromBuffer(std::move(bytes)));
  LiteRtModelT model;
  SetTflFlatbuffer(model, std::move(*wrapper));

  const uint64_t size_bytes = GetSerializedModelSizeBytes(model);

  EXPECT_EQ(size_bytes, std::numeric_limits<uint64_t>::max());
}

}  // namespace
}  // namespace litert::internal
