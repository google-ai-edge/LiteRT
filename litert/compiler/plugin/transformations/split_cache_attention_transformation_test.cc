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

#include "litert/compiler/plugin/transformations/split_cache_attention_transformation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/options/litert_compiler_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_builder.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/compiler/plugin/transformations/native_transformations.h"
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#include "litert/core/model/shape_inference.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/common.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "tflite/interpreter.h"

namespace litert::compiler {
namespace {

using ::litert::internal::AttachInput;
using ::litert::internal::AttachOutput;
using ::litert::internal::FlatbufferWrapper;
using ::litert::internal::GetNativeTransformations;
using ::litert::internal::LoadModelFromBuffer;
using ::litert::internal::SerializeModel;
using ::litert::internal::SplitCacheAttentionAdaptiveTransformation;
using ::litert::internal::SplitCacheAttentionTransposedTransformation;
using ::litert::internal::VerifyFlatbuffer;
using ::litert::testing::TflRuntime;
using ::testing::ElementsAre;

template <typename T>
void SetConstWeights(LiteRtTensorT& tensor, LiteRtElementType elem_type,
                     absl::Span<const T> values) {
  const int32_t count = static_cast<int32_t>(values.size());
  tensor.SetType(MakeRankedTensorType(elem_type, {count}));
  litert::OwningBufferRef<uint8_t> buf(values.size() * sizeof(T));
  std::memcpy(buf.Data(), values.data(), buf.Size());
  SetWeightsFromOwnedBuffer(tensor.Weights(), std::move(buf));
}

template <typename T>
void SetConstWeights(LiteRtTensorT& tensor, LiteRtElementType elem_type,
                     std::initializer_list<T> values) {
  SetConstWeights<T>(tensor, elem_type,
                     absl::Span<const T>(values.begin(), values.size()));
}

void ExpectOpCountsAndNoAdj(const LiteRtCompilerContext* ctx,
                            const LiteRtSubgraphT& subgraph, int expected_bmm,
                            int expected_transpose, int expected_slice) {
  int bmm_count = 0, transpose_count = 0, slice_count = 0;
  for (const auto& op : subgraph.Ops()) {
    if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
      bmm_count++;
      auto opts = GetOptionsAs<BatchMatmulOptions>(ctx, op);
      ASSERT_TRUE(opts.HasValue());
      EXPECT_FALSE(opts->adj_x);
      EXPECT_FALSE(opts->adj_y);
    } else if (op->OpCode() == kLiteRtOpCodeTflTranspose) {
      transpose_count++;
    } else if (op->OpCode() == kLiteRtOpCodeTflSlice) {
      slice_count++;
    }
  }
  EXPECT_EQ(bmm_count, expected_bmm);
  EXPECT_EQ(transpose_count, expected_transpose);
  EXPECT_EQ(slice_count, expected_slice);
}

std::vector<int32_t> ReadConstI32Weights(const LiteRtTensorT& tensor) {
  auto buf = tensor.Weights().Buffer();
  const int32_t* ptr = reinterpret_cast<const int32_t*>(buf.Data());
  return std::vector<int32_t>(ptr, ptr + buf.Size() / sizeof(int32_t));
}

template <typename Opts>
LiteRtOpT& BuildOpWithOptions(const LiteRtCompilerContext* ctx,
                              LiteRtSubgraphT& subgraph, LiteRtOpCode code,
                              std::initializer_list<LiteRtTensor> ins,
                              std::initializer_list<LiteRtTensor> outs,
                              Opts opts) {
  auto& dest = subgraph.EmplaceOp();
  dest.SetOpCode(code);
  for (auto* t : ins) AttachInput(t, dest);
  for (auto* t : outs) AttachOutput(t, dest);

  LiteRtBuilderT setup_impl;
  Builder setup(ctx, &setup_impl);
  auto tmp_op = setup.BuildOp(code, {}, {});
  EXPECT_TRUE(tmp_op.HasValue());
  EXPECT_TRUE(setup.SetOpOptions(*tmp_op, std::move(opts)).HasValue());
  litert::internal::SetTflOptions(
      dest, litert::internal::GetTflOptions(*tmp_op->Get()));
  litert::internal::SetTflOptions2(
      dest, litert::internal::GetTflOptions2(*tmp_op->Get()));
  return dest;
}

TEST(SplitCacheAttentionTest, RewritesCanonicalDecodeAttentionToTransposeFree) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);

  const int32_t kBK = 1, kGT = 4, kT = 1, kS = 1280, kH = 256;
  auto set_int16 = [](LiteRtTensorT& t, std::initializer_list<int32_t> dims,
                      float scale = 0.01f) {
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt16, dims));
    t.SetQarams(MakePerTensorQuantization(scale, 0));
  };

  auto& q = subgraph.EmplaceTensor();
  set_int16(q, {1, kBK, kGT, kH}, 0.01f);
  auto& k_past = subgraph.EmplaceTensor();
  set_int16(k_past, {1, kBK, kS, kH}, 0.02f);
  auto& k_slice = subgraph.EmplaceTensor();
  set_int16(k_slice, {1, kBK, kT, kH}, 0.02f);
  auto& v_past = subgraph.EmplaceTensor();
  set_int16(v_past, {1, kBK, kH, kS}, 0.03f);
  auto& v_slice = subgraph.EmplaceTensor();
  set_int16(v_slice, {1, kBK, kH, kT}, 0.03f);
  auto& mask = subgraph.EmplaceTensor();
  set_int16(mask, {1, 1, kGT, kS + kT}, 0.05f);

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  adj_y_opts.asymmetric_quantize_input = false;

  auto& logits0 = subgraph.EmplaceTensor();
  set_int16(logits0, {1, kBK, kGT, kS}, 0.04f);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_past},
                     {&logits0}, adj_y_opts);

  auto& logits1 = subgraph.EmplaceTensor();
  set_int16(logits1, {1, kBK, kGT, kT}, 0.04f);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice},
                     {&logits1}, adj_y_opts);

  auto& logits = subgraph.EmplaceTensor();
  set_int16(logits, {1, kBK, kGT, kS + kT}, 0.04f);
  ConcatenationOptions concat_opts;
  concat_opts.axis = 3;
  concat_opts.fused_activation_function = 0;
  auto& concat_qk =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                         {&logits0, &logits1}, {&logits}, concat_opts);

  auto& padded_logits = subgraph.EmplaceTensor();
  set_int16(padded_logits, {1, kBK, kGT, kS + kT}, 0.06f);
  AddOptions add_opts;
  add_opts.fused_activation_function = 0;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd, {&logits, &mask},
                     {&padded_logits}, add_opts);

  auto& probs = subgraph.EmplaceTensor();
  set_int16(probs, {1, kBK, kGT, kS + kT}, 1.0f / 32768.0f);
  SoftmaxOptions sm_opts;
  sm_opts.beta = 1.0f;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflSoftmax, {&padded_logits},
                     {&probs}, sm_opts);

  auto& begin0 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(begin0, kLiteRtElementTypeInt32, {0, 0, 0, 0});
  auto& size0 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(size0, kLiteRtElementTypeInt32, {1, kBK, kGT, kS});
  auto& probs0 = subgraph.EmplaceTensor();
  set_int16(probs0, {1, kBK, kGT, kS}, 1.0f / 32768.0f);
  auto& slice0 = subgraph.EmplaceOp();
  slice0.SetOpCode(kLiteRtOpCodeTflSlice);
  AttachInput(&probs, slice0);
  AttachInput(&begin0, slice0);
  AttachInput(&size0, slice0);
  AttachOutput(&probs0, slice0);

  auto& begin1 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(begin1, kLiteRtElementTypeInt32, {0, 0, 0, kS});
  auto& size1 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(size1, kLiteRtElementTypeInt32, {1, kBK, kGT, kT});
  auto& probs1 = subgraph.EmplaceTensor();
  set_int16(probs1, {1, kBK, kGT, kT}, 1.0f / 32768.0f);
  auto& slice1 = subgraph.EmplaceOp();
  slice1.SetOpCode(kLiteRtOpCodeTflSlice);
  AttachInput(&probs, slice1);
  AttachInput(&begin1, slice1);
  AttachInput(&size1, slice1);
  AttachOutput(&probs1, slice1);

  auto& encoded0 = subgraph.EmplaceTensor();
  set_int16(encoded0, {1, kBK, kGT, kH}, 0.03f);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs0, &v_past}, {&encoded0}, adj_y_opts);

  auto& encoded1 = subgraph.EmplaceTensor();
  set_int16(encoded1, {1, kBK, kGT, kH}, 0.03f);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs1, &v_slice}, {&encoded1}, adj_y_opts);

  auto& encoded = subgraph.EmplaceTensor();
  set_int16(encoded, {1, kBK, kGT, kH}, 0.03f);
  auto& add_pv =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd,
                         {&encoded0, &encoded1}, {&encoded}, add_opts);

  subgraph.Inputs().assign({&q, &k_past, &k_slice, &v_past, &v_slice, &mask});
  subgraph.Outputs().assign({&encoded});

  LiteRtBuilderT qk_builder;
  EXPECT_EQ(
      SplitCacheAttentionAdaptiveTransformation(ctx, &qk_builder, &concat_qk),
      kLiteRtStatusOk);
  qk_builder.ApplyChanges(&subgraph);

  LiteRtBuilderT pv_builder;
  EXPECT_EQ(
      SplitCacheAttentionAdaptiveTransformation(ctx, &pv_builder, &add_pv),
      kLiteRtStatusOk);
  pv_builder.ApplyChanges(&subgraph);

  int bmm_count = 0;
  int transpose_count = 0;
  int slice_count = 0;
  for (const auto& op : subgraph.Ops()) {
    if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
      bmm_count++;
      auto opts = GetOptionsAs<BatchMatmulOptions>(ctx, op);
      ASSERT_TRUE(opts.HasValue());
      EXPECT_FALSE(opts->adj_x);
      EXPECT_FALSE(opts->adj_y);
    } else if (op->OpCode() == kLiteRtOpCodeTflTranspose) {
      transpose_count++;
    } else if (op->OpCode() == kLiteRtOpCodeTflSlice) {
      slice_count++;
    }
  }
  EXPECT_EQ(bmm_count, 4);
  EXPECT_EQ(transpose_count, 4);
  EXPECT_EQ(slice_count, 2);

  // Every rewritten op must carry output types consistent with LiteRT shape
  // inference, so later passes (inlining, partitioning) see a valid graph.
  litert::internal::ShapeInferenceEngine engine;
  for (auto* op : subgraph.Ops()) {
    switch (op->OpCode()) {
      case kLiteRtOpCodeTflBatchMatmul:
      case kLiteRtOpCodeTflTranspose:
      case kLiteRtOpCodeTflConcatenation:
      case kLiteRtOpCodeTflAdd:
      case kLiteRtOpCodeTflSlice:
        EXPECT_EQ(engine.InferOpShapes(op, /*validation_only=*/true),
                  kLiteRtStatusOk)
            << "Shape mismatch on op code " << op->OpCode();
        break;
      default:
        break;
    }
  }
}

TEST(SplitCacheAttentionTest, AdaptiveSkipsPrefillAndLongMultiHeadDecode) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);

  // Prefill (T=128) is not rewritten in adaptive mode, which keeps standard
  // attention (adj_y=true) on prefill and rewrites decode (T=1) to transposed
  // attention (adj_y=false).
  const int32_t kBK = 1, kGT = 512, kT = 128, kS = 1024, kH = 256;
  auto& q = subgraph.EmplaceTensor();
  q.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
  auto& k_past = subgraph.EmplaceTensor();
  k_past.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kS, kH}));
  auto& k_slice = subgraph.EmplaceTensor();
  k_slice.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kT, kH}));

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  adj_y_opts.asymmetric_quantize_input = false;

  auto& logits0 = subgraph.EmplaceTensor();
  logits0.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kS}));
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_past},
                     {&logits0}, adj_y_opts);

  auto& logits1 = subgraph.EmplaceTensor();
  logits1.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kT}));
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice},
                     {&logits1}, adj_y_opts);

  auto& logits = subgraph.EmplaceTensor();
  logits.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kS + kT}));
  ConcatenationOptions concat_opts;
  concat_opts.axis = 3;
  concat_opts.fused_activation_function = 0;
  auto& concat_qk =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                         {&logits0, &logits1}, {&logits}, concat_opts);

  LiteRtBuilderT builder1;
  EXPECT_EQ(
      SplitCacheAttentionAdaptiveTransformation(ctx, &builder1, &concat_qk),
      kLiteRtStatusPatternNoMatch);

  // Long-context (S=4096) multi-KV-head (BK=8) decode (T=1) is also kept as
  // standard attention in adaptive mode.
  LiteRtSubgraphT long_mha_sg(&buffer_manager);
  const int32_t kMhaBK = 8, kMhaGT = 2, kMhaT = 1, kMhaS = 4096, kMhaH = 128;
  auto& mha_q = long_mha_sg.EmplaceTensor();
  mha_q.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {1, kMhaBK, kMhaGT, kMhaH}));
  auto& mha_kp = long_mha_sg.EmplaceTensor();
  mha_kp.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                      {1, kMhaBK, kMhaS, kMhaH}));
  auto& mha_ks = long_mha_sg.EmplaceTensor();
  mha_ks.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                      {1, kMhaBK, kMhaT, kMhaH}));
  auto& mha_l0 = long_mha_sg.EmplaceTensor();
  mha_l0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                      {1, kMhaBK, kMhaGT, kMhaS}));
  BuildOpWithOptions(ctx, long_mha_sg, kLiteRtOpCodeTflBatchMatmul,
                     {&mha_q, &mha_kp}, {&mha_l0}, adj_y_opts);
  auto& mha_l1 = long_mha_sg.EmplaceTensor();
  mha_l1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                      {1, kMhaBK, kMhaGT, kMhaT}));
  BuildOpWithOptions(ctx, long_mha_sg, kLiteRtOpCodeTflBatchMatmul,
                     {&mha_q, &mha_ks}, {&mha_l1}, adj_y_opts);
  auto& mha_l = long_mha_sg.EmplaceTensor();
  mha_l.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {1, kMhaBK, kMhaGT, kMhaS + kMhaT}));
  auto& concat_long_mha =
      BuildOpWithOptions(ctx, long_mha_sg, kLiteRtOpCodeTflConcatenation,
                         {&mha_l0, &mha_l1}, {&mha_l}, concat_opts);
  LiteRtBuilderT builder_long_mha;
  EXPECT_EQ(SplitCacheAttentionAdaptiveTransformation(ctx, &builder_long_mha,
                                                      &concat_long_mha),
            kLiteRtStatusPatternNoMatch);

  // The transposed transformation rewrites prefill too.
  LiteRtBuilderT builder2;
  EXPECT_EQ(
      SplitCacheAttentionTransposedTransformation(ctx, &builder2, &concat_qk),
      kLiteRtStatusOk);
}

TEST(SplitCacheAttentionTest, PreservesSwappedKvAttentionWithAdjYFalse) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);

  // Legacy swapped KV layout (k_ts_idx=3, v_ts_idx=2) uses adj_y=false and must
  // not be modified.
  const int32_t kBK = 1, kGT = 4, kT = 1, kS = 1024, kH = 256;
  auto& q = subgraph.EmplaceTensor();
  q.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
  auto& k_past = subgraph.EmplaceTensor();
  k_past.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kH, kS}));
  auto& k_slice = subgraph.EmplaceTensor();
  k_slice.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kH, kT}));

  BatchMatmulOptions adj_false_opts;
  adj_false_opts.adj_x = false;
  adj_false_opts.adj_y = false;
  adj_false_opts.asymmetric_quantize_input = false;

  auto& logits0 = subgraph.EmplaceTensor();
  logits0.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kS}));
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_past},
                     {&logits0}, adj_false_opts);

  auto& logits1 = subgraph.EmplaceTensor();
  logits1.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kT}));
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice},
                     {&logits1}, adj_false_opts);

  auto& logits = subgraph.EmplaceTensor();
  logits.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kS + kT}));
  ConcatenationOptions concat_opts;
  concat_opts.axis = 3;
  concat_opts.fused_activation_function = 0;
  auto& concat_qk =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                         {&logits0, &logits1}, {&logits}, concat_opts);

  LiteRtBuilderT builder;
  EXPECT_EQ(
      SplitCacheAttentionAdaptiveTransformation(ctx, &builder, &concat_qk),
      kLiteRtStatusPatternNoMatch);
}

TEST(SplitCacheAttentionTest,
     RewritesPVFallbackWhenProbsAreNotSharedSliceOutputs) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);

  const int32_t kBK = 1, kGT = 4, kT = 1, kS = 1024, kH = 256;
  auto& probs0 = subgraph.EmplaceTensor();
  probs0.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kS}));
  auto& probs1 = subgraph.EmplaceTensor();
  probs1.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kT}));
  auto& v_past = subgraph.EmplaceTensor();
  v_past.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kH, kS}));
  auto& v_slice = subgraph.EmplaceTensor();
  v_slice.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kH, kT}));

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  adj_y_opts.asymmetric_quantize_input = false;

  auto& encoded0 = subgraph.EmplaceTensor();
  encoded0.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs0, &v_past}, {&encoded0}, adj_y_opts);

  auto& encoded1 = subgraph.EmplaceTensor();
  encoded1.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs1, &v_slice}, {&encoded1}, adj_y_opts);

  auto& encoded = subgraph.EmplaceTensor();
  encoded.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
  AddOptions add_opts;
  add_opts.fused_activation_function = 0;
  auto& add_pv =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd,
                         {&encoded0, &encoded1}, {&encoded}, add_opts);

  LiteRtBuilderT builder;
  EXPECT_EQ(SplitCacheAttentionTransposedTransformation(ctx, &builder, &add_pv),
            kLiteRtStatusOk);
  builder.ApplyChanges(&subgraph);

  int bmm_count = 0;
  int transpose_count = 0;
  for (const auto& op : subgraph.Ops()) {
    if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
      bmm_count++;
      auto opts = GetOptionsAs<BatchMatmulOptions>(ctx, op);
      ASSERT_TRUE(opts.HasValue());
      EXPECT_FALSE(opts->adj_x);
      EXPECT_FALSE(opts->adj_y);
    } else if (op->OpCode() == kLiteRtOpCodeTflTranspose) {
      transpose_count++;
    }
  }
  EXPECT_EQ(bmm_count, 2);
  // 2 transposes on probs0/probs1 + 1 transpose on output.
  EXPECT_EQ(transpose_count, 3);
}

struct PvGraphConfig {
  int32_t bk = 1;
  int32_t gt = 4;
  int32_t s = 8;
  int32_t t = 1;
  int32_t h = 4;
  LiteRtElementType element_type = kLiteRtElementTypeFloat32;
  bool asymmetric_quantize_input = false;
  bool reverse_add = false;
  bool dynamic_begin_size = false;
  bool int64_begin = false;
  std::vector<int32_t> begin0;
  std::vector<int32_t> size0;
  std::vector<int32_t> begin1;
  std::vector<int32_t> size1;
  int32_t extra_probs_width = 0;
};

struct PvGraph {
  LiteRtTensorT* probs = nullptr;
  LiteRtTensorT* v_past = nullptr;
  LiteRtTensorT* v_slice = nullptr;
  LiteRtTensorT* probs0 = nullptr;
  LiteRtTensorT* probs1 = nullptr;
  LiteRtTensorT* encoded = nullptr;
  LiteRtOpT* slice0 = nullptr;
  LiteRtOpT* slice1 = nullptr;
  LiteRtOpT* add_pv = nullptr;
};

void ApplyTestTensorType(LiteRtTensorT& t, LiteRtElementType element_type,
                         std::initializer_list<int32_t> dims, float scale,
                         int64_t zero_point) {
  t.SetType(MakeRankedTensorType(element_type, dims));
  if (element_type == kLiteRtElementTypeInt8 ||
      element_type == kLiteRtElementTypeInt16) {
    t.SetQarams(MakePerTensorQuantization(scale, zero_point));
  }
}

PvGraph BuildPvSharedSliceGraph(const LiteRtCompilerContext* ctx,
                                LiteRtSubgraphT& subgraph,
                                const PvGraphConfig& cfg) {
  PvGraph g;
  const int64_t act_zp = cfg.element_type == kLiteRtElementTypeInt8 ? -5 : 0;
  const int64_t probs_zp =
      cfg.element_type == kLiteRtElementTypeInt8 ? -128 : 0;
  const float probs_scale = cfg.element_type == kLiteRtElementTypeInt8
                                ? 1.0f / 256.0f
                                : 1.0f / 32768.0f;

  g.probs = &subgraph.EmplaceTensor();
  ApplyTestTensorType(
      *g.probs, cfg.element_type,
      {1, cfg.bk, cfg.gt, cfg.s + cfg.t + cfg.extra_probs_width}, probs_scale,
      probs_zp);
  g.v_past = &subgraph.EmplaceTensor();
  ApplyTestTensorType(*g.v_past, cfg.element_type, {1, cfg.bk, cfg.h, cfg.s},
                      0.03f, act_zp);
  g.v_slice = &subgraph.EmplaceTensor();
  ApplyTestTensorType(*g.v_slice, cfg.element_type, {1, cfg.bk, cfg.h, cfg.t},
                      0.03f, act_zp);

  auto make_slice = [&](const std::vector<int32_t>& begin_vals,
                        const std::vector<int32_t>& size_vals,
                        int32_t out_width, bool is_first,
                        LiteRtTensorT** out_tensor, LiteRtOpT** out_op) {
    auto& begin_t = subgraph.EmplaceTensor();
    auto& size_t = subgraph.EmplaceTensor();
    if (is_first && cfg.dynamic_begin_size) {
      begin_t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
      size_t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
    } else if (is_first && cfg.int64_begin) {
      SetConstWeights<int64_t>(
          begin_t, kLiteRtElementTypeInt64,
          {begin_vals[0], begin_vals[1], begin_vals[2], begin_vals[3]});
      SetConstWeights<int32_t>(size_t, kLiteRtElementTypeInt32, size_vals);
    } else {
      SetConstWeights<int32_t>(begin_t, kLiteRtElementTypeInt32, begin_vals);
      SetConstWeights<int32_t>(size_t, kLiteRtElementTypeInt32, size_vals);
    }
    *out_tensor = &subgraph.EmplaceTensor();
    ApplyTestTensorType(**out_tensor, cfg.element_type,
                        {1, cfg.bk, cfg.gt, out_width}, probs_scale, probs_zp);
    *out_op = &subgraph.EmplaceOp();
    (*out_op)->SetOpCode(kLiteRtOpCodeTflSlice);
    AttachInput(g.probs, **out_op);
    AttachInput(&begin_t, **out_op);
    AttachInput(&size_t, **out_op);
    AttachOutput(*out_tensor, **out_op);
  };

  const std::vector<int32_t> default_begin0 = {0, 0, 0, 0};
  const std::vector<int32_t> default_size0 = {1, cfg.bk, cfg.gt, cfg.s};
  const std::vector<int32_t> default_begin1 = {0, 0, 0, cfg.s};
  const std::vector<int32_t> default_size1 = {1, cfg.bk, cfg.gt, cfg.t};

  make_slice(cfg.begin0.empty() ? default_begin0 : cfg.begin0,
             cfg.size0.empty() ? default_size0 : cfg.size0, cfg.s,
             /*is_first=*/true, &g.probs0, &g.slice0);
  make_slice(cfg.begin1.empty() ? default_begin1 : cfg.begin1,
             cfg.size1.empty() ? default_size1 : cfg.size1, cfg.t,
             /*is_first=*/false, &g.probs1, &g.slice1);

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  adj_y_opts.asymmetric_quantize_input = cfg.asymmetric_quantize_input;

  auto& encoded0 = subgraph.EmplaceTensor();
  ApplyTestTensorType(encoded0, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h},
                      0.03f, act_zp);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {g.probs0, g.v_past}, {&encoded0}, adj_y_opts);

  auto& encoded1 = subgraph.EmplaceTensor();
  ApplyTestTensorType(encoded1, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h},
                      0.03f, act_zp);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {g.probs1, g.v_slice}, {&encoded1}, adj_y_opts);

  g.encoded = &subgraph.EmplaceTensor();
  ApplyTestTensorType(*g.encoded, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h},
                      0.04f, act_zp);
  AddOptions add_opts;
  add_opts.fused_activation_function = 0;
  std::initializer_list<LiteRtTensor> add_ins =
      cfg.reverse_add
          ? std::initializer_list<LiteRtTensor>{&encoded1, &encoded0}
          : std::initializer_list<LiteRtTensor>{&encoded0, &encoded1};
  g.add_pv = &BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd, add_ins,
                                 {g.encoded}, add_opts);
  return g;
}

struct FullAttentionConfig {
  int32_t bk = 1;
  int32_t gt = 4;
  int32_t s = 8;
  int32_t t = 1;
  int32_t h = 4;
  LiteRtElementType element_type = kLiteRtElementTypeFloat32;
  bool asymmetric_quantize_input = false;
  bool reverse_pv_add = false;
};

std::unique_ptr<LiteRtModelT> BuildFullAttentionModel(
    const LiteRtCompilerContext* ctx, const FullAttentionConfig& cfg) {
  auto model = std::make_unique<LiteRtModelT>();
  auto& subgraph = model->EmplaceSubgraph();
  const bool is_int8 = cfg.element_type == kLiteRtElementTypeInt8;
  const int64_t q_zp = is_int8 ? -5 : 0;
  const int64_t k_zp = is_int8 ? 7 : 0;
  const int64_t v_zp = is_int8 ? -3 : 0;
  const int64_t logits_zp = is_int8 ? 2 : 0;
  const int64_t probs_zp = is_int8 ? -128 : 0;
  const int64_t enc_zp = is_int8 ? -4 : 0;
  const int64_t out_zp = is_int8 ? -2 : 0;
  const float probs_scale = is_int8 ? 1.0f / 256.0f : 1.0f / 32768.0f;

  auto& q = subgraph.EmplaceTensor();
  q.SetName("q");
  ApplyTestTensorType(q, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h}, 0.02f,
                      q_zp);
  auto& k_past = subgraph.EmplaceTensor();
  k_past.SetName("k_past");
  ApplyTestTensorType(k_past, cfg.element_type, {1, cfg.bk, cfg.s, cfg.h},
                      0.02f, k_zp);
  auto& k_slice = subgraph.EmplaceTensor();
  k_slice.SetName("k_slice");
  ApplyTestTensorType(k_slice, cfg.element_type, {1, cfg.bk, cfg.t, cfg.h},
                      0.02f, k_zp);
  auto& v_past = subgraph.EmplaceTensor();
  v_past.SetName("v_past");
  ApplyTestTensorType(v_past, cfg.element_type, {1, cfg.bk, cfg.h, cfg.s},
                      0.02f, v_zp);
  auto& v_slice = subgraph.EmplaceTensor();
  v_slice.SetName("v_slice");
  ApplyTestTensorType(v_slice, cfg.element_type, {1, cfg.bk, cfg.h, cfg.t},
                      0.02f, v_zp);
  auto& mask = subgraph.EmplaceTensor();
  mask.SetName("mask");
  ApplyTestTensorType(mask, cfg.element_type, {1, 1, cfg.gt, cfg.s + cfg.t},
                      0.05f, 0);

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  adj_y_opts.asymmetric_quantize_input = cfg.asymmetric_quantize_input;

  auto& logits0 = subgraph.EmplaceTensor();
  ApplyTestTensorType(logits0, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.s},
                      0.05f, logits_zp);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_past},
                     {&logits0}, adj_y_opts);

  auto& logits1 = subgraph.EmplaceTensor();
  ApplyTestTensorType(logits1, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.t},
                      0.05f, logits_zp);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice},
                     {&logits1}, adj_y_opts);

  auto& logits = subgraph.EmplaceTensor();
  ApplyTestTensorType(logits, cfg.element_type,
                      {1, cfg.bk, cfg.gt, cfg.s + cfg.t}, 0.05f, logits_zp);
  ConcatenationOptions concat_opts;
  concat_opts.axis = 3;
  concat_opts.fused_activation_function = 0;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                     {&logits0, &logits1}, {&logits}, concat_opts);

  auto& padded_logits = subgraph.EmplaceTensor();
  ApplyTestTensorType(padded_logits, cfg.element_type,
                      {1, cfg.bk, cfg.gt, cfg.s + cfg.t}, 0.05f, 0);
  AddOptions add_opts;
  add_opts.fused_activation_function = 0;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd, {&logits, &mask},
                     {&padded_logits}, add_opts);

  auto& probs = subgraph.EmplaceTensor();
  ApplyTestTensorType(probs, cfg.element_type,
                      {1, cfg.bk, cfg.gt, cfg.s + cfg.t}, probs_scale,
                      probs_zp);
  SoftmaxOptions sm_opts;
  sm_opts.beta = 1.0f;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflSoftmax, {&padded_logits},
                     {&probs}, sm_opts);

  auto& begin0 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(begin0, kLiteRtElementTypeInt32, {0, 0, 0, 0});
  auto& size0 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(size0, kLiteRtElementTypeInt32,
                           {1, cfg.bk, cfg.gt, cfg.s});
  auto& probs0 = subgraph.EmplaceTensor();
  ApplyTestTensorType(probs0, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.s},
                      probs_scale, probs_zp);
  auto& slice0 = subgraph.EmplaceOp();
  slice0.SetOpCode(kLiteRtOpCodeTflSlice);
  AttachInput(&probs, slice0);
  AttachInput(&begin0, slice0);
  AttachInput(&size0, slice0);
  AttachOutput(&probs0, slice0);

  auto& begin1 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(begin1, kLiteRtElementTypeInt32, {0, 0, 0, cfg.s});
  auto& size1 = subgraph.EmplaceTensor();
  SetConstWeights<int32_t>(size1, kLiteRtElementTypeInt32,
                           {1, cfg.bk, cfg.gt, cfg.t});
  auto& probs1 = subgraph.EmplaceTensor();
  ApplyTestTensorType(probs1, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.t},
                      probs_scale, probs_zp);
  auto& slice1 = subgraph.EmplaceOp();
  slice1.SetOpCode(kLiteRtOpCodeTflSlice);
  AttachInput(&probs, slice1);
  AttachInput(&begin1, slice1);
  AttachInput(&size1, slice1);
  AttachOutput(&probs1, slice1);

  auto& encoded0 = subgraph.EmplaceTensor();
  ApplyTestTensorType(encoded0, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h},
                      0.03f, enc_zp);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs0, &v_past}, {&encoded0}, adj_y_opts);

  auto& encoded1 = subgraph.EmplaceTensor();
  ApplyTestTensorType(encoded1, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h},
                      0.03f, enc_zp);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs1, &v_slice}, {&encoded1}, adj_y_opts);

  auto& encoded = subgraph.EmplaceTensor();
  encoded.SetName("encoded");
  ApplyTestTensorType(encoded, cfg.element_type, {1, cfg.bk, cfg.gt, cfg.h},
                      0.04f, out_zp);
  std::initializer_list<LiteRtTensor> pv_add_ins =
      cfg.reverse_pv_add
          ? std::initializer_list<LiteRtTensor>{&encoded1, &encoded0}
          : std::initializer_list<LiteRtTensor>{&encoded0, &encoded1};
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd, pv_add_ins, {&encoded},
                     add_opts);

  subgraph.Inputs().assign({&q, &k_past, &k_slice, &v_past, &v_slice, &mask});
  subgraph.Outputs().assign({&encoded});
  return model;
}

LiteRtStatus ApplyNativeTransformations(
    LiteRtModelT& model, LiteRtCompilerOptionsSplitCacheAttention mode) {
  LiteRtCompilerOptionsT compiler_opts;
  compiler_opts.split_cache_attention = mode;
  const auto transformations = GetNativeTransformations(compiler_opts);
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  for (auto* subgraph : model.Subgraphs()) {
    bool modified = true;
    int iterations = 0;
    while (modified) {
      if (++iterations > 64) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      modified = false;
      std::vector<LiteRtOp> worklist(subgraph->Ops().begin(),
                                     subgraph->Ops().end());
      for (LiteRtOp op : worklist) {
        if (std::find(subgraph->Ops().begin(), subgraph->Ops().end(), op) ==
            subgraph->Ops().end()) {
          continue;
        }
        for (const LiteRtTransformation& t : transformations) {
          LiteRtBuilderT builder;
          builder.SetTargetSubgraph(subgraph);
          if (t.pattern(ctx, &builder, op) == kLiteRtStatusOk) {
            builder.ApplyChanges(subgraph);
            modified = true;
            break;
          }
        }
        if (modified) break;
      }
    }
  }
  return kLiteRtStatusOk;
}

template <typename ElemT, typename FillFn>
void RunFlatbuffer(absl::Span<const uint8_t> fb_bytes, FillFn fill_fn,
                   std::vector<ElemT>* output) {
  auto fb_wrapper = FlatbufferWrapper::CreateFromBuffer(
      litert::BufferRef<uint8_t>(fb_bytes.data(), fb_bytes.size()));
  ASSERT_TRUE(fb_wrapper.HasValue());
  auto runtime = TflRuntime::CreateFromFlatBuffer(std::move(*fb_wrapper));
  ASSERT_TRUE(runtime.HasValue());
  auto& interp = (*runtime)->Interpreter();
  ASSERT_EQ(interp.AllocateTensors(), kTfLiteOk);

  for (size_t i = 0; i < interp.inputs().size(); ++i) {
    TfLiteTensor* tensor = interp.input_tensor(i);
    ASSERT_NE(tensor, nullptr);
    const size_t count = tensor->bytes / sizeof(ElemT);
    fill_fn(i, interp.typed_input_tensor<ElemT>(i), count);
  }
  ASSERT_EQ(interp.Invoke(), kTfLiteOk);
  ASSERT_EQ(interp.outputs().size(), 1);
  TfLiteTensor* out_tensor = interp.output_tensor(0);
  ASSERT_NE(out_tensor, nullptr);
  const size_t out_count = out_tensor->bytes / sizeof(ElemT);
  const ElemT* out_ptr = interp.typed_output_tensor<ElemT>(0);
  output->assign(out_ptr, out_ptr + out_count);
}

TEST(SplitCacheAttentionTest,
     PVFallsBackWithoutErasingSlicesWhenSliceOffsetsAreNonContiguous) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();

  // Case 1: Overlapping slices at offset 0 on a `[1, BK, GT, S+T]` tensor.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.s = 2;
    cfg.t = 2;
    cfg.begin0 = {0, 0, 0, 0};
    cfg.size0 = {1, cfg.bk, cfg.gt, cfg.s};
    cfg.begin1 = {0, 0, 0, 0};
    cfg.size1 = {1, cfg.bk, cfg.gt, cfg.t};
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice0) != subgraph.Ops().end());
    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice1) != subgraph.Ops().end());
    int bmm_count = 0, transpose_count = 0, slice_count = 0;
    for (const auto& op : subgraph.Ops()) {
      if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) bmm_count++;
      if (op->OpCode() == kLiteRtOpCodeTflTranspose) transpose_count++;
      if (op->OpCode() == kLiteRtOpCodeTflSlice) slice_count++;
    }
    EXPECT_EQ(bmm_count, 2);
    EXPECT_EQ(transpose_count, 3);
    EXPECT_EQ(slice_count, 2);
  }

  // Case 2: Non-zero begin on both slices (`[1..3)` + `[1..2)`) on a
  // `[1, BK, GT, 3]` tensor falls back in Transposed mode without erasing
  // slices.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.s = 2;
    cfg.t = 1;
    cfg.begin0 = {0, 0, 0, 1};
    cfg.size0 = {1, cfg.bk, cfg.gt, cfg.s};
    cfg.begin1 = {0, 0, 0, 1};
    cfg.size1 = {1, cfg.bk, cfg.gt, cfg.t};
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice0) != subgraph.Ops().end());
    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice1) != subgraph.Ops().end());
    EXPECT_THAT(ReadConstI32Weights(*g.slice0->Inputs()[1]),
                ElementsAre(0, 0, 0, 1));
    EXPECT_THAT(ReadConstI32Weights(*g.slice1->Inputs()[1]),
                ElementsAre(0, 0, 0, 1));
    int bmm_count = 0, transpose_count = 0, slice_count = 0;
    for (const auto& op : subgraph.Ops()) {
      if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) bmm_count++;
      if (op->OpCode() == kLiteRtOpCodeTflTranspose) transpose_count++;
      if (op->OpCode() == kLiteRtOpCodeTflSlice) slice_count++;
    }
    EXPECT_EQ(bmm_count, 2);
    EXPECT_EQ(transpose_count, 3);
    EXPECT_EQ(slice_count, 2);
  }

  // Case 3: Disjoint slices with a gap (`[0..2)` + `[3..4)`) on a wider
  // `[1, BK, GT, 5]` tensor also keep original `SLICE` ops intact.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.s = 2;
    cfg.t = 1;
    cfg.extra_probs_width = 2;
    cfg.begin0 = {0, 0, 0, 0};
    cfg.size0 = {1, cfg.bk, cfg.gt, cfg.s};
    cfg.begin1 = {0, 0, 0, 3};
    cfg.size1 = {1, cfg.bk, cfg.gt, cfg.t};
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice0) != subgraph.Ops().end());
    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice1) != subgraph.Ops().end());
    EXPECT_THAT(ReadConstI32Weights(*g.slice1->Inputs()[1]),
                ElementsAre(0, 0, 0, 3));
  }
}

TEST(SplitCacheAttentionTest,
     PVFallsBackWithoutErasingSlicesWhenSliceOffsetsAreDynamicOrWrongType) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();

  // Dynamic (missing weights) begin/size on slice0 keeps both slices intact.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.dynamic_begin_size = true;
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice0) != subgraph.Ops().end());
    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice1) != subgraph.Ops().end());
    int transpose_count = 0;
    for (const auto& op : subgraph.Ops()) {
      if (op->OpCode() == kLiteRtOpCodeTflTranspose) transpose_count++;
    }
    EXPECT_EQ(transpose_count, 3);
  }

  // Non-int32 (int64) slice begin weights also bypass shared-slice collapse.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.int64_begin = true;
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice0) != subgraph.Ops().end());
    EXPECT_TRUE(std::find(subgraph.Ops().begin(), subgraph.Ops().end(),
                          g.slice1) != subgraph.Ops().end());
  }
}

TEST(SplitCacheAttentionTest, HandlesReversedAddInputsConsistentWithSlices) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();

  // 1. Decode (`S=1280, T=1`) with reversed `Add(encoded_slice, encoded_past)`
  //    and canonical shared slices matches in Adaptive mode (matching QK) and
  //    rewrites cleanly.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.s = 1280;
    cfg.t = 1;
    cfg.reverse_add = true;
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionAdaptiveTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    int bmm_count = 0, transpose_count = 0, slice_count = 0;
    for (const auto& op : subgraph.Ops()) {
      if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
        bmm_count++;
        LiteRtTensorT* v_in = op->Inputs()[0];
        LiteRtTensorT* prob_in = op->Inputs()[1];
        LiteRtOpT* def = prob_in->DefiningOp();
        ASSERT_NE(def, nullptr);
        ASSERT_EQ(def->OpCode(), kLiteRtOpCodeTflSlice);
        if (v_in == g.v_past) {
          EXPECT_THAT(ReadConstI32Weights(*def->Inputs()[1]),
                      ElementsAre(0, 0, 0, 0));
          EXPECT_THAT(ReadConstI32Weights(*def->Inputs()[2]),
                      ElementsAre(1, cfg.bk, cfg.s, cfg.gt));
        } else {
          EXPECT_EQ(v_in, g.v_slice);
          EXPECT_THAT(ReadConstI32Weights(*def->Inputs()[1]),
                      ElementsAre(0, 0, cfg.s, 0));
          EXPECT_THAT(ReadConstI32Weights(*def->Inputs()[2]),
                      ElementsAre(1, cfg.bk, cfg.t, cfg.gt));
        }
      } else if (op->OpCode() == kLiteRtOpCodeTflTranspose) {
        transpose_count++;
      } else if (op->OpCode() == kLiteRtOpCodeTflSlice) {
        slice_count++;
      }
    }
    EXPECT_EQ(bmm_count, 2);
    EXPECT_EQ(transpose_count, 2);
    EXPECT_EQ(slice_count, 2);
  }

  // 2. Prefill (`S=1, T=128`) with reversed `Add(encoded_slice, encoded_past)`
  //    and canonical shared slices MUST NOT match in Adaptive mode (matching QK
  //    prefill skip without split QK/PV rewrite).
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.s = 1;
    cfg.t = 128;
    cfg.reverse_add = true;
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionAdaptiveTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusPatternNoMatch);
  }

  // 3. Equal lengths (`S=2, T=2`) with reversed `Add(encoded_slice,
  // encoded_past)`
  //    still pairs `[0..2)` with `v_past` and `[2..4)` with `v_slice`.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    PvGraphConfig cfg;
    cfg.s = 2;
    cfg.t = 2;
    cfg.reverse_add = true;
    PvGraph g = BuildPvSharedSliceGraph(ctx, subgraph, cfg);

    LiteRtBuilderT builder;
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, g.add_pv),
        kLiteRtStatusOk);
    builder.ApplyChanges(&subgraph);

    for (const auto& op : subgraph.Ops()) {
      if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
        LiteRtTensorT* v_in = op->Inputs()[0];
        LiteRtOpT* def = op->Inputs()[1]->DefiningOp();
        ASSERT_NE(def, nullptr);
        ASSERT_EQ(def->OpCode(), kLiteRtOpCodeTflSlice);
        if (v_in == g.v_past) {
          EXPECT_THAT(ReadConstI32Weights(*def->Inputs()[1]),
                      ElementsAre(0, 0, 0, 0));
        } else {
          EXPECT_EQ(v_in, g.v_slice);
          EXPECT_THAT(ReadConstI32Weights(*def->Inputs()[1]),
                      ElementsAre(0, 0, cfg.s, 0));
        }
      }
    }
  }

  // 4. Reversed `Add(encoded_slice[1], encoded_past[1024])` without shared
  //    slices bails cleanly in Adaptive mode.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    const int32_t kBK = 1, kGT = 4, kT = 1, kS = 1024, kH = 16;
    auto& probs_slice = subgraph.EmplaceTensor();
    probs_slice.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kT}));
    auto& probs_past = subgraph.EmplaceTensor();
    probs_past.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kS}));
    auto& v_slice = subgraph.EmplaceTensor();
    v_slice.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kH, kT}));
    auto& v_past = subgraph.EmplaceTensor();
    v_past.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kH, kS}));

    BatchMatmulOptions adj_y_opts;
    adj_y_opts.adj_x = false;
    adj_y_opts.adj_y = true;
    adj_y_opts.asymmetric_quantize_input = false;
    auto& encoded_slice = subgraph.EmplaceTensor();
    encoded_slice.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
    BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                       {&probs_slice, &v_slice}, {&encoded_slice}, adj_y_opts);
    auto& encoded_past = subgraph.EmplaceTensor();
    encoded_past.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
    BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                       {&probs_past, &v_past}, {&encoded_past}, adj_y_opts);
    auto& encoded = subgraph.EmplaceTensor();
    encoded.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kBK, kGT, kH}));
    AddOptions add_opts;
    add_opts.fused_activation_function = 0;
    auto& add_pv = BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd,
                                      {&encoded_slice, &encoded_past},
                                      {&encoded}, add_opts);

    LiteRtBuilderT builder;
    EXPECT_EQ(SplitCacheAttentionAdaptiveTransformation(ctx, &builder, &add_pv),
              kLiteRtStatusPatternNoMatch);
  }
}

TEST(SplitCacheAttentionTest,
     RewritesInt8SplitCacheAttentionWithAsymmetricQuantization) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  FullAttentionConfig cfg;
  cfg.bk = 2;
  cfg.gt = 4;
  cfg.s = 16;
  cfg.t = 1;
  cfg.h = 8;
  cfg.element_type = kLiteRtElementTypeInt8;
  cfg.asymmetric_quantize_input = true;
  auto model = BuildFullAttentionModel(ctx, cfg);

  ASSERT_EQ(ApplyNativeTransformations(
                *model, kLiteRtCompilerOptionsSplitCacheAttentionAdaptive),
            kLiteRtStatusOk);

  auto& subgraph = *model->MainSubgraph();
  int bmm_count = 0, transpose_count = 0, slice_count = 0;
  for (const auto& op : subgraph.Ops()) {
    if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
      bmm_count++;
      auto opts = GetOptionsAs<BatchMatmulOptions>(ctx, op);
      ASSERT_TRUE(opts.HasValue());
      EXPECT_FALSE(opts->adj_x);
      EXPECT_FALSE(opts->adj_y);
      EXPECT_TRUE(opts->asymmetric_quantize_input);
    } else if (op->OpCode() == kLiteRtOpCodeTflTranspose) {
      transpose_count++;
    } else if (op->OpCode() == kLiteRtOpCodeTflSlice) {
      slice_count++;
    }
  }
  EXPECT_EQ(bmm_count, 4);
  EXPECT_EQ(transpose_count, 4);
  EXPECT_EQ(slice_count, 2);

  litert::internal::ShapeInferenceEngine engine(model.get());
  EXPECT_EQ(engine.InferShapes(/*validation_only=*/true), kLiteRtStatusOk);
}

template <typename T, typename FillFn>
void ExpectRoundTripMatchesRuntime(
    const LiteRtCompilerContext* ctx, const FullAttentionConfig& cfg,
    LiteRtCompilerOptionsSplitCacheAttention mode, FillFn fill_fn, T tol) {
  auto ref_model = BuildFullAttentionModel(ctx, cfg);
  auto ref_fb = SerializeModel(std::move(*ref_model));
  ASSERT_TRUE(ref_fb.HasValue());
  EXPECT_TRUE(VerifyFlatbuffer(ref_fb->Span()));

  auto tx_model = BuildFullAttentionModel(ctx, cfg);
  ASSERT_EQ(ApplyNativeTransformations(*tx_model, mode), kLiteRtStatusOk);
  auto tx_fb = SerializeModel(std::move(*tx_model));
  ASSERT_TRUE(tx_fb.HasValue());
  EXPECT_TRUE(VerifyFlatbuffer(tx_fb->Span()));

  auto reloaded = LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(tx_fb->Data(), tx_fb->Size()));
  ASSERT_TRUE(reloaded.HasValue());
  ExpectOpCountsAndNoAdj(ctx, *(*reloaded)->MainSubgraph(),
                         /*expected_bmm=*/4, /*expected_transpose=*/4,
                         /*expected_slice=*/2);

  std::vector<T> ref_out, tx_out;
  RunFlatbuffer<T>(ref_fb->Span(), fill_fn, &ref_out);
  RunFlatbuffer<T>(tx_fb->Span(), fill_fn, &tx_out);
  ASSERT_EQ(tx_out.size(), ref_out.size());
  EXPECT_GT(tx_out.size(), 0);
  for (size_t i = 0; i < ref_out.size(); ++i) {
    EXPECT_NEAR(tx_out[i], ref_out[i], tol) << "mismatch at index " << i;
  }
}

TEST(SplitCacheAttentionTest,
     TransformRoundTripsFlatbufferAndMatchesTflRuntimeNumericsFloat32) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  auto fill_f32 = [](size_t input_idx, float* dst, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      dst[i] = std::sin(static_cast<float>(i + 1) * 0.17f +
                        static_cast<float>(input_idx) * 0.37f) *
               0.5f;
    }
  };
  ExpectRoundTripMatchesRuntime<float>(
      ctx,
      {/*bk=*/2, /*gt=*/2, /*s=*/5, /*t=*/1, /*h=*/4, kLiteRtElementTypeFloat32,
       /*asymmetric_quantize_input=*/false, /*reverse_pv_add=*/false},
      kLiteRtCompilerOptionsSplitCacheAttentionAdaptive, fill_f32, 1e-4f);
  ExpectRoundTripMatchesRuntime<float>(
      ctx,
      {/*bk=*/1, /*gt=*/2, /*s=*/3, /*t=*/3, /*h=*/4, kLiteRtElementTypeFloat32,
       /*asymmetric_quantize_input=*/false, /*reverse_pv_add=*/true},
      kLiteRtCompilerOptionsSplitCacheAttentionTransposed, fill_f32, 1e-4f);
}

TEST(SplitCacheAttentionTest,
     TransformRoundTripsFlatbufferAndMatchesTflRuntimeNumericsInt8) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  auto fill_i8 = [](size_t input_idx, int8_t* dst, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      dst[i] = static_cast<int8_t>(
          static_cast<int>((i * 7 + input_idx * 13) % 41) - 20);
    }
  };
  ExpectRoundTripMatchesRuntime<int8_t>(
      ctx,
      {/*bk=*/1, /*gt=*/2, /*s=*/4, /*t=*/1, /*h=*/4, kLiteRtElementTypeInt8,
       /*asymmetric_quantize_input=*/false, /*reverse_pv_add=*/true},
      kLiteRtCompilerOptionsSplitCacheAttentionAdaptive, fill_i8, 1);
}

TEST(SplitCacheAttentionTest,
     PreservesTopologicalOrderWithInterleavedKeySliceProducer) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);

  const int32_t kBK = 1, kGT = 2, kS = 4, kT = 1, kH = 4;
  auto make_f32 = [&](std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
    auto& t = subgraph.EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    return t;
  };

  auto& q = make_f32({1, kBK, kGT, kH});
  auto& k_past = make_f32({1, kBK, kS, kH});
  auto& k_slice_in = make_f32({1, kBK, kT, kH});
  auto& k_bias = make_f32({1, kBK, kT, kH});
  auto& logits0 = make_f32({1, kBK, kGT, kS});
  auto& k_slice = make_f32({1, kBK, kT, kH});
  auto& logits1 = make_f32({1, kBK, kGT, kT});
  auto& logits = make_f32({1, kBK, kGT, kS + kT});

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  // Valid topological order where `k_slice`'s producer (`Add`) sits between
  // `bmm0` and `bmm1`.
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_past},
                     {&logits0}, adj_y_opts);
  AddOptions add_opts;
  add_opts.fused_activation_function = 0;
  LiteRtOpT& k_slice_producer = BuildOpWithOptions(
      ctx, subgraph, kLiteRtOpCodeTflAdd, {&k_slice_in, &k_bias}, {&k_slice},
      add_opts);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice},
                     {&logits1}, adj_y_opts);
  ConcatenationOptions concat_opts;
  concat_opts.axis = 3;
  concat_opts.fused_activation_function = 0;
  LiteRtOpT& concat =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                         {&logits0, &logits1}, {&logits}, concat_opts);

  subgraph.Inputs().assign({&q, &k_past, &k_slice_in, &k_bias});
  subgraph.Outputs().assign({&logits});

  LiteRtBuilderT builder;
  builder.SetTargetSubgraph(&subgraph);
  ASSERT_EQ(SplitCacheAttentionAdaptiveTransformation(ctx, &builder, &concat),
            kLiteRtStatusOk);
  builder.ApplyChanges(&subgraph);

  // Verify every op's inputs are defined strictly before the op in `Ops()`.
  auto pos = [&](const LiteRtOpT* target) -> size_t {
    for (size_t i = 0; i < subgraph.Ops().size(); ++i) {
      if (subgraph.Ops()[i] == target) return i;
    }
    return subgraph.Ops().size();
  };
  const size_t producer_idx = pos(&k_slice_producer);
  ASSERT_LT(producer_idx, subgraph.Ops().size());
  for (size_t i = 0; i < subgraph.Ops().size(); ++i) {
    for (const LiteRtTensorT* in : subgraph.Ops()[i]->Inputs()) {
      if (in->DefiningOp() != nullptr) {
        EXPECT_LT(pos(in->DefiningOp()), i)
            << "op at index " << i << " reads input defined at index "
            << pos(in->DefiningOp());
      }
    }
  }
}

TEST(SplitCacheAttentionTest,
     RejectsMixedFloatAndQuantizedBmmAndAllowsA16W8Quantized) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();

  // Case 1: Hybrid Float32 x Int8 -> Float32 must NOT be swapped.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    auto make_f32 = [&](std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
      auto& t = subgraph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
      return t;
    };
    auto make_i8 = [&](std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
      auto& t = subgraph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, dims));
      t.SetQarams(MakePerTensorQuantization(0.02f, 0));
      return t;
    };
    auto& q = make_f32({1, 1, 2, 4});
    auto& k_past = make_i8({1, 1, 4, 4});
    auto& k_slice = make_i8({1, 1, 1, 4});
    auto& logits0 = make_f32({1, 1, 2, 4});
    auto& logits1 = make_f32({1, 1, 2, 1});
    auto& logits = make_f32({1, 1, 2, 5});

    BatchMatmulOptions adj_y_opts;
    adj_y_opts.adj_x = false;
    adj_y_opts.adj_y = true;
    BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                       {&q, &k_past}, {&logits0}, adj_y_opts);
    BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                       {&q, &k_slice}, {&logits1}, adj_y_opts);
    ConcatenationOptions concat_opts;
    concat_opts.axis = 3;
    concat_opts.fused_activation_function = 0;
    LiteRtOpT& concat =
        BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                           {&logits0, &logits1}, {&logits}, concat_opts);
    subgraph.Inputs().assign({&q, &k_past, &k_slice});
    subgraph.Outputs().assign({&logits});

    LiteRtBuilderT builder;
    builder.SetTargetSubgraph(&subgraph);
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, &concat),
        kLiteRtStatusPatternNoMatch);
  }

  // Case 2: A16W8 quantized Int16 x Int8 -> Int16 IS allowed.
  {
    litert::internal::BufferManager buffer_manager;
    LiteRtSubgraphT subgraph(&buffer_manager);
    auto make_q = [&](LiteRtElementType et,
                      std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
      auto& t = subgraph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(et, dims));
      t.SetQarams(MakePerTensorQuantization(0.01f, 0));
      return t;
    };
    auto& q = make_q(kLiteRtElementTypeInt16, {1, 1, 2, 4});
    auto& k_past = make_q(kLiteRtElementTypeInt8, {1, 1, 4, 4});
    auto& k_slice = make_q(kLiteRtElementTypeInt8, {1, 1, 1, 4});
    auto& logits0 = make_q(kLiteRtElementTypeInt16, {1, 1, 2, 4});
    auto& logits1 = make_q(kLiteRtElementTypeInt16, {1, 1, 2, 1});
    auto& logits = make_q(kLiteRtElementTypeInt16, {1, 1, 2, 5});

    BatchMatmulOptions adj_y_opts;
    adj_y_opts.adj_x = false;
    adj_y_opts.adj_y = true;
    BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                       {&q, &k_past}, {&logits0}, adj_y_opts);
    BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                       {&q, &k_slice}, {&logits1}, adj_y_opts);
    ConcatenationOptions concat_opts;
    concat_opts.axis = 3;
    concat_opts.fused_activation_function = 0;
    LiteRtOpT& concat =
        BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                           {&logits0, &logits1}, {&logits}, concat_opts);
    subgraph.Inputs().assign({&q, &k_past, &k_slice});
    subgraph.Outputs().assign({&logits});

    LiteRtBuilderT builder;
    builder.SetTargetSubgraph(&subgraph);
    EXPECT_EQ(
        SplitCacheAttentionTransposedTransformation(ctx, &builder, &concat),
        kLiteRtStatusOk);
  }
}

TEST(SplitCacheAttentionTest, SkipsWhenIntermediateTensorIsSubgraphOutput) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);
  auto make_f32 = [&](std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
    auto& t = subgraph.EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    return t;
  };
  auto& q = make_f32({1, 1, 2, 4});
  auto& k_past = make_f32({1, 1, 4, 4});
  auto& k_slice = make_f32({1, 1, 1, 4});
  auto& logits0 = make_f32({1, 1, 2, 4});
  auto& logits1 = make_f32({1, 1, 2, 1});
  auto& logits = make_f32({1, 1, 2, 5});

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_past},
                     {&logits0}, adj_y_opts);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice},
                     {&logits1}, adj_y_opts);
  ConcatenationOptions concat_opts;
  concat_opts.axis = 3;
  concat_opts.fused_activation_function = 0;
  LiteRtOpT& concat =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflConcatenation,
                         {&logits0, &logits1}, {&logits}, concat_opts);

  subgraph.Inputs().assign({&q, &k_past, &k_slice});
  // `logits0` is exposed as a subgraph output, so erasing `bmm0` is unsafe.
  subgraph.Outputs().assign({&logits, &logits0});

  LiteRtBuilderT builder;
  builder.SetTargetSubgraph(&subgraph);
  EXPECT_EQ(SplitCacheAttentionTransposedTransformation(ctx, &builder, &concat),
            kLiteRtStatusPatternNoMatch);
}

TEST(SplitCacheAttentionTest,
     AdaptiveSkipsPVWithoutSharedSlicesEvenWhenOperandsReversed) {
  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  litert::internal::BufferManager buffer_manager;
  LiteRtSubgraphT subgraph(&buffer_manager);
  auto make_f32 = [&](std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
    auto& t = subgraph.EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    return t;
  };
  // Prefill with S=1, T=8 and reversed Add(encoded_slice[8], encoded_past[1])
  // without shared slices: Adaptive must not misfire.
  auto& probs_slice = make_f32({1, 2, 8, 8});
  auto& v_slice = make_f32({1, 2, 4, 8});
  auto& probs_past = make_f32({1, 2, 8, 1});
  auto& v_past = make_f32({1, 2, 4, 1});
  auto& encoded_slice = make_f32({1, 2, 8, 4});
  auto& encoded_past = make_f32({1, 2, 8, 4});
  auto& encoded = make_f32({1, 2, 8, 4});

  BatchMatmulOptions adj_y_opts;
  adj_y_opts.adj_x = false;
  adj_y_opts.adj_y = true;
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs_slice, &v_slice}, {&encoded_slice}, adj_y_opts);
  BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflBatchMatmul,
                     {&probs_past, &v_past}, {&encoded_past}, adj_y_opts);
  AddOptions add_opts;
  add_opts.fused_activation_function = 0;
  LiteRtOpT& add =
      BuildOpWithOptions(ctx, subgraph, kLiteRtOpCodeTflAdd,
                         {&encoded_slice, &encoded_past}, {&encoded}, add_opts);

  subgraph.Inputs().assign({&probs_slice, &v_slice, &probs_past, &v_past});
  subgraph.Outputs().assign({&encoded});

  LiteRtBuilderT builder;
  builder.SetTargetSubgraph(&subgraph);
  EXPECT_EQ(SplitCacheAttentionAdaptiveTransformation(ctx, &builder, &add),
            kLiteRtStatusPatternNoMatch);
}

}  // namespace
}  // namespace litert::compiler
