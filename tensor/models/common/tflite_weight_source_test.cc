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

#include "tensor/models/common/tflite_weight_source.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;

uint64_t ComputeContentHash(const Buffer& buf) {
  uint64_t state = 0xcbf29ce484222325ULL;
  buf.HashDeterministicContent(
      [](uint64_t* s, const std::byte* data, size_t size) {
        for (size_t i = 0; i < size; ++i) {
          *s ^= static_cast<uint8_t>(data[i]);
          *s *= 0x100000001b3ULL;
        }
      },
      &state);
  return state;
}

std::vector<uint8_t> PackSignedInt2(absl::Span<const int> vals) {
  std::vector<uint8_t> out((vals.size() + 3) / 4, 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint8_t masked = static_cast<uint8_t>(vals[i] & 0x3);
    out[i / 4] |= static_cast<uint8_t>(masked << ((i % 4) * 2));
  }
  return out;
}

std::vector<uint8_t> PackSignedInt4(absl::Span<const int> vals) {
  std::vector<uint8_t> out((vals.size() + 1) / 2, 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint8_t masked = static_cast<uint8_t>(vals[i] & 0xF);
    out[i / 2] |= static_cast<uint8_t>(masked << ((i % 2) * 4));
  }
  return out;
}

template <typename T>
std::vector<uint8_t> SpanToBytes(absl::Span<const T> vals) {
  std::vector<uint8_t> out(vals.size() * sizeof(T));
  if (!vals.empty()) {
    std::copy_n(reinterpret_cast<const uint8_t*>(vals.data()), out.size(),
                out.data());
  }
  return out;
}

std::vector<uint8_t> FloatVectorToBytes(absl::Span<const float> vals) {
  return SpanToBytes(vals);
}

// Builds a TFLite FlatBuffer containing a "decode" subgraph with:
// - tensor 0: activation input
// - tensor 1: I2 quantized FC weight [2, 4] with all-zero zero-points
// - tensor 2: I4 quantized weight [2, 4] with non-zero zero-points
// - tensor 3: FP32 norm vector [4] consumed by
// STABLEHLO_COMPOSITE:odml.rms_norm
// - tensor 4..6: op outputs
std::string BuildSyntheticDecodeModel(absl::Span<const int> i2_vals,
                                      absl::Span<const float> i2_scales,
                                      absl::Span<const int> i4_vals,
                                      absl::Span<const float> i4_scales,
                                      absl::Span<const int64_t> i4_zps,
                                      absl::Span<const float> norm_vals,
                                      std::string* appended_section = nullptr) {
  flatbuffers::FlatBufferBuilder fbb;

  const auto buf0 = tflite::CreateBuffer(fbb);  // empty buffer for activations
  const std::vector<uint8_t> i2_bytes = PackSignedInt2(i2_vals);
  const std::vector<uint8_t> i4_bytes = PackSignedInt4(i4_vals);
  const std::vector<uint8_t> norm_bytes = FloatVectorToBytes(norm_vals);

  // If `appended_section != nullptr`, place `i2_bytes` out-of-band using
  // Buffer.offset + Buffer.size (appended after the finished FlatBuffer).
  uint64_t i2_offset_placeholder = 0;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(buf0);
  flatbuffers::Offset<tflite::Buffer> buf1;
  if (appended_section != nullptr) {
    buf1 = tflite::CreateBuffer(fbb, 0, /*offset=*/0xdeadbeefULL,
                                /*size=*/i2_bytes.size());
  } else {
    buf1 = tflite::CreateBuffer(fbb, fbb.CreateVector(i2_bytes));
  }
  buffers.push_back(buf1);
  buffers.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(i4_bytes)));
  buffers.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(norm_bytes)));

  const auto q_i2 = tflite::CreateQuantizationParameters(
      fbb, /*min=*/0, /*max=*/0,
      fbb.CreateVector(i2_scales.data(), i2_scales.size()),
      fbb.CreateVector(std::vector<int64_t>{0, 0}),
      tflite::QuantizationDetails_NONE, 0, /*quantized_dimension=*/0);
  const auto q_i4 = tflite::CreateQuantizationParameters(
      fbb, /*min=*/0, /*max=*/0,
      fbb.CreateVector(i4_scales.data(), i4_scales.size()),
      fbb.CreateVector(i4_zps.data(), i4_zps.size()),
      tflite::QuantizationDetails_NONE, 0, /*quantized_dimension=*/0);

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  // 0: activation [1, 4]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{1, 4}),
      tflite::TensorType_FLOAT32, 0, fbb.CreateString("act_in")));
  // 1: I2 [2, 4]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{2, 4}),
      tflite::TensorType_INT2, 1, fbb.CreateString("w_i2"), q_i2));
  // 2: I4 [2, 4]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{2, 4}),
      tflite::TensorType_INT4, 2, fbb.CreateString("w_i4"), q_i4));
  // 3: FP32 [4]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{4}),
      tflite::TensorType_FLOAT32, 3, fbb.CreateString("jax2tf_arg_0")));
  // 4: norm out [1, 4]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{1, 4}),
      tflite::TensorType_FLOAT32, 0,
      fbb.CreateString("layer_0.pre_attention_norm/composite")));
  // 5: fc out [1, 2]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{1, 2}),
      tflite::TensorType_FLOAT32, 0, fbb.CreateString("layer_0.q_proj/fc")));
  // 6: mul out [1, 2]
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{1, 2}),
      tflite::TensorType_FLOAT32, 0, fbb.CreateString("layer_0.out/mul")));

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes;
  op_codes.push_back(tflite::CreateOperatorCode(
      fbb, /*deprecated_builtin_code=*/127, /*custom_code=*/0, /*version=*/1,
      tflite::BuiltinOperator_STABLEHLO_COMPOSITE));
  op_codes.push_back(tflite::CreateOperatorCode(
      fbb, /*deprecated_builtin_code=*/0, /*custom_code=*/0, /*version=*/1,
      tflite::BuiltinOperator_FULLY_CONNECTED));
  op_codes.push_back(tflite::CreateOperatorCode(
      fbb, /*deprecated_builtin_code=*/0, /*custom_code=*/0, /*version=*/1,
      tflite::BuiltinOperator_MUL));

  const auto composite_opts = tflite::CreateStableHLOCompositeOptions(
      fbb, fbb.CreateString("odml.rms_norm"),
      /*decomposition_subgraph_index=*/0,
      /*composite_attributes=*/0, tflite::CustomOptionsFormat_FLEXBUFFERS, 1);

  std::vector<flatbuffers::Offset<tflite::Operator>> ops;
  ops.push_back(tflite::CreateOperator(
      fbb, /*opcode_index=*/0, fbb.CreateVector(std::vector<int32_t>{0, 3}),
      fbb.CreateVector(std::vector<int32_t>{4}), tflite::BuiltinOptions_NONE, 0,
      /*custom_options=*/0, tflite::CustomOptionsFormat_FLEXBUFFERS,
      /*mutating_variable_inputs=*/0,
      /*intermediates=*/0, /*large_custom_options_offset=*/0,
      /*large_custom_options_size=*/0,
      tflite::BuiltinOptions2_StableHLOCompositeOptions,
      composite_opts.Union()));
  ops.push_back(tflite::CreateOperator(
      fbb, /*opcode_index=*/1, fbb.CreateVector(std::vector<int32_t>{4, 1}),
      fbb.CreateVector(std::vector<int32_t>{5})));
  ops.push_back(tflite::CreateOperator(
      fbb, /*opcode_index=*/2, fbb.CreateVector(std::vector<int32_t>{5, 2}),
      fbb.CreateVector(std::vector<int32_t>{6})));

  const auto decode_sg = tflite::CreateSubGraph(
      fbb, fbb.CreateVector(tensors), fbb.CreateVector(std::vector<int32_t>{0}),
      fbb.CreateVector(std::vector<int32_t>{6}), fbb.CreateVector(ops),
      fbb.CreateString("decode_sg"));

  const auto sig = tflite::CreateSignatureDef(fbb, /*inputs=*/0, /*outputs=*/0,
                                              fbb.CreateString("decode"),
                                              /*subgraph_index=*/0);

  const auto model = tflite::CreateModel(
      fbb, /*version=*/3, fbb.CreateVector(op_codes),
      fbb.CreateVector(
          std::vector<flatbuffers::Offset<tflite::SubGraph>>{decode_sg}),
      fbb.CreateString("test_model"), fbb.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0,
      fbb.CreateVector(
          std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
  tflite::FinishModelBuffer(fbb, model);

  std::string out(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                  fbb.GetSize());
  if (appended_section != nullptr) {
    // Patch the dummy 0xdeadbeef offset to point immediately past the finished
    // FlatBuffer header so Buffer.offset/size points cleanly to `i2_bytes`.
    const size_t real_offset = out.size();
    const uint64_t sentinel = 0xdeadbeefULL;
    const auto pos = out.find(std::string(
        reinterpret_cast<const char*>(&sentinel), sizeof(sentinel)));
    EXPECT_NE(pos, std::string::npos);
    i2_offset_placeholder = static_cast<uint64_t>(real_offset);
    std::copy_n(reinterpret_cast<const char*>(&i2_offset_placeholder),
                sizeof(i2_offset_placeholder), out.data() + pos);
    out.append(reinterpret_cast<const char*>(i2_bytes.data()), i2_bytes.size());
    *appended_section = out;
  }
  return out;
}

// Builds a multi-table PLE TFLite model with `tables.size()` [vocab, cols] INT4
// constant tensors consumed by `EMBEDDING_LOOKUP`.
std::string BuildSyntheticPleModel(
    int vocab, int cols, absl::Span<const std::vector<int>> table_vals,
    absl::Span<const std::vector<float>> table_scales) {
  flatbuffers::FlatBufferBuilder fbb;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb));  // 0: activation

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{1}), tflite::TensorType_INT32,
      0, fbb.CreateString("token_id")));

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes;
  op_codes.push_back(tflite::CreateOperatorCode(
      fbb, /*deprecated_builtin_code=*/0, /*custom_code=*/0, /*version=*/1,
      tflite::BuiltinOperator_EMBEDDING_LOOKUP));

  std::vector<flatbuffers::Offset<tflite::Operator>> ops;
  for (size_t i = 0; i < table_vals.size(); ++i) {
    const std::vector<uint8_t> packed = PackSignedInt4(table_vals[i]);
    buffers.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(packed)));
    const int buf_idx = static_cast<int>(i + 1);
    const auto q = tflite::CreateQuantizationParameters(
        fbb, 0, 0,
        fbb.CreateVector(table_scales[i].data(), table_scales[i].size()),
        fbb.CreateVector(std::vector<int64_t>(vocab, 0)),
        tflite::QuantizationDetails_NONE, 0, 0);
    const int table_t = static_cast<int>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        fbb, fbb.CreateVector(std::vector<int32_t>{vocab, cols}),
        tflite::TensorType_INT4, buf_idx,
        fbb.CreateString(absl::StrCat("ple_table_", i)), q));
    const int out_t = static_cast<int>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        fbb, fbb.CreateVector(std::vector<int32_t>{1, cols}),
        tflite::TensorType_FLOAT32, 0,
        fbb.CreateString(absl::StrCat("ple_out_", i))));
    ops.push_back(tflite::CreateOperator(
        fbb, /*opcode_index=*/0,
        fbb.CreateVector(std::vector<int32_t>{0, table_t}),
        fbb.CreateVector(std::vector<int32_t>{out_t})));
  }

  const auto sg = tflite::CreateSubGraph(
      fbb, fbb.CreateVector(tensors), fbb.CreateVector(std::vector<int32_t>{0}),
      fbb.CreateVector(std::vector<int32_t>{2}), fbb.CreateVector(ops));
  const auto sig = tflite::CreateSignatureDef(
      fbb, 0, 0, fbb.CreateString("per_layer_embedder"), 0);
  const auto model = tflite::CreateModel(
      fbb, 3, fbb.CreateVector(op_codes),
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("ple"), fbb.CreateVector(buffers), 0, 0,
      fbb.CreateVector(
          std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
  tflite::FinishModelBuffer(fbb, model);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

std::string BuildExternalBufferModel(absl::Span<const int8_t> weights,
                                     std::string* out_external_section,
                                     absl::string_view packing = "") {
  flatbuffers::FlatBufferBuilder fbb;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb));

  std::vector<uint8_t> raw_bytes(weights.size());
  std::copy_n(reinterpret_cast<const uint8_t*>(weights.data()),
              raw_bytes.size(), raw_bytes.data());
  *out_external_section = absl::StrCat(
      "HEADER_PAD",
      absl::string_view(reinterpret_cast<const char*>(raw_bytes.data()),
                        raw_bytes.size()));

  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> ext_bufs;
  ext_bufs.push_back(tflite::CreateExternalBuffer(
      fbb, /*id=*/7, /*group=*/0, /*offset=*/10, /*length=*/raw_bytes.size(),
      packing.empty() ? 0 : fbb.CreateString(packing)));

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{2, 4}),
      tflite::TensorType_INT8, /*buffer=*/0, fbb.CreateString("ext_i8"),
      /*quantization=*/0, /*is_variable=*/false, /*sparsity=*/0,
      /*shape_signature=*/0, /*has_rank=*/false, /*variant_tensors=*/0,
      /*external_buffer=*/7));

  const auto sg = tflite::CreateSubGraph(fbb, fbb.CreateVector(tensors), 0, 0,
                                         0, fbb.CreateString("ext_sg"));
  const auto model = tflite::CreateModel(
      fbb, 3, 0,
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("ext"), fbb.CreateVector(buffers), 0, 0, 0, 0,
      fbb.CreateVector(ext_bufs));
  tflite::FinishModelBuffer(fbb, model);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

TEST(TfliteWeightSourceTest,
     InspectsConsumersAndLoadsQuantizedAndFloatTensors) {
  const std::vector<int> i2_vals = {0, 1, -2, -1, 1, -1, 0, 1};
  const std::vector<float> i2_scales = {0.25f, 0.5f};
  const std::vector<int> i4_vals = {0, 1, -8, 7, -3, 4, 2, -1};
  const std::vector<float> i4_scales = {0.1f, 0.2f};
  const std::vector<int64_t> i4_zps = {1, -2};
  const std::vector<float> norm_vals = {1.5f, -0.5f, 0.25f, 2.0f};

  const std::string fb = BuildSyntheticDecodeModel(
      i2_vals, i2_scales, i4_vals, i4_scales, i4_zps, norm_vals);

  ASSERT_OK_AND_ASSIGN(const auto source,
                       TfliteWeightSource::Open({.prefill_decode = fb}));
  EXPECT_THAT(
      source->FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "decode"),
      ::absl_testing::IsOkAndHolds(0));
  EXPECT_THAT(
      source->FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "missing"),
      StatusIs(absl::StatusCode::kNotFound));

  ASSERT_OK_AND_ASSIGN(
      const TfliteSubgraphInfo info,
      source->InspectSubgraph(TfliteModelRole::kPrefillDecode, 0));
  ASSERT_EQ(info.tensors.size(), 7);

  // Verify STABLEHLO_COMPOSITE:odml.rms_norm consumer topology.
  const TfliteTensorMeta& norm_meta = info.tensors[3];
  EXPECT_EQ(norm_meta.name, "jax2tf_arg_0");
  ASSERT_EQ(norm_meta.consumers.size(), 1);
  EXPECT_EQ(norm_meta.consumers[0].op_name,
            "STABLEHLO_COMPOSITE:odml.rms_norm");
  EXPECT_EQ(norm_meta.consumers[0].input_slot, 1);
  EXPECT_THAT(norm_meta.consumers[0].output_names,
              ElementsAre("layer_0.pre_attention_norm/composite"));

  // Verify INT2 FC metadata (all-zero zero points collapsed symmetrically).
  const TfliteTensorMeta& i2_meta = info.tensors[1];
  EXPECT_EQ(i2_meta.type, Type::kI2);
  EXPECT_FALSE(i2_meta.has_non_zero_zp);
  EXPECT_THAT(i2_meta.min_abs_scale, FloatNear(0.25f, 1e-6f));
  ASSERT_EQ(i2_meta.consumers.size(), 1);
  EXPECT_EQ(i2_meta.consumers[0].op_name, "FULLY_CONNECTED");
  EXPECT_EQ(i2_meta.consumers[0].input_slot, 1);

  // Non-zero zero points preserved on INT4.
  EXPECT_TRUE(info.tensors[2].has_non_zero_zp);

  // Load tensors through LazyTensorMapping with skip_weight_data support.
  TfliteWeightMapping mapping;
  mapping.graph_to_tflite["embed_i2"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1}};
  mapping.graph_to_tflite["w_i4"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 2}};
  mapping.graph_to_tflite["norm"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 3},
      .reshape = Shape{1, 4}};

  auto skip_fn = std::make_shared<std::function<bool(absl::string_view)>>(
      [](absl::string_view name) { return name == "w_i4"; });
  ::litert::tensor::examples::LazyTensorMapping lazy =
      TfliteWeightSource::CreateTensorMapping(source, std::move(mapping),
                                              skip_fn);

  ASSERT_OK_AND_ASSIGN(TensorHandle embed_h, lazy.Get("embed_i2"));
  EXPECT_EQ(embed_h.GetType(), Type::kI2);
  ASSERT_NE(embed_h.GetQuantization(), nullptr);
  ASSERT_OK_AND_ASSIGN(
      const auto& pcq_i2,
      embed_h.GetQuantization()->As<PerChannelAffineQuantization>());
  EXPECT_TRUE(pcq_i2.zero_points.IsSymmetric());
  ASSERT_OK_AND_ASSIGN(Buffer & embed_buf, embed_h.GetBuffer());
  EXPECT_TRUE(embed_buf.HasDeterministicRawHash());
  const uint64_t h1 = ComputeContentHash(embed_buf);
  const uint64_t h2 = ComputeContentHash(embed_buf);
  EXPECT_EQ(h1, h2);

  // Verify INT2 TryReadRowAsFp32 dequantization.
  std::array<float, 4> row{};
  EXPECT_TRUE(embed_buf.TryReadRowAsFp32(0, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-6f), {0.0f, 0.25f, -0.5f, -0.25f}));
  EXPECT_TRUE(embed_buf.TryReadRowAsFp32(1, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-6f), {0.5f, -0.5f, 0.0f, 0.5f}));

  // Non-file-backed ReleaseMaterializedData must preserve data intact.
  embed_buf.ReleaseMaterializedData();
  EXPECT_TRUE(embed_buf.TryReadRowAsFp32(0, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-6f), {0.0f, 0.25f, -0.5f, -0.25f}));

  // Metadata-only stub when skip_weight_data returns true.
  ASSERT_OK_AND_ASSIGN(TensorHandle skipped_h, lazy.Get("w_i4"));
  EXPECT_EQ(skipped_h.GetType(), Type::kI4);
  EXPECT_THAT(skipped_h.GetShape(), ElementsAre(2, 4));
  EXPECT_THAT(skipped_h.GetBuffer(), StatusIs(absl::StatusCode::kNotFound));

  // Verify reshape on Read/Load.
  ASSERT_OK_AND_ASSIGN(TensorHandle norm_h, lazy.Get("norm"));
  EXPECT_THAT(norm_h.GetShape(), ElementsAre(1, 4));
  EXPECT_THAT(
      source->ReadTensorAsFloatVector(
          TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 3}),
      ::absl_testing::IsOkAndHolds(Pointwise(FloatNear(1e-6f), norm_vals)));
}

TEST(TfliteWeightSourceTest, SupportsBufferOffsetSizeAndExternalBuffers) {
  const std::vector<int> i2_vals = {1, -2, 0, -1, -1, 1, -2, 0};
  const std::vector<float> i2_scales = {0.5f, 0.25f};
  std::string offset_section;
  BuildSyntheticDecodeModel(i2_vals, i2_scales, {0, 1, 2, 3, -1, -2, -3, -4},
                            {0.1f, 0.2f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f},
                            &offset_section);

  ASSERT_OK_AND_ASSIGN(const auto src, TfliteWeightSource::Open(
                                           {.prefill_decode = offset_section}));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle h,
      src->LoadTensor(
          "offset_i2",
          {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1}}));
  ASSERT_OK_AND_ASSIGN(Buffer & buf, h.GetBuffer());
  std::array<float, 4> row{};
  EXPECT_TRUE(buf.TryReadRowAsFp32(1, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-6f), {-0.25f, 0.25f, -0.5f, 0.0f}));

  // Truncated offset section must fail cleanly.
  std::string truncated = offset_section.substr(0, offset_section.size() - 1);
  ASSERT_OK_AND_ASSIGN(const auto bad_src,
                       TfliteWeightSource::Open({.prefill_decode = truncated}));
  EXPECT_THAT(bad_src->LoadTensor("offset_i2",
                                  {.single = TfliteTensorRef{
                                       TfliteModelRole::kPrefillDecode, 0, 1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // ExternalBuffer resolution.
  const std::vector<int8_t> ext_vals = {1, 2, 3, 4, -5, -6, -7, -8};
  std::string ext_payload;
  const std::string ext_fb = BuildExternalBufferModel(ext_vals, &ext_payload);
  ASSERT_OK_AND_ASSIGN(
      const auto ext_src,
      TfliteWeightSource::Open(
          {.prefill_decode = ext_fb, .prefill_decode_weights = ext_payload}));
  // A truncated FlatBuffer keeps a valid root table offset but its vectors
  // point past the end: verification must reject it before any access.
  EXPECT_THAT(TfliteWeightSource::Open(
                  {.prefill_decode =
                       absl::string_view(ext_fb).substr(0, ext_fb.size() / 2)}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle ext_h,
      ext_src->LoadTensor("ext", {.single = TfliteTensorRef{
                                      TfliteModelRole::kPrefillDecode, 0, 0}}));
  ASSERT_OK_AND_ASSIGN(Buffer & ext_buf, ext_h.GetBuffer());
  const auto locked = ext_buf.Lock();
  ASSERT_EQ(locked.size(), ext_vals.size());
  for (size_t i = 0; i < ext_vals.size(); ++i) {
    EXPECT_EQ(static_cast<int8_t>(locked.data()[i]), ext_vals[i]);
  }
}

TEST(TfliteWeightSourceTest,
     MultiTablePleRowReaderPreservesSubnormalsAndMatchesReference) {
  const float subnormal_tiny = 1e-40f;
  const float fp16_subnormal = 1.8e-5f;  // < 2^-14, must be preserved!
  const std::vector<std::vector<int>> table_vals = {
      {1, -2, 3, -4, 5, 6, -7, 0},
      {-1, 2, -3, 4, -5, -6, 7, 1},
  };
  const std::vector<std::vector<float>> table_scales = {
      {fp16_subnormal, 0.5f},
      {subnormal_tiny, 0.25f},
  };
  const std::string ple_fb = BuildSyntheticPleModel(
      /*vocab=*/2, /*cols=*/4, table_vals, table_scales);
  const std::string dummy_decode = BuildSyntheticDecodeModel(
      {0, 1, 0, 1, 0, 1, 0, 1}, {1.0f, 1.0f}, {0, 1, 0, 1, 0, 1, 0, 1},
      {1.0f, 1.0f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f});

  ASSERT_OK_AND_ASSIGN(
      const auto src, TfliteWeightSource::Open({.prefill_decode = dummy_decode,
                                                .per_layer_embedder = ple_fb}));
  ASSERT_OK_AND_ASSIGN(const int sg, src->FindSignatureSubgraph(
                                         TfliteModelRole::kPerLayerEmbedder,
                                         "per_layer_embedder"));
  TfliteWeightSpec ple_spec;
  ple_spec.multi_table_rows = {
      TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, sg, 1},
      TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, sg, 3},
  };
  ASSERT_OK_AND_ASSIGN(TensorHandle ple_h, src->LoadTensor("ple", ple_spec));
  EXPECT_EQ(ple_h.GetType(), Type::kFP32);
  EXPECT_THAT(ple_h.GetShape(), ElementsAre(2, 8));

  ASSERT_OK_AND_ASSIGN(Buffer & ple_buf, ple_h.GetBuffer());
  EXPECT_FALSE(ple_buf.IsMaterialized());
  EXPECT_TRUE(ple_buf.HasDeterministicRawHash());
  // Two INT4 [2, 4] tables with symmetric per-row FP32 scales: each table
  // stores 2 payload bytes + 4 scale bytes per row (12 total vs 32 for FP32).
  EXPECT_EQ(TryGetTfliteSourceRowBytes(ple_buf), 12u);
  TensorHandle plain_h({.name = "plain",
                        .type = Type::kFP32,
                        .shape = {2, 4},
                        .buffer = std::vector<float>(8, 0.0f)});
  ASSERT_OK_AND_ASSIGN(Buffer & plain_buf, plain_h.GetBuffer());
  EXPECT_EQ(TryGetTfliteSourceRowBytes(plain_buf), std::nullopt);

  std::array<float, 8> row0{};
  ASSERT_TRUE(ple_buf.TryReadRowAsFp32(0, absl::MakeSpan(row0)));
  // Table 0 preserves fp16_subnormal (1.8e-5), Table 1 clamps 1e-40 to FLT_MIN.
  const float min_normal = std::numeric_limits<float>::min();
  EXPECT_THAT(absl::MakeConstSpan(row0).subspan(0, 4),
              Pointwise(FloatNear(1e-7f),
                        {1.0f * fp16_subnormal, -2.0f * fp16_subnormal,
                         3.0f * fp16_subnormal, -4.0f * fp16_subnormal}));
  EXPECT_THAT(
      absl::MakeConstSpan(row0).subspan(4, 4),
      Pointwise(FloatNear(1e-39f), {-1.0f * min_normal, 2.0f * min_normal,
                                    -3.0f * min_normal, 4.0f * min_normal}));

  std::array<float, 8> row1{};
  ASSERT_TRUE(ple_buf.TryReadRowAsFp32(1, absl::MakeSpan(row1)));
  EXPECT_THAT(row1, Pointwise(FloatNear(1e-6f), {2.5f, 3.0f, -3.5f, 0.0f,
                                                 -1.25f, -1.5f, 1.75f, 0.25f}));
}

#if !defined(_WIN32)
TEST(TfliteWeightSourceTest, FileBackedMmapReleaseMaterializedDataIsSafe) {
  const std::vector<int> i2_vals = {1, -2, 0, -1, -1, 1, -2, 0};
  const std::vector<float> i2_scales = {0.25f, 0.5f};
  // Pad a larger tensor payload (> 3 pages) so interior MADV_DONTNEED is
  // tested.
  std::vector<float> big_norm(4096, 1.25f);
  big_norm[123] = -3.5f;
  const std::string fb = BuildSyntheticDecodeModel(
      i2_vals, i2_scales, {0, 1, 2, 3, -1, -2, -3, -4}, {0.1f, 0.2f}, {0, 0},
      big_norm);

  const std::string path =
      absl::StrCat(::testing::TempDir(), "/mmap_tflite_test.bin");
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(fb.data(), static_cast<std::streamsize>(fb.size()));
    ASSERT_TRUE(ofs.good());
  }

  const int fd = open(path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  void* mapped = mmap(nullptr, fb.size(), PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  ASSERT_NE(mapped, MAP_FAILED);

  bool keepalive_destroyed = false;
  std::shared_ptr<const void> keepalive(
      mapped, [len = fb.size(), &keepalive_destroyed](void* p) {
        munmap(p, len);
        keepalive_destroyed = true;
      });

  TensorHandle held = TensorHandle::Invalid();
  {
    ASSERT_OK_AND_ASSIGN(const auto src,
                         TfliteWeightSource::Open(
                             {.keepalive = std::move(keepalive),
                              .prefill_decode = absl::string_view(
                                  static_cast<const char*>(mapped), fb.size()),
                              .is_file_backed_mmap = true}));
    ASSERT_OK_AND_ASSIGN(
        held, src->LoadTensor("big_norm",
                              {.single = TfliteTensorRef{
                                   TfliteModelRole::kPrefillDecode, 0, 3}}));
  }
  EXPECT_FALSE(keepalive_destroyed);

  ASSERT_OK_AND_ASSIGN(Buffer & buf, held.GetBuffer());
  buf.ReleaseMaterializedData();
  EXPECT_FALSE(keepalive_destroyed);

  // Clean file-backed mmap faults data back cleanly after MADV_DONTNEED.
  const auto locked = buf.Lock();
  ASSERT_EQ(locked.size(), big_norm.size() * sizeof(float));
  const absl::Span<const float> values = locked.As<const float>();
  EXPECT_FLOAT_EQ(values[0], 1.25f);
  EXPECT_FLOAT_EQ(values[123], -3.5f);

  held = TensorHandle::Invalid();
  EXPECT_TRUE(keepalive_destroyed);
}
#endif  // !defined(_WIN32)

TEST(TfliteWeightSourceTest, BuffersHaveIdenticalContentDetectsDifferences) {
  const std::string a_fb = BuildSyntheticDecodeModel(
      {0, 1, -2, -1, 1, -1, 0, 1}, {0.25f, 0.5f}, {0, 1, 2, 3, -1, -2, -3, -4},
      {0.1f, 0.2f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f});
  const std::string b_fb = BuildSyntheticDecodeModel(
      {0, 1, -2, -1, 1, -1, 0, 0}, {0.25f, 0.5f}, {0, 1, 2, 3, -1, -2, -3, -4},
      {0.1f, 0.2f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f});

  ASSERT_OK_AND_ASSIGN(
      const auto src,
      TfliteWeightSource::Open({.prefill_decode = a_fb, .embedder = b_fb}));
  EXPECT_THAT(src->BuffersHaveIdenticalContent(
                  TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 2},
                  TfliteTensorRef{TfliteModelRole::kEmbedder, 0, 2}),
              ::absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(src->BuffersHaveIdenticalContent(
                  TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1},
                  TfliteTensorRef{TfliteModelRole::kEmbedder, 0, 1}),
              ::absl_testing::IsOkAndHolds(false));
}

TEST(TfliteWeightSourceTest, ExtractsPerTensorStaticRangeAndOutputIndices) {
  flatbuffers::FlatBufferBuilder fbb;
  const std::vector<int> w_vals = {1, -1, 0, 1, -2, 1, 0, -1};
  const std::vector<uint8_t> w_bytes = PackSignedInt2(w_vals);
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(fbb),
      tflite::CreateBuffer(fbb, fbb.CreateVector(w_bytes)),
  };
  const auto q_act_i8 = tflite::CreateQuantizationParameters(
      fbb, 0, 0, fbb.CreateVector(std::vector<float>{0.5f}),
      fbb.CreateVector(std::vector<int64_t>{0}));
  const auto q_act_u8 = tflite::CreateQuantizationParameters(
      fbb, 0, 0, fbb.CreateVector(std::vector<float>{0.25f}),
      fbb.CreateVector(std::vector<int64_t>{10}));
  const auto q_w_pc = tflite::CreateQuantizationParameters(
      fbb, 0, 0, fbb.CreateVector(std::vector<float>{0.1f, 0.2f}),
      fbb.CreateVector(std::vector<int64_t>{0, 0}));

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
      // 0: symmetric INT8 activation [1, 4]
      tflite::CreateTensor(fbb, fbb.CreateVector(std::vector<int32_t>{1, 4}),
                           tflite::TensorType_INT8, 0,
                           fbb.CreateString("act_i8"), q_act_i8),
      // 1: per-channel INT2 weight [2, 4]
      tflite::CreateTensor(fbb, fbb.CreateVector(std::vector<int32_t>{2, 4}),
                           tflite::TensorType_INT2, 1, fbb.CreateString("w"),
                           q_w_pc),
      // 2: asymmetric UINT8 activation [1, 2]
      tflite::CreateTensor(fbb, fbb.CreateVector(std::vector<int32_t>{1, 2}),
                           tflite::TensorType_UINT8, 0,
                           fbb.CreateString("fc_out_u8"), q_act_u8),
      // 3: float32 output [1, 2]
      tflite::CreateTensor(fbb, fbb.CreateVector(std::vector<int32_t>{1, 2}),
                           tflite::TensorType_FLOAT32, 0,
                           fbb.CreateString("dequant_out")),
  };
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {
      tflite::CreateOperatorCode(fbb, 0, 0, 1,
                                 tflite::BuiltinOperator_FULLY_CONNECTED),
      tflite::CreateOperatorCode(fbb, 0, 0, 1,
                                 tflite::BuiltinOperator_DEQUANTIZE),
  };
  std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
      tflite::CreateOperator(fbb, 0,
                             fbb.CreateVector(std::vector<int32_t>{0, 1}),
                             fbb.CreateVector(std::vector<int32_t>{2})),
      tflite::CreateOperator(fbb, 1, fbb.CreateVector(std::vector<int32_t>{2}),
                             fbb.CreateVector(std::vector<int32_t>{3})),
  };
  const auto sg = tflite::CreateSubGraph(
      fbb, fbb.CreateVector(tensors), fbb.CreateVector(std::vector<int32_t>{0}),
      fbb.CreateVector(std::vector<int32_t>{3}), fbb.CreateVector(ops));
  const auto sig =
      tflite::CreateSignatureDef(fbb, 0, 0, fbb.CreateString("decode"), 0);
  const auto model = tflite::CreateModel(
      fbb, 3, fbb.CreateVector(op_codes),
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("static_range_model"), fbb.CreateVector(buffers), 0, 0,
      fbb.CreateVector(
          std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
  tflite::FinishModelBuffer(fbb, model);

  std::string fb(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                 fbb.GetSize());
  ASSERT_OK_AND_ASSIGN(const auto src,
                       TfliteWeightSource::Open({.prefill_decode = fb}));
  ASSERT_OK_AND_ASSIGN(
      const TfliteSubgraphInfo info,
      src->InspectSubgraph(TfliteModelRole::kPrefillDecode, 0));
  ASSERT_EQ(info.tensors.size(), 4);

  ASSERT_TRUE(info.tensors[0].static_range.has_value());
  EXPECT_FLOAT_EQ(info.tensors[0].static_range->min, -64.0f);
  EXPECT_FLOAT_EQ(info.tensors[0].static_range->max, 63.5f);

  EXPECT_FALSE(info.tensors[1].static_range.has_value());

  ASSERT_TRUE(info.tensors[2].static_range.has_value());
  EXPECT_FLOAT_EQ(info.tensors[2].static_range->min, -2.5f);
  EXPECT_FLOAT_EQ(info.tensors[2].static_range->max, 61.25f);

  EXPECT_FALSE(info.tensors[3].static_range.has_value());

  ASSERT_EQ(info.tensors[1].consumers.size(), 1);
  EXPECT_THAT(info.tensors[1].consumers[0].input_tensor_indices,
              ElementsAre(0, 1));
  EXPECT_THAT(info.tensors[1].consumers[0].output_tensor_indices,
              ElementsAre(2));
  EXPECT_TRUE(info.tensors[0].has_quantization);
  EXPECT_TRUE(info.tensors[1].has_quantization);
  EXPECT_FALSE(info.tensors[1].has_non_zero_zp);
  EXPECT_EQ(info.tensors[1].num_scales, 2);
  EXPECT_THAT(info.tensors[1].min_abs_scale, FloatNear(0.1f, 1e-6f));
  EXPECT_TRUE(info.tensors[2].has_non_zero_zp);
  EXPECT_FALSE(info.tensors[3].has_quantization);
}

TEST(TfliteWeightSourceTest, MetadataCacheRoundTripsAndRejectsMismatches) {
  const std::string fb_a = BuildSyntheticDecodeModel(
      {0, 1, -2, -1, 1, -1, 0, 1}, {0.25f, 0.5f}, {0, 1, 2, 3, -1, -2, -3, -4},
      {0.1f, 0.2f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f});
  const std::string fb_b = BuildSyntheticDecodeModel(
      {0, 1, -2, -1, 1, -1, 0, 1}, {0.25f, 0.5f}, {0, 1, 2, 3, -1, -2, -3, -4},
      {0.15f, 0.2f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f});

  ASSERT_OK_AND_ASSIGN(const auto src_a,
                       TfliteWeightSource::Open({.prefill_decode = fb_a,
                                                 .per_layer_embedder = fb_a}));
  ASSERT_OK_AND_ASSIGN(const auto src_a2,
                       TfliteWeightSource::Open({.prefill_decode = fb_a,
                                                 .per_layer_embedder = fb_a}));
  ASSERT_OK_AND_ASSIGN(const auto src_b,
                       TfliteWeightSource::Open({.prefill_decode = fb_b,
                                                 .per_layer_embedder = fb_a}));

  EXPECT_EQ(src_a->MetadataFingerprint(), src_a2->MetadataFingerprint());
  EXPECT_NE(src_a->MetadataFingerprint(), src_b->MetadataFingerprint());
  EXPECT_OK(src_a->ReleaseTensorPages(
      TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1}));

  TfliteWeightMapping mapping;
  mapping.graph_to_tflite["embed_i2"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1}};
  mapping.graph_to_tflite["norm"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 3},
      .reshape = Shape{1, 4}};
  mapping.graph_to_tflite["ple"] = {
      .multi_table_rows = {
          TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 1},
          TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 2}}};

  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/tflite_meta_cache_test.tflmeta");
  std::remove(cache_path.c_str());
  constexpr absl::string_view kConfigBlob = "cfg_payload_v1";
  SaveTfliteMetadataCache(cache_path, "Gemma4", "tok-a", *src_a, kConfigBlob,
                          mapping);

  std::optional<TfliteMetadataCacheEntry> cached =
      LoadTfliteMetadataCache(cache_path, "Gemma4", "tok-a", *src_a2);
  ASSERT_TRUE(cached.has_value());
  EXPECT_EQ(cached->config_blob, kConfigBlob);
  ASSERT_EQ(cached->mapping.graph_to_tflite.size(), 3);
  EXPECT_EQ(cached->mapping.graph_to_tflite.at("embed_i2").single,
            (TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1}));
  EXPECT_EQ(cached->mapping.graph_to_tflite.at("norm").reshape, (Shape{1, 4}));
  EXPECT_EQ(cached->mapping.graph_to_tflite.at("ple").multi_table_rows.size(),
            2);

  // Mismatched model name, token, or model fingerprint must reject cache hit.
  EXPECT_FALSE(LoadTfliteMetadataCache(cache_path, "Other", "tok-a", *src_a2)
                   .has_value());
  EXPECT_FALSE(LoadTfliteMetadataCache(cache_path, "Gemma4", "tok-b", *src_a2)
                   .has_value());
  EXPECT_FALSE(LoadTfliteMetadataCache(cache_path, "Gemma4", "tok-a", *src_b)
                   .has_value());

  // Truncated cache file must reject cleanly.
  {
    std::ofstream trunc_out(cache_path, std::ios::binary | std::ios::trunc);
    trunc_out.write("TLTM", 4);
  }
  EXPECT_FALSE(LoadTfliteMetadataCache(cache_path, "Gemma4", "tok-a", *src_a2)
                   .has_value());
  std::remove(cache_path.c_str());
}

// Builds a TFLite FlatBuffer with:
// - tensor 0: [2, 4] INT4 blockwise weight (block_size=2, FP16 scales in t1)
// - tensor 1: [2, 2] FP16 scales
// - tensor 2: [2, 4] INT4 blockwise weight via block_shape=[1, 4] (1 block/row,
//             FP32 scales in t3 -> normalizes to PerChannelAffineQuantization)
// - tensor 3: [2, 1] FP32 scales
// - tensor 4: [2, 3, 4] INT4 MultiAxisQuantization (qdims=[0, 1], block_size=0,
//             FP32 scales in t5, payload optionally in external_buffer id=1)
// - tensor 5: [2, 3] FP32 scales
std::string BuildBlockwiseAndMultiAxisModel(
    absl::Span<const int> bw_vals, absl::Span<const uint16_t> bw_scales_f16,
    absl::Span<const int> single_blk_vals,
    absl::Span<const float> single_blk_scales, absl::Span<const int> moe_vals,
    absl::Span<const float> moe_scales,
    std::string* external_weights_out = nullptr) {
  flatbuffers::FlatBufferBuilder fbb;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb));  // buffer 0: empty

  auto add_buf = [&](absl::Span<const uint8_t> bytes) -> uint32_t {
    const uint32_t idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(tflite::CreateBuffer(
        fbb, fbb.CreateVector(bytes.data(), bytes.size())));
    return idx;
  };

  const std::vector<uint8_t> bw_bytes = PackSignedInt4(bw_vals);
  const uint32_t bw_buf = add_buf(bw_bytes);

  const uint32_t bw_scale_buf = add_buf(SpanToBytes(bw_scales_f16));

  const std::vector<uint8_t> single_blk_bytes = PackSignedInt4(single_blk_vals);
  const uint32_t single_blk_buf = add_buf(single_blk_bytes);
  const uint32_t single_blk_scale_buf =
      add_buf(FloatVectorToBytes(single_blk_scales));

  const std::vector<uint8_t> moe_bytes = PackSignedInt4(moe_vals);
  uint32_t moe_buf = 0;
  uint32_t moe_ext_id = 0;
  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> ext_buffers;
  if (external_weights_out != nullptr) {
    const uint64_t offset = external_weights_out->size();
    external_weights_out->append(
        reinterpret_cast<const char*>(moe_bytes.data()), moe_bytes.size());
    moe_ext_id = 1;
    ext_buffers.push_back(tflite::CreateExternalBuffer(
        fbb, /*id=*/moe_ext_id, /*group=*/0, /*offset=*/offset,
        /*length=*/moe_bytes.size()));
  } else {
    moe_buf = add_buf(moe_bytes);
  }
  const uint32_t moe_scale_buf = add_buf(FloatVectorToBytes(moe_scales));

  const auto bw_details = tflite::CreateBlockwiseQuantization(
      fbb, /*scales=*/1, /*zero_points=*/-1, /*block_size=*/2);
  const auto bw_quant = tflite::CreateQuantizationParameters(
      fbb, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
      tflite::QuantizationDetails_BlockwiseQuantization, bw_details.Union());

  const auto single_blk_details = tflite::CreateBlockwiseQuantization(
      fbb, /*scales=*/3, /*zero_points=*/-1, /*block_size=*/0,
      fbb.CreateVector<int32_t>({1, 4}));
  const auto single_blk_quant = tflite::CreateQuantizationParameters(
      fbb, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
      tflite::QuantizationDetails_BlockwiseQuantization,
      single_blk_details.Union());

  const auto ma_details = tflite::CreateMultiAxisQuantization(
      fbb, /*scales=*/5, /*zero_points=*/-1, /*block_size=*/0,
      fbb.CreateVector<int32_t>({0, 1}));
  const auto ma_quant = tflite::CreateQuantizationParameters(
      fbb, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
      tflite::QuantizationDetails_MultiAxisQuantization, ma_details.Union());

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector<int32_t>({2, 4}), tflite::TensorType_INT4, bw_buf,
      fbb.CreateString("bw_int4"), bw_quant));
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector<int32_t>({2, 2}), tflite::TensorType_FLOAT16,
      bw_scale_buf, fbb.CreateString("bw_int4_scales")));
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector<int32_t>({2, 4}), tflite::TensorType_INT4,
      single_blk_buf, fbb.CreateString("single_blk_int4"), single_blk_quant));
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector<int32_t>({2, 1}), tflite::TensorType_FLOAT32,
      single_blk_scale_buf, fbb.CreateString("single_blk_scales")));
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector<int32_t>({2, 3, 4}), tflite::TensorType_INT4,
      moe_buf, fbb.CreateString("moe_experts"), ma_quant,
      /*is_variable=*/false, /*sparsity=*/0, /*shape_signature=*/0,
      /*has_rank=*/true, /*variant_tensors=*/0,
      /*external_buffer=*/moe_ext_id));
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector<int32_t>({2, 3}), tflite::TensorType_FLOAT32,
      moe_scale_buf, fbb.CreateString("moe_scales")));

  const auto sg = tflite::CreateSubGraph(
      fbb, fbb.CreateVector(tensors), fbb.CreateVector<int32_t>({}),
      fbb.CreateVector<int32_t>({}),
      fbb.CreateVector<flatbuffers::Offset<tflite::Operator>>({}),
      fbb.CreateString("main"));
  const auto model = tflite::CreateModel(
      fbb, /*version=*/3,
      fbb.CreateVector<flatbuffers::Offset<tflite::OperatorCode>>({}),
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("bw_ma_test"), fbb.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0, /*signature_defs=*/0,
      /*external_buffer_groups=*/0,
      ext_buffers.empty() ? 0 : fbb.CreateVector(ext_buffers));
  tflite::FinishModelBuffer(fbb, model);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

TEST(TfliteWeightSourceTest,
     LoadsBlockwiseAndMultiAxisQuantizedWeightsAndPerRoleExternalBuffers) {
  // IEEE-754 FP16 constants: 0.25=0x3400, 0.5=0x3800, 1.0=0x3C00, 2.0=0x4000.
  const std::vector<int> bw_vals = {1, -2, 3, -4, 2, -1, 4, -3};
  const std::vector<uint16_t> bw_scales_f16 = {0x3400, 0x3800, 0x3C00, 0x4000};
  const std::vector<uint16_t> bw_scales_alt = {0x3800, 0x3800, 0x3C00, 0x4000};
  const std::vector<int> single_blk_vals = {1, 2, -3, -4, -1, 3, 2, -2};
  const std::vector<float> single_blk_scales = {0.5f, 0.25f};
  const std::vector<int> moe_vals = {
      1, -1, 2,  -2, 3, -3, 4,  -4, 1, 1,  -1, -1,
      2, 2,  -2, -2, 3, 0,  -3, 1,  4, -2, 1,  -1,
  };
  const std::vector<float> moe_scales = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};

  std::string pd_ext_weights = "HDR";
  const std::string fb_pd = BuildBlockwiseAndMultiAxisModel(
      bw_vals, bw_scales_f16, single_blk_vals, single_blk_scales, moe_vals,
      moe_scales, &pd_ext_weights);
  std::string ple_ext_weights = "PLEHDR";
  const std::string fb_ple = BuildBlockwiseAndMultiAxisModel(
      bw_vals, bw_scales_alt, single_blk_vals, single_blk_scales, moe_vals,
      moe_scales, &ple_ext_weights);

  ASSERT_OK_AND_ASSIGN(const auto source,
                       TfliteWeightSource::Open({
                           .prefill_decode = fb_pd,
                           .per_layer_embedder = fb_ple,
                           .prefill_decode_weights = pd_ext_weights,
                           .per_layer_embedder_weights = ple_ext_weights,
                       }));

  // 1. Subgraph inspection reports blockwise and multi-axis metadata.
  ASSERT_OK_AND_ASSIGN(
      const TfliteSubgraphInfo info,
      source->InspectSubgraph(TfliteModelRole::kPrefillDecode, 0));
  EXPECT_TRUE(info.tensors[0].has_quantization);
  EXPECT_EQ(info.tensors[0].block_size, 2);
  EXPECT_EQ(info.tensors[0].num_scales, 4);
  EXPECT_FALSE(info.tensors[0].has_non_zero_zp);

  EXPECT_TRUE(info.tensors[2].has_quantization);
  EXPECT_EQ(info.tensors[2].block_size, 4);
  EXPECT_EQ(info.tensors[2].num_scales, 2);

  EXPECT_TRUE(info.tensors[4].has_quantization);
  EXPECT_EQ(info.tensors[4].block_size, 0);
  EXPECT_EQ(info.tensors[4].num_scales, 6);

  // 2. Blockwise INT4 loads lazily, dequantizes rows without materializing, and
  // hashes scales deterministically.
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle bw_handle,
      source->LoadTensor(
          "bw_int4",
          {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0}}));
  ASSERT_OK_AND_ASSIGN(const auto& bw_info, graph::GetInfo(bw_handle.GetRaw()));
  ASSERT_NE(bw_info.quantization, nullptr);
  ASSERT_OK_AND_ASSIGN(const auto& bwq,
                       bw_info.quantization->As<const BlockwiseQuantization>());
  EXPECT_EQ(bwq.block_size, 2);
  EXPECT_EQ(bwq.quantized_dimension, 0);
  EXPECT_EQ(bwq.NumBlocks(), 4);
  EXPECT_FALSE(bwq.IsMaterialized());

  std::array<float, 4> row0{};
  std::array<float, 4> row1{};
  ASSERT_TRUE(bw_info.buffer->TryReadRowAsFp32(0, absl::MakeSpan(row0)));
  ASSERT_TRUE(bw_info.buffer->TryReadRowAsFp32(1, absl::MakeSpan(row1)));
  EXPECT_FALSE(bwq.IsMaterialized());
  EXPECT_THAT(row0, Pointwise(FloatNear(1e-5f),
                              std::array<float, 4>{0.25f, -0.5f, 1.5f, -2.0f}));
  EXPECT_THAT(row1, Pointwise(FloatNear(1e-5f),
                              std::array<float, 4>{2.0f, -1.0f, 8.0f, -6.0f}));

  bwq.EnsureMaterialized();
  EXPECT_TRUE(bwq.IsMaterialized());
  EXPECT_THAT(bwq.scales, ElementsAre(0.25f, 0.5f, 1.0f, 2.0f));
  EXPECT_TRUE(bwq.zero_points.IsSymmetric());

  // Same weights with different FP16 scales in PLE must hash/compare distinct.
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle bw_ple_handle,
      source->LoadTensor("bw_int4_ple",
                         {.single = TfliteTensorRef{
                              TfliteModelRole::kPerLayerEmbedder, 0, 0}}));
  ASSERT_OK_AND_ASSIGN(const auto& bw_ple_info,
                       graph::GetInfo(bw_ple_handle.GetRaw()));
  EXPECT_NE(ComputeContentHash(*bw_info.buffer),
            ComputeContentHash(*bw_ple_info.buffer));
  ASSERT_OK_AND_ASSIGN(
      const bool same_bw,
      source->BuffersHaveIdenticalContent(
          TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
          TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 0}));
  EXPECT_FALSE(same_bw);

  // 3. Single-block-per-row block_shape=[1, 4] normalizes to PerChannelAffine.
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle single_blk_handle,
      source->LoadTensor(
          "single_blk",
          {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 2}}));
  ASSERT_OK_AND_ASSIGN(const auto& single_blk_info,
                       graph::GetInfo(single_blk_handle.GetRaw()));
  ASSERT_OK_AND_ASSIGN(
      const auto& single_pcq,
      single_blk_info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(single_pcq.quantized_dimension, 0);
  EXPECT_THAT(single_pcq.scales, ElementsAre(0.5f, 0.25f));
  ASSERT_TRUE(
      single_blk_info.buffer->TryReadRowAsFp32(0, absl::MakeSpan(row0)));
  EXPECT_THAT(row0, Pointwise(FloatNear(1e-5f),
                              std::array<float, 4>{0.5f, 1.0f, -1.5f, -2.0f}));

  // 4. MultiAxisQuantization on 3-D [2, 3, 4] MoE experts backed by per-role
  // ExternalBuffer resolves both in 3-D and reshaped to 2-D [6, 4].
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle moe_3d,
      source->LoadTensor("moe_3d",
                         {.single = TfliteTensorRef{
                              TfliteModelRole::kPerLayerEmbedder, 0, 4}}));
  ASSERT_OK_AND_ASSIGN(const auto& moe_3d_info,
                       graph::GetInfo(moe_3d.GetRaw()));
  EXPECT_THAT(moe_3d_info.shape, ElementsAre(2, 3, 4));
  ASSERT_OK_AND_ASSIGN(
      const auto& moe_3d_pcq,
      moe_3d_info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(moe_3d_pcq.scales.size(), 6);

  ASSERT_OK_AND_ASSIGN(
      const TensorHandle moe_2d,
      source->LoadTensor(
          "moe_2d",
          {.single = TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 4},
           .reshape = Shape{6, 4}}));
  ASSERT_OK_AND_ASSIGN(const auto& moe_2d_info,
                       graph::GetInfo(moe_2d.GetRaw()));
  EXPECT_THAT(moe_2d_info.shape, ElementsAre(6, 4));
  std::array<float, 4> expert_row{};
  ASSERT_TRUE(
      moe_2d_info.buffer->TryReadRowAsFp32(5, absl::MakeSpan(expert_row)));
  EXPECT_THAT(expert_row,
              Pointwise(FloatNear(1e-5f),
                        std::array<float, 4>{2.4f, -1.2f, 0.6f, -0.6f}));

  // Identical external buffer contents across roles compare equal.
  ASSERT_OK_AND_ASSIGN(
      const bool same_moe,
      source->BuffersHaveIdenticalContent(
          TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 4},
          TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 4}));
  EXPECT_TRUE(same_moe);

  // 5. Zero-copy row_slice on blockwise INT4 splits rows and block scales.
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle bw_row1,
      source->LoadTensor(
          "bw_row1",
          {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
           .row_slice = TfliteRowSlice{.offset = 1, .count = 1}}));
  ASSERT_OK_AND_ASSIGN(const auto& bw_row1_info,
                       graph::GetInfo(bw_row1.GetRaw()));
  EXPECT_THAT(bw_row1_info.shape, ElementsAre(1, 4));
  ASSERT_OK_AND_ASSIGN(
      const auto& bw_row1_q,
      bw_row1_info.quantization->As<const BlockwiseQuantization>());
  EXPECT_EQ(bw_row1_q.NumBlocks(), 2);
  bw_row1_q.EnsureMaterialized();
  EXPECT_THAT(bw_row1_q.scales, ElementsAre(1.0f, 2.0f));
  std::array<float, 4> sliced_row{};
  ASSERT_TRUE(
      bw_row1_info.buffer->TryReadRowAsFp32(0, absl::MakeSpan(sliced_row)));
  EXPECT_THAT(sliced_row,
              Pointwise(FloatNear(1e-5f),
                        std::array<float, 4>{2.0f, -1.0f, 8.0f, -6.0f}));

  // 6. stack_rows stacks float tensors into [1, 1, K, C] and round-trips
  // through `.tflmeta` cache alongside `row_slice`.
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle stacked,
      source->LoadTensor(
          "stacked_taps",
          {.stack_rows = {
               TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 3},
               TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 3}},
           .reshape = Shape{1, 1, 2, 2}}));
  ASSERT_OK_AND_ASSIGN(const auto& stacked_info,
                       graph::GetInfo(stacked.GetRaw()));
  EXPECT_THAT(stacked_info.shape, ElementsAre(1, 1, 2, 2));
  auto stacked_lock = stacked_info.buffer->Lock();
  const auto* stacked_f32 = reinterpret_cast<const float*>(stacked_lock.data());
  EXPECT_THAT(absl::MakeConstSpan(stacked_f32, 4),
              ElementsAre(0.5f, 0.25f, 0.5f, 0.25f));

  TfliteWeightMapping roundtrip_map;
  roundtrip_map.graph_to_tflite["bw_row1"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
      .row_slice = TfliteRowSlice{.offset = 1, .count = 1}};
  roundtrip_map.graph_to_tflite["stacked_taps"] = {
      .stack_rows = {TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 3},
                     TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 3}},
      .reshape = Shape{1, 1, 2, 2}};
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/tflite_meta_v3_test.tflmeta");
  std::remove(cache_path.c_str());
  SaveTfliteMetadataCache(cache_path, "Qwen4", "tok-q4", *source, "cfg",
                          roundtrip_map);
  std::optional<TfliteMetadataCacheEntry> loaded_cache =
      LoadTfliteMetadataCache(cache_path, "Qwen4", "tok-q4", *source);
  ASSERT_TRUE(loaded_cache.has_value());
  EXPECT_EQ(loaded_cache->mapping.graph_to_tflite.at("bw_row1").row_slice,
            (TfliteRowSlice{.offset = 1, .count = 1}));
  EXPECT_THAT(
      loaded_cache->mapping.graph_to_tflite.at("stacked_taps").stack_rows,
      ::testing::SizeIs(2));
  std::remove(cache_path.c_str());
}

// Options for `BuildSiblingQuantModel`: tensor 0 is the quantized weight,
// tensor 1 its FP32 `scales`, and tensor 2 (when `zp_type` is set) its
// `zero_points`.
struct SiblingQuantModelOptions {
  tflite::TensorType weight_type = tflite::TensorType_INT4;
  std::vector<int32_t> weight_shape = {2, 4};
  std::vector<int> weight_vals = {1, -2, 3, -4, 2, -1, 4, -3};
  // `BlockwiseQuantization` when empty, else `MultiAxisQuantization` over
  // these axes.
  std::vector<int32_t> quantized_dimensions;
  int32_t block_size = 2;
  std::vector<float> scales = {0.5f, 0.25f, 1.0f, 2.0f};
  std::optional<tflite::TensorType> zp_type;
  std::vector<uint8_t> zp_bytes;
  std::vector<int32_t> zp_shape;
  // Overrides the `zero_points` index written into the quantization details.
  std::optional<int32_t> zp_index;
};

std::string BuildSiblingQuantModel(const SiblingQuantModelOptions& opts) {
  flatbuffers::FlatBufferBuilder fbb;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb));
  auto add_buf = [&](absl::Span<const uint8_t> bytes) -> uint32_t {
    const uint32_t idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(tflite::CreateBuffer(
        fbb, fbb.CreateVector(bytes.data(), bytes.size())));
    return idx;
  };
  const uint32_t weight_buf =
      add_buf(opts.weight_type == tflite::TensorType_INT2
                  ? PackSignedInt2(opts.weight_vals)
                  : PackSignedInt4(opts.weight_vals));
  const uint32_t scale_buf =
      add_buf(SpanToBytes(absl::MakeConstSpan(opts.scales)));
  const int32_t zp_index =
      opts.zp_index.value_or(opts.zp_type.has_value() ? 2 : -1);

  flatbuffers::Offset<tflite::QuantizationParameters> quant;
  if (opts.quantized_dimensions.empty()) {
    const auto details = tflite::CreateBlockwiseQuantization(
        fbb, /*scales=*/1, zp_index, opts.block_size);
    quant = tflite::CreateQuantizationParameters(
        fbb, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
        tflite::QuantizationDetails_BlockwiseQuantization, details.Union());
  } else {
    const auto details = tflite::CreateMultiAxisQuantization(
        fbb, /*scales=*/1, zp_index, opts.block_size,
        fbb.CreateVector(opts.quantized_dimensions));
    quant = tflite::CreateQuantizationParameters(
        fbb, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
        tflite::QuantizationDetails_MultiAxisQuantization, details.Union());
  }

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(opts.weight_shape), opts.weight_type, weight_buf,
      fbb.CreateString("weight"), quant));
  tensors.push_back(tflite::CreateTensor(
      fbb,
      fbb.CreateVector(
          std::vector<int32_t>{static_cast<int32_t>(opts.scales.size())}),
      tflite::TensorType_FLOAT32, scale_buf, fbb.CreateString("scales")));
  if (opts.zp_type.has_value()) {
    tensors.push_back(tflite::CreateTensor(
        fbb, fbb.CreateVector(opts.zp_shape), *opts.zp_type,
        add_buf(opts.zp_bytes), fbb.CreateString("zero_points")));
  }
  const auto sg = tflite::CreateSubGraph(
      fbb, fbb.CreateVector(tensors), fbb.CreateVector<int32_t>({}),
      fbb.CreateVector<int32_t>({}),
      fbb.CreateVector<flatbuffers::Offset<tflite::Operator>>({}),
      fbb.CreateString("main"));
  const auto model = tflite::CreateModel(
      fbb, /*version=*/3,
      fbb.CreateVector<flatbuffers::Offset<tflite::OperatorCode>>({}),
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("sibling_quant"), fbb.CreateVector(buffers));
  tflite::FinishModelBuffer(fbb, model);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

// Builds a model whose tensor 0 is an `[2, 4]` INT8 weight read from
// `ExternalBuffer` id 1 at `offset` within `group`, with
// `external_buffer_groups` named `group_names` (none when empty).
std::string BuildGroupedExternalBufferModel(
    const std::vector<std::string>& group_names, uint32_t group,
    uint64_t offset) {
  flatbuffers::FlatBufferBuilder fbb;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb));
  std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>> groups;
  for (const std::string& name : group_names) {
    groups.push_back(
        tflite::CreateExternalBufferGroup(fbb, fbb.CreateString(name)));
  }
  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> ext_bufs;
  ext_bufs.push_back(
      tflite::CreateExternalBuffer(fbb, /*id=*/1, group, offset, /*length=*/8));
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{2, 4}),
      tflite::TensorType_INT8, /*buffer=*/0, fbb.CreateString("ext_i8"),
      /*quantization=*/0, /*is_variable=*/false, /*sparsity=*/0,
      /*shape_signature=*/0, /*has_rank=*/false, /*variant_tensors=*/0,
      /*external_buffer=*/1));
  const auto sg = tflite::CreateSubGraph(fbb, fbb.CreateVector(tensors), 0, 0,
                                         0, fbb.CreateString("ext_sg"));
  const auto model = tflite::CreateModel(
      fbb, 3, 0,
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("grouped_ext"), fbb.CreateVector(buffers), 0, 0, 0,
      groups.empty() ? 0 : fbb.CreateVector(groups),
      fbb.CreateVector(ext_bufs));
  tflite::FinishModelBuffer(fbb, model);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

// Opens a prefill/decode-only source whose `keepalive` owns `fb`.
absl::StatusOr<std::shared_ptr<const TfliteWeightSource>> OpenOwned(
    std::string fb) {
  auto owned = std::make_shared<const std::string>(std::move(fb));
  return TfliteWeightSource::Open(
      {.keepalive = owned, .prefill_decode = *owned});
}

std::vector<int8_t> ReadInt8Tensor(const TensorHandle& handle) {
  absl::StatusOr<Buffer&> buffer = handle.GetBuffer();
  if (!buffer.ok()) return {};
  const auto locked = buffer->Lock();
  std::vector<int8_t> out(locked.size());
  for (size_t i = 0; i < locked.size(); ++i) {
    out[i] = static_cast<int8_t>(locked.data()[i]);
  }
  return out;
}

TEST(TfliteWeightSourceTest, ExternalBufferAcceptsOnlyUnpackedPacking) {
  const std::vector<int8_t> vals = {1, 2, 3, 4, -5, -6, -7, -8};
  const TfliteWeightSpec spec = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0}};

  std::string unpacked_payload;
  const std::string unpacked_fb =
      BuildExternalBufferModel(vals, &unpacked_payload, "unpacked");
  ASSERT_OK_AND_ASSIGN(
      const auto unpacked_src,
      TfliteWeightSource::Open({.prefill_decode = unpacked_fb,
                                .prefill_decode_weights = unpacked_payload}));
  ASSERT_OK_AND_ASSIGN(const TensorHandle h,
                       unpacked_src->LoadTensor("ext", spec));
  EXPECT_THAT(ReadInt8Tensor(h), ElementsAre(1, 2, 3, 4, -5, -6, -7, -8));

  std::string packed_payload;
  const std::string packed_fb =
      BuildExternalBufferModel(vals, &packed_payload, "zstd");
  ASSERT_OK_AND_ASSIGN(
      const auto packed_src,
      TfliteWeightSource::Open({.prefill_decode = packed_fb,
                                .prefill_decode_weights = packed_payload}));
  EXPECT_THAT(packed_src->LoadTensor("ext", spec),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(TfliteWeightSourceTest, ResolvesExternalBufferGroupsAcrossRoles) {
  const std::string pd_fb = BuildGroupedExternalBufferModel({}, 0, 2);
  const std::string pd_weights =
      std::string("PD") + "\x01\x02\x03\x04\x05\x06\x07\x08";
  const std::string emb_weights =
      std::string("EMBHDR") + "\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8";
  const TfliteWeightSpec emb_spec = {
      .single = TfliteTensorRef{TfliteModelRole::kEmbedder, 0, 0}};
  // `keepalive` owns each embedder model for its source's lifetime.
  const auto open_with_embedder = [&](std::string emb_fb) {
    auto owned = std::make_shared<const std::string>(std::move(emb_fb));
    return TfliteWeightSource::Open({.keepalive = owned,
                                     .prefill_decode = pd_fb,
                                     .embedder = *owned,
                                     .prefill_decode_weights = pd_weights,
                                     .embedder_weights = emb_weights});
  };

  // No groups: group 0 reads this model's own weights section.
  const std::string emb_fb = BuildGroupedExternalBufferModel({}, 0, 6);
  ASSERT_OK_AND_ASSIGN(const auto own_src, open_with_embedder(emb_fb));
  ASSERT_OK_AND_ASSIGN(const TensorHandle own,
                       own_src->LoadTensor("e", emb_spec));
  EXPECT_THAT(ReadInt8Tensor(own),
              ElementsAre(-15, -14, -13, -12, -11, -10, -9, -8));
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle pd,
      own_src->LoadTensor("p", {.single = TfliteTensorRef{
                                    TfliteModelRole::kPrefillDecode, 0, 0}}));
  EXPECT_THAT(ReadInt8Tensor(pd), ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));

  // A custom `<weight_group_name>` also selects the own section.
  ASSERT_OK_AND_ASSIGN(const auto named_src,
                       open_with_embedder(BuildGroupedExternalBufferModel(
                           {"", "weights.bin"}, 1, 6)));
  ASSERT_OK_AND_ASSIGN(const TensorHandle named,
                       named_src->LoadTensor("e", emb_spec));
  EXPECT_THAT(ReadInt8Tensor(named),
              ElementsAre(-15, -14, -13, -12, -11, -10, -9, -8));

  // Deduplicated weights reference the prefill/decode section by model type.
  ASSERT_OK_AND_ASSIGN(
      const auto shared_src,
      open_with_embedder(BuildGroupedExternalBufferModel(
          {"", "tflite_weights", "tflite_weights:tf_lite_prefill_decode"}, 2,
          2)));
  ASSERT_OK_AND_ASSIGN(const TensorHandle shared,
                       shared_src->LoadTensor("e", emb_spec));
  EXPECT_THAT(ReadInt8Tensor(shared), ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
  ASSERT_OK_AND_ASSIGN(
      const bool same,
      shared_src->BuffersHaveIdenticalContent(
          TfliteTensorRef{TfliteModelRole::kEmbedder, 0, 0},
          TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0}));
  EXPECT_TRUE(same);

  // The group each buffer reads from is part of the metadata fingerprint.
  ASSERT_OK_AND_ASSIGN(
      const auto own_group_src,
      open_with_embedder(BuildGroupedExternalBufferModel(
          {"", "tflite_weights", "tflite_weights:tf_lite_prefill_decode"}, 1,
          2)));
  EXPECT_NE(own_group_src->MetadataFingerprint(),
            shared_src->MetadataFingerprint());

  // Two distinct own-section names would alias one weights section.
  EXPECT_THAT(open_with_embedder(BuildGroupedExternalBufferModel(
                  {"", "tflite_weights", "model_weights"}, 1, 6)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unknown model types, the unnamed placeholder, and out-of-range groups are
  // rejected instead of silently reading the own section.
  for (const auto& [names, group] :
       std::vector<std::pair<std::vector<std::string>, uint32_t>>{
           {{"", "tflite_weights:tf_lite_aux"}, 1},
           {{"", "tflite_weights"}, 0},
           {{"", "tflite_weights"}, 5},
           {{}, 1},
       }) {
    ASSERT_OK_AND_ASSIGN(
        const auto bad_src,
        open_with_embedder(BuildGroupedExternalBufferModel(names, group, 6)));
    EXPECT_THAT(bad_src->LoadTensor("e", emb_spec),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << "group " << group;
  }
}

TEST(TfliteWeightSourceTest, LoadsBlockwiseZeroPointsAndSlicesThemByRow) {
  // Float per-block zero-points stay lazy until materialized.
  SiblingQuantModelOptions float_zp;
  float_zp.weight_shape = {1, 4};
  float_zp.weight_vals = {1, -2, 3, -4};
  float_zp.scales = {0.5f, 2.0f};
  float_zp.zp_type = tflite::TensorType_FLOAT32;
  float_zp.zp_bytes = SpanToBytes(absl::MakeConstSpan({1.0f, -1.0f}));
  float_zp.zp_shape = {2};
  ASSERT_OK_AND_ASSIGN(const auto float_src,
                       OpenOwned(BuildSiblingQuantModel(float_zp)));
  const TfliteWeightSpec weight_spec = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0}};
  ASSERT_OK_AND_ASSIGN(const TensorHandle float_h,
                       float_src->LoadTensor("w", weight_spec));
  ASSERT_OK_AND_ASSIGN(const auto& float_info,
                       graph::GetInfo(float_h.GetRaw()));
  ASSERT_OK_AND_ASSIGN(
      const auto& float_bwq,
      float_info.quantization->As<const BlockwiseQuantization>());
  EXPECT_FALSE(float_bwq.IsMaterialized());
  // INT4 [1, 4] (2 B) + 2 FP32 scales (8 B) + 2 FP32 zero-points (8 B).
  EXPECT_EQ(TryGetTfliteSourceRowBytes(*float_info.buffer), 18u);
  std::array<float, 4> row{};
  ASSERT_TRUE(float_info.buffer->TryReadRowAsFp32(0, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-5f),
                             std::array<float, 4>{0.0f, -1.5f, 8.0f, -6.0f}));
  float_bwq.EnsureMaterialized();
  EXPECT_THAT(float_bwq.zero_points.Data<float>(),
              ::absl_testing::IsOkAndHolds(ElementsAre(1.0f, -1.0f)));

  // INT8 per-block zero-points slice with their rows.
  SiblingQuantModelOptions int8_zp;
  int8_zp.zp_type = tflite::TensorType_INT8;
  int8_zp.zp_bytes = {1, 0, static_cast<uint8_t>(-1), 2};
  int8_zp.zp_shape = {4};
  ASSERT_OK_AND_ASSIGN(const auto int8_src,
                       OpenOwned(BuildSiblingQuantModel(int8_zp)));
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle row1_h,
      int8_src->LoadTensor(
          "w_row1",
          {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
           .row_slice = TfliteRowSlice{.offset = 1, .count = 1}}));
  ASSERT_OK_AND_ASSIGN(const auto& row1_info, graph::GetInfo(row1_h.GetRaw()));
  EXPECT_THAT(row1_info.shape, ElementsAre(1, 4));
  ASSERT_OK_AND_ASSIGN(
      const auto& row1_bwq,
      row1_info.quantization->As<const BlockwiseQuantization>());
  EXPECT_THAT(row1_bwq.scales, ElementsAre(1.0f, 2.0f));
  EXPECT_THAT(row1_bwq.zero_points.Data<int64_t>(),
              ::absl_testing::IsOkAndHolds(ElementsAre(-1, 2)));
  ASSERT_TRUE(row1_info.buffer->TryReadRowAsFp32(0, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-5f),
                             std::array<float, 4>{3.0f, 0.0f, 4.0f, -10.0f}));

  // INT4 per-block zero-points cannot be split on an odd block boundary.
  SiblingQuantModelOptions int4_zp;
  int4_zp.weight_shape = {2, 2};
  int4_zp.weight_vals = {1, -2, 3, -4};
  int4_zp.scales = {0.5f, 0.25f};
  int4_zp.zp_type = tflite::TensorType_INT4;
  int4_zp.zp_bytes = PackSignedInt4({1, -1});
  int4_zp.zp_shape = {2};
  ASSERT_OK_AND_ASSIGN(const auto int4_src,
                       OpenOwned(BuildSiblingQuantModel(int4_zp)));
  EXPECT_THAT(
      int4_src->LoadTensor(
          "w_row1",
          {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
           .row_slice = TfliteRowSlice{.offset = 1, .count = 1}}),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TfliteWeightSourceTest, HashesDistinguishBroadcastAndPerBlockZeroPoints) {
  // INT4 `{3}` (broadcast) and `{3, 0}` (per-block) share the byte 0x03.
  SiblingQuantModelOptions broadcast;
  broadcast.weight_shape = {1, 4};
  broadcast.weight_vals = {1, -2, 3, -4};
  broadcast.scales = {0.5f, 2.0f};
  broadcast.zp_type = tflite::TensorType_INT4;
  broadcast.zp_bytes = {0x03};
  broadcast.zp_shape = {1};
  SiblingQuantModelOptions per_block = broadcast;
  per_block.zp_shape = {2};
  const std::string fb_broadcast = BuildSiblingQuantModel(broadcast);
  const std::string fb_per_block = BuildSiblingQuantModel(per_block);
  ASSERT_OK_AND_ASSIGN(
      const auto source,
      TfliteWeightSource::Open({.prefill_decode = fb_broadcast,
                                .per_layer_embedder = fb_per_block}));
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle a,
      source->LoadTensor("a", {.single = TfliteTensorRef{
                                   TfliteModelRole::kPrefillDecode, 0, 0}}));
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle b,
      source->LoadTensor("b", {.single = TfliteTensorRef{
                                   TfliteModelRole::kPerLayerEmbedder, 0, 0}}));
  ASSERT_OK_AND_ASSIGN(const auto& a_info, graph::GetInfo(a.GetRaw()));
  ASSERT_OK_AND_ASSIGN(const auto& b_info, graph::GetInfo(b.GetRaw()));
  // INT4 [1, 4] (2 B) + 2 FP32 scales (8 B); scalar-broadcast zero-point is
  // omitted (10 B) while 2 per-block INT4 zero-points add 1 byte (11 B).
  EXPECT_EQ(TryGetTfliteSourceRowBytes(*a_info.buffer), 10u);
  EXPECT_EQ(TryGetTfliteSourceRowBytes(*b_info.buffer), 11u);
  EXPECT_NE(ComputeContentHash(*a_info.buffer),
            ComputeContentHash(*b_info.buffer));
  ASSERT_OK_AND_ASSIGN(
      const bool same,
      source->BuffersHaveIdenticalContent(
          TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
          TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 0}));
  EXPECT_FALSE(same);
}

TEST(TfliteWeightSourceTest, RejectsMalformedSiblingQuantizationDetails) {
  const auto inspect =
      [](const SiblingQuantModelOptions& opts) -> absl::Status {
    absl::StatusOr<std::shared_ptr<const TfliteWeightSource>> source =
        OpenOwned(BuildSiblingQuantModel(opts));
    if (!source.ok()) return source.status();
    return (*source)
        ->InspectSubgraph(TfliteModelRole::kPrefillDecode, 0)
        .status();
  };

  SiblingQuantModelOptions bad_zp_index;
  bad_zp_index.zp_index = -2;
  EXPECT_THAT(inspect(bad_zp_index),
              StatusIs(absl::StatusCode::kInvalidArgument));

  SiblingQuantModelOptions multi_axis;
  multi_axis.weight_shape = {2, 3, 4};
  multi_axis.weight_vals = std::vector<int>(24, 1);
  multi_axis.scales = std::vector<float>(6, 0.5f);
  multi_axis.block_size = 0;
  multi_axis.quantized_dimensions = {0, 1};
  EXPECT_OK(inspect(multi_axis));
  for (const std::vector<int32_t>& axes :
       std::vector<std::vector<int32_t>>{{1, 0}, {0, 0, 1}}) {
    SiblingQuantModelOptions bad_axes = multi_axis;
    bad_axes.quantized_dimensions = axes;
    EXPECT_THAT(inspect(bad_axes),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  SiblingQuantModelOptions negative_block = multi_axis;
  negative_block.block_size = -4;
  EXPECT_THAT(inspect(negative_block),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TfliteWeightSourceTest, RowSliceAndStackRowsValidateTheirInputs) {
  // Per-channel `row_slice` slices scales and zero-points with the rows.
  const std::string decode_fb = BuildSyntheticDecodeModel(
      {0, 1, -2, -1, 1, -1, 0, 1}, {0.25f, 0.5f}, {0, 1, -8, 7, -3, 4, 2, -1},
      {0.1f, 0.2f}, {1, -2}, {1.5f, -0.5f, 0.25f, 2.0f});
  const std::string bw_fb = BuildBlockwiseAndMultiAxisModel(
      {1, -2, 3, -4, 2, -1, 4, -3}, {0x3400, 0x3800, 0x3C00, 0x4000},
      {1, 2, -3, -4, -1, 3, 2, -2}, {0.5f, 0.25f}, std::vector<int>(24, 1),
      std::vector<float>(6, 0.5f));
  ASSERT_OK_AND_ASSIGN(const auto source,
                       TfliteWeightSource::Open({.prefill_decode = decode_fb,
                                                 .per_layer_embedder = bw_fb}));
  const TfliteTensorRef i4_ref{TfliteModelRole::kPrefillDecode, 0, 2};
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle i4_row1,
      source->LoadTensor(
          "i4_row1", {.single = i4_ref,
                      .row_slice = TfliteRowSlice{.offset = 1, .count = 1}}));
  ASSERT_OK_AND_ASSIGN(
      const auto& i4_pcq,
      i4_row1.GetQuantization()->As<PerChannelAffineQuantization>());
  EXPECT_THAT(i4_pcq.scales, ElementsAre(0.2f));
  EXPECT_THAT(i4_pcq.zero_points.Data<int64_t>(),
              ::absl_testing::IsOkAndHolds(ElementsAre(-2)));
  ASSERT_OK_AND_ASSIGN(Buffer & i4_buf, i4_row1.GetBuffer());
  std::array<float, 4> row{};
  ASSERT_TRUE(i4_buf.TryReadRowAsFp32(0, absl::MakeSpan(row)));
  EXPECT_THAT(row, Pointwise(FloatNear(1e-5f),
                             std::array<float, 4>{-0.2f, 1.2f, 0.8f, 0.2f}));

  // Out-of-range slices, including ones whose end overflows `int`.
  for (const TfliteRowSlice& slice : std::vector<TfliteRowSlice>{
           {.offset = 1, .count = 2},
           {.offset = -1, .count = 1},
           {.offset = 0, .count = 0},
           {.offset = std::numeric_limits<int>::max(),
            .count = std::numeric_limits<int>::max()}}) {
    EXPECT_THAT(
        source->LoadTensor("bad", {.single = i4_ref, .row_slice = slice}),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Sub-byte rows must split on byte boundaries.
  SiblingQuantModelOptions odd_i4;
  odd_i4.weight_shape = {2, 3};
  odd_i4.weight_vals = {1, 2, 3, 4, 5, 6};
  odd_i4.block_size = 3;
  odd_i4.scales = {0.5f, 0.25f};
  SiblingQuantModelOptions odd_i2;
  odd_i2.weight_type = tflite::TensorType_INT2;
  odd_i2.weight_shape = {2, 2};
  odd_i2.weight_vals = {1, -1, 0, 1};
  odd_i2.block_size = 2;
  odd_i2.scales = {0.5f, 0.25f};
  for (const SiblingQuantModelOptions& opts : {odd_i4, odd_i2}) {
    ASSERT_OK_AND_ASSIGN(const auto odd_src,
                         OpenOwned(BuildSiblingQuantModel(opts)));
    EXPECT_THAT(
        odd_src->LoadTensor(
            "odd",
            {.single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 0},
             .row_slice = TfliteRowSlice{.offset = 1, .count = 1}}),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // `stack_rows` needs equal-width float sources and no `row_slice`.
  const TfliteTensorRef norm4{TfliteModelRole::kPrefillDecode, 0, 3};
  const TfliteTensorRef scales2{TfliteModelRole::kPerLayerEmbedder, 0, 3};
  EXPECT_THAT(source->LoadTensor("mismatch", {.stack_rows = {norm4, scales2}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(source->LoadTensor("int_src", {.stack_rows = {norm4, i4_ref}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(source->LoadTensor("with_slice", {.stack_rows = {norm4, norm4},
                                                .row_slice = TfliteRowSlice{
                                                    .offset = 0, .count = 1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Metadata-only loads report shapes and quantization without data.
  ASSERT_OK_AND_ASSIGN(
      const TensorHandle bw_meta,
      source->LoadTensor(
          "bw_row1",
          {.single = TfliteTensorRef{TfliteModelRole::kPerLayerEmbedder, 0, 0},
           .row_slice = TfliteRowSlice{.offset = 1, .count = 1}},
          TensorLoadMode::kMetadataOnly));
  EXPECT_THAT(bw_meta.GetShape(), ElementsAre(1, 4));
  ASSERT_NE(bw_meta.GetQuantization(), nullptr);
  EXPECT_THAT(bw_meta.GetBuffer(), StatusIs(absl::StatusCode::kNotFound));
  ASSERT_OK_AND_ASSIGN(const TensorHandle stacked_meta,
                       source->LoadTensor("stacked",
                                          {.stack_rows = {norm4, norm4},
                                           .reshape = Shape{1, 1, 2, 4}},
                                          TensorLoadMode::kMetadataOnly));
  EXPECT_THAT(stacked_meta.GetShape(), ElementsAre(1, 1, 2, 4));
  EXPECT_EQ(stacked_meta.GetType(), Type::kFP32);
  EXPECT_THAT(stacked_meta.GetBuffer(), StatusIs(absl::StatusCode::kNotFound));
}

uint64_t Fnv1a64(absl::string_view data) {
  uint64_t h = 14695981039346656037ULL;
  for (const unsigned char c : data) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

TEST(TfliteWeightSourceTest, MetadataCacheRejectsOlderFormatVersions) {
  const std::string fb = BuildSyntheticDecodeModel(
      {0, 1, -2, -1, 1, -1, 0, 1}, {0.25f, 0.5f}, {0, 1, 2, 3, -1, -2, -3, -4},
      {0.1f, 0.2f}, {0, 0}, {1.0f, 1.0f, 1.0f, 1.0f});
  ASSERT_OK_AND_ASSIGN(const auto source,
                       TfliteWeightSource::Open({.prefill_decode = fb}));
  TfliteWeightMapping mapping;
  mapping.graph_to_tflite["w"] = {
      .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, 0, 1}};
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/tflite_meta_version_test.tflmeta");
  std::remove(cache_path.c_str());
  SaveTfliteMetadataCache(cache_path, "Qwen4", "tok", *source, "cfg", mapping);
  ASSERT_TRUE(
      LoadTfliteMetadataCache(cache_path, "Qwen4", "tok", *source).has_value());

  std::string bytes;
  {
    std::ifstream in(cache_path, std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(in), {});
  }
  // Layout: `[magic u32][version u32] ... [FNV-1a64 of all prior bytes]`.
  ASSERT_GT(bytes.size(), 16);
  const size_t payload_size = bytes.size() - sizeof(uint64_t);
  uint64_t stored_checksum = 0;
  std::copy_n(bytes.data() + payload_size, sizeof(uint64_t),
              reinterpret_cast<char*>(&stored_checksum));
  ASSERT_EQ(stored_checksum,
            Fnv1a64(absl::string_view(bytes).substr(0, payload_size)));

  // Rewrite as a well-formed v2 file (valid checksum) that must still miss.
  const uint32_t old_version = 2;
  std::copy_n(reinterpret_cast<const char*>(&old_version), sizeof(old_version),
              bytes.data() + sizeof(uint32_t));
  const uint64_t new_checksum =
      Fnv1a64(absl::string_view(bytes).substr(0, payload_size));
  std::copy_n(reinterpret_cast<const char*>(&new_checksum),
              sizeof(new_checksum), bytes.data() + payload_size);
  {
    std::ofstream out(cache_path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  EXPECT_FALSE(
      LoadTfliteMetadataCache(cache_path, "Qwen4", "tok", *source).has_value());
  std::remove(cache_path.c_str());
}

}  // namespace
}  // namespace litert::tensor::models::common
