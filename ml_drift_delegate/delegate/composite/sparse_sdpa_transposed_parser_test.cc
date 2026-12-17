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

#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"

#include <any>
#include <cstdint>
#include <optional>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "tflite/array.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {
namespace {

using ::testing::SizeIs;

constexpr int kNumQueryHeads = 4;
constexpr int kNumKvHeads = 2;
constexpr int kSeqLen = 1;
constexpr int kHeadDim = 16;
constexpr int kCacheLen = 32;
constexpr int kBlockTopk = 2;

// Tensor indices of the TFLite graph that `QsaTfLiteGraph` holds.
enum TensorIndex {
  kKeyUpdate = 0,
  kValueUpdate,
  kParams,
  kKeyCacheTensor,
  kValueCacheTensor,
  kQueryTensor,
  kTopkTensor,
  kMaskTensor,
  kOutputTensor,
  kNumTensors,
};

struct QsaTfLiteGraphOptions {
  int update_seq_len = kSeqLen;
  std::optional<bool> is_ring_buffer;
  std::optional<bool> is_causal;
};

std::vector<uint8_t> CacheUpdateAttributes(std::optional<bool> is_ring_buffer) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", kNumKvHeads);
    fbb.Int("cache_size", kCacheLen);
    fbb.Int("head_size", kHeadDim);
    fbb.Int("k_cache_ts_idx", 2);
    fbb.Int("v_cache_ts_idx", 3);
    fbb.Int("k_update_ts_idx", 2);
    fbb.Int("v_update_ts_idx", 2);
    if (is_ring_buffer.has_value()) {
      fbb.Bool("is_ring_buffer", *is_ring_buffer);
    }
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

std::vector<uint8_t> SparseSdpaAttributes(std::optional<bool> is_causal) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("compress_ratio", 4);
    fbb.Int("block_topk", kBlockTopk);
    fbb.Float("scale", 0.25f);
    fbb.Int("k_ts_idx", 2);
    fbb.Int("v_ts_idx", 3);
    if (is_causal.has_value()) {
      fbb.Bool("is_causal", *is_causal);
    }
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

// The tensors and nodes of `odml.cache_update` followed by
// `odml.sparse_sdpa_transposed`, which reads the K and V caches that the
// former writes.
class QsaTfLiteGraph {
 public:
  explicit QsaTfLiteGraph(const QsaTfLiteGraphOptions& options = {})
      : cache_update_attributes_(CacheUpdateAttributes(options.is_ring_buffer)),
        sparse_sdpa_attributes_(SparseSdpaAttributes(options.is_causal)) {
    tensors_.resize(kNumTensors);
    SetTensor(kKeyUpdate, kTfLiteFloat32,
              {1, kNumKvHeads, options.update_seq_len, kHeadDim});
    SetTensor(kValueUpdate, kTfLiteFloat32,
              {1, kNumKvHeads, options.update_seq_len, kHeadDim});
    SetTensor(kParams, kTfLiteInt32, {1, 1, 1, 7});
    SetTensor(kKeyCacheTensor, kTfLiteFloat32,
              {1, kNumKvHeads, kCacheLen, kHeadDim});
    SetTensor(kValueCacheTensor, kTfLiteFloat32,
              {1, kNumKvHeads, kHeadDim, kCacheLen});
    SetTensor(kQueryTensor, kTfLiteFloat32,
              {1, kNumQueryHeads, kSeqLen, kHeadDim});
    SetTensor(kTopkTensor, kTfLiteInt32, {1, kSeqLen, kBlockTopk});
    SetTensor(kMaskTensor, kTfLiteBool, {1, 1, kSeqLen, kCacheLen});
    SetTensor(kOutputTensor, kTfLiteFloat32,
              {1, kSeqLen, kNumQueryHeads, kHeadDim});
    context_.tensors = tensors_.data();
    context_.tensors_size = tensors_.size();

    cache_update_params_.name = "odml.cache_update";
    cache_update_params_.attributes = cache_update_attributes_.data();
    cache_update_params_.attributes_size = cache_update_attributes_.size();
    cache_update_inputs_ = ::tflite::BuildTfLiteArray(
        std::vector<int>{kKeyUpdate, kValueUpdate, kParams});
    cache_update_outputs_ = ::tflite::BuildTfLiteArray(
        std::vector<int>{kKeyCacheTensor, kValueCacheTensor});
    cache_update_node_.inputs = cache_update_inputs_.get();
    cache_update_node_.outputs = cache_update_outputs_.get();
    cache_update_node_.builtin_data = &cache_update_params_;

    sparse_sdpa_params_.name = kSparseSdpaTransposedCompositeName;
    sparse_sdpa_params_.attributes = sparse_sdpa_attributes_.data();
    sparse_sdpa_params_.attributes_size = sparse_sdpa_attributes_.size();
    sparse_sdpa_inputs_ = ::tflite::BuildTfLiteArray(
        std::vector<int>{kQueryTensor, kKeyCacheTensor, kValueCacheTensor,
                         kTopkTensor, kMaskTensor});
    sparse_sdpa_outputs_ =
        ::tflite::BuildTfLiteArray(std::vector<int>{kOutputTensor});
    sparse_sdpa_node_.inputs = sparse_sdpa_inputs_.get();
    sparse_sdpa_node_.outputs = sparse_sdpa_outputs_.get();
    sparse_sdpa_node_.builtin_data = &sparse_sdpa_params_;
  }

  // Adds the `odml.cache_update` node to `graph`.
  void ParseCacheUpdate(::ml_drift::GraphFloat32* graph) {
    ObjectReader reader(graph, &context_, &cache_update_node_,
                        &tensor_to_value_);
    AddValuesToCacheOperationParser().Parse(&cache_update_node_, &registration_,
                                            graph, &reader);
  }

  // Adds the `odml.sparse_sdpa_transposed` node to `graph`.
  void ParseSparseSdpa(::ml_drift::GraphFloat32* graph) {
    ObjectReader reader(graph, &context_, &sparse_sdpa_node_,
                        &tensor_to_value_);
    SparseSdpaTransposedOperationParser().Parse(&sparse_sdpa_node_,
                                                &registration_, graph, &reader);
  }

 private:
  void SetTensor(int index, TfLiteType type, const std::vector<int>& dims) {
    dims_.push_back(::tflite::BuildTfLiteArray(dims));
    tensors_[index].type = type;
    tensors_[index].dims = dims_.back().get();
    tensors_[index].allocation_type = kTfLiteArenaRw;
  }

  std::vector<::tflite::IntArrayUniquePtr> dims_;
  std::vector<TfLiteTensor> tensors_;
  TfLiteContext context_{};
  TfLiteRegistration registration_{};
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value_;

  std::vector<uint8_t> cache_update_attributes_;
  TfLiteStablehloCompositeParams cache_update_params_{};
  ::tflite::IntArrayUniquePtr cache_update_inputs_;
  ::tflite::IntArrayUniquePtr cache_update_outputs_;
  TfLiteNode cache_update_node_{};

  std::vector<uint8_t> sparse_sdpa_attributes_;
  TfLiteStablehloCompositeParams sparse_sdpa_params_{};
  ::tflite::IntArrayUniquePtr sparse_sdpa_inputs_;
  ::tflite::IntArrayUniquePtr sparse_sdpa_outputs_;
  TfLiteNode sparse_sdpa_node_{};
};

TEST(SparseSdpaTransposedParserTest, AppendsParamsOfProducingCacheUpdate) {
  QsaTfLiteGraph tflite_graph;
  ::ml_drift::GraphFloat32 graph;
  tflite_graph.ParseCacheUpdate(&graph);
  tflite_graph.ParseSparseSdpa(&graph);

  ASSERT_THAT(graph.nodes(), SizeIs(2));
  const ::ml_drift::Node* cache_update = graph.nodes()[0];
  const ::ml_drift::Node* sparse_sdpa = graph.nodes()[1];
  ASSERT_EQ(cache_update->operation.type, kAddValuesToCacheType);
  ASSERT_EQ(sparse_sdpa->operation.type, kSparseSdpaTransposedType);

  const std::vector<::ml_drift::Value*> cache_update_inputs =
      graph.FindInputs(cache_update->id);
  const std::vector<::ml_drift::Value*> sparse_sdpa_inputs =
      graph.FindInputs(sparse_sdpa->id);
  ASSERT_THAT(cache_update_inputs, SizeIs(3));
  ASSERT_THAT(sparse_sdpa_inputs, SizeIs(6));
  EXPECT_EQ(sparse_sdpa_inputs[kSparseSdpaParamsGpuInput]->id,
            cache_update_inputs[kCacheUpdateParamsGpuInput]->id);
  EXPECT_EQ(sparse_sdpa_inputs[kSparseSdpaParamsGpuInput]->tensor.type,
            ::ml_drift::DataType::kInt32);

  const auto* attr = std::any_cast<SparseSdpaTransposedAttributes>(
      &sparse_sdpa->operation.attributes);
  ASSERT_NE(attr, nullptr);
  EXPECT_TRUE(attr->from_cache_update);
  EXPECT_TRUE(attr->is_causal);
  EXPECT_EQ(attr->query_start_param_idx, 0);
}

TEST(SparseSdpaTransposedParserTest, KeepsFiveInputsWithoutCacheUpdate) {
  QsaTfLiteGraph tflite_graph;
  ::ml_drift::GraphFloat32 graph;
  tflite_graph.ParseSparseSdpa(&graph);

  ASSERT_THAT(graph.nodes(), SizeIs(1));
  const ::ml_drift::Node* sparse_sdpa = graph.nodes()[0];
  EXPECT_THAT(graph.FindInputs(sparse_sdpa->id), SizeIs(5));
  const auto* attr = std::any_cast<SparseSdpaTransposedAttributes>(
      &sparse_sdpa->operation.attributes);
  ASSERT_NE(attr, nullptr);
  EXPECT_FALSE(attr->from_cache_update);
}

TEST(SparseSdpaTransposedParserTest, KeepsFiveInputsForRingBufferCacheUpdate) {
  QsaTfLiteGraph tflite_graph({.is_ring_buffer = true});
  ::ml_drift::GraphFloat32 graph;
  tflite_graph.ParseCacheUpdate(&graph);
  tflite_graph.ParseSparseSdpa(&graph);

  ASSERT_THAT(graph.nodes(), SizeIs(2));
  const ::ml_drift::Node* sparse_sdpa = graph.nodes()[1];
  EXPECT_THAT(graph.FindInputs(sparse_sdpa->id), SizeIs(5));
  const auto* attr = std::any_cast<SparseSdpaTransposedAttributes>(
      &sparse_sdpa->operation.attributes);
  ASSERT_NE(attr, nullptr);
  EXPECT_TRUE(attr->from_cache_update);
}

TEST(SparseSdpaTransposedParserTest, KeepsFiveInputsWhenNonCausal) {
  QsaTfLiteGraph tflite_graph({.is_causal = false});
  ::ml_drift::GraphFloat32 graph;
  tflite_graph.ParseCacheUpdate(&graph);
  tflite_graph.ParseSparseSdpa(&graph);

  ASSERT_THAT(graph.nodes(), SizeIs(2));
  const ::ml_drift::Node* sparse_sdpa = graph.nodes()[1];
  EXPECT_THAT(graph.FindInputs(sparse_sdpa->id), SizeIs(5));
  const auto* attr = std::any_cast<SparseSdpaTransposedAttributes>(
      &sparse_sdpa->operation.attributes);
  ASSERT_NE(attr, nullptr);
  EXPECT_TRUE(attr->from_cache_update);
  EXPECT_FALSE(attr->is_causal);
}

TEST(SparseSdpaTransposedParserTest, KeepsFiveInputsWhenCacheUpdateSeqDiffers) {
  QsaTfLiteGraph tflite_graph({.update_seq_len = 2});
  ::ml_drift::GraphFloat32 graph;
  tflite_graph.ParseCacheUpdate(&graph);
  tflite_graph.ParseSparseSdpa(&graph);

  ASSERT_THAT(graph.nodes(), SizeIs(2));
  const ::ml_drift::Node* sparse_sdpa = graph.nodes()[1];
  EXPECT_THAT(graph.FindInputs(sparse_sdpa->id), SizeIs(5));
}

}  // namespace
}  // namespace litert::ml_drift
