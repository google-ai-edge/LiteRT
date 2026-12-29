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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_TENSORRT_GRAPH_BUILDER_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_TENSORRT_GRAPH_BUILDER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/bytecode.h"

namespace litert::nvidia {

class TensorRtWeightStoreBuilder;

struct TensorRtLlmHeadBuildData {
  uint32_t hidden_output_port = 0;
  uint32_t logits_output_port = 0;
  uint32_t k = 0;
  uint32_t n = 0;
  float soft_cap = 0.0f;
  TensorRtLlmHeadWeightFormat weight_format =
      TensorRtLlmHeadWeightFormat::kInvalid;
  // Aliases the partition model's constant buffer. The compiler serializes
  // this span before the model is released, avoiding a second ~96 MiB host
  // copy for Gemma4's packed INT2 vocabulary head.
  absl::Span<const uint8_t> packed_weights;
  std::vector<uint8_t> bf16_scales;
};

// A decode step that feeds itself (TensorRtStepFeed): the signature's
// embeddings, positions, cache parameter and mask inputs by port, the logits
// output, and the token table (the vocabulary head's INT4 weights in the
// model file, tied to the embedder's table) with the rows' FP32 scales.
struct TensorRtStepFeedBuildData {
  uint32_t embeddings_port = kTensorRtStepFeedNoPort;
  uint32_t positions_port = kTensorRtStepFeedNoPort;
  uint32_t param_port = kTensorRtStepFeedNoPort;
  uint32_t local_mask_port = kTensorRtStepFeedNoPort;
  uint32_t global_mask_port = kTensorRtStepFeedNoPort;
  uint32_t per_layer_port = kTensorRtStepFeedNoPort;
  uint32_t per_layer_count = 0;
  uint32_t per_layer_width = 0;
  uint32_t logits_output_port = 0;
  uint32_t vocab = 0;
  uint32_t dim = 0;
  uint32_t ring = 0;
  uint32_t window = 0;
  uint64_t table_offset = 0;
  float multiplier = 1.0f;
  std::vector<uint8_t> row_scales;  // vocab little-endian FP32 values
  uint32_t table_bits = 4;
  float table_zero_point = 0.0f;
};

struct TensorRtRefitWeightBuildData {
  std::string name;
  TensorRtWeightDataType data_type = TensorRtWeightDataType::kFloat;
  uint64_t count = 0;
  std::vector<uint8_t> data;
};

// A placeholder constant of the plan that stands for a segment of a weight
// store (weight_store_builder.h): `bytes` is the segment plus one granule.
struct TensorRtWeightHolderBuildData {
  std::string name;
  uint32_t segment = 0;
  uint64_t bytes = 0;
};

// A batched decode engine of `slots` sequence slots (slot_network.h), built
// beside a decode step's engine when LITERT_NVIDIA_DISPATCH_SLOTS asks.
struct TensorRtSlotPlanBuildData {
  int32_t slots = 0;
  std::vector<uint8_t> engine;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
};

struct TensorRtBuildResult {
  std::vector<uint8_t> engine;
  std::vector<TensorRtSlotPlanBuildData> slot_plans;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::optional<TensorRtLlmHeadBuildData> trtllm_head;
  std::optional<TensorRtStepFeedBuildData> step_feed;
  std::vector<TensorRtRefitWeightBuildData> refit_weights;
  bool is_stripped_plan = false;
  // Not empty when the plan was built without its packed plugin weights.
  std::vector<TensorRtWeightHolderBuildData> weight_holders;
};

// Shared-weight mode builds stripped, refittable plans. The compiler plugin
// then stores each unique named weight once in a multi-engine bytecode bundle.
// On by default when the AOT cache directory and the model path give the
// compilation a weight store; LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS sets it.
bool TensorRtSharedWeightsEnabled();

bool IsTensorRtOpSupported(const litert::compiler::Op& op);

// A matched plain-op factorized MLP in a subgraph: `members` holds every op
// the region matcher requires in the same compiled engine, and `products`
// holds the six centered INT2 FULLY_CONNECTED / BATCH_MATMUL ops that have no
// standalone lowering.
struct TensorRtFactorizedMlpGroup {
  std::vector<LiteRtOp> members;
  std::vector<LiteRtOp> products;
};

std::vector<TensorRtFactorizedMlpGroup> CollectFactorizedMlpProductGroups(
    const litert::compiler::Subgraph& subgraph);

// An op of a kind the compile log counts per signature (tracked_ops_log.h):
// the odml.rotated_linear composite, the "moe" custom op, the
// odml.fused_sdpa_cache_update composite over float caches,
// odml.sdpa_transposed with a float query over INT8 caches
// ("int8_cache_sdpa"), a FULLY_CONNECTED whose float weights exceed the byte
// cap ("float_head"), a CONCATENATION that odml.sdpa_transposed reads as a
// cache ("cache_extension"), BROADCAST_TO ("tfl.broadcast_to"), and SCATTER
// ("shlo.scatter").
struct TensorRtTrackedOp {
  // "odml.rotated_linear", "moe", "odml.fused_sdpa_cache_update",
  // "int8_cache_sdpa", "float_head", "cache_extension", "tfl.broadcast_to" or
  // "shlo.scatter"; null for every other op.
  const char* kind = nullptr;
  // Null when IsTensorRtOpSupported takes the op, else a stable token that
  // says why not. For a "cache_extension", why the CONCATENATION is not an
  // extension of a cache the graph only reads (cache_extension.h), which
  // leaves the composite that reads it out; the CONCATENATION itself may
  // still be taken.
  const char* reject_reason = nullptr;
};

TensorRtTrackedOp DescribeTrackedTensorRtOp(const litert::compiler::Op& op);

// With a `weight_store`, the packed weights of the CUDA subbyte plugins that
// are views of the model file are not copied into the plan: the plugins read
// them in placeholder constants that stand for segments of the store.
// `shared_cache_inputs` names the KV cache inputs another engine of the
// process keeps in place (LiteRtNvidiaSharedCacheInputs): they get the
// storage of this graph's own in-place caches.
Expected<TensorRtBuildResult> BuildTensorRtEngine(
    const litert::compiler::Subgraph& subgraph,
    absl::Span<const std::string> read_only_value_cache_inputs = {},
    TensorRtWeightStoreBuilder* weight_store = nullptr,
    absl::Span<const std::string> shared_cache_inputs = {});

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_TENSORRT_GRAPH_BUILDER_H_
