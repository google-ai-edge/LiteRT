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

#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_compiler_context.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_c_types_printing.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/filesystem.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/argmax_head.h"
#include "litert/vendors/nvidia/compiler/aux_stream_policy.h"
#include "litert/vendors/nvidia/compiler/cache_extension.h"
#include "litert/vendors/nvidia/compiler/decomposition_source.h"
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/compiler/hat_weights.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_op.h"
#include "litert/vendors/nvidia/compiler/moe_ext_op.h"
#include "litert/vendors/nvidia/compiler/partition_filter.h"
#include "litert/vendors/nvidia/compiler/patch_embedding.h"
#include "litert/vendors/nvidia/compiler/product_groups.h"
#include "litert/vendors/nvidia/compiler/qsa_position_preamble.h"
#include "litert/vendors/nvidia/compiler/region_source.h"
#include "litert/vendors/nvidia/compiler/shared_kv_heads_match.h"
#include "litert/vendors/nvidia/compiler/state_readers.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/tracked_ops_log.h"
#include "litert/vendors/nvidia/compiler/vision_pooling_ops.h"
#include "litert/vendors/nvidia/compiler/weight_holder_calibration.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/compiler/weight_store_policy.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "litert/vendors/nvidia/compiler/windowed_router_anchor.h"
#include "litert/vendors/nvidia/cuda_vmm.h"
#include "litert/vendors/nvidia/decode_slots.h"
#include "litert/vendors/nvidia/experimental/megakernel/megakernel_lowering.h"
#include "litert/vendors/nvidia/memory_profile.h"
#include "NvInferRuntime.h"
#include "NvInferVersion.h"
#include "litert/vendors/nvidia/tensorrt_runtime.h"
#include "litert/vendors/nvidia/windows_compat.h"

#ifdef _WIN32
#define fstat NvidiaFstat
#define open NvidiaOpen
#define close _close
#define unlink NvidiaUnlink
#define fsync _commit
#define getpid _getpid
#define fdopen _fdopen
#endif

namespace {

using litert::Error;
using litert::Expected;

// An op that the plugin selects, with the index of its partition.
using OpWithPartitionIndex = std::pair<LiteRtOp, LiteRtParamIndex>;

constexpr char kPluginManufacturer[] = "NVIDIA";
constexpr char kPluginSocModel[] = "tensorrt-rtx";
constexpr uint32_t kNvidiaCompilerCacheSchemaVersion = 104;
static_assert(kNvidiaCompilerCacheSchemaVersion >=
              litert::nvidia::lut_ops::kCacheSchema);

enum class PartitionPolicy {
  kDefault,
  kSafe,
  kGemma4,
  kQwen35,
  kCompute,
  kAll,
  kDiffusion,
};

std::string PartitionName(int index) {
  return "tensorrt_partition_" + std::to_string(index);
}

uint64_t HashSharedWeight(
    const litert::nvidia::TensorRtRefitWeightBuildData& weight) {
  constexpr uint64_t kOffset = 14695981039346656037ULL;
  constexpr uint64_t kPrime = 1099511628211ULL;
  uint64_t hash = kOffset;
  auto add_bytes = [&](const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
      hash ^= bytes[i];
      hash *= kPrime;
    }
  };
  add_bytes(&weight.data_type, sizeof(weight.data_type));
  add_bytes(&weight.count, sizeof(weight.count));
  add_bytes(weight.data.data(), weight.data.size());
  return hash;
}

class SharedWeightDeduper {
 public:
  uint32_t Add(litert::nvidia::TensorRtRefitWeightBuildData weight) {
    logical_bytes_ += weight.data.size();
    const uint64_t hash = HashSharedWeight(weight);
    auto& candidates = indexes_by_hash_[hash];
    for (uint32_t index : candidates) {
      const auto& existing = weights_[index];
      if (existing.data_type == weight.data_type &&
          existing.count == weight.count && existing.data == weight.data) {
        return index;
      }
    }
    const uint32_t index = static_cast<uint32_t>(weights_.size());
    unique_bytes_ += weight.data.size();
    weights_.push_back(
        {weight.data_type, weight.count, std::move(weight.data)});
    candidates.push_back(index);
    return index;
  }

  const std::vector<litert::nvidia::TensorRtSharedWeight>& weights() const {
    return weights_;
  }
  size_t logical_bytes() const { return logical_bytes_; }
  size_t unique_bytes() const { return unique_bytes_; }

 private:
  std::vector<litert::nvidia::TensorRtSharedWeight> weights_;
  absl::flat_hash_map<uint64_t, std::vector<uint32_t>> indexes_by_hash_;
  size_t logical_bytes_ = 0;
  size_t unique_bytes_ = 0;
};

struct PendingBundleEntry {
  std::string function_name;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::vector<uint8_t> engine;
  std::optional<litert::nvidia::TensorRtLlmHeadBuildData> trtllm_head;
  std::optional<litert::nvidia::TensorRtStepFeedBuildData> step_feed;
  std::vector<litert::nvidia::TensorRtSharedWeightRef> refit_weights;
  // Where the packed plugin weights of a plan built without them come from;
  // its private runs alias private_runs.
  std::optional<litert::nvidia::TensorRtWeightStore> weight_store;
  std::vector<litert::nvidia::TensorRtWeightHolderCalibration::Run>
      private_runs;

  // The view borrows this entry and the caller-provided head and feed storage.
  litert::nvidia::TensorRtBundleEntry View(
      litert::nvidia::TensorRtLlmHead& head,
      litert::nvidia::TensorRtStepFeed& feed) const {
    const litert::nvidia::TensorRtLlmHead* head_ptr = nullptr;
    const litert::nvidia::TensorRtStepFeed* feed_ptr = nullptr;
    if (step_feed.has_value()) {
      feed.embeddings_port = step_feed->embeddings_port;
      feed.positions_port = step_feed->positions_port;
      feed.param_port = step_feed->param_port;
      feed.local_mask_port = step_feed->local_mask_port;
      feed.global_mask_port = step_feed->global_mask_port;
      feed.per_layer_port = step_feed->per_layer_port;
      feed.per_layer_count = step_feed->per_layer_count;
      feed.per_layer_width = step_feed->per_layer_width;
      feed.logits_output_port = step_feed->logits_output_port;
      feed.vocab = step_feed->vocab;
      feed.dim = step_feed->dim;
      feed.ring = step_feed->ring;
      feed.window = step_feed->window;
      feed.table_offset = step_feed->table_offset;
      feed.multiplier = step_feed->multiplier;
      feed.row_scales = step_feed->row_scales.data();
      feed.row_scales_size = step_feed->row_scales.size();
      feed.table_bits = step_feed->table_bits;
      feed.table_zero_point = step_feed->table_zero_point;
      feed_ptr = &feed;
    }
    if (trtllm_head.has_value()) {
      head.hidden_output_port = trtllm_head->hidden_output_port;
      head.logits_output_port = trtllm_head->logits_output_port;
      head.k = trtllm_head->k;
      head.n = trtllm_head->n;
      head.soft_cap = trtllm_head->soft_cap;
      head.weight_format = trtllm_head->weight_format;
      head.packed_weights = trtllm_head->packed_weights.data();
      head.packed_weights_size = trtllm_head->packed_weights.size();
      head.bf16_scales = trtllm_head->bf16_scales.data();
      head.bf16_scales_size = trtllm_head->bf16_scales.size();
      head_ptr = &head;
    }
    return {function_name, input_names,
            output_names,  engine.data(),
            engine.size(), head_ptr,
            refit_weights, weight_store.has_value() ? &*weight_store : nullptr,
            feed_ptr};
  }
};

std::string TensorSummary(const litert::compiler::Tensor& tensor) {
  std::string summary =
      "tensor=" + std::to_string(tensor.TensorIndex()) +
      " type=" + std::to_string(static_cast<int>(tensor.ElementType()));
  auto ranked_type = tensor.RankedTensorType();
  if (ranked_type) {
    summary += " shape=[";
    const auto dims = ranked_type->Layout().Dimensions();
    for (int i = 0; i < dims.size(); ++i) {
      if (i > 0) {
        summary += "x";
      }
      summary += std::to_string(dims[i]);
    }
    summary += "]";
  } else {
    summary += " shape=<unranked>";
  }
  summary += tensor.HasWeights() ? " const" : " runtime";
  summary += " qtype=" + std::to_string(tensor.QTypeId());
  return summary;
}

std::string OpSummary(const litert::compiler::Op& op) {
  std::string summary =
      std::string(litert::GetOpCodeStringView(op.Code())) + " inputs={";
  for (int i = 0; i < op.Inputs().size(); ++i) {
    if (i > 0) {
      summary += "; ";
    }
    summary += TensorSummary(op.Inputs()[i]);
  }
  summary += "} outputs={";
  for (int i = 0; i < op.Outputs().size(); ++i) {
    if (i > 0) {
      summary += "; ";
    }
    summary += TensorSummary(op.Outputs()[i]);
  }
  summary += "}";
  return summary;
}

bool LogPartitionOps() {
  const char* value = std::getenv("LITERT_NVIDIA_TENSORRT_LOG_PARTITION_OPS");
  return value != nullptr && value[0] != '\0';
}

bool LogUnsupportedOps() {
  const char* value = std::getenv("LITERT_NVIDIA_TENSORRT_LOG_UNSUPPORTED_OPS");
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// The ops a partition may take (LITERT_NVIDIA_TENSORRT_PARTITION_POLICY). By
// default the ops of the transformer exports the plugin is validated on
// (IsValidatedLlmTensorRtOp); "safe" keeps a few elementwise ops in at most 8
// islands, for a graph none of those exports resembles, and "gemma4" and
// "qwen3_5" name the lists the default merges. "all" takes every op the
// builder supports. "diffusion" takes them too, and is the policy of the
// graphs of an image generation model: what else it decides is in
// diffusion_lowering.h. An unknown value is "safe".
PartitionPolicy GetPartitionPolicy() {
  const char* value = std::getenv("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY");
  if (value == nullptr || value[0] == '\0') {
    return PartitionPolicy::kDefault;
  }
  const std::string policy(value);
  if (policy == "safe") {
    return PartitionPolicy::kSafe;
  }
  if (policy == "all") {
    return PartitionPolicy::kAll;
  }
  if (litert::nvidia::IsDiffusionPartitionPolicy(value)) {
    return PartitionPolicy::kDiffusion;
  }
  if (policy == "gemma4") {
    return PartitionPolicy::kGemma4;
  }
  if (policy == "qwen3_5") {
    return PartitionPolicy::kQwen35;
  }
  if (policy == "compute") {
    return PartitionPolicy::kCompute;
  }
  return PartitionPolicy::kSafe;
}

const char* PartitionPolicyName(PartitionPolicy policy) {
  switch (policy) {
    case PartitionPolicy::kDefault:
      return "default";
    case PartitionPolicy::kAll:
      return "all";
    case PartitionPolicy::kDiffusion:
      return litert::nvidia::kDiffusionPartitionPolicy;
    case PartitionPolicy::kCompute:
      return "compute";
    case PartitionPolicy::kGemma4:
      return "gemma4";
    case PartitionPolicy::kQwen35:
      return "qwen3_5";
    case PartitionPolicy::kSafe:
      return "safe";
  }
}

bool IsComputeHeavyOp(const litert::compiler::Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflCustom:
    case kLiteRtOpCodeShloComposite:
      return litert::nvidia::lut_ops::Name(op) != nullptr;
    case kLiteRtOpCodeTflBatchMatmul:
    case kLiteRtOpCodeTflConv2d:
    case kLiteRtOpCodeTflFullyConnected:
    case kLiteRtOpCodeTflSoftmax:
      return true;
    default:
      return false;
  }
}

bool IsSafeGemma4Op(const litert::compiler::Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflAdd:
    case kLiteRtOpCodeTflMul:
    case kLiteRtOpCodeTflSub:
    case kLiteRtOpCodeTflDiv:
    case kLiteRtOpCodeTflMaximum:
    case kLiteRtOpCodeTflRsqrt:
    case kLiteRtOpCodeTflReshape:
    case kLiteRtOpCodeTflSum:
      return true;
    default:
      return false;
  }
}

bool IsValidatedGemma4TensorRtOp(const litert::compiler::Op& op) {
  // The full Gemma4 transformer stack. Delegating whole layers as few large
  // islands is required for output quality: every extra island boundary is a
  // CPU/TensorRT requantization seam, and past ~two dozen seams per token the
  // accumulated drift corrupts greedy decoding. The int32 cache-position
  // arithmetic (div, floor_mod, minimum) between the position preamble and
  // the transformer stack is included so each signature forms one island;
  // leaving those few ops on the CPU costs a second engine invocation plus
  // around twenty synchronous boundary copies on every decode step.
  switch (op.Code()) {
    case kLiteRtOpCodeTflAdd:
    case kLiteRtOpCodeTflBatchMatmul:
    case kLiteRtOpCodeTflCast:
    case kLiteRtOpCodeTflConcatenation:
    case kLiteRtOpCodeTflCos:
    // Gemma 4 26B-A4B: the mixture-of-experts op, its router's top-k, the
    // masks' Equal and the inlined attention composites' Mean.
    case kLiteRtOpCodeTflCustom:
    case kLiteRtOpCodeTflDequantize:
    case kLiteRtOpCodeTflDiv:
    case kLiteRtOpCodeTflDynamicUpdateSlice:
    case kLiteRtOpCodeTflEqual:
    case kLiteRtOpCodeTflFill:
    case kLiteRtOpCodeTflFloorMod:
    case kLiteRtOpCodeTflFullyConnected:
    case kLiteRtOpCodeTflGelu:
    case kLiteRtOpCodeTflGreaterEqual:
    case kLiteRtOpCodeTflLess:
    case kLiteRtOpCodeTflLogicalAnd:
    // The SiLU between the stages of a factorized MLP (LOGISTIC, MUL).
    case kLiteRtOpCodeTflLogistic:
    case kLiteRtOpCodeTflMaximum:
    case kLiteRtOpCodeTflMean:
    case kLiteRtOpCodeTflMinimum:
    case kLiteRtOpCodeTflMul:
    case kLiteRtOpCodeTflNotEqual:
    // Only as the selector of a table lookup (the Gemma 4 vision export's
    // position embeddings); other one-hots are not supported.
    case kLiteRtOpCodeTflOneHot:
    case kLiteRtOpCodeTflPack:
    case kLiteRtOpCodeTflQuantize:
    case kLiteRtOpCodeTflReduceMax:
    case kLiteRtOpCodeTflReshape:
    case kLiteRtOpCodeTflRsqrt:
    case kLiteRtOpCodeTflSelectV2:
    case kLiteRtOpCodeShloComposite:
    case kLiteRtOpCodeTflSin:
    case kLiteRtOpCodeTflSlice:
    case kLiteRtOpCodeTflSoftmax:
    case kLiteRtOpCodeTflSub:
    case kLiteRtOpCodeTflSum:
    case kLiteRtOpCodeTflTanh:
    case kLiteRtOpCodeTflTopkV2:
    case kLiteRtOpCodeTflTranspose:
    case kLiteRtOpCodeTflUnpack:
      return true;
    default:
      return false;
  }
}

// The single user of `tensor`, if it has one of code `code`.
std::optional<litert::compiler::Op> OnlyUser(
    const litert::compiler::Tensor& tensor, LiteRtOpCode code) {
  const auto uses = tensor.Uses();
  if (uses.size() != 1 || uses[0].user.Code() != code) return std::nullopt;
  return uses[0].user;
}

// The producer of `tensor`, if of code `code`.
std::optional<litert::compiler::Op> ProducerOf(
    const litert::compiler::Tensor& tensor, LiteRtOpCode code) {
  if (tensor.IsSubgraphInput() || tensor.HasWeights()) return std::nullopt;
  const auto op = tensor.GetDefiningOp();
  if (!op || op->Code() != code) return std::nullopt;
  return *op;
}

// Whether `mul` is the product sign(g) * sqrt(max(abs(g), c)) of Qwen 4's PLE
// gate (sigmoid of it): SIGN and ABS of one tensor, MAXIMUM with a constant,
// SQRT, MUL.
bool IsSignedRootProduct(const litert::compiler::Op& mul) {
  if (mul.Code() != kLiteRtOpCodeTflMul || mul.Inputs().size() != 2) {
    return false;
  }
  for (int i = 0; i < 2; ++i) {
    const auto sign = ProducerOf(mul.Inputs()[i], kLiteRtOpCodeTflSign);
    const auto root = ProducerOf(mul.Inputs()[1 - i], kLiteRtOpCodeTflSqrt);
    if (!sign || !root) continue;
    const auto floor = ProducerOf(root->Inputs()[0], kLiteRtOpCodeTflMaximum);
    if (!floor || floor->Inputs().size() != 2) continue;
    for (int j = 0; j < 2; ++j) {
      const auto abs = ProducerOf(floor->Inputs()[j], kLiteRtOpCodeTflAbs);
      if (abs && floor->Inputs()[1 - j].HasWeights() &&
          abs->Inputs()[0].Get() == sign->Inputs()[0].Get()) {
        return true;
      }
    }
  }
  return false;
}

// SIGN, ABS and SQRT are taken only as parts of that product: the Gemma 4
// vision encoders' SIGN ops keep their place.
bool IsSignedRootOp(const litert::compiler::Op& op) {
  const auto result = [](const litert::compiler::Op& o) {
    return o.Outputs()[0];
  };
  switch (op.Code()) {
    case kLiteRtOpCodeTflSign: {
      const auto mul = OnlyUser(result(op), kLiteRtOpCodeTflMul);
      return mul && IsSignedRootProduct(*mul);
    }
    case kLiteRtOpCodeTflSqrt: {
      const auto mul = OnlyUser(result(op), kLiteRtOpCodeTflMul);
      return mul && IsSignedRootProduct(*mul);
    }
    case kLiteRtOpCodeTflAbs: {
      const auto floor = OnlyUser(result(op), kLiteRtOpCodeTflMaximum);
      if (!floor) return false;
      const auto root = OnlyUser(result(*floor), kLiteRtOpCodeTflSqrt);
      if (!root) return false;
      const auto mul = OnlyUser(result(*root), kLiteRtOpCodeTflMul);
      return mul && IsSignedRootProduct(*mul);
    }
    default:
      return false;
  }
}

// Gemma 4's stack and Qwen 3.5's hybrid stack in whole-signature islands:
// Qwen's attention layers use Gemma's composites, and its Gated DeltaNet
// layers add the gated_delta_update custom op, the short convolution composite
// and the elementwise ops of their gates and decays. No Gemma 4 export has
// those elementwise ops outside the decompositions of the composites the
// plugin lowers (odml.cache_update's GREATER), so its islands stay the same.
// Qwen 4 adds the SIGN, ABS and SQRT of its PLE gate, there only. The ABS of
// a hat weight (hat_weights.h) is taken too: left on the CPU, it splits the
// graph that interpolates a table around it.
bool IsValidatedLlmTensorRtOp(const litert::compiler::Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflExp:
    case kLiteRtOpCodeTflGreater:
    case kLiteRtOpCodeTflLog:
    case kLiteRtOpCodeTflLogistic:
    case kLiteRtOpCodeTflRound:
      return true;
    case kLiteRtOpCodeTflSign:
    case kLiteRtOpCodeTflSqrt:
      return IsSignedRootOp(op);
    case kLiteRtOpCodeTflAbs:
      return IsSignedRootOp(op) || litert::nvidia::IsHatWeightAbs(op);
    default:
      return IsValidatedGemma4TensorRtOp(op);
  }
}

bool MatchesOpNameToken(const litert::compiler::Op& op,
                        const std::string& token) {
  if (token.empty()) {
    return false;
  }
  const std::string op_name(litert::GetOpCodeStringView(op.Code()));
  if (token == op_name) {
    return true;
  }
  const size_t dot = op_name.find('.');
  return dot != std::string::npos && token == op_name.substr(dot + 1);
}

bool EnvOpListContains(const char* env_name, const litert::compiler::Op& op) {
  const char* value = std::getenv(env_name);
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  const std::string list(value);
  size_t begin = 0;
  while (begin < list.size()) {
    size_t end = list.find(',', begin);
    if (end == std::string::npos) {
      end = list.size();
    }
    if (MatchesOpNameToken(op, list.substr(begin, end - begin))) {
      return true;
    }
    begin = end + 1;
  }
  return false;
}

// True if `name` appears in the comma-separated list env var `env_name`.
bool EnvNameListContains(const char* env_name, const char* name) {
  const char* value = std::getenv(env_name);
  if (value == nullptr || value[0] == '\0' || name == nullptr) {
    return false;
  }
  const std::string list(value);
  const std::string target(name);
  size_t begin = 0;
  while (begin < list.size()) {
    size_t end = list.find(',', begin);
    if (end == std::string::npos) {
      end = list.size();
    }
    if (list.compare(begin, end - begin, target) == 0) {
      return true;
    }
    begin = end + 1;
  }
  return false;
}

bool EnvEnableOpListIsSet() {
  const char* value = std::getenv("LITERT_NVIDIA_TENSORRT_ENABLE_OPS");
  return value != nullptr && value[0] != '\0';
}

// The ops of Qwen 4's PLE n-gram hash the default policy otherwise leaves on
// the CPU: in a subgraph with a BITWISE_XOR only (the Gemma 4 vision encoders
// hold LOGICAL_OR and GATHER ops that keep their place).
bool IsHashOp(const litert::compiler::Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflBitwiseXor:
    case kLiteRtOpCodeTflLogicalOr:
    case kLiteRtOpCodeTflGather:
      return true;
    default:
      return false;
  }
}

bool IsPolicyAllowedOp(const litert::compiler::Op& op, PartitionPolicy policy) {
  if (EnvEnableOpListIsSet()) {
    return EnvOpListContains("LITERT_NVIDIA_TENSORRT_ENABLE_OPS", op);
  }
  switch (policy) {
    case PartitionPolicy::kAll:
    case PartitionPolicy::kDiffusion:
      return true;
    case PartitionPolicy::kCompute:
      return IsComputeHeavyOp(op);
    case PartitionPolicy::kGemma4:
      return IsValidatedGemma4TensorRtOp(op);
    case PartitionPolicy::kDefault:
      // The validated LLM ops, and the patch embedding of a vision
      // transformer (patch_embedding.h): alone on the CPU it is one more
      // boundary in front of the engine. No other CONV_2D is taken.
      return IsValidatedLlmTensorRtOp(op) ||
             litert::nvidia::IsPatchEmbeddingConv2d(op);
    case PartitionPolicy::kQwen35:
      return IsValidatedLlmTensorRtOp(op);
    case PartitionPolicy::kSafe:
      return IsSafeGemma4Op(op);
  }
}

bool IsEnvDisabledOp(const litert::compiler::Op& op) {
  return EnvOpListContains("LITERT_NVIDIA_TENSORRT_DISABLE_OPS", op);
}

size_t EnvSizeT(const char* name, size_t default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return default_value;
  }
  char* end = nullptr;
  const uint64_t parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0) {
    return default_value;
  }
  return static_cast<size_t>(parsed);
}

bool EnvEnabled(const char* name, bool default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return default_value;
  }
  return std::strcmp(value, "0") != 0;
}

std::string Hex64(uint64_t value) {
  char buffer[17];
  std::snprintf(buffer, sizeof(buffer), "%016llx",
                static_cast<unsigned long long>(value));
  return buffer;
}

std::string BuildCompilerSdkVersion() {
  const std::string base_version =
      "TensorRT-RTX via NvInfer headers " + std::to_string(NV_TENSORRT_MAJOR) +
      "." + std::to_string(NV_TENSORRT_MINOR) + "." +
      std::to_string(NV_TENSORRT_PATCH) +
      " cache-schema=" + std::to_string(kNvidiaCompilerCacheSchemaVersion);
  // Without an AOT directory the version names no configuration: LiteRT's
  // own compilation cache (its compiler cache directory) then sees none of
  // the variables below, so one such cache must not serve two NVIDIA
  // configurations.
  const char* aot_cache_dir =
      std::getenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR");
  if (aot_cache_dir == nullptr || aot_cache_dir[0] == '\0') {
    return base_version;
  }

  // LiteRT includes the SDK-version string in its compilation-cache key. Raw
  // environment values are intentional: an explicit default may cause an
  // extra cache miss, but can never reuse an engine compiled under a different
  // NVIDIA configuration.
  constexpr const char* kCompileEnvironmentVariables[] = {
      "CUDA_VISIBLE_DEVICES",
      // How the mixture-of-experts plugins of an engine take prefill's rows,
      // and with it the workspace they ask for (moe_plugin.h).
      "LITERT_NVIDIA_MOE_POST_ARENA_HINT_NARROW",
      "LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS",
      "LITERT_NVIDIA_TENSORRT_ALLOW_TF32",
      "LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR",
      "LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
      "LITERT_NVIDIA_TENSORRT_DECODE_ATTENTION_PLUGIN",
      "LITERT_NVIDIA_TENSORRT_BUILDER_OPT_LEVEL",
      "LITERT_NVIDIA_TENSORRT_BLOCK_SCALES_IN_STORE",
      "LITERT_NVIDIA_TENSORRT_CACHE_STORAGE",
      "LITERT_NVIDIA_TENSORRT_CUDA_GEMM",
      "LITERT_NVIDIA_TENSORRT_DEBUG_TENSORS",
      "LITERT_NVIDIA_TENSORRT_DISABLE_FC_SHAPES",
      "LITERT_NVIDIA_TENSORRT_DISABLE_INT8_ELEMENTWISE",
      "LITERT_NVIDIA_TENSORRT_DISABLE_OPS",
      "LITERT_NVIDIA_TENSORRT_DISABLE_SUBBYTE_WEIGHTS",
      "LITERT_NVIDIA_TENSORRT_ENABLE_OPS",
      "LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE",
      "LITERT_NVIDIA_TENSORRT_FC_BLOCK_SCALES",
      "LITERT_NVIDIA_TENSORRT_FILTER_SMALL_PARTITIONS",
      "LITERT_NVIDIA_TENSORRT_FOLD_INPUT_SCALE",
      "LITERT_NVIDIA_TENSORRT_FP16",
      "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS",
      "LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS",
      "LITERT_NVIDIA_TENSORRT_FUSE_GEMV_GROUPS",
      "LITERT_NVIDIA_TENSORRT_FUSE_MOE_ROUTER",
      "LITERT_NVIDIA_TENSORRT_FUSE_MOE_BLOCK",
      "LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_NET",
      // =0: the cache updates of decode and verify steps as layers of their
      // own, not written by the QkvNormRope plugin (tensorrt_graph_builder.cc,
      // PlanFusedKvWrite). On by default, so it is here, always in the key,
      // and not among the switches below: an engine built before the fusion
      // must not be found under the default.
      "LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE",
      "LITERT_NVIDIA_TENSORRT_FUSE_NORM_GEMV",
      "LITERT_NVIDIA_TENSORRT_FUSE_SWIGLU",
      "LITERT_NVIDIA_TENSORRT_GLOBAL_ATTENTION_PLUGIN",
      "LITERT_NVIDIA_TENSORRT_GLOBAL_DECODE_TOKENS",
      "LITERT_NVIDIA_TENSORRT_INT8_BLOCKWISE_GEMM",
      "LITERT_NVIDIA_TENSORRT_INT8_CUDA_GEMM",
      "LITERT_NVIDIA_TENSORRT_JIT_HANDLE",
      // The most auxiliary streams an engine may use, for every engine
      // without a variable of its kind (kSwitchEnvironmentVariables has
      // those; aux_stream_policy.h).
      "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS",
      "LITERT_NVIDIA_TENSORRT_MAX_FC_WEIGHT_BYTES",
      "LITERT_NVIDIA_TENSORRT_MAX_FILL_BYTES",
      "LITERT_NVIDIA_TENSORRT_MAX_PARTITIONS",
      "LITERT_NVIDIA_TENSORRT_MAX_SELECTED_OPS",
      "LITERT_NVIDIA_TENSORRT_MAX_SUBGRAPH_OPS",
      "LITERT_NVIDIA_TENSORRT_MIN_PARTITION_OPS",
      "LITERT_NVIDIA_TENSORRT_MIN_PARTITION_OUTPUT_BYTES",
      "LITERT_NVIDIA_TENSORRT_MIN_SUBGRAPH_OPS",
      "LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES",
      "LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE",
      "LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS",
      "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY",
      "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
      "LITERT_NVIDIA_TENSORRT_RUNTIME_BMM_PRECISION",
      "LITERT_NVIDIA_TENSORRT_RUNTIME_BMM_CONTEXT_LIMIT",
      "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS",
      "LITERT_NVIDIA_TENSORRT_SKIP_SUBGRAPHS",
      "LITERT_NVIDIA_TENSORRT_SYNC_ALLOCATOR",
      "LITERT_NVIDIA_TENSORRT_TACTIC_DRAM_MB",
      "LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT",
      "LITERT_NVIDIA_TENSORRT_WEIGHT_STORE",
      "LITERT_NVIDIA_TENSORRT_WEIGHT_STORE_SEGMENT_MB",
      "LITERT_NVIDIA_TENSORRT_WEIGHT_STORE_SHARE_CONTENT",
      litert::nvidia::lut_ops::kSwitch,
      "LITERT_NVIDIA_TENSORRT_WINDOWED_MOE",
      "LITERT_NVIDIA_TENSORRT_WORKSPACE_MB",
      // =0: no anchor of a windowed router ahead of the trunk before its MoE
      // layer (windowed_router_anchor.h). On by default, so it is here,
      // always in the key, and not among the switches below: an engine built
      // before the anchor must not be found under the default.
      litert::nvidia::kWindowedRouterAsapAnchorVariable,
  };

  std::string configuration =
      "schema=" + std::to_string(kNvidiaCompilerCacheSchemaVersion) + "\n";
  configuration +=
      "tensorrt_runtime=" + std::to_string(getInferLibVersion()) + "\n";
  for (const char* name : kCompileEnvironmentVariables) {
    configuration += name;
    configuration += '=';
    const char* value = std::getenv(name);
    configuration += value == nullptr ? "<unset>" : value;
    configuration += '\n';
  }
  // Switches of behaviour that is off by default: in the key only when set,
  // so that the engines built without them keep their keys.
  constexpr const char* kSwitchEnvironmentVariables[] = {
      "LITERT_NVIDIA_MEGAKERNEL",
      "LITERT_NVIDIA_TENSORRT_GENERAL_ATTENTION",
      // =0: keep the per-thread value loop for many-row FP16 row caches
      // instead of vectorized loads.
      "LITERT_NVIDIA_DECODE_ATTENTION_FAST_ROW",
      // The batched decode engines built beside each decode engine.
      "LITERT_NVIDIA_DISPATCH_SLOTS",
      // Qwen 4's n-gram hash and lookups in the engine.
      "LITERT_NVIDIA_TENSORRT_ENGINE_NGRAM_HASH",
      // =0: Qwen 4's hyper-connection mixes op by op (no existing model has
      // one, so the default changes no engine of theirs).
      "LITERT_NVIDIA_TENSORRT_FUSE_HYPER_CONNECTION",
      // =0: Qwen 4's per-layer embedding past its projections op by op.
      "LITERT_NVIDIA_TENSORRT_FUSE_PLE",
      // =0: the combine's injection projection as a GEMV of its own.
      "LITERT_NVIDIA_TENSORRT_FUSE_HYPER_CONNECTION_COMBINE",
      // =0: keep INT8 sparse-attention value caches as [B, H, D, S] columns
      // instead of [B, H, S, D] rows.
      "LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS",
      // =0: CUDA-core FP32 path; =1: single-pass FP16 tiled path; =2 or unset:
      // high-precision split-weight tiled path.
      "LITERT_NVIDIA_QSA_INT8_TILED",
      // =0: lower INT8 cache updates via scatter instead of the cache-write
      // plugin (which also disables transposed INT8 value caches).
      "LITERT_NVIDIA_TENSORRT_INT8_CACHE_WRITE",
      // =0: keep odml.short_conv_step and odml.gated_delta_block as two FP32
      // plugins instead of fusing them into one BF16-I/O plugin.
      "LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK",
      // =0: keep standalone odml.short_conv_step per-row state window outputs
      // as separate TensorRT slices instead of folding them into the plugin.
      "LITERT_NVIDIA_TENSORRT_FUSE_SHORT_CONV_ROW_STATES",
      // =0: keep standalone softmax/top-k/renorm ahead of MoE instead of
      // routing from logits inside the MoE plugin.
      "LITERT_NVIDIA_TENSORRT_FUSE_MOE_LOGITS_ROUTING",
      // =0: keep BF16 QkvNormRope outputs and patch-based ring CacheUpdate.
      "LITERT_NVIDIA_TENSORRT_LOCAL_KV_FAST_WRITE",
      // =0: decline the odml.rotated_linear composite, whose decomposition
      // LiteRT then inlines (rotated_linear_op.h).
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR",
      // How that composite quantizes its activations for act_quant
      // "dynamic_int8": spec (the default), reference or float.
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8",
      // =0: keep odml.rotated_linear's rotation and dynamic_int8 quantizer as
      // TensorRT layers instead of the fused CUDA prologue plugin.
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_PROLOGUE",
      // =0: widen prefill centered INT2 weights with plain 2-bit codes instead
      // of centered 2q+1 codes with halved scales.
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_CENTERED_GEMM",
      // =0: keep small-batch odml.rotated_linear ops on separate prologue and
      // per-member GEMV plugins instead of LiteRtNvidiaRotatedLinearGroup.
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS",
      // =0: keep many-row odml.rotated_linear ops on separate prologue and
      // per-member GEMM plugins instead of LiteRtNvidiaRotatedLinearGemmGroup.
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS",
      // =0: keep LM-head (and router) logits in BF16 instead of FP32.
      "LITERT_NVIDIA_TENSORRT_FP32_LOGITS",
      // =0: leave to the CPU the "moe" ops with INT2 experts, with hidden
      // rotation inputs, with INT8 experts (moe_ext_op.h).
      "LITERT_NVIDIA_TENSORRT_MOE_CINT2",
      "LITERT_NVIDIA_TENSORRT_MOE_HIDDEN_ROTATION",
      "LITERT_NVIDIA_TENSORRT_MOE_INT8",
      // =0: lower top-level Kronecker rotation chains ahead of "moe" ops as
      // separate TensorRT ops instead of the CUDA Kronecker rotation plugin.
      "LITERT_NVIDIA_TENSORRT_MOE_INPUT_ROTATION",
      // =0: disable summarizing QSA bool masks via LiteRtNvidiaQsaMaskRows
      // into per-row [lo, hi) intervals for indexer and sparse attention.
      "LITERT_NVIDIA_QSA_MASK_INTERVALS",
      // =0: lower multi-stream residual inject and grouped RMS norm subgraphs
      // as separate TensorRT ops instead of LiteRtNvidiaHcInjectNorm.
      "LITERT_NVIDIA_TENSORRT_FUSE_HC_INJECT_NORM",
      // The most auxiliary streams of the engines of one kind (an integer in
      // [0, 8], auto or -1; the raw value is in the key), and =0 for the 2
      // every engine had before the table of defaults (aux_stream_policy.h).
      litert::nvidia::kAuxStreamsPrefillVariable,
      litert::nvidia::kAuxStreamsDecodeVariable,
      litert::nvidia::kAuxStreamsVerifyVariable,
      litert::nvidia::kAuxStreamsDrafterVariable,
      litert::nvidia::kAdaptiveAuxStreamsVariable,
      // =0: keep BF16 MoE router chain instead of FP32.
      "LITERT_NVIDIA_TENSORRT_FP32_ROUTER",
      // =0: keep unfused decode attention for blocks with relative-position
      // bias and/or softmax sink logits.
      "LITERT_NVIDIA_TENSORRT_FUSE_SINK_REL_POS_DECODE_ATTENTION",
      // =0: keep unfused prefill attention for depth-128 blocks with
      // relative-position bias and/or softmax sink logits.
      "LITERT_NVIDIA_TENSORRT_FUSE_SINK_REL_POS_PREFILL_ATTENTION",
      // =0: materialize large low-rank fan-out BATCH_MATMULs upfront instead
      // of computing single-slice consumers lazily.
      "LITERT_NVIDIA_TENSORRT_LAZY_SLICE_FANOUT_BMM",
      // fp16 (default), bf16, or fp32: the type of the diffusion FC products
      // under the diffusion partition policy (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE",
      // 0..8 (default 4): power-of-two pre/post shift around FP16 products
      // with FP32 activations under the diffusion policy
      // (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_SHIFT",
      // =0 (default on): keep runtime FLOAT32 BATCH_MATMUL (QK^T, PV) in FP32
      // instead of FP16 with the N6b shift on the second operand under
      // diffusion + FP32 activations (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION",
      // =1 (default off): emulate per-row dynamic int8 hybrid input
      // quantization on integer-weight FCs under diffusion + FP32 activations
      // (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS",
      // =0 (default on): keep constant per-channel INT8 FC weights as runtime
      // Constant(INT8) -> Dequantize instead of folding to FLOAT32 on the host
      // under diffusion + FP32 activations (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS",
      // =0 (default on; =narrow fuses narrow private-input products only): keep
      // static FP8 activation QUANTIZE -> DEQUANTIZE unfused instead of fusing
      // into TensorRT Q/DQ FP8 matmul topology under diffusion + FP32/BF16
      // activations (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ",
      // =0 (default on): keep FLOAT32 CONV_2D ops in FP32 instead of lowering
      // constant FP32 filters/biases in FP16 under diffusion + FP32/BF16
      // activations (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV",
      // =0 (default on): disable FP16 islands between FP16 convolutions under
      // diffusion + FP32 activations (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS",
      // Default on (schema v14) for FP16-CONV_2D subgraphs with no axis-0
      // rank-4 float SLICE/CONCATENATION of batch > 1; =1 forces on for any
      // CONV_2D subgraph, =0 forces off (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS",
      // =1 or =2: static FP8 activation QUANTIZE -> DEQUANTIZE chains that
      // feed several direct FP8 products are fused into each of them, with
      // one TensorRT quantize for the chain (1) or one per product (2)
      // (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED",
      // =0 (default 1; =2 private quantize per product): disable per-row
      // dynamic E4M3FN activation quantization on direct FP8 constant FCs
      // without a static Q/DQ chain (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS",
      // =0 (default on, schema v13): keep runtime-weight rank-2 FLOAT32
      // FULLY_CONNECTED (no bias, no fused activation) in FP32 instead of FP16
      // with GEMM_SHIFT on the weight operand under diffusion + FP32
      // activations + FP16_ATTENTION (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_RUNTIME_FC",
      // native (default/unset, schema v13), core (rollback), or native32: lower
      // matched 4-D GroupNorm cores on the [N, C, H, W] tensor via TensorRT
      // INormalizationLayer under FP16 islands (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM",
      // =0 (default on, schema v15): keep attention scores, mask add, and
      // softmax in FP32 instead of kHALF between score and value products
      // under diffusion + FP32 activations + FP16_ATTENTION
      // (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_HALF_SCORES",
      // int8 or fp8 (default off): dynamically quantize narrow private-input
      // constant-weight FULLY_CONNECTED ops (rows <= cols) under diffusion +
      // FP32 activations (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS",
      // =1 (default off): fold constant blockwise INT4 FC weights on the host
      // to FLOAT16 constants and take the FP16 product path under the
      // diffusion policy (diffusion_lowering.h).
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS",
      // =0: decline shared-KV odml.rope sites instead of fusing them into the
      // CUDA qkv_norm_rope plugin.
      "LITERT_NVIDIA_TENSORRT_FUSE_SHARED_KV_HEADS",
      // =0: keep per-channel INT8 SwiGLU unfused from grouped GEMVs.
      "LITERT_NVIDIA_TENSORRT_FUSE_INT8_SWIGLU",
      // =0: keep large prefill BOOL masks as 4D BOOL engine inputs instead of
      // compact INT32 [rows + 1, 2] interval bounds.
      "LITERT_NVIDIA_TENSORRT_BOUNDS_MASK",
      // =0: leave odml.fused_sdpa_cache_update over float ring caches to the
      // other forms instead of the CUDA attention plugin over caches kept in
      // place (float_fused_attention.h).
      "LITERT_NVIDIA_TENSORRT_FLOAT_FUSED_ATTENTION",
      // =0: keep a terminal float head above the weight cap on the CPU
      // instead of lowering it over row ranges of its weights
      // (float_head_chunks.h).
      "LITERT_NVIDIA_TENSORRT_FLOAT_HEAD_CHUNKS",
      // =0: do not tell LiteRT that the plugin compiles partitions shipped
      // with helper subgraphs (compiler_plugin_compile_v2): LiteRT then
      // clears the decompositions of the composites it hands over and keeps
      // on the CPU every op that refers to another subgraph.
      "LITERT_NVIDIA_TENSORRT_COMPILE_V2",
      // =0: inline odml.sdpa_transposed over a read-only cache extended by
      // rows of the graph's own instead of running it on the CUDA attention
      // plugin (cache_extension.h).
      "LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_ATTENTION",
      // =0: keep BROADCAST_TO and single-element SCATTER on the CPU even in
      // graphs with cache-extension attention (element_scatter.h).
      "LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_GRAPH_OPS",
      // Minimum multiply-adds of an island's BATCH_MATMUL / CONV_2D /
      // FULLY_CONNECTED ops to exempt a small island from partition filtering
      // (default 65536; 0 restores the rule that any dense op exempts its
      // island; partition_filter.h).
      "LITERT_NVIDIA_TENSORRT_MIN_DENSE_MULTIPLY_ADDS",
      // =0: keep broadcasting group weights in BATCH_MATMUL instead of
      // lowering [b.., G, R, K] x [1.., G, K, N] as one 3-D batched product
      // (grouped_batch_matmul.h).
      "LITERT_NVIDIA_TENSORRT_GROUPED_BATCH_MATMUL",
      // =0: keep INT8-cache attention off the CUDA attention plugin (inline
      // odml.sdpa_transposed over INT8 caches and keep plain INT8 blocks on
      // TensorRT; int8_cache_sdpa.h).
      "LITERT_NVIDIA_TENSORRT_INT8_CACHE_ATTENTION_PLUGIN",
  };
  for (const char* name : kSwitchEnvironmentVariables) {
    if (const char* value = std::getenv(name); value != nullptr) {
      configuration += name;
      configuration += '=';
      configuration += value;
      configuration += '\n';
    }
  }
  // The table of the per-engine auxiliary streams: nothing for its first
  // version, whose engines are those built before it.
  configuration += litert::nvidia::AuxStreamPolicyCacheKeyToken();

  int device = -1;
  cudaDeviceProp properties{};
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
    configuration += "gpu=";
    configuration += properties.name;
    configuration += ";sm=" + std::to_string(properties.major) +
                     std::to_string(properties.minor);
    configuration += ";sms=" + std::to_string(properties.multiProcessorCount);
    configuration +=
        ";memory=" + std::to_string(properties.totalGlobalMem) + "\n";
  } else {
    cudaGetLastError();
    configuration += "gpu=<unknown>\n";
  }
  int driver_version = 0;
  if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
    configuration += "cuda_driver=" + std::to_string(driver_version) + "\n";
  }

  const auto fingerprint = litert::nvidia::FingerprintTensorRtArtifact(
      configuration.data(), configuration.size());
  return base_version + " config=" + Hex64(fingerprint.low) +
         Hex64(fingerprint.high);
}

// The sorted, unique names of a name-list option (`what` names it in errors),
// empty when the options do not carry it.
template <typename Payload>
Expected<std::vector<std::string>> CacheInputNameList(
    const LiteRtCompilerContext* context, LiteRtOptions options,
    const char* identifier, const char* what) {
  std::vector<std::string> names;
  if (options == nullptr) {
    return names;
  }
  LiteRtOpaqueOptions opaque = nullptr;
  LITERT_RETURN_IF_ERROR(context->get_opaque_options(options, &opaque));
  if (opaque == nullptr) {
    return names;
  }
  void* data = nullptr;
  const LiteRtStatus find_status =
      context->find_opaque_options_data(opaque, identifier, &data);
  if (find_status == kLiteRtStatusErrorNotFound) {
    return names;
  }
  LITERT_RETURN_IF_ERROR(find_status);
  const auto* layout = static_cast<const Payload*>(data);
  if (layout == nullptr ||
      (layout->num_inputs != 0 && layout->input_names == nullptr)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 std::string("Invalid NVIDIA ") + what + " options");
  }
  for (uint32_t i = 0; i < layout->num_inputs; ++i) {
    if (layout->input_names[i] == nullptr ||
        layout->input_names[i][0] == '\0') {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   std::string(what) + " input names must not be empty");
    }
    names.emplace_back(layout->input_names[i]);
  }
  std::sort(names.begin(), names.end());
  if (std::adjacent_find(names.begin(), names.end()) != names.end()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 std::string(what) + " input names must be unique");
  }
  return names;
}

Expected<std::vector<std::string>> ReadOnlyValueCacheInputs(
    const LiteRtCompilerContext* context, LiteRtOptions options) {
  return CacheInputNameList<LiteRtNvidiaReadOnlyValueCacheOptions>(
      context, options, LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID,
      "read-only value cache");
}

Expected<std::vector<std::string>> SharedCacheInputs(
    const LiteRtCompilerContext* context, LiteRtOptions options) {
  return CacheInputNameList<LiteRtNvidiaSharedCacheInputs>(
      context, options, LITERT_NVIDIA_SHARED_CACHE_INPUTS_ID, "shared cache");
}

Expected<litert::nvidia::WindowedMoeStreamSourceMap>
WeightStreamSourcesFromOptions(const LiteRtCompilerContext* context,
                               LiteRtOptions options) {
  litert::nvidia::WindowedMoeStreamSourceMap map;
  if (options == nullptr) {
    return map;
  }
  LiteRtOpaqueOptions opaque = nullptr;
  LITERT_RETURN_IF_ERROR(context->get_opaque_options(options, &opaque));
  if (opaque == nullptr) {
    return map;
  }
  void* data = nullptr;
  const LiteRtStatus find_status = context->find_opaque_options_data(
      opaque, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &data);
  if (find_status == kLiteRtStatusErrorNotFound) {
    return map;
  }
  LITERT_RETURN_IF_ERROR(find_status);
  const auto* table = static_cast<const LiteRtWeightStreamSources*>(data);
  if (table == nullptr ||
      !LITERT_ABI_IS_COMPATIBLE(table, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                0) ||
      table->abi_header.struct_size < sizeof(LiteRtWeightStreamSources) ||
      (table->num_sources != 0 &&
       (table->sources == nullptr ||
        table->source_struct_size < sizeof(LiteRtWeightStreamSource)))) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid LiteRtWeightStreamSources table");
  }
  return litert::nvidia::BuildWindowedMoeStreamSourceMap(table);
}

std::string TensorRtAotCacheDir() {
  const char* value = std::getenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR");
  return value == nullptr ? std::string() : std::string(value);
}

Expected<std::string> CanonicalAotCacheDir(const std::string& cache_dir) {
  if (cache_dir.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT AOT cache directory is empty");
  }
  LITERT_RETURN_IF_ERROR(litert::internal::MkDir(cache_dir));
  char resolved[PATH_MAX];
  if (realpath(cache_dir.c_str(), resolved) == nullptr) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to resolve TensorRT AOT cache directory " + cache_dir +
                     ": " + std::strerror(errno));
  }
  return std::string(resolved);
}

litert::nvidia::TensorRtAotFileIdentity AotFileIdentity(
    const NvidiaFileStat& stat_buffer) {
  return {static_cast<uint64_t>(stat_buffer.st_dev),
          static_cast<uint64_t>(stat_buffer.st_ino),
          static_cast<int64_t>(stat_buffer.st_mtim.tv_sec),
          static_cast<int64_t>(stat_buffer.st_mtim.tv_nsec),
          static_cast<int64_t>(stat_buffer.st_ctim.tv_sec),
          static_cast<int64_t>(stat_buffer.st_ctim.tv_nsec)};
}

Expected<litert::nvidia::TensorRtAotFileIdentity> SealAndDescribeAotArtifactFd(
    int fd, const std::string& path, size_t expected_size) {
  NvidiaFileStat stat_buffer{};
  if (fstat(fd, &stat_buffer) != 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to describe TensorRT AOT artifact " + path + ": " +
                     std::strerror(errno));
  }
  if (!S_ISREG(stat_buffer.st_mode) || stat_buffer.st_size < 0 ||
      static_cast<uint64_t>(stat_buffer.st_size) != expected_size) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT AOT artifact size or file type changed before "
                 "sealing: " +
                     path);
  }
  if ((stat_buffer.st_mode & (S_IWUSR | S_IWGRP | S_IWOTH)) != 0 &&
      fchmod(fd, S_IRUSR) != 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to seal TensorRT AOT artifact " + path + ": " +
                     std::strerror(errno));
  }
  // Capture identity from the same descriptor whose bytes were written or
  // compared. If the pathname is concurrently replaced, dispatch observes a
  // different inode and falls back to content validation.
  if (fstat(fd, &stat_buffer) != 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to describe sealed TensorRT AOT artifact " + path +
                     ": " + std::strerror(errno));
  }
  return AotFileIdentity(stat_buffer);
}

Expected<std::optional<litert::nvidia::TensorRtAotFileIdentity>>
ExistingArtifactIdentity(const std::string& path, const uint8_t* data,
                         size_t size, bool* exists) {
  *exists = false;
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    if (errno == ENOENT) {
      return std::optional<litert::nvidia::TensorRtAotFileIdentity>();
    }
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to open TensorRT AOT artifact " + path + ": " +
                     std::strerror(errno));
  }
  *exists = true;
  NvidiaFileStat stat_buffer{};
  if (fstat(fd, &stat_buffer) != 0) {
    const int saved_errno = errno;
    close(fd);
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to inspect TensorRT AOT artifact " + path + ": " +
                     std::strerror(saved_errno));
  }
  if (!S_ISREG(stat_buffer.st_mode)) {
    close(fd);
    return Error(kLiteRtStatusErrorFileIO,
                 "TensorRT AOT artifact is not a regular file: " + path);
  }
  if (stat_buffer.st_size < 0 || static_cast<uint64_t>(stat_buffer.st_size) !=
                                     static_cast<uint64_t>(size)) {
    close(fd);
    return std::optional<litert::nvidia::TensorRtAotFileIdentity>();
  }
  std::vector<uint8_t> buffer(
      std::min(size, litert::nvidia::kTensorRtAotFingerprintChunkBytes));
  size_t offset = 0;
  while (offset < size) {
    const size_t requested = std::min(buffer.size(), size - offset);
    size_t received = 0;
    while (received < requested) {
      const ssize_t result =
          pread(fd, buffer.data() + received, requested - received,
                static_cast<int64_t>(offset + received));
      if (result < 0 && errno == EINTR) {
        continue;
      }
      if (result <= 0) {
        const int saved_errno = errno;
        close(fd);
        return Error(
            kLiteRtStatusErrorFileIO,
            "Failed to compare TensorRT AOT artifact " + path + ": " +
                (result == 0 ? std::string("unexpected EOF")
                             : std::string(std::strerror(saved_errno))));
      }
      received += static_cast<size_t>(result);
    }
    if (std::memcmp(buffer.data(), data + offset, received) != 0) {
      close(fd);
      return std::optional<litert::nvidia::TensorRtAotFileIdentity>();
    }
    posix_fadvise(fd, static_cast<int64_t>(offset),
                  static_cast<int64_t>(received), POSIX_FADV_DONTNEED);
    offset += received;
  }
  auto identity = SealAndDescribeAotArtifactFd(fd, path, size);
  if (!identity) {
    close(fd);
    return identity.Error();
  }
  if (close(fd) != 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to close TensorRT AOT artifact " + path + ": " +
                     std::strerror(errno));
  }
  return std::optional<litert::nvidia::TensorRtAotFileIdentity>(*identity);
}

Expected<void> WriteAll(int fd, const uint8_t* data, size_t size,
                        const std::string& path) {
  size_t written = 0;
  while (written < size) {
    const size_t chunk = std::min<size_t>(size - written, size_t{1} << 30);
#ifdef _WIN32
    const ssize_t result =
        _write(fd, data + written, static_cast<unsigned>(chunk));
#else
    const ssize_t result = write(fd, data + written, chunk);
#endif
    if (result < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Error(kLiteRtStatusErrorFileIO,
                   "Failed to write TensorRT AOT artifact " + path + ": " +
                       std::strerror(errno));
    }
    if (result == 0) {
      return Error(
          kLiteRtStatusErrorFileIO,
          "Short write while persisting TensorRT AOT artifact " + path);
    }
    written += static_cast<size_t>(result);
  }
  return {};
}

Expected<litert::nvidia::TensorRtAotFileIdentity> PersistArtifactFile(
    const std::string& path, const uint8_t* data, size_t size) {
  bool exists = false;
  LITERT_ASSIGN_OR_RETURN(auto matches,
                          ExistingArtifactIdentity(path, data, size, &exists));
  if (matches.has_value()) {
    return *matches;
  }
  if (exists) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Content-addressed TensorRT AOT artifact differs: " + path);
  }

  static std::atomic<uint64_t> sequence{0};
  const std::string temporary_path =
      path + ".tmp." + std::to_string(getpid()) + "." +
      std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
  const int fd = open(temporary_path.c_str(),
                      O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to create TensorRT AOT artifact " + temporary_path +
                     ": " + std::strerror(errno));
  }
  auto write_status = WriteAll(fd, data, size, temporary_path);
  if (!write_status) {
    close(fd);
    unlink(temporary_path.c_str());
    return write_status.Error();
  }
  if (fchmod(fd, S_IRUSR) != 0) {
    const int saved_errno = errno;
    close(fd);
    unlink(temporary_path.c_str());
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to seal TensorRT AOT artifact " + temporary_path +
                     ": " + std::strerror(saved_errno));
  }
  if (fsync(fd) != 0) {
    const int saved_errno = errno;
    close(fd);
    unlink(temporary_path.c_str());
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to sync TensorRT AOT artifact " + temporary_path +
                     ": " + std::strerror(saved_errno));
  }
  // Hard-linking publishes the immutable content-addressed artifact without
  // overwriting a file concurrently published by another compiler process.
  if (link(temporary_path.c_str(), path.c_str()) != 0) {
    const int link_errno = errno;
    close(fd);
    unlink(temporary_path.c_str());
    if (link_errno != EEXIST) {
      return Error(kLiteRtStatusErrorFileIO,
                   "Failed to publish TensorRT AOT artifact " + path + ": " +
                       std::strerror(link_errno));
    }
    bool concurrent_exists = false;
    LITERT_ASSIGN_OR_RETURN(
        auto concurrent_matches,
        ExistingArtifactIdentity(path, data, size, &concurrent_exists));
    if (!concurrent_exists || !concurrent_matches.has_value()) {
      return Error(kLiteRtStatusErrorFileIO,
                   "Concurrent TensorRT AOT artifact differs: " + path);
    }
    return *concurrent_matches;
  }
  if (unlink(temporary_path.c_str()) != 0) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA TensorRT-RTX could not remove AOT temporary link %s: "
               "%s",
               temporary_path.c_str(), std::strerror(errno));
  }
  auto identity = SealAndDescribeAotArtifactFd(fd, path, size);
  if (!identity) {
    close(fd);
    return identity.Error();
  }
  if (close(fd) != 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to close TensorRT AOT artifact " + path + ": " +
                     std::strerror(errno));
  }
  return *identity;
}

// The AOT artifact's path for a bytecode, by its size and fingerprint.
std::string AotArtifactPath(const std::string& canonical_dir,
                            const std::vector<uint8_t>& bytecode) {
  const auto fingerprint = litert::nvidia::FingerprintTensorRtAotArtifact(
      bytecode.data(), bytecode.size());
  const std::string filename =
      "tensorrt_aot_v" +
      std::to_string(litert::nvidia::kTensorRtAotLocatorVersion) + "_" +
      std::to_string(bytecode.size()) + "_" + Hex64(fingerprint.low) +
      Hex64(fingerprint.high) + ".bin";
  return litert::internal::Join({canonical_dir, filename});
}

Expected<std::pair<size_t, size_t>> PersistAotArtifact(
    const std::string& canonical_dir, std::vector<uint8_t>& bytecode,
    size_t ordinal, size_t artifact_count) {
  if (bytecode.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Cannot persist empty TensorRT AOT artifact");
  }
  const auto fingerprint = litert::nvidia::FingerprintTensorRtAotArtifact(
      bytecode.data(), bytecode.size());
  const std::string path = AotArtifactPath(canonical_dir, bytecode);
  LITERT_ASSIGN_OR_RETURN(
      auto file_identity,
      PersistArtifactFile(path, bytecode.data(), bytecode.size()));
  const size_t artifact_bytes = bytecode.size();
  LITERT_ASSIGN_OR_RETURN(auto locator,
                          litert::nvidia::PackTensorRtAotLocator(
                              {path, static_cast<uint64_t>(artifact_bytes),
                               fingerprint, file_identity}));
  const size_t locator_bytes = locator.size();
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX persisted AOT artifact %zu/%zu: "
             "artifact_bytes=%zu locator_bytes=%zu path=%s",
             ordinal + 1, artifact_count, artifact_bytes, locator_bytes,
             path.c_str());
  bytecode = std::move(locator);
  return std::pair<size_t, size_t>{artifact_bytes, locator_bytes};
}

Expected<void> PersistAotArtifacts(
    const std::string& cache_dir,
    std::vector<std::vector<uint8_t>>& bytecodes) {
  LITERT_ASSIGN_OR_RETURN(const std::string canonical_dir,
                          CanonicalAotCacheDir(cache_dir));
  size_t total_artifact_bytes = 0;
  size_t total_locator_bytes = 0;
  for (size_t i = 0; i < bytecodes.size(); ++i) {
    LITERT_ASSIGN_OR_RETURN(
        auto persisted,
        PersistAotArtifact(canonical_dir, bytecodes[i], i, bytecodes.size()));
    total_artifact_bytes += persisted.first;
    total_locator_bytes += persisted.second;
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX AOT artifacts ready: modules=%zu "
             "artifact_bytes=%zu locator_bytes=%zu",
             bytecodes.size(), total_artifact_bytes, total_locator_bytes);
  return {};
}

template <typename T>
void AppendCacheKeyScalar(std::string& key, T value) {
  const auto* bytes = reinterpret_cast<const char*>(&value);
  key.append(bytes, sizeof(T));
}

void AppendCacheKeyString(std::string& key, absl::string_view value) {
  AppendCacheKeyScalar<uint64_t>(key, value.size());
  key.append(value.data(), value.size());
}

Expected<void> AppendTensorStructure(std::string& key,
                                     const litert::compiler::Tensor& tensor) {
  AppendCacheKeyScalar<uint32_t>(key, tensor.TensorIndex());
  AppendCacheKeyString(key, tensor.Name());
  AppendCacheKeyScalar<int32_t>(key, tensor.TypeId());
  auto ranked_type = tensor.RankedTensorType();
  AppendCacheKeyScalar<uint8_t>(key, ranked_type.HasValue() ? 1 : 0);
  if (ranked_type.HasValue()) {
    AppendCacheKeyScalar<int32_t>(
        key, static_cast<int32_t>(ranked_type->ElementType()));
    const auto& layout = ranked_type->Layout();
    AppendCacheKeyScalar<uint32_t>(key, layout.Rank());
    for (int32_t dimension : layout.Dimensions()) {
      AppendCacheKeyScalar<int32_t>(key, dimension);
    }
    AppendCacheKeyScalar<uint8_t>(key, layout.HasStrides() ? 1 : 0);
    for (uint32_t stride : layout.Strides()) {
      AppendCacheKeyScalar<uint32_t>(key, stride);
    }
  } else {
    auto unranked_type = tensor.UnrankedTensorType();
    AppendCacheKeyScalar<int32_t>(
        key, unranked_type.HasValue()
                 ? static_cast<int32_t>(unranked_type->element_type)
                 : static_cast<int32_t>(kLiteRtElementTypeNone));
  }
  AppendCacheKeyScalar<uint8_t>(key, tensor.HasWeights() ? 1 : 0);
  const auto quantization_type = tensor.QTypeId();
  AppendCacheKeyScalar<int32_t>(key, quantization_type);
  switch (quantization_type) {
    case kLiteRtQuantizationNone:
      break;
    case kLiteRtQuantizationPerTensor: {
      const auto quantization = tensor.PerTensorQuantization();
      AppendCacheKeyScalar<float>(key, quantization.scale);
      AppendCacheKeyScalar<int64_t>(key, quantization.zero_point);
      break;
    }
    case kLiteRtQuantizationPerChannel: {
      const auto quantization = tensor.PerChannelQuantization();
      if (quantization.num_channels >
              std::numeric_limits<size_t>::max() / sizeof(int64_t) ||
          (quantization.num_channels != 0 &&
           (quantization.scales == nullptr ||
            quantization.zero_points == nullptr))) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid per-channel quantization in AOT cache key");
      }
      AppendCacheKeyScalar<int32_t>(key, quantization.quantized_dimension);
      AppendCacheKeyScalar<uint64_t>(key, quantization.num_channels);
      if (quantization.num_channels != 0) {
        key.append(reinterpret_cast<const char*>(quantization.scales),
                   quantization.num_channels * sizeof(float));
        key.append(reinterpret_cast<const char*>(quantization.zero_points),
                   quantization.num_channels * sizeof(int64_t));
      }
      break;
    }
    case kLiteRtQuantizationBlockWise: {
      // Symmetric blockwise weights (Gemma 4 26B-A4B) have no zero points.
      const auto quantization = tensor.BlockWiseQuantization();
      if (quantization.scales == nullptr) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid block-wise quantization in AOT cache key");
      }
      AppendCacheKeyScalar<int32_t>(key, quantization.block_size);
      AppendCacheKeyScalar<uint32_t>(
          key, litert::compiler::Tensor(tensor.ctx(), quantization.scales)
                   .TensorIndex());
      AppendCacheKeyScalar<uint8_t>(
          key, quantization.zero_points != nullptr ? 1 : 0);
      if (quantization.zero_points != nullptr) {
        AppendCacheKeyScalar<uint32_t>(
            key,
            litert::compiler::Tensor(tensor.ctx(), quantization.zero_points)
                .TensorIndex());
      }
      break;
    }
    default:
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown quantization type in AOT cache key");
  }
  return {};
}

// The structure of the first `num_entries` subgraphs of `model`, the
// partitions the plugin compiles. The subgraphs behind them are helpers that
// LiteRT ships with the partitions (the decompositions of composites, the
// bodies of region ops): no engine is built from one, and what an engine
// depends on of a helper follows from the plugin having taken the op that
// refers to it.
Expected<void> AppendPartitionStructure(std::string& key,
                                        const litert::compiler::Model& model,
                                        size_t num_entries) {
  AppendCacheKeyScalar<uint64_t>(key, num_entries);
  for (size_t subgraph_index = 0; subgraph_index < num_entries;
       ++subgraph_index) {
    LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(subgraph_index));
    std::map<uint32_t, litert::compiler::Tensor> tensors;
    auto remember_tensor = [&](const litert::compiler::Tensor& tensor) {
      tensors.emplace(tensor.TensorIndex(), tensor);
    };

    const auto inputs = subgraph.Inputs();
    AppendCacheKeyScalar<uint64_t>(key, inputs.size());
    for (const auto& tensor : inputs) {
      AppendCacheKeyScalar<uint32_t>(key, tensor.TensorIndex());
      remember_tensor(tensor);
    }
    const auto outputs = subgraph.Outputs();
    AppendCacheKeyScalar<uint64_t>(key, outputs.size());
    for (const auto& tensor : outputs) {
      AppendCacheKeyScalar<uint32_t>(key, tensor.TensorIndex());
      remember_tensor(tensor);
    }

    const auto ops = subgraph.Ops();
    AppendCacheKeyScalar<uint64_t>(key, ops.size());
    for (const auto& op : ops) {
      AppendCacheKeyScalar<int32_t>(key, op.Code());
      const auto op_inputs = op.Inputs();
      AppendCacheKeyScalar<uint64_t>(key, op_inputs.size());
      for (const auto& tensor : op_inputs) {
        AppendCacheKeyScalar<uint32_t>(key, tensor.TensorIndex());
        remember_tensor(tensor);
      }
      const auto op_outputs = op.Outputs();
      AppendCacheKeyScalar<uint64_t>(key, op_outputs.size());
      for (const auto& tensor : op_outputs) {
        AppendCacheKeyScalar<uint32_t>(key, tensor.TensorIndex());
        remember_tensor(tensor);
      }
      if (op.Code() == kLiteRtOpCodeTflCustom) {
        LITERT_ASSIGN_OR_RETURN(auto custom_code, op.CustomCode());
        LITERT_ASSIGN_OR_RETURN(auto custom_options, op.CustomOptions());
        AppendCacheKeyString(key, custom_code);
        AppendCacheKeyScalar<uint64_t>(key, custom_options.size());
        if (!custom_options.empty()) {
          key.append(reinterpret_cast<const char*>(custom_options.data()),
                     custom_options.size());
        }
      }
    }

    AppendCacheKeyScalar<uint64_t>(key, tensors.size());
    for (const auto& [tensor_index, tensor] : tensors) {
      LITERT_RETURN_IF_ERROR(AppendTensorStructure(key, tensor));
    }
  }
  return {};
}

// The model file the direct AOT lookup is keyed on and the weight store maps
// (LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH, else G4MODEL); none under the
// diffusion partition policy (diffusion_lowering.h).
std::string TensorRtAotModelPath() {
  return litert::nvidia::AotSourceModelPath();
}

// What the process gives a compilation's weight store (weight_store_policy.h).
litert::nvidia::WeightStoreRequirements WeightStoreRequirementsMet() {
  litert::nvidia::WeightStoreRequirements met;
  met.aot_cache_dir = !TensorRtAotCacheDir().empty();
  met.model_path = !TensorRtAotModelPath().empty();
  met.store_enabled = EnvEnabled("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE",
                                 /*default_value=*/true);
  met.weight_holders = litert::nvidia::TensorRtWeightHoldersSupported();
  met.shared_weights = litert::nvidia::TensorRtSharedWeightsEnabled();
  return met;
}

Expected<std::optional<litert::nvidia::TensorRtArtifactFingerprint>>
BuildAotCacheKey(const std::string& sdk_version,
                 const litert::compiler::Model& model, size_t num_entries) {
  const std::string source_path = TensorRtAotModelPath();
  if (source_path.empty()) {
    return std::optional<litert::nvidia::TensorRtArtifactFingerprint>();
  }
  char resolved[PATH_MAX];
  if (realpath(source_path.c_str(), resolved) == nullptr) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to resolve TensorRT AOT source model " + source_path +
                     ": " + std::strerror(errno));
  }
  NvidiaFileStat stat_buffer{};
  if (NvidiaStat(resolved, &stat_buffer) != 0 ||
      !S_ISREG(stat_buffer.st_mode) || stat_buffer.st_size < 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "TensorRT AOT source model is not a readable regular file: " +
                     std::string(resolved));
  }

  std::string key;
  key.reserve(1 << 20);
  AppendCacheKeyString(key, sdk_version);
  AppendCacheKeyString(key, resolved);
  AppendCacheKeyScalar<uint64_t>(key, stat_buffer.st_dev);
  AppendCacheKeyScalar<uint64_t>(key, stat_buffer.st_ino);
  AppendCacheKeyScalar<uint64_t>(key, stat_buffer.st_size);
  AppendCacheKeyScalar<int64_t>(key, stat_buffer.st_mtim.tv_sec);
  AppendCacheKeyScalar<int64_t>(key, stat_buffer.st_mtim.tv_nsec);
  AppendCacheKeyScalar<int64_t>(key, stat_buffer.st_ctim.tv_sec);
  AppendCacheKeyScalar<int64_t>(key, stat_buffer.st_ctim.tv_nsec);
  LITERT_RETURN_IF_ERROR(AppendPartitionStructure(key, model, num_entries));
  return std::optional<litert::nvidia::TensorRtArtifactFingerprint>(
      litert::nvidia::FingerprintTensorRtArtifact(key.data(), key.size()));
}

std::string AotManifestPath(
    const std::string& canonical_dir,
    litert::nvidia::TensorRtArtifactFingerprint cache_key) {
  return litert::internal::Join(
      {canonical_dir,
       "tensorrt_aot_index_v" +
           std::to_string(litert::nvidia::kTensorRtAotManifestVersion) + "_" +
           Hex64(cache_key.low) + Hex64(cache_key.high) + ".bin"});
}

Expected<std::optional<litert::nvidia::TensorRtAotManifest>> TryLoadAotManifest(
    const std::string& manifest_path,
    litert::nvidia::TensorRtArtifactFingerprint expected_cache_key) {
  if (!litert::internal::Exists(manifest_path)) {
    return std::optional<litert::nvidia::TensorRtAotManifest>();
  }
  auto manifest_bytes = litert::internal::LoadBinaryFile(manifest_path);
  if (!manifest_bytes) {
    return manifest_bytes.Error();
  }
  auto manifest = litert::nvidia::ParseTensorRtAotManifest(
      manifest_bytes->Data(), manifest_bytes->Size());
  if (!manifest) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA TensorRT-RTX ignored invalid AOT index %s: %s",
               manifest_path.c_str(), manifest.Error().Message().c_str());
    return std::optional<litert::nvidia::TensorRtAotManifest>();
  }
  if (!(manifest->cache_key == expected_cache_key)) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA TensorRT-RTX ignored AOT index with a mismatched key: "
               "%s",
               manifest_path.c_str());
    return std::optional<litert::nvidia::TensorRtAotManifest>();
  }
  for (const auto& locator_bytes : manifest->locators) {
    LITERT_ASSIGN_OR_RETURN(auto locator,
                            litert::nvidia::TryParseTensorRtAotLocator(
                                locator_bytes.data(), locator_bytes.size()));
    if (!locator.has_value()) {
      return std::optional<litert::nvidia::TensorRtAotManifest>();
    }
    NvidiaFileStat artifact_stat{};
    if (NvidiaStat(locator->path.c_str(), &artifact_stat) != 0 ||
        !S_ISREG(artifact_stat.st_mode) || artifact_stat.st_size < 0 ||
        static_cast<uint64_t>(artifact_stat.st_size) !=
            locator->artifact_size) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX AOT index references a missing or "
                 "size-mismatched artifact: %s",
                 locator->path.c_str());
      return std::optional<litert::nvidia::TensorRtAotManifest>();
    }
  }
  return std::optional<litert::nvidia::TensorRtAotManifest>(
      std::move(*manifest));
}

Expected<void> ReplaceSmallFileAtomically(const std::string& path,
                                          const uint8_t* data, size_t size) {
  static std::atomic<uint64_t> sequence{0};
  const std::string temporary_path =
      path + ".tmp." + std::to_string(getpid()) + "." +
      std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
  const int fd = open(temporary_path.c_str(),
                      O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to create TensorRT AOT index " + temporary_path +
                     ": " + std::strerror(errno));
  }
  auto write_status = WriteAll(fd, data, size, temporary_path);
  if (!write_status) {
    close(fd);
    unlink(temporary_path.c_str());
    return write_status.Error();
  }
  if (fsync(fd) != 0) {
    const int saved_errno = errno;
    close(fd);
    unlink(temporary_path.c_str());
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to sync TensorRT AOT index " + temporary_path + ": " +
                     std::strerror(saved_errno));
  }
  if (close(fd) != 0) {
    const int saved_errno = errno;
    unlink(temporary_path.c_str());
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to close TensorRT AOT index " + temporary_path + ": " +
                     std::strerror(saved_errno));
  }
  if (NvidiaRename(temporary_path.c_str(), path.c_str()) != 0) {
    const int saved_errno = errno;
    unlink(temporary_path.c_str());
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to publish TensorRT AOT index " + path + ": " +
                     std::strerror(saved_errno));
  }
  return {};
}

size_t EnvSizeTAllowZero(const char* name, size_t default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return default_value;
  }
  char* end = nullptr;
  const uint64_t parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0') {
    return default_value;
  }
  return static_cast<size_t>(parsed);
}

size_t MinPartitionOps(PartitionPolicy policy) {
  return EnvSizeT("LITERT_NVIDIA_TENSORRT_MIN_PARTITION_OPS", 8);
}

size_t MinPartitionOutputBytes(PartitionPolicy policy) {
  const size_t safe_default = 1ULL << 20;
  const size_t broad_default = 16ULL << 10;
  return EnvSizeT(
      "LITERT_NVIDIA_TENSORRT_MIN_PARTITION_OUTPUT_BYTES",
      policy == PartitionPolicy::kSafe ? safe_default : broad_default);
}

size_t MaxPartitions(PartitionPolicy policy) {
  const size_t default_value =
      policy == PartitionPolicy::kSafe ? 8 : std::numeric_limits<size_t>::max();
  return EnvSizeTAllowZero("LITERT_NVIDIA_TENSORRT_MAX_PARTITIONS",
                           default_value);
}

size_t MaxSelectedOpsPerSubgraph(PartitionPolicy policy) {
  return EnvSizeTAllowZero("LITERT_NVIDIA_TENSORRT_MAX_SELECTED_OPS",
                           /*default_value=*/0);
}

uint64_t MinDenseMultiplyAdds() {
  return static_cast<uint64_t>(EnvSizeTAllowZero(
      "LITERT_NVIDIA_TENSORRT_MIN_DENSE_MULTIPLY_ADDS",
      static_cast<size_t>(litert::nvidia::kDefaultMinDenseMultiplyAdds)));
}

size_t ElementByteSize(litert::ElementType type) {
  switch (type) {
    case litert::ElementType::Float32:
    case litert::ElementType::Int32:
      return 4;
    case litert::ElementType::Float16:
    case litert::ElementType::BFloat16:
      return 2;
    case litert::ElementType::Float8E4M3FN:
    case litert::ElementType::Int8:
    case litert::ElementType::Bool:
      return 1;
    case litert::ElementType::Int4:
      return 1;
    case litert::ElementType::Int64:
      return 8;
    default:
      return 0;
  }
}

size_t TensorByteSize(const litert::compiler::Tensor& tensor) {
  auto ranked_type = tensor.RankedTensorType();
  if (!ranked_type) {
    return 0;
  }
  auto num_elements = ranked_type->Layout().NumElements();
  if (!num_elements) {
    return 0;
  }
  if (ranked_type->ElementType() == litert::ElementType::Int4) {
    return (*num_elements + 1) / 2;
  }
  return *num_elements * ElementByteSize(ranked_type->ElementType());
}

size_t PartitionOutputBytes(const LiteRtCompilerContext* ctx,
                            const std::vector<LiteRtOp>& partition) {
  size_t bytes = 0;
  for (auto* raw_op : partition) {
    litert::compiler::Op op(ctx, raw_op);
    for (const auto& output : op.Outputs()) {
      bytes += TensorByteSize(output);
    }
  }
  return bytes;
}

bool ContainsMoeCustomOp(const LiteRtCompilerContext* ctx,
                         const std::vector<LiteRtOp>& partition) {
  for (auto* raw_op : partition) {
    const litert::compiler::Op op(ctx, raw_op);
    switch (op.Code()) {
      case kLiteRtOpCodeTflCustom: {
        if (litert::nvidia::IsWindowedMoeFamilyOp(op) ||
            litert::nvidia::lut_ops::Name(op)) {
          return true;
        }
        auto code = op.CustomCode();
        if (code.HasValue() && code.Value() == "moe") {
          return true;
        }
        break;
      }
      case kLiteRtOpCodeShloComposite:
        if (litert::nvidia::IsWindowedMoeFamilyOp(op) ||
            litert::nvidia::lut_ops::Name(op)) {
          return true;
        }
        break;
      default:
        break;
    }
  }
  return false;
}
bool ContainsReductionOp(const LiteRtCompilerContext* ctx,
                         const std::vector<LiteRtOp>& partition) {
  for (auto* raw_op : partition) {
    switch (litert::compiler::Op(ctx, raw_op).Code()) {
      case kLiteRtOpCodeTflSoftmax:
      case kLiteRtOpCodeTflSum:
      case kLiteRtOpCodeTflReduceMax:
        return true;
      default:
        break;
    }
  }
  return false;
}

// Whether the island writes a KV cache: an odml.cache_update or
// odml.fused_sdpa_cache_update composite or a dynamic update slice. Such an
// island is kept however small: on the CPU it
// would rewrite a whole cache that the engines keep on the device (Gemma 4
// 26B's prefill ends with the last layer's cache update, which the unlowered
// rope composite before it cuts off from the rest of the graph).
bool ContainsCacheUpdate(const LiteRtCompilerContext* ctx,
                         const std::vector<LiteRtOp>& partition) {
  for (auto* raw_op : partition) {
    const litert::compiler::Op op(ctx, raw_op);
    if (op.Code() == kLiteRtOpCodeTflDynamicUpdateSlice) {
      return true;
    }
    const char* name = nullptr;
    if (op.Code() == kLiteRtOpCodeShloComposite &&
        ctx->get_shlo_composite_op_name(raw_op, &name) == kLiteRtStatusOk &&
        name != nullptr &&
        (std::strcmp(name, "odml.cache_update") == 0 ||
         std::strcmp(name, "odml.fused_sdpa_cache_update") == 0)) {
      return true;
    }
  }
  return false;
}

bool ShouldKeepPartition(const LiteRtCompilerContext* ctx,
                         const std::vector<LiteRtOp>& partition,
                         PartitionPolicy policy, size_t output_bytes) {
  if (!EnvEnabled("LITERT_NVIDIA_TENSORRT_FILTER_SMALL_PARTITIONS",
                  /*default_value=*/true)) {
    return true;
  }
  const litert::nvidia::IslandDenseCost dense_cost =
      litert::nvidia::ComputeIslandDenseCost(ctx, partition);
  if (dense_cost.ExemptsIsland(MinDenseMultiplyAdds()) ||
      ContainsCacheUpdate(ctx, partition) ||
      ContainsMoeCustomOp(ctx, partition)) {
    return true;
  }
  if (ContainsReductionOp(ctx, partition) &&
      output_bytes >= MinPartitionOutputBytes(policy)) {
    return true;
  }
  const bool keep = partition.size() >= MinPartitionOps(policy) &&
                    output_bytes >= MinPartitionOutputBytes(policy);
  if (!keep && dense_cost.has_dense_op) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX partition filter: dropped an island of "
               "%zu ops whose dense ops cost %llu multiply-adds",
               partition.size(),
               static_cast<unsigned long long>(dense_cost.known_multiply_adds));
  }
  return keep;
}

// The islands of `selected_ops`: each run of selected ops that are consecutive
// in the subgraph's op order and share a partition index. This is how the
// LiteRT runtime groups the ops that the plugin selects (GroupPartitionsV2).
// The plugin reads the subgraph through the compiler context only, because the
// LiteRT runtime that loads it may come from another toolchain.
std::vector<std::vector<LiteRtOp>> GroupIslands(
    const std::vector<OpWithPartitionIndex>& selected_ops,
    const litert::compiler::Subgraph& graph) {
  absl::flat_hash_map<LiteRtOp, LiteRtParamIndex> partition_of;
  for (const auto& [op, partition] : selected_ops) {
    partition_of[op] = partition;
  }
  std::vector<std::vector<LiteRtOp>> islands;
  std::vector<LiteRtOp> island;
  // The partition of the island being collected. Empty while the walk is on
  // ops that are not selected.
  std::optional<LiteRtParamIndex> island_partition;
  for (const auto& op : graph.Ops()) {
    std::optional<LiteRtParamIndex> partition;
    if (const auto it = partition_of.find(op.Get()); it != partition_of.end()) {
      partition = it->second;
    }
    if (partition != island_partition) {
      if (!island.empty()) {
        islands.push_back(std::move(island));
        island.clear();
      }
      island_partition = partition;
    }
    if (partition) {
      island.push_back(op.Get());
    }
  }
  if (!island.empty()) {
    islands.push_back(std::move(island));
  }
  return islands;
}

std::vector<OpWithPartitionIndex> FilterSmallPartitions(
    const LiteRtCompilerContext* ctx,
    const std::vector<OpWithPartitionIndex>& selected_ops,
    LiteRtSubgraph subgraph, PartitionPolicy policy) {
  auto islands =
      GroupIslands(selected_ops, litert::compiler::Subgraph(ctx, subgraph));
  struct IslandInfo {
    size_t index;
    size_t ops;
    size_t output_bytes;
  };
  std::vector<IslandInfo> keep_candidates;
  std::unordered_set<LiteRtOp> kept_ops;
  size_t dropped_islands = 0;
  size_t dropped_ops = 0;
  for (size_t i = 0; i < islands.size(); ++i) {
    const auto& island = islands[i];
    const size_t output_bytes = PartitionOutputBytes(ctx, island);
    if (ShouldKeepPartition(ctx, island, policy, output_bytes)) {
      keep_candidates.push_back({i, island.size(), output_bytes});
    } else {
      ++dropped_islands;
      dropped_ops += island.size();
    }
  }

  const size_t max_partitions = MaxPartitions(policy);
  size_t capped_islands = 0;
  size_t capped_ops = 0;
  std::unordered_set<size_t> kept_island_indexes;
  if (max_partitions != 0 && keep_candidates.size() > max_partitions) {
    std::vector<IslandInfo> ranked = keep_candidates;
    std::sort(ranked.begin(), ranked.end(),
              [](const IslandInfo& lhs, const IslandInfo& rhs) {
                if (lhs.output_bytes != rhs.output_bytes) {
                  return lhs.output_bytes > rhs.output_bytes;
                }
                if (lhs.ops != rhs.ops) {
                  return lhs.ops > rhs.ops;
                }
                return lhs.index < rhs.index;
              });
    for (size_t i = 0; i < max_partitions; ++i) {
      kept_island_indexes.insert(ranked[i].index);
    }
    for (size_t i = max_partitions; i < ranked.size(); ++i) {
      ++capped_islands;
      capped_ops += ranked[i].ops;
    }
  } else {
    for (const auto& candidate : keep_candidates) {
      kept_island_indexes.insert(candidate.index);
    }
  }

  for (const auto& index : kept_island_indexes) {
    const auto& island = islands[index];
    kept_ops.insert(island.begin(), island.end());
  }

  std::vector<OpWithPartitionIndex> filtered;
  filtered.reserve(kept_ops.size());
  for (const auto& selected_op : selected_ops) {
    if (kept_ops.find(selected_op.first) != kept_ops.end()) {
      filtered.push_back(selected_op);
    }
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX partition filter: candidate_islands=%zu "
             "candidate_ops=%zu kept_islands=%zu kept_ops=%zu "
             "dropped_islands=%zu dropped_ops=%zu capped_islands=%zu "
             "capped_ops=%zu min_ops=%zu min_output_bytes=%zu "
             "max_partitions=%zu",
             islands.size(), selected_ops.size(), kept_island_indexes.size(),
             filtered.size(), dropped_islands, dropped_ops, capped_islands,
             capped_ops, MinPartitionOps(policy),
             MinPartitionOutputBytes(policy), max_partitions);
  return filtered;
}

// Takes out of `candidate_ops` the composites of the linear-attention states
// with several readers whose readers the selection does not hold in one
// island (state_readers.h, SplitSharedStates), and returns the selection that
// FilterSmallPartitions then makes of the candidates. An engine is compiled
// from its island alone: one with a part of a state's readers would take the
// state for its own and update it in place, under the readers left on the CPU
// or in another engine. LiteRT inlines the composites that leave, and the
// state then stays on the CPU. Repeated until no state is split: an island
// that loses a composite may fall under the filter and split another. Like
// the filter, this relies on the islands being the engines, which LiteRT's
// default grouping makes them (GroupIslands).
std::vector<OpWithPartitionIndex> KeepSharedStatesTogether(
    const LiteRtCompilerContext* ctx, const litert::compiler::Subgraph& graph,
    LiteRtSubgraph subgraph, PartitionPolicy policy,
    std::vector<OpWithPartitionIndex>& candidate_ops) {
  for (;;) {
    auto selected = FilterSmallPartitions(ctx, candidate_ops, subgraph, policy);
    std::unordered_map<LiteRtOp, size_t> island_of;
    const auto islands = GroupIslands(selected, graph);
    for (size_t i = 0; i < islands.size(); ++i) {
      for (const LiteRtOp op : islands[i]) {
        island_of[op] = i;
      }
    }
    const auto split = litert::nvidia::SplitSharedStates(graph, island_of);
    const auto split_shared_kv =
        litert::nvidia::SplitSharedKvHeadRopes(graph, island_of);
    if (split.empty() && split_shared_kv.empty()) {
      return selected;
    }
    std::unordered_set<LiteRtOp> leaving;
    for (const auto& state : split) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX: the %zu composites over the state at "
                 "tensor %u stay on the CPU: the state has several readers, "
                 "which are not all in one engine",
                 state.composites.size(),
                 litert::compiler::Tensor(ctx, state.state).TensorIndex());
      leaving.insert(state.composites.begin(), state.composites.end());
    }
    if (!split_shared_kv.empty()) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA TensorRT-RTX: dropping %zu shared-KV odml.rope ops "
                 "whose site is split or has an early value reader",
                 split_shared_kv.size());
      leaving.insert(split_shared_kv.begin(), split_shared_kv.end());
    }
    candidate_ops.erase(
        std::remove_if(candidate_ops.begin(), candidate_ops.end(),
                       [&](const OpWithPartitionIndex& op) {
                         return leaving.count(op.first) != 0;
                       }),
        candidate_ops.end());
  }
}

// Takes out of `candidate_ops` the six centered INT2 products of any matched
// plain-op factorized MLP whose members the selection does not hold in one
// island (product_groups.h, SplitGroups), leaving the other ops eligible. An
// engine compiles one island alone, so a split MLP would fail to match
// `FindQuantRegions` and leave its plain INT2 products without a lowering.
// Repeated until no factorized MLP is split: dropping products splits islands
// and may cause `KeepSharedStatesTogether` / `FilterSmallPartitions` to split
// another group.
std::vector<OpWithPartitionIndex> KeepFactorizedMlpGroupsTogether(
    const LiteRtCompilerContext* ctx, const litert::compiler::Subgraph& graph,
    LiteRtSubgraph subgraph, PartitionPolicy policy,
    std::vector<OpWithPartitionIndex>& candidate_ops,
    std::vector<OpWithPartitionIndex> selected) {
  const auto raw_groups =
      litert::nvidia::CollectFactorizedMlpProductGroups(graph);
  if (raw_groups.empty()) {
    return selected;
  }
  const auto ops = graph.Ops();
  std::unordered_map<LiteRtOp, int> op_index;
  op_index.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    op_index[ops[i].Get()] = static_cast<int>(i);
  }
  std::vector<litert::nvidia::ProductGroup> groups;
  groups.reserve(raw_groups.size());
  for (const auto& raw : raw_groups) {
    litert::nvidia::ProductGroup group;
    group.members.reserve(raw.members.size());
    for (const LiteRtOp op : raw.members) {
      const auto it = op_index.find(op);
      group.members.push_back(it != op_index.end() ? it->second : -1);
    }
    group.products.reserve(raw.products.size());
    for (const LiteRtOp op : raw.products) {
      const auto it = op_index.find(op);
      group.products.push_back(it != op_index.end() ? it->second : -1);
    }
    groups.push_back(std::move(group));
  }
  for (;;) {
    std::vector<int> island_of(ops.size(), -1);
    const auto islands = GroupIslands(selected, graph);
    for (size_t i = 0; i < islands.size(); ++i) {
      for (const LiteRtOp op : islands[i]) {
        const auto it = op_index.find(op);
        if (it != op_index.end()) {
          island_of[it->second] = static_cast<int>(i);
        }
      }
    }
    const std::vector<size_t> split =
        litert::nvidia::SplitGroups(groups, island_of);
    if (split.empty()) {
      return selected;
    }
    std::unordered_set<LiteRtOp> leaving;
    for (const size_t group_idx : split) {
      const auto& raw = raw_groups[group_idx];
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX: the %zu centered INT2 products of a "
                 "factorized MLP stay on the CPU: its %zu ops are not all in "
                 "one engine",
                 raw.products.size(), raw.members.size());
      leaving.insert(raw.products.begin(), raw.products.end());
    }
    const size_t before = candidate_ops.size();
    candidate_ops.erase(
        std::remove_if(candidate_ops.begin(), candidate_ops.end(),
                       [&](const OpWithPartitionIndex& op) {
                         return leaving.count(op.first) != 0;
                       }),
        candidate_ops.end());
    if (candidate_ops.size() == before) {
      return selected;
    }
    selected =
        KeepSharedStatesTogether(ctx, graph, subgraph, policy, candidate_ops);
  }
}

// An op of a kind the compile log counts per signature (tracked_ops_log.h)
// and why the partition function's scan left it out, null if it did not.
struct TrackedOpFate {
  LiteRtOp op = nullptr;
  const char* kind = nullptr;
  const char* reject_reason = nullptr;
};

// Logs, for each tracked kind with an op in the signature `graph`, how many
// of its ops are in the final selection `selected_ops` and why the others
// are not, and the islands of that selection. `pass` counts the partition
// calls on the signature.
void LogTrackedOps(const litert::compiler::Subgraph& graph, int pass,
                   const std::vector<TrackedOpFate>& tracked_ops,
                   const std::vector<OpWithPartitionIndex>& selected_ops) {
  if (tracked_ops.empty()) {
    return;
  }
  std::unordered_set<LiteRtOp> selected;
  for (const auto& selected_op : selected_ops) {
    selected.insert(selected_op.first);
  }
  std::vector<litert::nvidia::TrackedOpTally> tallies;
  for (const auto& tracked : tracked_ops) {
    // An op the scan kept and the selection lacks was in an island that the
    // filter dropped.
    const char* reason = tracked.reject_reason;
    if (reason == nullptr && selected.count(tracked.op) == 0) {
      reason = litert::nvidia::kTrackedOpSmallIsland;
    }
    litert::nvidia::CountTrackedOp(tallies, tracked.kind, reason);
  }
  const size_t partitions = GroupIslands(selected_ops, graph).size();
  for (const auto& line : litert::nvidia::TrackedOpsLogLines(
           std::string(graph.Name()), pass, partitions, tallies)) {
    LITERT_LOG(LITERT_INFO, "%s", line.c_str());
  }
}

// Qwen 4's PLE n-gram hash (BITWISE_XOR of token products, FLOOR_MOD by the
// table sizes, offsets, and the table GATHERs) runs on LiteRT's CPU, or with
// LITERT_NVIDIA_TENSORRT_ENGINE_NGRAM_HASH in the engine (IsHashOp) but for
// the lookups of tables too large for it (IsGatherSupported). The integer ops
// feeding a lookup on the CPU would put GPU
// islands between CPU ops and split the layers around every PLE layer into
// engines of their own (GPU -> CPU -> GPU): an integer op all of whose
// results go only to ops on the CPU stays on the CPU, repeated up the chain.
// Only in subgraphs with a BITWISE_XOR (no other model has one).
std::vector<OpWithPartitionIndex> KeepIntegerChainsOnCpu(
    const litert::compiler::Subgraph& graph,
    const std::vector<OpWithPartitionIndex>& candidate_ops) {
  const auto ops = graph.Ops();
  const bool has_hash = std::any_of(ops.begin(), ops.end(), [](const auto& op) {
    return op.Code() == kLiteRtOpCodeTflBitwiseXor;
  });
  if (!has_hash) return candidate_ops;
  std::unordered_set<LiteRtOp> selected;
  for (const auto& op : candidate_ops) selected.insert(op.first);
  const auto integer = [](const litert::compiler::Tensor& tensor) {
    switch (tensor.ElementType()) {
      case litert::ElementType::Int32:
      case litert::ElementType::Int64:
      case litert::ElementType::Bool:
        return true;
      default:
        return false;
    }
  };
  size_t moved = 0;
  for (bool changed = true; changed;) {
    changed = false;
    for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
      const auto& op = *it;
      if (selected.find(op.Get()) == selected.end()) continue;
      bool cpu_only = !op.Outputs().empty();
      for (const auto& output : op.Outputs()) {
        if (!integer(output)) {
          cpu_only = false;
          break;
        }
        const auto uses = output.Uses();
        if (uses.empty()) cpu_only = false;
        for (const auto& use : uses) {
          if (selected.find(use.user.Get()) != selected.end()) cpu_only = false;
        }
        if (!cpu_only) break;
      }
      if (cpu_only) {
        selected.erase(op.Get());
        ++moved;
        changed = true;
      }
    }
  }
  if (moved == 0) return candidate_ops;
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX n-gram hash: %zu integer ops stay on the "
             "CPU with it",
             moved);
  std::vector<OpWithPartitionIndex> kept;
  for (const auto& op : candidate_ops) {
    if (selected.find(op.first) != selected.end()) kept.push_back(op);
  }
  return kept;
}

}  // namespace

struct LiteRtCompiledResultT {
  std::vector<std::vector<uint8_t>> bytecodes;
  std::vector<std::string> call_infos;
  std::vector<LiteRtParamIndex> bytecode_indices;
  std::vector<litert::nvidia::TensorRtJitExecutable> jit_executables;
};

struct LiteRtCompilerPluginT {
  LiteRtCompilerPluginT(
      const LiteRtCompilerContext* ctx,
      std::vector<std::string> read_only_value_cache_inputs,
      std::vector<std::string> shared_cache_inputs,
      litert::nvidia::WindowedMoeStreamSourceMap weight_stream_sources)
      : ctx(ctx),
        sdk_version(BuildCompilerSdkVersion()),
        read_only_value_cache_inputs(std::move(read_only_value_cache_inputs)),
        shared_cache_inputs(std::move(shared_cache_inputs)),
        weight_stream_sources(std::move(weight_stream_sources)) {
    // Both LiteRT's outer cache and the NVIDIA direct AOT lookup include
    // this per-instance SDK string. Environment settings alone cannot
    // distinguish differently laid-out drafter inputs.
    const auto append_names = [this](const char* label,
                                     const std::vector<std::string>& names) {
      if (names.empty()) {
        return;
      }
      std::string key;
      for (const auto& name : names) {
        AppendCacheKeyString(key, name);
      }
      const auto fingerprint =
          litert::nvidia::FingerprintTensorRtArtifact(key.data(), key.size());
      sdk_version += std::string(" ") + label + "=" + Hex64(fingerprint.low) +
                     Hex64(fingerprint.high);
    };
    append_names("read-only-value-cache", this->read_only_value_cache_inputs);
    append_names("shared-cache-inputs", this->shared_cache_inputs);
    // Last, and under the diffusion policy alone: the version of that
    // policy's lowering (diffusion_lowering.h).
    sdk_version = litert::nvidia::SdkVersionForPolicy(
        std::move(sdk_version),
        std::getenv(litert::nvidia::kPartitionPolicyEnv));
  }
  const LiteRtCompilerContext* ctx = nullptr;
  std::string sdk_version;
  std::vector<std::string> read_only_value_cache_inputs;
  std::vector<std::string> shared_cache_inputs;
  litert::nvidia::WindowedMoeStreamSourceMap weight_stream_sources;
  // How many times the partition function scanned each signature, by name,
  // for the tracked-ops lines of the compile log: LiteRT calls it again on a
  // signature after it inlines the composites the plugin declined.
  std::map<std::string, int> partition_passes;
};

LiteRtStatus LiteRtGetCompilerPluginVersion(LiteRtApiVersion* api_version) {
  if (api_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  api_version->major = LITERT_API_VERSION_MAJOR;
  api_version->minor = LITERT_API_VERSION_MINOR;
  api_version->patch = LITERT_API_VERSION_PATCH;
  return kLiteRtStatusOk;
}

const char* LiteRtGetCompilerPluginSocManufacturer() {
  return kPluginManufacturer;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtHwAccelerators* supported_hardware) {
  if (!compiler_plugin || !supported_hardware) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *supported_hardware = static_cast<LiteRtHwAccelerators>(
      kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorNpu);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtParamIndex* num_supported_soc_models) {
  if (!compiler_plugin || !num_supported_soc_models) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_supported_soc_models = 1;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (!compiler_plugin || !soc_model_name || soc_model_idx != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *soc_model_name = kPluginSocModel;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (!compiler_plugin || !sdk_version) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *sdk_version = compiler_plugin->sdk_version.c_str();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (!compiled_result || !num_byte_code) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_byte_code = compiled_result->bytecodes.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  if (!compiled_result || !byte_code || !byte_code_size ||
      byte_code_idx >= compiled_result->bytecodes.size()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto& bytecode = compiled_result->bytecodes[byte_code_idx];
  *byte_code = bytecode.data();
  *byte_code_size = bytecode.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultCallInfo(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex call_idx,
    const void** call_info, size_t* call_info_size,
    LiteRtParamIndex* byte_code_idx) {
  if (!compiled_result || !call_info || !call_info_size || !byte_code_idx) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (call_idx >= compiled_result->call_infos.size() ||
      call_idx >= compiled_result->bytecode_indices.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  const auto& info = compiled_result->call_infos[call_idx];
  *call_info = info.data();
  *call_info_size = info.size();
  *byte_code_idx = compiled_result->bytecode_indices[call_idx];
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompiledResultCalls(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_calls) {
  if (!compiled_result || !num_calls) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_calls = compiled_result->call_infos.size();
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompiledResult(LiteRtCompiledResult compiled_result) {
  delete compiled_result;
}

LiteRtStatus LiteRtGetCompiledResultHandle(LiteRtCompiledResult compiled_result,
                                           LiteRtParamIndex byte_code_idx,
                                           LiteRtJitExecutable* handle) {
  if (!compiled_result || !handle) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (compiled_result->jit_executables.empty()) {
    *handle = nullptr;
    return kLiteRtStatusOk;
  }
  if (byte_code_idx >= compiled_result->jit_executables.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *handle = reinterpret_cast<LiteRtJitExecutable>(
      &compiled_result->jit_executables[byte_code_idx]);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateCompilerPlugin(
    const LiteRtCompilerContext* compiler_context,
    LiteRtCompilerPlugin* compiler_plugin, LiteRtEnvironmentOptions env,
    LiteRtOptions options) {
  if (compiler_context == nullptr || compiler_plugin == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LiteRtPropagateMinLoggerSeverityWithCompilerContext(compiler_context, env);
#if !defined(_WIN32)
  // Logs the runtime library and its version once, and refuses a runtime of
  // another major version or older than the headers (tensorrt_runtime.h). On
  // Windows the dispatch library reports and checks the DLL it loaded.
  LITERT_RETURN_IF_ERROR(litert::nvidia::CheckTensorRtRuntimeVersion());
#endif
  LITERT_ASSIGN_OR_RETURN(auto read_only_inputs,
                          ReadOnlyValueCacheInputs(compiler_context, options));
  LITERT_ASSIGN_OR_RETURN(auto shared_inputs,
                          SharedCacheInputs(compiler_context, options));
  LITERT_ASSIGN_OR_RETURN(
      auto stream_sources,
      WeightStreamSourcesFromOptions(compiler_context, options));
  if (!stream_sources.empty() &&
      std::getenv("CUDA_MODULE_LOADING") == nullptr) {
    // Streaming MoE kernels spin on stream_ while downstream TensorRT-RTX
    // kernels continue launching; eager module loading prevents CUDA 12 lazy
    // loads from blocking h2d_stream_ submissions until watchdog timeout.
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    setenv("CUDA_MODULE_LOADING", "EAGER", /*overwrite=*/0);
#endif
  }
  *compiler_plugin = new LiteRtCompilerPluginT(
      compiler_context, std::move(read_only_inputs), std::move(shared_inputs),
      std::move(stream_sources));
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin compiler_plugin) {
  delete compiler_plugin;
}

LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin compiler_plugin,
                                           const char* soc_model,
                                           LiteRtSubgraph subgraph,
                                           LiteRtOpList selected_ops) {
  if (!compiler_plugin || !subgraph || !selected_ops) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const litert::nvidia::ScopedTensorRtWeightStreamSources stream_scope(
      &compiler_plugin->weight_stream_sources);
  litert::compiler::Subgraph graph(compiler_plugin->ctx, subgraph);
  // Leave named subgraphs on CPU (comma list). Each delegated signature's
  // engines embed their own weight copies, so skipping rarely-used signatures
  // (e.g. "verify", "prefill_1024") cuts device memory roughly per signature.
  {
    const std::string subgraph_name(graph.Name());
    if (!subgraph_name.empty() &&
        EnvNameListContains("LITERT_NVIDIA_TENSORRT_SKIP_SUBGRAPHS",
                            subgraph_name.c_str())) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA TensorRT-RTX skipping subgraph `%s` "
                 "(LITERT_NVIDIA_TENSORRT_SKIP_SUBGRAPHS)",
                 subgraph_name.c_str());
      return kLiteRtStatusOk;
    }
  }
  // Debug bounds to delegate only subgraphs within an op-count range (e.g. to
  // isolate decode-vs-prefill behavior); 0 disables each bound.
  const size_t min_subgraph_ops =
      EnvSizeTAllowZero("LITERT_NVIDIA_TENSORRT_MIN_SUBGRAPH_OPS", 0);
  const size_t max_subgraph_ops =
      EnvSizeTAllowZero("LITERT_NVIDIA_TENSORRT_MAX_SUBGRAPH_OPS", 0);
  const size_t num_graph_ops = graph.Ops().size();
  if ((min_subgraph_ops != 0 && num_graph_ops < min_subgraph_ops) ||
      (max_subgraph_ops != 0 && num_graph_ops > max_subgraph_ops)) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX skipping subgraph with %zu ops "
               "(bounds min=%zu max=%zu)",
               num_graph_ops, min_subgraph_ops, max_subgraph_ops);
    return kLiteRtStatusOk;
  }
  // Experimental, only with LITERT_NVIDIA_MEGAKERNEL set: the decode
  // signature of a Gemma 4 mixture-of-experts export whole, as one partition
  // that compiles to one megakernel program (experimental/megakernel).
  if (litert::nvidia::MegakernelRequested() &&
      litert::nvidia::IsMegakernelBody(graph, std::string(graph.Name()))) {
    for (const auto& op : graph.Ops()) {
      LITERT_RETURN_IF_ERROR(
          compiler_plugin->ctx->push_op(selected_ops, op.Get(), 0));
    }
    litert::nvidia::RememberMegakernelBody(graph);
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX megakernel: selected the %zu ops of "
               "signature decode as one program",
               num_graph_ops);
    return kLiteRtStatusOk;
  }
  const PartitionPolicy policy = GetPartitionPolicy();
  int total_ops = 0;
  int selected_op_count = 0;
  int policy_rejected_op_count = 0;
  int cap_rejected_op_count = 0;
  std::map<LiteRtOpCode, int> unsupported_counts;
  std::map<LiteRtOpCode, int> policy_rejected_counts;
  std::map<LiteRtOpCode, int> cap_rejected_counts;
  std::vector<OpWithPartitionIndex> candidate_ops;
  const size_t max_selected_ops = MaxSelectedOpsPerSubgraph(policy);
  // Qwen 4's n-gram hash (a BITWISE_XOR, which no other model has): with
  // LITERT_NVIDIA_TENSORRT_ENGINE_NGRAM_HASH=1 its ops and its table lookups
  // run in the engine (IsHashOp), the lookups of tables too large for it on
  // the CPU (KeepIntegerChainsOnCpu). Off by default: on the RTX 5080 the
  // wide artifact's decode step measured slower that way (0.60-1.09 ms
  // against 0.54-0.66 ms over five alternating runs), the engine's GEMVs
  // slower, for a cause not found yet.
  // A lookup whose result is a graph output (the n-gram context state, which
  // LiteRT-LM binds in place, input and output one buffer) stays on the CPU:
  // the engine could write it while its other readers still read the input.
  bool has_hash = false;
  bool has_l2_clip = false;
  for (const auto& op : graph.Ops()) {
    has_hash |= op.Code() == kLiteRtOpCodeTflBitwiseXor;
    if (op.Code() == kLiteRtOpCodeShloComposite) {
      const char* name = nullptr;
      if (compiler_plugin->ctx->get_shlo_composite_op_name(op.Get(), &name) ==
              kLiteRtStatusOk &&
          name != nullptr && std::strcmp(name, "odml.l2_clip") == 0) {
        has_l2_clip = true;
      }
    }
  }
  std::unordered_set<LiteRtTensor> graph_outputs;
  for (const auto& output : graph.Outputs()) graph_outputs.insert(output.Get());
  const bool engine_hash =
      EnvEnabled("LITERT_NVIDIA_TENSORRT_ENGINE_NGRAM_HASH",
                 /*default_value=*/false);
  const auto engine_hash_op = [&](const litert::compiler::Op& op) {
    return engine_hash && has_hash && policy == PartitionPolicy::kDefault &&
           IsHashOp(op) &&
           !(op.Code() == kLiteRtOpCodeTflGather &&
             graph_outputs.count(op.Outputs()[0].Get()) != 0);
  };
  // Subgraphs carrying odml.l2_clip (Inkling-2-Mini) use GATHER (relative
  // position bias and MoE router bias), LOGICAL_OR (sliding mask and prefill
  // valid-row mask) and EMBEDDING_LOOKUP (INT8 token table) inside the single
  // transformer island. Gate them on odml.l2_clip so other models (e.g. Gemma
  // 4 vision encoders holding GATHER and LOGICAL_OR) keep their partitions.
  const auto l2_clip_graph_op = [&](const litert::compiler::Op& op) {
    if (!has_l2_clip || policy != PartitionPolicy::kDefault ||
        EnvEnableOpListIsSet()) {
      return false;
    }
    switch (op.Code()) {
      case kLiteRtOpCodeTflGather:
      case kLiteRtOpCodeTflLogicalOr:
      case kLiteRtOpCodeTflEmbeddingLookup:
        return true;
      default:
        return false;
    }
  };
  // Graphs that extend read-only caches (cache_extension.h) hold a static
  // BROADCAST_TO on the activation path and single-element INT32 SCATTER ops
  // for attention params; leaving them on the CPU splits the partition around
  // each. Gate them on cache-extension attention so no other graph changes.
  // LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_GRAPH_OPS=0 leaves them on CPU.
  const bool has_cache_extension =
      policy == PartitionPolicy::kDefault && !EnvEnableOpListIsSet() &&
      EnvEnabled("LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_GRAPH_OPS",
                 /*default_value=*/true) &&
      litert::nvidia::HasCacheExtensionAttention(graph);
  const auto cache_extension_graph_op = [&](const litert::compiler::Op& op) {
    if (!has_cache_extension) {
      return false;
    }
    return op.Code() == kLiteRtOpCodeTflBroadcastTo ||
           op.Code() == kLiteRtOpCodeShloScatter;
  };
  // The position preamble of a QSA graph or a step graph
  // (qsa_position_preamble.h): its table lookups and the SELECT and SIGN of
  // its integer divisions run in the engine, which then reads the rotary
  // factors from its own tables instead of splitting the graph on the CPU.
  // No other graph's GATHER, SELECT or SIGN ops are taken.
  // LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE=0 leaves them on the CPU.
  const std::unordered_set<LiteRtOp> position_preamble =
      policy == PartitionPolicy::kDefault && !EnvEnableOpListIsSet() &&
              EnvEnabled("LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE",
                         /*default_value=*/true)
          ? litert::nvidia::PositionPreambleOps(graph)
          : std::unordered_set<LiteRtOp>();
  // Vocabulary-head ARG_MAX (argmax_head.h): last-axis argmax over 1..8 rows
  // of a FULLY_CONNECTED head's logits reaching only graph outputs. Other
  // ARG_MAX ops stay on the CPU.
  const std::unordered_set<LiteRtOp> argmax_heads =
      policy == PartitionPolicy::kDefault && !EnvEnableOpListIsSet()
          ? litert::nvidia::ArgMaxHeadOps(graph)
          : std::unordered_set<LiteRtOp>();
  // The patch-position arithmetic of a vision encoder (vision_pooling_ops.h):
  // the SELECT and SIGN of its integer divisions and the LOGICAL_NOT and
  // REDUCE_ANY of its padding and pooled-token masks run in the engine, so a
  // signature is one partition instead of engines split around a dozen ops
  // on the CPU. No other graph's ops are taken.
  const std::unordered_set<LiteRtOp> vision_pooling =
      policy == PartitionPolicy::kDefault && !EnvEnableOpListIsSet()
          ? litert::nvidia::VisionPoolingOps(graph)
          : std::unordered_set<LiteRtOp>();
  if (!vision_pooling.empty()) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX vision pooling (%s): the default policy "
               "takes %zu SELECT, SIGN, LOGICAL_NOT and REDUCE_ANY ops of "
               "the patch positions",
               std::string(graph.Name()).c_str(), vision_pooling.size());
  }
  int position_preamble_op_count = 0;
  int argmax_head_op_count = 0;
  std::vector<TrackedOpFate> tracked_ops;
  for (const auto& op : graph.Ops()) {
    ++total_ops;
    const bool supported = litert::nvidia::IsTensorRtOpSupported(op);
    const bool listed = IsPolicyAllowedOp(op, policy) || engine_hash_op(op) ||
                        l2_clip_graph_op(op) || cache_extension_graph_op(op);
    const bool in_position_preamble = position_preamble.count(op.Get()) != 0;
    const bool in_argmax_head = argmax_heads.count(op.Get()) != 0;
    const bool in_vision_pooling = vision_pooling.count(op.Get()) != 0;
    const bool policy_allowed =
        listed || in_position_preamble || in_argmax_head || in_vision_pooling;
    const bool env_disabled = IsEnvDisabledOp(op);
    if (const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(op);
        tracked.kind != nullptr) {
      // The first of the scan's conditions below that leaves the op out.
      const char* reason = tracked.reject_reason;
      if (reason == nullptr) {
        if (!supported) {
          reason = litert::nvidia::kTrackedOpBuilderDeclined;
        } else if (!policy_allowed) {
          reason = litert::nvidia::kTrackedOpPartitionPolicy;
        } else if (env_disabled) {
          reason = litert::nvidia::kTrackedOpEnvDisabledOps;
        } else if (max_selected_ops != 0 &&
                   candidate_ops.size() >= max_selected_ops) {
          reason = litert::nvidia::kTrackedOpSelectedOpCap;
        }
      }
      tracked_ops.push_back({op.Get(), tracked.kind, reason});
    }
    if (supported && policy_allowed && !env_disabled) {
      if (max_selected_ops == 0 || candidate_ops.size() < max_selected_ops) {
        candidate_ops.push_back({op.Get(), 0});
        ++selected_op_count;
        if (!listed && in_position_preamble) {
          ++position_preamble_op_count;
        }
        if (!listed && in_argmax_head) {
          ++argmax_head_op_count;
        }
      } else {
        ++cap_rejected_op_count;
        ++cap_rejected_counts[op.Code()];
      }
    } else if (!supported &&
               (policy == PartitionPolicy::kAll ||
                policy == PartitionPolicy::kDiffusion || policy_allowed)) {
      ++unsupported_counts[op.Code()];
      if (LogUnsupportedOps()) {
        const std::string op_summary = OpSummary(op);
        LITERT_LOG(LITERT_INFO, "NVIDIA TensorRT-RTX unsupported op detail: %s",
                   op_summary.c_str());
      }
    } else {
      ++policy_rejected_op_count;
      ++policy_rejected_counts[op.Code()];
    }
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX partition scan: soc=%s total_ops=%d "
             "selected_ops=%d unsupported_kinds=%zu policy=%s "
             "policy_rejected_ops=%d policy_rejected_kinds=%zu "
             "cap_rejected_ops=%d cap_rejected_kinds=%zu max_selected_ops=%zu",
             soc_model ? soc_model : "(null)", total_ops, selected_op_count,
             unsupported_counts.size(), PartitionPolicyName(policy),
             policy_rejected_op_count, policy_rejected_counts.size(),
             cap_rejected_op_count, cap_rejected_counts.size(),
             max_selected_ops);
  if (!position_preamble.empty()) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX position preamble: %d of the %zu table "
               "lookup, integer SELECT and SIGN ops run in the engine",
               position_preamble_op_count, position_preamble.size());
  }
  if (!argmax_heads.empty()) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX vocabulary-head ARG_MAX: %d of %zu ops "
               "run in the engine",
               argmax_head_op_count, argmax_heads.size());
  }
  for (const auto& [code, count] : unsupported_counts) {
    LITERT_LOG(LITERT_INFO, "NVIDIA TensorRT-RTX unsupported op: %s count=%d",
               std::string(litert::GetOpCodeStringView(code)).c_str(), count);
  }
  for (const auto& [code, count] : policy_rejected_counts) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX policy skipped op: %s count=%d",
               std::string(litert::GetOpCodeStringView(code)).c_str(), count);
  }
  for (const auto& [code, count] : cap_rejected_counts) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX selected-op cap skipped op: %s count=%d",
               std::string(litert::GetOpCodeStringView(code)).c_str(), count);
  }
  candidate_ops = KeepIntegerChainsOnCpu(graph, candidate_ops);
  auto filtered_ops = KeepSharedStatesTogether(compiler_plugin->ctx, graph,
                                               subgraph, policy, candidate_ops);
  filtered_ops = KeepFactorizedMlpGroupsTogether(
      compiler_plugin->ctx, graph, subgraph, policy, candidate_ops,
      std::move(filtered_ops));
  // A "moe" op reads its experts through the weight store of the compilation
  // (CreateWeightStore). Without one the build of its partition fails, after
  // LiteRT has outlined the partitions: fail here instead, while the model is
  // as it was, and say what the store lacks.
  if (const char* missing = litert::nvidia::MissingWeightStoreRequirement(
          WeightStoreRequirementsMet());
      missing != nullptr) {
    std::unordered_set<LiteRtOp> selected;
    for (const auto& op : filtered_ops) {
      selected.insert(op.first);
    }
    int moe_ops = 0;
    for (const auto& tracked : tracked_ops) {
      if (std::strcmp(tracked.kind, litert::nvidia::kMoeCustomCode) == 0 &&
          selected.count(tracked.op) != 0) {
        ++moe_ops;
      }
    }
    if (moe_ops > 0) {
      const auto error = litert::Error::FromExistingMessage(
          kLiteRtStatusErrorInvalidArgument,
          litert::nvidia::MoeWithoutWeightStoreError(std::string(graph.Name()),
                                                     moe_ops, missing));
      LITERT_LOG(LITERT_ERROR, "%s", error.Message().c_str());
      // Status() also leaves the message as the thread's last error
      // (litert_expected.h), which LiteRT reads back where it shares an image
      // with the plugin.
      return error.Status();
    }
  }
  LogTrackedOps(graph,
                ++compiler_plugin->partition_passes[std::string(graph.Name())],
                tracked_ops, filtered_ops);
  for (const auto& op : filtered_ops) {
    LITERT_RETURN_IF_ERROR(
        compiler_plugin->ctx->push_op(selected_ops, op.first, op.second));
  }
  return kLiteRtStatusOk;
}

namespace {

// The weight store of a compilation, or nullptr when the plans keep their
// plugin weights: it needs the weight placeholders and the weights manager of
// TensorRT-RTX 1.7, persistent shards that can describe it, the model file,
// and CUDA virtual memory. LITERT_NVIDIA_TENSORRT_WEIGHT_STORE=0 turns it off.
// What it needs of the process is in weight_store_policy.h.
std::unique_ptr<litert::nvidia::TensorRtWeightStoreBuilder>
CreateWeightStore() {
  if (litert::nvidia::MissingWeightStoreRequirement(
          WeightStoreRequirementsMet()) != nullptr) {
    return nullptr;
  }
  const std::string model_path = TensorRtAotModelPath();
  auto granule = litert::nvidia::CudaVmmGranule();
  if (!granule) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX weight store is unavailable: %s",
               granule.Error().Message().c_str());
    return nullptr;
  }
  // TensorRT holds two copies of a placeholder while it builds, one
  // placeholder at a time: the segment size bounds the host memory of the
  // build, and every segment costs an engine about a granule of device
  // memory around its holder.
  const size_t segment_mb =
      EnvSizeT("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE_SEGMENT_MB", 256);
  auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
      model_path, *granule, static_cast<uint64_t>(segment_mb) << 20);
  if (!store) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX weight store is unavailable: %s",
               store.Error().Message().c_str());
    return nullptr;
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX weight store enabled: source=%s granule=%llu "
             "segment_mb=%zu",
             (*store)->source_path().c_str(),
             static_cast<unsigned long long>(*granule), segment_mb);
  return std::move(*store);
}

// Describes, for the bytecode, the weight store of a plan from the holders
// the plan was built with and where calibration found them. The description
// borrows the private runs of `entry`.
void DescribeWeightStore(
    const litert::nvidia::TensorRtWeightStoreBuilder& store,
    const std::vector<litert::nvidia::TensorRtWeightHolderBuildData>& holders,
    litert::nvidia::TensorRtWeightHolderCalibration calibration,
    PendingBundleEntry& entry);

// Writes each batched decode engine of a decode partition (slot_network.h)
// as a shard of its own at `<decode artifact>.slots<n>`, with the weight store
// of its own plan: the dispatch maps the same segments as the decode
// engine's.
Expected<void> PersistSlotPlans(
    const std::string& decode_artifact, const std::string& function_name,
    const litert::nvidia::TensorRtBuildResult& engine,
    const litert::nvidia::TensorRtWeightStoreBuilder& store,
    const std::vector<litert::nvidia::TensorRtSharedWeight>& weights) {
  if (engine.weight_holders.empty() || !engine.refit_weights.empty()) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA TensorRT-RTX keeps no batched decode engine of %s: "
               "only a weight-store plan without refit weights is supported",
               function_name.c_str());
    return {};
  }
  for (const auto& plan : engine.slot_plans) {
    PendingBundleEntry pending;
    pending.function_name =
        function_name + "_slots" + std::to_string(plan.slots);
    pending.input_names = plan.input_names;
    pending.output_names = plan.output_names;
    pending.engine = plan.engine;
    LITERT_ASSIGN_OR_RETURN(auto calibration,
                            litert::nvidia::CalibrateTensorRtWeightHolders(
                                pending.engine.data(), pending.engine.size(),
                                engine.weight_holders, store.granule()));
    DescribeWeightStore(store, engine.weight_holders, std::move(calibration),
                        pending);
    litert::nvidia::TensorRtLlmHead head;
    litert::nvidia::TensorRtStepFeed feed;
    LITERT_ASSIGN_OR_RETURN(auto shard,
                            litert::nvidia::PackTensorRtSharedWeightShard(
                                weights, pending.View(head, feed)));
    const std::string path =
        litert::nvidia::SlotArtifactPath(decode_artifact, plan.slots);
    // The path is the decode artifact's, not this plan's content: a compile
    // that asks for another slot count rebuilds the plan, and TensorRT-RTX's
    // build may give other bytes for the same engine. The newer plan
    // replaces the older (a reader holds its own copy, SlotEngine::Open).
    if (!PersistArtifactFile(path, shard.data(), shard.size())) {
      unlink(path.c_str());
      LITERT_RETURN_IF_ERROR(
          PersistArtifactFile(path, shard.data(), shard.size()));
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX persisted the batched decode engine of %d "
               "slots: artifact_bytes=%zu path=%s",
               plan.slots, shard.size(), path.c_str());
  }
  return {};
}

void DescribeWeightStore(
    const litert::nvidia::TensorRtWeightStoreBuilder& builder,
    const std::vector<litert::nvidia::TensorRtWeightHolderBuildData>& holders,
    litert::nvidia::TensorRtWeightHolderCalibration calibration,
    PendingBundleEntry& entry) {
  litert::nvidia::TensorRtWeightStore store;
  store.source_path = builder.source_path();
  store.source_size = builder.source_size();
  store.source_identity = builder.source_identity();
  store.granule = builder.granule();
  store.weight_data_size = calibration.weight_data_size;
  store.segments.reserve(holders.size());
  for (size_t i = 0; i < holders.size(); ++i) {
    const auto& built = builder.segments()[holders[i].segment];
    litert::nvidia::TensorRtWeightSegment segment;
    segment.holder_name = holders[i].name;
    segment.size = built.size;
    segment.payload_offset =
        (calibration.holder_offsets[i] + store.granule - 1) / store.granule *
        store.granule;
    segment.key = built.key;
    segment.pieces = built.pieces;
    store.segments.push_back(std::move(segment));
  }
  std::sort(store.segments.begin(), store.segments.end(),
            [](const auto& a, const auto& b) {
              return a.payload_offset < b.payload_offset;
            });
  entry.private_runs = std::move(calibration.private_runs);
  store.private_runs.reserve(entry.private_runs.size());
  for (const auto& run : entry.private_runs) {
    store.private_runs.push_back(
        {run.offset, run.data.data(), run.data.size()});
  }
  entry.weight_store = std::move(store);
}

// Compiles the first `num_entries` subgraphs of `partitions`, the partitions,
// into one call each, in their order. The subgraphs behind them are the
// helpers LiteRT ships to a plugin with compiler_plugin_compile_v2; a caller
// without helpers passes the number of subgraphs. The caller has checked the
// arguments.
LiteRtStatus CompileEntries(LiteRtCompilerPlugin compiler_plugin,
                            const char* soc_model, LiteRtModel partitions,
                            size_t num_entries,
                            LiteRtCompiledResult* compiled_result) {
  const litert::nvidia::ScopedTensorRtWeightStreamSources stream_scope(
      &compiler_plugin->weight_stream_sources);
  const litert::nvidia::MemoryProfiler memory_profiler("compiler");
  litert::compiler::Model model(compiler_plugin->ctx, partitions);
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX compile: %zu entry partitions, %zu helper "
             "subgraphs",
             num_entries,
             static_cast<size_t>(model.NumSubgraphs()) - num_entries);
  auto result = std::make_unique<LiteRtCompiledResultT>();
  const size_t num_partitions = num_entries;
  // The names of each list that are inputs of each partition; every name
  // must be one.
  const auto partition_inputs =
      [&](const std::vector<std::string>& sorted_names,
          const char* what) -> Expected<std::vector<std::vector<std::string>>> {
    std::vector<std::vector<std::string>> per_partition(num_partitions);
    if (sorted_names.empty()) {
      return per_partition;
    }
    std::unordered_set<std::string> unmatched(sorted_names.begin(),
                                              sorted_names.end());
    for (LiteRtParamIndex i = 0; i < num_partitions; ++i) {
      LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(i));
      for (const auto& input : subgraph.Inputs()) {
        const std::string name(input.Name());
        if (std::binary_search(sorted_names.begin(), sorted_names.end(),
                               name)) {
          per_partition[i].push_back(name);
          unmatched.erase(name);
        }
      }
    }
    if (!unmatched.empty()) {
      LITERT_LOG(LITERT_ERROR, "%s is not a delegated input: %s", what,
                 unmatched.begin()->c_str());
      return Error(kLiteRtStatusErrorInvalidArgument);
    }
    return per_partition;
  };
  LITERT_ASSIGN_OR_RETURN(
      auto read_only_inputs,
      partition_inputs(compiler_plugin->read_only_value_cache_inputs,
                       "Read-only value cache"));
  LITERT_ASSIGN_OR_RETURN(
      auto shared_inputs,
      partition_inputs(compiler_plugin->shared_cache_inputs, "Shared cache"));
  const bool shared_weights = litert::nvidia::TensorRtSharedWeightsEnabled();
  const std::string aot_cache_dir = TensorRtAotCacheDir();
  std::string canonical_aot_cache_dir;
  std::optional<litert::nvidia::TensorRtArtifactFingerprint> aot_cache_key;
  std::string aot_manifest_path;
  if (!aot_cache_dir.empty()) {
    memory_profiler.Log("aot_cache_lookup_begin", soc_model);
    auto canonical_dir = CanonicalAotCacheDir(aot_cache_dir);
    if (!canonical_dir) {
      LITERT_LOG(LITERT_ERROR, "NVIDIA TensorRT-RTX AOT cache dir %s: %s",
                 aot_cache_dir.c_str(),
                 canonical_dir.Error().Message().c_str());
      return canonical_dir.Error().Status();
    }
    canonical_aot_cache_dir = std::move(*canonical_dir);
    auto cache_key =
        BuildAotCacheKey(compiler_plugin->sdk_version, model, num_partitions);
    if (!cache_key) {
      LITERT_LOG(LITERT_ERROR, "NVIDIA TensorRT-RTX AOT cache key: %s",
                 cache_key.Error().Message().c_str());
      return cache_key.Error().Status();
    }
    aot_cache_key = std::move(*cache_key);
    if (aot_cache_key.has_value()) {
      aot_manifest_path =
          AotManifestPath(canonical_aot_cache_dir, *aot_cache_key);
      LITERT_ASSIGN_OR_RETURN(
          auto cached_manifest,
          TryLoadAotManifest(aot_manifest_path, *aot_cache_key));
      if (cached_manifest.has_value()) {
        bool call_layout_matches =
            cached_manifest->call_infos.size() == num_partitions;
        for (size_t i = 0; call_layout_matches && i < num_partitions; ++i) {
          call_layout_matches =
              cached_manifest->call_infos[i] == PartitionName(i);
        }
        if (call_layout_matches) {
          // LiteRT gets the locators padded (bytecode.h).
          result->bytecodes = std::move(cached_manifest->locators);
          for (auto& locator : result->bytecodes) {
            litert::nvidia::PadTensorRtAotLocator(locator);
          }
          result->call_infos = std::move(cached_manifest->call_infos);
          result->bytecode_indices.reserve(
              cached_manifest->bytecode_indices.size());
          for (uint32_t index : cached_manifest->bytecode_indices) {
            result->bytecode_indices.push_back(index);
          }
          LITERT_LOG(
              LITERT_INFO,
              "NVIDIA TensorRT-RTX AOT cache hit: partitions=%zu modules=%zu "
              "index=%s",
              num_partitions, result->bytecodes.size(),
              aot_manifest_path.c_str());
          memory_profiler.Log("aot_cache_hit", soc_model);
          *compiled_result = result.release();
          return kLiteRtStatusOk;
        }
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA TensorRT-RTX ignored AOT index with mismatched "
                   "partition calls: %s",
                   aot_manifest_path.c_str());
      }
      LITERT_LOG(LITERT_INFO, "NVIDIA TensorRT-RTX AOT cache miss: index=%s",
                 aot_manifest_path.c_str());
      memory_profiler.Log("aot_cache_miss", soc_model);
    } else if (litert::nvidia::DiffusionPolicyRequested()) {
      LITERT_LOG(
          LITERT_INFO,
          "NVIDIA TensorRT-RTX AOT direct lookup is disabled under the "
          "diffusion partition policy (it does not tell apart graphs that "
          "differ only in their weights); the locator remains compatible "
          "with LiteRT's compilation cache");
    } else {
      LITERT_LOG(
          LITERT_INFO,
          "NVIDIA TensorRT-RTX AOT direct lookup is disabled because neither "
          "LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH nor G4MODEL is set; the "
          "locator remains compatible with LiteRT's compilation cache");
    }
  }
  result->bytecodes.reserve(
      shared_weights && aot_cache_dir.empty() ? 1 : num_partitions);
  result->call_infos.reserve(num_partitions);
  result->bytecode_indices.reserve(num_partitions);
  SharedWeightDeduper shared_weight_store;
  std::vector<PendingBundleEntry> pending_bundle_entries;
  pending_bundle_entries.reserve(shared_weights ? num_partitions : 0);
  size_t total_bytecode_bytes = 0;
  size_t total_locator_bytes = 0;
  size_t total_shard_weight_bytes = 0;
  bool aot_artifacts_persisted = false;
  const std::unique_ptr<litert::nvidia::TensorRtWeightStoreBuilder>
      plugin_weight_store = CreateWeightStore();
  memory_profiler.Log("compile_begin", soc_model);

  for (LiteRtParamIndex i = 0; i < num_partitions; ++i) {
    LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(i));
    const auto function_name = PartitionName(i);
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX compiling partition %d/%d with %d ops",
               static_cast<int>(i + 1), static_cast<int>(num_partitions),
               static_cast<int>(subgraph.Ops().size()));
    if (LogPartitionOps()) {
      for (const auto& op : subgraph.Ops()) {
        const std::string op_summary = OpSummary(op);
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA TensorRT-RTX partition %d op detail: %s",
                   static_cast<int>(i + 1), op_summary.c_str());
      }
    }
    memory_profiler.Log("partition_build_begin", function_name.c_str());
    // BuildMegakernelEngine only for a partition the megakernel's switch
    // selected whole (experimental/megakernel).
    auto engine_or = (litert::nvidia::IsMegakernelPartition(subgraph)
                          ? litert::nvidia::BuildMegakernelEngine
                          : litert::nvidia::BuildTensorRtEngine)(
        subgraph, read_only_inputs[i], plugin_weight_store.get(),
        shared_inputs[i]);
    if (!engine_or) {
      std::string op_codes;
      for (const auto& op : subgraph.Ops()) {
        if (!op_codes.empty()) {
          op_codes += ", ";
        }
        op_codes += std::string(litert::GetOpCodeStringView(op.Code()));
      }
      LITERT_LOG(LITERT_ERROR,
                 "NVIDIA TensorRT-RTX failed to compile partition %d/%d "
                 "with %d ops: %s. Ops: [%s]",
                 static_cast<int>(i + 1), static_cast<int>(num_partitions),
                 static_cast<int>(subgraph.Ops().size()),
                 engine_or.Error().Message().c_str(), op_codes.c_str());
      for (const auto& op : subgraph.Ops()) {
        const std::string op_summary = OpSummary(op);
        LITERT_LOG(LITERT_ERROR, "NVIDIA TensorRT-RTX failed op detail: %s",
                   op_summary.c_str());
      }
      return engine_or.Error().Status();
    }
    auto engine = std::move(*engine_or);
    memory_profiler.Log("partition_build_end", function_name.c_str());
    if (shared_weights) {
      // AOT shards are independent: retaining a cross-engine store cannot
      // reduce their disk size and needlessly overlaps earlier weights/plans
      // with the next TensorRT build. JIT still deduplicates across engines.
      SharedWeightDeduper shard_weight_store;
      auto& weight_store =
          aot_cache_dir.empty() ? shared_weight_store : shard_weight_store;
      PendingBundleEntry pending;
      pending.function_name = function_name;
      pending.input_names = std::move(engine.input_names);
      pending.output_names = std::move(engine.output_names);
      pending.engine = std::move(engine.engine);
      pending.trtllm_head = std::move(engine.trtllm_head);
      pending.step_feed = std::move(engine.step_feed);
      pending.refit_weights.reserve(engine.refit_weights.size());
      size_t partition_logical_weight_bytes = 0;
      for (auto& weight : engine.refit_weights) {
        partition_logical_weight_bytes += weight.data.size();
        const std::string name = weight.name;
        const uint32_t shared_index = weight_store.Add(std::move(weight));
        pending.refit_weights.push_back({name, shared_index});
      }
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA TensorRT-RTX compiled %s partition %d/%d: "
                 "plan_bytes=%zu refit_weights=%zu logical_weight_bytes=%zu "
                 "retained_unique_weight_bytes=%zu",
                 engine.is_stripped_plan         ? "stripped"
                 : engine.weight_holders.empty() ? "self-contained"
                                                 : "weight-store",
                 static_cast<int>(i + 1), static_cast<int>(num_partitions),
                 pending.engine.size(), pending.refit_weights.size(),
                 partition_logical_weight_bytes, weight_store.unique_bytes());
      if (!engine.weight_holders.empty()) {
        // The plan has placeholders for its packed plugin weights. Find where
        // TensorRT put them in the weight data of an engine and keep the rest
        // of that data, so that the runtime can map the weights in.
        memory_profiler.Log("weight_holder_calibration_begin",
                            function_name.c_str());
        LITERT_ASSIGN_OR_RETURN(
            auto calibration,
            litert::nvidia::CalibrateTensorRtWeightHolders(
                pending.engine.data(), pending.engine.size(),
                engine.weight_holders, plugin_weight_store->granule()));
        memory_profiler.Log("weight_holder_calibration_end",
                            function_name.c_str());
        DescribeWeightStore(*plugin_weight_store, engine.weight_holders,
                            std::move(calibration), pending);
        size_t private_bytes = 0;
        for (const auto& run : pending.private_runs) {
          private_bytes += run.data.size();
        }
        uint64_t segment_bytes = 0;
        for (const auto& segment : pending.weight_store->segments) {
          segment_bytes += segment.size;
        }
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA TensorRT-RTX weight store of partition %d/%d: "
                   "holders=%zu segment_bytes=%llu weight_data_bytes=%llu "
                   "private_bytes=%zu",
                   static_cast<int>(i + 1), static_cast<int>(num_partitions),
                   pending.weight_store->segments.size(),
                   static_cast<unsigned long long>(segment_bytes),
                   static_cast<unsigned long long>(
                       pending.weight_store->weight_data_size),
                   private_bytes);
        // The members that repeated an earlier one's bytes, over the
        // partitions so far, and what telling so read and took.
        const auto& content = plugin_weight_store->content_stats();
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA TensorRT-RTX weight store members by content "
                   "through partition %d/%d: members=%llu shared_members=%llu "
                   "shared_bytes=%llu bytes_read=%llu elapsed_ms=%.3f",
                   static_cast<int>(i + 1), static_cast<int>(num_partitions),
                   static_cast<unsigned long long>(content.members),
                   static_cast<unsigned long long>(content.shared_members),
                   static_cast<unsigned long long>(content.shared_bytes),
                   static_cast<unsigned long long>(content.bytes_read),
                   static_cast<double>(content.microseconds) / 1000.0);
      }
      result->call_infos.push_back(function_name);
      if (!aot_cache_dir.empty()) {
        memory_profiler.Log("aot_shard_pack_begin", function_name.c_str());
        litert::nvidia::TensorRtLlmHead head;
        litert::nvidia::TensorRtStepFeed feed;
        LITERT_ASSIGN_OR_RETURN(
            auto packed_shard,
            litert::nvidia::PackTensorRtSharedWeightShard(
                weight_store.weights(), pending.View(head, feed)));
        memory_profiler.Log("aot_shard_pack_end", function_name.c_str());
        // The batched decode engines go beside the decode engine's artifact,
        // where the dispatch looks for them (`<artifact>.slots<n>`).
        if (!engine.slot_plans.empty()) {
          LITERT_RETURN_IF_ERROR(PersistSlotPlans(
              AotArtifactPath(canonical_aot_cache_dir, packed_shard),
              function_name, engine, *plugin_weight_store,
              weight_store.weights()));
        }
        LITERT_ASSIGN_OR_RETURN(
            auto persisted,
            PersistAotArtifact(canonical_aot_cache_dir, packed_shard, i,
                               num_partitions));
        total_bytecode_bytes += persisted.first;
        total_locator_bytes += persisted.second;
        total_shard_weight_bytes += weight_store.unique_bytes();
        result->bytecode_indices.push_back(result->bytecodes.size());
        result->bytecodes.push_back(std::move(packed_shard));
        aot_artifacts_persisted = true;
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA TensorRT-RTX packed AOT shard %zu/%zu: function=%s "
                   "artifact_bytes=%zu referenced_weight_bytes=%zu",
                   static_cast<size_t>(i + 1), num_partitions,
                   function_name.c_str(), persisted.first,
                   weight_store.unique_bytes());
        // Only the locator survives this scope. Both pending and the local
        // weight store are destroyed before the next partition builds.
        memory_profiler.Log("aot_shard_persisted", function_name.c_str());
        continue;
      }
      pending_bundle_entries.push_back(std::move(pending));
      memory_profiler.Log("partition_retained", function_name.c_str());
      continue;
    }
    litert::nvidia::TensorRtLlmHead trtllm_head;
    const litert::nvidia::TensorRtLlmHead* trtllm_head_ptr = nullptr;
    if (engine.trtllm_head.has_value()) {
      trtllm_head.hidden_output_port = engine.trtllm_head->hidden_output_port;
      trtllm_head.logits_output_port = engine.trtllm_head->logits_output_port;
      trtllm_head.k = engine.trtllm_head->k;
      trtllm_head.n = engine.trtllm_head->n;
      trtllm_head.soft_cap = engine.trtllm_head->soft_cap;
      trtllm_head.weight_format = engine.trtllm_head->weight_format;
      trtllm_head.packed_weights = engine.trtllm_head->packed_weights.data();
      trtllm_head.packed_weights_size =
          engine.trtllm_head->packed_weights.size();
      trtllm_head.bf16_scales = engine.trtllm_head->bf16_scales.data();
      trtllm_head.bf16_scales_size = engine.trtllm_head->bf16_scales.size();
      trtllm_head_ptr = &trtllm_head;
    }
    const uint32_t bytecode_flags =
        (litert::nvidia::DiffusionPolicyRequested() &&
         trtllm_head_ptr == nullptr)
            ? litert::nvidia::kTensorRtBytecodeFlagShareProcessArena
            : 0;
    LITERT_ASSIGN_OR_RETURN(
        auto packed,
        litert::nvidia::PackTensorRtBytecode(
            function_name, engine.input_names, engine.output_names,
            engine.engine.data(), engine.engine.size(), trtllm_head_ptr,
            bytecode_flags));
    total_bytecode_bytes += packed.size();
    LITERT_LOG(
        LITERT_INFO,
        "NVIDIA TensorRT-RTX compiled partition %d/%d: "
        "engine_bytes=%zu bytecode_bytes=%zu cumulative_bytecode_bytes=%zu",
        static_cast<int>(i + 1), static_cast<int>(num_partitions),
        engine.engine.size(), packed.size(), total_bytecode_bytes);
    result->call_infos.push_back(function_name);
    result->bytecode_indices.push_back(result->bytecodes.size());
    result->bytecodes.push_back(std::move(packed));
    memory_profiler.Log("partition_retained", function_name.c_str());
  }

  if (shared_weights && aot_cache_dir.empty()) {
    memory_profiler.Log("bundle_pack_begin", soc_model);
    std::vector<litert::nvidia::TensorRtLlmHead> trtllm_heads(
        pending_bundle_entries.size());
    std::vector<litert::nvidia::TensorRtStepFeed> step_feeds(
        pending_bundle_entries.size());
    std::vector<litert::nvidia::TensorRtBundleEntry> bundle_entries;
    bundle_entries.reserve(pending_bundle_entries.size());
    for (size_t i = 0; i < pending_bundle_entries.size(); ++i) {
      bundle_entries.push_back(
          pending_bundle_entries[i].View(trtllm_heads[i], step_feeds[i]));
    }
    LITERT_ASSIGN_OR_RETURN(auto packed_bundle,
                            litert::nvidia::PackTensorRtSharedWeightBundle(
                                shared_weight_store.weights(), bundle_entries));
    total_bytecode_bytes = packed_bundle.size();
    result->bytecodes.push_back(std::move(packed_bundle));
    result->bytecode_indices.assign(bundle_entries.size(), 0);
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX packed shared-weight bundle: engines=%zu "
               "shared_weights=%zu logical_weight_bytes=%zu "
               "unique_weight_bytes=%zu saved_serialized_weight_bytes=%zu "
               "bytecode_bytes=%zu",
               bundle_entries.size(), shared_weight_store.weights().size(),
               shared_weight_store.logical_bytes(),
               shared_weight_store.unique_bytes(),
               shared_weight_store.logical_bytes() -
                   shared_weight_store.unique_bytes(),
               total_bytecode_bytes);
    memory_profiler.Log("bundle_pack_end", soc_model);
  }
  if (aot_artifacts_persisted) {
    LITERT_LOG(
        LITERT_INFO,
        "NVIDIA TensorRT-RTX AOT shards ready: modules=%zu "
        "artifact_bytes=%zu locator_bytes=%zu referenced_weight_bytes=%zu "
        "streamed=1",
        result->bytecodes.size(), total_bytecode_bytes, total_locator_bytes,
        total_shard_weight_bytes);
    memory_profiler.Log("aot_persist_end", soc_model);
  }

  if (!aot_cache_dir.empty() && !aot_artifacts_persisted) {
    memory_profiler.Log("aot_persist_begin", soc_model);
    LITERT_RETURN_IF_ERROR(
        PersistAotArtifacts(aot_cache_dir, result->bytecodes));
    memory_profiler.Log("aot_persist_end", soc_model);
  }
  if (!aot_cache_dir.empty() && aot_cache_key.has_value()) {
    litert::nvidia::TensorRtAotManifest manifest;
    manifest.cache_key = *aot_cache_key;
    manifest.locators = result->bytecodes;
    manifest.call_infos = result->call_infos;
    manifest.bytecode_indices.reserve(result->bytecode_indices.size());
    for (LiteRtParamIndex index : result->bytecode_indices) {
      if (index > std::numeric_limits<uint32_t>::max()) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      manifest.bytecode_indices.push_back(static_cast<uint32_t>(index));
    }
    LITERT_ASSIGN_OR_RETURN(auto packed_manifest,
                            litert::nvidia::PackTensorRtAotManifest(manifest));
    LITERT_RETURN_IF_ERROR(ReplaceSmallFileAtomically(
        aot_manifest_path, packed_manifest.data(), packed_manifest.size()));
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX published AOT index: bytes=%zu path=%s",
               packed_manifest.size(), aot_manifest_path.c_str());
    memory_profiler.Log("aot_index_published", soc_model);
  }

  if (!aot_cache_dir.empty() && EnvEnabled("LITERT_NVIDIA_TENSORRT_JIT_HANDLE",
                                           /*default_value=*/false)) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA TensorRT-RTX AOT artifacts supersede in-memory JIT "
               "handles so LiteRT can persist the rewritten model cache");
  } else if (EnvEnabled("LITERT_NVIDIA_TENSORRT_JIT_HANDLE",
                        /*default_value=*/false)) {
    result->jit_executables.reserve(result->bytecodes.size());
    for (const auto& bytecode : result->bytecodes) {
      result->jit_executables.push_back(
          {litert::nvidia::kTensorRtJitExecutableMagic,
           litert::nvidia::kTensorRtJitExecutableVersion,
           /*reserved=*/0, bytecode.data(),
           static_cast<uint64_t>(bytecode.size())});
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX exposing %zu in-memory JIT executable "
               "handle(s); bytecode will not be copied into the rewritten "
               "LiteRT FlatBuffer",
               result->jit_executables.size());
    memory_profiler.Log("jit_handles_ready", soc_model);
  }

  if (!aot_cache_dir.empty()) {
    // The modules are locators: LiteRT gets them padded, as from the index,
    // which has them as they were packed.
    for (auto& locator : result->bytecodes) {
      litert::nvidia::PadTensorRtAotLocator(locator);
    }
  }
  memory_profiler.Log("compile_end", soc_model);
  *compiled_result = result.release();
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  if (!compiler_plugin || !partitions || !compiled_result) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // Without helper subgraphs every subgraph is a partition.
  const litert::compiler::Model model(compiler_plugin->ctx, partitions);
  return CompileEntries(compiler_plugin, soc_model, partitions,
                        model.NumSubgraphs(), compiled_result);
}

LiteRtStatus LiteRtCompilerPluginRegisterAllTransformations(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtTransformation** transformations, LiteRtParamIndex* num_patterns) {
  if (!transformations || !num_patterns) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *transformations = nullptr;
  *num_patterns = 0;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(
    LiteRtApiVersion api_version, LiteRtCompilerPlugin compiler_plugin,
    LiteRtEnvironmentOptions env, LiteRtOptions options,
    const char* soc_model_name) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    LITERT_LOG(LITERT_ERROR,
               "LiteRT caller API version is newer than NVIDIA compiler "
               "plugin API version");
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  }
  if (soc_model_name != nullptr &&
      std::string(soc_model_name) != kPluginSocModel) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA TensorRT-RTX compiler accepts RTX CUDA targets; "
               "requested SoC model was %s",
               soc_model_name);
  }
  return kLiteRtStatusOk;
}

namespace {

// The partition function for a LiteRT runtime that passes the model
// (compiler_plugin_partition_v2): the same selection, made while the
// predicates over an op can read the decomposition of a composite
// (decomposition_source.h).
LiteRtStatus LiteRtCompilerPluginPartitionV2(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel model, LiteRtParamIndex subgraph_index,
    LiteRtOpList selected_ops) {
  if (!compiler_plugin || !model || !selected_ops) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!LITERT_ABI_HAS_API(compiler_plugin->ctx, /*req_major=*/1,
                          get_model_subgraph)) {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtSubgraph subgraph = nullptr;
  LITERT_RETURN_IF_ERROR(compiler_plugin->ctx->get_model_subgraph(
      model, subgraph_index, &subgraph));
  const litert::nvidia::ScopedDecompositionSource decompositions(model);
  const litert::nvidia::ScopedRegionSource regions(model);
  return LiteRtCompilerPluginPartition(compiler_plugin, soc_model, subgraph,
                                       selected_ops);
}

// The compile function for a LiteRT runtime that ships helper subgraphs with
// the partitions (compiler_plugin_compile_v2): `partitions` holds the
// `num_entry_subgraphs` partitions, then the subgraphs their ops refer to.
// One call per partition, none for a helper. No decomposition is published
// here (decomposition_source.h): a lowering reads of a composite what it
// reads when LiteRT has cleared its decomposition.
LiteRtStatus LiteRtCompilerPluginCompileV2(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtParamIndex num_entry_subgraphs,
    LiteRtCompiledResult* compiled_result) {
  if (!compiler_plugin || !partitions || !compiled_result) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const litert::compiler::Model model(compiler_plugin->ctx, partitions);
  if (num_entry_subgraphs > model.NumSubgraphs()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const litert::nvidia::ScopedRegionSource regions(partitions);
  return CompileEntries(compiler_plugin, soc_model, partitions,
                        num_entry_subgraphs, compiled_result);
}

// Whether the plugin tells LiteRT that it compiles partitions shipped with
// helper subgraphs. LiteRT then leaves the decompositions of the composites
// the plugin takes in place and lets it take ops that refer to another
// subgraph (the body of a scatter), which it otherwise keeps on the CPU,
// splitting the partition around each. The engines of a graph without such
// ops are the same either way. LITERT_NVIDIA_TENSORRT_COMPILE_V2=0 withholds
// the entry point.
bool HelperAwareCompileEnabled() {
  return EnvEnabled("LITERT_NVIDIA_TENSORRT_COMPILE_V2",
                    /*default_value=*/true);
}

// The interface table, with `compile_v2` as its helper-aware compile function
// or without one.
constexpr LiteRtCompilerPluginInterface_V1 MakeCompilerPluginInterface(
    LiteRtCompilerPluginCompileV2T compile_v2) {
  return {
      .abi_header = {
          .struct_size = sizeof(LiteRtCompilerPluginInterface_V1),
          .major_version = LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
          .minor_version = LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
          .reserved = 0,
      },
      .get_compiler_plugin_version = LiteRtGetCompilerPluginVersion,
      .get_compiler_plugin_soc_manufacturer =
          LiteRtGetCompilerPluginSocManufacturer,
      .create_compiler_plugin = LiteRtCreateCompilerPlugin,
      .destroy_compiler_plugin = LiteRtDestroyCompilerPlugin,
      .get_compiler_plugin_supported_hardware =
          LiteRtGetCompilerPluginSupportedHardware,
      .get_num_compiler_plugin_supported_models =
          LiteRtGetNumCompilerPluginSupportedSocModels,
      .get_compiler_plugin_supported_soc_model =
          LiteRtGetCompilerPluginSupportedSocModel,
      .compiler_plugin_partition = LiteRtCompilerPluginPartition,
      .compiler_plugin_compile = LiteRtCompilerPluginCompile,
      .destroy_compiled_result = LiteRtDestroyCompiledResult,
      .get_compiled_result_byte_code = LiteRtGetCompiledResultByteCode,
      .get_compiled_result_num_byte_code =
          LiteRtCompiledResultNumByteCodeModules,
      .get_compiled_result_call_info = LiteRtGetCompiledResultCallInfo,
      .get_num_compiled_result_calls = LiteRtGetNumCompiledResultCalls,
      .register_all_transformations =
          LiteRtCompilerPluginRegisterAllTransformations,
      .get_compiler_plugin_sdk_version = LiteRtGetCompilerPluginSDKVersion,
      .get_compiled_result_handle = nullptr,
      .check_compiler_compatibility =
          LiteRtCompilerPluginCheckCompilerCompatibility,
      .compiler_plugin_partition_v2 = LiteRtCompilerPluginPartitionV2,
      .compiler_plugin_compile_v2 = compile_v2,
  };
}

// The two tables LiteRtCompilerPluginQueryInterface hands out: constants, as
// the single table before them was.
const LiteRtCompilerPluginInterface_V1 kHelperAwareInterface =
    MakeCompilerPluginInterface(LiteRtCompilerPluginCompileV2);
const LiteRtCompilerPluginInterface_V1 kEntriesOnlyInterface =
    MakeCompilerPluginInterface(nullptr);

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtCompilerPluginQueryInterface(
    LiteRtCompilerPluginInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtCompilerPluginInterfaceBasic) {
      *out_interface = HelperAwareCompileEnabled() ? &kHelperAwareInterface
                                                   : &kEntriesOnlyInterface;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
