/* Copyright 2025 Google LLC.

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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_XNNPACK_CONVERSION_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_XNNPACK_CONVERSION_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/common_nnpack/conversion.h"
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

class XnnpackBuildContext;

// Base class for XNNPACK operations.
class XnnpackOperation : public graph::BackendExtension {
 public:
  internal::TypeId GetTypeId() const override {
    return internal::TypeId::Get<XnnpackOperation>();
  }
  // Converts the operation to XNNPACK.
  virtual absl::Status ToXnnpack(const graph::Operation& op,
                                 XnnpackBuildContext& ctx) const = 0;
};

// Query passed to `XnnPrepackedWeightLookup` describing the exact FC weight
// configuration `(weight, constant bias, input/output dtypes, 2-D dims)` so
// sentinels are only emitted when a matching packed entry exists in the active
// `xnn_weights_cache_t`.
struct XnnPrepackedWeightQuery {
  const graph::TensorInformation* weight = nullptr;
  const graph::TensorInformation* bias = nullptr;
  Type input_type = Type::kUnknown;
  Type output_type = Type::kUnknown;
  size_t rows = 0;
  size_t cols = 0;
  FusedActivation activation = FusedActivation::kActNone;
  bool asymmetric_quantize_inputs = false;
  FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault;
};

// Metadata returned by `XnnPrepackedWeightLookup` when the queried FC weight
// configuration is already cached inside the active `xnn_weights_cache_t`,
// allowing `XnnpackBuildContext::DefineFullyConnectedWeights` to define an
// FC-only XNNPACK subgraph tensor value without re-materializing evicted lazy
// buffers or recomputing CPU symmetric fallbacks.
struct XnnPrepackedWeightInfo {
  xnn_datatype defined_dtype = xnn_datatype_invalid;
  uint64_t content_hash = 0;
  uint64_t min_packed_bytes = 0;
  int32_t zero_point = 0;
  int quantized_dimension = 0;
  size_t block_size = 0;
  // Required cache-owned sentinel address passed to XNNPACK so sentinel
  // pointers never alias live `Buffer` objects or real tensor data addresses.
  const void* sentinel_ptr = nullptr;
};

using XnnPrepackedWeightLookup =
    absl::AnyInvocable<std::optional<XnnPrepackedWeightInfo>(
        const XnnPrepackedWeightQuery&) const>;

struct XnnpackBuildOptions {
  XnnPrepackedWeightLookup prepacked_weight_lookup;
};

// Context from `FullyConnectedOperation::ToXnnpack` needed to match a
// prepacked FC weight entry (`bias`, `input_type`, `output_type`, and op
// parameters).
struct XnnFcWeightContext {
  const graph::Tensor* bias = nullptr;
  Type input_type = Type::kUnknown;
  Type output_type = Type::kUnknown;
  bool input_is_quantized = false;
  bool output_is_quantized = false;
  FusedActivation activation = FusedActivation::kActNone;
  bool asymmetric_quantize_inputs = false;
  FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault;
};

class XnnpackBuildContext : public NnpackBuildContext {
 public:
  explicit XnnpackBuildContext(
      std::vector<TensorHandle> outputs,
      absl::flat_hash_map<graph::Tensor, uint32_t> external_ids = {},
      XnnpackBuildOptions options = {})
      : NnpackBuildContext(std::move(outputs), std::move(external_ids)),
        options_(std::move(options)) {}

  absl::string_view BackendName() const override { return "XNNPACK"; }
  uint32_t FlagExternalInput() const override {
    return XNN_VALUE_FLAG_EXTERNAL_INPUT;
  }
  uint32_t FlagExternalOutput() const override {
    return XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
  }

  xnn_subgraph_t subgraph() {
    return static_cast<XnnpackGraph&>(*graph_).GetSubgraph();
  }

  // Defines `tensor` and marks it as read at runtime (`xnn_setup_runtime_v2` /
  // `xnn_invoke_runtime`), so its backing buffer stays pinned after
  // `xnn_create_runtime_v4`.
  absl::StatusOr<uint32_t> DefineValue(const graph::Tensor& tensor) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t id,
                                NnpackBuildContext::DefineValue(tensor));
    static_cast<XnnpackGraph&>(*graph_).MarkRuntimeReadValue(id);
    return id;
  }

  // Defines a static weight or bias tensor that XNNPACK packs during
  // `xnn_create_runtime_v4` (e.g. FullyConnected or Conv2D weights/bias) and
  // does not read again during `xnn_setup_runtime_v2` or `xnn_invoke_runtime`.
  // Its host buffer can be released after `xnn_create_runtime_v4` unless
  // another op also defines the same tensor via `DefineValue`.
  absl::StatusOr<uint32_t> DefinePackedWeightValue(
      const graph::Tensor& tensor) {
    return NnpackBuildContext::DefineValue(tensor);
  }

  // Returns whether XNNPACK sees `tensor` as static data: it has a host buffer
  // and isn't an external output, which is defined without data.
  bool IsStaticConstant(const graph::Tensor& tensor) const {
    absl::StatusOr<const graph::TensorInformation&> info =
        graph::GetInfo(tensor);
    return info.ok() && info->buffer != nullptr &&
           !graph_->external_outputs().contains(tensor);
  }

  // How the consumer of a packed weight reads its data.
  enum class WeightRetention {
    // Only packed during `xnn_create_runtime_v4`, so the host data can be
    // released afterwards.
    kPackedOnly,
    // Also read during `xnn_setup_runtime_v2`, e.g. by an operator with
    // dynamic weights or bias, so the host data stays pinned.
    kRuntimeRead,
  };

  // Defines the weight input (`op.inputs[1]`) of a `FullyConnected` op.
  // Unlike `DefineValue`, permits the zero-rematerialization prepacked-weight
  // sentinel path when `options_.prepacked_weight_lookup` is set and the bias
  // (if any) is constant. Sentinel value IDs are tracked separately from
  // `graph_->tensor_index()` so non-FC consumers of the same `graph::Tensor` in
  // the same graph always materialize and receive real data.
  absl::StatusOr<uint32_t> DefineFullyConnectedWeights(
      const graph::Tensor& weights, const XnnFcWeightContext& fc_ctx = {});

  // Marks `weights` as also consumed by an ineligible FC (e.g. dynamic bias or
  // non-FP32 activation) or another weights-cache consumer (`BatchMatMul`,
  // `Transpose`, or conv/deconv) in this graph so pending FC promotion will not
  // promote a competing config for `weights`.
  void MarkFcWeightUsageAmbiguous(const graph::Tensor& weights);

  // Defines the constant int8 `weights` of a fully connected op, quantized per
  // tensor, as weights quantized per output channel (`xnn_datatype_qcint8`)
  // with the same scale and zero point for each channel: XNNPACK's fully
  // connected operator only takes channelwise quantized weights with a float
  // input. The value isn't shared with the other consumers of `weights`, which
  // keep the per-tensor quantized value.
  absl::StatusOr<uint32_t> DefinePerTensorQuantizedWeightsAsChannelwise(
      const graph::Tensor& weights,
      WeightRetention retention = WeightRetention::kPackedOnly);

  // Controls whether signed `Type::kI4` blockwise weights (`zero_point == 0`)
  // are biased to unsigned (`zero_point == 8`, `byte ^ 0x88`) for Arm64
  // KleidiAI `qp8_f32_qb4w` dispatch. Enabled by default on Arm64; tests on
  // other hosts may enable it explicitly via `ScopedForceBiasQb4wForTesting`.
  static bool ShouldBiasSignedQb4wToZeroPoint8();
  class ScopedForceBiasQb4wForTesting {
   public:
    explicit ScopedForceBiasQb4wForTesting(bool force);
    ScopedForceBiasQb4wForTesting(const ScopedForceBiasQb4wForTesting&) =
        delete;
    ScopedForceBiasQb4wForTesting& operator=(
        const ScopedForceBiasQb4wForTesting&) = delete;
    ~ScopedForceBiasQb4wForTesting();

   private:
    bool prev_ = false;
  };

  absl::flat_hash_map<uint32_t, uint32_t>& qdint8_cache() {
    return qdint8_cache_;
  }

 protected:
  absl::Status EnsureInitialized() override;
  std::unique_ptr<NnpackGraph> CreateEmptyGraph() override;
  absl::Status CreateSubgraph(size_t external_value_ids,
                              uint32_t flags) override;
  absl::Status DefineTensorValue(const graph::Tensor& tensor,
                                 NnpackValue& value) override;
  absl::Status DefineConstantTensor(Type datatype,
                                    absl::Span<const size_t> shape,
                                    const void* data, uint32_t* id) override;
  absl::Status LowerOp(const graph::Operation& op) override;

 private:
  struct FcSentinelKey {
    graph::Tensor weights;
    std::optional<graph::Tensor> bias;
    Type input_type = Type::kUnknown;
    Type output_type = Type::kUnknown;
    size_t rows = 0;
    size_t cols = 0;
    FusedActivation activation = FusedActivation::kActNone;
    bool asymmetric_quantize_inputs = false;
    FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault;

    friend bool operator==(const FcSentinelKey& lhs,
                           const FcSentinelKey& rhs) {
      return std::tie(lhs.weights, lhs.bias, lhs.input_type, lhs.output_type,
                      lhs.rows, lhs.cols, lhs.activation,
                      lhs.asymmetric_quantize_inputs, lhs.weights_format) ==
             std::tie(rhs.weights, rhs.bias, rhs.input_type, rhs.output_type,
                      rhs.rows, rhs.cols, rhs.activation,
                      rhs.asymmetric_quantize_inputs, rhs.weights_format);
    }
    template <typename H>
    friend H AbslHashValue(H h, const FcSentinelKey& k) {
      return H::combine(std::move(h), k.weights, k.bias, k.input_type,
                        k.output_type, k.rows, k.cols, k.activation,
                        k.asymmetric_quantize_inputs, k.weights_format);
    }
  };

  // Attempts to define an FC-only sentinel XNNPACK tensor value for an already
  // prepacked, evicted 2-D constant weight without inserting it into
  // `graph_->tensor_index()`. Returns `std::nullopt` when the weight is not
  // eligible (e.g., already materialized, cache miss, external, dynamic bias,
  // `[1, 1]` scalar, or `fp16` where `xnn_subgraph_optimize` may dereference
  // `value.data` before `weights_cache->look_up`).
  absl::StatusOr<std::optional<uint32_t>> TryDefinePrepackedFcSentinel(
      const graph::Tensor& weights, const XnnFcWeightContext& fc_ctx,
      const graph::TensorInformation* bias_info);
  void RecordMaterializedFcUsage(const graph::Tensor& weights,
                                 const XnnFcWeightContext& fc_ctx);
  // Returns shared placeholder `1.0f` scale buffers for sentinel FC weights
  // (required because XNNPACK's quantized tensor definition APIs validate and
  // read `count` scale entries before `weights_cache->look_up`).
  const float* GetDummyF32Scales(size_t count);
  const bf16_t* GetDummyBf16Scales(size_t count);

  absl::flat_hash_map<uint32_t, uint32_t> qdint8_cache_;
  XnnpackBuildOptions options_;
  absl::flat_hash_map<FcSentinelKey, uint32_t> fc_sentinel_ids_;
  absl::flat_hash_map<graph::Tensor, size_t> tensor_fingerprint_index_;
  absl::flat_hash_map<size_t, const float*> dummy_f32_scales_;
  absl::flat_hash_map<size_t, std::shared_ptr<const std::vector<bf16_t>>>
      dummy_bf16_scales_;
};

// Builds an XNNPACK graph from the given outputs.
absl::StatusOr<std::unique_ptr<XnnpackGraph>> BuildXnnpackGraph(
    std::vector<TensorHandle> outputs, XnnpackBuildOptions options = {});

// Callback invoked when an `XnnpackGraph` is prepared against an
// `xnn_weights_cache_t`, forwarding constant weight/bias fingerprints to the
// cache implementation (`cache_context == cache->context`).
using XnnConstantFingerprintSink = void (*)(
    void* cache_context, absl::Span<const XnnConstantFingerprint> fingerprints);

// Associates `sink` with `cache` so `NotifyXnnWeightsCacheConstantFingerprints`
// forwards constant tensor fingerprints to `sink(cache->context, ...)`.
// `cache` is used as a map key and must call
// `UnregisterXnnWeightsCacheFingerprintSink(cache)` before destruction; `sink`
// is a plain function pointer. Thread-safe (guarded by an internal mutex).
void RegisterXnnWeightsCacheFingerprintSink(xnn_weights_cache_t cache,
                                            XnnConstantFingerprintSink sink);

// Removes any fingerprint sink registered for `cache`. Safe to call with a null
// or unregistered `cache`. Thread-safe (guarded by an internal mutex).
void UnregisterXnnWeightsCacheFingerprintSink(xnn_weights_cache_t cache);

// Dispatches `fingerprints` to the sink registered for `cache` (if non-null and
// non-empty), releasing the registry mutex before invoking `sink`. Thread-safe.
void NotifyXnnWeightsCacheConstantFingerprints(
    xnn_weights_cache_t cache,
    absl::Span<const XnnConstantFingerprint> fingerprints);

// Callback invoked by `XnnpackRunner::CreateRuntime()` to register a refcounted
// derived-buffer alias (paired with `NotifyXnnWeightsCacheReleaseAliases`),
// kept separate from XNNPACK's internal `xnn_weights_cache_provider::alias_data`
// calls (e.g. `cvt_to_fp32`), which do not call release on teardown.
using XnnAliasAcquireSink = xnn_status (*)(void* cache_context, void* alias,
                                           void* original);

void RegisterXnnWeightsCacheAliasAcquireSink(xnn_weights_cache_t cache,
                                             XnnAliasAcquireSink sink);
void UnregisterXnnWeightsCacheAliasAcquireSink(xnn_weights_cache_t cache);
xnn_status NotifyXnnWeightsCacheAcquireAlias(xnn_weights_cache_t cache,
                                             void* alias, void* original);

// Callback invoked when an `XnnpackGraph` finishes runtime creation and is
// about to release transient aliased weight buffers (e.g. biased QB4W copies)
// so the cache implementation can drop stale alias entries.
using XnnAliasReleaseSink = void (*)(void* cache_context,
                                     absl::Span<const void* const> aliases);

void RegisterXnnWeightsCacheAliasReleaseSink(xnn_weights_cache_t cache,
                                             XnnAliasReleaseSink sink);
void UnregisterXnnWeightsCacheAliasReleaseSink(xnn_weights_cache_t cache);
void NotifyXnnWeightsCacheReleaseAliases(
    xnn_weights_cache_t cache, absl::Span<const void* const> aliases);

// Notifies the sink registered for `cache` with an empty span so per-thread
// pending fingerprint state scoped to `xnn_create_runtime_v4` can be cleared
// immediately when `CreateRuntime` exits. Thread-safe.
void ClearXnnWeightsCachePendingFingerprints(xnn_weights_cache_t cache);

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_XNNPACK_CONVERSION_H_
