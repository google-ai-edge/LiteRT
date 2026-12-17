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

#include "tensor/backends/xnnpack/conversion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/call_once.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/conversion.h"
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/xnnpack/dequantize.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/backends/xnnpack/utils.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/internal/tensor_hash.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {
namespace {

using ::litert::tensor::graph::hash_internal::ComputeConstantTensorHash;
using ::litert::tensor::graph::hash_internal::FnvMixSampledBytes;
using ::litert::tensor::graph::hash_internal::FnvMixScalar;
using ::litert::tensor::graph::hash_internal::kFnvOffsetBasis;

absl::once_flag g_xnn_init_once;
absl::NoDestructor<absl::Status> g_xnn_init_status(absl::OkStatus());

struct FingerprintSinkRegistry {
  absl::Mutex mu;
  absl::flat_hash_map<xnn_weights_cache_t, XnnConstantFingerprintSink> sinks
      ABSL_GUARDED_BY(mu);
  absl::flat_hash_map<xnn_weights_cache_t, XnnAliasAcquireSink>
      alias_acquire_sinks ABSL_GUARDED_BY(mu);
  absl::flat_hash_map<xnn_weights_cache_t, XnnAliasReleaseSink>
      alias_release_sinks ABSL_GUARDED_BY(mu);
};

FingerprintSinkRegistry& GetFingerprintSinkRegistry() {
  static absl::NoDestructor<FingerprintSinkRegistry> registry;
  return *registry;
}

XnnConstantFingerprintSink LookupFingerprintSink(xnn_weights_cache_t cache) {
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  auto it = reg.sinks.find(cache);
  return it != reg.sinks.end() ? it->second : nullptr;
}

bool IsSentinelEligibleActivation(const XnnFcWeightContext& fc_ctx) {
  return !fc_ctx.input_is_quantized && !fc_ctx.output_is_quantized &&
         fc_ctx.input_type == Type::kFP32 && fc_ctx.output_type == Type::kFP32;
}

size_t NextPow2AtLeast64(size_t n) {
  size_t cap = 64;
  while (cap < n && cap <= (std::numeric_limits<size_t>::max() >> 1)) {
    cap <<= 1;
  }
  return cap < n ? n : cap;
}

uint64_t ComputeMinPackedBytesForXnnType(xnn_datatype dtype,
                                         absl::Span<const size_t> dims) {
  uint64_t num_elems = 1;
  for (size_t d : dims) {
    if (d == 0) return 0;
    num_elems *= static_cast<uint64_t>(d);
  }
  switch (dtype) {
    case xnn_datatype_qcint2:
    case xnn_datatype_qint2:
      return (num_elems + 3) / 4;
    case xnn_datatype_qcint4:
    case xnn_datatype_qbint4:
    case xnn_datatype_qint4:
      return (num_elems + 1) / 2;
    case xnn_datatype_qcint8:
    case xnn_datatype_qint8:
    case xnn_datatype_quint8:
      return num_elems;
    case xnn_datatype_fp16:
    case xnn_datatype_bf16:
    case xnn_datatype_pfp16:
      return num_elems * 2;
    case xnn_datatype_fp32:
    case xnn_datatype_int32:
    case xnn_datatype_pfp32:
      return num_elems * 4;
    default:
      return 0;
  }
}

xnn_datatype GetXnnpackType(const NnpackValue& value) {
  switch (value.info.type) {
    case Type::kI2:
      if (value.info.quantization &&
          value.info.quantization->As<PerChannelAffineQuantization>().ok()) {
        return xnn_datatype_qcint2;
      }
      break;
    case Type::kI4:
    case Type::kU4:
      if (value.info.quantization) {
        if (value.info.quantization->As<PerChannelAffineQuantization>().ok()) {
          return xnn_datatype_qcint4;
        } else if (value.info.quantization->As<BlockwiseQuantization>().ok()) {
          return xnn_datatype_qbint4;
        }
      }
      break;
    case Type::kI8:
      if (value.info.quantization) {
        if (auto it =
                value.info.quantization->As<PerChannelAffineQuantization>();
            it.ok()) {
          return it->scales.size() > 1 ? xnn_datatype_qcint8
                                       : xnn_datatype_qint8;
        }
      }
      break;
    case Type::kFP16:
      return xnn_datatype_fp16;
    case Type::kBF16:
      return xnn_datatype_bf16;
    case Type::kI32:
      return xnn_datatype_int32;
    case Type::kFP32:
      return xnn_datatype_fp32;
    case Type::kUnknown:
    case Type::kBOOL:
    case Type::kI16:
    case Type::kI64:
    case Type::kU2:
    case Type::kU8:
    case Type::kU16:
    case Type::kU32:
    case Type::kU64:
    case Type::kFP64:
      break;
  }
  return xnn_datatype_invalid;
}

}  // namespace

absl::Status XnnpackBuildContext::EnsureInitialized() {
  absl::call_once(g_xnn_init_once, []() {
    *g_xnn_init_status =
        XnnStatusToAbsl(xnn_initialize(nullptr), "xnn_initialize");
  });
  return *g_xnn_init_status;
}

std::unique_ptr<NnpackGraph> XnnpackBuildContext::CreateEmptyGraph() {
  return std::make_unique<XnnpackGraph>();
}

absl::Status XnnpackBuildContext::CreateSubgraph(size_t external_value_ids,
                                                 uint32_t flags) {
  LRT_TENSOR_RETURN_IF_ERROR(static_cast<XnnpackGraph*>(graph_.get())
                                 ->ResetSubgraph(external_value_ids, flags));
  return absl::OkStatus();
}

namespace {

thread_local bool g_force_bias_qb4w_for_testing = false;

// True when `value` is backed by a tiny sentinel buffer (e.g. the 1-byte
// stubs attached by `SharedXnnpackState::AttachSentinelsForCachedWeights`)
// standing in for a constant weight whose packed data is already cached in the
// XNNPACK weights cache, so the full payload must never be read.
bool IsCachedWeightSentinelStub(const NnpackValue& value,
                                absl::Span<const size_t> dims) {
  if (value.data.data() == nullptr) return false;
  size_t bits = 0;
  switch (value.info.type) {
    case Type::kI2:
    case Type::kU2:
      bits = 2;
      break;
    case Type::kI4:
    case Type::kU4:
      bits = 4;
      break;
    case Type::kI8:
    case Type::kU8:
      bits = 8;
      break;
    case Type::kFP16:
    case Type::kBF16:
      bits = 16;
      break;
    case Type::kFP32:
    case Type::kI32:
      bits = 32;
      break;
    default:
      return false;
  }
  // Saturating byte count: a payload whose size overflows `size_t` cannot
  // exist, so saturating keeps any short buffer classified as a stub.
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  size_t num_elements = 1;
  for (size_t d : dims) {
    if (d != 0 && num_elements > kMax / d) return true;
    num_elements *= d;
  }
  size_t expected_bytes = 0;
  if (bits < 8) {
    const size_t per_byte = 8 / bits;
    expected_bytes = num_elements / per_byte + (num_elements % per_byte != 0);
  } else {
    const size_t bytes_per_element = bits / 8;
    if (num_elements > kMax / bytes_per_element) return true;
    expected_bytes = num_elements * bytes_per_element;
  }
  return value.data.size() < expected_bytes;
}

}  // namespace

bool XnnpackBuildContext::ShouldBiasSignedQb4wToZeroPoint8() {
#if defined(__aarch64__) || defined(_M_ARM64)
  // Arm64 KleidiAI `qp8_f32_qb4w` kernels require unsigned nibbles (`zp = 8`).
  return true;
#else
  // Avoid allocating a biased copy on non-Arm64 hosts unless forced in tests.
  return g_force_bias_qb4w_for_testing;
#endif
}

XnnpackBuildContext::ScopedForceBiasQb4wForTesting::
    ScopedForceBiasQb4wForTesting(bool force)
    : prev_(g_force_bias_qb4w_for_testing) {
  g_force_bias_qb4w_for_testing = force;
}

XnnpackBuildContext::ScopedForceBiasQb4wForTesting::
    ~ScopedForceBiasQb4wForTesting() {
  g_force_bias_qb4w_for_testing = prev_;
}

// XNNPACK's `xnn_define_channelwise_quantized_tensor_value_v3` and
// `xnn_define_blockwise_quantized_tensor_value_v2` validate non-null scale
// pointers and read `channels` / `block_count` scale entries during subgraph
// definition (before `xnn_create_runtime_v4` hits `weights_cache->look_up`).
// Shared power-of-2 placeholder buffers of `1.0f` satisfy that API contract for
// sentinel FC weights without re-materializing evicted lazy scale arrays.
const float* XnnpackBuildContext::GetDummyF32Scales(size_t count) {
  const size_t bucket = NextPow2AtLeast64(count);
  auto it = dummy_f32_scales_.find(bucket);
  if (it != dummy_f32_scales_.end()) {
    return it->second;
  }
  graph_->dequantized_buffers().emplace_back(bucket, 1.0f);
  const float* ptr = graph_->dequantized_buffers().back().data();
  dummy_f32_scales_.emplace(bucket, ptr);
  return ptr;
}

// BF16 counterpart of `GetDummyF32Scales` for blockwise `qbint4` sentinels.
const bf16_t* XnnpackBuildContext::GetDummyBf16Scales(size_t count) {
  const size_t bucket = NextPow2AtLeast64(count);
  auto it = dummy_bf16_scales_.find(bucket);
  if (it != dummy_bf16_scales_.end()) {
    return it->second->data();
  }
  auto vec = std::make_shared<std::vector<bf16_t>>(bucket, bf16_t(1.0f));
  const bf16_t* ptr = vec->data();
  graph_->bf16_scale_refs().push_back(vec);
  dummy_bf16_scales_.emplace(bucket, std::move(vec));
  return ptr;
}

absl::StatusOr<std::optional<uint32_t>>
XnnpackBuildContext::TryDefinePrepackedFcSentinel(
    const graph::Tensor& weights, const XnnFcWeightContext& fc_ctx,
    const graph::TensorInformation* bias_info) {
  if (options_.prepacked_weight_lookup == nullptr ||
      !IsSentinelEligibleActivation(fc_ctx) ||
      external_ids_.contains(weights) ||
      graph_->external_outputs().contains(weights)) {
    return std::nullopt;
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(weights));
  LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<graph::Operation> producer,
                              graph::GetProducer(weights));
  if (producer != nullptr || info.buffer == nullptr ||
      info.buffer->IsMaterialized() || info.shape.size() != 2 ||
      info.shape[0] <= 0 || info.shape[1] <= 0) {
    return std::nullopt;
  }
  // `xnn_subgraph_optimize_common_subgraphs` reads static `[1, 1]` scalar
  // `value.data` via `get_scalar_value_as_float` before
  // `weights_cache->look_up`, so `[1, 1]` weights must always materialize real
  // data.
  if (info.shape[0] == 1 && info.shape[1] == 1) {
    return std::nullopt;
  }

  const size_t dims[2] = {static_cast<size_t>(info.shape[0]),
                          static_cast<size_t>(info.shape[1])};
  XnnPrepackedWeightQuery query;
  query.weight = &info;
  query.bias = bias_info;
  query.input_type = fc_ctx.input_type;
  query.output_type = fc_ctx.output_type;
  query.rows = dims[0];
  query.cols = dims[1];
  query.activation = fc_ctx.activation;
  query.asymmetric_quantize_inputs = fc_ctx.asymmetric_quantize_inputs;
  query.weights_format = fc_ctx.weights_format;
  std::optional<XnnPrepackedWeightInfo> prepacked_opt =
      options_.prepacked_weight_lookup(query);
  if (!prepacked_opt.has_value() || prepacked_opt->content_hash == 0 ||
      prepacked_opt->sentinel_ptr == nullptr) {
    return std::nullopt;
  }
  const XnnPrepackedWeightInfo& prepacked = *prepacked_opt;

  const void* sentinel_ptr = prepacked.sentinel_ptr;
  xnn_subgraph_t sg = subgraph();
  NnpackValue value;
  value.info = info;
  bool defined = false;

  if (prepacked.defined_dtype == xnn_datatype_qcint8 ||
      prepacked.defined_dtype == xnn_datatype_qcint4) {
    const Type expected_type =
        prepacked.defined_dtype == xnn_datatype_qcint8 ? Type::kI8 : Type::kI4;
    bool quant_matches = false;
    if (info.type == expected_type && info.quantization != nullptr) {
      if (auto pcq = info.quantization->As<PerChannelAffineQuantization>();
          pcq.ok()) {
        quant_matches =
            pcq->quantized_dimension == prepacked.quantized_dimension;
      } else if (auto bwq = info.quantization->As<BlockwiseQuantization>();
                 bwq.ok() && expected_type == Type::kI8) {
        quant_matches =
            bwq->quantized_dimension == 0 && prepacked.quantized_dimension == 0;
      }
    }
    if (quant_matches && prepacked.quantized_dimension >= 0 &&
        static_cast<size_t>(prepacked.quantized_dimension) < 2) {
      const size_t channels = dims[prepacked.quantized_dimension];
      const float* dummy_scales = GetDummyF32Scales(channels);
      LRT_TENSOR_RETURN_IF_ERROR(
          xnn_define_channelwise_quantized_tensor_value_v3(
              sg, prepacked.defined_dtype, prepacked.zero_point, dummy_scales,
              /*num_dims=*/2, prepacked.quantized_dimension, dims, sentinel_ptr,
              XNN_INVALID_VALUE_ID, /*flags=*/0, &value.id,
              /*channelwise_zero_point=*/nullptr))
          << "Could not define prepacked channelwise tensor value.";
      defined = true;
    }
  } else if (prepacked.defined_dtype == xnn_datatype_qbint4) {
    bool quant_matches = false;
    if (info.type == Type::kI4 && info.quantization != nullptr) {
      if (auto bwq = info.quantization->As<BlockwiseQuantization>(); bwq.ok()) {
        quant_matches =
            bwq->quantized_dimension == 0 && bwq->block_size > 0 &&
            static_cast<size_t>(bwq->block_size) == prepacked.block_size;
      }
    }
    if (quant_matches && prepacked.quantized_dimension == 0 &&
        prepacked.block_size > 0 && dims[1] % prepacked.block_size == 0) {
      const size_t block_count = dims[0] * (dims[1] / prepacked.block_size);
      const bf16_t* dummy_scales = GetDummyBf16Scales(block_count);
      LRT_TENSOR_RETURN_IF_ERROR(xnn_define_blockwise_quantized_tensor_value_v2(
          sg, xnn_datatype_qbint4, prepacked.zero_point, dummy_scales,
          /*num_dims=*/2, prepacked.quantized_dimension, prepacked.block_size,
          dims, sentinel_ptr, XNN_INVALID_VALUE_ID,
          /*flags=*/0, xnn_datatype_bf16, &value.id))
          << "Could not define prepacked blockwise tensor value.";
      defined = true;
    }
  } else if (prepacked.defined_dtype == xnn_datatype_fp32 &&
             info.type == Type::kFP32 && info.quantization == nullptr) {
    // `xnn_datatype_fp16` is intentionally excluded: on CPUs without native
    // FP16 GEMM, `xnn_subgraph_fallback_from_fp16_to_fp32` dereferences
    // `value.data` during `xnn_subgraph_optimize` before
    // `weights_cache->look_up`.
    LRT_TENSOR_RETURN_IF_ERROR(xnn_define_tensor_value(
        sg, xnn_datatype_fp32, /*num_dims=*/2, dims, sentinel_ptr,
        XNN_INVALID_VALUE_ID, /*flags=*/0, &value.id))
        << "Could not define prepacked dense tensor value.";
    defined = true;
  }

  if (!defined) {
    return std::nullopt;
  }

  graph_->keep_alive_buffers().push_back(info.buffer);
  XnnConstantFingerprint fp;
  fp.data_ptr = sentinel_ptr;
  fp.source_buffer_id = info.buffer->id();
  fp.source_quantization_id =
      info.quantization != nullptr ? info.quantization->id() : 0;
  fp.tensor_name = info.name;
  fp.tensor_type = info.type;
  fp.has_deterministic_raw_hash = info.buffer->HasDeterministicRawHash();
  fp.rows = dims[0];
  fp.cols = dims[1];
  fp.content_hash = prepacked.content_hash;
  fp.min_packed_bytes = prepacked.min_packed_bytes;
  fp.defined_dtype = prepacked.defined_dtype;
  fp.zero_point = prepacked.zero_point;
  fp.quantized_dimension = prepacked.quantized_dimension;
  fp.block_size = prepacked.block_size;
  fp.is_sentinel = true;
  static_cast<XnnpackGraph*>(graph_.get())
      ->constant_fingerprints()
      .push_back(std::move(fp));
  // Intentionally omit `weights` from `graph_->mutable_tensor_index()`: any
  // non-FC consumer of the same `graph::Tensor` in this graph must go through
  // `DefineValue()` and materialize real data rather than sharing a sentinel.
  graph_->mutable_values().push_back(std::move(value));
  return graph_->mutable_values().back().id;
}

void XnnpackBuildContext::RecordMaterializedFcUsage(
    const graph::Tensor& weights, const XnnFcWeightContext& fc_ctx) {
  if (!IsSentinelEligibleActivation(fc_ctx)) return;
  auto w_it = tensor_fingerprint_index_.find(weights);
  if (w_it == tensor_fingerprint_index_.end()) return;
  auto& fps = static_cast<XnnpackGraph*>(graph_.get())->constant_fingerprints();
  if (w_it->second >= fps.size()) return;
  XnnConstantFingerprint fp = fps[w_it->second];
  if (fp.defined_dtype == xnn_datatype_invalid || fp.is_sentinel) return;
  XnnFcUsageInfo usage;
  usage.input_type = fc_ctx.input_type;
  usage.output_type = fc_ctx.output_type;
  usage.activation = fc_ctx.activation;
  usage.asymmetric_quantize_inputs = fc_ctx.asymmetric_quantize_inputs;
  usage.weights_format = fc_ctx.weights_format;
  if (fc_ctx.bias != nullptr) {
    auto b_it = tensor_fingerprint_index_.find(*fc_ctx.bias);
    if (b_it == tensor_fingerprint_index_.end() || b_it->second >= fps.size()) {
      return;
    }
    const XnnConstantFingerprint& b_fp = fps[b_it->second];
    usage.bias_data_ptr = b_fp.data_ptr;
    usage.bias_buffer_id = b_fp.source_buffer_id;
    usage.bias_quantization_id = b_fp.source_quantization_id;
    usage.bias_name = b_fp.tensor_name;
    usage.bias_type = b_fp.tensor_type;
    usage.bias_has_deterministic_raw_hash = b_fp.has_deterministic_raw_hash;
    usage.bias_content_hash = b_fp.content_hash;
    usage.bias_rows = b_fp.rows;
    usage.bias_cols = b_fp.cols;
  }
  fp.fc_usage = std::move(usage);
  fps.push_back(std::move(fp));
}

void XnnpackBuildContext::MarkFcWeightUsageAmbiguous(
    const graph::Tensor& weights) {
  auto w_it = tensor_fingerprint_index_.find(weights);
  if (w_it == tensor_fingerprint_index_.end()) return;
  auto& fps = static_cast<XnnpackGraph*>(graph_.get())->constant_fingerprints();
  if (w_it->second >= fps.size()) return;
  XnnConstantFingerprint fp = fps[w_it->second];
  if (fp.data_ptr == nullptr || fp.is_sentinel) return;
  fp.fc_usage = std::nullopt;
  fp.fc_usage_ambiguous = true;
  fps.push_back(std::move(fp));
}

absl::StatusOr<uint32_t> XnnpackBuildContext::DefineFullyConnectedWeights(
    const graph::Tensor& weights, const XnnFcWeightContext& fc_ctx) {
  // XNNPACK only packs the weights, and stops reading their host data, when
  // the weights and bias are both static.
  const bool weights_and_bias_static =
      IsStaticConstant(weights) &&
      (fc_ctx.bias == nullptr || IsStaticConstant(*fc_ctx.bias));
  const auto materialize_weights = [&]() -> absl::StatusOr<uint32_t> {
    return weights_and_bias_static ? DefinePackedWeightValue(weights)
                                   : DefineValue(weights);
  };
  if (!IsSentinelEligibleActivation(fc_ctx)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t id, materialize_weights());
    MarkFcWeightUsageAmbiguous(weights);
    return id;
  }
  const graph::TensorInformation* bias_info = nullptr;
  if (fc_ctx.bias != nullptr) {
    if (external_ids_.contains(*fc_ctx.bias) ||
        graph_->external_outputs().contains(*fc_ctx.bias)) {
      LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t id, DefineValue(weights));
      MarkFcWeightUsageAmbiguous(weights);
      return id;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<graph::Operation> bias_producer,
                                graph::GetProducer(*fc_ctx.bias));
    LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& bi,
                                graph::GetInfo(*fc_ctx.bias));
    if (bias_producer != nullptr || bi.buffer == nullptr) {
      LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t id, DefineValue(weights));
      MarkFcWeightUsageAmbiguous(weights);
      return id;
    }
    bias_info = &bi;
  }

  const auto& tensor_index = graph_->tensor_index();
  if (auto it = tensor_index.find(weights); it != tensor_index.end()) {
    RecordMaterializedFcUsage(weights, fc_ctx);
    return graph_->values()[it->second].id;
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(weights));
  const size_t rows =
      info.shape.size() == 2 && info.shape[0] > 0 ? info.shape[0] : 0;
  const size_t cols =
      info.shape.size() == 2 && info.shape[1] > 0 ? info.shape[1] : 0;
  FcSentinelKey key;
  key.weights = weights;
  if (fc_ctx.bias != nullptr) {
    key.bias = *fc_ctx.bias;
  }
  key.input_type = fc_ctx.input_type;
  key.output_type = fc_ctx.output_type;
  key.rows = rows;
  key.cols = cols;
  key.activation = fc_ctx.activation;
  key.asymmetric_quantize_inputs = fc_ctx.asymmetric_quantize_inputs;
  key.weights_format = fc_ctx.weights_format;
  if (auto it = fc_sentinel_ids_.find(key); it != fc_sentinel_ids_.end()) {
    return it->second;
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::optional<uint32_t> sentinel_id,
      TryDefinePrepackedFcSentinel(weights, fc_ctx, bias_info));
  if (sentinel_id.has_value()) {
    fc_sentinel_ids_.emplace(key, *sentinel_id);
    return *sentinel_id;
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t id, materialize_weights());
  RecordMaterializedFcUsage(weights, fc_ctx);
  return id;
}

absl::Status XnnpackBuildContext::DefineTensorValue(const graph::Tensor& tensor,
                                                    NnpackValue& value) {
  const auto& info = value.info;
  const bool is_external =
      (value.flags & (FlagExternalInput() | FlagExternalOutput())) != 0;

  std::vector<size_t> dims;
  dims.reserve(info.shape.size());
  for (int dim : info.shape) {
    if (dim < -1) {
      return absl::InvalidArgumentError(
          absl::StrCat(info.name, ": invalid negative tensor dimension ", dim));
    }
    dims.push_back(dim == -1 ? 0 : static_cast<size_t>(dim));
  }
  uint32_t external_id = is_external ? value.id : XNN_INVALID_VALUE_ID;
  xnn_subgraph_t sg = subgraph();

  if (info.buffer && !is_external) {
    value.data = info.buffer->Lock();
    graph_->keep_alive_buffers().push_back(info.buffer);
  }

  const void* data_ptr = value.data.data();
  xnn_datatype defined_dtype = GetXnnpackType(value);
  const bool is_non_scalar_2d = dims.size() == 2 && dims[0] > 0 &&
                                dims[1] > 0 && (dims[0] > 1 || dims[1] > 1);
  bool record_prepack_meta = false;
  int32_t fp_zero_point = 0;
  int fp_quantized_dim = 0;
  size_t fp_block_size = 0;
  bool used_dequantized_buffer = false;

  if (!info.quantization) {
    LRT_TENSOR_RETURN_IF_ERROR(xnn_define_tensor_value(
        sg, defined_dtype, dims.size(), dims.empty() ? nullptr : dims.data(),
        data_ptr, external_id, value.flags, &value.id))
        << "Could not define a new tensor value.";
    if (is_non_scalar_2d && defined_dtype == xnn_datatype_fp32) {
      record_prepack_meta = true;
    }
  } else if (auto maybe_pcq =
                 info.quantization->As<PerChannelAffineQuantization>();
             maybe_pcq.ok()) {
    const auto& pcq = maybe_pcq.value();
    // The per-channel scales of a channelwise XNNPACK value: `pcq.scales`, or
    // its single scale repeated for every channel.
    const auto channel_scales = [&]() -> absl::StatusOr<const float*> {
      if (pcq.quantized_dimension < 0 ||
          static_cast<size_t>(pcq.quantized_dimension) >= dims.size()) {
        return absl::InvalidArgumentError(
            absl::StrCat(info.name, ": invalid quantized dimension ",
                         pcq.quantized_dimension));
      }
      const size_t channels = dims[pcq.quantized_dimension];
      if (pcq.scales.size() == 1 && channels != 1) {
        graph_->dequantized_buffers().push_back(
            std::vector<float>(channels, pcq.scales[0]));
        used_dequantized_buffer = true;
        return graph_->dequantized_buffers().back().data();
      }
      if (pcq.scales.size() != channels) {
        return absl::InvalidArgumentError(absl::StrCat(
            info.name, ": per-channel scale count (", pcq.scales.size(),
            ") doesn't match the channel dimension size (", channels, ")"));
      }
      return pcq.scales.data();
    };
    if (info.type == Type::kI2) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const float* scales, channel_scales());
      const size_t channels = dims[pcq.quantized_dimension];
      const float* channelwise_zp_ptr = nullptr;
      if (!pcq.zero_points.IsSymmetric()) {
        LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<float> channelwise_zps,
                                    pcq.zero_points.CopyAs<float>(channels));
        graph_->dequantized_buffers().push_back(std::move(channelwise_zps));
        used_dequantized_buffer = true;
        channelwise_zp_ptr = graph_->dequantized_buffers().back().data();
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          xnn_define_channelwise_quantized_tensor_value_v3(
              sg, defined_dtype, /*zero_point=*/0, scales, dims.size(),
              pcq.quantized_dimension, dims.empty() ? nullptr : dims.data(),
              data_ptr, external_id, value.flags, &value.id,
              channelwise_zp_ptr))
          << "Could not define a new channelwise quantized int2 tensor value.";
    } else if (info.type == Type::kU4) {
      // Unsigned `[0, 15]` nibbles only match XNNPACK's `qcint4` with a kernel
      // zero point of 8: with `zero_point == 0`, XNNPACK reads the nibbles as
      // signed `[-8, 7]`.
      const absl::StatusOr<int32_t> u4_zp = pcq.zero_points.Scalar<int32_t>();
      if (!u4_zp.ok() || *u4_zp != 8) {
        return absl::UnimplementedError(absl::StrCat(
            info.name, info.name.empty() ? "" : ": ",
            "XNNPACK only supports per-channel kU4 weights with a uniform zero "
            "point of 8"));
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(const float* scales, channel_scales());
      LRT_TENSOR_RETURN_IF_ERROR(
          xnn_define_channelwise_quantized_tensor_value_v3(
              sg, defined_dtype, /*zero_point=*/8, scales, dims.size(),
              pcq.quantized_dimension, dims.empty() ? nullptr : dims.data(),
              data_ptr, external_id, value.flags, &value.id,
              /*channelwise_zero_point=*/nullptr))
          << "Could not define a new channelwise quantized uint4 tensor value.";
    } else if (const absl::StatusOr<int32_t> scalar_zp =
                   pcq.zero_points.Scalar<int32_t>();
               pcq.scales.size() == 1 && info.type != Type::kI4 &&
               info.type != Type::kU4 && scalar_zp.ok()) {
      // Single integer zero point (or symmetric). Non-integer float zero points
      // and per-channel zero points are dequantized below.
      LRT_TENSOR_RETURN_IF_ERROR(xnn_define_quantized_tensor_value(
          sg, defined_dtype, *scalar_zp, pcq.scales[0], dims.size(),
          dims.empty() ? nullptr : dims.data(), data_ptr, external_id,
          value.flags, &value.id))
          << "Could not define a new quantized tensor value.";
    } else {
      if (!pcq.zero_points.IsSymmetric()) {
        // XNNPACK's channelwise quantized values have no zero points, so only
        // constant weights can be run, by dequantizing them here.
        if (!info.buffer || is_external) {
          // Tensors computed by the graph, e.g. by a `Transpose`, are unnamed.
          return absl::UnimplementedError(absl::StrCat(
              info.name, info.name.empty() ? "" : ": ",
              "XNNPACK only supports per-channel zero points of constants"));
        }
        if (IsCachedWeightSentinelStub(value, dims)) {
          // Dequantizing reads the full payload, which a cached-weight stub
          // doesn't have; fail so the pass is rebuilt with real weights.
          return absl::FailedPreconditionError(absl::StrCat(
              info.name, ": cannot dequantize a cached weight stub"));
        }
        LRT_TENSOR_ASSIGN_OR_RETURN(
            std::vector<float> f32_data,
            DequantizeConstantTensor(
                info, absl::MakeSpan(value.data.data(), value.data.size())));
        graph_->dequantized_buffers().push_back(std::move(f32_data));
        used_dequantized_buffer = true;
        data_ptr = graph_->dequantized_buffers().back().data();
        defined_dtype = xnn_datatype_fp32;
        LRT_TENSOR_RETURN_IF_ERROR(xnn_define_tensor_value(
            sg, xnn_datatype_fp32, dims.size(),
            dims.empty() ? nullptr : dims.data(), data_ptr, external_id,
            value.flags, &value.id))
            << "Could not define a new tensor value after dequantization.";
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(const float* scales, channel_scales());
        LRT_TENSOR_RETURN_IF_ERROR(
            xnn_define_channelwise_quantized_tensor_value_v3(
                sg, defined_dtype, /*zero_point=*/0, scales, dims.size(),
                pcq.quantized_dimension, dims.empty() ? nullptr : dims.data(),
                data_ptr, external_id, value.flags, &value.id,
                /*channelwise_zero_point=*/nullptr))
            << "Could not define a new channelwise quantized tensor value.";
        if (is_non_scalar_2d && (defined_dtype == xnn_datatype_qcint8 ||
                                 defined_dtype == xnn_datatype_qcint4)) {
          record_prepack_meta = true;
          fp_zero_point = 0;
          fp_quantized_dim = pcq.quantized_dimension;
        }
      }
    }
  } else if (auto maybe_bwq = info.quantization->As<BlockwiseQuantization>();
             maybe_bwq.ok()) {
    const auto& bwq = maybe_bwq.value();
    if (dims.size() < 2) {
      return absl::InvalidArgumentError(absl::StrCat(
          info.name,
          ": blockwise quantized tensor requires at least 2 dimensions"));
    }
    if (bwq.block_size == 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          info.name, ": blockwise quantized tensor block_size must be > 0"));
    }
    const size_t expected_block_count = dims[0] * dims[1] / bwq.block_size;
    // Cached weight sentinel stubs leave their block scales empty: the packed
    // weight is resolved from the weights cache without reading scales.
    // Unmaterialized lazy quantizations also have empty scales but are not
    // stubs.
    const bool is_cached_stub = !is_external &&
                                IsCachedWeightSentinelStub(value, dims) &&
                                bwq.IsMaterialized() && bwq.scales.empty();
    if (!is_cached_stub) {
      bwq.EnsureMaterialized();
      if (bwq.scales.size() < expected_block_count) {
        return absl::InvalidArgumentError(absl::StrCat(
            info.name, ": blockwise scale count (", bwq.scales.size(),
            ") is smaller than block_count (", expected_block_count, ")"));
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          bwq.zero_points.Validate<float>(bwq.scales.size()));
    }
    const absl::StatusOr<int32_t> uniform_zp =
        bwq.zero_points.Scalar<int32_t>();
    // Stubs of affine blockwise INT4 weights (non-uniform float zero points)
    // carry a 1-element `1.0f` float zero-point marker (uniform zero points are
    // kept as is). Their cold pass used the symmetric CPU fallback below, so
    // they define the same symmetric `qbint4` value with the fallback's zero
    // point (8 when nibbles are biased for KleidiAI, else 0; XNNPACK only
    // accepts 0 or 8 for `qbint4`).
    const bool is_affine_i4_cached_stub =
        is_cached_stub && info.type == Type::kI4 &&
        !bwq.zero_points.IsSymmetric() && bwq.zero_points.Data<float>().ok() &&
        uniform_zp.ok() && *uniform_zp == 1;
    // XNNPACK's `xnn_define_blockwise_quantized_tensor_value_v2` only accepts a
    // single scalar `int32_t zero_point` (no per-block affine zero points) and
    // does not support blockwise INT8 (`Q8_0`), so XNNPACK converts `Q8_0` to
    // per-channel symmetric `qcint8` and `Q4_1`/`Q4_K` to symmetric `qbint4`
    // via `GetOrCreateCpuSymmetricFallback`. For native per-block affine zero
    // points on CPU without symmetric re-quantization, prefer the YNNPACK
    // backend.
    if (info.type == Type::kI8) {
      // Other layouts are unsupported rather than invalid.
      if (dims.size() != 2 || value.data.data() == nullptr ||
          bwq.quantized_dimension != 0 ||
          dims[1] % static_cast<size_t>(bwq.block_size) != 0) {
        return absl::UnimplementedError(absl::StrCat(
            info.name,
            ": XNNPACK only supports blockwise INT8 tensors as 2D constant "
            "weights quantized along dimension 0"));
      }
      const float* scales_ptr = nullptr;
      defined_dtype = xnn_datatype_qcint8;
      if (is_cached_stub) {
        // Cached weight sentinel stub: the packed per-channel fallback is
        // resolved by name from the weights cache (XNNPACK's cache key does
        // not cover kernel scales), so skip rebuilding the lossy fallback and
        // pass pointer-stable positive dummy scales to pass validation.
        struct StubUnitScales {
          absl::Mutex mu;
          std::vector<std::unique_ptr<std::vector<float>>> buffers
              ABSL_GUARDED_BY(mu);
        };
        static absl::NoDestructor<StubUnitScales> stub_unit_scales;
        absl::MutexLock lock(stub_unit_scales->mu);
        if (stub_unit_scales->buffers.empty() ||
            stub_unit_scales->buffers.back()->size() < dims[0]) {
          stub_unit_scales->buffers.push_back(
              std::make_unique<std::vector<float>>(dims[0], 1.0f));
        }
        scales_ptr = stub_unit_scales->buffers.back()->data();
      } else {
        // TODO(b/577601974): Remove this transitional lossy fallback once the
        // lossless YNNPACK blockwise backend lands (cl/1014238277).
        ABSL_LOG_FIRST_N(WARNING, 1)
            << "XNNPACK does not natively support blockwise INT8 weights; "
               "re-quantizing '"
            << info.name
            << "' to per-channel INT8 via lossy CPU symmetric fallback.";
        LRT_TENSOR_ASSIGN_OR_RETURN(
            auto fallback,
            bwq.GetOrCreateCpuSymmetricFallback(
                Type::kI8, static_cast<int>(dims[0]), static_cast<int>(dims[1]),
                value.data.data(), value.data.size()));
        scales_ptr = fallback->scales.data();
        data_ptr = fallback->data->data();
        // Resolve the fallback kernel to the source weight (and its name) in
        // the weights cache so later passes can use bufferless stubs for it.
        static_cast<XnnpackGraph*>(graph_.get())
            ->weight_aliases()
            .emplace_back(data_ptr, value.data.data());
        graph_->cpu_fallback_refs().push_back(std::move(fallback));
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          xnn_define_channelwise_quantized_tensor_value_v3(
              sg, defined_dtype, /*zero_point=*/0, scales_ptr, dims.size(),
              /*channel_dim=*/0, dims.data(), data_ptr, external_id,
              value.flags, &value.id, /*channelwise_zero_point=*/nullptr))
          << "Could not define channelwise fallback tensor for blockwise INT8.";
      if (is_non_scalar_2d) {
        record_prepack_meta = true;
        fp_zero_point = 0;
        fp_quantized_dim = 0;
      }
    } else if (info.type == Type::kI4 &&
               (bwq.HasCachedCpuSymmetricFallback() ||
                (bwq.zero_points.Data<float>().ok() && !uniform_zp.ok()))) {
      if (dims.size() != 2 || value.data.data() == nullptr ||
          bwq.quantized_dimension != 0 ||
          dims[1] % static_cast<size_t>(bwq.block_size) != 0) {
        return absl::UnimplementedError(absl::StrCat(
            info.name,
            ": XNNPACK only supports affine blockwise INT4 tensors as 2D "
            "constant weights quantized along dimension 0"));
      }
      // TODO(b/577601974): Remove this transitional lossy fallback once the
      // lossless YNNPACK blockwise backend lands (cl/1014238277).
      ABSL_LOG_FIRST_N(WARNING, 1)
          << "XNNPACK does not natively support affine blockwise INT4 "
             "zero-points; re-quantizing '"
          << info.name
          << "' to symmetric Q4_0 via lossy CPU symmetric fallback.";
      LRT_TENSOR_ASSIGN_OR_RETURN(
          auto fallback,
          bwq.GetOrCreateCpuSymmetricFallback(
              Type::kI4, static_cast<int>(dims[0]), static_cast<int>(dims[1]),
              value.data.data(), value.data.size()));
      const void* scale_ptr = fallback->bf16_scales->data();
      // Alias the fallback bytes to the source weight so the packed weight
      // keeps the tensor's name in the weight cache.
      const void* const raw_data_ptr = value.data.data();
      data_ptr = fallback->data->data();
      if (!is_external && raw_data_ptr != nullptr) {
        static_cast<XnnpackGraph*>(graph_.get())
            ->weight_aliases()
            .emplace_back(data_ptr, raw_data_ptr);
      }
      const size_t fallback_bytes = fallback->data->size();
      defined_dtype = xnn_datatype_qbint4;
      graph_->cpu_fallback_refs().push_back(std::move(fallback));
      // Bias the symmetric fallback like other signed `qbint4` weights below,
      // so cold passes, symmetric (all-zero `dmin`) weights, and warm-cache
      // stubs of the same tensor all use the same XNNPACK zero point.
      int32_t fallback_zero_point = 0;
      XnnpackGraph::BiasedQb4wBuffer* fallback_biased = nullptr;
      if (ShouldBiasSignedQb4wToZeroPoint8() && !is_external) {
        auto* xnn_graph = static_cast<XnnpackGraph*>(graph_.get());
        const auto* src_bytes = static_cast<const uint8_t*>(data_ptr);
        xnn_graph->biased_qb4w_buffers().push_back({});
        fallback_biased = &xnn_graph->biased_qb4w_buffers().back();
        fallback_biased->data.resize(fallback_bytes);
        uint8_t* dst_bytes = fallback_biased->data.data();
        for (size_t i = 0; i < fallback_bytes; ++i) {
          dst_bytes[i] = src_bytes[i] ^ uint8_t{0x88};
        }
        xnn_graph->weight_aliases().emplace_back(
            dst_bytes, raw_data_ptr != nullptr ? raw_data_ptr : data_ptr);
        data_ptr = dst_bytes;
        fallback_zero_point = 8;
      }
      LRT_TENSOR_RETURN_IF_ERROR(xnn_define_blockwise_quantized_tensor_value_v2(
          sg, defined_dtype, fallback_zero_point, scale_ptr, dims.size(),
          bwq.quantized_dimension, bwq.block_size, dims.data(), data_ptr,
          external_id, value.flags, xnn_datatype_bf16, &value.id))
          << "Could not define symmetric blockwise INT4 fallback tensor.";
      if (is_non_scalar_2d) {
        record_prepack_meta = true;
        fp_zero_point = fallback_zero_point;
        fp_quantized_dim = bwq.quantized_dimension;
        fp_block_size = bwq.block_size;
      }
      if (fallback_biased != nullptr) {
        fallback_biased->value_id = value.id;
      }
    } else {
      if (!bwq.zero_points.IsUniform()) {
        return absl::UnimplementedError(absl::StrCat(
            info.name,
            ": XNNPACK doesn't support blockwise quantization with different "
            "zero points"));
      }
      if (info.type == Type::kU4 && (!uniform_zp.ok() || *uniform_zp != 8)) {
        // `qbint4` reads nibbles as signed `[-8, 7]` unless `zero_point == 8`.
        return absl::UnimplementedError(absl::StrCat(
            info.name, info.name.empty() ? "" : ": ",
            "XNNPACK only supports blockwise kU4 weights with a zero point of "
            "8"));
      }
      if (!uniform_zp.ok()) {
        return uniform_zp.status();
      }
      const int32_t zero_point = is_affine_i4_cached_stub ? 0 : *uniform_zp;
      int32_t xnn_zero_point = zero_point;
      XnnpackGraph::BiasedQb4wBuffer* biased_entry = nullptr;
      if (is_affine_i4_cached_stub) {
        // Matches the (possibly biased) symmetric CPU fallback above.
        xnn_zero_point = ShouldBiasSignedQb4wToZeroPoint8() ? 8 : 0;
      } else if (ShouldBiasSignedQb4wToZeroPoint8() && info.type == Type::kI4 &&
                 zero_point == 0 && data_ptr != nullptr && !is_external &&
                 IsCachedWeightSentinelStub(value, dims)) {
        // Cached weight sentinel stub: skip allocating and biasing the full
        // weight buffer while preserving `zero_point == 8` so XNNPACK computes
        // the exact same cache key and resolves the packed entry via `LookUp`.
        xnn_zero_point = 8;
      } else if (ShouldBiasSignedQb4wToZeroPoint8() && info.type == Type::kI4 &&
                 zero_point == 0 && data_ptr != nullptr && !is_external) {
        // Convert signed 4-bit nibbles `[-8, 7]` (`zero_point = 0`) to unsigned
        // `[0, 15]` (`zero_point = 8`) via `byte ^ 0x88` so XNNPACK can
        // dispatch Arm64 KleidiAI `qp8_f32_qb4w` kernels (which require
        // `zero_point == 8`) while remaining bit-exact on all platforms.
        auto* xnn_graph = static_cast<XnnpackGraph*>(graph_.get());
        const auto* src_bytes = static_cast<const uint8_t*>(data_ptr);
        const size_t num_bytes = value.data.size();
        xnn_graph->biased_qb4w_buffers().push_back({});
        biased_entry = &xnn_graph->biased_qb4w_buffers().back();
        biased_entry->data.resize(num_bytes);
        uint8_t* dst_bytes = biased_entry->data.data();
        for (size_t i = 0; i < num_bytes; ++i) {
          dst_bytes[i] = src_bytes[i] ^ uint8_t { 0x88 };
        }
        xnn_graph->weight_aliases().emplace_back(dst_bytes, data_ptr);
        data_ptr = dst_bytes;
        xnn_zero_point = 8;
      }
      const void* scale_ptr = nullptr;
      if (is_cached_stub) {
        // XNNPACK validates that scales are >= 0.0f in
        // `xnn_define_blockwise_quantized_tensor_value_v2` before resolving the
        // packed weight from `SharedXnnpackState::LookUp` without reading scale
        // values. Allocate via `std::calloc` so large buffers are backed by
        // untouched zero pages (~0 physical RSS) and avoid scale conversion.
        struct FreeDeleter {
          void operator()(uint16_t* p) const { std::free(p); }
        };
        static absl::Mutex* const kStubScalesMu = new absl::Mutex();
        static auto* const kStubZeroBuffers =
            new std::vector<
                std::pair<size_t, std::unique_ptr<uint16_t[], FreeDeleter>>>();
        absl::MutexLock lock(*kStubScalesMu);
        if (kStubZeroBuffers->empty() ||
            kStubZeroBuffers->back().first < expected_block_count) {
          const size_t alloc_count = std::max<size_t>(1, expected_block_count);
          std::unique_ptr<uint16_t[], FreeDeleter> buf(
              static_cast<uint16_t*>(
                  std::calloc(alloc_count, sizeof(uint16_t))));
          if (buf == nullptr) {
            return absl::ResourceExhaustedError(
                "Failed to allocate zero BF16 scale stub buffer.");
          }
          kStubZeroBuffers->emplace_back(expected_block_count, std::move(buf));
        }
        scale_ptr = kStubZeroBuffers->back().second.get();
      } else {
        std::shared_ptr<const std::vector<bf16_t>> bf16_scales =
            bwq.GetOrCreateBf16Scales();
        scale_ptr = bf16_scales->data();
        graph_->bf16_scale_refs().push_back(std::move(bf16_scales));
      }
      LRT_TENSOR_RETURN_IF_ERROR(xnn_define_blockwise_quantized_tensor_value_v2(
          sg, defined_dtype, xnn_zero_point, scale_ptr, dims.size(),
          bwq.quantized_dimension, bwq.block_size,
          dims.empty() ? nullptr : dims.data(), data_ptr, external_id,
          value.flags, xnn_datatype_bf16, &value.id))
          << "Could not define a new blockwise quantized tensor value.";
      if (biased_entry != nullptr) {
        biased_entry->value_id = value.id;
      }
      if (is_non_scalar_2d && defined_dtype == xnn_datatype_qbint4 &&
          bwq.quantized_dimension == 0) {
        record_prepack_meta = true;
        fp_zero_point = xnn_zero_point;
        fp_quantized_dim = bwq.quantized_dimension;
        fp_block_size = bwq.block_size;
      }
    }
  } else {
    return absl::UnimplementedError("Unsupported quantization type.");
  }

  // Sentinel stubs carry no weight content, so they must not register content
  // fingerprints (which would clobber the real weight's fingerprint); they
  // resolve their packed entry by name via weight aliases instead.
  if (!is_external && data_ptr != nullptr &&
      !IsCachedWeightSentinelStub(value, dims)) {
    auto& fps =
        static_cast<XnnpackGraph*>(graph_.get())->constant_fingerprints();
    tensor_fingerprint_index_[tensor] = fps.size();
    XnnConstantFingerprint fp;
    fp.data_ptr = data_ptr;
    fp.source_buffer_id = info.buffer != nullptr ? info.buffer->id() : 0;
    fp.source_quantization_id =
        info.quantization != nullptr ? info.quantization->id() : 0;
    fp.tensor_name = info.name;
    fp.tensor_type = info.type;
    fp.has_deterministic_raw_hash =
        info.buffer != nullptr && info.buffer->HasDeterministicRawHash();
    fp.rows = !dims.empty() ? dims[0] : 0;
    fp.cols = dims.size() >= 2 ? dims[1] : 0;
    fp.content_hash =
        ComputeConstantTensorHash(info, value.data.data(), value.data.size());
    fp.min_packed_bytes = ComputeMinPackedBytesForXnnType(defined_dtype, dims);
    fp.defined_dtype =
        record_prepack_meta ? defined_dtype : xnn_datatype_invalid;
    fp.zero_point = fp_zero_point;
    fp.quantized_dimension = fp_quantized_dim;
    fp.block_size = fp_block_size;
    fps.push_back(std::move(fp));
  }
  if (used_dequantized_buffer) {
    static_cast<XnnpackGraph&>(*graph_).MarkDequantizedValue(value.id);
  }
  return absl::OkStatus();
}

absl::StatusOr<uint32_t>
XnnpackBuildContext::DefinePerTensorQuantizedWeightsAsChannelwise(
    const graph::Tensor& weights, const WeightRetention retention) {
  const bool packed_only = retention == WeightRetention::kPackedOnly;
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(weights));
  NnpackValue value;
  value.info = info;
  if (value.info.quantization == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat(info.name, ": missing quantization parameters"));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const PerChannelAffineQuantization& pcq,
      value.info.quantization->As<const PerChannelAffineQuantization>());
  if (pcq.scales.size() != 1 || value.info.shape.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        info.name, ": expected per-tensor quantized weights with a rank > 0"));
  }
  if (value.info.type != Type::kI8) {
    return absl::InvalidArgumentError(
        absl::StrCat(info.name, ": expected int8 weights"));
  }
  LRT_TENSOR_RETURN_IF_ERROR(
      pcq.zero_points.Validate<int32_t>(pcq.scales.size()));
  LRT_TENSOR_ASSIGN_OR_RETURN(const int32_t zero_point,
                              pcq.zero_points.Scalar<int32_t>());
  if (value.info.buffer == nullptr) {
    return absl::UnimplementedError(absl::StrCat(
        info.name,
        ": XNNPACK only supports per-tensor quantized constant weights"));
  }

  if (absl::c_any_of(value.info.shape, [](int32_t v) { return v < 0; })) {
    return absl::InvalidArgumentError(absl::StrCat(
        info.name,
        ": negative dimensions are not supported in constant weights."));
  }
  std::vector<size_t> dims(value.info.shape.begin(), value.info.shape.end());
  value.data = value.info.buffer->Lock();
  graph_->keep_alive_buffers().push_back(value.info.buffer);
  graph_->dequantized_buffers().emplace_back(dims[0], pcq.scales[0]);
  const float* scales = graph_->dequantized_buffers().back().data();
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_channelwise_quantized_tensor_value_v3(
      subgraph(), xnn_datatype_qcint8, zero_point, scales, dims.size(),
      /*channel_dim=*/0, dims.data(), value.data.data(), XNN_INVALID_VALUE_ID,
      /*flags=*/0, &value.id, /*channelwise_zero_point=*/nullptr))
      << "Could not define per-tensor quantized weights as channelwise "
         "quantized weights.";
  // As in `DefineTensorValue`, cached-weight sentinel stubs have no content to
  // fingerprint; they resolve their packed entry by name.
  if (value.data.data() != nullptr &&
      !IsCachedWeightSentinelStub(value, dims)) {
    XnnConstantFingerprint fp;
    fp.data_ptr = value.data.data();
    fp.source_buffer_id =
        value.info.buffer != nullptr ? value.info.buffer->id() : 0;
    fp.source_quantization_id =
        value.info.quantization != nullptr ? value.info.quantization->id() : 0;
    fp.tensor_name = value.info.name;
    fp.tensor_type = value.info.type;
    fp.has_deterministic_raw_hash =
        value.info.buffer != nullptr &&
        value.info.buffer->HasDeterministicRawHash();
    fp.rows = !dims.empty() ? dims[0] : 0;
    fp.cols = dims.size() >= 2 ? dims[1] : 0;
    fp.content_hash = ComputeConstantTensorHash(value.info, value.data.data(),
                                                value.data.size());
    fp.min_packed_bytes =
        ComputeMinPackedBytesForXnnType(xnn_datatype_qcint8, dims);
    fp.fc_usage_ambiguous = true;
    static_cast<XnnpackGraph*>(graph_.get())
        ->constant_fingerprints()
        .push_back(std::move(fp));
  }
  auto& xnn_graph = static_cast<XnnpackGraph&>(*graph_);
  xnn_graph.MarkDequantizedValue(value.id);
  if (!packed_only) {
    xnn_graph.MarkRuntimeReadValue(value.id);
  }
  // The value isn't in the tensor index: the other consumers of `weights` get
  // the per-tensor quantized value.
  value.packed_only = packed_only;
  graph_->mutable_values().push_back(std::move(value));
  return graph_->mutable_values().back().id;
}

absl::Status XnnpackBuildContext::DefineConstantTensor(
    Type datatype, absl::Span<const size_t> shape, const void* data,
    uint32_t* id) {
  xnn_datatype xnn_type = xnn_datatype_invalid;
  switch (datatype) {
    case Type::kFP32:
      xnn_type = xnn_datatype_fp32;
      break;
    case Type::kFP16:
      xnn_type = xnn_datatype_fp16;
      break;
    case Type::kI32:
      xnn_type = xnn_datatype_int32;
      break;
    case Type::kI8:
      xnn_type = xnn_datatype_qint8;
      break;
    default:
      return absl::InvalidArgumentError("Unsupported constant datatype");
  }

  LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(
      xnn_define_tensor_value(subgraph(), xnn_type, shape.size(),
                              shape.empty() ? nullptr : shape.data(), data,
                              XNN_INVALID_VALUE_ID, /*flags=*/0, id),
      "xnn_define_tensor_value"));
  if (data != nullptr) {
    const uint64_t raw_bytes = ComputeMinPackedBytesForXnnType(xnn_type, shape);
    uint64_t h = kFnvOffsetBasis;
    FnvMixScalar(&h, static_cast<int32_t>(datatype));
    FnvMixScalar(&h, static_cast<uint64_t>(shape.size()));
    for (size_t dim : shape) {
      FnvMixScalar(&h, static_cast<int64_t>(dim));
    }
    FnvMixSampledBytes(&h, static_cast<const std::byte*>(data),
                       static_cast<size_t>(raw_bytes));
    static_cast<XnnpackGraph*>(graph_.get())
        ->constant_fingerprints()
        .push_back(XnnConstantFingerprint{
            .data_ptr = data,
            .content_hash = h == 0 ? 1ULL : h,
            .min_packed_bytes = raw_bytes,
        });
  }
  return absl::OkStatus();
}

void RegisterXnnWeightsCacheFingerprintSink(xnn_weights_cache_t cache,
                                            XnnConstantFingerprintSink sink) {
  if (cache == nullptr || sink == nullptr) return;
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  reg.sinks[cache] = sink;
}

void UnregisterXnnWeightsCacheFingerprintSink(xnn_weights_cache_t cache) {
  if (cache == nullptr) return;
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  reg.sinks.erase(cache);
}

void NotifyXnnWeightsCacheConstantFingerprints(
    xnn_weights_cache_t cache,
    absl::Span<const XnnConstantFingerprint> fingerprints) {
  if (cache == nullptr || fingerprints.empty()) return;
  if (XnnConstantFingerprintSink sink = LookupFingerprintSink(cache);
      sink != nullptr) {
    sink(cache->context, fingerprints);
  }
}

void RegisterXnnWeightsCacheAliasAcquireSink(xnn_weights_cache_t cache,
                                             XnnAliasAcquireSink sink) {
  if (cache == nullptr || sink == nullptr) return;
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  reg.alias_acquire_sinks[cache] = sink;
}

void UnregisterXnnWeightsCacheAliasAcquireSink(xnn_weights_cache_t cache) {
  if (cache == nullptr) return;
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  reg.alias_acquire_sinks.erase(cache);
}

xnn_status NotifyXnnWeightsCacheAcquireAlias(xnn_weights_cache_t cache,
                                             void* alias, void* original) {
  if (cache == nullptr) return xnn_status_success;
  XnnAliasAcquireSink sink = nullptr;
  {
    FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
    absl::MutexLock lock(reg.mu);
    auto it = reg.alias_acquire_sinks.find(cache);
    if (it != reg.alias_acquire_sinks.end()) {
      sink = it->second;
    }
  }
  if (sink != nullptr) {
    return sink(cache->context, alias, original);
  }
  if (cache->alias_data != nullptr) {
    return cache->alias_data(cache->context, alias, original);
  }
  return xnn_status_success;
}

void RegisterXnnWeightsCacheAliasReleaseSink(xnn_weights_cache_t cache,
                                             XnnAliasReleaseSink sink) {
  if (cache == nullptr || sink == nullptr) return;
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  reg.alias_release_sinks[cache] = sink;
}

void UnregisterXnnWeightsCacheAliasReleaseSink(xnn_weights_cache_t cache) {
  if (cache == nullptr) return;
  FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
  absl::MutexLock lock(reg.mu);
  reg.alias_release_sinks.erase(cache);
}

void NotifyXnnWeightsCacheReleaseAliases(
    xnn_weights_cache_t cache, absl::Span<const void* const> aliases) {
  if (cache == nullptr || aliases.empty()) return;
  XnnAliasReleaseSink sink = nullptr;
  {
    FingerprintSinkRegistry& reg = GetFingerprintSinkRegistry();
    absl::MutexLock lock(reg.mu);
    auto it = reg.alias_release_sinks.find(cache);
    if (it != reg.alias_release_sinks.end()) {
      sink = it->second;
    }
  }
  if (sink != nullptr) {
    sink(cache->context, aliases);
  }
}

void ClearXnnWeightsCachePendingFingerprints(xnn_weights_cache_t cache) {
  if (cache == nullptr) return;
  if (XnnConstantFingerprintSink sink = LookupFingerprintSink(cache);
      sink != nullptr) {
    sink(cache->context, {});
  }
}

absl::Status XnnpackBuildContext::LowerOp(const graph::Operation& op) {
  auto op_ext = op.GetExtension<XnnpackOperation>();
  if (op_ext == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Operation ", op.GetName(), " does not implement XNNPACK operation."));
  }
  return op_ext->ToXnnpack(op, *this);
}

absl::StatusOr<std::unique_ptr<XnnpackGraph>> BuildXnnpackGraph(
    std::vector<TensorHandle> outputs, XnnpackBuildOptions options) {
  uint32_t next_id = 0;
  absl::flat_hash_map<graph::Tensor, uint32_t> external_ids;
  for (const TensorHandle& out : outputs) {
    auto [it, inserted] = external_ids.insert({out.GetRaw(), next_id});
    next_id += inserted;
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto plan, GetExecutionPlan(outputs));
  absl::flat_hash_set<graph::Tensor> fc_filter_candidates;
  absl::flat_hash_set<graph::Tensor> non_fc_filter_uses;
  for (const TensorHandle& out : outputs) {
    non_fc_filter_uses.insert(out.GetRaw());
  }
  for (const graph::Operation* op : plan) {
    bool is_static_fc =
        op->GetName() == "FullyConnected" && op->inputs.size() >= 2;
    if (is_static_fc && op->inputs.size() > 2 &&
        op->inputs[2].group != nullptr) {
      auto bias_info = graph::GetInfo(op->inputs[2]);
      is_static_fc = bias_info.ok() && bias_info->buffer != nullptr;
    }
    for (size_t i = 0; i < op->inputs.size(); ++i) {
      const graph::Tensor& t = op->inputs[i];
      auto info_or = graph::GetInfo(t);
      if (is_static_fc && i == 1 && info_or.ok() &&
          info_or->buffer != nullptr) {
        fc_filter_candidates.insert(t);
      } else {
        non_fc_filter_uses.insert(t);
      }
      if (!info_or.ok() || info_or->buffer != nullptr) {
        continue;
      }
      if (auto producer_or = graph::GetProducer(t);
          producer_or.ok() && *producer_or != nullptr) {
        continue;
      }
      auto [it, inserted] = external_ids.insert({t, next_id});
      next_id += inserted;
    }
  }

  XnnpackBuildContext ctx(std::move(outputs), std::move(external_ids),
                          std::move(options));
  LRT_TENSOR_RETURN_IF_ERROR(BuildNnpackGraph(ctx));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto graph, ctx.Finalize());
  for (const graph::Tensor& filter : fc_filter_candidates) {
    if (non_fc_filter_uses.contains(filter)) continue;
    auto it = graph->tensor_index().find(filter);
    if (it != graph->tensor_index().end() &&
        it->second < graph->mutable_values().size()) {
      NnpackValue& val = graph->mutable_values()[it->second];
      if (val.flags == 0) {
        val.packed_only = true;
      }
    }
  }
  return std::unique_ptr<XnnpackGraph>(
      static_cast<XnnpackGraph*>(graph.release()));
}

}  // namespace litert::tensor
