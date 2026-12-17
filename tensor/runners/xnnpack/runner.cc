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

#include "tensor/runners/xnnpack/runner.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/backends/xnnpack/utils.h"
#include "tensor/buffer.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

namespace xnnpack_runner_internal {

std::optional<ProfileStepRange> ParseProfileStepRange(absl::string_view spec) {
  constexpr size_t kOpenEnded = std::numeric_limits<size_t>::max();
  spec = absl::StripAsciiWhitespace(spec);
  if (spec.empty()) return std::nullopt;
  if (absl::EqualsIgnoreCase(spec, "all")) {
    return ProfileStepRange{.first = 1, .last = kOpenEnded};
  }
  const size_t dash = spec.find('-');
  const absl::string_view first_str = spec.substr(0, dash);
  size_t first = 0;
  if (!absl::SimpleAtoi(first_str, &first) || first == 0) return std::nullopt;
  if (dash == absl::string_view::npos) {
    return ProfileStepRange{.first = first, .last = first};
  }
  const absl::string_view last_str = spec.substr(dash + 1);
  if (last_str.empty()) {
    return ProfileStepRange{.first = first, .last = kOpenEnded};
  }
  size_t last = 0;
  if (!absl::SimpleAtoi(last_str, &last) || last < first) return std::nullopt;
  return ProfileStepRange{.first = first, .last = last};
}

}  // namespace xnnpack_runner_internal

namespace {

using ::litert::tensor::xnnpack_runner_internal::ParseProfileStepRange;
using ::litert::tensor::xnnpack_runner_internal::ProfileStepRange;

// `LRT_XNN_PROFILE=1` logs a per-operator time summary of the runtime
// invocations selected by `LRT_XNN_PROFILE_STEP` (default: the first one only).
// All `LRT_XNN_PROFILE*` variables are read once.
bool IsXnnProfilingEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("LRT_XNN_PROFILE");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

const ProfileStepRange& XnnProfileSteps() {
  static const ProfileStepRange steps = [] {
    const char* env = std::getenv("LRT_XNN_PROFILE_STEP");
    if (env == nullptr || env[0] == '\0') return ProfileStepRange{};
    const std::optional<ProfileStepRange> parsed = ParseProfileStepRange(env);
    if (!parsed.has_value()) {
      ABSL_LOG(WARNING) << "Ignoring malformed LRT_XNN_PROFILE_STEP='" << env
                        << "' (expected N, N-M, N-, or all); profiling "
                           "invocation 1 only.";
      return ProfileStepRange{};
    }
    return *parsed;
  }();
  return steps;
}

// `LRT_XNN_PROFILE_TOP_NODES=N` additionally logs the N slowest individual
// operators of each profiled invocation (default 0: off). Read once.
size_t XnnProfileTopNodes() {
  static const size_t top_nodes = [] {
    const char* env = std::getenv("LRT_XNN_PROFILE_TOP_NODES");
    if (env == nullptr || env[0] == '\0') return size_t{0};
    size_t parsed = 0;
    if (!absl::SimpleAtoi(env, &parsed)) {
      ABSL_LOG(WARNING) << "Ignoring malformed LRT_XNN_PROFILE_TOP_NODES='"
                        << env
                        << "' (expected a non-negative integer); not logging "
                           "per-operator timings.";
      return size_t{0};
    }
    return parsed;
  }();
  return top_nodes;
}

void PrintXnnProfileSummary(xnn_runtime_t rt, size_t invocation) {
  size_t num_ops = 0;
  size_t required = 0;
  if (xnn_get_runtime_profiling_info(rt, xnn_profile_info_num_operators,
                                     sizeof(num_ops), &num_ops,
                                     &required) != xnn_status_success ||
      num_ops == 0) {
    return;
  }
  std::vector<uint64_t> timings(num_ops, 0);
  if (xnn_get_runtime_profiling_info(rt, xnn_profile_info_operator_timing,
                                     timings.size() * sizeof(uint64_t),
                                     timings.data(),
                                     &required) != xnn_status_success) {
    return;
  }
  size_t names_size = 0;
  xnn_get_runtime_profiling_info(rt, xnn_profile_info_operator_name, 0, nullptr,
                                 &names_size);
  std::vector<char> names_buf(names_size, 0);
  if (xnn_get_runtime_profiling_info(rt, xnn_profile_info_operator_name,
                                     names_buf.size(), names_buf.data(),
                                     &required) != xnn_status_success) {
    return;
  }
  struct OperatorStats {
    size_t count = 0;
    uint64_t total_us = 0;
  };
  // The names point into `names_buf`, which outlives all containers below.
  std::vector<absl::string_view> names;
  names.reserve(num_ops);
  absl::flat_hash_map<absl::string_view, OperatorStats> by_name;
  uint64_t total_us = 0;
  const char* name_ptr = names_buf.data();
  for (size_t i = 0; i < num_ops; ++i) {
    const absl::string_view name(name_ptr);
    name_ptr += name.size() + 1;
    names.push_back(name);
    OperatorStats& stats = by_name[name];
    stats.count += 1;
    stats.total_us += timings[i];
    total_us += timings[i];
  }
  std::vector<std::pair<absl::string_view, OperatorStats>> sorted(
      by_name.begin(), by_name.end());
  absl::c_sort(sorted, [](const auto& a, const auto& b) {
    return a.second.total_us > b.second.total_us;
  });
  std::string summary = absl::StrFormat(
      "XNNPACK profile (invocation %zu, %zu ops, total %.3f ms):", invocation,
      num_ops, total_us / 1000.0);
  for (const auto& [name, stats] : sorted) {
    absl::StrAppendFormat(
        &summary,
        "\n  %-52s count=%4zu  total=%8.3f ms (%5.1f%%)  avg=%6.1f us", name,
        stats.count, stats.total_us / 1000.0,
        total_us > 0 ? (100.0 * stats.total_us / total_us) : 0.0,
        static_cast<double>(stats.total_us) / stats.count);
  }
  ABSL_LOG(INFO) << summary;

  const size_t top_nodes = std::min(XnnProfileTopNodes(), num_ops);
  if (top_nodes == 0) return;
  // Per-operator breakdown: the per-type totals above cannot tell which of
  // many same-typed nodes (e.g. fully connected layers of different shapes)
  // dominate. The index is the operator's position in XNNPACK's profiling
  // order, which matches the runtime's execution order.
  std::vector<size_t> order(num_ops);
  for (size_t i = 0; i < num_ops; ++i) order[i] = i;
  absl::c_partial_sort(order, order.begin() + top_nodes,
                       [&timings](size_t a, size_t b) {
                         return timings[a] > timings[b];
                       });
  std::string top = absl::StrFormat(
      "XNNPACK profile top nodes (invocation %zu, %zu slowest of %zu ops):",
      invocation, top_nodes, num_ops);
  for (size_t rank = 0; rank < top_nodes; ++rank) {
    const size_t i = order[rank];
    absl::StrAppendFormat(
        &top, "\n  #%-5zu %-52s %8.3f ms (%5.1f%%)", i, names[i],
        timings[i] / 1000.0,
        total_us > 0 ? (100.0 * timings[i] / total_us) : 0.0);
  }
  ABSL_LOG(INFO) << top;
}

}  // namespace

absl::Status XnnpackRunner::CreateRuntime() {
  auto& xnn_graph = static_cast<XnnpackGraph&>(*graph_);
  std::vector<const void*> registered_aliases;
  struct AliasCleanup {
    xnn_weights_cache_t cache;
    std::vector<const void*>* aliases;
    void Release() {
      if (cache != nullptr && !aliases->empty()) {
        NotifyXnnWeightsCacheReleaseAliases(cache, *aliases);
        aliases->clear();
      }
    }
    ~AliasCleanup() { Release(); }
  } alias_cleanup{weights_cache_, &registered_aliases};
  if (weights_cache_ != nullptr) {
    registered_aliases.reserve(xnn_graph.weight_aliases().size());
    for (const auto& [alias, original] : xnn_graph.weight_aliases()) {
      LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(
          NotifyXnnWeightsCacheAcquireAlias(weights_cache_,
                                            const_cast<void*>(alias),
                                            const_cast<void*>(original)),
          "xnn_weights_cache_provider::alias_data"));
      registered_aliases.push_back(alias);
    }
  }
  xnn_subgraph_t sg = xnn_graph.GetSubgraph();
  if (weights_cache_ == nullptr &&
      absl::c_any_of(xnn_graph.constant_fingerprints(),
                     [](const XnnConstantFingerprint& fp) {
                       return fp.is_sentinel;
                     })) {
    return absl::FailedPreconditionError(
        "XnnpackRunner requires a weights cache when using prepacked sentinel "
        "weights.");
  }
  const absl::Cleanup clear_pending_fingerprints = [this]() {
    if (weights_cache_ != nullptr) {
      ClearXnnWeightsCachePendingFingerprints(weights_cache_);
    }
  };
  if (weights_cache_ != nullptr) {
    ClearXnnWeightsCachePendingFingerprints(weights_cache_);
    if (!xnn_graph.constant_fingerprints().empty()) {
      NotifyXnnWeightsCacheConstantFingerprints(
          weights_cache_, xnn_graph.constant_fingerprints());
    }
  }
  xnn_runtime* raw_runtime = nullptr;
  const uint32_t flags = IsXnnProfilingEnabled() ? XNN_FLAG_BASIC_PROFILING : 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      XnnStatusToAbsl(xnn_create_runtime_v4(sg, weights_cache_, workspace_,
                                            threadpool_, flags, &raw_runtime),
                      "xnn_create_runtime_v4"));
  runtime_.reset(raw_runtime);
  setup_dirty_ = true;
  last_externals_.clear();
  // Release derived-buffer aliases before freeing `biased_qb4w_buffers()` and
  // `cpu_fallback_refs()` below so a concurrently recycling allocator on
  // another prepack worker cannot reuse an address before its alias is erased.
  alias_cleanup.Release();
  // `xnn_create_runtime_v4` copies `subgraph->values` into `runtime->values`,
  // packs static `FullyConnected` weights into the runtime / weights cache, and
  // only consumes blockwise FP16/BF16 scale buffers while packing. Release the
  // subgraph, temporary scale copies, packed-only weight buffers, and internal
  // `tensor_index_` references so compiled passes do not pin multi-GB unpacked
  // host weights.
  xnn_graph.DeleteSubgraph();
  xnn_graph.constant_fingerprints().clear();
  xnn_graph.constant_fingerprints().shrink_to_fit();
  xnn_graph.fp16_buffers().clear();
  xnn_graph.fp16_buffers().shrink_to_fit();
  xnn_graph.bf16_scale_refs().clear();
  xnn_graph.bf16_scale_refs().shrink_to_fit();
  xnn_graph.cpu_fallback_refs().clear();
  xnn_graph.cpu_fallback_refs().shrink_to_fit();
  xnn_graph.weight_aliases().clear();
  xnn_graph.weight_aliases().shrink_to_fit();
  xnn_graph.ReleaseDequantizedBuffersNotReadAtRuntime();
  // Release the host data of the static values that XNNPACK doesn't read at
  // `xnn_setup_runtime_v2` / `xnn_invoke_runtime` (see
  // `XnnpackGraph::MarkRuntimeReadValue()`). Static constants read at runtime
  // (norm weights, scalars, prefill masks/RoPE, the weights of a fully
  // connected op with a dynamic bias) stay pinned even if `packed_only`.
  const uint32_t external_flags = FlagExternalInput() | FlagExternalOutput();
  absl::flat_hash_set<const Buffer*> retained_buffers;
  absl::flat_hash_set<uint32_t> packed_only_ids;
  for (NnpackValue& val : xnn_graph.mutable_values()) {
    const bool is_external = (val.flags & external_flags) != 0;
    if ((val.packed_only || !is_external) &&
        !xnn_graph.IsRuntimeReadValue(val.id)) {
      packed_only_ids.insert(val.id);
      val.data = LockedBufferSpan<const std::byte>::Empty();
      val.info.buffer.reset();
      val.info.quantization.reset();
    } else if (val.info.buffer != nullptr) {
      retained_buffers.insert(val.info.buffer.get());
    }
  }
  auto& biased_bufs = xnn_graph.biased_qb4w_buffers();
  biased_bufs.erase(
      std::remove_if(biased_bufs.begin(), biased_bufs.end(),
                     [&](const XnnpackGraph::BiasedQb4wBuffer& b) {
                       return packed_only_ids.contains(b.value_id);
                     }),
      biased_bufs.end());
  biased_bufs.shrink_to_fit();
  auto& keep_alive = xnn_graph.keep_alive_buffers();
  keep_alive.erase(
      std::remove_if(keep_alive.begin(), keep_alive.end(),
                     [&](const std::shared_ptr<Buffer>& buf) {
                       return buf == nullptr ||
                              !retained_buffers.contains(buf.get());
                     }),
      keep_alive.end());
  keep_alive.shrink_to_fit();
  const auto& values = xnn_graph.values();
  auto& tensor_index = xnn_graph.mutable_tensor_index();
  for (auto it = tensor_index.begin(); it != tensor_index.end();) {
    if (it->second >= values.size() || values[it->second].flags == 0) {
      tensor_index.erase(it++);
    } else {
      ++it;
    }
  }
  xnn_graph.mutable_external_outputs().clear();
  xnn_graph.ClearBuildMetadata();
  return absl::OkStatus();
}

absl::Status XnnpackRunner::SetExternalValueShape(
    uint32_t id, absl::Span<const size_t> dims) {
  return XnnStatusToAbsl(
      xnn_reshape_external_value(runtime_.get(), id, dims.size(),
                                 dims.empty() ? nullptr : dims.data()),
      "xnn_reshape_external_value");
}

absl::Status XnnpackRunner::ReshapeRuntime() {
  setup_dirty_ = true;
  return XnnStatusToAbsl(xnn_reshape_runtime(runtime_.get()),
                         "xnn_reshape_runtime");
}

absl::Status XnnpackRunner::GetExternalValueShape(uint32_t id,
                                                  std::vector<size_t>& dims) {
  size_t num_dims = 0;
  std::array<size_t, XNN_MAX_TENSOR_DIMS> shape_arr{};
  LRT_TENSOR_RETURN_IF_ERROR(
      XnnStatusToAbsl(xnn_get_external_value_shape(runtime_.get(), id,
                                                   &num_dims, shape_arr.data()),
                      "xnn_get_external_value_shape"));
  dims.assign(shape_arr.begin(), shape_arr.begin() + num_dims);
  return absl::OkStatus();
}

absl::Status XnnpackRunner::SetupExternalValues(
    absl::Span<NnpackValue> values,
    const absl::flat_hash_map<uint32_t, std::shared_ptr<Buffer>>&
        external_buffers,
    std::vector<LockedBufferSpan<const std::byte>>& locks) {
  scratch_externals_.clear();
  scratch_externals_.reserve(values.size());
  locks.reserve(values.size());
  for (NnpackValue& value : values) {
    if (value.flags == 0) {
      continue;
    }
    auto it = external_buffers.find(value.id);
    if (it == external_buffers.end() || it->second == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrFormat("External value %u missing host buffer", value.id));
    }
    LockedBufferSpan<const std::byte> lock = it->second->Lock();
    if (lock.data() == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrFormat("External value %u could not be locked", value.id));
    }
    scratch_externals_.push_back(
        {.id = value.id, .data = const_cast<std::byte*>(lock.data())});
    locks.push_back(std::move(lock));
  }
  const bool same_externals =
      !setup_dirty_ && scratch_externals_.size() == last_externals_.size() &&
      std::equal(scratch_externals_.begin(), scratch_externals_.end(),
                 last_externals_.begin(),
                 [](const xnn_external_value& a, const xnn_external_value& b) {
                   return a.id == b.id && a.data == b.data;
                 });
  if (same_externals) {
    return absl::OkStatus();
  }
  // Mark dirty before setup: if `xnn_setup_runtime_v2` fails after partially
  // updating the runtime's external pointers, the next `Run()` must not skip
  // setup by matching the stale `last_externals_`.
  setup_dirty_ = true;
  LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(
      xnn_setup_runtime_v2(runtime_.get(), scratch_externals_.size(),
                           scratch_externals_.data()),
      "xnn_setup_runtime_v2"));
  last_externals_ = scratch_externals_;
  setup_dirty_ = false;
  ++setup_count_;
  return absl::OkStatus();
}

absl::Status XnnpackRunner::InvokeRuntime() {
  LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(xnn_invoke_runtime(runtime_.get()),
                                             "xnn_invoke_runtime"));
  ++num_invocations_;
  if (IsXnnProfilingEnabled()) {
    const ProfileStepRange& steps = XnnProfileSteps();
    if (num_invocations_ >= steps.first && num_invocations_ <= steps.last) {
      PrintXnnProfileSummary(runtime_.get(), num_invocations_);
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor
