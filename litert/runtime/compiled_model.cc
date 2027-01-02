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

#include "litert/runtime/compiled_model.h"

#include <algorithm>
#include <array>
#include <atomic>
// Lint prefers absl over <chrono>, but we need a steady monotonic clock that
// measures elapsed real time unaffected by wall-clock adjustments and ignoring
// periods when the device is suspended, which absl does not provide.
#include <chrono>  // NOLINT(build/c++11)
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#if !defined(LITERT_DISABLE_CPU)
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#endif  // !defined(LITERT_DISABLE_CPU)
#include "litert/c/options/litert_cpu_options.h"
#include "tflite/c/c_api.h"
#include "tflite/mutable_op_resolver.h"

#if !defined(LITERT_WINDOWS_OS)
#include <unistd.h>
#endif  // !defined(LITERT_WINDOWS_OS)

#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "litert/c/litert_layout.h"
#include "litert/cc/internal/litert_consts.h"
#include "litert/core/filesystem.h"

#if defined(__ANDROID__)
#include <android/hardware_buffer.h>
#endif

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_accelerator.h"
#include "litert/c/internal/litert_delegate_wrapper.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_profiler_event.h"
#include "litert/c/litert_profiler_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_tensor_buffer_utils.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/core/buffer_error_reporter.h"
#include "litert/core/build_stamp.h"
#include "litert/core/dispatch_op_schema.h"
#include "litert/core/error_reporter.h"
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/model.h"
#include "litert/core/model/subgraph_call_graph.h"
#include "litert/core/util/perfetto_profiling.h"
#include "tflite/model_builder.h"
#if !defined(LITERT_DISABLE_NPU)
#include "litert/cc/internal/litert_dispatch_delegate_vendor_options.h"
#include "litert/compiler/plugin/compiler_plugin.h"
#include "litert/core/cache/compilation_cache.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#endif  // !defined(LITERT_DISABLE_NPU)
#include "litert/core/options.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/runtime/accelerator.h"
#include "litert/runtime/custom_op_dispatcher.h"
#include "litert/runtime/dispatch/dispatch_opaque_options.h"
#include "litert/runtime/external_litert_buffer_context.h"
#if !defined(LITERT_DISABLE_CPU)
#include "litert/runtime/litert_cpu_options.h"
#endif  // !defined(LITERT_DISABLE_CPU)
#include "litert/runtime/litert_runtime_options.h"
#if !defined(LITERT_NO_BUILTIN_OPS)
#include "litert/runtime/magic_number_utils.h"
#include "litert/runtime/shape_specialization_utils.h"
#endif  // !defined(LITERT_NO_BUILTIN_OPS)
#include "litert/runtime/metrics.h"
#include "litert/runtime/model_buffer_writes.h"
#include "litert/runtime/stub_op_resolver.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/runtime/tensor_buffer_requirements.h"
#include "litert/runtime/tensor_identifier.h"
#include "litert/runtime/tfl_utils.h"
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/runtime/weight_stream_sources.h"
#include "weight_loader/external_weight_loader_litert.h"
#include "weight_loader/streaming/stream_packing.h"
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
#include "tflite/converter/allocation.h"
#include "tflite/builtin_ops.h"
#include "tflite/core/api/op_resolver.h"
#include "tflite/core/api/profiler.h"
#include "tflite/core/interpreter_builder.h"
#include "tflite/interpreter.h"
#include "tflite/interpreter_options.h"
#if !defined(LITERT_NO_BUILTIN_OPS)
#include "tflite/kernels/register.h"
#include "tflite/kernels/register_ref.h"
#endif  // LITERT_NO_BUILTIN_OPS
#include "tflite/schema/schema_generated.h"

#if defined(LITERT_NO_BUILTIN_OPS)
#include "litert/tflite_support/op_resolver/selected_ops_registry.h"
#endif  // LITERT_NO_BUILTIN_OPS

using litert::Error;
using litert::Expected;
using litert::Unexpected;
using litert::internal::DispatchDelegateOptions;
using litert::internal::GetTensorIdentifier;
#if !defined(LITERT_DISABLE_NPU)
using litert::internal::SerializeModel;
#endif  // !defined(LITERT_DISABLE_NPU)
using litert::internal::ParseLiteRtRuntimeOptions;
using litert::internal::TfLiteTensorIdentifier;

namespace {
struct ModelSourceInfo {
  int fd = -1;
  size_t file_offset = 0;
  size_t size = 0;
};

Expected<ModelSourceInfo> GetModelSourceInfoFromAllocation(
    const tflite::Allocation* allocation);

std::optional<std::string> ExtractDirectory(absl::string_view path) {
  const size_t last_sep = path.find_last_of("/\\");
  if (last_sep == absl::string_view::npos) {
    return std::nullopt;
  }
  return std::string(path.substr(0, last_sep));
}

// Whether `subgraph` executes an NPU dispatch op.
bool HasDispatchOp(const tflite::Subgraph& subgraph) {
  const auto& nodes_and_registration = subgraph.nodes_and_registration();
  for (int node_index : subgraph.execution_plan()) {
    const TfLiteRegistration& reg = nodes_and_registration[node_index].second;
    if (reg.builtin_code == kTfLiteBuiltinCustom && reg.custom_name &&
        absl::StrContains(reg.custom_name,
                          litert::internal::kLiteRtDispatchOpCustomName)) {
      return true;
    }
  }
  return false;
}

// Returns the function names of the dispatch ops in the active subgraphs (see
// `InitializeActiveSubgraphs`). A `DISPATCH_OP` in any other subgraph relies on
// the vendor dispatch fallback for unreported functions.
std::vector<std::string> GetExpectedDispatchFunctionNames(
    const tflite::Interpreter& interp,
    absl::Span<const int> active_subgraph_indices) {
  std::vector<std::string> names;
  for (int subgraph_no : active_subgraph_indices) {
    const auto* const subgraph = interp.subgraph(subgraph_no);
    const auto& nodes_and_registration = subgraph->nodes_and_registration();
    for (int node_index : subgraph->execution_plan()) {
      const auto& [node, reg] = nodes_and_registration[node_index];
      if (reg.builtin_code != kTfLiteBuiltinCustom || !reg.custom_name ||
          !absl::StrContains(reg.custom_name,
                             litert::internal::kLiteRtDispatchOpCustomName) ||
          !node.custom_initial_data || node.custom_initial_data_size <= 0) {
        continue;
      }
      auto dispatch_opts =
          litert::internal::GetDispatchOpOptions(litert::BufferRef<uint8_t>(
              node.custom_initial_data, node.custom_initial_data_size));
      if (!dispatch_opts.name.empty() &&
          !absl::c_linear_search(names, dispatch_opts.name)) {
        names.push_back(std::move(dispatch_opts.name));
      }
    }
  }
  return names;
}

void* StubOpInit([[maybe_unused]] TfLiteContext* context,
                 [[maybe_unused]] const char* buffer,
                 [[maybe_unused]] size_t length) {
  return nullptr;
}

void StubOpFree([[maybe_unused]] TfLiteContext* context,
                [[maybe_unused]] void* buffer) {}

TfLiteStatus StubOpPrepare([[maybe_unused]] TfLiteContext* context,
                           [[maybe_unused]] TfLiteNode* node) {
  return kTfLiteOk;
}

TfLiteStatus StubOpEval(TfLiteContext* context,
                        [[maybe_unused]] TfLiteNode* node) {
  // This should never be called as accelerators will handle the operations
  context->ReportError(
      context, "Stub operation invoked. This function should not be called.");
  return kTfLiteError;
}

TfLiteRegistration sStubRegistration = {
    .init = StubOpInit,
    .free = StubOpFree,
    .prepare = StubOpPrepare,
    .invoke = StubOpEval,
};

#if !defined(LITERT_DISABLE_CPU)
class CApiForwardingOpResolver : public tflite::OpResolver {
 public:
  CApiForwardingOpResolver(
      const LiteRtOptionsT::OpResolverCallbacks& callbacks,
      std::vector<std::unique_ptr<TfLiteRegistration>>& owned_registrations)
      : callbacks_(callbacks), owned_registrations_(owned_registrations) {}

  const TfLiteRegistration* FindOp(tflite::BuiltinOperator op,
                                   int version) const override {
    if (callbacks_.find_builtin_op == nullptr) {
      return nullptr;
    }
    const auto key = std::make_pair(static_cast<int>(op), version);
    {
      absl::MutexLock lock(mutex_);
      if (auto it = builtin_cache_.find(key); it != builtin_cache_.end()) {
        return it->second;
      }
    }
    const TfLiteOperator* op_ext = callbacks_.find_builtin_op(
        callbacks_.user_data, static_cast<int>(op), version);
    if (op_ext == nullptr) {
      return nullptr;
    }
    absl::MutexLock lock(mutex_);
    auto [it, inserted] = builtin_cache_.try_emplace(key, nullptr);
    if (!inserted) {
      return it->second;
    }
    auto new_reg = std::make_unique<TfLiteRegistration>();
    new_reg->builtin_code = static_cast<int32_t>(op);
    new_reg->custom_name = nullptr;
    new_reg->version = version;
    new_reg->registration_external = const_cast<TfLiteOperator*>(op_ext);
    it->second = new_reg.get();
    owned_registrations_.push_back(std::move(new_reg));
    return it->second;
  }

  const TfLiteRegistration* FindOp(const char* op, int version) const override {
    if (op == nullptr || callbacks_.find_custom_op == nullptr) {
      return nullptr;
    }
    const auto key = std::make_pair(std::string(op), version);
    {
      absl::MutexLock lock(mutex_);
      if (auto it = custom_cache_.find(key); it != custom_cache_.end()) {
        return it->second;
      }
    }
    const TfLiteOperator* op_ext =
        callbacks_.find_custom_op(callbacks_.user_data, op, version);
    if (op_ext == nullptr) {
      return nullptr;
    }
    absl::MutexLock lock(mutex_);
    auto [it, inserted] = custom_cache_.try_emplace(key, nullptr);
    if (!inserted) {
      return it->second;
    }
    auto new_reg = std::make_unique<TfLiteRegistration>();
    new_reg->builtin_code = tflite::BuiltinOperator_CUSTOM;
    new_reg->custom_name = TfLiteOperatorGetCustomName(op_ext);
    new_reg->version = version;
    new_reg->registration_external = const_cast<TfLiteOperator*>(op_ext);
    it->second = new_reg.get();
    owned_registrations_.push_back(std::move(new_reg));
    return it->second;
  }

 private:
  LiteRtOptionsT::OpResolverCallbacks callbacks_;
  mutable absl::Mutex mutex_;
  std::vector<std::unique_ptr<TfLiteRegistration>>& owned_registrations_
      ABSL_GUARDED_BY(mutex_);
  mutable absl::flat_hash_map<std::pair<int, int>, const TfLiteRegistration*>
      builtin_cache_ ABSL_GUARDED_BY(mutex_);
  mutable absl::flat_hash_map<std::pair<std::string, int>,
                              const TfLiteRegistration*>
      custom_cache_ ABSL_GUARDED_BY(mutex_);
};

class CApiOpResolver : public tflite::MutableOpResolver {
 public:
  CApiOpResolver(
      const LiteRtOptionsT::OpResolverCallbacks& callbacks,
      std::vector<std::unique_ptr<TfLiteRegistration>>& owned_registrations,
      std::unique_ptr<tflite::OpResolver> fallback_resolver = nullptr)
      : c_api_forwarder_(callbacks, owned_registrations),
        fallback_resolver_(std::move(fallback_resolver)) {
    ChainOpResolver(&c_api_forwarder_);
    if (fallback_resolver_ != nullptr) {
      ChainOpResolver(fallback_resolver_.get());
    }
    may_directly_contain_user_defined_ops_ = true;
  }

 private:
  CApiForwardingOpResolver c_api_forwarder_;
  std::unique_ptr<tflite::OpResolver> fallback_resolver_;
};
#endif  // !defined(LITERT_DISABLE_CPU)

using OpResolverPtr = std::unique_ptr<tflite::MutableOpResolver>;

// Creates an op resolver forwarding lookups to C API callbacks, chained ahead
// of `fallback_resolver` when non-null. Omitted in minimal CPU builds
// (`LITERT_DISABLE_CPU`), which are always statically linked and pass an
// in-process `tflite::MutableOpResolver` directly.
Expected<OpResolverPtr> CreateCApiOpResolver(
    [[maybe_unused]] const LiteRtOptionsT::OpResolverCallbacks& callbacks,
    [[maybe_unused]] std::vector<std::unique_ptr<TfLiteRegistration>>&
        owned_registrations,
    [[maybe_unused]] OpResolverPtr fallback_resolver) {
#if !defined(LITERT_DISABLE_CPU)
  return OpResolverPtr(std::make_unique<CApiOpResolver>(
      callbacks, owned_registrations, std::move(fallback_resolver)));
#else
  return Unexpected(
      kLiteRtStatusErrorUnsupported,
      "Op resolver callbacks are not supported in minimal CPU builds.");
#endif  // !defined(LITERT_DISABLE_CPU)
}

// Whether the TFLite builtin and reference kernels are linked into this build.
#if defined(LITERT_NO_BUILTIN_OPS)
constexpr bool kHasBuiltinKernels = false;
#else
constexpr bool kHasBuiltinKernels = true;
#endif  // defined(LITERT_NO_BUILTIN_OPS)

// Returns the TFLite builtin kernels (or the reference kernels if
// `use_reference_kernels` is set), or nullptr if they are not linked into this
// build.
OpResolverPtr MaybeCreateBuiltinKernels(
    [[maybe_unused]] bool use_reference_kernels) {
#if !defined(LITERT_NO_BUILTIN_OPS)
  if (use_reference_kernels) {
    return std::make_unique<tflite::ops::builtin::BuiltinRefOpResolver>();
  }
  return std::make_unique<
      tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates>();
#else
  return nullptr;
#endif  // !defined(LITERT_NO_BUILTIN_OPS)
}

// Returns the ops selected at build time (e.g. via `models = [...]`), or
// nullptr if there are none.
OpResolverPtr MaybeCreateSelectedOps() {
#if defined(LITERT_NO_BUILTIN_OPS)
  if (litert::tflite_support::HasSelectedOpsCallback()) {
    auto resolver = std::make_unique<tflite::MutableOpResolver>();
    litert::tflite_support::ApplySelectedOpsCallbacks(resolver.get());
    return resolver;
  }
#endif  // defined(LITERT_NO_BUILTIN_OPS)
  return nullptr;
}

// Creates the op resolver backed by the kernels available in the runtime.
// Only used by `CreateOpResolver()` below.
//
// When `as_fallback` is false, the result is used as the only op resolver and
// is never null. When `as_fallback` is true, the result is chained behind an
// application-provided op resolver, and may be null if the runtime has nothing
// to resolve builtin ops with.
Expected<OpResolverPtr> CreateDefaultOpResolver(
    LiteRtHwAcceleratorSet hardware_accelerators,
    bool use_builtin_or_reference_cpu_backend, bool use_reference_cpu_kernels,
    bool as_fallback) {
  const bool use_cpu = (hardware_accelerators & kLiteRtHwAcceleratorCpu) != 0;

  // 1. Builtin (or reference) kernels, when linked.
  if (auto resolver =
          MaybeCreateBuiltinKernels(use_cpu && use_reference_cpu_kernels)) {
    return resolver;
  }
  // From here on, the build has no builtin or reference kernels.
  if (use_cpu && use_reference_cpu_kernels) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Reference CPU kernel mode requires reference kernels.");
  }

  // 2. Ops selected at build time.
  if (auto resolver = MaybeCreateSelectedOps()) {
    return resolver;
  }

  // 3. No kernels at all: StubOpResolver provides minimal stub implementations
  // for all builtin ops. These stubs allow the model to pass validation, but
  // the actual operations must be handled by LiteRT's accelerator system
  // (NPU > GPU > CPU) through their respective delegates.
  const bool wants_cpu_kernels =
      use_cpu && use_builtin_or_reference_cpu_backend;
  if (as_fallback) {
    const bool has_delegate =
        (use_cpu && !wants_cpu_kernels) ||
        (hardware_accelerators & ~kLiteRtHwAcceleratorCpu) != 0;
    if (!has_delegate) {
      return OpResolverPtr();
    }
  } else if (wants_cpu_kernels) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Builtin and reference CPU kernel modes require "
                      "builtin kernels.");
  }
  return OpResolverPtr(std::make_unique<litert::internal::StubOpResolver>());
}

// Creates the op resolver used to build the interpreter, in order of
// preference:
//   1. Application-provided op resolver callbacks, with the runtime's default
//      op resolver as fallback.
//   2. Application-provided `tflite::MutableOpResolver`.
//   3. The runtime's default op resolver.
Expected<OpResolverPtr> CreateOpResolver(
    LiteRtHwAcceleratorSet hardware_accelerators,
    bool use_builtin_or_reference_cpu_backend, bool use_reference_cpu_kernels,
    LiteRtOptions options,
    std::vector<std::unique_ptr<TfLiteRegistration>>& owned_registrations) {
  if (options != nullptr && options->op_resolver_callbacks.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        OpResolverPtr fallback_resolver,
        CreateDefaultOpResolver(hardware_accelerators,
                                use_builtin_or_reference_cpu_backend,
                                use_reference_cpu_kernels,
                                /*as_fallback=*/true));
    return CreateCApiOpResolver(*options->op_resolver_callbacks,
                                owned_registrations,
                                std::move(fallback_resolver));
  }
  if (options != nullptr && options->op_resolver != nullptr) {
    if (!kHasBuiltinKernels &&
        (hardware_accelerators & kLiteRtHwAcceleratorCpu) &&
        use_reference_cpu_kernels) {
      return Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          "Reference CPU kernel mode requires reference kernels.");
    }
    return std::make_unique<tflite::MutableOpResolver>(*options->op_resolver);
  }
  return CreateDefaultOpResolver(hardware_accelerators,
                                 use_builtin_or_reference_cpu_backend,
                                 use_reference_cpu_kernels,
                                 /*as_fallback=*/false);
}

#if !defined(LITERT_DISABLE_NPU)
LiteRtLogSeverity GetLogSeverityForJitCompilationFailure(
    LiteRtHwAcceleratorSet hw_accelerators) {
  return (hw_accelerators & kLiteRtHwAcceleratorNpu) ? LITERT_WARNING
                                                     : LITERT_VERBOSE;
}
#endif  // !defined(LITERT_DISABLE_NPU)

constexpr uint32_t kAllSchedulingInfoFields =
    kLiteRtSchedulingInfoFieldOriginalUid |
    kLiteRtSchedulingInfoFieldDebugFeatureId |
    kLiteRtSchedulingInfoFieldJobPriority | kLiteRtSchedulingInfoFieldGroupId;

bool IsValidSchedulingPriority(int32_t priority) {
  return priority >= kLiteRtSchedulingInfoJobPriorityHighest &&
         priority <= kLiteRtSchedulingInfoJobPriorityLowest;
}

int32_t GetDefaultOriginalUid() {
#if !defined(LITERT_WINDOWS_OS)
  return static_cast<int32_t>(getuid());
#else
  return -1;
#endif  // !defined(LITERT_WINDOWS_OS)
}

LiteRtSchedulingInfo GetDefaultSchedulingInfo() {
  LiteRtSchedulingInfo info{};
  info.fields_mask = kAllSchedulingInfoFields;
  info.original_uid = GetDefaultOriginalUid();
  info.debug_feature_id = "";
  info.job_priority = kLiteRtSchedulingInfoJobPriorityHighest;
  memset(info.group_id, 0, sizeof(info.group_id));
  return info;
}

Expected<void> ValidateSchedulingInfo(
    const LiteRtSchedulingInfo& scheduling_info) {
  if ((scheduling_info.fields_mask &
       kLiteRtSchedulingInfoFieldDebugFeatureId) &&
      scheduling_info.debug_feature_id == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Scheduling info debug_feature_id cannot be null when "
                      "kLiteRtSchedulingInfoFieldDebugFeatureId is set");
  }
  if ((scheduling_info.fields_mask & kLiteRtSchedulingInfoFieldJobPriority) &&
      !IsValidSchedulingPriority(scheduling_info.job_priority)) {
    return Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat(
            "Scheduling info job_priority=", scheduling_info.job_priority,
            " is out of range [", kLiteRtSchedulingInfoJobPriorityHighest, ", ",
            kLiteRtSchedulingInfoJobPriorityLowest, "]"));
  }
  return {};
}

void ApplySchedulingInfoOverrides(const LiteRtSchedulingInfo& overrides,
                                  LiteRtSchedulingInfo& target) {
  if (overrides.fields_mask & kLiteRtSchedulingInfoFieldOriginalUid) {
    target.original_uid = overrides.original_uid;
  }
  if (overrides.fields_mask & kLiteRtSchedulingInfoFieldDebugFeatureId) {
    target.debug_feature_id =
        overrides.debug_feature_id != nullptr ? overrides.debug_feature_id : "";
  }
  if (overrides.fields_mask & kLiteRtSchedulingInfoFieldJobPriority) {
    target.job_priority = overrides.job_priority;
  }
  if (overrides.fields_mask & kLiteRtSchedulingInfoFieldGroupId) {
    memcpy(target.group_id, overrides.group_id, sizeof(target.group_id));
  }
}

}  // namespace

LiteRtCompiledModelT::LiteRtCompiledModelT(LiteRtEnvironmentT* env)
    : env_(env) {}

LiteRtCompiledModelT::~LiteRtCompiledModelT() {
  if (profiler_ != nullptr) {
    profiler_->TriggerHook(kLiteRtHookTypeStopAndProcess, nullptr, 0);
    delete profiler_;
    profiler_ = nullptr;
  }
}

LiteRtProfilerT* LiteRtCompiledModelT::GetOrCreateProfiler() {
  if (profiler_ == nullptr) {
    // Increase the default profiling buffer size to 512 * 1024 entries to
    // prevent dropping events during LLM benchmarks.
    profiler_ =
        new LiteRtProfilerT(/*max_profiling_buffer_entries=*/512 * 1024);
  }
  return profiler_;
}

Expected<void> LiteRtCompiledModelT::InitializeRuntime(
    LiteRtEnvironmentT* env, LiteRtHwAcceleratorSet hardware_accelerators,
    LiteRtOptions jit_compilation_options) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Runtime Initialization");
  int num_threads = 1;
  [[maybe_unused]] bool use_builtin_or_reference_cpu_backend = false;
  [[maybe_unused]] bool use_reference_cpu_kernels = false;
#if !defined(LITERT_DISABLE_CPU)
  LiteRtCpuOptionsT cpu_options;
  if (jit_compilation_options &&
      (hardware_accelerators & kLiteRtHwAcceleratorCpu)) {
    auto opaque_options = litert::OpaqueOptions::WrapCObject(
        jit_compilation_options->options, litert::OwnHandle::kNo);
    if (auto cpu_options_data = litert::FindOpaqueData<const char>(
            opaque_options, LiteRtCpuOptionsT::Identifier());
        cpu_options_data) {
      absl::string_view data_str(*cpu_options_data);
      if (litert::internal::ParseLiteRtCpuOptions(
              data_str.data(), data_str.size(), &cpu_options) !=
          kLiteRtStatusOk) {
        LITERT_LOG(LITERT_WARNING, "Failed to parse CPU options");
      } else {
        num_threads = cpu_options.xnn.num_threads;
        use_builtin_or_reference_cpu_backend =
            cpu_options.kernel_mode == kLiteRtCpuKernelModeBuiltin ||
            cpu_options.kernel_mode == kLiteRtCpuKernelModeReference;
        use_reference_cpu_kernels =
            cpu_options.kernel_mode == kLiteRtCpuKernelModeReference;
        if (cpu_options.enable_ynnpack &&
            !use_builtin_or_reference_cpu_backend) {
          bool ynnpack_registered = false;
          for (const auto& accelerator : env->GetAcceleratorRegistry()) {
            const char* name = nullptr;
            if (accelerator->GetName(accelerator.get(), &name) ==
                    kLiteRtStatusOk &&
                name != nullptr &&
                absl::string_view(name) == "YNNPackAccelerator") {
              ynnpack_registered = true;
              break;
            }
          }
          if (!ynnpack_registered) {
            return Unexpected(kLiteRtStatusErrorUnsupported,
                              "enable_ynnpack was requested, but the YNNPACK "
                              "accelerator is not registered or linked.");
          }
        }
      }
    }
  }
#endif  // !defined(LITERT_DISABLE_CPU)

  LITERT_ASSIGN_OR_RETURN(
      std::unique_ptr<tflite::MutableOpResolver> resolver_storage,
      CreateOpResolver(hardware_accelerators,
                       use_builtin_or_reference_cpu_backend,
                       use_reference_cpu_kernels, jit_compilation_options,
                       owned_tflite_registrations_));
  tflite::MutableOpResolver* resolver = resolver_storage.get();

  // Apply custom ops.
  if (jit_compilation_options) {
    for (auto& option : jit_compilation_options->custom_op_options) {
      custom_op_dispatchers_.push_back(
          std::make_unique<litert::internal::CustomOpDispatcher>(option));
      auto* tflite_registration =
          custom_op_dispatchers_.back()->GetTfLiteRegistration();
      resolver->AddCustom(option.op_name.c_str(), tflite_registration);
    }
    for (const auto* reg :
         jit_compilation_options->custom_tflite_op_registrations) {
      if (reg->custom_name == nullptr) {
        LITERT_LOG(LITERT_WARNING,
                   "Custom op name is null, skipping registration");
        continue;
      }
      resolver->AddCustom(reg->custom_name, reg);
    }
    for (const auto* op : jit_compilation_options->custom_tflite_op_operators) {
      const char* custom_name = TfLiteOperatorGetCustomName(op);
      if (custom_name == nullptr) {
        LITERT_LOG(LITERT_WARNING,
                   "Custom op name is null for TfLiteOperator, skipping "
                   "registration");
        continue;
      }
      auto new_reg = std::make_unique<TfLiteRegistration>();
      new_reg->custom_name = custom_name;
      new_reg->version = TfLiteOperatorGetVersion(op);
      new_reg->registration_external = const_cast<TfLiteOperator*>(op);

      resolver->AddCustom(new_reg->custom_name, new_reg.get());

      owned_tflite_registrations_.push_back(std::move(new_reg));
    }
  }

  // Add custom ops that are supported by the CPU / GPU accelerators.
  if (hardware_accelerators & kLiteRtHwAcceleratorGpu) {
    const char* accelerator_supported_custom_ops[] = {
        "Convolution2DTransposeBias",
        "MaxPoolingWithArgmax2D",
        "MaxUnpooling2D",
        "moe",
        "Resampler",
        "custom_call.GroupNorm",
        "custom_call.LayerNorm",
        "custom_call.RmsNorm",
        "custom_call.PixelShuffle"};
    for (const auto& op_name : accelerator_supported_custom_ops) {
      resolver->AddCustom(op_name, &sStubRegistration);
    }
  } else if (hardware_accelerators & kLiteRtHwAcceleratorCpu) {
    const char* accelerator_supported_custom_ops[] = {
        "Convolution2DTransposeBias", "MaxPoolingWithArgmax2D",
        "MaxUnpooling2D", "moe"};
    for (const auto& op_name : accelerator_supported_custom_ops) {
      resolver->AddCustom(op_name, &sStubRegistration);
    }
  }
#ifdef __EMSCRIPTEN__
  else if (hardware_accelerators & kLiteRtHwAcceleratorWebNn) {
    const char* accelerator_supported_custom_ops[] = {
        "Convolution2DTransposeBias"};
    for (const auto& op_name : accelerator_supported_custom_ops) {
      resolver->AddCustom(op_name, &sStubRegistration);
    }
  }
#endif  // __EMSCRIPTEN__

  tflite::InterpreterOptions interpreter_options;
  interpreter_options.SetUseSignatureTensorNames(true);
  if (jit_compilation_options) {
    auto opaque_options = litert::OpaqueOptions::WrapCObject(
        jit_compilation_options->options, litert::OwnHandle::kNo);

    if (auto runtime_options_data = litert::FindOpaqueData<const char>(
            opaque_options, LiteRtRuntimeOptionsT::Identifier());
        runtime_options_data) {
      LiteRtRuntimeOptionsT runtime_options;
      absl::string_view data_str(*runtime_options_data);
      if (ParseLiteRtRuntimeOptions(data_str.data(), data_str.size(),
                                    &runtime_options) != kLiteRtStatusOk) {
        LITERT_LOG(LITERT_WARNING, "Failed to parse runtime options");
      } else {
        interpreter_options.SetShloCompositeInlining(true);
        interpreter_options.SetCompressQuantizationZeroPoints(
            runtime_options.compress_quantization_zero_points);
        if (runtime_options.enable_profiling) {
          GetOrCreateProfiler();
        }
        interpreter_options.SetDisableDelegateClustering(
            runtime_options.disable_delegate_clustering);

        // Create error reporter based on mode
        switch (runtime_options.error_reporter_mode) {
          case kLiteRtErrorReporterModeNone:
            // No error reporter
            break;
          case kLiteRtErrorReporterModeStderr:
            error_reporter_ = std::make_unique<litert::StderrReporter>();
            break;
          case kLiteRtErrorReporterModeBuffer:
            error_reporter_ = std::make_unique<litert::BufferErrorReporter>();
            break;
        }
      }
    }
  }

  tflite::InterpreterBuilder builder(
      fb_model_->GetModel(), *resolver, error_reporter_.get(),
      &interpreter_options, fb_model_->allocation());
#if !defined(LITERT_NO_BUILTIN_OPS)
  if (shape_specializations_ != nullptr) {
    std::vector<tflite::InterpreterBuilder::SubgraphSpecialization> subgraphs;
    subgraphs.reserve(shape_specializations_->size());
    for (const litert::internal::SubgraphWithSpecializedShapes& specialization :
         *shape_specializations_) {
      subgraphs.push_back(specialization.subgraph);
    }
    builder.SetSubgraphSpecializations(std::move(subgraphs));
  }
#endif  // !defined(LITERT_NO_BUILTIN_OPS)
  {
    LITERT_PERFETTO_TRACE_EVENT("CompiledModel TFLite Graph Conversion");
    builder(&interp_);
  }
  if (interp_ == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to build TFL interpreter");
  }
  interp_->SetNumThreads(num_threads);

  if (jit_compilation_options) {
    const auto& bindings = jit_compilation_options->external_tensor_bindings;
    for (const auto& binding : bindings) {
      if (litert::internal::SetCustomAllocationForInputTensor(
              interp_.get(), binding) != kTfLiteOk) {
        ReportError("Failed to set custom allocation for tensor: %s",
                    binding.tensor_name.c_str());
        return Unexpected(
            kLiteRtStatusErrorInvalidArgument,
            absl::StrCat(
                "Failed to apply external tensor binding for signature ",
                binding.signature_name, ", tensor ", binding.tensor_name, "."));
      }
    }
  }

  if (profiler_ != nullptr) {
    interp_->SetProfiler(profiler_);
  }

  signature_keys_ = interp_->signature_keys();
  if (signature_keys_.empty()) {
    static auto* default_signature_key =
        new std::string(litert::kDefaultSignatureKey);
    signature_keys_.push_back(default_signature_key);
  }
  LITERT_RETURN_IF_ERROR(InitializeActiveSubgraphs(jit_compilation_options));
  MarkSignatureIoTensorsNonCpu();

  signature_needs_allocation_.clear();

  auto get_tensor_id =
      [tflite_interpreter = std::ref(*interp_)](
          const TfLiteOpaqueTensor* target_tensor) -> TfLiteTensorIdentifier {
    auto tensor_id = GetTensorIdentifier(
        tflite_interpreter,
        reinterpret_cast<const TfLiteTensor*>(target_tensor));
    if (!tensor_id) {
      LITERT_LOG(LITERT_ERROR, "Failed to get tensor identifier: %s",
                 tensor_id.Error().Message().c_str());
      constexpr TfLiteTensorIdentifier kInvalidTensorId{-1, -1};
      return kInvalidTensorId;
    }
    return *tensor_id;
  };

  // Register the ExternalLiteRtBufferContext for TensorBuffer handshaking.
  buffer_context_ =
      std::make_unique<LiteRtExternalLiteRtBufferContextT>(env, get_tensor_id);
  interp_->SetExternalContext(kTfLiteLiteRtBufferContext,
                              buffer_context_.get());

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // Check if the external weights is provided by the client.
  if (jit_compilation_options == nullptr) {
    weight_loader_owned_ = weight_loader::CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), fb_model_->GetModel(), model_directory_);
    weight_loader_ = weight_loader_owned_.get();
  } else if (jit_compilation_options->weight_loader == nullptr) {
    weight_loader_owned_ = weight_loader::CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), fb_model_->GetModel(), model_directory_,
        std::move(jit_compilation_options->scoped_weight_source),
        static_cast<const weight_loader::WeightInMemoryMap*>(
            jit_compilation_options->weight_in_memory_map),
        std::static_pointer_cast<weight_loader::WebWeightUploader>(
            jit_compilation_options->web_weight_uploader));
    weight_loader_ = weight_loader_owned_.get();
  } else {
    weight_loader_ = jit_compilation_options->weight_loader;
  }
  auto weight_infos = weight_loader_->GetWeightInfo();
  if (weight_infos.empty()) {
    weight_loader_ = nullptr;
    LITERT_LOG(LITERT_DEBUG,
               "External weight loader: no external weight tensors found");
    return {};
  }

  if (hardware_accelerators & kLiteRtHwAcceleratorCpu) {
    weight_loader::WeightAccessRequest request;
    request.cpu = true;
    // TODO(b/456318365): Handle weight access request to support multiple
    // backends.
    request.opencl = false;
    LiteRtStatus prepare_status = kLiteRtStatusOk;
    if (jit_compilation_options != nullptr &&
        jit_compilation_options->weight_loader != nullptr &&
        fb_model_ != nullptr && fb_model_->GetModel() != nullptr) {
      const auto* ext_buffers = fb_model_->GetModel()->external_buffers();
      if (ext_buffers != nullptr) {
        for (const auto* ext_buf : *ext_buffers) {
          // A streamed buffer is not mapped up front. If an op that reads it
          // stays on the CPU, RestoreExternalWeightsForCpu() maps it then.
          if (ext_buf != nullptr && weight_stream_sources_ != nullptr &&
              ext_buf->packing() != nullptr &&
              weight_loader::streaming::IsStreamedPacking(
                  ext_buf->packing()->c_str())) {
            continue;
          }
          if (ext_buf != nullptr) {
            prepare_status = weight_loader_->PrepareAccessForBuffer(
                ext_buf->id(), request, env);
            if (prepare_status != kLiteRtStatusOk) {
              break;
            }
          }
        }
      }
    } else {
      prepare_status = weight_loader_->PrepareAccess(request, env);
    }
#ifdef __EMSCRIPTEN__
    if (prepare_status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_WARNING,
                 "External weight loader: failed to prepare CPU access: %s. "
                 "Continuing as weights may be provided via other means (e.g. "
                 "streaming).",
                 LiteRtGetStatusString(prepare_status));
    }
#else
    if (prepare_status != kLiteRtStatusOk) {
      weight_loader_ = nullptr;
      return litert::Unexpected(prepare_status,
                                "External weight loader: failed to prepare CPU "
                                "access to external weights.");
    }
#endif
  }

  // Inform delegates and the other components about the weight loader.
  if (jit_compilation_options != nullptr) {
    jit_compilation_options->weight_loader = weight_loader_;
  }

  // Inspect the weight infos to log the available weights for GPU delegates.
  LITERT_LOG(LITERT_DEBUG,
             "External weight loader: %zu weight tensors available for GPU "
             "delegates",
             weight_infos.size());
  for (const auto& info : weight_infos) {
    if (info.packing == nullptr || info.packing[0] == '\0') {
      LITERT_LOG(LITERT_DEBUG,
                 "  Weight tensor: external_buffer_id=%u, packing=<none>",
                 info.external_buffer_id);
    } else {
      LITERT_LOG(LITERT_DEBUG,
                 "  Weight tensor: external_buffer_id=%u, packing=%s",
                 info.external_buffer_id, info.packing);
    }
  }
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  return {};
}

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
Expected<void> LiteRtCompiledModelT::ResolveExternalWeightsForCompilation(
    LiteRtModelT& model, LiteRtOptions jit_compilation_options,
    LiteRtEnvironmentT& env) {
  auto* buffers = model.Buffers();
  std::vector<LiteRtModelT::BufferId> external_ids;
  for (LiteRtModelT::BufferId id = 1; id < buffers->NumBuffers(); ++id) {
    auto context = buffers->GetContext(id);
    if (context && context->get().external.has_value()) {
      external_ids.push_back(id);
    }
  }
  if (external_ids.empty()) {
    return {};
  }

  const auto& tfl_wrapper = litert::internal::GetTflFlatbuffer(model);
  if (tfl_wrapper.PackedModel() == nullptr) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        "External weights need the model's original flatbuffer");
  }
  if (jit_compilation_options->weight_loader != nullptr) {
    weight_loader_ = jit_compilation_options->weight_loader;
  } else {
    weight_loader_owned_ = weight_loader::CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), tfl_wrapper.PackedModel(), model_directory_,
        std::move(jit_compilation_options->scoped_weight_source),
        static_cast<const weight_loader::WeightInMemoryMap*>(
            jit_compilation_options->weight_in_memory_map),
        std::static_pointer_cast<weight_loader::WebWeightUploader>(
            jit_compilation_options->web_weight_uploader));
    weight_loader_ = weight_loader_owned_.get();
  }
  weight_loader::WeightAccessRequest request;
  request.cpu = true;
  request.opencl = false;
  // A model with streamed buffers maps its other external buffers one by one:
  // a streamed buffer is never mapped for compilation, and a compiler plugin
  // sees its constant with no bytes (it learns where the buffer is from the
  // weight stream source table instead).
  const bool has_streamed_buffers = weight_stream_sources_ != nullptr;
  if (!has_streamed_buffers) {
    if (LiteRtStatus status = weight_loader_->PrepareAccess(request, &env);
        status != kLiteRtStatusOk) {
      return litert::Unexpected(
          status,
          "External weight loader: failed to map the external weights for "
          "compilation");
    }
  }

  size_t num_mapped = 0;
  for (const auto id : external_ids) {
    auto context = buffers->GetContext(id);
    const auto& external = context->get().external;
    if (has_streamed_buffers) {
      if (weight_loader::streaming::IsStreamedPacking(
              external->packing.c_str())) {
        continue;
      }
      if (LiteRtStatus status = weight_loader_->PrepareAccessForBuffer(
              external->id, request, &env);
          status != kLiteRtStatusOk) {
        return litert::Unexpected(
            status,
            absl::StrCat("External weight loader: failed to map external "
                         "buffer id ",
                         external->id, " for compilation"));
      }
    }
    ++num_mapped;
    const weight_loader::WeightAccess* access =
        weight_loader_->GetExternalWeightByBuffer(external->id);
    LiteRtTensorBuffer host_buffer =
        access != nullptr ? access->GetHostBuffer() : nullptr;
    void* host_memory = nullptr;
    if (host_buffer == nullptr ||
        LiteRtGetTensorBufferHostMemory(host_buffer, &host_memory) !=
            kLiteRtStatusOk ||
        host_memory == nullptr) {
      return litert::Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrCat("External weight loader: no host mapping for external "
                       "buffer id ",
                       external->id));
    }
    LITERT_RETURN_IF_ERROR(buffers->SetNonOwnedBuffer(
        id, litert::BufferRef<uint8_t>(host_memory, external->length)));
  }
  // The runtime initialization keeps using this loader: the serialized model
  // refers to the same external buffer ids.
  jit_compilation_options->weight_loader = weight_loader_;
  LITERT_LOG(LITERT_INFO,
             "External weight loader: %zu external constants mapped for "
             "compilation, %zu streamed",
             num_mapped, external_ids.size() - num_mapped);
  return {};
}

namespace {

// The streamed external buffers of `model`: those that its constants refer
// to, and those that only its flatbuffer still lists (a model that was
// compiled ahead of time has no constant left for a bank that a compiled
// partition reads).
std::vector<litert::internal::StreamedBufferInfo> CollectStreamedBuffers(
    LiteRtModelT& model) {
  std::vector<litert::internal::StreamedBufferInfo> streamed;
  const std::vector<std::string>& groups = model.ExternalBufferGroups();
  auto* buffers = model.Buffers();
  for (LiteRtModelT::BufferId id = 1; id < buffers->NumBuffers(); ++id) {
    auto context = buffers->GetContext(id);
    if (!context || !context->get().external.has_value()) {
      continue;
    }
    const auto& external = *context->get().external;
    if (!weight_loader::streaming::IsStreamedPacking(
            external.packing.c_str())) {
      continue;
    }
    litert::internal::StreamedBufferInfo info;
    info.external_buffer_id = external.id;
    info.model_buffer_id = static_cast<int32_t>(id);
    info.packing = external.packing;
    if (external.group < groups.size()) {
      info.group_name = groups[external.group];
    }
    info.group_offset = external.offset;
    info.length = external.length;
    streamed.push_back(std::move(info));
  }

  const tflite::Model* packed_model =
      litert::internal::GetTflFlatbuffer(model).PackedModel();
  if (packed_model != nullptr && packed_model->external_buffers() != nullptr) {
    const auto* packed_groups = packed_model->external_buffer_groups();
    for (const tflite::ExternalBuffer* external :
         *packed_model->external_buffers()) {
      if (external == nullptr || external->packing() == nullptr ||
          !weight_loader::streaming::IsStreamedPacking(
              external->packing()->c_str())) {
        continue;
      }
      litert::internal::StreamedBufferInfo info;
      info.external_buffer_id = external->id();
      info.model_buffer_id = -1;
      info.packing = external->packing()->str();
      if (packed_groups != nullptr &&
          external->group() < packed_groups->size() &&
          packed_groups->Get(external->group()) != nullptr &&
          packed_groups->Get(external->group())->name() != nullptr) {
        info.group_name = packed_groups->Get(external->group())->name()->str();
      }
      info.group_offset = external->offset();
      info.length = external->length();
      // After the constants: Build() keeps the first of an id, and adds the
      // model buffer id of a later one.
      streamed.push_back(std::move(info));
    }
  }
  return streamed;
}

}  // namespace

Expected<void> LiteRtCompiledModelT::PublishWeightStreamSources(
    LiteRtModelT& model, LiteRtOptions options) {
  // The values of the weight streaming options are runtime settings: they
  // never change the compilation cache key.
  litert::internal::SetConstantHashOnWeightStreamingOptions(options->options);

  std::vector<litert::internal::StreamedBufferInfo> streamed =
      CollectStreamedBuffers(model);
  if (streamed.empty()) {
    return {};
  }
  LITERT_ASSIGN_OR_RETURN(
      const std::vector<litert::internal::WeightBankDescriptor> banks,
      litert::internal::GetWeightBankDescriptors(options->options));

  // The loader that tells where the other streamed buffers are. It is the
  // loader that the compilation and the runtime go on to use.
  if (options->weight_loader != nullptr) {
    weight_loader_ = options->weight_loader;
  } else if (const tflite::Model* packed_model =
                 litert::internal::GetTflFlatbuffer(model).PackedModel();
             packed_model != nullptr) {
    weight_loader_owned_ = weight_loader::CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), packed_model, model_directory_,
        std::move(options->scoped_weight_source),
        static_cast<const weight_loader::WeightInMemoryMap*>(
            options->weight_in_memory_map),
        std::static_pointer_cast<weight_loader::WebWeightUploader>(
            options->web_weight_uploader));
    weight_loader_ = weight_loader_owned_.get();
  }

  LITERT_ASSIGN_OR_RETURN(weight_stream_sources_,
                          litert::internal::WeightStreamSources::Build(
                              std::move(streamed), banks, weight_loader_));
  LITERT_ASSIGN_OR_RETURN(LiteRtOpaqueOptions node,
                          weight_stream_sources_->CreateOptionsNode());
  if (LiteRtStatus status = LiteRtAppendOpaqueOptions(&options->options, node);
      status != kLiteRtStatusOk) {
    LiteRtDestroyOpaqueOptions(node);
    return litert::Unexpected(
        status, "Failed to attach the weight stream source table");
  }
  // Share the loader with the compilation and runtime steps of Create();
  // Create() restores options->weight_loader before returning so the caller's
  // options never retain a pointer to weight_loader_owned_.
  if (options->weight_loader == nullptr) {
    options->weight_loader = weight_loader_;
  }
  LITERT_LOG(LITERT_INFO,
             "Weight streaming: %zu streamed external buffers located",
             weight_stream_sources_->size());
  return {};
}

bool LiteRtCompiledModelT::IsUnmappedStreamedBuffer(
    uint32_t external_buffer_id) const {
  if (weight_stream_sources_ == nullptr || weight_loader_ == nullptr) {
    return false;
  }
  const weight_loader::WeightInfo* info =
      weight_loader_->FindWeightInfoByBuffer(external_buffer_id);
  return info != nullptr &&
         weight_loader::streaming::IsStreamedPacking(info->packing);
}

Expected<void> LiteRtCompiledModelT::RestoreExternalWeightsForCpu() {
  if (!weight_loader_) {
    return {};
  }

  // Iterate through all subgraphs and restore external weights to tensors.
  for (int subgraph_idx = 0; subgraph_idx < interp_->subgraphs_size();
       ++subgraph_idx) {
    auto* subgraph = interp_->subgraph(subgraph_idx);
    const auto& external_buffer_ids =
        subgraph->GetExternalTensorBufferIdentifiers();

    for (const auto& [tensor_index, external_buffer_id] : external_buffer_ids) {
      const weight_loader::WeightAccess* weight_access =
          weight_loader_->GetExternalWeightByBuffer(external_buffer_id);
      if ((weight_access == nullptr ||
           weight_access->GetHostBuffer() == nullptr) &&
          IsUnmappedStreamedBuffer(external_buffer_id)) {
        // A streamed buffer whose op was left on the CPU: map it now, as a
        // CPU-only model does, and let the operating system page it in.
        weight_loader::WeightAccessRequest request;
        request.cpu = true;
        if (LiteRtStatus status = weight_loader_->PrepareAccessForBuffer(
                external_buffer_id, request, env_);
            status != kLiteRtStatusOk) {
          return litert::Unexpected(
              status, absl::StrCat("Failed to map streamed external buffer id ",
                                   external_buffer_id, " for the CPU (tensor ",
                                   tensor_index, ")"));
        }
        weight_access =
            weight_loader_->GetExternalWeightByBuffer(external_buffer_id);
      }
      if (!weight_access) {
        return litert::Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrCat("Failed to get external weight for buffer id ",
                         external_buffer_id, " (tensor ", tensor_index, ")"));
      }

      LiteRtTensorBuffer host_buffer = weight_access->GetHostBuffer();
      if (!host_buffer) {
        return litert::Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrCat("Host tensor buffer is null for buffer id ",
                         external_buffer_id, " (tensor ", tensor_index, ")"));
      }

      void* host_memory_addr = nullptr;
      if (LiteRtGetTensorBufferHostMemory(host_buffer, &host_memory_addr) !=
          kLiteRtStatusOk) {
        return litert::Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrCat("Failed to get host memory for buffer id ",
                         external_buffer_id, " (tensor ", tensor_index, ")"));
      }

      TfLiteTensor* tensor = subgraph->tensor(tensor_index);
      if (!tensor) {
        return litert::Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrCat("Tensor ", tensor_index, " not found in subgraph ",
                         subgraph_idx));
      }

      // Set the tensor data to point to the external weight buffer.
      // We use kTfLiteMmapRo allocation type so TFLite engine and delegates
      // treat the external buffer as guaranteed, immutable read-only data.
      // The memory is owned by weight_loader_ and stays valid until
      // weight_loader_ is destroyed.
      tensor->data.raw = static_cast<char*>(host_memory_addr);
      tensor->allocation_type = kTfLiteMmapRo;

      LITERT_LOG(LITERT_DEBUG,
                 "Restored external weight: subgraph=%d, tensor=%zu, "
                 "external_buffer_id=%u, addr=%p",
                 subgraph_idx, tensor_index, external_buffer_id,
                 host_memory_addr);
    }
  }
  return {};
}
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

namespace {

int GetAllocationFd(const tflite::Allocation* allocation) {
  if (allocation != nullptr &&
      allocation->type() == tflite::Allocation::Type::kMMap) {
    auto& mmap_allocation =
        static_cast<const tflite::MMAPAllocation&>(*allocation);
    return mmap_allocation.fd();
  }
  return -1;
}

// Maps the TFLite allocation backing the flatbuffer to the ABI-stable
// LiteRtModelAllocationType that is forwarded to delegates / vendor runtimes.
LiteRtModelAllocationType GetModelAllocationType(
    const tflite::Allocation* allocation) {
  if (allocation == nullptr) {
    return kLiteRtModelAllocationTypeUnknown;
  }
  switch (allocation->type()) {
    case tflite::Allocation::Type::kMMap:
      return kLiteRtModelAllocationTypeFileBackedMmap;
    case tflite::Allocation::Type::kFileCopy:
    case tflite::Allocation::Type::kMemory:
      return kLiteRtModelAllocationTypeHostMemory;
  }
  return kLiteRtModelAllocationTypeUnknown;
}

Expected<ModelSourceInfo> GetModelSourceInfoFromAllocation(
    const tflite::Allocation* allocation) {
  if (allocation == nullptr ||
      allocation->type() != tflite::Allocation::Type::kMMap) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Model allocation is not file-backed");
  }

  const auto& mmap_allocation =
      static_cast<const tflite::MMAPAllocation&>(*allocation);
  const int fd = mmap_allocation.fd();
  if (fd < 0) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Model allocation does not expose a valid fd");
  }

  const auto* base = static_cast<const char*>(mmap_allocation.base());
  const auto* mapped_base =
      static_cast<const char*>(mmap_allocation.mmapped_buffer());
  if (base == nullptr || mapped_base == nullptr || base < mapped_base) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Invalid mmap allocation base addresses");
  }

  return ModelSourceInfo{
      .fd = fd,
      .file_offset = mmap_allocation.mmapped_buffer_offset_in_file() +
                     static_cast<size_t>(base - mapped_base),
      .size = mmap_allocation.bytes(),
  };
}

void SetModelSourceInfoFromAllocation(
    const tflite::Allocation* allocation, int& fd, size_t& file_offset,
    size_t& size, LiteRtModelAllocationType& allocation_type) {
  allocation_type = GetModelAllocationType(allocation);
  if (auto model_source = GetModelSourceInfoFromAllocation(allocation);
      model_source.HasValue()) {
    fd = model_source->fd;
    file_offset = model_source->file_offset;
    size = model_source->size;
    return;
  }

  // Fall back to getting the file descriptor if full model source info cannot
  // be extracted. This is applicable when mmap is used but full region
  // metadata is unavailable, or for non-file-backed allocations (where fd will
  // be -1).
  fd = GetAllocationFd(allocation);
  file_offset = 0;
  size = 0;
}

#if !defined(LITERT_DISABLE_NPU)
Expected<std::vector<litert::internal::CompilerPlugin>> TryGetCompilerPlugins(
    LiteRtOptionsT& options, LiteRtEnvironmentT& env,
    LiteRtHwAcceleratorSet hw_accelerators) {
  auto option = env.GetOption(kLiteRtEnvOptionTagCompilerPluginLibraryDir);
  if (!option.has_value() || option->type != kLiteRtAnyTypeString) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Compiler plugin is not configured");
  }
  std::string compiler_plugin_lib_path = option->str_value;
  const std::array<const absl::string_view, 1>
      compiler_plugin_lib_search_paths = {compiler_plugin_lib_path};

  Expected<std::vector<litert::internal::CompilerPlugin>>
      compiler_plugins_expected = litert::internal::CompilerPlugin::LoadPlugins(
          compiler_plugin_lib_search_paths, &env.GetOptions(), &options);

  if (!compiler_plugins_expected) {
    LITERT_LOG(GetLogSeverityForJitCompilationFailure(hw_accelerators),
               "Failed to load compiler plugins: %s",
               compiler_plugins_expected.Error().Message().c_str());
  }
  return compiler_plugins_expected;
}

std::optional<litert::internal::CompilationCache> MaybeCreateCompilationCache(
    LiteRtEnvironmentT& env) {
  std::optional<LiteRtAny> compiler_cache_dir_option =
      env.GetOption(kLiteRtEnvOptionTagCompilerCacheDir);
  if (compiler_cache_dir_option.has_value() &&
      compiler_cache_dir_option->type == kLiteRtAnyTypeString) {
    LITERT_LOG(LITERT_INFO,
               "NPU JIT compilation caching enabled with cache dir: %s",
               compiler_cache_dir_option->str_value);
    auto compilation_cache_expected =
        litert::internal::CompilationCache::Create(
            compiler_cache_dir_option->str_value);
    if (compilation_cache_expected.HasValue()) {
      auto cache = compilation_cache_expected.Value();
      auto max_configs_option =
          env.GetOption(kLiteRtEnvOptionTagCompilerCacheMaxConfigsPerModel);
      if (max_configs_option.has_value() &&
          max_configs_option->type == kLiteRtAnyTypeInt) {
        cache.SetMaxConfigsPerModel(max_configs_option->int_value);
      }
      auto max_size_option =
          env.GetOption(kLiteRtEnvOptionTagCompilerCacheMaxTotalSize);
      if (max_size_option.has_value() &&
          max_size_option->type == kLiteRtAnyTypeInt) {
        cache.SetMaxTotalSize(max_size_option->int_value);
      }
      return cache;
    }
  }
  return std::nullopt;
}
#endif  // !defined(LITERT_DISABLE_NPU)

}  // namespace

Expected<void> LiteRtCompiledModelT::InitializeModel(
    LiteRtModelT& model, LiteRtHwAcceleratorSet hw_accelerators,
    LiteRtOptions options, LiteRtEnvironmentT& env) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Graph Loading");
  // Windows charges a copy-on-write view of the model file in full; the model
  // is written to only through MakeModelBufferWritable. A model for NPU or GPU
  // has its view made read-only: their weights are copied out (to the NPU or
  // the GPU), so the view would otherwise hold a commit charge as large as the
  // inline weights for nothing. A CPU-only model keeps the copy-on-write view,
  // because making it read-only costs initialization time.
  if (hw_accelerators & (kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorGpu)) {
    litert::internal::KeepModelBufferReadOnlyUntilWritten(
        litert::internal::GetTflFlatbuffer(model).Buf().Data());
  }
#if !defined(LITERT_NO_BUILTIN_OPS)
  // Shape specializations were computed from the magic numbers in Create(),
  // which are replaced in place here.
  LITERT_RETURN_IF_ERROR(
      litert::internal::ReplaceMagicNumbersIfAny(env, model));
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

  if (auto source_path = model.SourcePath()) {
    model_directory_ = ExtractDirectory(*source_path);
  } else {
    model_directory_.reset();
  }

  // Recorded before plugins run, for when `fb_model_` is built from the
  // original FlatBuffer; the other paths record the model they build from.
  record_call_graph_ = (hw_accelerators & kLiteRtHwAcceleratorNpu) &&
                       options != nullptr &&
                       !options->selected_signature_keys.empty();
  RecordSubgraphCallGraph(model);

  // A compiler plugin is applied only if its supported hardware overlaps the
  // requested accelerators (see LiteRtGetCompilerPluginSupportedHardware): NPU
  // for all plugins, and GPU for some (e.g. NVIDIA). A CPU-only request can
  // never use one, so it skips loading the plugins, which would otherwise cost
  // initialization time and log errors when a plugin's vendor SDK is not
  // installed.
  const bool maybe_using_compiler_plugin =
      (hw_accelerators & (kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorGpu)) !=
      0;

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // Before a compiler plugin is loaded (it reads the options when it is) and
  // whether or not the model is compiled already: the dispatch library needs
  // the table as well. A CPU-only model maps its streamed buffers instead.
  if (maybe_using_compiler_plugin && options != nullptr) {
    LITERT_RETURN_IF_ERROR(PublishWeightStreamSources(model, options));
  }
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

  // If a compiler plugin may be used then apply the plugins to the model and
  // initialize the compiled model from the translated LiteRt model.
  if (maybe_using_compiler_plugin) {
#if !defined(LITERT_DISABLE_NPU)
    // Check if the model is pre-compiled by looking for LiteRt build stamp.
    // Fall through to the next step if it's pre-compiled, else try to apply
    // plugins to the model.
    if (!IsCompiled(model)) {
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
      if (hw_accelerators & kLiteRtHwAcceleratorNpu) {
        LITERT_RETURN_IF_ERROR(
            ResolveExternalWeightsForCompilation(model, options, env));
      }
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
      Expected<bool> maybe_initialized_model =
          ApplyPluginsWithCaching(model, hw_accelerators, *options, env);
      if (!maybe_initialized_model.HasValue()) {
        return maybe_initialized_model.Error();
      }
      if (maybe_initialized_model.Value() == true) {
        // The compiled model's flatbuffer has initialized by applying the
        // plugins.
        return {};
      }
      // Deliberate fall through, failing to apply plugins is a recoverable
      // error, we will try to initialize the compiled model from the incoming
      // litert model. ApplyPluginsWithCaching() returned the plugins' error
      // above instead when that fallback is refused.
    } else {
      if (env.GetOption(kLiteRtEnvOptionTagCompilerPluginLibraryDir)
              .has_value()) {
        LITERT_LOG(LITERT_WARNING,
                   "Compiler plugin path is provided in the environment, but "
                   "the model is "
                   "pre-compiled. Plugins won't be applied.");
      }
    }
#endif
  }

  const auto& tfl_wrapper = litert::internal::GetTflFlatbuffer(model);
  // Currently, in all situations where litert model was import from a
  // flatbuffer, the litert model will own said flatbuffer and stored it in the
  // OwningBufferRef.

  if (auto tfl_buf = tfl_wrapper.Buf(); tfl_buf.Data() != nullptr) {
    LITERT_LOG(
        LITERT_INFO,
        "Flatbuffer model initialized directly from incoming litert model.");
    fb_model_ = tflite::FlatBufferModel::BuildFromBuffer(
        tfl_buf.StrData(), tfl_buf.Size(), error_reporter_.get());
    SetModelSourceInfoFromAllocation(tfl_wrapper.FlatbufferModel().allocation(),
                                     fb_model_fd_, fb_model_file_offset_,
                                     fb_model_size_, fb_model_allocation_type_);
    return {};
  }

  // If we reach here, it means we weren't able to initialize the compiled
  // model, neither from the incoming litert model nor from a transformed model
  // after applying the plugins.

  return Unexpected(kLiteRtStatusErrorInvalidArgument,
                    "Failed to build flatbuffer from incoming litert model");
}

namespace {

// A utility class that allows appending additional compilation options, but
// only for the duration of a scope.
class ScopedCompilationOptionsModifier {
 public:
  explicit ScopedCompilationOptionsModifier(LiteRtOptions compilation_options)
      : accelerator_options_(&compilation_options->options) {}

  ~ScopedCompilationOptionsModifier() {
    // Remove any option that was appended during the lifetime of this object.
    while (--num_appended_options_ >= 0) {
      LiteRtPopOpaqueOptions(accelerator_options_);
    }
  }

  Expected<void> Append(litert::OpaqueOptions&& accelerator_options) {
    LITERT_RETURN_IF_ERROR(LiteRtAppendOpaqueOptions(
        accelerator_options_, accelerator_options.Release()));
    ++num_appended_options_;
    return {};
  }

 private:
  LiteRtOpaqueOptions* const accelerator_options_;
  int num_appended_options_ = 0;
};

LITERT_NO_CFI_CHECK LiteRtStatus
GetAcceleratorHardwareSupport(LiteRtAcceleratorT* accelerator,
                              LiteRtHwAcceleratorSet* supported_hardware) {
  return accelerator->GetHardwareSupport(accelerator, supported_hardware);
}

LITERT_NO_CFI_CHECK LiteRtStatus
GetAcceleratorName(LiteRtAcceleratorT* accelerator, const char** name) {
  return accelerator->GetName(accelerator, name);
}

LITERT_NO_CFI_CHECK LiteRtStatus CreateAcceleratorDelegate(
    LiteRtRuntimeContext* runtime_context, LiteRtEnvironmentT* env,
    LiteRtAcceleratorT* accelerator, LiteRtOptions compilation_options,
    LiteRtDelegateWrapper* delegate) {
  return accelerator->CreateDelegate(runtime_context, env, accelerator,
                                     compilation_options, delegate);
}

LITERT_NO_CFI_CHECK LiteRtStatus GetAcceleratorHooks(
    LiteRtAcceleratorT* accelerator, LiteRtRuntimeContext* runtime_context,
    LiteRtDelegateWrapper delegate, LiteRtHook* hook, void** user_data) {
  return accelerator->GetHooks(runtime_context, delegate, hook, user_data);
}

}  // namespace

Expected<LiteRtCompiledModelT::Ptr> LiteRtCompiledModelT::Create(
    LiteRtEnvironmentT* env, LiteRtModel model,
    LiteRtOptions jit_compilation_options) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Creation");
  if (!jit_compilation_options) {
    return litert::ErrorStatusBuilder::InvalidArgument()
           << "No compilation options passed.";
  }

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // `InitializeModel()` and `InitializeRuntime()` may temporarily publish the
  // compiled model's owned `WeightLoader` on `jit_compilation_options` so
  // delegates can read it during creation. Restore the caller's original
  // pointer on exit so reusing `jit_compilation_options` never observes a
  // dangling pointer once the compiled model is destroyed (or on error).
  weight_loader::WeightLoader* const original_weight_loader =
      jit_compilation_options->weight_loader;
  auto restore_weight_loader =
      absl::MakeCleanup([jit_compilation_options, original_weight_loader] {
        jit_compilation_options->weight_loader = original_weight_loader;
      });
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

  auto compiled_model = std::make_unique<LiteRtCompiledModelT>(env);

  LiteRtHwAcceleratorSet hardware_accelerators = kLiteRtHwAcceleratorNone;
  LITERT_RETURN_IF_ERROR(LiteRtGetOptionsHardwareAccelerators(
      jit_compilation_options, &hardware_accelerators));

  if (hardware_accelerators == kLiteRtHwAcceleratorNone) {
    return litert::ErrorStatusBuilder::InvalidArgument()
           << "No acceleration provided.";
  }

  // Decode selection before model conversion, not only before delegation.
  // Otherwise JIT retains inactive graphs and copies their weights again.
  auto opaque_options = litert::OpaqueOptions::WrapCObject(
      jit_compilation_options->options, litert::OwnHandle::kNo);
  if (auto data = litert::FindOpaqueData<const char>(
          opaque_options, LiteRtRuntimeOptionsT::Identifier());
      data) {
    LiteRtRuntimeOptionsT runtime_options;
    absl::string_view serialized_options(*data);
    if (ParseLiteRtRuntimeOptions(serialized_options.data(),
                                  serialized_options.size(),
                                  &runtime_options) == kLiteRtStatusOk) {
      if (!runtime_options.selected_signature_keys.empty()) {
        jit_compilation_options->selected_signature_keys =
            std::move(runtime_options.selected_signature_keys);
      }
#if !defined(LITERT_DISABLE_NPU)
      compiled_model->fail_on_compiler_plugin_error_ =
          runtime_options.fail_on_compiler_plugin_error;
#endif  // !defined(LITERT_DISABLE_NPU)
    }
  }

  // "Add" mode shape specializations. They are resolved here because they
  // depend on the magic numbers of the model, which InitializeModel() replaces.
  if (auto data = litert::FindOpaqueData<const char>(
          opaque_options, LiteRtCompilerOptionsT::Identifier());
      data && absl::StrContains(*data, "shape_specializations")) {
    // A name in the options may contain that substring too, so they are
    // parsed to tell.
    LiteRtCompilerOptionsT compiler_options;
    absl::string_view serialized_options(*data);
    LITERT_RETURN_IF_ERROR(litert::internal::ParseLiteRtCompilerOptions(
        serialized_options.data(), serialized_options.size(),
        &compiler_options));
    if (compiler_options.HasShapeSpecializations()) {
#if !defined(LITERT_NO_BUILTIN_OPS)
      // TODO: b/582311047 - Reject a source signature whose input shapes are
      // also refined in place (`*_input_shapes`).
      if (IsCompiled(*model)) {
        // Its dispatch ops were compiled for the shapes of the model.
        return Error(kLiteRtStatusErrorUnsupported,
                     "Shape specializations are not supported for models "
                     "compiled for NPU yet.");
      }
      const LiteRtMagicNumberConfigs* magic_number_configs = nullptr;
      if (auto option =
              env->GetOption(kLiteRtEnvOptionTagMagicNumberConfigs)) {
        magic_number_configs =
            reinterpret_cast<const LiteRtMagicNumberConfigs*>(
                option->ptr_value);
      }
      LITERT_ASSIGN_OR_RETURN(
          auto shape_specializations,
          litert::internal::BuildSubgraphsWithSpecializedShapes(
              *model, magic_number_configs,
              compiler_options.shape_specializations));
      // A new signature that is not selected could never be used. Checked
      // here, before the model is changed and the interpreter is built.
      const std::vector<std::string>& selected_keys =
          jit_compilation_options->selected_signature_keys;
      for (const litert::internal::SubgraphWithSpecializedShapes&
               specialization : shape_specializations) {
        const std::string& key = specialization.subgraph.signature_key;
        if (!selected_keys.empty() &&
            !absl::c_linear_search(selected_keys, key)) {
          return Error(
              kLiteRtStatusErrorInvalidArgument,
              absl::StrCat("Shape specialization '", key,
                           "' adds a signature that is not selected. Add it "
                           "to the selected signatures or remove the shape "
                           "specialization."));
        }
      }
      if (!shape_specializations.empty()) {
        compiled_model->shape_specializations_ = std::make_shared<
            const std::vector<litert::internal::SubgraphWithSpecializedShapes>>(
            std::move(shape_specializations));
      }
#else
      return Error(kLiteRtStatusErrorUnsupported,
                   "Shape specializations need the builtin ops.");
#endif  // !defined(LITERT_NO_BUILTIN_OPS)
    }
  }

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // InitializeModel() attaches the weight stream source table to the options
  // of a model with streamed buffers, and may temporarily publish the
  // compiled model's own weight loader on `jit_compilation_options` while
  // compilation and delegates run. Both are undone on every way out of this
  // function: the table payload and `weight_loader_owned_` belong to the
  // compiled model, and the table's file handles to this call. Declared
  // before the modifier below, so that it runs after it and finds the node at
  // the end of the list again.
  weight_loader::WeightLoader* const caller_weight_loader =
      jit_compilation_options->weight_loader;
  auto restore_weight_streaming_options = absl::MakeCleanup([&]() {
    jit_compilation_options->weight_loader = caller_weight_loader;
    if (!litert::internal::PopWeightStreamSourcesNode(
            &jit_compilation_options->options)) {
      LITERT_LOG(LITERT_ERROR,
                 "The weight stream sources node is not at the end of the "
                 "options and cannot be removed.");
    }
  });
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

  LITERT_RETURN_IF_ERROR(compiled_model->InitializeModel(
      *model, hardware_accelerators, jit_compilation_options, *env));
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  if (compiled_model->weight_stream_sources_ != nullptr) {
    // The model that the buffer ids belong to is compiled, or was not for a
    // plugin to see: from here on a buffer is known by its external id.
    compiled_model->weight_stream_sources_->ClearModelBufferIds();
  }
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

  LITERT_RETURN_IF_ERROR(compiled_model->InitializeRuntime(
      env, hardware_accelerators, jit_compilation_options));
  if (compiled_model->GetModelBase() == nullptr) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to initialize model memory.");
  }

  // Publish how the model memory was allocated so that delegates (and the
  // vendor runtimes behind them) know whether model pages may be discarded.
  compiled_model->buffer_context_->SetModelAllocationType(
      compiled_model->fb_model_allocation_type_);

  ScopedCompilationOptionsModifier scoped_modifier(jit_compilation_options);

  {
    // Add information about the model allocation to the opaque chain.
    LITERT_ASSIGN_OR_RETURN(auto dispatch_options,
                            DispatchDelegateOptions::Create());
    LITERT_RETURN_IF_ERROR(
        dispatch_options.SetAllocBase(compiled_model->GetModelBase()));
    LITERT_RETURN_IF_ERROR(
        dispatch_options.SetAllocBaseFd(compiled_model->fb_model_fd_));
#if !defined(LITERT_DISABLE_NPU)
    if (compiled_model->apply_plugins_result_.has_value()) {
      for (const auto& [name, handle] :
           compiled_model->apply_plugins_result_->jit_executable_handles) {
        LITERT_RETURN_IF_ERROR(dispatch_options.AddExecHandle(name, handle));
      }
    }
#endif  // !defined(LITERT_DISABLE_NPU)
    if (compiled_model->fb_model_fd_ >= 0 &&
        compiled_model->fb_model_size_ > 0) {
      LITERT_RETURN_IF_ERROR(dispatch_options.SetAllocBaseFileOffset(
          compiled_model->fb_model_file_offset_));
      LITERT_RETURN_IF_ERROR(
          dispatch_options.SetAllocBaseSize(compiled_model->fb_model_size_));
    }
#if !defined(LITERT_DISABLE_NPU)
    // Only needed when delegating to NPU. Skip when a failed JIT plugin
    // invalidated `*model` and we fell back to the original FlatBuffer.
    if (!compiled_model->jit_model_invalidated_) {
      LITERT_ASSIGN_OR_RETURN(
          litert::internal::DispatchDelegateVendorOptions vendor_options,
          litert::internal::BuildDispatchDelegateVendorOptions(*model));
      if (!vendor_options.FunctionMappings().empty()) {
        const char* identifier = nullptr;
        void* payload = nullptr;
        void (*payload_deleter)(void*) = nullptr;
        LITERT_RETURN_IF_ERROR(vendor_options.GetOpaqueOptionsData(
            &identifier, &payload, &payload_deleter));
        auto cleaner = absl::MakeCleanup([&] {
          if (payload_deleter != nullptr && payload != nullptr) {
            payload_deleter(payload);
          }
        });
        LITERT_ASSIGN_OR_RETURN(
            litert::OpaqueOptions vendor_node,
            litert::OpaqueOptions::Create(identifier, payload,
                                          payload_deleter));
        std::move(cleaner).Cancel();
        LITERT_RETURN_IF_ERROR(scoped_modifier.Append(std::move(vendor_node)));
      }
    }
#endif  // !defined(LITERT_DISABLE_NPU)
    // When only a subset of signatures is selected, tell the dispatch delegate
    // which dispatch functions can be invoked, so that it can let the Dispatch
    // API skip loading the others.
    if (!compiled_model->selected_signature_keys_.empty()) {
      LITERT_RETURN_IF_ERROR(dispatch_options.SetExpectedFunctionNames(
          GetExpectedDispatchFunctionNames(
              *compiled_model->interp_,
              compiled_model->active_subgraph_indices_)));
    }
    LITERT_RETURN_IF_ERROR(scoped_modifier.Append(std::move(dispatch_options)));
  }

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // Load and restore external weights for CPU execution before delegates are
  // applied. This ensures that XNNPack and other CPU delegates can see the
  // weight data.
  bool should_restore_cpu = false;
#if defined(__EMSCRIPTEN__)
  // On Web, only restore if CPU is the only requested accelerator,
  // as we want to avoid loading weights to CPU when streaming to GPU.
  should_restore_cpu = (hardware_accelerators & kLiteRtHwAcceleratorCpu) &&
                       !(hardware_accelerators &
                         (kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorNpu));
#else
  // On non-Web, always restore to support fallback and constant sharing.
  should_restore_cpu = (hardware_accelerators & kLiteRtHwAcceleratorCpu);
#endif

  if (should_restore_cpu) {
    LITERT_RETURN_IF_ERROR(compiled_model->RestoreExternalWeightsForCpu());
  }
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

  const bool npu_requested = hardware_accelerators & kLiteRtHwAcceleratorNpu;
  const bool has_npu_ops = compiled_model->HasNpuOps();

  if (npu_requested && has_npu_ops) {
    // Gives the user a warning if they are trying to use NPU without setting
    // the dispatch library directory.
    auto dispatch_lib_dir =
        env->GetOption(kLiteRtEnvOptionTagDispatchLibraryDir);
    if (!dispatch_lib_dir.has_value()) {
      LITERT_LOG(
          LITERT_WARNING,
          "You should provide the `DispatchLibraryDir` option to use NPU.");
    }
  }

  compiled_model->delegation_metrics_.total_node_count =
      compiled_model->CountTotalNodes();
  GraphCounts prev_counts = {
      .undelegated_nodes = compiled_model->delegation_metrics_.total_node_count,
      .partitions = 0,
  };
  int cpu_delegated_node_count = 0;
  // Hardware supported by any accelerator registered in the environment, used
  // to explain a compilation failure when a requested accelerator is missing.
  LiteRtHwAcceleratorSet registered_hardware = kLiteRtHwAcceleratorNone;

  // Apply accelerators matching the requested hardware support to the
  // model in the order they were registered.
  for (auto& accelerator : env->GetAcceleratorRegistry()) {
    bool delegate_responsible_for_jit = false;
    LITERT_RETURN_IF_ERROR(
        LiteRtIsAcceleratorDelegateResponsibleForJitCompilation(
            accelerator.get(), &delegate_responsible_for_jit));

    LiteRtHwAcceleratorSet accelerator_supported_hardware;
    LITERT_RETURN_IF_ERROR(GetAcceleratorHardwareSupport(
        accelerator.get(), &accelerator_supported_hardware));
    registered_hardware |= accelerator_supported_hardware;

    // We don't apply the delegate if:
    //   - the delegate is responsible for JIT compilation
    //   - and JIT has not been requested for the hardware it supports.
    if (delegate_responsible_for_jit &&
        !(hardware_accelerators & accelerator_supported_hardware)) {
      continue;
    }

    const bool is_npu_accelerator =
        accelerator_supported_hardware & kLiteRtHwAcceleratorNpu;

    // For NPU accelerator (which handles AOT-compiled dispatch ops), don't
    // apply if the model has no NPU ops.
    if (is_npu_accelerator && !has_npu_ops) {
      continue;
    }

    const char* accelerator_name = nullptr;
    if (GetAcceleratorName(accelerator.get(), &accelerator_name) !=
            kLiteRtStatusOk ||
        !accelerator_name) {
      accelerator_name = "";
      LITERT_LOG(LITERT_WARNING, "Failed to get name for accelerator");
    } else {
      LITERT_LOG(LITERT_DEBUG, "Apply accelerator %s", accelerator_name);
    }

    {
      LITERT_PERFETTO_TRACE_EVENT("CompiledModel Delegate Graph Conversion");
      LiteRtDelegateWrapper delegate_wrapper = nullptr;
      LITERT_RETURN_IF_ERROR(CreateAcceleratorDelegate(
          LrtGetRuntimeContext(), env, accelerator.get(),
          jit_compilation_options, &delegate_wrapper));
      if (delegate_wrapper == nullptr) {
        continue;
      }

      TfLiteOpaqueDelegate* delegate_ptr = nullptr;
      LiteRtUnwrapDelegate(delegate_wrapper, &delegate_ptr);

      auto delegate = std::unique_ptr<LiteRtDelegateWrapperT,
                                      void (*)(LiteRtDelegateWrapper)>{
          delegate_wrapper, &LiteRtDestroyDelegateWrapper};

      if (accelerator->GetHooks != nullptr) {
        LiteRtHook hook = nullptr;
        void* user_data = nullptr;
        LiteRtStatus status =
            GetAcceleratorHooks(accelerator.get(), LrtGetRuntimeContext(),
                                delegate_wrapper, &hook, &user_data);
        if (status == kLiteRtStatusOk && hook != nullptr) {
          LITERT_LOG(LITERT_INFO,
                     "Successfully retrieved and registered vendor hooks in "
                     "CompiledModel.");
          LiteRtProfilerT* profiler = compiled_model->GetOrCreateProfiler();
          compiled_model->interp_->SetProfiler(profiler);
          profiler->RegisterHook(hook, user_data);
          profiler->TriggerHook(kLiteRtHookTypeCompilerStart, nullptr, 0);
        } else if (status != kLiteRtStatusOk) {
          LITERT_LOG(LITERT_ERROR, "Failed to get hooks from accelerator: %d",
                     status);
        } else {
          LITERT_LOG(LITERT_INFO, "Accelerator returned null hooks.");
        }
      }

      // Register first: the delegate must outlive the interpreter even when
      // ModifyGraphWithDelegate fails and leaves delegate kernels in the graph.
      compiled_model->RegisterDelegate({std::move(delegate),
                                        accelerator->StartMetricsCollection,
                                        accelerator->StopMetricsCollection});

      if (compiled_model->interp_->ModifyGraphWithDelegate(
              delegate_ptr, compiled_model->active_subgraph_indices_) !=
          kTfLiteOk) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Failed to modify graph with delegate");
      }

      GraphCounts counts = compiled_model->GetGraphCounts();
      int delegated_ops =
          prev_counts.undelegated_nodes - counts.undelegated_nodes;
      int partitions = counts.partitions - prev_counts.partitions;
      prev_counts = counts;

      if (accelerator_supported_hardware & kLiteRtHwAcceleratorCpu) {
        cpu_delegated_node_count += delegated_ops;
      }

      compiled_model->delegation_metrics_.accelerators.push_back(
          LiteRtAcceleratorDelegationMetricsT{
              /*accelerator_name=*/accelerator_name,
              /*hardware_type=*/accelerator_supported_hardware,
              /*delegated_node_count=*/delegated_ops,
              /*partition_count=*/partitions,
          });

      if (compiled_model->profiler_ != nullptr) {
        compiled_model->profiler_->TriggerHook(kLiteRtHookTypeCompilerStop,
                                               nullptr, 0);
      }
    }
  }

  compiled_model->non_cpu_fully_delegated_ =
      (cpu_delegated_node_count == 0) &&
      (prev_counts.undelegated_nodes == 0) &&
      (compiled_model->delegation_metrics_.total_node_count > 0);

  if (!(hardware_accelerators & kLiteRtHwAcceleratorCpu) &&
      prev_counts.undelegated_nodes > 0) {
    // If none of the requested accelerators is registered in the environment,
    // e.g. because the device is not on the GPU compatibility list, no op was
    // delegated. Say so instead of suggesting a CPU fallback for "some" ops.
    // When at least one requested accelerator is registered, the failure is a
    // real partial delegation and is reported as such below.
    const LiteRtHwAcceleratorSet requested_hardware =
        hardware_accelerators &
        (kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorNpu);
    if (requested_hardware != kLiteRtHwAcceleratorNone &&
        (requested_hardware & registered_hardware) ==
            kLiteRtHwAcceleratorNone) {
      std::string names;
      std::string hints;
      if (requested_hardware & kLiteRtHwAcceleratorGpu) {
        absl::StrAppend(&names, "GPU");
        absl::StrAppend(&hints,
                        " The GPU accelerator is not registered on devices "
                        "that are not on the GPU compatibility list.");
      }
      if (requested_hardware & kLiteRtHwAcceleratorNpu) {
        absl::StrAppend(&names, names.empty() ? "" : " or ", "NPU");
        absl::StrAppend(&hints,
                        " The NPU accelerator is not registered when no vendor "
                        "dispatch library is found (see the DispatchLibraryDir "
                        "environment option).");
      }
      return Error(
          kLiteRtStatusErrorCompilation,
          absl::StrCat(
              "No ", names,
              " accelerator is registered in the LiteRT environment, so the "
              "model cannot run on it. The accelerator may be unavailable on "
              "this device or disabled by the environment options.",
              hints,
              " Add kLiteRtHwAcceleratorCpu to the compilation accelerator set "
              "to fall back to the CPU."));
    }
    return Error(
        kLiteRtStatusErrorCompilation,
        "Some ops are not accelerated. Add kLiteRtHwAcceleratorCpu to the "
        "compilation accelerator set to allow using the CPU to run those.");
  }
#if !defined(LITERT_NO_BUILTIN_OPS)
  if (compiled_model->shape_specializations_ != nullptr) {
    LITERT_RETURN_IF_ERROR(
        compiled_model->CheckSpecializationsFullyDelegated());
    LITERT_RETURN_IF_ERROR(
        compiled_model->AppendSignaturesWithSpecializedShapes(*model));
  }
#endif  // !defined(LITERT_NO_BUILTIN_OPS)
  compiled_model->CheckCpuTensors();
  return compiled_model;
}

Expected<void> LiteRtCompiledModelT::InitializeActiveSubgraphs(
    LiteRtOptions options) {
  auto release_call_graph =
      absl::MakeCleanup([this] { fb_call_graph_.reset(); });
  active_subgraph_indices_.clear();
  selected_signature_keys_.clear();

  if (options == nullptr || options->selected_signature_keys.empty()) {
    active_subgraph_indices_.reserve(interp_->subgraphs_size());
    for (int subgraph_index = 0; subgraph_index < interp_->subgraphs_size();
         ++subgraph_index) {
      active_subgraph_indices_.push_back(subgraph_index);
    }
    return {};
  }

  const std::vector<std::string>& selected_keys =
      options->selected_signature_keys;
  if (selected_keys.empty()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Selected signature keys must not be empty.");
  }

  selected_signature_keys_.reserve(selected_keys.size());
  absl::flat_hash_set<int> root_subgraph_indices;
  root_subgraph_indices.reserve(selected_keys.size());

  const bool has_signature_defs = !interp_->signature_keys().empty();
  for (const std::string& signature_key : selected_keys) {
    int subgraph_index = -1;
    if (!has_signature_defs && signature_key == litert::kDefaultSignatureKey) {
      subgraph_index = 0;
    } else {
      subgraph_index =
          interp_->GetSubgraphIndexFromSignature(signature_key.c_str());
    }
    if (subgraph_index < 0) {
      return Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Unknown selected signature key: ", signature_key, "."));
    }
    if (subgraph_index >= interp_->subgraphs_size()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        absl::StrCat("Selected signature '", signature_key,
                                     "' references invalid subgraph index ",
                                     subgraph_index, "."));
    }
    selected_signature_keys_.insert(signature_key);
    root_subgraph_indices.insert(subgraph_index);
  }

  // The call graph is only recorded for NPU (see `record_call_graph_`).
  absl::flat_hash_set<int> dispatch_subgraphs;
  if (fb_call_graph_.has_value()) {
    for (int i = 0; i < interp_->subgraphs_size(); ++i) {
      if (HasDispatchOp(*interp_->subgraph(i))) {
        dispatch_subgraphs.insert(i);
      }
    }
  }
  active_subgraph_indices_ = litert::internal::ActiveSubgraphIndices(
      fb_call_graph_, root_subgraph_indices, dispatch_subgraphs,
      interp_->subgraphs_size());
  return {};
}

namespace litert::internal {

std::vector<int> ActiveSubgraphIndices(
    const std::optional<SubgraphCallGraph>& call_graph,
    const absl::flat_hash_set<int>& roots,
    const absl::flat_hash_set<int>& dispatch_subgraphs, int num_subgraphs) {
  absl::flat_hash_set<int> active = roots;
  if (!dispatch_subgraphs.empty() && call_graph.has_value()) {
    if (call_graph->callees.size() == static_cast<size_t>(num_subgraphs)) {
      const std::vector<int32_t> root_indices(roots.begin(), roots.end());
      const auto closure = SubgraphClosure(*call_graph, root_indices);
      if (absl::c_any_of(closure, [&](int32_t index) {
            return !roots.contains(index) && dispatch_subgraphs.contains(index);
          })) {
        active.insert(closure.begin(), closure.end());
      }
    } else {
      LITERT_LOG(LITERT_WARNING,
                 "Subgraph call graph has %zu subgraphs but the interpreter "
                 "has %d; only the selected signatures' own subgraphs are "
                 "active.",
                 call_graph->callees.size(), num_subgraphs);
    }
  }
  std::vector<int> indices(active.begin(), active.end());
  absl::c_sort(indices);
  return indices;
}

}  // namespace litert::internal

void LiteRtCompiledModelT::RecordSubgraphCallGraph(const LiteRtModelT& model) {
  if (!record_call_graph_) {
    return;
  }
  auto graph = litert::internal::BuildSubgraphCallGraph(model);
  if (!graph) {
    LITERT_LOG(LITERT_WARNING, "Failed to build subgraph call graph: %s",
               graph.Error().Message().c_str());
    fb_call_graph_.reset();
    return;
  }
  fb_call_graph_ = std::move(*graph);
}

Expected<void> LiteRtCompiledModelT::ValidateSignatureIsActive(
    absl::string_view signature_key) const {
  if (selected_signature_keys_.empty() ||
      selected_signature_keys_.contains(signature_key)) {
    return {};
  }
  return Unexpected(
      kLiteRtStatusErrorNotFound,
      absl::StrCat("Signature '", signature_key,
                   "' was not selected when the compiled model was created."));
}

void LiteRtCompiledModelT::MarkSignatureIoTensorsNonCpu() {
  const bool has_signature_defs = !interp_->signature_keys().empty();
  for (const std::string* signature_key : signature_keys_) {
    const int subgraph_index =
        has_signature_defs
            ? interp_->GetSubgraphIndexFromSignature(signature_key->c_str())
            : 0;
    if (subgraph_index < 0 || subgraph_index >= interp_->subgraphs_size()) {
      continue;
    }
    tflite::Subgraph* subgraph = interp_->subgraph(subgraph_index);
    for (const std::vector<int>* io :
         {&subgraph->inputs(), &subgraph->outputs()}) {
      for (int tensor_index : *io) {
        // Subgraph::tensor() returns nullptr for kTfLiteOptionalTensor and
        // out-of-range indices.
        TfLiteTensor* tensor = subgraph->tensor(tensor_index);
        if (tensor == nullptr || tensor->type == kTfLiteString) continue;
        if (tensor->allocation_type == kTfLiteArenaRw ||
            tensor->allocation_type == kTfLiteArenaRwPersistent) {
          tensor->allocation_type = kTfLiteNonCpu;
          tensor->data.data = nullptr;
        }
      }
    }
  }
}

Expected<LiteRtTensorBuffer> LiteRtCompiledModelT::GetBufferForUnboundInput(
    TfLiteTensor* tensor) {
  if (tensor->type == kTfLiteString || tensor->bytes == 0) return nullptr;
  LITERT_ASSIGN_OR_RETURN(const auto tensor_id,
                          GetTensorIdentifier(*interp_, tensor));

  // Only unbound inputs consumed by CPU nodes require runtime-allocated backing
  // memory. Accelerator nodes (GPU, NPU) manage their own tensor buffers and
  // do not require CPU host memory for unbound inputs. Allocating host buffers
  // for them would unnecessarily allocate and touch large blocks of host RAM
  // (e.g. LLM weights).
  if (!cpu_tensors_.contains(tensor_id)) {
    return nullptr;
  }

  auto it = unbound_input_buffers_.find(tensor_id);
  if (it == unbound_input_buffers_.end()) {
    // Never bound by the runtime: leave tensors that already have backing
    // memory (external tensor bindings, accelerator buffers) alone.
    if (tensor->data.raw != nullptr ||
        buffer_context_->GetTensorBuffer(tensor)) {
      return nullptr;
    }
  } else {
    // Reuse the existing buffer unless the tensor has been resized since. The
    // layout must match exactly, otherwise RegisterBuffer() would resize the
    // tensor back to the buffer's shape.
    const LiteRtLayout& layout = it->second->tensor_type().layout;
    absl::Span<const int> tensor_shape;
    if (tensor->dims != nullptr) {
      tensor_shape =
          absl::MakeConstSpan(tensor->dims->data, tensor->dims->size);
    }
    if (absl::MakeConstSpan(layout.dimensions, layout.rank) == tensor_shape) {
      return it->second.get();
    }
  }

  LITERT_ASSIGN_OR_RETURN(
      const LiteRtRankedTensorType tensor_type,
      litert::internal::ConvertTensorType(
          reinterpret_cast<const TfLiteOpaqueTensor*>(tensor)));
  LITERT_ASSIGN_OR_RETURN(
      LiteRtTensorBufferT::Ptr buffer,
      LiteRtTensorBufferT::CreateManaged(
          env_, kLiteRtTensorBufferTypeHostMemory, tensor_type, tensor->bytes));
  LITERT_ASSIGN_OR_RETURN(void* host_memory, buffer->GetHostBuffer());
  std::memset(host_memory, 0, tensor->bytes);
  LITERT_LOG(LITERT_VERBOSE,
             "Bound zero-filled host buffer to unbound input %s",
             tensor->name ? tensor->name : "<unnamed>");
  // Ref-counted ownership: RegisterBuffer() may share it with the buffer
  // context.
  LiteRtTensorBufferPtr& slot = unbound_input_buffers_[tensor_id];
  slot = LiteRtTensorBufferPtr(buffer.release());
  return slot.get();
}

bool LiteRtCompiledModelT::HasNpuOps() const {
#if !defined(LITERT_DISABLE_NPU)
  if (apply_plugins_result_.has_value() &&
      apply_plugins_result_->num_applied_plugins > 0) {
    return true;
  }
#endif  // !defined(LITERT_DISABLE_NPU)
  for (int subgraph_no : active_subgraph_indices_) {
    const auto* const subgraph = interp_->subgraph(subgraph_no);
    if (!subgraph->IsDelegationSkippable() && HasDispatchOp(*subgraph)) {
      return true;
    }
  }
  return false;
}

int LiteRtCompiledModelT::CountTotalNodes() const {
  int total_node_count = 0;
  for (int subgraph_no : active_subgraph_indices_) {
    const auto* const subgraph = interp_->subgraph(subgraph_no);
    if (!subgraph->IsDelegationSkippable()) {
      total_node_count += subgraph->execution_plan().size();
    }
  }
  return total_node_count;
}

LiteRtCompiledModelT::GraphCounts LiteRtCompiledModelT::GetGraphCounts() const {
  GraphCounts counts;
  for (int subgraph_no : active_subgraph_indices_) {
    const auto* const subgraph = interp_->subgraph(subgraph_no);
    if (subgraph->IsDelegationSkippable()) {
      continue;
    }
    const auto& execution_plan = subgraph->execution_plan();
    const auto& nodes_and_registration = subgraph->nodes_and_registration();
    for (int node_index : execution_plan) {
      const TfLiteRegistration& reg = nodes_and_registration[node_index].second;
      if (reg.builtin_code == kTfLiteBuiltinDelegate ||
          (reg.builtin_code == kTfLiteBuiltinCustom &&
           litert::internal::kLiteRtDispatchOpCustomName == reg.custom_name)) {
        counts.partitions++;
      } else {
        counts.undelegated_nodes++;
      }
    }
  }
  return counts;
}

bool LiteRtCompiledModelT::HasNonDelegatedOps() const {
  for (int subgraph_no : active_subgraph_indices_) {
    const auto* const subgraph = interp_->subgraph(subgraph_no);
    if (subgraph->IsDelegationSkippable()) {
      continue;
    }
    const auto& execution_plan = subgraph->execution_plan();
    const auto& nodes_and_registration = subgraph->nodes_and_registration();
    for (int node_index : execution_plan) {
      const TfLiteRegistration& registration =
          nodes_and_registration[node_index].second;
      if (registration.builtin_code != kTfLiteBuiltinDelegate &&
          (registration.builtin_code != kTfLiteBuiltinCustom ||
           litert::internal::kLiteRtDispatchOpCustomName !=
               registration.custom_name)) {
        return true;
      }
    }
  }
  return false;
}

#if !defined(LITERT_NO_BUILTIN_OPS)
Expected<void> LiteRtCompiledModelT::CheckSpecializationsFullyDelegated() {
  for (const litert::internal::SubgraphWithSpecializedShapes& specialization :
       *shape_specializations_) {
    if (!specialization.fully_delegated_only) {
      continue;
    }
    const std::string& key = specialization.subgraph.signature_key;
    const int subgraph_index =
        interp_->GetSubgraphIndexFromSignature(key.c_str());
    if (subgraph_index < 0 ||
        !interp_->subgraph(subgraph_index)->IsFullyDelegated()) {
      return Unexpected(
          kLiteRtStatusErrorUnsupported,
          absl::StrCat(
              "Shape specialization '", key,
              "' has a composite op whose decomposition depends on the "
              "specialized shape, so it must be fully delegated to an "
              "accelerator that implements the composite op (e.g. GPU)."));
    }
  }
  return {};
}

namespace {

// Whether the shapes of the outputs of `runner` are only known once its
// tensors are allocated.
bool OutputShapesNeedAllocation(tflite::SignatureRunner& runner) {
  for (const char* name : runner.subgraph_output_names()) {
    const TfLiteTensor* tensor = runner.output_tensor(name);
    if (tensor == nullptr || tensor->dims == nullptr ||
        tensor->dims->size == 0) {
      return true;
    }
    const TfLiteIntArray* signature = tensor->dims_signature;
    for (int i = 0; signature != nullptr && i < signature->size; ++i) {
      if (signature->data[i] < 0) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

Expected<std::vector<int32_t>> LiteRtCompiledModelT::GetInterpreterTensorShape(
    absl::string_view signature_key, absl::string_view name, bool is_input) {
  tflite::SignatureRunner* runner = GetSignatureRunner(signature_key);
  const std::string tensor_name(name);
  const TfLiteTensor* tensor =
      runner == nullptr ? nullptr
      : is_input        ? runner->input_tensor(tensor_name.c_str())
                        : runner->output_tensor(tensor_name.c_str());
  if (tensor == nullptr || tensor->dims == nullptr) {
    return Unexpected(
        kLiteRtStatusErrorNotFound,
        absl::StrCat("No tensor '", name, "' in signature '", signature_key,
                     "'"));
  }
  return std::vector<int32_t>(tensor->dims->data,
                              tensor->dims->data + tensor->dims->size);
}

Expected<void> LiteRtCompiledModelT::AppendSignaturesWithSpecializedShapes(
    LiteRtModelT& model) {
  for (const litert::internal::SubgraphWithSpecializedShapes& specialization :
       *shape_specializations_) {
    const tflite::InterpreterBuilder::SubgraphSpecialization& spec =
        specialization.subgraph;
    tflite::SignatureRunner* runner = GetSignatureRunner(spec.signature_key);
    if (runner == nullptr) {
      return Unexpected(kLiteRtStatusErrorNotFound,
                        absl::StrCat("No signature runner of shape "
                                     "specialization '",
                                     spec.signature_key, "'"));
    }
    // New input shapes only reach the outputs once the tensors are allocated,
    // even if the model does not mark the outputs as dynamic.
    if (spec.input_dims.empty() && !OutputShapesNeedAllocation(*runner)) {
      continue;
    }
    if (runner->AllocateTensors() != kTfLiteOk) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        absl::StrCat("Failed to allocate tensors of shape "
                                     "specialization '",
                                     spec.signature_key, "'"));
    }
    LITERT_RETURN_IF_ERROR(MarkSignatureAllocationUpToDate(runner));
  }
  // The new signatures report the shapes they have in the interpreter.
  auto shape_of = [this](absl::string_view signature_key,
                         absl::string_view name, bool is_input) {
    return GetInterpreterTensorShape(signature_key, name, is_input);
  };
  LITERT_RETURN_IF_ERROR(
      litert::internal::AppendSignaturesWithSpecializedShapes(
          model, *shape_specializations_, shape_of));
  shape_specializations_.reset();
  return {};
}
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

void LiteRtCompiledModelT::CheckCpuTensors() {
  cpu_tensors_.clear();
  for (int subgraph_no : active_subgraph_indices_) {
    auto* subgraph = interp_->subgraph(subgraph_no);
    auto& execution_plan = subgraph->execution_plan();
    auto& nodes_and_registration = subgraph->nodes_and_registration();
    for (int node_index : execution_plan) {
      const TfLiteNode& node = nodes_and_registration[node_index].first;
      const TfLiteRegistration& registration =
          nodes_and_registration[node_index].second;
      // Don't mark delegate nodes as CPU nodes except for CPU delegates.
      if (registration.builtin_code == kTfLiteBuiltinDelegate &&
          !(registration.custom_name &&
            (registration.custom_name ==
                 absl::string_view("TfLiteXNNPackDelegate") ||
             registration.custom_name ==
                 absl::string_view("YNNPackDelegate")))) {
        continue;
      }
      // Don't mark AOT compiled NPU custom ops as CPU nodes.
      if (registration.builtin_code == kTfLiteBuiltinCustom &&
          registration.custom_name &&
          absl::StrContains(registration.custom_name,
                            litert::internal::kLiteRtDispatchOpCustomName)) {
        continue;
      }
      // Mark inputs of node as CPU tensors.
      for (int i = 0; i < node.inputs->size; ++i) {
        int input_tensor_index = node.inputs->data[i];
        if (input_tensor_index == kTfLiteOptionalTensor) continue;
        cpu_tensors_.insert({subgraph_no, input_tensor_index});
      }
      // Mark outputs of node as CPU tensors.
      for (int i = 0; i < node.outputs->size; ++i) {
        int output_tensor_index = node.outputs->data[i];
        if (output_tensor_index == kTfLiteOptionalTensor) continue;
        cpu_tensors_.insert({subgraph_no, output_tensor_index});
      }
    }
  }
}

#if !defined(LITERT_DISABLE_NPU)
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
namespace {

Expected<void> PrepareExternalWeightsForJit(
    LiteRtModelT& model, LiteRtOptionsT& options, LiteRtEnvironmentT& env,
    const std::optional<std::string>& model_directory,
    std::unique_ptr<weight_loader::WeightLoader>& jit_weight_loader_owned,
    std::vector<litert::internal::BufferManager::BufferId>& bound_buffer_ids,
    std::vector<uint32_t>& prepared_external_buffer_ids) {
  const auto* packed_model =
      litert::internal::GetTflFlatbuffer(model).PackedModel();
  if (packed_model == nullptr || packed_model->external_buffers() == nullptr ||
      packed_model->external_buffers()->empty()) {
    return {};
  }

  auto* buffers = model.Buffers();
  std::vector<litert::internal::BufferManager::BufferId> active_ext_buffer_ids;
  std::vector<uint8_t> seen_ext_buf(buffers->NumBuffers(), 0);
  for (const LiteRtSubgraph& subgraph : model.Subgraphs()) {
    for (const LiteRtTensor& tensor : subgraph->Tensors()) {
      const auto buf_id = tensor->Weights().GetBufferId();
      if (buf_id >= buffers->NumBuffers() || seen_ext_buf[buf_id]) {
        continue;
      }
      auto ctx = buffers->GetContext(buf_id);
      if (ctx && ctx->get().external.has_value()) {
        seen_ext_buf[buf_id] = 1;
        active_ext_buffer_ids.push_back(buf_id);
      }
    }
  }
  if (active_ext_buffer_ids.empty()) {
    return {};
  }

  const bool has_explicit_weight_source =
      options.weight_loader != nullptr ||
      (options.scoped_weight_source != nullptr &&
       !options.scoped_weight_source->empty()) ||
      options.weight_in_memory_map != nullptr;

  bool needs_weight_loader = has_explicit_weight_source;
  if (!needs_weight_loader) {
    for (const auto buf_id : active_ext_buffer_ids) {
      auto buf = buffers->GetBuffer(buf_id);
      if (!buf || buf->Size() == 0) {
        needs_weight_loader = true;
        break;
      }
    }
  }
  if (!needs_weight_loader) {
    return {};
  }

  weight_loader::WeightLoader* loader = options.weight_loader;
  if (loader == nullptr) {
    std::unique_ptr<litert::ScopedWeightSource> duplicated_scoped_source;
    litert::ScopedWeightSource* raw_dup_source = nullptr;
    if (options.scoped_weight_source != nullptr &&
        options.scoped_weight_source->file.IsValid()) {
      auto dup_file = options.scoped_weight_source->file.Duplicate();
      if (!dup_file.ok()) {
        return Unexpected(kLiteRtStatusErrorFileIO,
                          "Failed to duplicate scoped weight file for JIT");
      }
      duplicated_scoped_source = std::make_unique<litert::ScopedWeightSource>(
          std::move(*dup_file),
          std::move(options.scoped_weight_source->sections));
      raw_dup_source = duplicated_scoped_source.get();
    }
    jit_weight_loader_owned = weight_loader::CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), packed_model, model_directory,
        std::move(duplicated_scoped_source),
        static_cast<const weight_loader::WeightInMemoryMap*>(
            options.weight_in_memory_map));
    if (raw_dup_source != nullptr) {
      options.scoped_weight_source->sections =
          std::move(raw_dup_source->sections);
    }
    loader = jit_weight_loader_owned.get();
  }

  if (loader == nullptr || loader->GetWeightInfo().empty()) {
    return {};
  }

  weight_loader::WeightAccessRequest request;
  request.cpu = true;
  for (const auto buf_id : active_ext_buffer_ids) {
    auto ctx = buffers->GetContext(buf_id);
    if (!ctx || !ctx->get().external.has_value()) {
      continue;
    }
    const uint32_t ext_buf_id = ctx->get().external->id;
    if (weight_loader::streaming::IsStreamedPacking(
            ctx->get().external->packing.c_str())) {
      // Never mapped for compilation: the plugin sees a constant without
      // bytes and the weight stream source table.
      continue;
    }
    if (loader->FindWeightInfoByBuffer(ext_buf_id) == nullptr) {
      continue;
    }
    LiteRtStatus status =
        loader->PrepareAccessForBuffer(ext_buf_id, request, &env);
    if (status != kLiteRtStatusOk) {
      return Unexpected(
          status, absl::StrCat("Failed to prepare external weight buffer ",
                               ext_buf_id, " for JIT compilation"));
    }
    const weight_loader::WeightAccess* access =
        loader->GetExternalWeightByBuffer(ext_buf_id);
    if (access == nullptr || access->GetHostBuffer() == nullptr) {
      return Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrCat("Missing host buffer for external weight buffer ",
                       ext_buf_id));
    }
    void* host_mem_addr = nullptr;
    LITERT_RETURN_IF_ERROR(LiteRtGetTensorBufferHostMemory(
        access->GetHostBuffer(), &host_mem_addr));
    size_t byte_size = 0;
    LITERT_RETURN_IF_ERROR(
        LiteRtGetTensorBufferSize(access->GetHostBuffer(), &byte_size));
    LITERT_RETURN_IF_ERROR(model.Buffers()->SetNonOwnedBuffer(
        buf_id, litert::BufferRef<uint8_t>(
                    static_cast<const uint8_t*>(host_mem_addr), byte_size)));
    bound_buffer_ids.push_back(buf_id);
    prepared_external_buffer_ids.push_back(ext_buf_id);
  }

  return {};
}

}  // namespace
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

Expected<bool> LiteRtCompiledModelT::ApplyPluginsWithCaching(
    LiteRtModelT& model, LiteRtHwAcceleratorSet hw_accelerators,
    LiteRtOptionsT& options, LiteRtEnvironmentT& env) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Graph Conversion");
  bool need_reserialization = false;
  // Whether `model` was pruned to `options.selected_signature_keys`.
  bool pruned_to_signatures = false;
  compilation_cache_ = MaybeCreateCompilationCache(env);
  std::optional<litert::internal::CompilationCache::CacheKey> cache_key =
      std::nullopt;
  std::string model_name = "";
  if (auto source_path = model.SourcePath()) {
    model_name = litert::internal::Stem(*source_path);
  }

  // Load the plugins before JIT compilation attempt, so that we can check the
  // cache first.
  auto maybe_compiled_plugins =
      TryGetCompilerPlugins(options, env, hw_accelerators);
  // Rejected before the model is pruned, compiled or cached. Only a plugin
  // for the requested accelerators would be applied: an NPU plugin does not
  // get in the way of the GPU.
  if (shape_specializations_ != nullptr && maybe_compiled_plugins.HasValue()) {
    for (const auto& plugin : *maybe_compiled_plugins) {
      auto supported_hardware = plugin.SupportedHardware();
      if (supported_hardware && (*supported_hardware & hw_accelerators) != 0) {
        return Unexpected(kLiteRtStatusErrorUnsupported,
                          "Shape specializations are not supported for models "
                          "compiled by a compiler plugin yet.");
      }
    }
  }
  // Keep caller-visible signatures consistent with the compiled FlatBuffer,
  // including when compilation is skipped because the cache already has it.
  if (maybe_compiled_plugins.HasValue() &&
      (hw_accelerators & kLiteRtHwAcceleratorNpu) != 0 &&
      !maybe_compiled_plugins->empty() &&
      !options.selected_signature_keys.empty()) {
    const auto& selected = options.selected_signature_keys;
    std::vector<absl::string_view> retained(selected.begin(), selected.end());
    auto pruned = PruneModelToSignatures(model, retained);
    if (pruned) {
      // Even if a plugin selects no operations, the pruned graph must be
      // reserialized instead of falling back to the original FlatBuffer.
      need_reserialization = true;
      pruned_to_signatures = true;
    } else if (pruned.Error().Status() == kLiteRtStatusErrorUnsupported) {
      // Pruning validates references before mutating. If they are invalid or
      // cyclic, compile the unpruned graph.
      LITERT_LOG(LITERT_WARNING, "Skipping signature pruning: %s",
                 pruned.Error().Message().c_str());
    } else {
      return pruned.Error();
    }
  }
  // If we have a cache (user provided
  // 'kLiteRtEnvOptionTagCompilerPluginLibraryDir'), and we loaded the plugins
  // successfully, we can try to load the model from the cache.
  if (compilation_cache_.has_value()) {
    auto maybe_cache_key = litert::internal::CompilationCache::TryGetModelHash(
        model, &options, maybe_compiled_plugins);
    if (maybe_cache_key.HasValue()) {
      cache_key = maybe_cache_key.Value();
      if (TryLoadingFromCache(cache_key.value(), model_name)) {
        LITERT_LOG(LITERT_INFO,
                   "Flatbuffer model initialized from cached model.");
        return true;
      }
    }
  }
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  std::unique_ptr<weight_loader::WeightLoader> jit_weight_loader_owned;
  std::vector<litert::internal::BufferManager::BufferId> jit_bound_buffer_ids;
  std::vector<uint32_t> jit_prepared_ext_buffer_ids;
  auto unbind_jit_weights = absl::MakeCleanup([&]() {
    if (jit_weight_loader_owned != nullptr) {
      for (const auto buf_id : jit_bound_buffer_ids) {
        (void)model.Buffers()->SetNonOwnedBuffer(
            buf_id, litert::BufferRef<uint8_t>());
      }
    }
  });
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // Cache miss, we need to continue with JIT compilation.
  if (maybe_compiled_plugins.HasValue()) {
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
    LITERT_RETURN_IF_ERROR(PrepareExternalWeightsForJit(
        model, options, env, model_directory_, jit_weight_loader_owned,
        jit_bound_buffer_ids, jit_prepared_ext_buffer_ids));
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
    auto jit_result = litert::internal::ApplyPlugins(
        &model, hw_accelerators, maybe_compiled_plugins.Value(),
        &need_reserialization);
    if (!jit_result) {
      LITERT_LOG(GetLogSeverityForJitCompilationFailure(hw_accelerators),
                 "Failed to apply compiler plugins: %s",
                 jit_result.Error().Message().c_str());
      if (!maybe_compiled_plugins->empty()) {
        return jit_result.Error();
      }
    } else {
      LITERT_LOG(
          LITERT_INFO, "%d compiler plugins were applied successfully: %s",
          jit_result->num_applied_plugins, jit_result->success_message.c_str());
      if (!jit_result->error_message.empty()) {
        LITERT_LOG(LITERT_ERROR, "Plugin errs: %s",
                   jit_result->error_message.c_str());
      }
      // Without compiler plugins the model is the original FlatBuffer, or,
      // when it was pruned to the selected signatures or its input shapes
      // were changed, a copy serialized below, weights included.
      const bool fallback_copies_model = jit_result->model_invalidated
                                             ? pruned_to_signatures
                                             : need_reserialization;
      LITERT_RETURN_IF_ERROR(litert::internal::CheckFallbackAfterPluginFailure(
          *jit_result, fail_on_compiler_plugin_error_, fallback_copies_model,
          litert::internal::GetTflFlatbuffer(model).Buf().Size()));
      jit_model_invalidated_ = jit_result->model_invalidated;
      if (!jit_model_invalidated_) {
        apply_plugins_result_ = std::move(*jit_result);
      }
    }
    // Store the compiler plugins to a member variable to postpone its
    // destruction and reduce initialization time.
    maybe_compiled_plugins_ = std::move(maybe_compiled_plugins.Value());
  }
  if (jit_model_invalidated_) {
    // `model` may hold dispatch ops without byte code.
    LITERT_LOG(LITERT_ERROR,
               "A compiler plugin failed after modifying the model; the "
               "remaining plugins were skipped and the original model is used "
               "without compiler plugins.");
    if (!pruned_to_signatures) {
      // InitializeModel() builds the compiled model from the original
      // FlatBuffer.
      return false;
    }
    LITERT_RETURN_IF_ERROR(InitializeFromPrunedOriginalModel(
        model, options.selected_signature_keys));
    return true;
  }
  if (!need_reserialization) {
    return false;
  }
  LITERT_LOG(LITERT_INFO, "JIT compilation changed model, reserializing...");

  // Serialization keeps subgraph order, so the graph of `model` (before it is
  // consumed below) describes the reserialized flatbuffer.
  RecordSubgraphCallGraph(model);
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  std::move(unbind_jit_weights).Cancel();
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  LITERT_ASSIGN_OR_RETURN(auto serialized, SerializeModel(std::move(model)));

  bool has_jit_handles = apply_plugins_result_.has_value() &&
                         !apply_plugins_result_->jit_executable_handles.empty();

  if (has_jit_handles) {
    LITERT_LOG(LITERT_INFO,
               "JIT execution handles detected. Disabling JIT model caching.");
  } else if (cache_key.has_value()) {
    LITERT_LOG(LITERT_DEBUG, "Saving JIT compiled model to cache.");
    LITERT_RETURN_IF_ERROR(compilation_cache_.value().SaveModel(
        serialized, cache_key.value(), model_name));
  }

  LITERT_RETURN_IF_ERROR(SetSerializedModel(std::move(serialized)));
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  if (options.weight_loader != nullptr &&
      !jit_prepared_ext_buffer_ids.empty()) {
    const auto* packed = fb_model_->GetModel();
    const auto* ext_buffers =
        packed != nullptr ? packed->external_buffers() : nullptr;
    for (const uint32_t ext_buf_id : jit_prepared_ext_buffer_ids) {
      bool still_referenced = false;
      if (ext_buffers != nullptr) {
        for (const auto* ext_buf : *ext_buffers) {
          if (ext_buf != nullptr && ext_buf->id() == ext_buf_id) {
            still_referenced = true;
            break;
          }
        }
      }
      if (!still_referenced) {
        (void)options.weight_loader->ReleaseExternalWeightByBuffer(ext_buf_id);
      }
    }
  }
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  LITERT_LOG(LITERT_DEBUG,
             "Plugins applied, flatbuffer model initialized from  JIT compiled "
             "model.");
  return true;
}

Expected<void> LiteRtCompiledModelT::SetSerializedModel(
    litert::OwningBufferRef<uint8_t> serialized) {
  model_buf_ = std::move(serialized);
  fb_model_ = tflite::FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(model_buf_.Data()), model_buf_.Size(),
      error_reporter_.get());
  if (fb_model_ == nullptr) {
    return Unexpected(kLiteRtStatusErrorFileIO,
                      "Failed to build flatbuffer from buffer");
  }
  SetModelSourceInfoFromAllocation(fb_model_->allocation(), fb_model_fd_,
                                   fb_model_file_offset_, fb_model_size_,
                                   fb_model_allocation_type_);
  return {};
}

// TODO(b/585196531): Move JIT model preparation into a helper that sets
// `fb_model_` and `fb_call_graph_` together.
Expected<void> LiteRtCompiledModelT::InitializeFromPrunedOriginalModel(
    LiteRtModelT& model,
    const std::vector<std::string>& selected_signature_keys) {
  // InitializeModel() replaced the magic numbers in the original FlatBuffer in
  // place, so the fresh copy already has the target numbers.
  const auto& tfl_wrapper = litert::internal::GetTflFlatbuffer(model);
  const auto original = tfl_wrapper.Buf();
  if (original.Data() == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "The original FlatBuffer of the model is not available");
  }
  LITERT_ASSIGN_OR_RETURN(
      auto fresh,
      litert::internal::LoadModelFromBuffer(
          litert::BufferRef<uint8_t>(original.Data(), original.Size())));
  std::vector<absl::string_view> retained(selected_signature_keys.begin(),
                                          selected_signature_keys.end());
  LITERT_RETURN_IF_ERROR(PruneModelToSignatures(*fresh, retained));
  RecordSubgraphCallGraph(*fresh);
  LITERT_ASSIGN_OR_RETURN(auto serialized, SerializeModel(std::move(*fresh)));
  return SetSerializedModel(std::move(serialized));
}

bool LiteRtCompiledModelT::TryLoadingFromCache(
    litert::internal::CompilationCache::CacheKey cache_key,
    absl::string_view model_name) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Graph Loading From Cache");
  if (!compilation_cache_.has_value()) {
    return false;
  }
  // Check if we compiled this model before.
  Expected<std::optional<LiteRtModelT::Ptr>> maybe_cached_model =
      compilation_cache_.value().TryLoadModel(cache_key, model_name);
  if (!maybe_cached_model) {
    // The model was found in the cache, but failed to load.
    LITERT_LOG(LITERT_WARNING, "Failed to load model from cache: %s",
               maybe_cached_model.Error().Message().c_str());
    return false;
  }
  std::optional<LiteRtModelT::Ptr> cached_model =
      std::move(maybe_cached_model.Value());
  if (!cached_model.has_value()) {
    // The model was not found in the cache, don't log anything because this is
    // expected when the cache is cleared, or when the model is new.
    return false;
  }

  // Cache hit and model loaded successfully, initialize the compiled model
  // with the cached model.
  const auto& tfl_wrapper_from_cached_model =
      litert::internal::GetTflFlatbuffer(*cached_model.value());

  auto tfl_buf_from_cached_model = tfl_wrapper_from_cached_model.Buf();
  fb_model_ = tflite::FlatBufferModel::BuildFromBuffer(
      tfl_buf_from_cached_model.StrData(), tfl_buf_from_cached_model.Size(),
      error_reporter_.get());
  SetModelSourceInfoFromAllocation(
      tfl_wrapper_from_cached_model.FlatbufferModel().allocation(),
      fb_model_fd_, fb_model_file_offset_, fb_model_size_,
      fb_model_allocation_type_);
  RecordSubgraphCallGraph(*cached_model.value());
  cached_model_ = std::move(cached_model.value());
  return true;
}
#endif  // !defined(LITERT_DISABLE_NPU)

Expected<const LiteRtTensorBufferRequirementsT*>
LiteRtCompiledModelT::GetTensorBufferRequirements(const TfLiteTensor* tensor) {
  LITERT_ASSIGN_OR_RETURN(const auto tensor_id,
                          GetTensorIdentifier(*interp_, tensor));
  // Use the buffer context to get the buffer requirements only if the tensor
  // is not a CPU tensor.
  if (cpu_tensors_.find(tensor_id) == cpu_tensors_.end()) {
    if (auto requirements = buffer_context_->GetBufferRequirements(tensor)) {
      return *requirements;
    }
    if (non_cpu_fully_delegated_) {
      LITERT_LOG(LITERT_WARNING,
                 "Failed to get buffer requirements for tensor `%s`.\n",
                 tensor->name);
    }
  } else {
    LITERT_LOG(LITERT_DEBUG, "Tensor `%s` is shared with CPU.\n", tensor->name);
  }
  // Check if we have a cached CPU buffer requirement.
  auto cached_req = cpu_buffer_requirements_.find(tensor_id);
  if (cached_req != cpu_buffer_requirements_.end()) {
    return cached_req->second.get();
  }
  LiteRtTensorBufferRequirements litert_cpu_buffer_requirements;
  LiteRtTensorBufferType cpu_buffer_type[] = {
      kLiteRtTensorBufferTypeHostMemory};
  LITERT_RETURN_IF_ERROR(LiteRtCreateTensorBufferRequirements(
      /*num_supported_tensor_buffer_types=*/1, cpu_buffer_type, tensor->bytes,
      /*num_strides=*/0, /*strides=*/nullptr, &litert_cpu_buffer_requirements));
  cpu_buffer_requirements_[tensor_id] =
      LiteRtTensorBufferRequirementsPtr(litert_cpu_buffer_requirements);
  return const_cast<LiteRtTensorBufferRequirementsT*>(
      litert_cpu_buffer_requirements);
}

Expected<const LiteRtTensorBufferRequirementsT*>
LiteRtCompiledModelT::GetInputBufferRequirements(
    absl::string_view signature_key, size_t input_index) {
  LITERT_RETURN_IF_ERROR(ValidateSignatureIsActive(signature_key));

  auto runner = GetSignatureRunner(signature_key);
  if (runner == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to get signature runner");
  }
  auto input_names = runner->subgraph_input_names();
  if (input_index >= input_names.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB, "Input index out of range");
  }
  auto input_name = input_names[input_index];
  auto* input_tensor = runner->input_tensor(input_name);
  if (input_tensor == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound, "Failed to get input tensor");
  }

  return GetTensorBufferRequirements(input_tensor);
}

Expected<const LiteRtTensorBufferRequirementsT*>
LiteRtCompiledModelT::GetOutputBufferRequirements(
    absl::string_view signature_key, size_t output_index) {
  LITERT_RETURN_IF_ERROR(ValidateSignatureIsActive(signature_key));

  auto runner = GetSignatureRunner(signature_key);
  if (runner == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to get signature runner");
  }
  auto output_names = runner->subgraph_output_names();
  if (output_index >= output_names.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB, "Output index out of range");
  }
  auto output_name = output_names[output_index];
  auto* output_tensor = runner->output_tensor(output_name);
  if (output_tensor == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to get output tensor");
  }

  return GetTensorBufferRequirements(output_tensor);
}

Expected<LiteRtLayout> LiteRtCompiledModelT::GetInputTensorLayout(
    size_t signature_index, size_t input_index) {
  if (signature_index >= signature_keys_.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB,
                      "Signature index is out of range of signature keys");
  }
  const absl::string_view signature_key = *signature_keys_[signature_index];
  LITERT_RETURN_IF_ERROR(ValidateSignatureIsActive(signature_key));
  auto* runner = GetSignatureRunner(signature_key);
  if (runner == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Failed to get signature runner");
  }
  const auto& input_names = runner->subgraph_input_names();
  if (input_index >= input_names.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB, "Input index out of range");
  }
  auto* input_tensor = runner->input_tensor(input_names[input_index]);
  if (input_tensor == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound, "Failed to get input tensor");
  }

  const TfLiteIntArray* dims = input_tensor->dims;
  if ((!dims || dims->size == 0) && input_tensor->dims_signature &&
      input_tensor->dims_signature->size > 0) {
    dims = input_tensor->dims_signature;
  }

  const size_t rank = dims ? dims->size : 0;
  if (rank > LITERT_TENSOR_MAX_RANK) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Input tensor rank exceeds maximum supported "
                      "rank for layouts");
  }

  LiteRtLayout layout{};
  layout.rank = static_cast<unsigned int>(rank);
  for (size_t i = 0; i < rank; ++i) {
    layout.dimensions[i] = dims->data[i];
  }
  return layout;
}

Expected<void> LiteRtCompiledModelT::GetOutputTensorShapes(
    absl::string_view signature_key, absl::Span<LiteRtLayout>& output_layouts,
    bool update_allocation) {
  LITERT_RETURN_IF_ERROR(ValidateSignatureIsActive(signature_key));

  auto runner = GetSignatureRunner(signature_key);
  if (runner == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to get signature runner");
  }
  LITERT_ASSIGN_OR_RETURN(bool needs_allocation,
                          SignatureNeedsAllocation(runner));
  needs_allocation = update_allocation || needs_allocation;
  if (needs_allocation) {
    LITERT_PERFETTO_TRACE_EVENT("CompiledModel Buffer Allocation");
    if (auto res = runner->AllocateTensors(); res != kTfLiteOk) {
      if (error_reporter_) {
        error_reporter_->Report("Failed to allocate tensors for execution");
      }
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Failed to allocate tensors");
    }
    LITERT_RETURN_IF_ERROR(MarkSignatureAllocationUpToDate(runner));
  }
  auto output_names = runner->subgraph_output_names();
  // Check whether output_layouts has enough space to store all output tensors
  if (output_layouts.size() != output_names.size()) {
    return Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("Output layout size is incorrect, expected ",
                     output_names.size(), " but got ", output_layouts.size()));
  }
  for (int i = 0; i < output_names.size(); ++i) {
    const TfLiteIntArray* dims = runner->output_tensor(output_names[i])->dims;
    output_layouts[i].rank = dims->size;
    for (int j = 0; j < dims->size; ++j) {
      output_layouts[i].dimensions[j] = dims->data[j];
    }
  }
  return {};
}

tflite::SignatureRunner* LiteRtCompiledModelT::GetSignatureRunner(
    absl::string_view signature_key) {
  if (!interp_ || !ValidateSignatureIsActive(signature_key)) {
    return nullptr;
  }
  if (auto it = signature_runners_.find(signature_key);
      it != signature_runners_.end()) {
    return it->second;
  }
  auto runner =
      interp_->GetSignatureRunner(signature_key == litert::kDefaultSignatureKey
                                      ? nullptr
                                      : std::string(signature_key).c_str());
  // The map owns its keys: `signature_key` may not outlive this call.
  signature_runners_.emplace(signature_key, runner);
  return runner;
}

Expected<void> LiteRtCompiledModelT::RegisterBuffer(
    tflite::SignatureRunner* runner, TfLiteTensor* tensor, int tensor_index,
    const char* tensor_name, LiteRtTensorBufferT* buffer, bool is_input,
    absl::flat_hash_map<LiteRtTensorBuffer, void*>& locked_buffers,
    std::vector<ConstantOutputInfo>& constant_outputs,
    std::vector<PendingCopy>& pending_string_output_copies,
    BufferBinding& binding) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Buffer Registration");
  LITERT_DEBUG_CODE({
    absl::string_view io = is_input ? "input" : "output";
    auto buffer_type = litert::BufferTypeToString(buffer->buffer_type());
    LITERT_LOG(LITERT_DEBUG,
               "Registering %s tensor from TfliteTensor %p to "
               "LiteRtTensorBuffer %p of type %s",
               io.data(), tensor, buffer, buffer_type.data());
  });

  bool is_constant_output = !is_input &&
                            (tensor->allocation_type == kTfLiteMmapRo ||
                             tensor->allocation_type == kTfLitePersistentRo) &&
                            tensor->data.raw != nullptr;

  // Automatic shape detection for input tensors.
  bool resized_input = false;
  if (is_input) {
    auto [_, layout] = buffer->tensor_type();
    absl::Span<const int> buffer_shape =
        absl::MakeConstSpan(layout.dimensions, layout.rank);

    LITERT_ASSIGN_OR_RETURN(bool needs_auto_resize,
                            InputTensorNeedsResize(tensor, buffer_shape));
    if (needs_auto_resize) {
      resized_input = true;
      // When an input tensor is resized, output and intermediate tensors may
      // also be resized. This can invalidate previously cached buffer
      // requirements, so we clear the cache.
      cpu_buffer_requirements_.clear();
      // Shape change detected - perform automatic resize.
      TfLiteStatus resize_status = kTfLiteOk;
      if (runner) {
        resize_status = runner->ResizeInputTensor(
            tensor_name,
            std::vector<int>(buffer_shape.begin(), buffer_shape.end()));
      } else {
        resize_status = interp_->ResizeInputTensor(
            tensor_index,
            std::vector<int>(buffer_shape.begin(), buffer_shape.end()));
      }
      if (resize_status == kTfLiteOk) {
        LITERT_RETURN_IF_ERROR(MarkSignatureNeedsAllocation(runner));
        LITERT_LOG(LITERT_INFO, "Automatically resized input tensor index %d",
                   tensor_index);
      } else {
        LITERT_LOG(LITERT_WARNING,
                   "Automatic resize failed for tensor index %d", tensor_index);
      }
    } else {
      // Get current tensor shape.
      absl::Span<const int> current_shape =
          absl::MakeConstSpan(tensor->dims->data, tensor->dims->size);
      LITERT_RETURN_IF_ERROR(current_shape == buffer_shape,
                             Unexpected(kLiteRtStatusErrorInvalidArgument,
                                        "Input tensor shape mismatch"));
    }
  }

  LITERT_ASSIGN_OR_RETURN(const auto tensor_id,
                          GetTensorIdentifier(*interp_, tensor));
  binding.tensor_id = tensor_id;
  binding.registered_with_backend = false;

  auto can_register_with_backend =
      [&](LiteRtTensorBufferRequirementsConst reqs) -> Expected<bool> {
    if (!absl::c_linear_search(reqs->SupportedBufferTypes(),
                               buffer->buffer_type())) {
      return false;
    }
    if (buffer->buffer_type() != kLiteRtTensorBufferTypeHostMemory) {
      return true;
    }
    // A host buffer shared with CPU nodes needs a CPU allocation and must
    // not be registered into the backend buffer context.
    if (cpu_tensors_.contains(tensor_id)) {
      return false;
    }
    if (reqs->BufferSize() > 0 && buffer->buffer_size() < reqs->BufferSize()) {
      return false;
    }
    if (reqs->Alignment() > 0) {
      LITERT_ASSIGN_OR_RETURN(void* host_mem_addr, buffer->GetHostBuffer());
      if (reinterpret_cast<uintptr_t>(host_mem_addr) % reqs->Alignment() != 0) {
        return false;
      }
    }
    return true;
  };

  bool buffer_requires_cpu_sync = false;
  if (Expected<LiteRtTensorBufferRequirementsConst> requirements =
          buffer_context_->GetBufferRequirements(tensor);
      requirements) {
    LITERT_ASSIGN_OR_RETURN(const bool can_register,
                            can_register_with_backend(*requirements));
    if (can_register) {
      // Register tensor buffer if it can be used by the backend.
      buffer->Duplicate();
      LiteRtTensorBufferPtr duplicated_buffer(buffer);
      if (auto status = buffer_context_->RegisterTensorBuffer(
              tensor, std::move(duplicated_buffer));
          status != kLiteRtStatusOk) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Failed to register tensor buffer");
      }
      user_registered_buffers_.insert(tensor_id);

      // Mark the tensor as non-CPU to avoid TFLite from allocating it.
      tensor->allocation_type = kTfLiteNonCpu;
      tensor->data.data = nullptr;
      binding.registered_with_backend = !resized_input;
      return {};
    }
    // Unmatched host buffers (e.g. unaligned/undersized) and CPU-shared host
    // buffers both need a CPU allocation and must unregister any stale backend
    // registration.
    // TODO: b/452064364 - refactor register buffer logic.
    buffer_requires_cpu_sync =
        buffer->buffer_type() == kLiteRtTensorBufferTypeHostMemory;
  } else {
    // If the BufferRequirement is not registered, assumes the backend requires
    // CPU buffer.
    buffer_requires_cpu_sync = true;
  }

  if (buffer_requires_cpu_sync) {
    // Unregister a stale buffer that was registered by an earlier
    // RegisterBuffer() call before falling back to CPU allocation.
    if (user_registered_buffers_.erase(tensor_id) > 0) {
      buffer_context_->UnregisterTensorBuffer(tensor);
    }
    // When backend requires CPU buffer.
    bool buffer_is_cpu_compatible =
        buffer->buffer_type() == kLiteRtTensorBufferTypeHostMemory ||
        IsUserCustomBuffer(buffer->buffer_type()) || buffer->is_opencl_memory();
#if defined(__ANDROID__) || (defined(__linux__) && defined(__aarch64__))
    if (buffer->buffer_type() == kLiteRtTensorBufferTypeAhwb) {
#if defined(__ANDROID__)
      if (__builtin_available(android 26, *)) {
        if (auto ahwb = buffer->GetAhwbBuffer()) {
          // TODO: b/382330322 - Update logic to check if the AHWB (stride) is
          // CPU compatible.
          // AHardwareBuffer_Desc desc;
          // AHardwareBuffer_describe(*ahwb, &desc);
          buffer_is_cpu_compatible = true;
        }
      }
#else
      if (auto ahwb = buffer->GetAhwbBuffer()) {
        buffer_is_cpu_compatible = true;
      }
#endif
    } else if (buffer->buffer_type() == kLiteRtTensorBufferTypeFastRpc ||
               buffer->buffer_type() == kLiteRtTensorBufferTypeDmaBuf) {
      buffer_is_cpu_compatible = true;
    }
#endif
    if (buffer_is_cpu_compatible) {
      if (tensor->type == kTfLiteString && !is_input) {
        buffer->Duplicate();
        LiteRtTensorBufferPtr duplicated_buffer(buffer);
        if (auto status = buffer_context_->RegisterTensorBuffer(
                tensor, std::move(duplicated_buffer));
            status != kLiteRtStatusOk) {
          return Unexpected(
              kLiteRtStatusErrorRuntimeFailure,
              "Failed to register string output buffer in buffer_context_");
        }
        pending_string_output_copies.push_back({buffer, tensor});
        return {};
      }

      void* host_mem_addr = nullptr;
      if (auto it = locked_buffers.find(buffer); it != locked_buffers.end()) {
        host_mem_addr = it->second;
      } else {
        LiteRtTensorBufferLockMode lock_mode =
            is_input ? kLiteRtTensorBufferLockModeRead
                     : kLiteRtTensorBufferLockModeWrite;
        if (auto status =
                LiteRtLockTensorBuffer(buffer, &host_mem_addr, lock_mode);
            status != kLiteRtStatusOk) {
          return Unexpected(
              status, absl::StrCat("Failed to lock the tensor buffer: ",
                                   tensor->name ? tensor->name : "<unnamed>"));
        }
        locked_buffers[buffer] = host_mem_addr;
      }

      // For string inputs, we must fake kTfLiteCustom to bypass the guard check
      // in SetCustomAllocation.
      if (tensor->type == kTfLiteString && is_input) {
        tensor->allocation_type = kTfLiteCustom;
      }

      // For the following tflite custom allocation call, we explicitly use
      // buffer_size instead of tensor->bytes. This is because tensor->bytes
      // might be updated to the latest value if resize didn't trigger tensor
      // allocation.
      TfLiteCustomAllocation custom_allocation{host_mem_addr,
                                               buffer->buffer_size()};
      // If this is a constant output, save the locked address for later data
      // copying
      if (is_constant_output) {
        constant_outputs.push_back({buffer, host_mem_addr, tensor_index,
                                    tensor_name, buffer->buffer_size()});
        LITERT_LOG(LITERT_INFO,
                   "Tracked constant output tensor %s with locked address",
                   tensor_name);
      }
      TfLiteStatus status = kTfLiteOk;
      if (is_input) {
        if (runner) {
          status = runner->SetCustomAllocationForInputTensor(tensor_name,
                                                             custom_allocation,
                                                             /*flags=*/0);
        } else {
          status = interp_->SetCustomAllocationForTensor(tensor_index,
                                                         custom_allocation,
                                                         /*flags=*/0);
        }
        if (status != kTfLiteOk) {
          LITERT_LOG(LITERT_ERROR,
                     "Failed to set custom allocation for input tensor %s "
                     "(index %d): %d",
                     tensor_name ? tensor_name : "", tensor_index, status);
          return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                            "Failed to set custom allocation for input");
        }

        // For string inputs, we must manually set tensor->bytes because TFLite
        // cannot calculate it.
        if (tensor->type == kTfLiteString) {
          tensor->bytes = buffer->buffer_size();
        }
      } else {
        // Skip SetCustomAllocationForOutputTensor for constant tensors
        // TFLite doesn't allow custom allocation for read-only memory-mapped
        // tensors
        if (!is_constant_output) {
          if (runner) {
            status = runner->SetCustomAllocationForOutputTensor(
                tensor_name, custom_allocation,
                /*flags=*/0);
          } else {
            status = interp_->SetCustomAllocationForTensor(tensor_index,
                                                           custom_allocation,
                                                           /*flags=*/0);
          }
          if (status != kTfLiteOk) {
            LITERT_LOG(LITERT_ERROR,
                       "Failed to set custom allocation for output tensor %s "
                       "(index %d): %d",
                       tensor_name ? tensor_name : "", tensor_index, status);
            return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "Failed to set custom allocation for output");
          }
        }
      }
      return {};
    }
  }

  if (cpu_tensors_.find(tensor_id) != cpu_tensors_.end()) {
    void* host_mem_addr = nullptr;
    if (auto it = locked_buffers.find(buffer); it != locked_buffers.end()) {
      host_mem_addr = it->second;
    } else {
      LiteRtTensorBufferLockMode lock_mode =
          is_input ? kLiteRtTensorBufferLockModeRead
                   : kLiteRtTensorBufferLockModeWrite;
      if (auto status =
              LiteRtLockTensorBuffer(buffer, &host_mem_addr, lock_mode);
          status != kLiteRtStatusOk) {
        return Unexpected(
            status, absl::StrCat("Failed to lock the tensor buffer: ",
                                 tensor->name ? tensor->name : "<unnamed>"));
      }
      locked_buffers[buffer] = host_mem_addr;
    }
    // If this is a constant output, save the locked address for later data
    // copying
    if (is_constant_output) {
      constant_outputs.push_back({buffer, host_mem_addr, tensor_index,
                                  tensor_name, buffer->buffer_size()});
      LITERT_LOG(LITERT_INFO,
                 "Tracked CPU constant output tensor %s with locked address",
                 tensor_name);
    }
    TfLiteCustomAllocation custom_allocation{host_mem_addr,
                                             buffer->buffer_size()};
    if (is_input) {
      if (runner) {
        runner->SetCustomAllocationForInputTensor(tensor_name,
                                                  custom_allocation,
                                                  /*flags=*/0);
      } else {
        interp_->SetCustomAllocationForTensor(tensor_index, custom_allocation,
                                              /*flags=*/0);
      }
    } else {
      // Skip SetCustomAllocationForOutputTensor for constant tensors
      if (!is_constant_output) {
        if (runner) {
          runner->SetCustomAllocationForOutputTensor(tensor_name,
                                                     custom_allocation,
                                                     /*flags=*/0);
        } else {
          interp_->SetCustomAllocationForTensor(tensor_index, custom_allocation,
                                                /*flags=*/0);
        }
      }
    }
    return {};
  }
  // TODO: b/382330322 - Add buffer conversion logic instead of returning error.
  return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                    "The given buffer type is not supported.");
}

Expected<void> LiteRtCompiledModelT::SetSchedulingInfo(
    const LiteRtSchedulingInfo* scheduling_info) {
  if (scheduling_info == nullptr) {
    model_debug_feature_id_.clear();
    model_scheduling_info_ = LiteRtSchedulingInfo{};
    return {};
  }

  model_scheduling_info_ = *scheduling_info;
  model_scheduling_info_.fields_mask &= kAllSchedulingInfoFields;
  LITERT_RETURN_IF_ERROR(ValidateSchedulingInfo(model_scheduling_info_));
  if (model_scheduling_info_.fields_mask &
      kLiteRtSchedulingInfoFieldDebugFeatureId) {
    model_debug_feature_id_ = model_scheduling_info_.debug_feature_id;
    model_scheduling_info_.debug_feature_id = model_debug_feature_id_.c_str();
  } else {
    model_debug_feature_id_.clear();
    model_scheduling_info_.debug_feature_id = nullptr;
  }
  return {};
}

Expected<void> LiteRtCompiledModelT::Run(
    absl::string_view signature_key,
    const std::vector<LiteRtTensorBuffer>& input_buffers,
    const std::vector<LiteRtTensorBuffer>& output_buffers, bool& async,
    LiteRtOptions run_options, const LiteRtSchedulingInfo* scheduling_info) {
  LITERT_PERFETTO_TRACE_EVENT("CompiledModel Inference");
  last_inference_duration_nanos_.store(-1, std::memory_order_relaxed);
  LITERT_RETURN_IF_ERROR(ValidateSignatureIsActive(signature_key));

  uint64_t event_handle = std::numeric_limits<uint64_t>::max();
  if (profiler_ && profiler_->IsProfiling()) {
    profiler_->SetCurrentEventSource(LITERT);
    event_handle =
        profiler_->BeginEvent("LiteRT::Run[buffer registration]",
                              tflite::Profiler::EventType::DEFAULT, 0, 0);
  }
  const bool use_interpreter_directly =
      (signature_key == litert::kDefaultSignatureKey);

  tflite::SignatureRunner* runner = nullptr;
  if (!use_interpreter_directly) {
    runner = GetSignatureRunner(signature_key);
    if (runner == nullptr) {
      return Unexpected(kLiteRtStatusErrorNotFound,
                        "Failed to get signature runner");
    }
  }

  size_t num_inputs = input_buffers.size();
  size_t expected_inputs = use_interpreter_directly
                               ? interp_->inputs().size()
                               : runner->subgraph_input_names().size();
  if (num_inputs != expected_inputs) {
    std::string error_message = absl::StrCat(
        "Input buffer size mismatch: number of inputs:", expected_inputs,
        " vs buffers:", num_inputs);

    return Unexpected(kLiteRtStatusErrorRuntimeFailure, error_message);
  }
  size_t num_outputs = output_buffers.size();
  size_t expected_outputs = use_interpreter_directly
                                ? interp_->outputs().size()
                                : runner->subgraph_output_names().size();
  if (num_outputs != expected_outputs) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Output buffer size mismatch");
  }

  // In general output buffer events are assigned by the runtime and not the
  // caller; here we check for any violation of that condition.
  for (auto litert_output_buffer : output_buffers) {
    if (litert_output_buffer->HasEvent()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Output buffers cannot have events attached");
    }
  }

  // A run of the tensor buffers that the signature's last run bound needs no
  // registration, as long as no tensor's buffer or requirements have changed
  // since (see BoundRun): the loops below would register the same buffers for
  // the same tensors again.
  bool bound = false;
  if (!use_interpreter_directly) {
    if (const auto bound_run = bound_runs_.find(runner);
        bound_run != bound_runs_.end()) {
      bound = bound_run->second.registration_epoch ==
                  buffer_context_->registration_epoch() &&
              bound_run->second.inputs == input_buffers &&
              bound_run->second.outputs == output_buffers;
    }
  }
  // A bound run that fails is forgotten: the next one registers its buffers.
  bool invoked = false;
  absl::Cleanup forget_failed_run = [this, runner, &invoked] {
    if (!invoked) {
      bound_runs_.erase(runner);
    }
  };

  // The collection of locked buffers mapped to their host memory addresses.
  // It is used to unlock the buffers after the inference is done and to reuse
  // host addresses when a buffer is shared (e.g. as both input and output).
  absl::flat_hash_map<LiteRtTensorBuffer, void*> locked_buffers;
  // Vector to track only constant output tensors.
  std::vector<ConstantOutputInfo> constant_outputs;
  // Tracks output string tensors that need to be copied back from TFLite
  // to LiteRT TensorBuffers after execution, since TFLite does not support
  // custom allocations (zero-copy) for dynamic string tensors.
  std::vector<PendingCopy> pending_string_output_copies;
  auto unlock_buffers = absl::MakeCleanup([&locked_buffers]() {
    for (const auto& [locked_buffer, _] : locked_buffers) {
      if (LiteRtUnlockTensorBuffer(locked_buffer) != kLiteRtStatusOk) {
        LITERT_LOG(LITERT_ERROR, "Failed to unlock buffer %p", locked_buffer);
        ABSL_DCHECK(false);
      }
    }
  });

  // Whether the next run of these buffers may skip the registration (see
  // BoundRun), and the registration epoch that its record is to hold.
  bool bindable = false;
  uint64_t bound_epoch = 0;
  if (!bound) {
    InvalidateBoundRuns();
    ++buffer_registration_passes_;
    locked_buffers.reserve(num_inputs + num_outputs);
    bindable = !use_interpreter_directly;
    // The buffer that each tensor is bound to, while the run is bindable: a
    // tensor bound through two ports to different buffers keeps the last one
    // only, and nothing keeps the other alive.
    absl::flat_hash_map<TfLiteTensorIdentifier, LiteRtTensorBuffer>
        bound_tensors;
    const auto note_binding = [&bindable, &bound_tensors](
                                  const BufferBinding& binding,
                                  LiteRtTensorBuffer buffer) {
      if (!bindable) {
        return;
      }
      if (!binding.registered_with_backend) {
        bindable = false;
        return;
      }
      const auto [it, inserted] =
          bound_tensors.try_emplace(binding.tensor_id, buffer);
      if (!inserted && it->second != buffer) {
        bindable = false;
      }
    };

    for (int i = 0; i < num_inputs; ++i) {
      int tensor_index = -1;
      const char* tensor_name = nullptr;
      TfLiteTensor* input_tensor = nullptr;

      if (use_interpreter_directly) {
        tensor_index = interp_->inputs()[i];
        input_tensor = interp_->tensor(tensor_index);
      } else {
        const auto& input_name_str = runner->subgraph_input_names()[i];
        tensor_name = input_name_str;
        input_tensor = runner->input_tensor(tensor_name);
      }

      LiteRtTensorBuffer input_buffer = input_buffers[i];
      if (input_buffer == nullptr) {
        bindable = false;
        // The caller may leave some inputs unbound (e.g. external tensor
        // bindings). Tensors without backing memory get a runtime-owned buffer.
        LITERT_ASSIGN_OR_RETURN(input_buffer,
                                GetBufferForUnboundInput(input_tensor));
        if (input_buffer == nullptr) continue;
      }

      BufferBinding binding;
      auto res = RegisterBuffer(runner, input_tensor, tensor_index, tensor_name,
                                input_buffer, /*is_input=*/true, locked_buffers,
                                constant_outputs, pending_string_output_copies,
                                binding);

      if (!res) {
        return Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrCat("Failed to register input tensor buffer: ",
                         res.Error().Message()));
      }
      note_binding(binding, input_buffer);
    }

    for (int i = 0; i < expected_outputs; ++i) {
      int tensor_index = -1;
      const char* tensor_name = nullptr;
      const TfLiteTensor* output_tensor = nullptr;

      if (use_interpreter_directly) {
        tensor_index = interp_->outputs()[i];
        output_tensor = interp_->tensor(tensor_index);
      } else {
        const auto& output_name_str = runner->subgraph_output_names()[i];
        tensor_name = output_name_str;
        output_tensor = runner->output_tensor(tensor_name);
      }

      BufferBinding binding;
      auto res =
          RegisterBuffer(runner, const_cast<TfLiteTensor*>(output_tensor),
                         tensor_index, tensor_name, output_buffers[i],
                         /*is_input=*/false, locked_buffers, constant_outputs,
                         pending_string_output_copies, binding);

      if (!res) {
        return Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrCat("Failed to register output tensor buffer: ",
                         res.Error().Message()));
      }
      note_binding(binding, output_buffers[i]);
    }
    bindable = bindable && locked_buffers.empty() && constant_outputs.empty() &&
               pending_string_output_copies.empty();
    bound_epoch = buffer_context_->registration_epoch();
  }
  if (profiler_ && profiler_->IsProfiling() &&
      event_handle != std::numeric_limits<uint64_t>::max()) {
    profiler_->SetCurrentEventSource(LITERT);
    profiler_->EndEvent(event_handle);
  }

  TfLiteStatus allocate_status = kTfLiteOk;
  {
    LITERT_PERFETTO_TRACE_EVENT("CompiledModel Buffer Allocation");
    if (use_interpreter_directly) {
      allocate_status = interp_->AllocateTensors();
    } else {
      allocate_status = runner->AllocateTensors();
    }
  }
  if (allocate_status != kTfLiteOk) {
    if (error_reporter_) {
      error_reporter_->Report("Failed to allocate tensors for execution");
    }
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to allocate tensors");
  }
  if (!use_interpreter_directly) {
    LITERT_RETURN_IF_ERROR(MarkSignatureAllocationUpToDate(runner));
  }

  // Relay scheduling information to DelegateKernel of Accelerator. This is
  // used by vendor delegates (e.g. NPU dispatch implementations) to pass
  // scheduling hints/metadata down to the hardware runtime.
  LiteRtSchedulingInfo effective_scheduling_info = GetDefaultSchedulingInfo();
  ApplySchedulingInfoOverrides(model_scheduling_info_,
                               effective_scheduling_info);
  if (scheduling_info != nullptr) {
    LiteRtSchedulingInfo request_scheduling_info = *scheduling_info;
    request_scheduling_info.fields_mask &= kAllSchedulingInfoFields;
    LITERT_RETURN_IF_ERROR(ValidateSchedulingInfo(request_scheduling_info));
    ApplySchedulingInfoOverrides(request_scheduling_info,
                                 effective_scheduling_info);
  }
  buffer_context_->SetCurrentSchedulingInfo(effective_scheduling_info);
  auto clear_scheduling_info = absl::MakeCleanup(
      [this]() { buffer_context_->ClearCurrentSchedulingInfo(); });

  // Relay the intended async execution mode to DelegateKernel of Accelerator.
  buffer_context_->SetAsyncExecutionMode(async);
  const LiteRtOptions previous_run_options = buffer_context_->GetRunOptions();
  buffer_context_->SetRunOptions(run_options);
  absl::Cleanup restore_run_options = [this, previous_run_options]() {
    if (buffer_context_ != nullptr) {
      buffer_context_->SetRunOptions(previous_run_options);
    }
  };

  if (profiler_ != nullptr) {
    profiler_->TriggerHook(kLiteRtHookTypeRuntimeStart, nullptr, 0);
  }
  absl::Cleanup stop_hooks = [this]() {
    if (profiler_ != nullptr) {
      profiler_->TriggerHook(kLiteRtHookTypeRuntimeStop, nullptr, 0);
    }
  };

  TfLiteStatus invoke_status = kTfLiteOk;
  const auto inference_start = std::chrono::steady_clock::now();
  {
    LITERT_PERFETTO_TRACE_EVENT("CompiledModel Invoke");
    if (use_interpreter_directly) {
      invoke_status = interp_->Invoke();
    } else {
      invoke_status = runner->Invoke();
    }
  }
  if (invoke_status != kTfLiteOk) {
    if (invoke_status == kTfLiteCancelled) {
      return Unexpected(kLiteRtStatusCancelled, "Execution was cancelled");
    }
    return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Failed to invoke");
  }
  invoked = true;
  // A delegate that registered or unregistered a buffer while it ran leaves
  // the next run to register again.
  if (bindable && buffer_context_->registration_epoch() == bound_epoch) {
    bound_runs_.insert_or_assign(
        runner, BoundRun{input_buffers, output_buffers, bound_epoch});
  }

  if (profiler_ && profiler_->IsProfiling()) {
    profiler_->SetCurrentEventSource(LITERT);
    event_handle = profiler_->BeginEvent(
        "LiteRT::Run[Buffer sync]", tflite::Profiler::EventType::DEFAULT, 0, 0);
  }

  if (async) {
    // If the caller requested async execution, then set async to true if any
    // of the output buffers have been assigned a synchronization event.
    async = false;
    for (auto& tb : output_buffers) {
      async |= tb->HasEvent();
    }
  } else {
    // If the caller has not requested async execution, then wait on
    // synchronization events that have been attached to the outputs.
    for (auto& tb : output_buffers) {
      if (tb->HasEvent()) {
        LITERT_ASSIGN_OR_RETURN(LiteRtEventT * event, tb->GetEvent());
        LITERT_RETURN_IF_ERROR(event->Wait(/*timeout_in_ms=*/-1));
      }
    }
  }

  const auto inference_end = std::chrono::steady_clock::now();
  const int64_t inference_duration_nanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(inference_end -
                                                           inference_start)
          .count();

  if (profiler_ && profiler_->IsProfiling() &&
      event_handle != std::numeric_limits<uint64_t>::max()) {
    profiler_->SetCurrentEventSource(LITERT);
    profiler_->EndEvent(event_handle);
  }

  // Copy data from TfLiteTensor to LiteRtTensorBuffer for pending outputs (e.g.
  // strings)
  LITERT_LOG(LITERT_DEBUG, "Run: pending_string_output_copies size=%d",
             pending_string_output_copies.size());
  for (const auto& pending_copy : pending_string_output_copies) {
    void* host_mem_addr;
    if (auto status =
            LiteRtLockTensorBuffer(pending_copy.buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to lock output buffer for copying");
    }
    auto unlock = absl::MakeCleanup(
        [pending_copy]() { LiteRtUnlockTensorBuffer(pending_copy.buffer); });

    size_t tensor_bytes = pending_copy.tensor->bytes;
    size_t buffer_size = pending_copy.buffer->buffer_size();
    if (tensor_bytes == 0 || pending_copy.tensor->data.raw == nullptr) {
      continue;
    }
    LITERT_LOG(LITERT_DEBUG,
               "Copying output string: tensor_bytes=%d, buffer_size=%d, "
               "raw=%p, allocation_type=%d",
               tensor_bytes, buffer_size, pending_copy.tensor->data.raw,
               pending_copy.tensor->allocation_type);
    if (buffer_size < tensor_bytes) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        absl::StrCat("Output buffer too small: allocated ",
                                     buffer_size, ", required ", tensor_bytes));
    }
    std::memcpy(host_mem_addr, pending_copy.tensor->data.raw, tensor_bytes);
  }

  // Copy constant data to constant output tensors after invoke
  // This only iterates through constant outputs that were identified during
  // RegisterBuffer
  for (const auto& constant_output : constant_outputs) {
    // Get the constant tensor to access its data
    const TfLiteTensor* output_tensor = nullptr;
    if (use_interpreter_directly) {
      output_tensor = interp_->tensor(constant_output.tensor_index);
    } else {
      output_tensor = runner->output_tensor(constant_output.tensor_name);
    }
    if (output_tensor && output_tensor->data.raw != nullptr) {
      const void* const_data_ptr = output_tensor->data.raw;
      if (constant_output.locked_address != nullptr) {
        memcpy(constant_output.locked_address, const_data_ptr,
               constant_output.data_size);
      } else {
        LITERT_LOG(LITERT_WARNING,
                   "Failed to obtain CPU view for constant output tensor %s",
                   constant_output.tensor_name);
      }
    }
  }

  last_inference_duration_nanos_.store(inference_duration_nanos,
                                       std::memory_order_relaxed);
  return {};
}

Expected<void> LiteRtCompiledModelT::RunCApi(
    size_t signature_index, size_t num_input_buffers,
    const LiteRtTensorBuffer* input_buffers, size_t num_output_buffers,
    const LiteRtTensorBuffer* output_buffers, bool* async,
    LiteRtOptions run_options) {
  return RunCApi(signature_index, num_input_buffers, input_buffers,
                 num_output_buffers, output_buffers, async, run_options,
                 /*scheduling_info=*/nullptr);
}

Expected<void> LiteRtCompiledModelT::RunCApi(
    size_t signature_index, size_t num_input_buffers,
    const LiteRtTensorBuffer* input_buffers, size_t num_output_buffers,
    const LiteRtTensorBuffer* output_buffers, bool* async,
    const LiteRtSchedulingInfo* scheduling_info) {
  return RunCApi(signature_index, num_input_buffers, input_buffers,
                 num_output_buffers, output_buffers, async,
                 /*run_options=*/nullptr, scheduling_info);
}

Expected<void> LiteRtCompiledModelT::RunCApi(
    size_t signature_index, size_t num_input_buffers,
    const LiteRtTensorBuffer* input_buffers, size_t num_output_buffers,
    const LiteRtTensorBuffer* output_buffers, bool* async,
    LiteRtOptions run_options, const LiteRtSchedulingInfo* scheduling_info) {
  if (signature_index >= signature_keys_.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB,
                      "Signature index is out of range of signature keys");
  }
  std::vector<LiteRtTensorBuffer> input_buffers_vec;
  input_buffers_vec.reserve(num_input_buffers);
  for (int i = 0; i < num_input_buffers; ++i) {
    input_buffers_vec.push_back(input_buffers[i]);
  }
  std::vector<LiteRtTensorBuffer> output_buffers_vec;
  output_buffers_vec.reserve(num_output_buffers);
  for (int i = 0; i < num_output_buffers; ++i) {
    output_buffers_vec.push_back(output_buffers[i]);
  }
  bool async_ = async ? *async : false;
  auto result = Run(*signature_keys_[signature_index], input_buffers_vec,
                    output_buffers_vec, async_, run_options, scheduling_info);
  if (async) {
    *async = async_;
  }
  return result;
}

Expected<void> LiteRtCompiledModelT::StartMetricsCollection(
    int detail_level) const {
  if (detail_level < 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Detail level must be >= 0");
  }
  for (auto& delegate : delegates_) {
    if (delegate.StartMetricsCollection) {
      LITERT_RETURN_IF_ERROR(delegate.StartMetricsCollection(
          LrtGetRuntimeContext(), delegate.delegate.get(), detail_level));
    }
  }
  return {};
}

Expected<LiteRtMetricsT> LiteRtCompiledModelT::StopMetricsCollection() const {
  std::vector<LiteRtMetricsT::Metric> metrics;
  for (auto& delegate : delegates_) {
    if (delegate.StopMetricsCollection) {
      LiteRtMetricsT accelerator_metrics;
      LITERT_RETURN_IF_ERROR(delegate.StopMetricsCollection(
          LrtGetRuntimeContext(), delegate.delegate.get(),
          &accelerator_metrics));
      metrics.insert(
          metrics.end(),
          std::make_move_iterator(accelerator_metrics.metrics.begin()),
          std::make_move_iterator(accelerator_metrics.metrics.end()));
    }
  }
  return LiteRtMetricsT{.metrics = std::move(metrics)};
}

// Three cases are handled in this function:
// 1. The input tensor has the same shape as the new shape, then no resize is
// needed.
// 2. The input tensor has dynamic dimensions and the new shape is compatible,
// then resize is needed.
// 3. The input tensor has static dimensions or the new shape is not compatible,
// then return error.
Expected<bool> LiteRtCompiledModelT::InputTensorNeedsResize(
    const TfLiteTensor* tensor, absl::Span<const int> new_shape) {
  const TfLiteIntArray* shape_array = tensor->dims;
  if (!shape_array || shape_array->size == 0 || new_shape.empty()) {
    return false;
  }

  // Get current tensor shape.
  absl::Span<const int> current_shape =
      absl::MakeConstSpan(shape_array->data, shape_array->size);

  // Check if shapes are already the same.
  if (current_shape == new_shape) {
    return false;
  }

  if (!tensor->dims_signature || tensor->dims_signature->size == 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      absl::StrCat("Cannot auto-resize tensor ",
                                   tensor->name ? tensor->name : "<unnamed>",
                                   ": no dims_signature exists"));
  }
  // Validate that the tensor has dynamic dimensions (contains -1).
  absl::Span<const int> signature_shape = absl::MakeConstSpan(
      tensor->dims_signature->data, tensor->dims_signature->size);

  LITERT_RETURN_IF_ERROR(
      std::find(signature_shape.begin(), signature_shape.end(), -1) !=
          signature_shape.end(),
      Unexpected(kLiteRtStatusErrorInvalidArgument,
                 absl::StrCat("Cannot auto-resize tensor ",
                              tensor->name ? tensor->name : "<unnamed>",
                              ": no dynamic dimensions found")));

  // Validate that new shape is compatible with tensor structure.
  LITERT_RETURN_IF_ERROR(
      signature_shape.size() == new_shape.size(),
      Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Cannot auto-resize tensor ",
                       tensor->name ? tensor->name : "<unnamed>",
                       ": rank mismatch (current: ", signature_shape.size(),
                       ", new: ", new_shape.size(), ")")));

  // Check that static dimensions match and dynamic dimensions are reasonable.
  for (size_t i = 0; i < signature_shape.size(); ++i) {
    if (signature_shape[i] != -1) {
      // Static dim ⇒ must be identical.
      LITERT_RETURN_IF_ERROR(
          signature_shape[i] == new_shape[i],
          Unexpected(kLiteRtStatusErrorInvalidArgument,
                     absl::StrCat("Cannot auto-resize tensor ",
                                  tensor->name ? tensor->name : "<unnamed>",
                                  ": static dimension mismatch at index ", i,
                                  " (current: ", signature_shape[i],
                                  ", new: ", new_shape[i], ")")));
    } else {
      // A dynamic dimension may be zero for an empty tensor.
      LITERT_RETURN_IF_ERROR(
          new_shape[i] >= 0,
          Unexpected(kLiteRtStatusErrorInvalidArgument,
                     absl::StrCat("Cannot auto-resize tensor ",
                                  tensor->name ? tensor->name : "<unnamed>",
                                  ": invalid dimension size ", new_shape[i],
                                  " at index ", i)));
    }
  }

  LITERT_LOG(LITERT_INFO,
             "Detected shape change for tensor %s - validation passed",
             tensor->name ? tensor->name : "<unnamed>");

  return true;
}

Expected<void> LiteRtCompiledModelT::ResizeInputTensor(
    size_t signature_index, size_t input_index, absl::Span<const int> dims) {
  return ResizeInputTensorImpl(signature_index, input_index, dims,
                               /*strict_mode=*/true);
}

Expected<void> LiteRtCompiledModelT::ResizeInputTensorNonStrict(
    size_t signature_index, size_t input_index, absl::Span<const int> dims) {
  return ResizeInputTensorImpl(signature_index, input_index, dims,
                               /*strict_mode=*/false);
}

Expected<void> LiteRtCompiledModelT::ResizeInputTensorImpl(
    size_t signature_index, size_t input_index, absl::Span<const int> dims,
    bool strict_mode) {
  if (signature_index >= signature_keys_.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB,
                      "Signature index is out of range of signature keys");
  }

  const absl::string_view signature_key = *signature_keys_[signature_index];
  LITERT_RETURN_IF_ERROR(ValidateSignatureIsActive(signature_key));
  auto* runner = GetSignatureRunner(signature_key);
  if (runner == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Failed to get signature runner");
  }

  const auto& input_names = runner->subgraph_input_names();
  if (input_index >= input_names.size()) {
    return Unexpected(kLiteRtStatusErrorIndexOOB, "Input index out of range");
  }

  const auto& input_name = input_names[input_index];
  auto* input_tensor = runner->input_tensor(input_name);
  if (input_tensor == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound, "Failed to get input tensor");
  }

  // Get current tensor shape.
  if (dims.empty()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "New shape must not be empty.");
  }
  for (int dim : dims) {
    if (dim < 0) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Dimensions must be nonnegative.");
    }
  }

  // Fast path: nothing to do if the runtime shape already matches the request.
  const TfLiteIntArray* runtime_shape = input_tensor->dims;
  if (runtime_shape && runtime_shape->size == static_cast<int>(dims.size())) {
    bool identical = true;
    for (size_t i = 0; i < dims.size(); ++i) {
      if (runtime_shape->data[i] != dims[i]) {
        identical = false;
        break;
      }
    }
    if (identical) {
      return {};
    }
  }

  const TfLiteIntArray* signature_shape =
      (input_tensor->dims_signature && input_tensor->dims_signature->size > 0)
          ? input_tensor->dims_signature
          : input_tensor->dims;

  if (!signature_shape) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Failed to get current shape.");
  }

  if (strict_mode) {
    if (signature_shape->size != dims.size()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "New shape rank does not match current shape rank.");
    }

    bool has_dynamic_shape = false;
    for (size_t i = 0; i < dims.size(); ++i) {
      const int signature_dim = signature_shape->data[i];
      if (signature_dim == -1) {
        has_dynamic_shape = true;
      } else if (signature_dim != dims[i]) {
        return Unexpected(kLiteRtStatusErrorInvalidArgument,
                          "New shape is not compatible with current shape.");
      }
    }
    if (!has_dynamic_shape) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Tensor does not have a dynamic shape.");
    }
  }

  // The tensors change from here on: no run stays bound.
  InvalidateBoundRuns();

  // Clears all custom memory allocations for the tensors in the signature.
  const auto clear_status = runner->ClearCustomAllocations();
  if (clear_status != kTfLiteOk) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to clear custom allocations");
  }

  // Resize the input tensor using TFLite's SignatureRunner API
  const auto status = runner->ResizeInputTensor(
      input_name, std::vector(dims.begin(), dims.end()));
  if (status != kTfLiteOk) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to resize input tensor");
  }

  cpu_buffer_requirements_.clear();
  return MarkSignatureNeedsAllocation(runner);
}

Expected<void> LiteRtCompiledModelT::MarkSignatureNeedsAllocation(
    const tflite::SignatureRunner* runner) {
  signature_needs_allocation_[runner] = true;
  InvalidateBoundRuns();
  return {};
}

Expected<void> LiteRtCompiledModelT::MarkSignatureAllocationUpToDate(
    const tflite::SignatureRunner* runner) {
  signature_needs_allocation_[runner] = false;
  return {};
}

Expected<bool> LiteRtCompiledModelT::SignatureNeedsAllocation(
    const tflite::SignatureRunner* runner) const {
  auto iter = signature_needs_allocation_.find(runner);
  if (iter == signature_needs_allocation_.end()) {
    return false;
  }
  return iter->second;
}

// Error reporter APIs implementation

void LiteRtCompiledModelT::ReportError(const char* format, ...) {
  if (!error_reporter_) {
    return;  // No error reporter configured
  }

  va_list args;
  va_start(args, format);
  error_reporter_->Report(format, args);
  va_end(args);
}

Expected<void> LiteRtCompiledModelT::ClearErrors() const {
  if (!error_reporter_) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "No error reporter configured");
  }

  auto* buffer_reporter =
      dynamic_cast<litert::BufferErrorReporter*>(error_reporter_.get());
  if (!buffer_reporter) {
    return Unexpected(
        kLiteRtStatusErrorUnsupported,
        "Clear errors is only available with buffer error reporter");
  }

  buffer_reporter->Clear();
  return {};
}

Expected<std::string> LiteRtCompiledModelT::GetErrorMessages() const {
  if (!error_reporter_) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "No error reporter configured");
  }

  auto* buffer_reporter =
      dynamic_cast<litert::BufferErrorReporter*>(error_reporter_.get());
  if (!buffer_reporter) {
    return Unexpected(
        kLiteRtStatusErrorUnsupported,
        "Get error messages is only available with buffer error reporter");
  }

  return buffer_reporter->message();
}

bool LiteRtCompiledModelT::CheckCancelledWrapper(void* data) {
  auto* model = static_cast<LiteRtCompiledModelT*>(data);
  if (model && model->check_cancelled_func_cpp_) {
    return model->check_cancelled_func_cpp_();
  }
  return false;
}

void LiteRtCompiledModelT::SetCancellationFunction(
    absl::AnyInvocable<bool()> check_cancelled_func) {
  check_cancelled_func_cpp_ = std::move(check_cancelled_func);
  check_cancelled_func_ = nullptr;
  if (!interp_) {
    return;
  }
  interp_->SetCancellationFunction(this, &CheckCancelledWrapper);
}

void LiteRtCompiledModelT::SetCancellationFunction(
    void* data, bool (*check_cancelled_func)(void*)) {
  check_cancelled_func_ = check_cancelled_func;
  check_cancelled_func_cpp_ = nullptr;

  // Set the cancellation function on the underlying TFLite interpreter
  if (!interp_) {
    return;
  }
  interp_->SetCancellationFunction(data, check_cancelled_func);
}

// -----------------------------------------------------------------------------
// Friend APIs
// -----------------------------------------------------------------------------

Expected<::tflite::Interpreter*> GetInterpreter(
    LiteRtCompiledModelT* compiled_model) {
  if (compiled_model == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Compiled model is null");
  }
  if (compiled_model->interp_ == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument, "Interpreter is null");
  }
  return compiled_model->interp_.get();
}

Expected<bool> InputTensorNeedsResize(LiteRtCompiledModelT* compiled_model,
                                      const TfLiteTensor* tensor,
                                      absl::Span<const int> new_shape) {
  return compiled_model->InputTensorNeedsResize(tensor, new_shape);
}
