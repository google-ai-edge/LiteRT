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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_XNNPACK_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_XNNPACK_RUNNER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/runners/common_nnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "pthreadpool.h"  // from @pthreadpool

namespace litert::tensor {

namespace xnnpack_runner_internal {

// Inclusive, 1-based range of `Run()` invocations of a single runner whose
// per-operator XNNPACK timings are logged when `LRT_XNN_PROFILE=1`.
struct ProfileStepRange {
  size_t first = 1;
  size_t last = 1;
};

// Parses the `LRT_XNN_PROFILE_STEP` specification: `N` (invocation N only),
// `N-M` (N through M), `N-` (N onward), or `all`. Returns `std::nullopt` when
// `spec` is malformed (empty, non-numeric, zero, or `M < N`).
std::optional<ProfileStepRange> ParseProfileStepRange(absl::string_view spec);

}  // namespace xnnpack_runner_internal

// XnnpackRunner is a class that runs an XNNPACK graph.
//
// Profiling: set `LRT_XNN_PROFILE=1` to log a per-operator time summary of
// `Run()`. By default only each runner's first invocation (the cold run) is
// logged; set `LRT_XNN_PROFILE_STEP` to `N`, `N-M`, `N-`, or `all` to log warm
// invocations instead (for a decode pass, invocation N is decode step N). The
// summary aggregates by operator type; set `LRT_XNN_PROFILE_TOP_NODES=N` to
// also log the N slowest individual operators of each logged invocation. Only
// the operator's index (position in XNNPACK's profiling order), name, and time
// are logged: `xnn_get_runtime_profiling_info` does not expose operator shapes
// or value dimensions. All variables are read once per process.
class XnnpackRunner : public NnpackRunner {
 public:
  struct RuntimeDeleter {
    void operator()(::xnn_runtime* ptr) const {
      if (ptr) {
        xnn_delete_runtime(ptr);
      }
    }
  };
  using RuntimePtr = std::unique_ptr<::xnn_runtime, RuntimeDeleter>;

  static absl::StatusOr<XnnpackRunner> Create(
      std::vector<TensorHandle> outputs, XnnpackBuildOptions options = {}) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto graph, BuildXnnpackGraph(std::move(outputs), std::move(options)));
    return XnnpackRunner(std::move(graph));
  }

  explicit XnnpackRunner(std::unique_ptr<XnnpackGraph> graph)
      : NnpackRunner(std::move(graph)) {}

  ~XnnpackRunner() override {
    // Destroy `runtime_` before `threadpool_` because XNNPACK retains a raw
    // pointer to `threadpool_` inside the runtime.
    runtime_.reset();
    if (threadpool_ != nullptr && owns_threadpool_) {
      pthreadpool_destroy(threadpool_);
    }
  }

  XnnpackRunner(XnnpackRunner&& other) noexcept
      : NnpackRunner(std::move(other)),
        runtime_(std::move(other.runtime_)),
        weights_cache_(other.weights_cache_),
        workspace_(other.workspace_),
        threadpool_(std::exchange(other.threadpool_, nullptr)),
        owns_threadpool_(std::exchange(other.owns_threadpool_, false)),
        setup_dirty_(other.setup_dirty_),
        last_externals_(std::move(other.last_externals_)),
        scratch_externals_(std::move(other.scratch_externals_)),
        setup_count_(other.setup_count_),
        num_invocations_(other.num_invocations_) {}

  XnnpackRunner& operator=(XnnpackRunner&& other) noexcept {
    if (this != &other) {
      // Destroy the current runtime before destroying an owned threadpool.
      runtime_.reset();
      if (threadpool_ != nullptr && owns_threadpool_) {
        pthreadpool_destroy(threadpool_);
      }
      NnpackRunner::operator=(std::move(other));
      runtime_ = std::move(other.runtime_);
      weights_cache_ = other.weights_cache_;
      workspace_ = other.workspace_;
      threadpool_ = std::exchange(other.threadpool_, nullptr);
      owns_threadpool_ = std::exchange(other.owns_threadpool_, false);
      setup_dirty_ = other.setup_dirty_;
      last_externals_ = std::move(other.last_externals_);
      scratch_externals_ = std::move(other.scratch_externals_);
      setup_count_ = other.setup_count_;
      num_invocations_ = other.num_invocations_;
    }
    return *this;
  }

  absl::Status SetNumThreads(size_t num_threads) override {
    // Fails once the runtime exists, which keeps the pool below from being
    // destroyed while the runtime still uses it.
    LRT_TENSOR_RETURN_IF_ERROR(NnpackRunner::SetNumThreads(num_threads));
    if (threadpool_ != nullptr && owns_threadpool_) {
      pthreadpool_destroy(threadpool_);
    }
    threadpool_ = nullptr;
    owns_threadpool_ = false;
    if (num_threads > 1) {
      threadpool_ = pthreadpool_create(num_threads);
      owns_threadpool_ = threadpool_ != nullptr;
    }
    return absl::OkStatus();
  }

  // Attaches an externally owned `pthreadpool_t` (must outlive this runner) so
  // multiple compiled passes can share a single worker pool without thread
  // oversubscription.
  absl::Status SetThreadpool(pthreadpool_t threadpool) {
    const size_t num_threads =
        threadpool != nullptr ? pthreadpool_get_threads_count(threadpool) : 1;
    LRT_TENSOR_RETURN_IF_ERROR(NnpackRunner::SetNumThreads(num_threads));
    if (threadpool_ != nullptr && owns_threadpool_) {
      pthreadpool_destroy(threadpool_);
    }
    threadpool_ = threadpool;
    owns_threadpool_ = false;
    return absl::OkStatus();
  }

  void SetWeightsCache(xnn_weights_cache_t weights_cache) {
    weights_cache_ = weights_cache;
  }

  void SetWorkspace(xnn_workspace_t workspace) { workspace_ = workspace; }

  xnn_weights_cache_t weights_cache() const { return weights_cache_; }
  xnn_workspace_t workspace() const { return workspace_; }
  pthreadpool_t threadpool() const { return threadpool_; }
  xnn_runtime_t runtime() const { return runtime_.get(); }
  // Number of `xnn_setup_runtime_v2` calls made by this runner (for testing).
  size_t setup_count() const { return setup_count_; }

 protected:
  uint32_t FlagExternalInput() const override {
    return XNN_VALUE_FLAG_EXTERNAL_INPUT;
  }
  uint32_t FlagExternalOutput() const override {
    return XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
  }

  void OnShapesChanged() override { setup_dirty_ = true; }
  void OnExternalBuffersMutated() override { setup_dirty_ = true; }

  absl::Status CreateRuntime() override;
  absl::Status SetExternalValueShape(uint32_t id,
                                     absl::Span<const size_t> dims) override;
  absl::Status ReshapeRuntime() override;
  absl::Status GetExternalValueShape(uint32_t id,
                                     std::vector<size_t>& dims) override;
  absl::Status SetupExternalValues(
      absl::Span<NnpackValue> values,
      const absl::flat_hash_map<uint32_t, std::shared_ptr<Buffer>>&
          external_buffers,
      std::vector<LockedBufferSpan<const std::byte>>& locks) override;
  absl::Status InvokeRuntime() override;

 private:
  RuntimePtr runtime_ = nullptr;
  xnn_weights_cache_t weights_cache_ = nullptr;
  xnn_workspace_t workspace_ = nullptr;
  pthreadpool_t threadpool_ = nullptr;
  bool owns_threadpool_ = false;
  bool setup_dirty_ = true;
  std::vector<xnn_external_value> last_externals_;
  std::vector<xnn_external_value> scratch_externals_;
  size_t setup_count_ = 0;
  // Number of completed `InvokeRuntime()` calls, used to select which
  // invocations `LRT_XNN_PROFILE_STEP` logs.
  size_t num_invocations_ = 0;
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_XNNPACK_RUNNER_H_
