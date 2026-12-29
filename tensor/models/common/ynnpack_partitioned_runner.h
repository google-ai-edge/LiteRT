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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_YNNPACK_PARTITIONED_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_YNNPACK_PARTITIONED_RUNNER_H_

// Runs one Tensor API graph as a chain of YNNPACK runtimes.
//
// YNNPACK's graph optimization and Slinky pipeline building grow faster than
// linearly with the size of a subgraph, so compiling a whole decoder pass as
// one subgraph takes seconds. Splitting the pass into chunks of consecutive
// operations, like the TFLite YNNPACK delegate's partitions, makes compilation
// roughly linear, and the chunks compile in parallel.
//
// The tensors that cross chunk boundaries become external outputs of their
// producing chunk and external inputs of the chunks consuming them, bound to
// the producer's output buffer without copies.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/internal/graph.h"
#include "tensor/runners/ynnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common::ynnpack_internal {

// Returns the indices at which the topologically sorted operations reachable
// from `outputs` are split into at most `num_chunks` chunks (exclusive end of
// each chunk but the last), choosing near-even split points that minimize the
// number of tensors crossing them. Exposed for tests.
absl::StatusOr<std::vector<size_t>> ChooseChunkSplits(
    absl::Span<const size_t> crossing_counts, int num_chunks);

class PartitionedYnnpackRunner {
 public:
  // Lowers the graph reachable from `outputs` into up to `num_chunks` YNNPACK
  // subgraphs. `num_chunks <= 1` lowers a single subgraph.
  //
  // Warning: detaches the producers of the lowered graph, like
  // `DetachCompiledGraphProducers`.
  static absl::StatusOr<PartitionedYnnpackRunner> Create(
      const std::vector<TensorHandle>& outputs, int num_chunks);

  PartitionedYnnpackRunner(PartitionedYnnpackRunner&&) noexcept = default;
  PartitionedYnnpackRunner& operator=(PartitionedYnnpackRunner&&) noexcept =
      default;

  // Optimizes the subgraphs and creates their runtimes on `threadpool` (may be
  // null), in parallel when there are several chunks. When
  // `optimize_threadpool` is set (a thread-safe work-stealing
  // `slinky::thread_pool_impl`), every chunk runs `ynn_optimize_subgraph`
  // (including `pack_b` constant folding) on it, so large projections like
  // `lm_head` pack across all cores while chunks compile concurrently;
  // otherwise constant folding of concurrently compiled chunks is
  // single-threaded.
  struct PrepareStats {
    size_t num_chunks = 0;
    size_t num_values = 0;
    size_t max_chunk_values = 0;
    int64_t wall_us = 0;
    int64_t sum_chunk_us = 0;
    int64_t max_chunk_us = 0;
    int64_t sum_optimize_us = 0;
    int64_t max_optimize_us = 0;
    int64_t sum_create_us = 0;
    int64_t max_create_us = 0;
  };

  absl::Status PrepareRuntimes(ynn_threadpool_t threadpool,
                               ynn_threadpool_t optimize_threadpool = nullptr,
                               PrepareStats* stats = nullptr);

  // Appends all `packed_only` source buffers across chunks (excluding tensors
  // named `protected_tensor_name`) to `out` before `PrepareRuntimes()` drops
  // them.
  void CollectPackedOnlyBuffers(
      absl::string_view protected_tensor_name,
      std::vector<std::shared_ptr<Buffer>>* out) const;

  // Whether `handle` is a value of any chunk.
  bool Contains(const TensorHandle& handle) const;

  // Binds `data` to the external input `handle` of every chunk reading it.
  absl::Status SetInput(const TensorHandle& handle,
                        absl::Span<const std::byte> data);
  absl::Status SetInput(const TensorHandle& handle,
                        absl::Span<const float> data) {
    return SetInput(handle, absl::MakeConstSpan(
                                reinterpret_cast<const std::byte*>(data.data()),
                                data.size() * sizeof(float)));
  }
  absl::Status ReshapeInput(const TensorHandle& handle,
                            absl::Span<const int32_t> shape);
  // Binds `data` to the external output `handle` of its producing chunk.
  absl::Status SetOutput(const TensorHandle& handle,
                         absl::Span<std::byte> data);

  // Runs the chunks in order.
  absl::Status Run();

  template <class T>
  absl::StatusOr<LockedBufferSpan<const T>> ReadOutputAs(
      const TensorHandle& handle) {
    LRT_TENSOR_ASSIGN_OR_RETURN(YnnpackRunner * runner, ProducerOf(handle));
    return runner->ReadOutputAs<T>(handle);
  }

  size_t num_chunks() const { return chunks_.size(); }
  // Total number of values over all chunks.
  size_t num_values() const;
  // Largest value count of any single chunk.
  size_t max_chunk_values() const;

 private:
  struct Chunk {
    YnnpackRunner runner;
    // Tensors produced by earlier chunks that this chunk reads, with the
    // index of their producing chunk.
    std::vector<std::pair<TensorHandle, size_t>> boundary_inputs;
  };

  PartitionedYnnpackRunner() = default;

  absl::StatusOr<YnnpackRunner*> ProducerOf(const TensorHandle& handle);
  bool IsExternalInput(const Chunk& chunk, const TensorHandle& handle) const;

  std::vector<Chunk> chunks_;
  // Chunk producing each external output of a chunk.
  absl::flat_hash_map<graph::Tensor, size_t> producer_chunk_;
};

}  // namespace litert::tensor::models::common::ynnpack_internal

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_YNNPACK_PARTITIONED_RUNNER_H_
