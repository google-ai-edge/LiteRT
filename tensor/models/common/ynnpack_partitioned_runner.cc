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

#include "tensor/models/common/ynnpack_partitioned_runner.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/runners/ynnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common::ynnpack_internal {
namespace {

// Crossing count of the split points that aren't allowed.
constexpr size_t kForbiddenSplit = std::numeric_limits<size_t>::max();

// Operations reachable from some outputs, in topological order.
struct OperationOrder {
  std::vector<std::shared_ptr<graph::Operation>> ops;
  absl::flat_hash_map<const graph::Operation*, size_t> index;

  // Index of the operation producing `tensor`, or -1 for graph inputs and
  // constants.
  int64_t ProducerIndex(const graph::Tensor& tensor) const {
    if (tensor.group == nullptr || tensor.group->producer == nullptr) {
      return -1;
    }
    const auto it = index.find(tensor.group->producer.get());
    return it == index.end() ? -1 : static_cast<int64_t>(it->second);
  }
};

OperationOrder SortOperations(absl::Span<const TensorHandle> outputs) {
  OperationOrder order;
  absl::flat_hash_set<const graph::Operation*> visited;
  struct Frame {
    std::shared_ptr<graph::Operation> op;
    size_t next_input = 0;
  };
  std::vector<Frame> stack;
  const auto push_producer = [&](const graph::Tensor& tensor) {
    if (tensor.group == nullptr) return;
    std::shared_ptr<graph::Operation> producer = tensor.group->producer;
    if (producer == nullptr || !visited.insert(producer.get()).second) return;
    stack.push_back({std::move(producer)});
  };
  for (const TensorHandle& output : outputs) {
    push_producer(output.GetRaw());
    while (!stack.empty()) {
      Frame& frame = stack.back();
      if (frame.next_input < frame.op->inputs.size()) {
        // Copied: `push_producer` may reallocate `stack`.
        const graph::Tensor input = frame.op->inputs[frame.next_input++];
        push_producer(input);
        continue;
      }
      order.index[frame.op.get()] = order.ops.size();
      order.ops.push_back(std::move(frame.op));
      stack.pop_back();
    }
  }
  return order;
}

// Runs `num_tasks` tasks on up to `max_workers` large-stack threads.
absl::Status RunInParallel(size_t num_tasks, size_t max_workers,
                           absl::FunctionRef<absl::Status(size_t)> task) {
  std::vector<absl::Status> statuses(num_tasks);
  std::atomic<size_t> next{0};
  const auto worker = [&]() {
    for (size_t i = next.fetch_add(1, std::memory_order_relaxed); i < num_tasks;
         i = next.fetch_add(1, std::memory_order_relaxed)) {
      statuses[i] = RunWithLargeStack([&]() { return task(i); });
    }
  };
  const size_t num_workers =
      std::max<size_t>(1, std::min(num_tasks, max_workers));
  std::vector<std::thread> threads;
  threads.reserve(num_workers - 1);
  for (size_t i = 1; i < num_workers; ++i) threads.emplace_back(worker);
  worker();
  for (std::thread& thread : threads) thread.join();
  for (absl::Status& task_status : statuses) {
    LRT_TENSOR_RETURN_IF_ERROR(task_status);
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<size_t>> ChooseChunkSplits(
    absl::Span<const size_t> crossing_counts, int num_chunks) {
  if (crossing_counts.empty()) {
    return absl::InvalidArgumentError("ChooseChunkSplits: no operations");
  }
  const size_t num_ops = crossing_counts.size() - 1;
  const size_t chunks =
      std::min(num_ops, static_cast<size_t>(std::max(1, num_chunks)));
  std::vector<size_t> splits;
  if (chunks <= 1) return splits;
  const size_t window = std::max<size_t>(1, num_ops / (4 * chunks));
  size_t previous = 0;
  for (size_t k = 1; k < chunks; ++k) {
    const size_t target = k * num_ops / chunks;
    const size_t lo =
        std::max(previous + 1, target > window ? target - window : size_t{1});
    const size_t hi = std::min(num_ops - 1, target + window);
    if (lo > hi) continue;
    size_t best = lo;
    for (size_t c = lo; c <= hi; ++c) {
      const auto distance = [target](size_t x) {
        return x > target ? x - target : target - x;
      };
      if (crossing_counts[c] < crossing_counts[best] ||
          (crossing_counts[c] == crossing_counts[best] &&
           distance(c) < distance(best))) {
        best = c;
      }
    }
    if (crossing_counts[best] == kForbiddenSplit) continue;
    splits.push_back(best);
    previous = best;
  }
  return splits;
}

absl::StatusOr<PartitionedYnnpackRunner> PartitionedYnnpackRunner::Create(
    const std::vector<TensorHandle>& outputs, int num_chunks) {
  PartitionedYnnpackRunner result;
  const auto create_single = [&]() -> absl::StatusOr<PartitionedYnnpackRunner> {
    LRT_TENSOR_ASSIGN_OR_RETURN(YnnpackRunner runner,
                                YnnpackRunner::Create(outputs));
    result.chunks_.push_back({std::move(runner), {}});
    return std::move(result);
  };
  if (num_chunks <= 1) return create_single();

  const OperationOrder order = SortOperations(outputs);
  const size_t num_ops = order.ops.size();
  // Outputs that no operation produces (graph inputs or constants) have no
  // chunk to come from.
  for (const TensorHandle& output : outputs) {
    if (order.ProducerIndex(output.GetRaw()) < 0) return create_single();
  }
  if (num_ops < 2) return create_single();

  // Last consumer of each tensor that an operation of the graph produces.
  absl::flat_hash_map<graph::Tensor, size_t> last_use;
  for (size_t j = 0; j < num_ops; ++j) {
    for (const graph::Tensor& input : order.ops[j]->inputs) {
      if (order.ProducerIndex(input) < 0) continue;
      size_t& last = last_use[input];
      last = std::max(last, j);
    }
  }
  // `crossing[c]`: number of tensors produced before operation `c` and read
  // from operation `c` on.
  // The YNNPACK backend can't pass quantized values between subgraphs, so no
  // split may be crossed by one.
  std::vector<int64_t> delta(num_ops + 2, 0);
  std::vector<int64_t> quantized_delta(num_ops + 2, 0);
  for (const auto& [tensor, last] : last_use) {
    const int64_t producer = order.ProducerIndex(tensor);
    ++delta[producer + 1];
    --delta[last + 1];
    LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                                graph::GetInfo(tensor));
    if (info.quantization != nullptr) {
      ++quantized_delta[producer + 1];
      --quantized_delta[last + 1];
    }
  }
  std::vector<size_t> crossing(num_ops + 1, 0);
  int64_t running = 0;
  int64_t quantized_running = 0;
  for (size_t c = 0; c <= num_ops; ++c) {
    running += delta[c];
    quantized_running += quantized_delta[c];
    crossing[c] =
        quantized_running > 0 ? kForbiddenSplit : static_cast<size_t>(running);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<size_t> splits,
                              ChooseChunkSplits(crossing, num_chunks));
  std::vector<size_t> bounds = {0};
  bounds.insert(bounds.end(), splits.begin(), splits.end());
  bounds.push_back(num_ops);
  const auto chunk_of = [&](size_t op_index) {
    return static_cast<size_t>(
        std::upper_bound(bounds.begin(), bounds.end(), op_index) -
        bounds.begin() - 1);
  };

  absl::flat_hash_set<graph::Tensor> graph_outputs;
  for (const TensorHandle& output : outputs) {
    graph_outputs.insert(output.GetRaw());
  }

  // Compute every chunk's outputs and boundary inputs before lowering, which
  // detaches the producers.
  const size_t num_bounds = bounds.size() - 1;
  std::vector<std::vector<TensorHandle>> chunk_outputs(num_bounds);
  std::vector<std::vector<std::pair<TensorHandle, size_t>>> boundary_inputs(
      num_bounds);
  for (size_t k = 0; k < num_bounds; ++k) {
    absl::flat_hash_set<graph::Tensor> seen_inputs;
    for (size_t j = bounds[k]; j < bounds[k + 1]; ++j) {
      const graph::Operation& op = *order.ops[j];
      LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<graph::Tensor> op_outputs,
                                  graph::GetOutputs(op));
      for (const graph::Tensor& tensor : op_outputs) {
        const auto it = last_use.find(tensor);
        const bool read_later =
            it != last_use.end() && it->second >= bounds[k + 1];
        if (read_later || graph_outputs.contains(tensor)) {
          chunk_outputs[k].push_back(TensorHandle(tensor));
          result.producer_chunk_[tensor] = k;
        }
      }
      for (const graph::Tensor& input : op.inputs) {
        const int64_t producer = order.ProducerIndex(input);
        if (producer < 0 || static_cast<size_t>(producer) >= bounds[k]) {
          continue;
        }
        if (seen_inputs.insert(input).second) {
          boundary_inputs[k].emplace_back(TensorHandle(input),
                                          chunk_of(producer));
        }
      }
    }
  }

  for (size_t k = 0; k < num_bounds; ++k) {
    if (chunk_outputs[k].empty()) {
      return absl::InternalError(
          absl::StrCat("PartitionedYnnpackRunner: chunk ", k, " of ",
                       num_bounds, " has no outputs"));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(YnnpackRunner runner,
                                YnnpackRunner::Create(chunk_outputs[k]));
    // The tensors this chunk produces for later chunks become their external
    // inputs.
    DetachCompiledGraphProducers(chunk_outputs[k]);
    result.chunks_.push_back(
        {std::move(runner), std::move(boundary_inputs[k])});
  }
  return result;
}

absl::Status PartitionedYnnpackRunner::PrepareRuntimes(
    ynn_threadpool_t threadpool, ynn_threadpool_t optimize_threadpool,
    PrepareStats* stats) {
  if (stats != nullptr) {
    *stats = PrepareStats{};
    stats->num_chunks = chunks_.size();
    stats->num_values = num_values();
    stats->max_chunk_values = max_chunk_values();
  }
  if (chunks_.size() == 1) {
    YnnpackRunner& runner = chunks_.front().runner;
    if (threadpool != nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(runner.SetThreadpool(threadpool));
    }
    runner.set_optimize_threadpool(optimize_threadpool);
    const absl::Time t0 = stats != nullptr ? absl::Now() : absl::InfinitePast();
    absl::Status status =
        RunWithLargeStack([&]() { return runner.PrepareRuntime(); });
    if (stats != nullptr && status.ok()) {
      const int64_t elapsed_us = absl::ToInt64Microseconds(absl::Now() - t0);
      stats->wall_us = elapsed_us;
      stats->sum_chunk_us = elapsed_us;
      stats->max_chunk_us = elapsed_us;
      stats->sum_optimize_us = runner.compile_timing().optimize_subgraph_us;
      stats->max_optimize_us = stats->sum_optimize_us;
      stats->sum_create_us = runner.compile_timing().create_runtime_us;
      stats->max_create_us = stats->sum_create_us;
    }
    return status;
  }
  // Slinky compiles single-threaded, so the chunks compile concurrently.
  // `ynn_create_runtime` only reads `threadpool`'s size, to schedule the loops
  // of the runtime in parallel, but constant folding in `ynn_optimize_subgraph`
  // runs on a threadpool, which concurrent callers may only share when it is
  // thread-safe (`optimize_threadpool`); otherwise it runs without one.
  std::vector<std::pair<size_t, size_t>> order;
  order.reserve(chunks_.size());
  for (size_t k = 0; k < chunks_.size(); ++k) {
    Chunk& chunk = chunks_[k];
    if (threadpool != nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(chunk.runner.SetThreadpool(threadpool));
    }
    chunk.runner.set_optimize_without_threadpool(true);
    chunk.runner.set_optimize_threadpool(optimize_threadpool);
    size_t const_bytes = 0;
    for (const NnpackValue& val : chunk.runner.graph().values()) {
      if (val.flags == 0 && val.info.buffer != nullptr) {
        const_bytes += val.data.size();
      }
    }
    order.emplace_back(const_bytes, k);
  }
  // Start the heaviest chunks (e.g. `lm_head`) first to minimize tail latency.
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second > b.second;
  });
  const size_t hardware_threads =
      std::max<size_t>(1, std::thread::hardware_concurrency());
  const bool timing = std::getenv("LRT_INIT_TIMING") != nullptr;
  const bool record_chunks = timing || stats != nullptr;
  std::vector<int64_t> chunk_us(record_chunks ? chunks_.size() : 0, 0);
  const absl::Time t0 = absl::Now();
  absl::Status status =
      RunInParallel(order.size(), hardware_threads, [&](size_t idx) {
        const size_t k = order[idx].second;
        const absl::Time cs =
            record_chunks ? absl::Now() : absl::InfinitePast();
        absl::Status s = chunks_[k].runner.PrepareRuntime();
        if (record_chunks) {
          chunk_us[k] = absl::ToInt64Microseconds(absl::Now() - cs);
        }
        return s;
      });
  const absl::Duration wall = absl::Now() - t0;
  if (record_chunks) {
    int64_t sum_us = 0;
    int64_t max_us = 0;
    size_t max_k = 0;
    int64_t sum_opt_us = 0;
    int64_t max_opt_us = 0;
    int64_t sum_create_us = 0;
    int64_t max_create_us = 0;
    for (size_t k = 0; k < chunk_us.size(); ++k) {
      sum_us += chunk_us[k];
      if (chunk_us[k] > max_us) {
        max_us = chunk_us[k];
        max_k = k;
      }
      const YnnpackRunner::CompileTiming& ct =
          chunks_[k].runner.compile_timing();
      sum_opt_us += ct.optimize_subgraph_us;
      max_opt_us = std::max(max_opt_us, ct.optimize_subgraph_us);
      sum_create_us += ct.create_runtime_us;
      max_create_us = std::max(max_create_us, ct.create_runtime_us);
    }
    if (stats != nullptr && status.ok()) {
      stats->wall_us = absl::ToInt64Microseconds(wall);
      stats->sum_chunk_us = sum_us;
      stats->max_chunk_us = max_us;
      stats->sum_optimize_us = sum_opt_us;
      stats->max_optimize_us = max_opt_us;
      stats->sum_create_us = sum_create_us;
      stats->max_create_us = max_create_us;
    }
    if (timing) {
      ABSL_LOG(INFO) << "LRT_INIT_TIMING ynn_prepare chunks=" << chunks_.size()
                     << " wall_ms=" << absl::ToDoubleMilliseconds(wall)
                     << " sum_ms=" << (static_cast<double>(sum_us) / 1000.0)
                     << " max_chunk=" << max_k << " ("
                     << (static_cast<double>(max_us) / 1000.0) << " ms, vals="
                     << chunks_[max_k].runner.graph().values().size() << ")";
    }
  }
  return status;
}

void PartitionedYnnpackRunner::CollectPackedOnlyBuffers(
    absl::string_view protected_tensor_name,
    std::vector<std::shared_ptr<Buffer>>* out) const {
  if (out == nullptr) return;
  for (const Chunk& chunk : chunks_) {
    for (const NnpackValue& val : chunk.runner.graph().values()) {
      if (!val.packed_only || val.info.buffer == nullptr) continue;
      if (!protected_tensor_name.empty() &&
          val.info.name == protected_tensor_name) {
        continue;
      }
      out->push_back(val.info.buffer);
    }
  }
}

bool PartitionedYnnpackRunner::Contains(const TensorHandle& handle) const {
  if (!handle.GetStatus().ok()) return false;
  for (const Chunk& chunk : chunks_) {
    if (chunk.runner.graph().Lookup(handle).ok()) return true;
  }
  return false;
}

bool PartitionedYnnpackRunner::IsExternalInput(
    const Chunk& chunk, const TensorHandle& handle) const {
  const absl::StatusOr<size_t> index = chunk.runner.graph().Lookup(handle);
  if (!index.ok()) return false;
  return (chunk.runner.graph().values()[*index].flags &
          YNN_VALUE_FLAG_EXTERNAL_INPUT) != 0;
}

absl::Status PartitionedYnnpackRunner::SetInput(
    const TensorHandle& handle, absl::Span<const std::byte> data) {
  if (chunks_.size() == 1) {
    return chunks_.front().runner.SetInput(handle, data);
  }
  bool bound = false;
  for (Chunk& chunk : chunks_) {
    if (!IsExternalInput(chunk, handle)) continue;
    LRT_TENSOR_RETURN_IF_ERROR(chunk.runner.SetInput(handle, data));
    bound = true;
  }
  if (!bound) {
    return absl::NotFoundError(
        absl::StrCat("PartitionedYnnpackRunner: no chunk reads input '",
                     handle.GetName(), "'"));
  }
  return absl::OkStatus();
}

absl::Status PartitionedYnnpackRunner::ReshapeInput(
    const TensorHandle& handle, absl::Span<const int32_t> shape) {
  if (chunks_.size() == 1) {
    return chunks_.front().runner.ReshapeInput(handle, shape);
  }
  for (Chunk& chunk : chunks_) {
    if (!IsExternalInput(chunk, handle)) continue;
    LRT_TENSOR_RETURN_IF_ERROR(chunk.runner.ReshapeInput(handle, shape));
  }
  return absl::OkStatus();
}

absl::Status PartitionedYnnpackRunner::SetOutput(const TensorHandle& handle,
                                                 absl::Span<std::byte> data) {
  LRT_TENSOR_ASSIGN_OR_RETURN(YnnpackRunner * runner, ProducerOf(handle));
  return runner->SetOutput(handle, data);
}

absl::Status PartitionedYnnpackRunner::Run() {
  for (Chunk& chunk : chunks_) {
    for (const auto& [handle, producer] : chunk.boundary_inputs) {
      const YnnpackRunner& source = chunks_[producer].runner;
      // Outputs whose shapes depend on reshaped inputs (e.g. the active KV
      // cache length) propagate their shapes to the next chunks.
      LRT_TENSOR_ASSIGN_OR_RETURN(const size_t source_index,
                                  source.graph().Lookup(handle));
      LRT_TENSOR_ASSIGN_OR_RETURN(const size_t target_index,
                                  chunk.runner.graph().Lookup(handle));
      const graph::TensorInformation& source_info =
          source.graph().values()[source_index].info;
      if (chunk.runner.graph().values()[target_index].info.shape !=
          source_info.shape) {
        LRT_TENSOR_RETURN_IF_ERROR(
            chunk.runner.ReshapeInput(handle, source_info.shape));
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(const LockedBufferSpan<const std::byte> data,
                                  source.ReadOutput(handle));
      const size_t expected_bytes =
          BufferSize(source_info.type, source_info.GetSize());
      if (data.size() < expected_bytes) {
        return absl::FailedPreconditionError(
            absl::StrCat("PartitionedYnnpackRunner: output buffer for '",
                         handle.GetName(), "' is smaller than expected (",
                         data.size(), " < ", expected_bytes, ")"));
      }
      LRT_TENSOR_RETURN_IF_ERROR(chunk.runner.SetInput(
          handle, absl::MakeConstSpan(data.data(), expected_bytes)));
    }
    LRT_TENSOR_RETURN_IF_ERROR(chunk.runner.Run());
  }
  return absl::OkStatus();
}

size_t PartitionedYnnpackRunner::num_values() const {
  size_t total = 0;
  for (const Chunk& chunk : chunks_) {
    total += chunk.runner.graph().values().size();
  }
  return total;
}

size_t PartitionedYnnpackRunner::max_chunk_values() const {
  size_t max_vals = 0;
  for (const Chunk& chunk : chunks_) {
    max_vals = std::max(max_vals, chunk.runner.graph().values().size());
  }
  return max_vals;
}

absl::StatusOr<YnnpackRunner*> PartitionedYnnpackRunner::ProducerOf(
    const TensorHandle& handle) {
  if (chunks_.size() == 1) return &chunks_.front().runner;
  const auto it = producer_chunk_.find(handle.GetRaw());
  if (it == producer_chunk_.end()) {
    return absl::NotFoundError(
        absl::StrCat("PartitionedYnnpackRunner: no chunk produces '",
                     handle.GetName(), "'"));
  }
  return &chunks_[it->second].runner;
}

}  // namespace litert::tensor::models::common::ynnpack_internal
