// Copyright 2026 Amlogic, Inc.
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

#ifndef ODML_LITERT_LITERT_VENDORS_AMLOGIC_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_
#define ODML_LITERT_LITERT_VENDORS_AMLOGIC_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/amlogic/core/nnsdk_func.h"
#include "litert/vendors/amlogic/dispatch/registry.h"
#include "litert/vendors/c/litert_dispatch.h"

/// @file
/// @module amlogic_dispatch
/// @brief Per-model dispatch device context: tensor-buffer registry plus the
/// shared AdlaRuntime cache (one amlnn_init per compiled ADLA binary).

/**
 * @brief NNSDK runtime shared by every partition of one compiled ADLA model.
 *
 * The compiler packs all partitions into a single ADLA binary and every
 * dispatch op references that same asset buffer, so amlnn_init runs once and
 * the returned qcontext serves all aml_partition_N invocation contexts.
 * The "active subgraph" cursor lives inside the shared qcontext, so select /
 * run sequences are serialized with invoke_mutex.
 */
struct AdlaRuntime {
  aml_nnsdk::AML_NN aml_nn;      /**< Func table + the single qcontext. */
  std::vector<uint8_t> adla_bin; /**< Sole copy of the shared ADLA bytecode. */
  size_t adla_bin_size = 0;
  int subgraph_num = 1;    /**< Queried AMLNN_QUERY_SUBGRAPH_NUM. */
  std::mutex invoke_mutex; /**< Serializes select/run on the shared qcontext. */

  /**
   * @brief SDK-allocated DMA output buffers for one subgraph.
   * @note Virtual-address mode: amlnn_alloc_dma_mem allocates (nnsdk2.h rule)
   *       and returns cpu-visible viraddr; binding happens before each run.
   */
  struct OutputDmaGroup {
    amlnn_dma_config config; /**< Config shared by alloc/bind/free. */
    std::vector<amlnn_dma_memory> mems; /**< Index-aligned with output index. */
  };

  /**
   * @brief Allocate one DMA buffer per output of subgraph_idx.
   * @param sizes_with_stride Per-output allocation sizes from
   *                          AMLNN_QUERY_OUTPUT_ATTR (size_with_stride, or
   *                          size when the deprecated field reports 0).
   * @return true when the group is ready (or already present); false when DMA
   *         symbols are missing or allocation failed, in which case the
   *         caller keeps the amlnn_outputs_get fallback.
   * @note Caller must hold invoke_mutex; the qcontext must be selected to
   *       subgraph_idx (alloc follows select+query per the SDK sample).
   */
  bool AllocOutputDma(uint32_t subgraph_idx,
                      const std::vector<uint32_t>& sizes_with_stride);

  /**
   * @brief Bind the stored group as outputs ahead of a run.
   * @return true when every buffer is bound and cpu-mapped; on failure all
   *         bindings are released (best effort) and the group is erased so
   *         later invocations use the amlnn_outputs_get path.
   * @note Caller must hold invoke_mutex; the qcontext must already be
   *       selected to subgraph_idx.
   */
  bool BindOutputDma(uint32_t subgraph_idx);

  std::map<uint32_t, OutputDmaGroup> output_dma_by_subgraph_;

  ~AdlaRuntime();
};

class LiteRtDispatchDeviceContextT {
 public:
  using Ptr = std::unique_ptr<LiteRtDispatchDeviceContextT>;

  ~LiteRtDispatchDeviceContextT();

  /**
   * @brief Create a DeviceContext (tensor-buffer registry).
   * @param runtime_context Runtime function table; all tensor-buffer queries
   *                        route through it instead of the global C API.
   */
  static litert::Expected<Ptr> Create(
      const LiteRtRuntimeContext* runtime_context);

  const LiteRtRuntimeContext* runtime_context() const {
    return runtime_context_;
  }

  litert::Expected<LiteRtTensorBufferHandle> RegisterTensorBuffer(
      LiteRtTensorBuffer tensor_buffer);

  litert::Expected<void> UnregisterTensorBuffer(
      LiteRtTensorBufferHandle tensor_buffer_handle);

  litert::Expected<LiteRtTensorBuffer> GetTensorBuffer(
      LiteRtTensorBufferHandle tensor_buffer_handle);

  /**
   * @brief Return the shared AdlaRuntime for this bytecode, amlnn_init'ing it
   *        once per unique (bytecode address, size).
   * @note  All partitions of one compiled model reference the same asset
   *        buffer, so they map to one runtime entry holding one qcontext.
   *        The key stays valid for the device context's lifetime because the
   *        delegate keeps the model (and its mmap region) alive.
   */
  litert::Expected<std::shared_ptr<AdlaRuntime>> GetOrLoadAdlaRuntime(
      const LiteRtMemBuffer* exec_bytecode_buffer);

 private:
  struct TensorBufferRegistryEntry {
    LiteRtTensorBuffer tensor_buffer;
    explicit TensorBufferRegistryEntry(LiteRtTensorBuffer tensor_buffer_)
        : tensor_buffer(tensor_buffer_) {}
    bool operator==(const TensorBufferRegistryEntry& other) const {
      return tensor_buffer == other.tensor_buffer;
    }
  };

  using TensorBufferRegistry =
      litert::amlogic::Registry<LiteRtTensorBufferHandle,
                                TensorBufferRegistryEntry>;

  LiteRtDispatchDeviceContextT() = default;

  const LiteRtRuntimeContext* runtime_context_ = nullptr;

  using AdlaRuntimeKey = std::pair<const void*, size_t>;

  TensorBufferRegistry tensor_buffer_registry_;

  std::mutex adla_runtime_cache_mutex_;
  std::map<AdlaRuntimeKey, std::shared_ptr<AdlaRuntime>> adla_runtime_cache_;
};

#endif  // ODML_LITERT_LITERT_VENDORS_AMLOGIC_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_
