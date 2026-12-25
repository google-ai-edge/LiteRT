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

#ifndef LITERT_VENDORS_AMLOGIC_CORE_NNSDK_FUNC_H_
#define LITERT_VENDORS_AMLOGIC_CORE_NNSDK_FUNC_H_

#include <dlfcn.h>

#include <cstdint>

#include "nnsdk/include/nnsdk2.h"

/// @file
/// @brief dlopen wrappers for libnnsdk.so (NNSDK2 / amlnn_* APIs) used by
/// dispatch.
///
/// Runtime only; not part of aml_compiler_core. NNSDK1 (module_*) removed.

namespace aml_nnsdk {

typedef int (*amlnn_init_func)(void** context, void* model, uint32_t size,
                               amlnn_init_config* init_config);
typedef int (*amlnn_destroy_func)(void* context);
typedef int (*amlnn_query_func)(void* context, amlnn_query_cmd query_cmd,
                                void* info, uint32_t size);
typedef int (*amlnn_inputs_set_func)(void* context, uint32_t n_inputs,
                                     amlnn_input inputs[]);
typedef int (*amlnn_run_func)(void* context, amlnn_run_config* run_config);
typedef int (*amlnn_outputs_get_func)(void* context, uint32_t n_outputs,
                                      amlnn_output outputs[]);

/**
 * @brief Optional multi-subgraph selector (amlnn_select_subgraph).
 * @note Subgraph count is queried via amlnn_query(AMLNN_QUERY_SUBGRAPH_NUM).
 */
typedef int (*amlnn_select_subgraph_func)(void* context,
                                          uint32_t subgraph_index);

/**
 * @brief Optional ADLA DMA memory APIs (amlnn_*_dma_mem).
 * @note Present only in newer SDKs; when any symbol is missing the DMA output
 *       path stays disabled and dispatch falls back to amlnn_outputs_get.
 * @note Virtual-address mode requires allocation via amlnn_alloc_dma_mem
 *       (nnsdk2.h usage rule). External DMA-BUF mode instead passes an fd
 *       (amlnn_dma_memory::fd, AMLNN_EXT_BUFFER_DMA_BUF) to amlnn_bind_dma_mem
 *       and does not alloc or free that buffer. unbind_dma_mem releases every
 *       binding of the context (1-arg form per nnsdk2.h).
 */
typedef int (*amlnn_alloc_dma_mem_func)(void* context,
                                        amlnn_dma_memory* dma_memory,
                                        amlnn_dma_config* dma_config);
typedef int (*amlnn_bind_dma_mem_func)(void* context,
                                       amlnn_dma_memory* dma_memory,
                                       amlnn_dma_config* dma_config);
typedef int (*amlnn_unbind_dma_mem_func)(void* context);
typedef int (*amlnn_free_dma_mem_func)(void* context,
                                       amlnn_dma_memory* dma_memory,
                                       amlnn_dma_config* dma_config);

/**
 * @brief Function-pointer table for NNSDK2 (amlnn_* APIs).
 * @note select_subgraph and the dma_mem group are optional (dlsym); older
 *       SDKs may omit them.
 */
typedef struct _nnsdk2_func_api {
  amlnn_init_func init;
  amlnn_destroy_func destroy;
  amlnn_query_func query;
  amlnn_inputs_set_func inputs_set;
  amlnn_run_func run;
  amlnn_outputs_get_func outputs_get;
  amlnn_select_subgraph_func select_subgraph;
  amlnn_alloc_dma_mem_func alloc_dma_mem;
  amlnn_bind_dma_mem_func bind_dma_mem;
  amlnn_unbind_dma_mem_func unbind_dma_mem;
  amlnn_free_dma_mem_func free_dma_mem;
} NNSDK2_FUNC_PTR;

/**
 * @brief NNSDK2 runtime state for one loaded ADLA model.
 * @var qcontext         This model's amlnn_init handle. Not process-wide.
 * @var nnsdk2_func_ptr  Resolved NNSDK2 API symbols (copied from the dlopen).
 * @var available        True if NNSDK2 base symbols loaded.
 */
struct AML_NN {
  void* qcontext = nullptr;
  NNSDK2_FUNC_PTR nnsdk2_func_ptr = {};
  bool available = false;
};

/**
 * @brief AML_NN for one ADLA model: same function table, its own qcontext.
 * @note Each successful call holds one reference to the dlopen'd libnnsdk.so.
 *       ReleaseNnsdk() drops that reference and dlclose's the library at zero.
 */
AML_NN CreateAmlNn();

/**
 * @brief Drop one libnnsdk.so reference taken by CreateAmlNn().
 * @note Call after the model's qcontext has been destroyed. The last release
 *       dlclose's the library.
 */
void ReleaseNnsdk();

/**
 * @brief Directory from LiteRT DispatchLibraryDir, used to dlopen libnnsdk.so.
 * @param dir Absolute directory, or NULL / empty to keep the bare soname.
 * @note Must be called before the first CreateAmlNn().
 */
void SetNnsdkLibraryDir(const char* dir);

/**
 * @brief True if NNSDK2 symbols were successfully resolved.
 */
bool IsNnsdk2Available(const AML_NN* aml_nn);

/**
 * @brief True if the optional DMA memory symbols resolved in this table.
 * @note False on older SDKs or when libnnsdk.so is not loaded; callers must
 *       keep the non-DMA output path as fallback.
 * @note Virtual-address DMA requires alloc/bind/unbind/free.
 */
bool DmaSymbolsAvailable(const AML_NN* aml_nn);

/**
 * @brief True if external DMA-BUF bind/unbind symbols resolved.
 * @note External DMA-BUF mode allocates the fd outside NNSDK, so alloc/free
 *       are not required. Requirements expose buffer type 103 only when this
 *       returns true.
 */
bool DmaBufBindSymbolsAvailable(const AML_NN* aml_nn);

/**
 * @brief Query NNSDK2 / driver / delegate versions.
 * @param[out] version Receives AMLNN_QUERY_SDK_VERSION. Context is not
 *                     required; the official sample queries with NULL.
 * @return 0 on success; <0 on failure.
 */
int Nnsdk2QuerySdkVersion(const AML_NN* aml_nn, amlnn_sdk_version* version);

/**
 * @brief Query subgraph count via AMLNN_QUERY_SUBGRAPH_NUM.
 * @param[out] subgraph_num Receives n_subgraph; set to 1 if query unsupported.
 * @return 0 on success (including fallback to 1); <0 on hard failure.
 */
int Nnsdk2QuerySubgraphNum(const AML_NN* aml_nn, void* context,
                           int* subgraph_num);

/**
 * @brief Select active subgraph when multi-subgraph APIs are present.
 * @param subgraph_idx Partition index from the compiled call-info string.
 * @param subgraph_num Queried count from Nnsdk2QuerySubgraphNum().
 * @return 0 on success / not needed; <0 on select failure.
 * @note Matches NNSDK sample: select then query IO / run.
 */
int Nnsdk2SelectSubgraphIfNeeded(const AML_NN* aml_nn, void* context,
                                 int subgraph_idx, int subgraph_num);

}  // namespace aml_nnsdk
#endif  // NNSDK_FUNC_H__
