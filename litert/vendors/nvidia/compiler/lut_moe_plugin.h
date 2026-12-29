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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_H_

#include <cstdint>
#include <memory>
#include <string>

#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "NvInferRuntime.h"  // from @local_tensorrt_rtx
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia {

// The routed experts of a mixture-of-experts layer over LUT-coded weights,
// experts without a gate (trtllm/lut_moe.h), as a TensorRT plugin:
//   inputs  x [rows, model_dim] FP32 or BF16 (activation_type),
//           top_indices INT32 [rows, top_k], top_weights FP32 [rows, top_k],
//           the arena: INT8 bytes, or with `holder_granule` an INT64 holder
//           of a weight store segment holding it at `weight_offset`,
//           tensor_scales FP32 [2, experts]: every expert's up projection
//           scale, then its down projection scale
//   output  [rows, model_dim] FP32 or BF16 (output_type)
// The arena holds expert e's pieces at e * expert_stride plus their offsets
// (the up codes, up scale codes, down codes and down scale codes).
struct LutMoeLayout {
  int64_t expert_stride = 0;
  int64_t up_codes = 0;
  int64_t up_scales = 0;
  int64_t down_codes = 0;
  int64_t down_scales = 0;
};

// Shared by one prefetch/stream pair in a serialized execution context.
// A replay runs captured work only; the host tracks forks at capture time.
struct LutMoeCacheFork {
  cudaStream_t fill_stream = nullptr;
  cudaEvent_t plan_ready = nullptr;
  cudaEvent_t fills_done = nullptr;
  bool issued = false;
  bool capturing = false;
  uint64_t capture_id = 0;
};

// Session-owned, stable host storage. Both plugins for a layer share these
// resources. Dispatch finishes sizing the cache before the first enqueue.
struct LutMoeCacheBinding {
  moe_cache::View cache{};
  int32_t layer = 0;
  LutMoeLayout layout;
  const float* up_tensor_scale = nullptr;
  const float* down_tensor_scale = nullptr;
  LutMoeCacheFork* fork = nullptr;  // Null: fill inline on the layer stream.
  bool two_pass = true;
  // False: the device copies no record itself. A plan keeps no fill for the
  // fill kernel (every miss rings the host), so prefetch launches none and
  // the stream has nothing to join. The plugin says so to each plan; it does
  // not rely on the pool's inline limit being zero.
  bool inline_fills = true;
  // CTAs across which FillKernel stripes each inline fill.
  int32_t fill_ctas = moe_cache::kDefaultFillCtas;
  // Set only if a capture is guaranteed to include both plugins of a pair.
  bool whole_graph_capture = false;
};

class LutMoeCacheBinder {
 public:
  virtual ~LutMoeCacheBinder() = default;
  // Returns an owner keeping *binding alive, or null on failure.
  virtual std::shared_ptr<void> Bind(const LutMoeCacheSpec& spec,
                                     const LutMoeCacheBinding** binding,
                                     std::string* error) noexcept = 0;
};

// The runtime-local creators outlive the runtime and borrow its binder.
std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewLutMoePrefetchCreator(
    LutMoeCacheBinder* binder);
std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewLutMoeStreamCreator(
    LutMoeCacheBinder* binder);

nvinfer1::IPluginV3* CreateLutMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t code_bits, int32_t block, int32_t activation_fn,
    int32_t activation_type, int32_t output_type, const LutMoeLayout& layout,
    const LiteRtNvidiaLutTables& tables, int64_t weight_offset = 0,
    int64_t holder_granule = 0, float activation_limit = 0.0f) noexcept;

// Build-time plugins are unbound and write zeros. Runtime instances bind at
// attachToContext and reject enqueue without an initialized cache.
// A token is INT32 [1], the plan is INT32 [2, experts].
// Prefetch: (top_indices, token) -> (plan, token).
// Stream: (x, top_indices, top_weights, plan) -> (y, token). Feed this token
// to the next prefetch so all layers of a cache run in one order.
nvinfer1::IPluginV3* CreateLutMoePrefetchPlugin(
    const LutMoeCacheSpec& spec) noexcept;
nvinfer1::IPluginV3* CreateLutMoeStreamPlugin(
    const LutMoeCacheSpec& spec) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureLutMoePluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_H_
