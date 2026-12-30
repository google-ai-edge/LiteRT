/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_BMM_DELEGATE_KERNEL_H_
#define TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_BMM_DELEGATE_KERNEL_H_

#include <cstdint>
#include <memory>
#include <mutex>  // NOLINT: We don't have `absl::Mutex`.
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "pthreadpool.h"  // from @pthreadpool
#include "tflite/core/c/common.h"
#include "tflite/delegates/xnnpack/runtime_delegate_kernel_util.h"

namespace tflite {
class Profiler;

namespace xnnpack {

// Singleton delegate kernel for standalone `odml.runtime_bmm` ops (StableHLO
// composite or custom op) with a runtime active-sequence-length `param` input.
// Wraps a private `xnn_runtime_t` sharing the delegate's workspace and
// threadpool so per-invocation reshaping along the active sequence range stays
// local to the BMM without forcing full-model memory re-planning.
class RuntimeBmmDelegateKernel {
 public:
  // Reusable scratch buffers shared across all runtime BMM kernels belonging
  // to the same Delegate (guarded by `Options::workspace_mutex`).
  struct Scratch {
    std::vector<float> a_f32_scratch;
    std::vector<int8_t> b_i8_scratch;
    std::vector<float> b_f32_scratch;
  };

  struct Options {
    xnn_workspace_t workspace = nullptr;
    pthreadpool_t threadpool = nullptr;
    uint32_t runtime_flags = 0;
    bool consistent_arithmetic = false;
    bool support_signed_8bit_quantization = false;
    bool enable_subgraph_reshaping = true;
    bool disable_dynamically_quantized_ops = false;
    std::shared_ptr<std::mutex>  // NOLINT: We don't have `absl::Mutex`.
        workspace_mutex;
    std::shared_ptr<Scratch> scratch;
    TfLiteStatus (*add_events_to_profiler)(Profiler*, xnn_runtime_t) = nullptr;
  };

  RuntimeBmmDelegateKernel() = delete;

  // Returns true if `node` is an `odml.runtime_bmm` op (StableHLO composite or
  // custom op).
  static bool IsRuntimeBmmNode(const TfLiteRegistration* registration,
                               const TfLiteNode* node);

  // Checks the attributes, tensor types, and shapes of an `odml.runtime_bmm`
  // node.
  static TfLiteStatus IsSupported(TfLiteContext* context,
                                  const TfLiteNode* node,
                                  const TfLiteRegistration* registration,
                                  int node_index,
                                  bool support_signed_8bit_quantization,
                                  bool enable_subgraph_reshaping);

  // Returns nullptr unless `params` describes a singleton supported
  // `odml.runtime_bmm` node.
  static std::unique_ptr<RuntimeDelegateKernel> Create(
      TfLiteContext* context, const TfLiteDelegateParams* params,
      Options options);
};

}  // namespace xnnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_BMM_DELEGATE_KERNEL_H_
