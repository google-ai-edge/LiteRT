// Copyright 2025 Google LLC.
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

#ifndef ODML_LITERT_LITERT_C_LITERT_CUSTOM_OP_KERNEL_H_
#define ODML_LITERT_LITERT_C_LITERT_CUSTOM_OP_KERNEL_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
// copybara:uncomment(internal) #include "litert/c/litert_model_types.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct {
  // NOLINTBEGIN(*-readability-class-member-naming)
  LiteRtStatus (*Init)(void* user_data, const void* init_data,
                       size_t init_data_size);
  // Called when the input size has changed.
  LiteRtStatus (*GetOutputLayouts)(void* user_data, size_t num_inputs,
                                   const LiteRtLayout* input_layouts,
                                   size_t num_outputs,
                                   LiteRtLayout* output_layouts);
  LiteRtStatus (*Run)(void* user_data, size_t num_inputs,
                      const LiteRtTensorBuffer* inputs, size_t num_outputs,
                      LiteRtTensorBuffer* outputs);
  LiteRtStatus (*Destroy)(void* user_data);
  // NOLINTEND(*-readability-class-member-naming)
} LiteRtCustomOpKernel;

// copybara:uncomment_begin(internal)
// /// GPU objects that LiteRT shares with a version 2 custom op kernel for one
// /// call of `LiteRtCustomOpKernelV2::RunWithContext`.
// typedef enum {
//   /// Metal: the `id<MTLCommandBuffer>` that the GPU users of the compiled
//   /// model encode into during this run.
//   kLiteRtCustomOpGpuObjectMetalCommandBuffer = 1,
//   /// Metal: an open `id<MTLComputeCommandEncoder>` of that command buffer.
//   kLiteRtCustomOpGpuObjectMetalComputeCommandEncoder = 2,
// } LiteRtCustomOpGpuObject;
// 
// /// What LiteRT passes to `LiteRtCustomOpKernelV2::RunWithContext`. It is only
// /// valid during that call.
// ///
// /// @note This concrete type is part of the public API and is ABI stable.
// typedef struct LiteRtCustomOpRunContext {
//   // NOLINTBEGIN(*-readability-class-member-naming)
// 
//   // `sizeof(LiteRtCustomOpRunContext)` as seen by the runtime that fills the
//   // struct. Members that lie beyond `struct_size` must not be read.
//   size_t struct_size;
// 
//   // Opaque. Passed back to the callbacks below.
//   void* runtime_data;
// 
//   // Returns `kLiteRtStatusOk` and a borrowed, non-NULL `*handle`, or
//   // `kLiteRtStatusErrorNotFound` when this run shares no such object (other
//   // GPU backend, feature turned off, node that runs outside a run of a
//   // compiled model).
//   LiteRtStatus (*GetGpuObject)(void* runtime_data,
//                                LiteRtCustomOpGpuObject object, void** handle);
// 
//   // NOLINTEND(*-readability-class-member-naming)
// } LiteRtCustomOpRunContext;
// 
// /// Custom op kernel, version 2. Compared to `LiteRtCustomOpKernel` it adds:
// ///
// /// - access to the `LiteRtEnvironment` of the compiled model, e.g. to read the
// ///   GPU device and command queue that are shared with the accelerators;
// /// - an optional instance per node of the model, so that several nodes with the
// ///   same custom op can keep their own state;
// /// - the negotiation of the `LiteRtTensorBuffer` type of each input and output,
// ///   so that a kernel can exchange GPU buffers with its neighbors without a
// ///   round trip through host memory.
// ///
// /// Version 2 kernels are registered with `LiteRtAddCustomOpKernelV2Option`.
// /// A kernel runs the nodes of the model that have
// ///
// /// - the custom op (`kTfLiteBuiltinCustom`) of its name, or
// /// - a composite op (`kTfLiteBuiltinStablehloComposite`) whose composite name
// ///   is its name. `Init` then receives the attributes of the composite, a
// ///   FlexBuffers map, as `init_data`. The inputs and outputs are those of the
// ///   composite node. The decomposition of the composite is not run: its
// ///   subgraph is neither prepared nor given to an accelerator, unless
// ///   something else in the model calls it.
// ///
// /// @note This concrete type is part of the public API and is ABI stable.
// typedef struct LiteRtCustomOpKernelV2 {
//   // NOLINTBEGIN(*-readability-class-member-naming)
// 
//   // `sizeof(LiteRtCustomOpKernelV2)` as seen by the code that fills the struct.
//   // Callbacks that lie beyond `struct_size` are treated as NULL.
//   size_t struct_size;
// 
//   // Required. Called once per node of the model that has this custom op.
//   //
//   // `env` is the environment of the compiled model; it outlives the node.
//   // `init_data` holds the custom options of the node and is only valid during
//   // the call.
//   //
//   // `*instance_data` is NULL on entry. The kernel may set it to an object that
//   // belongs to this node. Every later callback of the node receives
//   // `*instance_data`, or `user_data` if it was left NULL.
//   //
//   // When a status other than `kLiteRtStatusOk` is returned, the compiled model
//   // is not created and `Destroy` is not called for the node.
//   LiteRtStatus (*Init)(void* user_data, LiteRtEnvironment env,
//                        const void* init_data, size_t init_data_size,
//                        void** instance_data);
// 
//   // Required. Called when the layouts of the inputs are known or have changed.
//   LiteRtStatus (*GetOutputLayouts)(void* instance_data, size_t num_inputs,
//                                    const LiteRtLayout* input_layouts,
//                                    size_t num_outputs,
//                                    LiteRtLayout* output_layouts);
// 
//   // Optional. A NULL callback means host memory for every input.
//   //
//   // Called after `GetOutputLayouts`, with the type of the tensor of input
//   // `input_index`. `*requirements` is NULL on entry; leaving it NULL also means
//   // host memory. Otherwise the ownership of `*requirements` passes to LiteRT.
//   //
//   // An input whose first supported buffer type is not host memory gets a
//   // tensor buffer of a type that satisfies both these requirements and those
//   // of the other users of the tensor. Whether an input uses host memory or not
//   // must not change over the lifetime of the node.
//   LiteRtStatus (*GetInputBufferRequirements)(
//       void* instance_data, size_t input_index,
//       const LiteRtRankedTensorType* tensor_type,
//       LiteRtTensorBufferRequirements* requirements);
// 
//   // Optional. Like `GetInputBufferRequirements`, for the outputs.
//   LiteRtStatus (*GetOutputBufferRequirements)(
//       void* instance_data, size_t output_index,
//       const LiteRtRankedTensorType* tensor_type,
//       LiteRtTensorBufferRequirements* requirements);
// 
//   // Required. The tensor buffers are borrowed for the duration of the call. The
//   // buffer of an omitted optional tensor is NULL.
//   //
//   // A kernel that runs on a GPU should only enqueue its work on the command
//   // queue of the environment and return without waiting for its completion:
//   // LiteRT waits for the queue wherever the CPU reads the results.
//   LiteRtStatus (*Run)(void* instance_data, size_t num_inputs,
//                       const LiteRtTensorBuffer* inputs, size_t num_outputs,
//                       LiteRtTensorBuffer* outputs);
// 
//   // Optional. Called once for every node whose `Init` succeeded.
//   LiteRtStatus (*Destroy)(void* instance_data);
// 
//   // Optional. When it is set, LiteRT calls it instead of `Run`, which stays
//   // required for the runtimes that do not know this callback.
//   //
//   // It is `Run` for a kernel that encodes its GPU work into the objects that
//   // LiteRT shares through `context`, so that the nodes of a run do not each
//   // create and commit a command buffer of their own. A kernel that sets this
//   // callback promises:
//   //
//   // 1. If `context->GetGpuObject` returns an object, all the GPU work of the
//   //    call is encoded through the returned object(s). The kernel does not
//   //    commit, enqueue or wait for a command buffer, does not create one on
//   //    the command queue and does not run another model. If it returns
//   //    `kLiteRtStatusErrorNotFound`, the kernel creates and commits its own
//   //    command buffer, as `Run` does.
//   // 2. Shared compute command encoder: the kernel sets all the state its
//   //    dispatches use (pipeline, buffers and offsets, bytes, threadgroup
//   //    memory) and never ends the encoder. The dispatches run in the order
//   //    they are encoded. The handle is valid until the kernel asks for the
//   //    command buffer, locks a tensor buffer, or returns; it is asked for
//   //    again after the first two.
//   // 3. Shared command buffer: the kernel ends every encoder it creates on it
//   //    before it returns, also when it fails, and does not keep the handle.
//   // 4. What a dispatch reads besides the tensor buffers is passed by value
//   //    (e.g. `setBytes`) or lives in buffers that are not rewritten before
//   //    the GPU has run: LiteRT may commit the commands after the call.
//   // 5. The results do not depend on whether the objects are shared.
//   //
//   // In return LiteRT runs the work of the nodes of a run in their order,
//   // whoever commits it, and waits for the GPU wherever the CPU reads a result
//   // (`LiteRtLockTensorBuffer` included). The commands of a failed run that
//   // were not committed yet are dropped.
//   LiteRtStatus (*RunWithContext)(void* instance_data,
//                                  const LiteRtCustomOpRunContext* context,
//                                  size_t num_inputs,
//                                  const LiteRtTensorBuffer* inputs,
//                                  size_t num_outputs,
//                                  LiteRtTensorBuffer* outputs);
// 
//   // Optional. Lets a kernel do the work that only depends on its constant
//   // inputs (e.g. upload or wrap its weights) before the first run, rather than
//   // in it.
//   //
//   // Called whenever the node is prepared, after the buffer requirements were
//   // negotiated and before its first `Run`: when the compiled model is created,
//   // and again when the node is prepared anew (e.g. after a resize). It must be
//   // idempotent.
//   //
//   // `inputs` has one entry per input of the node: the tensor buffer of a
//   // constant input that the kernel reads as host memory (the memory of the
//   // model, as in `Run`), NULL for every other input. The buffers are borrowed
//   // for the call; the constant memory stays valid and unchanged for the
//   // lifetime of the compiled model.
//   //
//   // A kernel must still work when it is never called (a runtime that does not
//   // know this callback): it then does the same work in its first `Run`.
//   LiteRtStatus (*PrepareConstants)(void* instance_data, size_t num_inputs,
//                                    const LiteRtTensorBuffer* inputs);
// 
//   // NOLINTEND(*-readability-class-member-naming)
// } LiteRtCustomOpKernelV2;
// 
// #if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && \
//     __SIZEOF_POINTER__ == 8
// static_assert(sizeof(LiteRtCustomOpRunContext) == 24,
//               "LiteRtCustomOpRunContext size mismatch");
// static_assert(offsetof(LiteRtCustomOpRunContext, struct_size) == 0,
//               "LiteRtCustomOpRunContext struct_size offset mismatch");
// static_assert(offsetof(LiteRtCustomOpRunContext, runtime_data) == 8,
//               "LiteRtCustomOpRunContext runtime_data offset mismatch");
// static_assert(offsetof(LiteRtCustomOpRunContext, GetGpuObject) == 16,
//               "LiteRtCustomOpRunContext GetGpuObject offset mismatch");
// static_assert(sizeof(LiteRtCustomOpKernelV2) == 72,
//               "LiteRtCustomOpKernelV2 size mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, struct_size) == 0,
//               "LiteRtCustomOpKernelV2 struct_size offset mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, Init) == 8,
//               "LiteRtCustomOpKernelV2 Init offset mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, GetOutputLayouts) == 16,
//               "LiteRtCustomOpKernelV2 GetOutputLayouts offset mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, GetInputBufferRequirements) ==
//                   24,
//               "LiteRtCustomOpKernelV2 GetInputBufferRequirements offset "
//               "mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, GetOutputBufferRequirements) ==
//                   32,
//               "LiteRtCustomOpKernelV2 GetOutputBufferRequirements offset "
//               "mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, Run) == 40,
//               "LiteRtCustomOpKernelV2 Run offset mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, Destroy) == 48,
//               "LiteRtCustomOpKernelV2 Destroy offset mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, RunWithContext) == 56,
//               "LiteRtCustomOpKernelV2 RunWithContext offset mismatch");
// static_assert(offsetof(LiteRtCustomOpKernelV2, PrepareConstants) == 64,
//               "LiteRtCustomOpKernelV2 PrepareConstants offset mismatch");
// #endif  // __cplusplus
// copybara:uncomment_end

#ifdef __cplusplus
}
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_C_LITERT_CUSTOM_OP_KERNEL_H_
