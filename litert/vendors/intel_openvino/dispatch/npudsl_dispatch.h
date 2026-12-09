// Copyright 2026 Intel Corporation.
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

#ifndef ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_DISPATCH_NPUDSL_DISPATCH_H_
#define ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_DISPATCH_NPUDSL_DISPATCH_H_

// NPU DSL bytecode in the Intel dispatch library.
//
// A DISPATCH_OP whose bytecode starts with NPUDSL_BUNDLE_MAGIC ("NPUDSL\0\0")
// carries NPU DSL model packages (model.json, kernel ELFs, weights; see
// npudsl/npudsl_host.h). Such an op is not given to OpenVINO: it runs on the
// NPU DSL library (npudsl.dll / libnpudsl.so), loaded at run time, so this
// dispatch library needs neither the DSL's sources nor its build. The library
// is looked for in NPUDSL_LIBRARY, then next to this dispatch library, then on
// the system's search path.
//
// The ops are those of an LLM's prefill and decode signatures (written by the
// DSL's packer), with the inputs token_ids [1, n] and positions [1, n] (int32)
// first, then placeholder KV cache tensors the runtime only allocates, and the
// output logits [1, 1, vocab] (float32). The op's name says which: "prefill"
// fills the model state with the valid tokens (positions ascending from the
// first; LiteRT-LM pads with position 0), "decode" evaluates one token and
// writes its logits. All ops of one bytecode share one session (one copy of
// the weights and the state): a batch that starts before the session's
// position rewinds it.
//
// Every entry point of dispatch_api.cc asks Owns() first and hands an NPU DSL
// invocation context here; nothing here includes OpenVINO.

#include <cstdint>

#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/c/litert_dispatch.h"

namespace litert::openvino::npudsl {

// The bytecode is NPU DSL packages.
bool IsNpuDslBytecode(const LiteRtMemBuffer* bytecode);

// `device` identifies the dispatch device context the invocation belongs to.
LiteRtStatus InvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context, const void* device,
    const LiteRtMemBuffer* bytecode, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context);

// An invocation context made by InvocationContextCreate.
bool Owns(LiteRtDispatchInvocationContext invocation_context);

LiteRtStatus InvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context);
LiteRtStatus GetRequirements(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* requirements);
LiteRtStatus AttachInput(LiteRtDispatchInvocationContext invocation_context,
                         int index, LiteRtTensorBufferHandle handle);
LiteRtStatus AttachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int index, LiteRtTensorBufferHandle handle);
LiteRtStatus DetachInput(LiteRtDispatchInvocationContext invocation_context,
                         int index, LiteRtTensorBufferHandle handle);
LiteRtStatus DetachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int index, LiteRtTensorBufferHandle handle);
LiteRtStatus Invoke(LiteRtDispatchInvocationContext invocation_context);

// The tensor buffers of a device context, so that an NPU DSL invocation reads
// and writes the host memory behind a handle.
void OnTensorBufferRegistered(const void* device, LiteRtTensorBuffer buffer,
                              LiteRtTensorBufferHandle handle);
void OnTensorBufferUnregistered(const void* device,
                                LiteRtTensorBufferHandle handle);
void OnDeviceContextDestroyed(const void* device);

}  // namespace litert::openvino::npudsl

#endif  // ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_DISPATCH_NPUDSL_DISPATCH_H_
