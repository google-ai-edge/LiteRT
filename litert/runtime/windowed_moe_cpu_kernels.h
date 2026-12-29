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

#ifndef ODML_LITERT_LITERT_RUNTIME_WINDOWED_MOE_CPU_KERNELS_H_
#define ODML_LITERT_LITERT_RUNTIME_WINDOWED_MOE_CPU_KERNELS_H_

#include "litert/c/litert_common.h"

namespace litert::internal {

// The identifier of the opaque options node that keeps the kernels of
// AddWindowedMoeCpuKernels() alive.
inline constexpr char kWindowedMoeCpuKernelsOptionsId[] =
    "litert.windowed_moe_cpu_kernels";

// Registers CPU kernels for the two ops of a sliding-window mixture of experts
// (weight_loader/streaming/windowed_op_schema.h) on `options`:
//
//   odml.windowed_router_select   WindowedRouterSelect()   (windowed_router.h)
//   odml.windowed_moe             WindowedMoeReference()
//                                 (windowed_moe_reference.h)
//
// The kernels are the references themselves, run on the operands of the op:
// they define what the ops compute through the CompiledModel API, and they run
// an op that no accelerator took. They are not fast.
//
// The expert bank is read where the model has it in memory: a bank in an
// external buffer is the mapping of its file (the OS pages records in), a
// bank inside the model is the bytes of the model. A constant that is not at a
// 64-byte aligned address is copied by the custom op dispatcher on every run,
// so a bank that is large should be aligned in its file (a bank whose records
// can be read with direct I/O is).
//
// The window is state that enters and leaves the model, so the kernels keep
// none: conversations may be interleaved and a window may be restored at will.
//
// Limits of the custom op interface, which names neither the node that a
// kernel call is for nor a failure of it:
//
// * A run finds the attributes of its node by the shapes of its operands: E
//   and K for the router; E, K, L and the record stride for the experts. Nodes
//   whose operands have the same shapes must have the same attributes
//   (`lookahead_distance` aside), in every model created with `options`. That
//   holds for the groups of one bank.
// * A run that fails (attributes that do not parse, nodes that cannot be told
//   apart, operands of the wrong type or shape) logs an error and fills its
//   floating point outputs with NaN, so that the failure is not mistaken for a
//   result; the router then leaves the window as it was.
//
// The kernels live as long as `options` or a model created with them,
// whichever is destroyed last. A second call for the same `options` does
// nothing.
LiteRtStatus AddWindowedMoeCpuKernels(LiteRtOptions options);

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_RUNTIME_WINDOWED_MOE_CPU_KERNELS_H_
