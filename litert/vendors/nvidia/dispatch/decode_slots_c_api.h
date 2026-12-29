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
//
// The decode steps of several sequences of one model, launched by the runtime
// as one batched step: each sequence is a slot with tensor buffers of its own
// (its caches, its inputs, its logits), and a step names the slots that take
// part in it. The runtime decides which slots step together; the dispatch
// waits for nobody.

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DECODE_SLOTS_C_API_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DECODE_SLOTS_C_API_H_

#include <stdint.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtimes built from another LiteRT version look these functions up by name
// in the dispatch library and fall back when they do not find them. A change
// that breaks a function's arguments gives the function a new name.

// The slots of one decode engine (the dispatch invocation context of a decode
// step). Slots are numbered 0 to 7. Every function may be called from any
// thread; calls on one handle run one after the other.
typedef struct LiteRtDispatchNvidiaDecodeSlotsT*
    LiteRtDispatchNvidiaDecodeSlots;

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsCreate(
    LiteRtDispatchNvidiaDecodeSlots* slots);

// Waits for the handle's step in flight, if any. The decode engine and the
// slots' tensor buffers are not the handle's; the engine goes on without
// slots.
LITERT_CAPI_EXPORT void LiteRtDispatchNvidiaDecodeSlotsDestroy(
    LiteRtDispatchNvidiaDecodeSlots slots);

// Arms the calling thread: its next invocation of a decode step binds that
// invocation's tensor buffers as slot `slot` (0..7) and runs nothing.
//
// The invocation is a run of the model's decode signature with the slot's
// buffers, made by the runtime as any other (the runtime attaches and
// validates the buffers as always). The armed thread's invocations of other
// engines run as always; they are no part of a slot's step, so a decode
// signature that is more than its one decode step cannot be stepped here.
// The run is not to overlap another run of the same compiled model; steps of
// the handle's other slots may overlap it.
//
// Nothing is bound, and the invocation fails, when
//  - a buffer is not a CUDA tensor buffer of this library
//    (kLiteRtStatusErrorUnsupported),
//  - a cache the engine updates in place has an output buffer that is not its
//    input's, or another output shares memory with an input (a state the step
//    rewrites in place) or with another output
//    (kLiteRtStatusErrorUnsupported),
//  - an output's memory, or an input another slot writes, is shared with
//    another slot (kLiteRtStatusErrorUnsupported),
//  - the engine has an external head, captures its own CUDA graph, or is
//    swapped in and out (LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES)
//    (kLiteRtStatusErrorUnsupported),
//  - the handle's slots are another decode engine's, the handle's decode
//    engine is gone (its slots went with it), or the engine's slots are
//    another handle's (kLiteRtStatusErrorFailedPrecondition).
// A slot that was bound before keeps its buffers then.
//
// The first slot bound stops the engine's step feed (the steps it ran ahead
// of the host are dropped): from then on the engine runs what
// LiteRtDispatchNvidiaDecodeSlotsStep, or a run of the decode signature that
// is not armed, asks for. Binding a bound slot again replaces its buffers
// (after an operation that replaced a buffer of the slot).
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsBindNext(
    LiteRtDispatchNvidiaDecodeSlots slots, int32_t slot);

// Disarms the calling thread if it is still armed for `slot`. kLiteRtStatusOk
// if the invocation armed by the last
// LiteRtDispatchNvidiaDecodeSlotsBindNext of `slot` bound the slot; else why it
// did not: the invocation's status above, or
// kLiteRtStatusErrorFailedPrecondition when the armed thread invoked no decode
// step.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsBound(
    LiteRtDispatchNvidiaDecodeSlots slots, int32_t slot);

// Loads now the batched engines of 2..max_active slots (1 <= max_active <= 8),
// so that no step waits for one. They are the artifacts the compiler built
// beside the decode engine's with LITERT_NVIDIA_DISPATCH_SLOTS at max_active or
// more ("<decode artifact>.slots<n>"). kLiteRtStatusErrorNotFound when one is
// missing or that variable is below max_active in this process (the log names
// which); kLiteRtStatusErrorFailedPrecondition before the first slot is bound.
// Nothing to load for max_active 1: a step of one slot runs the decode engine.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsPrepare(
    LiteRtDispatchNvidiaDecodeSlots slots, int32_t max_active);

// One decode step of each of `count` distinct bound slots (`slot_ids`
// ascending), as one launch; complete on return.
//
// What the host wrote to a slot's inputs through their locks since the device
// last had them is uploaded first; afterwards the device copy of every output
// of the slots is the authoritative one (a lock reads it, a sampler of this
// library selects from it). A slot computes what the decode engine computes
// for the slot's buffers in an invocation of its own: bit for bit as long as
// TensorRT-RTX picks the same kernels for the batched engine of `count` slots
// as for the decode engine.
//
// The buffers of the slots of a step, and the samplers reading them, are not
// to be used during the call. Other slots' buffers may be, and other engines
// of the model may run (another slot's prefill).
//
// kLiteRtStatusErrorInvalidArgument for a list that is not 1 to 8 ascending
// slot numbers; kLiteRtStatusErrorFailedPrecondition for a slot that is not
// bound, a count above 1 that LiteRtDispatchNvidiaDecodeSlotsPrepare did not
// load, or a decode engine that is gone. A launch that fails is the error of
// every slot in it: no slot's step is run on its own instead, and nothing of
// the failed launch is left in flight. (An engine whose CUDA graph
// TensorRT-RTX fails to capture runs the launch, and those after it, without
// graphs, unless LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=strict; that is
// logged and no error.)
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsStep(
    LiteRtDispatchNvidiaDecodeSlots slots, const int32_t* slot_ids,
    int32_t count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DECODE_SLOTS_C_API_H_
