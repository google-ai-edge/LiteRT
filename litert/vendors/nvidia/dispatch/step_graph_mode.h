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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_STEP_GRAPH_MODE_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_STEP_GRAPH_MODE_H_

#include <cstring>

// Which CUDA graph the steps of an invocation context run in. The decision is
// pure host code, so it builds and is tested without CUDA headers.
//
// LITERT_NVIDIA_DISPATCH_CUDA_GRAPH chooses the graph:
//
//   unset or empty  The default. The context captures its own step graph
//                   (as `own` below), unless one of two guards holds, and
//                   then TensorRT-RTX captures the whole graph (as `1`):
//                   - the plan's bytecode carries
//                     kTensorRtBytecodeFlagShareProcessArena (diffusion
//                     plans): a context with its own step graph does not
//                     bind the process's activation arena;
//                   - LITERT_NVIDIA_DISPATCH_SLOTS or
//                     LITERT_NVIDIA_EXECUTOR_SLOTS is set: a context with its
//                     own step graph is no slot of a batched step, and a
//                     decode slot cannot be bound to it.
//   own             TensorRT-RTX's graph strategy stays off and the context
//                   captures its own step graph around enqueueV3 and the
//                   external head. TensorRT-RTX's capture cannot take the
//                   external head. (It does take the plugin layers' launches:
//                   a plugin's kernel launched as a programmatic dependent is
//                   in its graph, which is where the dense GEMV's early
//                   trigger broke the 26B's decode on 2026-11-04.) The
//                   capture runs in thread-local mode: an unsafe CUDA call
//                   during the capture fails it, loudly.
//   own-relaxed     The same in relaxed mode, which lets such calls through.
//   0               No CUDA graph: every step is enqueued directly.
//   own<more>       Any other value that begins with "own" ("own ", "owned",
//                   "own_relaxed"): no CUDA graph either. The dispatch logs a
//                   warning for it.
//   anything else   TensorRT-RTX's whole-graph capture. `1` is the spelling
//                   to use.
//
// A value that is not empty decides by itself, whatever the two guards say:
// `own` gives a flagged plan or a process with slots its own step graph, and
// `1` gives every context TensorRT-RTX's capture.
//
// Two facts take the graph away whatever the variable says: layer profiling
// (it needs a synchronization after every kernel), and an engine that the
// dispatch does not allow a graph for (a streamed-MoE engine of several rows).

namespace litert::nvidia {

// The CUDA graph that the steps of an invocation context run in.
enum class StepGraphMode {
  // Every step is enqueued directly.
  kNone,
  // TensorRT-RTX's capture (CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE).
  kCapture,
  // The dispatch's own step graph, captured in thread-local mode.
  kOwn,
  // The dispatch's own step graph, captured in relaxed mode.
  kOwnRelaxed,
};

// Whether a context captures its own step graph when
// LITERT_NVIDIA_DISPATCH_CUDA_GRAPH is unset or empty and no guard holds.
// This constant and StepGraphFacts::own_by_default are the one place to
// change in order to give a platform TensorRT-RTX's capture back.
inline constexpr bool kOwnStepGraphByDefault = true;

// What decides a context's graph beside LITERT_NVIDIA_DISPATCH_CUDA_GRAPH.
struct StepGraphFacts {
  // The default without a guard. A field, so that a test covers both values.
  bool own_by_default = kOwnStepGraphByDefault;
  // False for an engine that must run without a CUDA graph.
  bool graph_allowed = true;
  // Layer profiling is on (LITERT_NVIDIA_DISPATCH_LAYER_PROFILE).
  bool layer_profiling = false;
  // Guard: the bytecode carries kTensorRtBytecodeFlagShareProcessArena.
  bool shares_process_arena = false;
  // Guard: LITERT_NVIDIA_DISPATCH_SLOTS or LITERT_NVIDIA_EXECUTOR_SLOTS is
  // set (SlotsVariableSet).
  bool slots_variable_set = false;
};

// Whether a slots variable is set, from getenv's `value` (null when unset).
// Every value but the empty one sets it. "0" does too, although it turns the
// slots off: a run with slots and one without then use the same graph.
inline bool SlotsVariableSet(const char* value) {
  return value != nullptr && value[0] != '\0';
}

// Whether `value` begins with "own" and is neither "own" nor "own-relaxed".
// Such a value turns every CUDA graph off (see above).
inline bool IsUnknownOwnStepGraphValue(const char* value) {
  return value != nullptr && std::strncmp(value, "own", 3) == 0 &&
         std::strcmp(value, "own") != 0 &&
         std::strcmp(value, "own-relaxed") != 0;
}

// The graph of a context. `value` is getenv's
// LITERT_NVIDIA_DISPATCH_CUDA_GRAPH, null when unset.
inline StepGraphMode ResolveStepGraphMode(const char* value,
                                          const StepGraphFacts& facts) {
  if (!facts.graph_allowed || facts.layer_profiling) {
    return StepGraphMode::kNone;
  }
  if (value != nullptr && value[0] != '\0') {
    // A set value decides. This branch reads none of own_by_default,
    // shares_process_arena and slots_variable_set.
    if (std::strcmp(value, "own") == 0) {
      return StepGraphMode::kOwn;
    }
    if (std::strcmp(value, "own-relaxed") == 0) {
      return StepGraphMode::kOwnRelaxed;
    }
    if (std::strcmp(value, "0") == 0 || std::strncmp(value, "own", 3) == 0) {
      return StepGraphMode::kNone;
    }
    return StepGraphMode::kCapture;
  }
  if (facts.own_by_default && !facts.shares_process_arena &&
      !facts.slots_variable_set) {
    return StepGraphMode::kOwn;
  }
  return StepGraphMode::kCapture;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_STEP_GRAPH_MODE_H_
