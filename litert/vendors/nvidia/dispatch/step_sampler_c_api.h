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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_STEP_SAMPLER_C_API_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_STEP_SAMPLER_C_API_H_

#include <stdint.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtimes built from another LiteRT version look these functions up by name
// in the dispatch library and skip the ones they do not find. So a change that
// breaks a function's arguments or a struct's layout gives the function a new
// name.

// The session's sampler tells the decode step that feeds itself (bytecode.h,
// TensorRtStepFeed) how the host samples, so that a step run ahead samples
// its logits on the device the way the host will: the k largest logits in
// the host's order (logit descending, index ascending), the host's softmax
// with the temperature, its top-p prefix and its draw. k of 1 (or no call)
// leaves the steps ahead on the argmax. Process-wide, for the one session a
// process decodes with.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchNvidiaStepSamplerSet(int32_t k, float p, float temperature);

// The uniform values in [0, 1) the host's generator will produce for its
// next samples, in order: the first for the logits of the step the host
// invokes next, and so on. The host pushes them after each sample it takes,
// from a copy of its generator; up to 8 are kept. A step ahead whose draw is
// not among them samples the argmax.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaStepSamplerPushUniforms(
    const double* uniforms, int32_t count);

// The decode invocations the host will still make after the one it makes
// next (a bounded response: its output limit less the tokens decoded so
// far, less one), told before each invocation: the steps ahead stop at that
// count, so a response's end leaves none in flight for the next prefill to
// wait on. The invocation that follows takes the budget: one told nothing
// is not bounded (UINT32_MAX is no bound). Process-wide, for the one session
// a process decodes with at a time: two decoding at once share it, and a step
// feed may then stop early or run past a response's end (its steps ahead are
// still checked against the host's inputs).
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchNvidiaStepFeedSetBudget(uint32_t remaining);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_STEP_SAMPLER_C_API_H_
