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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DEDUPLICATE_GPU_QUANTIZE_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DEDUPLICATE_GPU_QUANTIZE_H_

#include "ml_drift/common/gpu_model.h"  // from @ml_drift

namespace litert::ml_drift {

// Deduplicates equivalent `quantize_*` `GpuNode`s that quantize the same source
// activation tensor with compatible shader code, scalar arguments, workgroup
// configuration, optional tags, and output tensor descriptors.
//
// In addition to exact-match deduplication, when one quantize node omits the
// optional `sum` channel (`dst_params` `c == 2`, `calculate_sum = false`) and
// another computes it (`dst_params` `c == 3`, `calculate_sum = true`) with
// identical quantization math, the pair is merged into a single `c == 3` node
// at the earliest topological position (promoting the canonical node in place
// if the `c == 2` node appeared first). Because both write a single 4-channel
// slice (`inv_scale` in `.x`, `offset` in `.y`, optional `sum` in `.z`),
// consumers that only read `.xy` observe bit-identical outputs.
//
// Consumers of duplicate `(quantized, params)` outputs are rewired to the
// earliest matching `quantize_*` node in topological order, and the redundant
// nodes and their dead output tensors are removed from `gpu_model`.
//
// Returns the number of eliminated duplicate `quantize_*` nodes across
// `gpu_model` and its nested subgraphs.
int DeduplicateGpuQuantizeOps(const ::ml_drift::CreateGpuModelInfo& create_info,
                              ::ml_drift::GpuModel* gpu_model);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DEDUPLICATE_GPU_QUANTIZE_H_
