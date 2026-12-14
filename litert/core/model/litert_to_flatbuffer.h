
// Copyright 2024 Google LLC.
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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_LITERT_TO_FLATBUFFER_H_
#define ODML_LITERT_LITERT_CORE_MODEL_LITERT_TO_FLATBUFFER_H_

#include <cstdint>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"
#include "litert/core/util/flatbuffer_tools.h"

namespace litert::internal {

Expected<TflTensorType> MapTensorType(const TensorType& litert_tensor_type);

// `block_shape` is the N-D block shape of block-wise quantization the tensor
// holds (`LiteRtTensorT::BlockShape`). It is written along with the block size
// unless the block size no longer agrees with it.
Expected<TflQuantizationPtr> MapQuantization(
    const Quantization& litert_quantization,
    const absl::flat_hash_map<LiteRtTensor, int32_t>& tensor_map,
    absl::Span<const int32_t> block_shape = {});

inline Expected<TflQuantizationPtr> MapQuantization(
    const Quantization& litert_quantization) {
  return MapQuantization(litert_quantization, {});
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_LITERT_TO_FLATBUFFER_H_
