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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_LINEAR_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_LINEAR_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"  // from @local_tensorrt_rtx
#include "litert/vendors/nvidia/trtllm/lut_linear.h"

namespace litert::nvidia {

// A fully connected layer over LUT-coded weights (TFLite blockwise
// quantization V3: NVFP4, FP8; trtllm/lut_linear.h):
//   inputs  activation [..., columns] FP32 or BF16 (activation_type),
//           weights: the packed codes followed by the packed scale codes
//           (INT8 [bytes]), or with `holder_granule` an INT64 holder of a
//           weight store segment that holds them at `weight_offset`
//           (subbyte_gemv_plugin.h explains holders)
//   output  [..., rows] FP32 or BF16 (output_type)
// with `activation_fn` (LiteRtNvidiaLutActivation) applied to the result.
// A positive limit clamps squared ReLU. Nonzero `code_format` selects
// standard tables by LutCodeFormat and LutScaleFormat instead of `tables`.
nvinfer1::IPluginV3* CreateLutLinearPlugin(
    int32_t rows, int32_t columns, int32_t code_bits, int32_t block,
    float tensor_scale, const LiteRtNvidiaLutTables& tables,
    int32_t activation_fn, int32_t activation_type, int32_t output_type,
    int64_t weight_offset = 0, int64_t holder_granule = 0,
    float activation_limit = 0.0f, int32_t code_format = 0,
    int32_t scale_format = 0) noexcept;

// The bytes of the packed weights: codes [rows, columns * code_bits / 8]
// then scale codes [rows, columns / block] (none without blocks).
int64_t LutLinearWeightBytes(int32_t rows, int32_t columns, int32_t code_bits,
                             int32_t block) noexcept;

// EMBEDDING_LOOKUP of an FP32 or symmetric per-row INT8 table [rows, columns]
// (kept once in the weight store rather than as a constant of every plan):
//   inputs  ids INT32 [...], the table: FP32 [rows, columns] (or INT8 when
//           `int8_table`), or with `holder_granule` an INT64 holder of a
//           weight store segment that holds it at `weight_offset`; and when
//           `int8_table`, FP32 per-row scales [rows]
//   output  FP32 [..., columns]; an id outside the table gives zeros.
nvinfer1::IPluginV3* CreateRowGatherPlugin(int32_t rows, int32_t columns,
                                           int64_t weight_offset = 0,
                                           int64_t holder_granule = 0,
                                           bool int8_table = false) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureLutLinearPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_LINEAR_PLUGIN_H_
