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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_LUT_OP_SCHEMA_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_LUT_OP_SCHEMA_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"

namespace weight_loader::streaming {

inline constexpr char kLutMoeOp[] = "odml.lut_moe";
inline constexpr char kLutLinearOp[] = "odml.lut_linear";

// Both custom ops and composites carry a FlexBuffer map. Format ids are the
// same integers as the bank header. Activation is "relu" or "relu2" (default
// for MoE); for linear it may also be "none" (default). A positive limit
// selects the smooth clamp before squared ReLU; an absent limit means zero.
//
// MoE: x [..., model_dim], indices INT32 [..., top_k], weights FP32 of the
// same shape, constant UINT8 bank including its header -> y shaped like x.
// The map describes the record geometry; omitted offsets are canonical.
struct LutMoeParams {
  LutMoeRecordLayout layout;
  int32_t top_k = 0;
};

// Linear: x [..., columns], UINT8 codes [rows, columns * bits / 8], optional
// UINT8 scales [rows, columns / block] -> y [..., rows]. Block zero means
// per-tensor E4M3 without a block-scale operand.
struct LutLinearParams {
  uint32_t code_format = 0;
  uint32_t scale_format = 0;
  uint32_t block = 0;
  float tensor_scale = 1;
  uint32_t activation = 0;
  float activation_limit = 0;
};

LiteRtStatus ParseLutMoe(const uint8_t* data, size_t size, LutMoeParams* params,
                         std::string* error = nullptr);
LiteRtStatus ParseLutLinear(const uint8_t* data, size_t size,
                            LutLinearParams* params, std::string* error = nullptr);
std::vector<uint8_t> SerializeLutMoe(const LutMoeParams& params);
std::vector<uint8_t> SerializeLutLinear(const LutLinearParams& params);

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_LUT_OP_SCHEMA_H_
