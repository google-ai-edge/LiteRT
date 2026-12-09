// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_TOOLS_CONVERT_QUANT_TO_FLOAT_H_
#define ODML_LITERT_LITERT_TOOLS_CONVERT_QUANT_TO_FLOAT_H_

#include <cstddef>
#include <string>

#include "litert/cc/litert_expected.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {

struct FloatConversionStats {
  size_t tensors_dequantized = 0;
  size_t constants_dequantized = 0;
  size_t qdq_ops_replaced = 0;
};

// Converts quantized tensors/constants to FLOAT32 and Q/DQ ops to Cast. Fails
// without modifying the model on unsupported encodings.
Expected<FloatConversionStats> ConvertQuantToFloat(tflite::ModelT& model);

Expected<FloatConversionStats> ConvertQuantToFloatFile(
    const std::string& model_path, const std::string& output_path);

}  // namespace litert::tools

#endif  // ODML_LITERT_LITERT_TOOLS_CONVERT_QUANT_TO_FLOAT_H_
