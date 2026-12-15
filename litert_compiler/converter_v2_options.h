// Copyright 2026 The TensorFlow Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_CONVERTER_V2_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_CONVERTER_V2_OPTIONS_H_

#include <map>
#include <string>

#include "litert_compiler/debug/debug_options.h"

namespace litert_compiler {

// Options of the Converter V2 path, which converts StableHLO programs exported
// by PyTorch and JAX to a TFLite flatbuffer.
//
// The V2 path always adheres to the QDQ annotations of the source model
// (strict QDQ mode) and always lowers composites directly to TFLite ops, so
// neither is configurable.
struct ConverterV2Options {
  // If true, skip the batch matmul optimization round on the legalized model
  // (`OptimizeBatchMatmulPass` and the constant folding and `OptimizePass`
  // around it), which e.g. turns batch matmuls with a constant rank 2 rhs into
  // fully_connected ops.
  bool unfold_batchmatmul = false;

  // If true, fold the f16 -> f32 cast feeding a float fully_connected and the
  // f32 -> f16 cast consuming it into the fully_connected, which then takes
  // and produces f16 activations while keeping its weights unchanged. The
  // resulting mixed precision fully_connected requires runtime support.
  bool fold_fp16_casts_into_fully_connected = false;

  // If false, downcast 64-bit tensors and inputs to 32 bits.
  bool enable_x64 = true;

  // If true, enable debugging facilities: pass timing, IR printing around the
  // passes `debug_options.print_ir_before` and `debug_options.print_ir_after`
  // match, and module dumps in the failure report written to `debug_dir`.
  bool enable_debug = false;

  // Directory for failure reports and debug artifacts. If empty, a new
  // directory under /tmp is used.
  std::string debug_dir;

  // Options that control IR dumping, IR printing and pass timing. If
  // `enable_debug` is true, only `print_ir_before`, `print_ir_after` and
  // `elide_elementsattrs_if_larger` are honored.
  DebugOptions debug_options;

  // Entries added to the metadata of the TFLite model, keyed by name.
  std::map<std::string, std::string> metadata;

  // Stores constant data and custom options in the flatbuffer, as the legacy
  // converter does, instead of after it. Every TFLite consumer can read such
  // models (e.g. TFLM, or tools rewriting the flatbuffer). Models that don't
  // fit in the 2GB flatbuffer limit store them after it, with a warning.
  bool inline_buffers = false;

  // Names the signature input and output tensors like the legacy converter
  // does (`serving_default_x:0`, `StatefulPartitionedCall:0`), instead of after
  // the signature and the source scopes. Existing runtimes and tools look
  // tensors up by these names.
  bool tf_tensor_names = false;

  // If true, fuse int8-input, float32/float16-output FULLY_CONNECTED and
  // BATCH_MATMUL ops (Q->DQ->FC/BMM with no QuantizeOp users). The resulting
  // ops require runtime support (FC v18 / BMM v6).
  bool enable_int8_input_float_output = false;
};

}  // namespace litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_CONVERTER_V2_OPTIONS_H_
