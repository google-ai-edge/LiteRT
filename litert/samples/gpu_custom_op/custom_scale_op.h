// Copyright 2026 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_SAMPLES_GPU_CUSTOM_OP_CUSTOM_SCALE_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_SAMPLES_GPU_CUSTOM_OP_CUSTOM_SCALE_OP_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/op_api.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift

namespace litert::samples {

// The name that the model uses for the custom operator.
inline constexpr char kCustomScaleName[] = "litert_custom_scale";

// A GPU implementation of the custom operator: output = alpha * input.
//
// It is written against ML Drift's OpBase API and lives in the application.
// Nothing in LiteRT refers to it.
class CustomScaleOp : public ::ml_drift::OpBase<CustomScaleOp> {
 public:
  // Declares the attribute, its default, and binds it to `args.alpha` in the
  // shader.
  MLD_OP_ATTRS(MLD_OP_ATTR(float, alpha, 1.0f);)

  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    if (inputs.size() != 1) {
      return absl::InvalidArgumentError("CustomScaleOp expects 1 input.");
    }
    auto* op = AppendNewOp(graph, attrs);
    AddSrcTensor(graph, op, "src", inputs[0]);
    // The output has the shape and type of the input.
    outputs = graph.AddTensors({inputs[0].tensor_desc});
    AddDstTensor(graph, op, "dst", outputs[0]);
    op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;

    // With a batch axis, the X grid dimension covers width * batch.
    const bool has_batch =
        outputs[0].tensor_desc.HasAxis(::ml_drift::Axis::kBatch);
    const std::string coords = has_batch ? "X, Y, S, B" : "X, Y, S";
    std::string c = "MAIN_FUNCTION($0) {\n";
    if (has_batch) {
      c += "  int linear_xb = ucl::GetGlobalId<0>();\n";
      c += "  int X = linear_xb / args.dst.Batch();\n";
      c += "  int B = linear_xb % args.dst.Batch();\n";
    } else {
      c += "  int X = ucl::GetGlobalId<0>();\n";
    }
    c += "  int Y = ucl::GetGlobalId<1>();\n";
    c += "  int S = ucl::GetGlobalId<2>();\n";
    c += "  if (X >= args.dst.Width() || Y >= args.dst.Height() ||\n";
    c += "      S >= args.dst.Slices()) return;\n";
    c += "  float4 value = ucl::Convert<float4>(args.src.Read(" + coords +
         ")) * ucl::Init<float4>(args.alpha);\n";
    c += "  args.dst.Write(ucl::Convert<args.dst::type>(value), " + coords +
         ");\n";
    c += "}\n";
    op->code_ = std::move(c);
    return absl::OkStatus();
  }
};

// Turns the custom options of a node into the attributes of CustomScaleOp.
// The model stores them as a FlexBuffer map with a float `alpha`.
inline absl::StatusOr<::ml_drift::OpAttrs> ReadCustomScaleAttrs(
    absl::Span<const uint8_t> custom_options) {
  if (custom_options.empty()) {
    return absl::InvalidArgumentError("Missing custom options.");
  }
  // The bytes come from the model file, so check them before reading.
  if (!flexbuffers::VerifyBuffer(custom_options.data(),
                                 custom_options.size())) {
    return absl::InvalidArgumentError("Malformed custom options.");
  }
  const auto root =
      flexbuffers::GetRoot(custom_options.data(), custom_options.size());
  if (!root.IsMap()) {
    return absl::InvalidArgumentError("Custom options are not a map.");
  }
  const auto alpha = root.AsMap()["alpha"];
  if (!alpha.IsNumeric()) {
    return absl::InvalidArgumentError("Missing or non-numeric alpha.");
  }
  // The value must have exactly the declared type of the attribute, a float.
  return ::ml_drift::OpAttrs{{"alpha", alpha.AsFloat()}};
}

}  // namespace litert::samples

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_SAMPLES_GPU_CUSTOM_OP_CUSTOM_SCALE_OP_H_
