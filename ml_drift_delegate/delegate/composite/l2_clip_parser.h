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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_L2_CLIP_PARSER_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_L2_CLIP_PARSER_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

constexpr const char kL2ClipType[] = "odml.l2_clip";

// Attributes of `odml.l2_clip`.
// Computes optional per-head scaling, FP32-accumulated L2 norm clipping to
// `threshold`, and optional per-token scalar scaling (`tau`):
//   v = x * scale (if scale input present)
//   out = v * min(1.0, threshold / ||v||_2) * tau (if tau input present)
struct L2ClipAttributes {
  float threshold = 0.0f;
};

absl::StatusOr<L2ClipAttributes> ParseL2ClipAttributes(
    const TfLiteNode& tflite_node);

absl::Status CheckL2ClipSupported(const TfLiteContext* context,
                                  const TfLiteNode* tflite_node);

class L2ClipOperationParser : public TFLiteOperationParser {
 public:
  absl::Status IsSupported(const TfLiteContext* context,
                           const TfLiteNode* tflite_node,
                           const TfLiteRegistration*) final;

  void Parse(const TfLiteNode* tflite_node, const TfLiteRegistration*,
             ::ml_drift::GraphFloat32* graph, ObjectReader* reader) final;
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_L2_CLIP_PARSER_H_
