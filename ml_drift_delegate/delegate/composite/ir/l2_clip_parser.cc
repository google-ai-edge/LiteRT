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

#include "ml_drift_delegate/delegate/composite/ir/l2_clip_parser.h"

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/l2_clip_parser.h"
#include "ml_drift_delegate/tflite/convert/convert_aux.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {
namespace {

absl::Status L2ClipIsSupported(const TfLiteContext* context,
                               const TfLiteNode* tflite_node,
                               const TfLiteRegistration* /*registration*/) {
  return ::litert::ml_drift::CheckL2ClipSupported(context, tflite_node);
}

void L2ClipConvert(
    const TfLiteContext& context, const TfLiteNode& tflite_node,
    const TfLiteRegistration& /*registration*/,
    absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>& tensor_map,
    const IrModelBuilderOptions& /*options*/,
    ::ml_drift::ir::IrModel& ir_model) {
  ::ml_drift::ir::IrOp* op = ir_model.add_op();
  op->name = "l2_clip";

  AddNodeInputs(context, tflite_node, tensor_map, /*layout=*/{}, ir_model, op);
  for (int i = 0; i < tflite_node.outputs->size; ++i) {
    ir_model.SetProducer(tensor_map[tflite_node.outputs->data[i]], op->id);
  }
  absl::StatusOr<::litert::ml_drift::L2ClipAttributes> attr =
      ::litert::ml_drift::ParseL2ClipAttributes(tflite_node);
  op->attr = attr.ok() ? *attr : ::litert::ml_drift::L2ClipAttributes{};
}

}  // namespace

CustomIrOpParser GetL2ClipParser() {
  return {L2ClipIsSupported, L2ClipConvert};
}

}  // namespace litert::ml_drift::ir
