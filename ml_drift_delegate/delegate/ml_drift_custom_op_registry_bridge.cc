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

#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry_bridge.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/op_attrs.h"  // from @ml_drift
#include "ml_drift/common/op_base.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "tflite/c/common.h"
#include "tflite/kernels/kernel_util.h"

namespace litert::ml_drift {
namespace {

absl::StatusOr<::ml_drift::OpAttrs> ReadAttrs(
    const MlDriftCustomOpRegistry::Entry& entry, const TfLiteNode& node) {
  if (!entry.read_attrs) {
    return ::ml_drift::OpAttrs{};
  }
  absl::Span<const uint8_t> custom_data;
  if (node.custom_initial_data != nullptr &&
      node.custom_initial_data_size > 0) {
    custom_data = absl::MakeConstSpan(
        static_cast<const uint8_t*>(node.custom_initial_data),
        static_cast<size_t>(node.custom_initial_data_size));
  }
  return entry.read_attrs(custom_data);
}

absl::Status IsSupported(const MlDriftCustomOpRegistry::Entry& entry,
                         const TfLiteContext* context, const TfLiteNode* node) {
  // The converter connects every input and output as a runtime tensor, so
  // constant inputs and omitted inputs or outputs cannot be handled yet.
  for (int i = 0; i < node->inputs->size; ++i) {
    const int tensor_id = node->inputs->data[i];
    if (tensor_id == kTfLiteOptionalTensor) {
      return absl::UnimplementedError(
          absl::StrCat("Input ", i,
                       " is omitted. Registered GPU custom operators do not "
                       "support optional inputs."));
    }
    if (::tflite::IsConstantTensor(&context->tensors[tensor_id])) {
      return absl::UnimplementedError(
          absl::StrCat("Input ", i,
                       " is constant. Registered GPU custom operators do not "
                       "support constant inputs."));
    }
  }
  for (int i = 0; i < node->outputs->size; ++i) {
    if (node->outputs->data[i] == kTfLiteOptionalTensor) {
      return absl::UnimplementedError(
          absl::StrCat("Output ", i,
                       " is omitted. Registered GPU custom operators do not "
                       "support optional outputs."));
    }
  }
  // Conversion cannot report an error, so a failing attribute reader has to
  // reject the node here.
  return ReadAttrs(entry, *node).status();
}

void Convert(const MlDriftCustomOpRegistry::Entry& entry,
             const std::string& name, const TfLiteNode& node,
             absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>& tensor_map,
             ::ml_drift::ir::IrModel& ir_model) {
  ::ml_drift::ir::IrOp* op = ir_model.add_op();
  // Graph passes match built-in IR operations by name, so the registered name
  // is not used as it is.
  op->name = absl::StrCat(kRegisteredCustomOpNamePrefix, name);
  for (int i = 0; i < node.inputs->size; ++i) {
    ir_model.AddConsumer(tensor_map.at(node.inputs->data[i]), op->id);
  }
  for (int i = 0; i < node.outputs->size; ++i) {
    ir_model.SetProducer(tensor_map.at(node.outputs->data[i]), op->id);
  }

  RegisteredMlDriftCustomOp custom_op;
  custom_op.entry = &entry;
  // IsSupported() already checked that the reader succeeds for this node.
  if (auto attrs = ReadAttrs(entry, node); attrs.ok()) {
    custom_op.attrs = *std::move(attrs);
  }
  op->attr = std::move(custom_op);
}

}  // namespace

void AddMlDriftCustomOpParsers(const MlDriftCustomOpRegistry* registry,
                               ir::CustomIrOpMap* parsers) {
  if (registry == nullptr) {
    return;
  }
  for (const std::string& name : registry->Names()) {
    if (parsers->contains(name)) {
      ABSL_LOG(WARNING) << "The registered GPU custom operator \"" << name
                        << "\" replaces the operator of that name that the "
                           "delegate supports.";
    }
    // The registry keeps its entries at stable addresses.
    const MlDriftCustomOpRegistry::Entry* entry = registry->Find(name);
    (*parsers)[name] = ir::CustomIrOpParser{
        .is_supported =
            [entry](const TfLiteContext* context, const TfLiteNode* node,
                    const TfLiteRegistration* /*registration*/) {
              return IsSupported(*entry, context, node);
            },
        .convert =
            [entry, name](const TfLiteContext& /*context*/,
                          const TfLiteNode& node,
                          const TfLiteRegistration& /*registration*/,
                          absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>&
                              tensor_map,
                          const ir::IrModelBuilderOptions& /*options*/,
                          ::ml_drift::ir::IrModel& ir_model) {
              Convert(*entry, name, node, tensor_map, ir_model);
            },
    };
  }
}

absl::Status BuildRegisteredMlDriftCustomOp(
    const RegisteredMlDriftCustomOp& custom_op,
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (custom_op.entry == nullptr || !custom_op.entry->factory) {
    return absl::InternalError(
        "Registered GPU custom operator has no factory.");
  }
  const std::unique_ptr<::ml_drift::OpBaseImpl> op = custom_op.entry->factory();
  if (op == nullptr) {
    return absl::InternalError(
        "The factory of a registered GPU custom operator returned nullptr.");
  }

  std::vector<::ml_drift::TensorHandle> input_handles;
  input_handles.reserve(inputs.size());
  for (const ::ml_drift::ir::IrTensor* input : inputs) {
    ABSL_ASSIGN_OR_RETURN(auto handle, model_builder->GetTensor(input->id));
    input_handles.push_back(std::move(handle));
  }

  std::vector<::ml_drift::TensorHandle> output_handles;
  ABSL_RETURN_IF_ERROR(op->InvokeBuild(*model_builder, input_handles,
                                       custom_op.attrs, output_handles));
  if (output_handles.size() != outputs.size()) {
    return absl::InternalError(absl::StrCat(
        "A registered GPU custom operator built ", output_handles.size(),
        " outputs, but its node has ", outputs.size(), "."));
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    ABSL_RETURN_IF_ERROR(
        model_builder->UpdateOutputTensor(output_handles[i], outputs[i]->id));
  }
  return absl::OkStatus();
}

}  // namespace litert::ml_drift
