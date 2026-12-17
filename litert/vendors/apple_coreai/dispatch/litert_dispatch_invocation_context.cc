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

#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_invocation_context.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_tensor_buffer.h"
#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"
#include "litert/vendors/c/litert_dispatch.h"

using ::litert::Error;
using ::litert::Expected;
using ::litert::apple_coreai::DenseBufferSize;
using ::litert::apple_coreai::IsBindableElementType;
using ::litert::apple_coreai::LcaiFunctionSpec;
using ::litert::apple_coreai::LcaiPortSpec;
using ::litert::apple_coreai::MapElementType;
using ::litert::apple_coreai::MapLcaiElementType;
using ::litert::apple_coreai::ValidateTensorTypeAgainstPortSpec;
using ::litert::apple_coreai::schema::EnumNameLcaiElementType;

namespace {

using OwnedCoreAiBuffer = std::unique_ptr<void, decltype(&CoreAiBufferDestroy)>;

Expected<std::vector<std::string>> ReadFunctionPortNames(
    CoreAiFunctionHandle function_handle, int count,
    int (*get_name_fn)(CoreAiFunctionHandle, int, char*, int)) {
  if (count < 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Negative port count from CoreAI function");
  }
  std::vector<std::string> names;
  names.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    char name_buf[256] = {};
    if (get_name_fn(function_handle, i, name_buf, sizeof(name_buf)) != 0) {
      return Error(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrFormat("Failed to query CoreAI port name at %d", i));
    }
    names.emplace_back(name_buf);
  }
  return names;
}

Expected<void> ValidatePortNameSet(const std::vector<LcaiPortSpec>& manifest,
                                   const std::vector<std::string>& actual,
                                   absl::string_view direction) {
  if (manifest.size() != actual.size()) {
    return Error(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat("LCAI manifest %s port count (%zu) does not match "
                        "CoreAI function descriptor (%zu)",
                        direction, manifest.size(), actual.size()));
  }
  absl::flat_hash_set<std::string> actual_set(actual.begin(), actual.end());
  for (const auto& port : manifest) {
    if (!actual_set.contains(port.name)) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrFormat(
              "LCAI manifest %s port '%s' not found in CoreAI function",
              direction, port.name));
    }
  }
  return {};
}

// Rejects ports whose element type the CoreAI bridge cannot bind, so that
// they fail here, naming the port, rather than at the first inference.
Expected<void> ValidateBindablePorts(const std::vector<LcaiPortSpec>& ports,
                                     absl::string_view direction,
                                     absl::string_view function_name) {
  for (const auto& port : ports) {
    LITERT_ASSIGN_OR_RETURN(LiteRtElementType element_type,
                            MapLcaiElementType(port.element_type));
    if (!IsBindableElementType(element_type)) {
      return Error(
          kLiteRtStatusErrorUnsupported,
          absl::StrFormat("LCAI manifest %s port '%s' of function '%s' has "
                          "element type %s, which the Apple CoreAI dispatch "
                          "runtime cannot bind",
                          direction, port.name, function_name,
                          EnumNameLcaiElementType(port.element_type)));
    }
  }
  return {};
}

}  // namespace

LiteRtDispatchInvocationContextT::~LiteRtDispatchInvocationContextT() {
  if (function_handle_ != nullptr) {
    CoreAiFunctionDestroy(function_handle_);
    function_handle_ = nullptr;
  }
}

Expected<LiteRtDispatchInvocationContextT::Ptr>
LiteRtDispatchInvocationContextT::Create(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs) {
  if (runtime_context == nullptr || device_context == nullptr) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Runtime context and device context must not be null");
  }
  if (num_inputs < 0 || num_outputs < 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Port counts must be non-negative");
  }
  if (exec_type != kLiteRtDispatchExecutableTypeMlModel) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Only MlModel executable type is supported");
  }
  if (exec_bytecode_buffer == nullptr ||
      exec_bytecode_buffer->base_addr == nullptr) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid bytecode buffer");
  }

  const auto base =
      reinterpret_cast<uintptr_t>(exec_bytecode_buffer->base_addr);
  if (exec_bytecode_buffer->offset >
          std::numeric_limits<uintptr_t>::max() - base ||
      exec_bytecode_buffer->size > std::numeric_limits<uintptr_t>::max() -
                                       base - exec_bytecode_buffer->offset) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Bytecode address overflow");
  }

  const absl::Span<const uint8_t> payload(
      static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr) +
          exec_bytecode_buffer->offset,
      exec_bytecode_buffer->size);
  LITERT_ASSIGN_OR_RETURN(auto loaded_model,
                          device_context->AcquireModel(payload));

  auto context = std::unique_ptr<LiteRtDispatchInvocationContextT>(
      new LiteRtDispatchInvocationContextT(runtime_context, device_context,
                                           num_inputs, num_outputs));
  context->loaded_model_ = std::move(loaded_model);

  const char* target_func =
      (function_name != nullptr && std::strlen(function_name) > 0)
          ? function_name
          : "main";

  const auto& manifest_functions =
      context->loaded_model_->extracted_model.functions();
  const LcaiFunctionSpec* matched_spec = nullptr;
  if (!manifest_functions.empty()) {
    for (const auto& spec : manifest_functions) {
      if (spec.name == target_func) {
        matched_spec = &spec;
        break;
      }
    }
    if (matched_spec == nullptr) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrFormat("Function '%s' is not declared in LCAI manifest",
                          target_func));
    }
    if (matched_spec->inputs.size() != static_cast<size_t>(num_inputs) ||
        matched_spec->outputs.size() != static_cast<size_t>(num_outputs)) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrFormat("LiteRT port counts (inputs=%d, outputs=%d) do not "
                          "match LCAI manifest for '%s' (inputs=%zu, "
                          "outputs=%zu)",
                          num_inputs, num_outputs, target_func,
                          matched_spec->inputs.size(),
                          matched_spec->outputs.size()));
    }
    LITERT_RETURN_IF_ERROR(
        ValidateBindablePorts(matched_spec->inputs, "input", target_func));
    LITERT_RETURN_IF_ERROR(
        ValidateBindablePorts(matched_spec->outputs, "output", target_func));
  } else if (num_inputs > 1 || num_outputs > 1) {
    // Without a port contract, the dispatch op's tensors could only be bound
    // in the order of the CoreAI function descriptor, which is not the
    // positional order of the TFLite subgraph.
    return Error(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat("LCAI container declares no port contract; function "
                        "'%s' with %d inputs and %d outputs cannot be bound "
                        "unambiguously. Recompile the model to add one.",
                        target_func, num_inputs, num_outputs));
  }

  const char* func_err = nullptr;
  context->function_handle_ = CoreAiModelLoadFunction(
      context->loaded_model_->model_handle, target_func, &func_err);
  if (context->function_handle_ == nullptr) {
    std::string err_str = func_err != nullptr ? func_err : "Unknown error";
    std::free(const_cast<char*>(func_err));
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 absl::StrFormat("Failed to load CoreAI function '%s': %s",
                                 target_func, err_str));
  }

  LITERT_ASSIGN_OR_RETURN(std::vector<std::string> actual_inputs,
                          ReadFunctionPortNames(context->function_handle_,
                                                CoreAiFunctionGetNumInputs(
                                                    context->function_handle_),
                                                CoreAiFunctionGetInputName));
  LITERT_ASSIGN_OR_RETURN(std::vector<std::string> actual_outputs,
                          ReadFunctionPortNames(context->function_handle_,
                                                CoreAiFunctionGetNumOutputs(
                                                    context->function_handle_),
                                                CoreAiFunctionGetOutputName));

  if (matched_spec != nullptr) {
    LITERT_RETURN_IF_ERROR(
        ValidatePortNameSet(matched_spec->inputs, actual_inputs, "input"));
    LITERT_RETURN_IF_ERROR(
        ValidatePortNameSet(matched_spec->outputs, actual_outputs, "output"));

    context->function_spec_ = *matched_spec;
    context->input_names_.reserve(matched_spec->inputs.size());
    for (const auto& port : matched_spec->inputs) {
      context->input_names_.push_back(port.name);
    }
    context->output_names_.reserve(matched_spec->outputs.size());
    for (const auto& port : matched_spec->outputs) {
      context->output_names_.push_back(port.name);
    }
  } else {
    if (actual_inputs.size() != static_cast<size_t>(num_inputs) ||
        actual_outputs.size() != static_cast<size_t>(num_outputs)) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrFormat("LiteRT port counts (inputs=%d, outputs=%d) do not "
                          "match CoreAI function '%s' (inputs=%zu, "
                          "outputs=%zu)",
                          num_inputs, num_outputs, target_func,
                          actual_inputs.size(), actual_outputs.size()));
    }
    context->input_names_ = std::move(actual_inputs);
    context->output_names_ = std::move(actual_outputs);
  }

  return context;
}

Expected<void> LiteRtDispatchInvocationContextT::AttachInput(
    int index, LiteRtTensorBufferHandle handle) {
  if (index < 0 || static_cast<size_t>(index) >= inputs_.size() ||
      handle <= kUnattachedBufferHandle) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid input attachment");
  }
  inputs_[index] = handle;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::AttachOutput(
    int index, LiteRtTensorBufferHandle handle) {
  if (index < 0 || static_cast<size_t>(index) >= outputs_.size() ||
      handle <= kUnattachedBufferHandle) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid output attachment");
  }
  outputs_[index] = handle;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::DetachInput(
    int index, LiteRtTensorBufferHandle handle) {
  if (index < 0 || static_cast<size_t>(index) >= inputs_.size()) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid input index");
  }
  if (inputs_[index] == handle) {
    inputs_[index] = kUnattachedBufferHandle;
  }
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::DetachOutput(
    int index, LiteRtTensorBufferHandle handle) {
  if (index < 0 || static_cast<size_t>(index) >= outputs_.size()) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid output index");
  }
  if (outputs_[index] == handle) {
    outputs_[index] = kUnattachedBufferHandle;
  }
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::Invoke() {
  std::vector<const char*> input_names_c;
  std::vector<const char*> output_names_c;
  std::vector<CoreAiBufferHandle> input_handles;
  std::vector<CoreAiBufferHandle> output_handles;
  std::vector<OwnedCoreAiBuffer> buffers;
  std::vector<std::shared_ptr<void>> owned_buffers;
  buffers.reserve(inputs_.size() + outputs_.size());

  auto resolve =
      [&](const std::vector<LiteRtTensorBufferHandle>& attached,
          const std::vector<std::string>& names,
          const std::vector<LcaiPortSpec>* port_specs,
          std::vector<const char*>& names_c,
          std::vector<CoreAiBufferHandle>& handles) -> Expected<void> {
    names_c.reserve(attached.size());
    handles.reserve(attached.size());
    for (size_t i = 0; i < attached.size(); ++i) {
      if (attached[i] <= kUnattachedBufferHandle) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     absl::StrFormat("Port '%s' is not attached", names[i]));
      }
      LITERT_ASSIGN_OR_RETURN(auto info,
                              device_context_->GetBufferInfo(attached[i]));
      if (port_specs != nullptr) {
        LITERT_RETURN_IF_ERROR(ValidateTensorTypeAgainstPortSpec(
            info.tensor_type, (*port_specs)[i]));
      }
      LITERT_ASSIGN_OR_RETURN(size_t bytes, DenseBufferSize(info.tensor_type));
      if (bytes > info.size) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Tensor exceeds registered buffer capacity");
      }
      if (info.owned_buffer != nullptr) {
        names_c.push_back(names[i].c_str());
        handles.push_back(info.owned_buffer.get());
        owned_buffers.push_back(std::move(info.owned_buffer));
        continue;
      }
      const char* buffer_error = nullptr;
      OwnedCoreAiBuffer buffer(
          CoreAiBufferCreate(info.tensor_type.layout.dimensions,
                             static_cast<int>(info.tensor_type.layout.rank),
                             MapElementType(info.tensor_type.element_type),
                             info.host_mem_ptr, info.size, &buffer_error),
          CoreAiBufferDestroy);
      if (buffer == nullptr) {
        std::string message =
            buffer_error != nullptr ? buffer_error : "Unknown buffer error";
        std::free(const_cast<char*>(buffer_error));
        return Error(kLiteRtStatusErrorInvalidArgument, message);
      }
      names_c.push_back(names[i].c_str());
      handles.push_back(buffer.get());
      buffers.push_back(std::move(buffer));
    }
    return {};
  };

  const std::vector<LcaiPortSpec>* input_specs =
      function_spec_.has_value() ? &function_spec_->inputs : nullptr;
  const std::vector<LcaiPortSpec>* output_specs =
      function_spec_.has_value() ? &function_spec_->outputs : nullptr;

  LITERT_RETURN_IF_ERROR(resolve(inputs_, input_names_, input_specs,
                                 input_names_c, input_handles));
  LITERT_RETURN_IF_ERROR(resolve(outputs_, output_names_, output_specs,
                                 output_names_c, output_handles));

  const char* run_error = nullptr;
  int status = CoreAiFunctionRunBuffers(
      function_handle_, input_names_c.data(), input_handles.data(),
      static_cast<int>(inputs_.size()), output_names_c.data(),
      output_handles.data(), static_cast<int>(outputs_.size()),
      device_context_->use_borrowed_io() ? 1 : 0, &run_error);
  if (status != 0) {
    std::string message =
        run_error != nullptr ? run_error : "Unknown CoreAI run error";
    std::free(const_cast<char*>(run_error));
    return Error(kLiteRtStatusErrorRuntimeFailure, message);
  }
  return {};
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetInputRequirements(
    int index, const LiteRtRankedTensorType& tensor_type) {
  if (index < 0 || static_cast<size_t>(index) >= inputs_.size()) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid input index");
  }
  if (function_spec_.has_value()) {
    LITERT_RETURN_IF_ERROR(ValidateTensorTypeAgainstPortSpec(
        tensor_type, function_spec_->inputs[index]));
  }
  LITERT_ASSIGN_OR_RETURN(size_t size, DenseBufferSize(tensor_type));

  LiteRtTensorBufferRequirements reqs = nullptr;
  LiteRtTensorBufferType supported_types[] = {
      litert::apple_coreai::kCoreAiOwnedTensorBuffer,
      kLiteRtTensorBufferTypeHostMemory,
  };
  const bool owned = device_context_->use_runtime_owned_buffers();

  LITERT_RETURN_IF_ERROR(runtime_context_->create_tensor_buffer_requirements(
      owned ? 2 : 1, supported_types + (owned ? 0 : 1), size, 0, nullptr,
      &reqs));
  return reqs;
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetOutputRequirements(
    int index, const LiteRtRankedTensorType& tensor_type) {
  if (index < 0 || static_cast<size_t>(index) >= outputs_.size()) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid output index");
  }
  if (function_spec_.has_value()) {
    LITERT_RETURN_IF_ERROR(ValidateTensorTypeAgainstPortSpec(
        tensor_type, function_spec_->outputs[index]));
  }
  LITERT_ASSIGN_OR_RETURN(size_t size, DenseBufferSize(tensor_type));

  LiteRtTensorBufferRequirements reqs = nullptr;
  LiteRtTensorBufferType supported_types[] = {
      litert::apple_coreai::kCoreAiOwnedTensorBuffer,
      kLiteRtTensorBufferTypeHostMemory,
  };
  const bool owned = device_context_->use_runtime_owned_buffers();

  LITERT_RETURN_IF_ERROR(runtime_context_->create_tensor_buffer_requirements(
      owned ? 2 : 1, supported_types + (owned ? 0 : 1), size, 0, nullptr,
      &reqs));
  return reqs;
}
