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

#include "litert/vendors/mediatek/dispatch/litert_dispatch_invocation_context.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/options/litert_mediatek_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/mediatek/dispatch/file_backed_pages.h"
#include "litert/vendors/mediatek/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/mediatek/neuron_adapter_api.h"
#include "litert/vendors/mediatek/schema/schema_resolver.h"

using litert::Error;
using litert::Expected;
using litert::mediatek::NeuronCompilationPtr;
using litert::mediatek::NeuronExecutionPtr;
using litert::mediatek::NeuronModelPtr;

namespace {

// FIXME (b/409133962): This is used as a workaround to b/409133962.
constexpr int kExpectedRankForB409133962War = 4;

Expected<std::pair<NeuronModelPtr, NeuronCompilationPtr>> LoadFromCachedNetwork(
    const litert::mediatek::NeuronAdapterApi& neuron_adapter_api,
    const void* bytecode_addr, size_t bytecode_size) {
  NeuronModel* model;
  NeuronCompilation* compilation;
  const auto& api = neuron_adapter_api.api();
  // Prefer V3 when the loaded NeuronAdapter provides it.
  int status;
  if (api.model_restore_from_compiled_network_v3) {
    LITERT_LOG(LITERT_INFO,
               "Restoring compiled network with improved API without buffer "
               "copy");
    status = api.model_restore_from_compiled_network_v3(
        &model, &compilation, /*options=*/nullptr, bytecode_addr,
        bytecode_size, /*needCopyBuffer=*/0,
        litert::mediatek::COMPILED_NETWORK_TYPE_MODEL_CACHE,
        COMPILATION_TYPE_NORMAL);
  } else {
    status = api.model_restore_from_compiled_network(
        &model, &compilation, bytecode_addr, bytecode_size);
  }
  if (status != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to restore model from compiled network");
  }
  return std::make_pair(
      NeuronModelPtr{model, neuron_adapter_api.api().model_free},
      NeuronCompilationPtr{compilation,
                           neuron_adapter_api.api().compilation_free});
}

uint16_t GetRestoreDlaExtensionOperandType(
    const litert::mediatek::NeuronAdapterApi& neuron_adapter_api) {
  NeuronRuntimeVersion version;
  neuron_adapter_api.api().get_version(&version);
  // The values below were suggested by MTK.
  if (version.major >= 8) {
    return 0x0200;
  } else {
    return 0x0100;
  }
}

Expected<std::pair<NeuronModelPtr, NeuronCompilationPtr>> LoadFromDlaBytecode(
    const litert::mediatek::NeuronAdapterApi& neuron_adapter_api,
    const void* bytecode_addr, size_t bytecode_size, int num_inputs,
    int num_outputs) {
  Expected<NeuronModelPtr> model = neuron_adapter_api.CreateModel();
  if (!model) {
    return model.Error();
  }

  // fake input, the real outputs are loaded by compiled network.
  constexpr const NeuronOperandType fake_io_operand_type{
      .type = NEURON_TENSOR_FLOAT32,
      .dimensionCount = 0,
      .scale = 0.0f,
      .zeroPoint = 0,
  };

  std::vector<uint32_t> input_op_number;
  input_op_number.reserve(num_inputs);
  for (auto i = 0; i < num_inputs; i++) {
    if (neuron_adapter_api.api().model_add_operand(
            model->get(), &fake_io_operand_type) != NEURON_NO_ERROR) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to add input operand");
    }
    input_op_number.emplace_back(i);
  }

  const uint16_t kNetworkOperandRestoreData =
      GetRestoreDlaExtensionOperandType(neuron_adapter_api);
  constexpr const uint16_t kRestoreDlaExtensionOperationType = 0;
  constexpr const char* kExtensionRestoreCompiledNetwork =
      "com.mediatek.compiled_network";

  int32_t operand_type;
  if (neuron_adapter_api.api().model_get_extension_operand_type(
          model->get(), kExtensionRestoreCompiledNetwork,
          kNetworkOperandRestoreData, &operand_type) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to getextension operand");
  }

  const NeuronOperandType extension_operand_type{
      .type = operand_type,
      .dimensionCount = 0,
      .scale = 0.0f,
      .zeroPoint = 0,
  };
  if (neuron_adapter_api.api().model_add_operand(
          model->get(), &extension_operand_type) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to add extension operand");
  }
  input_op_number.emplace_back(input_op_number.size());
  if (neuron_adapter_api.api().model_set_operand_value(
          model->get(), input_op_number.back(), bytecode_addr, bytecode_size) !=
      NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to set extension operand value");
  }

  std::vector<uint32_t> output_op_number;
  for (auto i = 0; i < num_outputs; i++) {
    if (neuron_adapter_api.api().model_add_operand(
            model->get(), &fake_io_operand_type) != NEURON_NO_ERROR) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to add output operand");
    }
    output_op_number.emplace_back(input_op_number.size() + i);
  }

  int32_t operation_type;
  if (neuron_adapter_api.api().model_get_extension_operation_type(
          model->get(), kExtensionRestoreCompiledNetwork,
          kRestoreDlaExtensionOperationType,
          &operation_type) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to get extension operation");
  }

  // Add extension operation
  if (neuron_adapter_api.api().model_add_operation(
          model->get(), static_cast<NeuronOperationType>(operation_type),
          input_op_number.size(), input_op_number.data(),
          output_op_number.size(),
          output_op_number.data()) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to add extension operation");
  }

  if (neuron_adapter_api.api().model_identify_inputs_and_outputs(
          model->get(), input_op_number.size() - 1, input_op_number.data(),
          output_op_number.size(),
          output_op_number.data()) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure, "Failed to identify I/Os");
  }

  if (neuron_adapter_api.api().model_finish(model->get()) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure, "Failed to finish model");
  }

  auto compilation = neuron_adapter_api.CreateCompilation(model->get());
  if (!compilation) {
    return compilation.Error();
  }

  if (neuron_adapter_api.api().compilation_set_priority(
          compilation->get(), NEURON_PRIORITY_HIGH) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to set compilation priority");
  }

  if (neuron_adapter_api.api().compilation_set_preference(
          compilation->get(), NEURON_PREFER_SUSTAINED_SPEED) !=
      NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to set compilation preference");
  }

  // We use AOT compile options since the DLA file was compiled ahead of time.
  const auto compile_options =
      std::string(neuron_adapter_api.AotCompileOptions());
  if (!compile_options.empty()) {
    if (neuron_adapter_api.api().compilation_set_optimization_string(
            compilation->get(), compile_options.c_str()) != NEURON_NO_ERROR) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to set optimization string");
    }
  }

  if (neuron_adapter_api.api().compilation_finish(compilation->get()) !=
      NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to finish compilation");
  }

  return std::make_pair(std::move(*model), std::move(*compilation));
}

Expected<std::pair<NeuronModelPtr, NeuronCompilationPtr>>
LoadModelAndCompilation(
    const litert::mediatek::NeuronAdapterApi& neuron_adapter_api,
    const void* bytecode_addr, size_t bytecode_size, int num_inputs,
    int num_outputs) {
  if (auto result = LoadFromCachedNetwork(neuron_adapter_api, bytecode_addr,
                                          bytecode_size);
      !result) {
    return LoadFromDlaBytecode(neuron_adapter_api, bytecode_addr, bytecode_size,
                               num_inputs, num_outputs);
  } else {
    return result;
  }
}

// Compatibility policy: Major version must match.
// Minor/patch version differences are allowed for forward compatibility.
Expected<void> CheckNeuronSdkVersionCompatibility(
    const neuron::SchemaResolver& resolver,
    const litert::mediatek::NeuronAdapterApi& neuron_adapter_api) {
  auto bytecode_version = resolver.GetNeuronVersion();
  const auto& runtime_version = neuron_adapter_api.RuntimeVersion();

  if (!bytecode_version.has_value()) {
    // Backward compatibility: old bytecode without version info
    LITERT_LOG(LITERT_WARNING,
               "Bytecode does not contain Neuron SDK version info (compiled "
               "with older SDK). Current runtime version is %u.%u.%u. "
               "Skipping version check for backward compatibility.",
               runtime_version.major, runtime_version.minor,
               runtime_version.patch);
    return {};
  }

  auto [bc_major, bc_minor, bc_patch] = bytecode_version.value();

  // Check major version compatibility
  if (bc_major != runtime_version.major) {
    LITERT_LOG(LITERT_ERROR,
               "Incompatible Neuron SDK major version: bytecode compiled with "
               "%u.%u.%u, but runtime is %u.%u.%u",
               bc_major, bc_minor, bc_patch, runtime_version.major,
               runtime_version.minor, runtime_version.patch);
    return Error(kLiteRtStatusErrorIncompatibleByteCodeVersion,
                 "Neuron SDK major version mismatch");
  }

  LITERT_LOG(LITERT_INFO,
             "Neuron SDK version check passed: bytecode %u.%u.%u, "
             "runtime %u.%u.%u",
             bc_major, bc_minor, bc_patch, runtime_version.major,
             runtime_version.minor, runtime_version.patch);
  return {};
}

Expected<int32_t> ToNeuronPreference(
    LiteRtMediatekNeuronAdapterPerformanceMode performance_mode) {
  switch (performance_mode) {
    case kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferLowPower:
      return NEURON_PREFER_LOW_POWER;
    case  // NOLINT(whitespace/line_length)
        kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferFastSingleAnswer:
      return NEURON_PREFER_FAST_SINGLE_ANSWER;
    case kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferSustainedSpeed:
      return NEURON_PREFER_SUSTAINED_SPEED;
    case kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferTurboBoost:
      return NEURON_PREFER_TURBO_BOOST;
  }
  return Error(kLiteRtStatusErrorInvalidArgument,
               absl::StrFormat("Invalid MediaTek performance mode: %d",
                               static_cast<int>(performance_mode)));
}

}  // namespace

Expected<LiteRtDispatchInvocationContextT::Ptr>
LiteRtDispatchInvocationContextT::Create(
    litert::mediatek::NeuronAdapterApi& neuron_adapter_api,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs) {
  neuron::SchemaResolver resolver;

  const void* exec_bytecode_ptr =
      static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr) +
      exec_bytecode_buffer->offset;
  auto exec_bytecode_size = exec_bytecode_buffer->size;
  auto res = resolver.Initialize((const uint8_t*)exec_bytecode_ptr,
                                 exec_bytecode_size);
  if (res.HasValue() && res.Value()) {
    // Check Neuron SDK Compatibility
    LITERT_RETURN_IF_ERROR(
        CheckNeuronSdkVersionCompatibility(resolver, neuron_adapter_api));

    std::string func = function_name != nullptr ? function_name : "";
    auto graph = resolver.GetCompiledGraph(func);
    if (!graph.has_value()) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Couldn't find the subgraph");
    }
    auto compile_graph = graph.value().GetCompiledNetwork();
    if (!compile_graph) {
      return compile_graph.Error();
    }
    std::tie(exec_bytecode_ptr, exec_bytecode_size) = compile_graph.Value();
  }

  // `NeuronModel_restoreFromCompiledNetwork` copies the compiled network into
  // the adapter's own memory and never reads `exec_bytecode_ptr` again; the V3
  // API is called without a copy and may keep referencing it. When the
  // bytecode lives in an mmapped model file, its pages are released below once
  // loading succeeds so they no longer count towards this process's RSS; any
  // later access faults the file contents back in.
  const int bytecode_fd = exec_bytecode_buffer->fd;
  litert::mediatek::AdviseNoHugePages(bytecode_fd, exec_bytecode_ptr,
                                      exec_bytecode_size);

  auto model_and_compilation =
      LoadModelAndCompilation(neuron_adapter_api, exec_bytecode_ptr,
                              exec_bytecode_size, num_inputs, num_outputs);
  if (!model_and_compilation) {
    return model_and_compilation.Error();
  }

  auto& model = model_and_compilation->first;
  auto& compilation = model_and_compilation->second;

  auto execution = neuron_adapter_api.CreateExecution(compilation.get());
  if (!execution) {
    return execution.Error();
  }

  int32_t initial_preference = kUnsetPreference;
  if (neuron_adapter_api.api().execution_get_preference != nullptr) {
    int32_t queried_preference = kUnsetPreference;
    if (neuron_adapter_api.api().execution_get_preference(
            execution->get(), &queried_preference) == NEURON_NO_ERROR) {
      initial_preference = queried_preference;
    }
  }

  if (neuron_adapter_api.api().execution_set_boost_hint(
          execution->get(), kDefaultBoostHint) != NEURON_NO_ERROR) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to set execution boost hint");
  }

  if (litert::mediatek::ReleaseFileBackedPages(bytecode_fd, exec_bytecode_ptr,
                                               exec_bytecode_size)) {
    LITERT_LOG(LITERT_INFO,
               "Released file-backed pages of %zu bytes of MediaTek bytecode",
               exec_bytecode_size);
  }

  return Ptr(new LiteRtDispatchInvocationContextT(
      neuron_adapter_api, device_context, model.release(),
      compilation.release(), execution->release(), num_inputs, num_outputs,
      initial_preference));
}

LiteRtDispatchInvocationContextT::~LiteRtDispatchInvocationContextT() {
  if (execution_) {
    neuron_adapter_api_.api().execution_free(execution_);
  }
  if (compilation_) {
    neuron_adapter_api_.api().compilation_free(compilation_);
  }
  if (model_) {
    neuron_adapter_api_.api().model_free(model_);
  }
}

LiteRtDispatchInvocationContextT::IoRequirementsBuilder::IoRequirementsBuilder(
    size_t buffer_size, const std::vector<uint32_t>& padded_dimensions,
    const LiteRtRankedTensorType& tensor_type)
    : buffer_size_(buffer_size) {
  auto rank = padded_dimensions.size();
  bool has_strides = false;
  strides_.resize(rank);
  if (rank > 0) {
    strides_[0] = 1;
    for (auto i = 1; i < rank; ++i) {
      strides_[i] = padded_dimensions[i - 1];
      if (i - 1 < tensor_type.layout.rank &&
          padded_dimensions[i - 1] != tensor_type.layout.dimensions[i - 1]) {
        has_strides = true;
      }
    }
  }

  // If the strides are all the same as the original dimensions, then we don't
  // need to specify the strides.
  if (!has_strides) {
    strides_.clear();
  }
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::IoRequirementsBuilder::Create(
    const LiteRtRuntimeContext* runtime_context) {
  static constexpr std::array kSupportedTensorBufferTypes = {
#if defined(__ANDROID__)
      kLiteRtTensorBufferTypeAhwb,
#endif  // __ANDROID__
      kLiteRtTensorBufferTypeDmaBuf,
  };

  LiteRtTensorBufferRequirements requirements;
  if (auto status = runtime_context->create_tensor_buffer_requirements(
          kSupportedTensorBufferTypes.size(),
          kSupportedTensorBufferTypes.data(), buffer_size_, strides_.size(),
          strides_.data(), &requirements);
      status != kLiteRtStatusOk) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to create tensor buffer requirements");
  }

  return requirements;
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetInputRequirements(
    int input_index, const LiteRtRankedTensorType& tensor_type) {
  // Log that MediaTek receives Float32 tensor type information
  LITERT_LOG(LITERT_WARNING,
             "MediaTek GetInputRequirements called for index %d, "
             "tensor_type.element_type=%d (Float32=%d)",
             input_index, tensor_type.element_type, kLiteRtElementTypeFloat32);

  if (input_index < 0 || input_index >= input_requirements_builders_.size()) {
    return litert::Error(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat("Invalid input index: %d", input_index));
  }

  if (!input_requirements_builders_[input_index]) {
    size_t buffer_size;
    if (neuron_adapter_api_.api().compilation_get_input_padded_size(
            compilation_, input_index, &buffer_size) != NEURON_NO_ERROR) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Failed to get input padded size");
    }

    // Log the buffer size MediaTek returns for Float32 tensors
    if (tensor_type.element_type == kLiteRtElementTypeFloat32) {
      LITERT_LOG(LITERT_WARNING,
                 "MediaTek compilation_get_input_padded_size returned %zu "
                 "bytes for Float32 tensor at index %d",
                 buffer_size, input_index);
    }

    // According to MediaTek, NeuronCompilation_getInputPaddedDimensions and
    // NeuronCompilation_getOutputPaddedDimensions support only NHWC tensors and
    // expect 4 elements in the provided padded_dimensions array. As a temporary
    // workaround, we pass a bigger padded_dimensions vector and then we crop it
    // to what LiteRT needs. See b/409133962.
    if (tensor_type.layout.rank > kExpectedRankForB409133962War) {
      return litert::Error(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrFormat("NeuronCompilation_getInputPaddedDimensions "
                          "supports only %dD tensors",
                          kExpectedRankForB409133962War));
    }
    std::vector<uint32_t> padded_dimensions(kExpectedRankForB409133962War);
    if (neuron_adapter_api_.api().compilation_get_input_padded_dimensions(
            compilation_, input_index, padded_dimensions.data()) !=
        NEURON_NO_ERROR) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Failed to get input padded dimensions");
    }
    // Crop padded_dimensions as part of the workaround described above.
    padded_dimensions.resize(tensor_type.layout.rank);

    input_requirements_builders_[input_index] =
        std::make_unique<IoRequirementsBuilder>(buffer_size, padded_dimensions,
                                                tensor_type);
  }

  return input_requirements_builders_[input_index]->Create(
      device_context_->runtime_context());
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetOutputRequirements(
    int output_index, const LiteRtRankedTensorType& tensor_type) {
  // Log that MediaTek receives Float32 tensor type information
  LITERT_LOG(LITERT_WARNING,
             "MediaTek GetOutputRequirements called for index %d, "
             "tensor_type.element_type=%d (Float32=%d)",
             output_index, tensor_type.element_type, kLiteRtElementTypeFloat32);
  if (output_index < 0 ||
      output_index >= output_requirements_builders_.size()) {
    return litert::Error(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat("Invalid output index: %d", output_index));
  }

  if (!output_requirements_builders_[output_index]) {
    size_t buffer_size;
    if (neuron_adapter_api_.api().compilation_get_output_padded_size(
            compilation_, output_index, &buffer_size) != NEURON_NO_ERROR) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Failed to get output padded size");
    }

    // Log the buffer size MediaTek returns for Float32 tensors
    if (tensor_type.element_type == kLiteRtElementTypeFloat32) {
      LITERT_LOG(LITERT_WARNING,
                 "MediaTek compilation_get_output_padded_size returned %zu "
                 "bytes for Float32 tensor at index %d",
                 buffer_size, output_index);
    }

    // According to MediaTek, NeuronCompilation_getInputPaddedDimensions and
    // NeuronCompilation_getOutputPaddedDimensions support only NHWC tensors and
    // expect 4 elements in the provided padded_dimensions array. As a temporary
    // workaround, we pass a bigger padded_dimensions vector and then we crop it
    // to what LiteRT needs. See b/409133962.
    if (tensor_type.layout.rank > kExpectedRankForB409133962War) {
      return litert::Error(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrFormat("NeuronCompilation_getOutputPaddedDimensions "
                          "supports only %dD tensors",
                          kExpectedRankForB409133962War));
    }
    std::vector<uint32_t> padded_dimensions(kExpectedRankForB409133962War);
    if (neuron_adapter_api_.api().compilation_get_output_padded_dimensions(
            compilation_, output_index, padded_dimensions.data()) !=
        NEURON_NO_ERROR) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Failed to get output padded dimensions");
    }
    // Crop padded_dimensions as part of the workaround described above.
    padded_dimensions.resize(tensor_type.layout.rank);

    output_requirements_builders_[output_index] =
        std::make_unique<IoRequirementsBuilder>(buffer_size, padded_dimensions,
                                                tensor_type);
  }

  return output_requirements_builders_[output_index]->Create(
      device_context_->runtime_context());
}

Expected<void> LiteRtDispatchInvocationContextT::AttachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  auto neuron_memory_info =
      device_context_->GetNeuronMemoryInfo(tensor_buffer_handle);
  if (!neuron_memory_info) {
    return litert::Error(neuron_memory_info.Error());
  }

  if (neuron_adapter_api_.api().execution_set_input_from_memory(
          execution_, graph_input_index, nullptr,
          neuron_memory_info->neuron_memory, neuron_memory_info->offset,
          neuron_memory_info->size) != NEURON_NO_ERROR) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to set execution input from memory");
  }
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::AttachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  auto neuron_memory_info =
      device_context_->GetNeuronMemoryInfo(tensor_buffer_handle);
  if (!neuron_memory_info) {
    return litert::Error(neuron_memory_info.Error());
  }

  if (neuron_adapter_api_.api().execution_set_output_from_memory(
          execution_, graph_output_index, nullptr,
          neuron_memory_info->neuron_memory, neuron_memory_info->offset,
          neuron_memory_info->size) != NEURON_NO_ERROR) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to set execution output from memory");
  }
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::DetachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  // Nothing to do.
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::DetachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  // Nothing to do.
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::SetOptions(
    LiteRtOptions options) {
  auto reset_to_defaults = [&]() {
    last_options_payload_.clear();
    has_last_options_payload_ = false;
    target_preference_ = initial_preference_;
    target_boost_ = kDefaultBoostHint;
    has_target_boost_ = false;
  };

  if (options == nullptr || device_context_->runtime_context() == nullptr) {
    reset_to_defaults();
    return {};
  }

  litert::internal::OptionsWrapper internal_options(
      litert::internal::ContextWrapper(device_context_->runtime_context()),
      options);
  auto payload_data = internal_options.FindOpaqueOptionsData("mediatek");
  if (!payload_data || payload_data.Value() == nullptr) {
    reset_to_defaults();
    return {};
  }

  absl::string_view payload_view(
      reinterpret_cast<const char*>(payload_data.Value()));
  if (has_last_options_payload_ && payload_view == last_options_payload_) {
    return {};
  }

  LrtMediatekOptions* raw_mediatek_opts = nullptr;
  LiteRtStatus status =
      LrtCreateMediatekOptionsFromToml(payload_view.data(), &raw_mediatek_opts);
  if (status != kLiteRtStatusOk) {
    return Error(status, "Failed to parse MediaTek run options");
  }
  std::unique_ptr<LrtMediatekOptions, decltype(&LrtDestroyMediatekOptions)>
      mediatek_opts(raw_mediatek_opts, &LrtDestroyMediatekOptions);

  int32_t next_preference = initial_preference_;
  bool has_performance_mode = false;
  status = LrtHasMediatekOptionsPerformanceMode(mediatek_opts.get(),
                                                &has_performance_mode);
  if (status != kLiteRtStatusOk) {
    return Error(status, "Failed to check MediaTek performance mode");
  }
  if (has_performance_mode) {
    LiteRtMediatekNeuronAdapterPerformanceMode performance_mode;
    status = LrtGetMediatekOptionsPerformanceMode(mediatek_opts.get(),
                                                  &performance_mode);
    if (status != kLiteRtStatusOk) {
      return Error(status, "Failed to get MediaTek performance mode");
    }
    LITERT_ASSIGN_OR_RETURN(next_preference,
                            ToNeuronPreference(performance_mode));
    if (neuron_adapter_api_.api().execution_set_preference == nullptr) {
      LITERT_LOG(LITERT_WARNING,
                 "MediaTek runtime performance_mode (%d) requested, but "
                 "NeuronExecution_setPreference is not available in the loaded "
                 "NeuronAdapter; keeping compiled preference",
                 next_preference);
    }
  }

  uint8_t next_boost = kDefaultBoostHint;
  bool next_has_boost = false;
  int32_t boost_hint = kDefaultBoostHint;
  status = LrtGetMediatekOptionsBoostHint(mediatek_opts.get(), &boost_hint);
  if (status == kLiteRtStatusOk) {
    next_boost = static_cast<uint8_t>(boost_hint);
    next_has_boost = true;
  } else if (status != kLiteRtStatusErrorNotFound) {
    return Error(status, "Failed to get MediaTek boost hint");
  }

  last_options_payload_.assign(payload_view.data(), payload_view.size());
  has_last_options_payload_ = true;
  target_preference_ = next_preference;
  target_boost_ = next_boost;
  has_target_boost_ = next_has_boost;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::ApplyExecutionOptions() {
  const auto& api = neuron_adapter_api_.api();
  const bool pref_changed = (api.execution_set_preference != nullptr &&
                             target_preference_ != kUnsetPreference &&
                             target_preference_ != applied_preference_);

  uint8_t desired_boost = target_boost_;
  if (use_alternate_boost_war_) {
    desired_boost = (applied_boost_ == target_boost_)
                        ? AlternateBoostHint(target_boost_)
                        : target_boost_;
  }
  const bool need_set_boost = use_alternate_boost_war_ ||
                              desired_boost != applied_boost_ ||
                              (pref_changed && has_target_boost_);

  if (!pref_changed && !need_set_boost) {
    return {};
  }

  if (pref_changed) {
    // Call before execution_set_boost_hint so an explicit boost_hint always
    // takes precedence if an adapter version adjusts boost on preference
    // updates.
    if (api.execution_set_preference(execution_, target_preference_) ==
        NEURON_NO_ERROR) {
      if (!use_alternate_boost_war_) {
        LITERT_LOG(LITERT_INFO,
                   "Updated MediaTek execution preference: %d -> %d",
                   applied_preference_, target_preference_);
      }
      applied_preference_ = target_preference_;
      has_qos_changed_ = true;
    } else {
      LITERT_LOG(LITERT_WARNING,
                 "NeuronExecution_setPreference(%d) failed; keeping previous "
                 "preference (%d)",
                 target_preference_, applied_preference_);
      applied_preference_ = target_preference_;
    }
  }

  if (need_set_boost) {
    if (api.execution_set_boost_hint(execution_, desired_boost) !=
        NEURON_NO_ERROR) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to set execution boost hint");
    }
    if (!use_alternate_boost_war_ && desired_boost != applied_boost_) {
      LITERT_LOG(LITERT_INFO, "Updated MediaTek execution boost hint: %u -> %u",
                 static_cast<unsigned>(applied_boost_),
                 static_cast<unsigned>(desired_boost));
    }
    applied_boost_ = desired_boost;
    has_qos_changed_ = true;
  }

  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::Invoke() {
  LITERT_RETURN_IF_ERROR(ApplyExecutionOptions());
  int status = neuron_adapter_api_.api().execution_compute(execution_);
  if (status == NEURON_OP_FAILED && has_qos_changed_ &&
      !use_alternate_boost_war_) {
    // On older retail libapuwareapusys_v2.mtk.so builds, changing runtime QoS
    // options leaves a stale session-scoped ext_id that fails subsequent
    // computes with NEURON_OP_FAILED (b/574537353). Latch MTK's alternating
    // boost-hint workaround and retry once so fixed builds incur zero overhead.
    LITERT_LOG(LITERT_WARNING,
               "NeuronExecution_compute returned NEURON_OP_FAILED after "
               "runtime option change (stale apuware ext_id cache, "
               "b/574537353); enabling alternating boost hint workaround and "
               "retrying");
    use_alternate_boost_war_ = true;
    LITERT_RETURN_IF_ERROR(ApplyExecutionOptions());
    status = neuron_adapter_api_.api().execution_compute(execution_);
  }
  if (status != NEURON_NO_ERROR) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to execute network");
  }
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::SetSchedulingInfo(
    const LiteRtSchedulingInfo* scheduling_info) {
  if (scheduling_info == nullptr) {
    scheduling_info_ = std::nullopt;
    return {};
  }
  scheduling_info_ = *scheduling_info;
  if (scheduling_info_.has_value() &&
      neuron_adapter_api_.api().execution_set_config) {
    if (neuron_adapter_api_.api().execution_set_config(
            execution_, litert::mediatek::NEURON_EXECUTION_CONFIG_ORIGINAL_UID,
            &scheduling_info_->original_uid,
            sizeof(int32_t)) != NEURON_NO_ERROR) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Failed to set execution config: uid");
    }
    if (neuron_adapter_api_.api().execution_set_config(
            execution_, litert::mediatek::NEURON_EXECUTION_CONFIG_JOB_PRIORITY,
            &scheduling_info_->job_priority,
            sizeof(int32_t)) != NEURON_NO_ERROR) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "Failed to set execution config: priority");
    }
  }
  return {};
}
