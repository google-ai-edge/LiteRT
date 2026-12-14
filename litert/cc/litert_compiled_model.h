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

#ifndef ODML_LITERT_LITERT_CC_LITERT_COMPILED_MODEL_H_
#define ODML_LITERT_LITERT_CC_LITERT_COMPILED_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/internal/litert_consts.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_model_types.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_tensor_buffer_types.h"

namespace mediapipe {
class InferenceRunnerLiteRt;
}  // namespace mediapipe

/// @file
/// @brief Defines the C++ wrapper for a compiled LiteRT model, providing a
/// high-level inference API.

namespace mediapipe {
class InferenceRunnerLiteRt;
}  // namespace mediapipe

namespace litert {

class Model;

namespace benchmark {
class BenchmarkLiteRtModel;
}  // namespace benchmark

namespace compiled_model_wrapper {
class CompiledModelWrapper;
}  // namespace compiled_model_wrapper

namespace lm {
class EmbeddingLookupText;
class EndOfMultiModalEmbedding;
class FrontendModelWrapper;
class AudioLiteRtCompiledModelExecutor;
class LlmLiteRtNpuCompiledModelExecutor;
class VisionLiteRtCompiledModelExecutor;
class LlmLiteRtCompiledModelExecutorDynamic;
class LlmLiteRtCompiledModelExecutorStatic;
class LlmLiteRtCompiledModelExecutorBase;
class LlmLiteRtMtpDrafter;
// copybara:uncomment_begin(internal)
// class DiffusionLlmLiteRtCompiledModelExecutor;
// class SelfConditioningHandler;
// copybara:uncomment_end
}  // namespace lm

namespace internal::compiled_model_detail {

inline Expected<TensorBufferRequirements> ToTensorBufferRequirements(
    const internal::EnvironmentHolder& env,
    const LiteRtTensorBufferRequirements litert_requirements) {
  int num_types;
  LITERT_RETURN_IF_ERROR(
      env.runtime->GetNumTensorBufferRequirementsSupportedBufferTypes(
          litert_requirements, &num_types));
  std::vector<TensorBufferType> supported_types;
  supported_types.reserve(num_types);
  for (int i = 0; i < num_types; ++i) {
    LiteRtTensorBufferType type;
    LITERT_RETURN_IF_ERROR(
        env.runtime->GetTensorBufferRequirementsSupportedTensorBufferType(
            litert_requirements, i, &type));
    supported_types.push_back(static_cast<TensorBufferType>(type));
  }

  size_t buffer_size;
  LITERT_RETURN_IF_ERROR(env.runtime->GetTensorBufferRequirementsBufferSize(
      litert_requirements, &buffer_size));

  size_t alignment;
  LITERT_RETURN_IF_ERROR(env.runtime->GetTensorBufferRequirementsAlignment(
      litert_requirements, &alignment));

  int num_strides;
  const uint32_t* strides_ptr;
  LITERT_RETURN_IF_ERROR(env.runtime->GetTensorBufferRequirementsStrides(
      litert_requirements, &num_strides, &strides_ptr));
  std::vector<uint32_t> strides;
  if (num_strides > 0 && strides_ptr != nullptr) {
    strides.assign(strides_ptr, strides_ptr + num_strides);
  }

  if (num_strides == 0 || strides[0] == 0) {
    return TensorBufferRequirements::CreateWithAlignment(
        internal::MakeLiteRtConstSpan(supported_types), buffer_size, alignment);
  }
  return TensorBufferRequirements::CreateWithAlignment(
      internal::MakeLiteRtConstSpan(supported_types), buffer_size, alignment,
      internal::MakeLiteRtConstSpan(strides));
}

inline bool HasDynamicDimensions(const Layout& layout) {
  for (auto dim : layout.Dimensions()) {
    if (dim <= 0) {
      return true;
    }
  }
  return false;
}

inline StringView FetchTensorName(const internal::EnvironmentHolder& env,
                                  LiteRtTensor tensor) {
  const char* name;
  LITERT_ABORT_IF_ERROR(env.runtime->GetTensorName(tensor, &name));
  return name;
}

inline std::uint32_t FetchTensorIndex(const internal::EnvironmentHolder& env,
                                      LiteRtTensor tensor) {
  std::uint32_t index;
  LITERT_ABORT_IF_ERROR(env.runtime->GetTensorIndex(tensor, &index));
  return index;
}

inline LiteRtTensorTypeId FetchTensorTypeId(
    const internal::EnvironmentHolder& env, LiteRtTensor tensor) {
  LiteRtTensorTypeId type_id;
  LITERT_ABORT_IF_ERROR(env.runtime->GetTensorTypeId(tensor, &type_id));
  return type_id;
}

inline std::variant<LiteRtUnrankedTensorType, litert::RankedTensorType>
FetchTensorType(const internal::EnvironmentHolder& env, LiteRtTensor tensor,
                LiteRtTensorTypeId type_id) {
  if (type_id == kLiteRtRankedTensorType) {
    LiteRtRankedTensorType ranked_tensor_type;
    LITERT_ABORT_IF_ERROR(
        env.runtime->GetRankedTensorType(tensor, &ranked_tensor_type));
    return litert::RankedTensorType(ranked_tensor_type);
  } else {
    LiteRtUnrankedTensorType unranked_tensor_type;
    LITERT_ABORT_IF_ERROR(
        env.runtime->GetUnrankedTensorType(tensor, &unranked_tensor_type));
    return unranked_tensor_type;
  }
}

inline QuantizationTypeId FetchTensorQuantizationTypeId(
    const internal::EnvironmentHolder& env, LiteRtTensor tensor) {
  LiteRtQuantizationTypeId quantization_type_id;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetQuantizationTypeId(tensor, &quantization_type_id));
  return static_cast<QuantizationTypeId>(quantization_type_id);
}

inline QuantizationPerTensor FetchTensorQuantizationPerTensor(
    const internal::EnvironmentHolder& env, LiteRtTensor tensor) {
  if (FetchTensorQuantizationTypeId(env, tensor) !=
      QuantizationTypeId::PerTensor) {
    return {};
  }
  QuantizationPerTensor per_tensor_quantization;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetPerTensorQuantization(tensor, &per_tensor_quantization));
  return per_tensor_quantization;
}

inline QuantizationPerChannel FetchTensorQuantizationPerChannel(
    const internal::EnvironmentHolder& env, LiteRtTensor tensor) {
  if (FetchTensorQuantizationTypeId(env, tensor) !=
      QuantizationTypeId::PerChannel) {
    return {};
  }
  QuantizationPerChannel per_channel_quantization;
  LITERT_ABORT_IF_ERROR(env.runtime->GetPerChannelQuantization(
      tensor, &per_channel_quantization));
  return per_channel_quantization;
}

inline QuantizationBlockWise FetchTensorQuantizationBlockWise(
    const internal::EnvironmentHolder& env, LiteRtTensor tensor) {
  if (FetchTensorQuantizationTypeId(env, tensor) !=
      QuantizationTypeId::BlockWise) {
    return {};
  }
  QuantizationBlockWise block_wise_quantization;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetBlockWiseQuantization(tensor, &block_wise_quantization));
  return block_wise_quantization;
}

inline StringView FetchSignatureKey(const internal::EnvironmentHolder& env,
                                    LiteRtSignature signature) {
  const char* key;
  LITERT_ABORT_IF_ERROR(env.runtime->GetSignatureKey(signature, &key));
  return key;
}

inline std::vector<StringView> FetchSignatureInputNames(
    const internal::EnvironmentHolder& env, LiteRtSignature signature) {
  LiteRtParamIndex num_inputs;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetNumSignatureInputs(signature, &num_inputs));
  std::vector<StringView> input_names;
  input_names.reserve(num_inputs);
  for (int i = 0; i < num_inputs; ++i) {
    const char* name;
    LITERT_ABORT_IF_ERROR(
        env.runtime->GetSignatureInputName(signature, i, &name));
    input_names.push_back(name);
  }
  return input_names;
}

inline std::vector<StringView> FetchSignatureOutputNames(
    const internal::EnvironmentHolder& env, LiteRtSignature signature) {
  LiteRtParamIndex num_outputs;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetNumSignatureOutputs(signature, &num_outputs));
  std::vector<StringView> output_names;
  output_names.reserve(num_outputs);
  for (int i = 0; i < num_outputs; ++i) {
    const char* name;
    LITERT_ABORT_IF_ERROR(
        env.runtime->GetSignatureOutputName(signature, i, &name));
    output_names.push_back(name);
  }
  return output_names;
}

inline std::vector<std::unique_ptr<SimpleTensor>> FetchSignatureInputTensors(
    const internal::EnvironmentHolder& env, LiteRtSignature signature) {
  LiteRtParamIndex num_inputs;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetNumSignatureInputs(signature, &num_inputs));
  std::vector<std::unique_ptr<SimpleTensor>> input_tensors;
  input_tensors.reserve(num_inputs);
  for (int i = 0; i < num_inputs; ++i) {
    LiteRtTensor tensor;
    LITERT_ABORT_IF_ERROR(
        env.runtime->GetSignatureInputTensorByIndex(signature, i, &tensor));
    input_tensors.push_back(std::make_unique<SimpleTensor>(
        FetchTensorIndex(env, tensor), FetchTensorName(env, tensor),
        FetchTensorTypeId(env, tensor),
        FetchTensorType(env, tensor, FetchTensorTypeId(env, tensor)),
        FetchTensorQuantizationTypeId(env, tensor),
        FetchTensorQuantizationPerTensor(env, tensor),
        FetchTensorQuantizationPerChannel(env, tensor),
        FetchTensorQuantizationBlockWise(env, tensor)));
  }
  return input_tensors;
}

inline std::vector<std::unique_ptr<SimpleTensor>> FetchSignatureOutputTensors(
    const internal::EnvironmentHolder& env, LiteRtSignature signature) {
  LiteRtParamIndex num_outputs;
  LITERT_ABORT_IF_ERROR(
      env.runtime->GetNumSignatureOutputs(signature, &num_outputs));
  std::vector<std::unique_ptr<SimpleTensor>> output_tensors;
  output_tensors.reserve(num_outputs);
  for (int i = 0; i < num_outputs; ++i) {
    LiteRtTensor tensor;
    LITERT_ABORT_IF_ERROR(
        env.runtime->GetSignatureOutputTensorByIndex(signature, i, &tensor));
    output_tensors.push_back(std::make_unique<SimpleTensor>(
        FetchTensorIndex(env, tensor), FetchTensorName(env, tensor),
        FetchTensorTypeId(env, tensor),
        FetchTensorType(env, tensor, FetchTensorTypeId(env, tensor)),
        FetchTensorQuantizationTypeId(env, tensor),
        FetchTensorQuantizationPerTensor(env, tensor),
        FetchTensorQuantizationPerChannel(env, tensor),
        FetchTensorQuantizationBlockWise(env, tensor)));
  }
  return output_tensors;
}

inline Expected<RankedTensorType> FetchSignatureInputTensorTypeByIndex(
    const internal::EnvironmentHolder& env, LiteRtSignature signature,
    LiteRtParamIndex input_index) {
  LiteRtTensor tensor;
  LITERT_RETURN_IF_ERROR(env.runtime->GetSignatureInputTensorByIndex(
      signature, input_index, &tensor));
  LiteRtTensorTypeId type_id;
  LITERT_RETURN_IF_ERROR(env.runtime->GetTensorTypeId(tensor, &type_id));
  if (type_id != kLiteRtRankedTensorType) {
    return Error(Status::kErrorInvalidArgument,
                 "Expected a ranked input tensor");
  }
  LiteRtRankedTensorType tensor_type;
  LITERT_RETURN_IF_ERROR(
      env.runtime->GetRankedTensorType(tensor, &tensor_type));
  return RankedTensorType(tensor_type);
}

inline Expected<RankedTensorType> FetchSignatureOutputTensorTypeByIndex(
    const internal::EnvironmentHolder& env, LiteRtSignature signature,
    LiteRtParamIndex output_index) {
  LiteRtTensor tensor;
  LITERT_RETURN_IF_ERROR(env.runtime->GetSignatureOutputTensorByIndex(
      signature, output_index, &tensor));
  LiteRtTensorTypeId type_id;
  LITERT_RETURN_IF_ERROR(env.runtime->GetTensorTypeId(tensor, &type_id));
  if (type_id != kLiteRtRankedTensorType) {
    return Error(Status::kErrorInvalidArgument,
                 "Expected a ranked output tensor");
  }
  LiteRtRankedTensorType tensor_type;
  LITERT_RETURN_IF_ERROR(
      env.runtime->GetRankedTensorType(tensor, &tensor_type));
  return RankedTensorType(tensor_type);
}

}  // namespace internal::compiled_model_detail

/// @brief A high-level inference API for LiteRT.
///
/// The `CompiledModel` is created by providing a model with compilation
/// options. Internally, it instantiates a runtime and applies delegates mapped
/// to the compilation options. It supports querying buffer requirements to
/// create input/output `TensorBuffer`s and invoking the model with them.
///
/// @par Example User Flow:
/// 1. Create a `CompiledModel`.
/// 2. Query the model's input/output requirements.
/// 3. Create input/output `TensorBuffer`s.
/// 4. Fill the input `TensorBuffer`s with input data.
/// 5. Invoke the model with the input/output `TensorBuffer`s.
/// 6. Evaluate the output `TensorBuffer`s.
class CompiledModel : public internal::BaseHandle<LiteRtCompiledModel> {
 public:
  friend class ::mediapipe::InferenceRunnerLiteRt;
  friend class benchmark::BenchmarkLiteRtModel;
  friend class compiled_model_wrapper::CompiledModelWrapper;
  friend class lm::AudioLiteRtCompiledModelExecutor;
  friend class lm::EmbeddingLookupText;
  friend class lm::EndOfMultiModalEmbedding;
  friend class lm::FrontendModelWrapper;
  friend class lm::LlmLiteRtCompiledModelExecutorBase;
  friend class lm::LlmLiteRtCompiledModelExecutorDynamic;
  friend class lm::LlmLiteRtCompiledModelExecutorStatic;
  friend class lm::LlmLiteRtNpuCompiledModelExecutor;
  friend class lm::VisionLiteRtCompiledModelExecutor;
  friend class lm::LlmLiteRtMtpDrafter;
  // copybara:uncomment_begin(internal)
  // friend class lm::DiffusionLlmLiteRtCompiledModelExecutor;
  // friend class lm::SelfConditioningHandler;
  // copybara:uncomment_end

  // TODO(b/478306820): Remove the default constructor.
  [[deprecated("Do NOT use the default constructor.")]]
  CompiledModel() = default;
  CompiledModel(const CompiledModel&) = delete;
  CompiledModel& operator=(const CompiledModel&) = delete;
  CompiledModel(CompiledModel&&) noexcept = default;
  CompiledModel& operator=(CompiledModel&&) noexcept = default;

  ~CompiledModel() {
    // The compiled runtime handle may retain references into its source model.
    // Destroy it in the destructor body so model_ remains alive until after the
    // runtime releases those references. Member destruction runs after this
    // body; the BaseHandle destructor then sees a released null handle.
    if (IsOwned() && Get() != nullptr) {
      auto deleter = GetDeleter();
      LiteRtCompiledModel compiled_model = Release();
      deleter(compiled_model);
    }
  }

  /// @brief Creates a `CompiledModel` from a TFLite file.
  ///
  /// The model is loaded into memory, and the caller takes ownership of the
  /// returned `CompiledModel` object. The caller should keep the model alive
  /// until the `CompiledModel` is destroyed. The provided `compilation_options`
  /// are used for model compilation, and `hardware_accelerators` is used to
  /// select the accelerator, regardless of whether the model is AOT or JIT
  /// compiled.
  ///
  /// @note The provided environment must outlive the compiled model and any
  /// executions running on it.
  /// @note Even if the model is fully AOT-compiled for an NPU, you must
  /// specify the NPU accelerator in `hardware_accelerators` to use it
  /// properly.
  static Expected<CompiledModel> Create(const litert::Environment& env,
                                        const std::string& model_filename,
                                        Options& compilation_options) {
    auto env_holder = env.GetHolder();
    LITERT_ASSIGN_OR_RETURN(auto owned_options,
                            BuildOptions(compilation_options, env_holder));
    LiteRtModel litert_model;
    if (auto status = env_holder.runtime->CreateModelFromFile(
            env_holder.handle, model_filename.c_str(), &litert_model);
        status != kLiteRtStatusOk) {
      return Unexpected(ToStatus(status), "Failed to load model from file");
    }
    LiteRtCompiledModel compiled_model;
    if (auto res = env_holder.runtime->CreateCompiledModel(
            env_holder.handle, litert_model, owned_options.get(),
            &compiled_model);
        res != kLiteRtStatusOk) {
      env_holder.runtime->DestroyModel(litert_model);
      return Unexpected(ToStatus(res), "Failed to compile model");
    }
    return CompiledModel(env_holder, litert_model,
                         /*model_owned=*/OwnHandle::kYes, compiled_model,
                         /*owned=*/OwnHandle::kYes, std::move(owned_options));
  }

  /// @brief An overload of `Create` that takes a buffer reference to the model
  /// instead of a filename.
  static Expected<CompiledModel> Create(const litert::Environment& env,
                                        BufferRef<uint8_t> model_buffer,
                                        Options& compilation_options) {
    auto env_holder = env.GetHolder();
    LITERT_ASSIGN_OR_RETURN(
        auto owned_options,
        BuildOptions(std::move(compilation_options), env.GetHolder()));
    LiteRtModel litert_model;
    if (auto status = env_holder.runtime->CreateModelFromBuffer(
            env_holder.handle, model_buffer.Data(), model_buffer.Size(),
            &litert_model);
        status != kLiteRtStatusOk) {
      return Unexpected(ToStatus(status), "Failed to load model from buffer");
    }
    LiteRtCompiledModel compiled_model;
    if (auto res = env_holder.runtime->CreateCompiledModel(
            env_holder.handle, litert_model, owned_options.get(),
            &compiled_model);
        res != kLiteRtStatusOk) {
      env_holder.runtime->DestroyModel(litert_model);
      return Unexpected(ToStatus(res), "Failed to compile model");
    }
    return CompiledModel(env_holder, litert_model,
                         /*model_owned=*/OwnHandle::kYes, compiled_model,
                         /*owned=*/OwnHandle::kYes, std::move(owned_options));
  }

  /// @brief A simplified version of `Create` that uses default compilation
  /// options.
  ///
  /// The provided hardware accelerator is used to select the target
  /// accelerator.
  /// @note This should be specified for both JIT and AOT compiled models.
  static Expected<CompiledModel> Create(
      const litert::Environment& env, const std::string& model_filename,
      litert::HwAccelerators hardware_accelerators) {
    LITERT_ASSIGN_OR_RETURN(auto compilation_options, Options::Create());
    compilation_options.SetHardwareAccelerators(hardware_accelerators);
    return Create(env, model_filename, compilation_options);
  }

  /// @brief An overload of `Create` that takes a buffer reference to the model
  /// instead of a filename.
  static Expected<CompiledModel> Create(
      const litert::Environment& env, BufferRef<uint8_t> model_buffer,
      litert::HwAccelerators hardware_accelerators) {
    LITERT_ASSIGN_OR_RETURN(auto compilation_options, Options::Create());
    compilation_options.SetHardwareAccelerators(
        static_cast<HwAccelerators>(hardware_accelerators));
    return Create(env, model_buffer, compilation_options);
  }

  /// @brief Gets input buffer requirements for the given signature and input
  /// name.
  Expected<TensorBufferRequirements> GetInputBufferRequirements(
      StringView signature_name, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return GetInputBufferRequirements(signature_index, input_name);
  }

  /// @brief Returns the buffer requirements for the n-th input tensor.
  ///
  /// The returned `TensorBufferRequirements` is used to create the input
  /// tensor buffer.
  Expected<TensorBufferRequirements> GetInputBufferRequirements(
      size_t signature_index, size_t input_index) const {
    LiteRtTensorBufferRequirements buffer_requirements;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetCompiledModelInputBufferRequirements(
            Get(), signature_index, input_index, &buffer_requirements));
    return internal::compiled_model_detail::ToTensorBufferRequirements(
        env_, buffer_requirements);
  }

  /// @brief An overload of `GetInputBufferRequirements` that takes an input
  /// tensor name.
  Expected<TensorBufferRequirements> GetInputBufferRequirements(
      size_t signature_index, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(size_t input_index,
                            FindInputIndex(signature_index, input_name));
    return GetInputBufferRequirements(signature_index, input_index);
  }

  /// @brief Gets input buffer requirements of the default signature for the
  /// n-th input tensor.
  Expected<TensorBufferRequirements> GetInputBufferRequirements(
      size_t input_index) const {
    return GetInputBufferRequirements(/*signature_index=*/0, input_index);
  }

  /// @brief Gets input buffer requirements of the default signature for a given
  /// input name.
  Expected<TensorBufferRequirements> GetInputBufferRequirements(
      StringView input_name) const {
    return GetInputBufferRequirements(/*signature_index=*/0, input_name);
  }

  /// @brief Gets output buffer requirements for the given signature and output
  /// name.
  Expected<TensorBufferRequirements> GetOutputBufferRequirements(
      StringView signature_name, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return GetOutputBufferRequirements(signature_index, output_name);
  }

  /// @brief Returns the layout of the given input tensor.
  ///
  /// This reflects the most recent shape requested via `ResizeInputTensor` or
  /// automatic resize during execution.
  Expected<Layout> GetInputTensorLayout(size_t signature_index,
                                        size_t input_index) const {
    LiteRtLayout input_layout;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetCompiledModelInputTensorLayout(
        Get(), signature_index, input_index, &input_layout));
    return Layout(input_layout);
  }

  /// @brief Returns the layouts of all output tensors for a given signature
  /// index.
  ///
  /// If `update_allocation` is `true`, the tensor allocations will be updated
  /// to the current state of the compiled model.
  Expected<std::vector<Layout>> GetOutputTensorLayouts(
      size_t signature_index, bool update_allocation = false) const {
    // get num tensors here
    LITERT_ASSIGN_OR_RETURN(auto output_names,
                            GetSignatureOutputNames(signature_index));
    int num_tensors = output_names.size();
    std::vector<LiteRtLayout> litert_layout_vector(num_tensors);
    LITERT_RETURN_IF_ERROR(env_.runtime->GetCompiledModelOutputTensorLayouts(
        Get(), signature_index, num_tensors, litert_layout_vector.data(),
        update_allocation));

    // apply Layout() to each element within the litert_layout_vector
    std::vector<Layout> layout_vector;
    layout_vector.reserve(num_tensors);
    for (int i = 0; i < num_tensors; ++i) {
      layout_vector.push_back(Layout(litert_layout_vector[i]));
    }

    return layout_vector;
  }

  /// @brief Returns the buffer requirements for the given output tensor.
  ///
  /// The returned `TensorBufferRequirements` is used to create the output
  /// tensor buffer.
  Expected<TensorBufferRequirements> GetOutputBufferRequirements(
      size_t signature_index, size_t output_index) const {
    LiteRtTensorBufferRequirements buffer_requirements;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetCompiledModelOutputBufferRequirements(
            Get(), signature_index, output_index, &buffer_requirements));
    return internal::compiled_model_detail::ToTensorBufferRequirements(
        env_, buffer_requirements);
  }

  /// @brief An overload of `GetOutputBufferRequirements` that takes an output
  /// tensor name.
  Expected<TensorBufferRequirements> GetOutputBufferRequirements(
      size_t signature_index, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(size_t output_index,
                            FindOutputIndex(signature_index, output_name));
    return GetOutputBufferRequirements(signature_index, output_index);
  }

  /// @brief Gets input buffer requirements of the default signature for the
  /// n-th input tensor.
  Expected<TensorBufferRequirements> GetOutputBufferRequirements(
      size_t output_index) const {
    return GetOutputBufferRequirements(/*signature_index=*/0, output_index);
  }

  /// @brief Gets input buffer requirements of the default signature for a given
  /// input name.
  Expected<TensorBufferRequirements> GetOutputBufferRequirements(
      StringView output_name) const {
    return GetOutputBufferRequirements(/*signature_index=*/0, output_name);
  }

  /// @brief Creates an input tensor buffer for the given signature and input
  /// name.
  Expected<TensorBuffer> CreateInputBuffer(StringView signature_name,
                                           StringView input_name) const {
    return CreateInputOutputBuffer(signature_name, input_name,
                                   /*is_input=*/true);
  }

  /// @brief Creates an input tensor buffer for the default signature and a
  /// given input name.
  Expected<TensorBuffer> CreateInputBuffer(StringView input_name) const {
    return CreateInputOutputBuffer(/*signature_index=*/0, input_name,
                                   /*is_input=*/true);
  }

  /// @brief Creates an output tensor buffer for the given signature and output
  /// name.
  Expected<TensorBuffer> CreateOutputBuffer(StringView signature_name,
                                            StringView output_name) const {
    return CreateInputOutputBuffer(signature_name, output_name,
                                   /*is_input=*/false);
  }

  /// @brief Creates an output tensor buffer for the default signature and a
  /// given output name.
  Expected<TensorBuffer> CreateOutputBuffer(StringView output_name) const {
    return CreateInputOutputBuffer(/*signature_index=*/0, output_name,
                                   /*is_input=*/false);
  }

  /// @brief A helper function to create input tensor buffers for a given
  /// signature.
  ///
  /// It uses `BufferRequirements` and `RankedTensorType` to create the input
  /// tensor buffers.
  Expected<std::vector<TensorBuffer>> CreateInputBuffers(
      StringView signature_name) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return CreateInputOutputBuffers(signature_index, /*is_input=*/true);
  }

  /// @brief A helper function to create input tensor buffers for a given
  /// signature.
  ///
  /// It uses `BufferRequirements` and `RankedTensorType` to create the input
  /// tensor buffers.
  Expected<std::vector<TensorBuffer>> CreateInputBuffers(
      size_t signature_index) const {
    return CreateInputOutputBuffers(signature_index, /*is_input=*/true);
  }

  /// @brief A helper function to create input tensor buffers for the default
  /// signature.
  ///
  /// It uses `BufferRequirements` and `RankedTensorType` to create the input
  /// tensor buffers.
  Expected<std::vector<TensorBuffer>> CreateInputBuffers() const {
    return CreateInputOutputBuffers(/*signature_index=*/0, /*is_input=*/true);
  }

  /// @brief A helper function to create output tensor buffers for a given
  /// signature.
  ///
  /// It uses `BufferRequirements` and `RankedTensorType` to create the output
  /// tensor buffers.
  Expected<std::vector<TensorBuffer>> CreateOutputBuffers(
      StringView signature_name) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return CreateOutputBuffers(signature_index);
  }

  /// @brief A helper function to create output tensor buffers for a given
  /// signature.
  ///
  /// It uses `BufferRequirements` and `RankedTensorType` to create the output
  /// tensor buffers.
  Expected<std::vector<TensorBuffer>> CreateOutputBuffers(
      size_t signature_index) const {
    return CreateInputOutputBuffers(signature_index, /*is_input=*/false);
  }

  /// @brief A helper function to create output tensor buffers for the default
  /// signature.
  ///
  /// It uses `BufferRequirements` and `RankedTensorType` to create the output
  /// tensor buffers.
  Expected<std::vector<TensorBuffer>> CreateOutputBuffers() const {
    return CreateInputOutputBuffers(/*signature_index=*/0, /*is_input=*/false);
  }

  /// @brief Sets model-level default scheduling info.
  Expected<void> SetSchedulingInfo(
      const LiteRtSchedulingInfo& scheduling_info) const {
    auto status =
        env_.runtime->CompiledModelSetSchedulingInfo(Get(), &scheduling_info);
    if (status != kLiteRtStatusOk) {
      return Unexpected(ToStatus(status), "Failed to set scheduling info");
    }
    return {};
  }

  /// @brief Clears model-level default scheduling info.
  Expected<void> ClearSchedulingInfo() const {
    auto status = env_.runtime->CompiledModelSetSchedulingInfo(Get(), nullptr);
    if (status != kLiteRtStatusOk) {
      return Unexpected(ToStatus(status), "Failed to clear scheduling info");
    }
    return {};
  }

  /// @brief Runs the model for a given signature index synchronously with the
  /// provided input/output `TensorBuffer`s.
  Expected<void> Run(size_t signature_index,
                     Span<const TensorBuffer> input_buffers,
                     Span<const TensorBuffer> output_buffers) const {
    bool async = false;
    return RunHelper(signature_index, input_buffers, output_buffers, async);
  }

  /// @brief Runs the model for the default signature synchronously with the
  /// provided input/output `TensorBuffer`s.
  Expected<void> Run(Span<const TensorBuffer> input_buffers,
                     Span<const TensorBuffer> output_buffers) const {
    bool async = false;
    return RunHelper(/*signature_index=*/0, input_buffers, output_buffers,
                     async);
  }

  /// @brief Runs with per-run options for a given signature index.
  Expected<void> Run(size_t signature_index,
                     Span<const TensorBuffer> input_buffers,
                     Span<const TensorBuffer> output_buffers,
                     Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options, BuildOptions(*run_options, env_));
      options_handle = owned_options.get();
    }
    bool async = false;
    return RunHelper(signature_index, input_buffers, output_buffers, async,
                     options_handle, nullptr);
  }

  /// @brief Runs with per-request scheduling info for a given signature index.
  Expected<void> Run(size_t signature_index,
                     Span<const TensorBuffer> input_buffers,
                     Span<const TensorBuffer> output_buffers,
                     const LiteRtSchedulingInfo& scheduling_info) const {
    bool async = false;
    return RunHelper(signature_index, input_buffers, output_buffers, async,
                     nullptr, &scheduling_info);
  }

  /// @brief Runs default signature with per-run options.
  Expected<void> Run(Span<const TensorBuffer> input_buffers,
                     Span<const TensorBuffer> output_buffers,
                     Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options,
                              BuildOptions(std::move(*run_options), env_));
      options_handle = owned_options.get();
    }
    bool async = false;
    return RunHelper(/*signature_index=*/0, input_buffers, output_buffers,
                     async, options_handle, nullptr);
  }

  /// @brief Runs default signature with per-request scheduling info.
  Expected<void> Run(Span<const TensorBuffer> input_buffers,
                     Span<const TensorBuffer> output_buffers,
                     const LiteRtSchedulingInfo& scheduling_info) const {
    bool async = false;
    return RunHelper(/*signature_index=*/0, input_buffers, output_buffers,
                     async, nullptr, &scheduling_info);
  }

  /// @brief Runs the model for a given signature index asynchronously, if
  /// possible, with the provided input/output `TensorBuffer`s.
  ///
  /// If asynchronous execution is possible, `async` will be set to `true`;
  /// otherwise, the function runs the model synchronously.
  Expected<void> RunAsync(size_t signature_index,
                          const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async) const {
    async = true;
    return RunHelper(signature_index, input_buffers, output_buffers, async);
  }

  /// @brief Runs the model for the default signature asynchronously, if
  /// possible, with the provided input/output `TensorBuffer`s.
  ///
  /// If asynchronous execution is possible, `async` will be set to `true`;
  /// otherwise, the function runs the model synchronously.
  Expected<void> RunAsync(const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async) const {
    async = true;
    return RunHelper(/*signature_index=*/0, input_buffers, output_buffers,
                     async);
  }

  /// @brief Runs asynchronously with per-run options for a given signature.
  Expected<void> RunAsync(size_t signature_index,
                          const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async, Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options, BuildOptions(*run_options, env_));
      options_handle = owned_options.get();
    }
    async = true;
    return RunHelper(signature_index, input_buffers, output_buffers, async,
                     options_handle, nullptr);
  }

  /// @brief Runs asynchronously with per-request scheduling info for a given
  /// signature.
  Expected<void> RunAsync(size_t signature_index,
                          const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async,
                          const LiteRtSchedulingInfo& scheduling_info) const {
    async = true;
    return RunHelper(signature_index, input_buffers, output_buffers, async,
                     nullptr, &scheduling_info);
  }

  /// @brief Runs default signature asynchronously with per-run options.
  Expected<void> RunAsync(const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async, Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options, BuildOptions(*run_options, env_));
      options_handle = owned_options.get();
    }
    async = true;
    return RunHelper(/*signature_index=*/0, input_buffers, output_buffers,
                     async, options_handle, nullptr);
  }

  /// @brief Runs default signature asynchronously with per-request scheduling
  /// info.
  Expected<void> RunAsync(const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async,
                          const LiteRtSchedulingInfo& scheduling_info) const {
    async = true;
    return RunHelper(/*signature_index=*/0, input_buffers, output_buffers,
                     async, nullptr, &scheduling_info);
  }

  /// @brief Runs the model for a given signature key synchronously with the
  /// provided input/output `TensorBuffer`s.
  Expected<void> Run(StringView signature_key,
                     const std::vector<TensorBuffer>& input_buffers,
                     const std::vector<TensorBuffer>& output_buffers) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_key));
    return Run(signature_index, input_buffers, output_buffers);
  }

  /// @brief Runs by signature key with per-run options.
  Expected<void> Run(StringView signature_key,
                     const std::vector<TensorBuffer>& input_buffers,
                     const std::vector<TensorBuffer>& output_buffers,
                     Options* run_options) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_key));
    return Run(signature_index, input_buffers, output_buffers, run_options);
  }

  /// @brief Runs by signature key with per-request scheduling info.
  Expected<void> Run(StringView signature_key,
                     const std::vector<TensorBuffer>& input_buffers,
                     const std::vector<TensorBuffer>& output_buffers,
                     const LiteRtSchedulingInfo& scheduling_info) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_key));
    return Run(signature_index, input_buffers, output_buffers, scheduling_info);
  }

  /// @brief Runs the model for a given signature key asynchronously, if
  /// possible, with the provided input/output `TensorBuffer`s.
  ///
  /// If asynchronous execution is possible, `async` will be set to `true`;
  /// otherwise, the function runs the model synchronously.
  Expected<void> RunAsync(StringView signature_key,
                          const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async) const {
    async = true;
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_key));
    return RunAsync(signature_index, input_buffers, output_buffers, async);
  }

  /// @brief Runs by signature key asynchronously with per-run options.
  Expected<void> RunAsync(StringView signature_key,
                          const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async, Options* run_options) const {
    async = true;
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_key));
    return RunAsync(signature_index, input_buffers, output_buffers, async,
                    run_options);
  }

  /// @brief Runs by signature key asynchronously with per-request scheduling
  /// info.
  Expected<void> RunAsync(StringView signature_key,
                          const std::vector<TensorBuffer>& input_buffers,
                          const std::vector<TensorBuffer>& output_buffers,
                          bool& async,
                          const LiteRtSchedulingInfo& scheduling_info) const {
    async = true;
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_key));
    return RunAsync(signature_index, input_buffers, output_buffers, async,
                    scheduling_info);
  }

  /// @brief Runs the model for a given signature key synchronously with the
  /// provided input/output `TensorBuffer` map.
  ///
  /// If you have bound the input with external buffers through `Options`, you
  /// can skip providing those input buffers in the map.
  Expected<void> Run(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map) const {
    bool async = false;
    return RunMapHelper(signature_key, input_map, output_map, async);
  }

  /// @brief Runs by signature key with per-run options using named maps.
  Expected<void> Run(StringView signature_key,
                     const FlatHashMap<StringView, TensorBuffer>& input_map,
                     const FlatHashMap<StringView, TensorBuffer>& output_map,
                     Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options, BuildOptions(*run_options, env_));
      options_handle = owned_options.get();
    }
    bool async = false;
    return RunMapHelper(signature_key, input_map, output_map, async,
                        options_handle, nullptr);
  }

  /// @brief Runs by signature key with per-request scheduling info using named
  /// maps.
  Expected<void> Run(StringView signature_key,
                     const FlatHashMap<StringView, TensorBuffer>& input_map,
                     const FlatHashMap<StringView, TensorBuffer>& output_map,
                     const LiteRtSchedulingInfo& scheduling_info) const {
    bool async = false;
    return RunMapHelper(signature_key, input_map, output_map, async, nullptr,
                        &scheduling_info);
  }

  /// @brief Runs the model for the default signature synchronously with the
  /// provided input/output `TensorBuffer` map.
  ///
  /// If you have bound the input with external buffers through `Options`, you
  /// can skip providing those input buffers in the map.
  Expected<void> Run(
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map) const {
    bool async = false;
    return RunMapWithIndexHelper(/*signature_index=*/0, input_map, output_map,
                                 async);
  }

  /// @brief Runs default signature with per-run options using named maps.
  Expected<void> Run(const FlatHashMap<StringView, TensorBuffer>& input_map,
                     const FlatHashMap<StringView, TensorBuffer>& output_map,
                     Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options, BuildOptions(*run_options, env_));
      options_handle = owned_options.get();
    }
    bool async = false;
    return RunMapWithIndexHelper(
        /*signature_index=*/0, input_map, output_map, async, options_handle,
        nullptr);
  }

  /// @brief Runs default signature with per-request scheduling info using
  /// named maps.
  Expected<void> Run(const FlatHashMap<StringView, TensorBuffer>& input_map,
                     const FlatHashMap<StringView, TensorBuffer>& output_map,
                     const LiteRtSchedulingInfo& scheduling_info) const {
    bool async = false;
    return RunMapWithIndexHelper(/*signature_index=*/0, input_map, output_map,
                                 async, nullptr, &scheduling_info);
  }

  /// @brief Runs the model for a given signature key asynchronously, if
  /// possible, with the provided input/output `TensorBuffer` map.
  ///
  /// If asynchronous execution is possible, `async` will be set to `true`;
  /// otherwise, the function runs the model synchronously.
  Expected<void> RunAsync(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map,
      bool& async) const {
    async = true;
    return RunMapHelper(signature_key, input_map, output_map, async);
  }

  /// @brief Runs by signature key asynchronously with per-run options using
  /// named maps.
  Expected<void> RunAsync(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map, bool& async,
      Options* run_options) const {
    LiteRtOptions options_handle = nullptr;
    internal::LiteRtOptionsPtr owned_options;

    if (run_options) {
      LITERT_ASSIGN_OR_RETURN(owned_options, BuildOptions(*run_options, env_));
      options_handle = owned_options.get();
    }
    async = true;
    return RunMapHelper(signature_key, input_map, output_map, async,
                        options_handle, nullptr);
  }

  /// @brief Runs by signature key asynchronously with per-request scheduling
  /// info using named maps.
  Expected<void> RunAsync(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map, bool& async,
      const LiteRtSchedulingInfo& scheduling_info) const {
    async = true;
    return RunMapHelper(signature_key, input_map, output_map, async, nullptr,
                        &scheduling_info);
  }

  /// @brief Returns `true` if the compiled model is fully accelerated with the
  /// given hardware accelerators.
  Expected<bool> IsFullyAccelerated() {
    bool fully_accelerated = false;
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelIsFullyAccelerated(
        Get(), &fully_accelerated));
    return fully_accelerated;
  }

  /// @brief Returns `true` if the compiled model is fully accelerated on
  /// non-CPU hardware accelerators (e.g. 100% on GPU or NPU).
  Expected<bool> IsNonCpuFullyAccelerated() {
    bool non_cpu_fully_accelerated = false;
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelIsNonCpuFullyAccelerated(
        Get(), &non_cpu_fully_accelerated));
    return non_cpu_fully_accelerated;
  }

  struct AcceleratorDelegationMetrics {
    // Name of the registered hardware accelerator (e.g. "NpuAccelerator",
    // "LiteRT GPU", "CpuAccelerator").
    std::string accelerator_name;

    // Bitfield of hardware accelerator types supported by this accelerator.
    LiteRtHwAcceleratorSet hardware_type = kLiteRtHwAcceleratorNone;

    // Number of original model operations absorbed/delegated to this
    // accelerator.
    int delegated_node_count = 0;

    // Number of contiguous delegated subgraphs (delegate kernel nodes in the
    // execution plan) created for this accelerator. Multiple original model
    // operations may be fused into a single partition.
    int partition_count = 0;
  };

  struct DelegationMetrics {
    // Total number of operations in the graph across active subgraphs before
    // delegation.
    int total_node_count = 0;

    // Per-accelerator delegation metrics.
    std::vector<AcceleratorDelegationMetrics> accelerators;
  };

  /// @brief Returns delegation metrics (total node count and per-accelerator
  /// delegated node counts and partition counts) for the compiled model.
  Expected<DelegationMetrics> GetDelegationMetrics() const {
    LiteRtDelegationMetricsConst c_metrics = nullptr;
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelGetDelegationMetrics(
        Get(), &c_metrics));
    DelegationMetrics metrics;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetDelegationMetricsTotalNodeCount(
        c_metrics, &metrics.total_node_count));
    LiteRtParamIndex num_accelerators = 0;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetNumDelegationMetricsAccelerators(
        c_metrics, &num_accelerators));
    metrics.accelerators.reserve(num_accelerators);
    for (LiteRtParamIndex i = 0; i < num_accelerators; ++i) {
      LiteRtAcceleratorDelegationMetricsConst c_acc = nullptr;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetDelegationMetricsAccelerator(c_metrics, i, &c_acc));
      const char* name = nullptr;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetAcceleratorDelegationMetricsName(c_acc, &name));
      LiteRtHwAcceleratorSet hardware_type = kLiteRtHwAcceleratorNone;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetAcceleratorDelegationMetricsHardwareType(
              c_acc, &hardware_type));
      int delegated_node_count = 0;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetAcceleratorDelegationMetricsDelegatedNodeCount(
              c_acc, &delegated_node_count));
      int partition_count = 0;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetAcceleratorDelegationMetricsPartitionCount(
              c_acc, &partition_count));
      metrics.accelerators.push_back(AcceleratorDelegationMetrics{
          .accelerator_name = name ? name : "",
          .hardware_type = hardware_type,
          .delegated_node_count = delegated_node_count,
          .partition_count = partition_count,
      });
    }
    return metrics;
  }

  /// @brief Registers `buffer` with the NPU of this compiled model, so that
  /// runs reuse the registration whichever tensors the buffer is bound to.
  ///
  /// Registrations are counted: the buffer stays registered until
  /// `UnregisterBuffer()` is called as many times, or this compiled model is
  /// destroyed. See `LiteRtCompiledModelRegisterTensorBuffer()` for details.
  /// @note Thread safety: this method must not be called concurrently with
  /// other methods on this compiled model (such as `Run()` or `RunAsync()`).
  Expected<void> RegisterBuffer(const TensorBuffer& buffer) const {
    LITERT_RETURN_IF_ERROR(
        env_.runtime->CompiledModelRegisterTensorBuffer(Get(), buffer.Get()));
    return {};
  }

  /// @brief Releases a registration of `buffer` made by `RegisterBuffer()`.
  ///
  /// Once the buffer has been unregistered as many times as it was registered,
  /// it is unregistered from the NPU right away, or once it is no longer bound
  /// to an I/O tensor (from the latest run, until a subsequent run binds a
  /// different buffer to that tensor) nor in use by an in-flight asynchronous
  /// run started by `RunAsync()`. Does nothing if the buffer is not registered.
  /// @note Thread safety: this method must not be called concurrently with
  /// other methods on this compiled model (such as `Run()` or `RunAsync()`).
  Expected<void> UnregisterBuffer(const TensorBuffer& buffer) const {
    LITERT_RETURN_IF_ERROR(
        env_.runtime->CompiledModelUnregisterTensorBuffer(Get(), buffer.Get()));
    return {};
  }

  /// @brief Returns the duration of the last native inference in nanoseconds.
  /// Returns -1 if no inference has been executed yet or if the last inference
  /// failed.
  /// @note When running asynchronously (`async == true`), output buffer
  /// synchronization is bypassed, so the recorded duration reflects the host
  /// dispatch latency rather than the full accelerator completion time.
  Expected<int64_t> LastInferenceDurationNanoseconds() const {
    int64_t duration = -1;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetCompiledModelLastInferenceDuration(Get(), &duration));
    return duration;
  }
  /// @brief Sets a callback function that will be called after every node/op
  /// during model execution to check if the execution should be cancelled.
  ///
  /// This behavior is defined here:
  /// tflite/core/subgraph.cc;l=1746-1750?q=tflite%20subgraph
  /// The callback should return `true` if execution should be cancelled.
  /// @note Use either this callback-based mechanism or the non-callback version
  /// (see below) with `EnableCancellation`/`Cancel`, but not both.
  void SetCancellationFunction(void* data,
                               bool (*check_cancelled_func)(void*)) {
    env_.runtime->SetCompiledModelCancellationFunction(Get(), data,
                                                       check_cancelled_func);
  }

  /// @brief Sets a callback function for checking cancellation during
  /// execution.
  ///
  /// The callback will be called periodically during model execution. This is a
  /// C++-friendly version of `SetCancellationFunction`.
  void SetCancellationFunction(AnyInvocable<bool()> check_cancelled_func) {
    check_cancelled_func_ = std::move(check_cancelled_func);
    env_.runtime->SetCompiledModelCancellationFunction(Get(), this,
                                                       &CheckCancelledWrapper);
  }

  /// @brief Resizes the specified input tensor to support dynamic shapes.
  ///
  /// This function mirrors TFLite's `ResizeInputTensorStrict` API and requires
  /// the tensor signature to include dynamic dimensions. After calling this
  /// function, the compiled model will reallocate internal buffers as needed to
  /// accommodate the new tensor shape. For models that need relaxed validation,
  /// use `ResizeInputTensorNonStrict`.
  ///
  /// @note After resizing, previously obtained buffer requirements may be
  /// invalidated. Callers should re-query buffer requirements if needed.
  ///
  /// @param signature_index The index of the signature in the model.
  /// @param input_index The index of the input tensor in the signature.
  /// @param dims The new dimensions for the input tensor.
  /// @return Success if the resize operation completes successfully, or an
  /// error with an appropriate status code on failure.
  Expected<void> ResizeInputTensor(size_t signature_index, size_t input_index,
                                   Span<const int> dims) {
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelResizeInputTensor(
        Get(), signature_index, input_index, dims.data(), dims.size()));
    return {};
  }

  /// @brief Resizes the specified input tensor by name for the given
  /// signature.
  Expected<void> ResizeInputTensor(size_t signature_index,
                                   StringView input_name,
                                   Span<const int> dims) {
    LITERT_ASSIGN_OR_RETURN(size_t input_index,
                            FindInputIndex(signature_index, input_name));
    return ResizeInputTensor(signature_index, input_index, dims);
  }

  /// @brief Resizes the specified input tensor by name for the given signature
  /// name.
  Expected<void> ResizeInputTensor(StringView signature_name,
                                   StringView input_name,
                                   Span<const int> dims) {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return ResizeInputTensor(signature_index, input_name, dims);
  }

  /// @brief Resizes the specified input tensor of the default signature by
  /// index.
  Expected<void> ResizeInputTensor(size_t input_index, Span<const int> dims) {
    return ResizeInputTensor(/*signature_index=*/0, input_index, dims);
  }

  /// @brief Resizes the specified input tensor of the default signature by
  /// name.
  Expected<void> ResizeInputTensor(StringView input_name,
                                   Span<const int> dims) {
    return ResizeInputTensor(/*signature_index=*/0, input_name, dims);
  }

  /// @brief Non-strict variants mirror TFLite's `ResizeInputTensor` behavior,
  /// allowing arbitrary shape updates when backends support them.
  Expected<void> ResizeInputTensorNonStrict(size_t signature_index,
                                            size_t input_index,
                                            Span<const int> dims) {
    LITERT_RETURN_IF_ERROR(
        env_.runtime->CompiledModelResizeInputTensorNonStrict(
            Get(), signature_index, input_index, dims.data(), dims.size()));
    return {};
  }

  /// @brief Resizes the specified input tensor by name for the given
  /// signature.
  Expected<void> ResizeInputTensorNonStrict(size_t signature_index,
                                            StringView input_name,
                                            Span<const int> dims) {
    LITERT_ASSIGN_OR_RETURN(size_t input_index,
                            FindInputIndex(signature_index, input_name));
    return ResizeInputTensorNonStrict(signature_index, input_index, dims);
  }

  /// @brief Resizes the specified input tensor by name for the given signature
  /// name.
  Expected<void> ResizeInputTensorNonStrict(StringView signature_name,
                                            StringView input_name,
                                            Span<const int> dims) {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return ResizeInputTensorNonStrict(signature_index, input_name, dims);
  }

  /// @brief Resizes the specified input tensor of the default signature by
  /// index.
  Expected<void> ResizeInputTensorNonStrict(size_t input_index,
                                            Span<const int> dims) {
    return ResizeInputTensorNonStrict(/*signature_index=*/0, input_index, dims);
  }

  /// @brief Resizes the specified input tensor of the default signature by
  /// name.
  Expected<void> ResizeInputTensorNonStrict(StringView input_name,
                                            Span<const int> dims) {
    return ResizeInputTensorNonStrict(/*signature_index=*/0, input_name, dims);
  }

  /// @brief Sets a dispatch annotation on the compiled model.
  ///
  /// These annotations are propagated to dispatch graphs during model
  /// execution and provide runtime hints and metadata for hardware accelerator
  /// optimization.
  Expected<void> SetDispatchAnnotation(size_t signature_index, StringView key,
                                       StringView value) {
    const std::string key_string(key);
    const std::string value_string(value);
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelSetDispatchAnnotation(
        Get(), signature_index, key_string.c_str(), value_string.c_str()));
    return {};
  }

  /// @brief Gets a dispatch annotation from the compiled model.
  ///
  /// Returns `std::nullopt` if the key does not exist.
  Expected<std::optional<std::string>> GetDispatchAnnotation(
      size_t signature_index, StringView key) {
    const std::string key_string(key);
    const char* value = nullptr;
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelGetDispatchAnnotation(
        Get(), signature_index, key_string.c_str(), &value));
    if (value == nullptr) {
      return std::optional<std::string>();
    }
    return std::optional<std::string>(std::string(value));
  }

  /// @brief Removes a dispatch annotation from the compiled model.
  ///
  /// This succeeds even if the key does not exist.
  Expected<void> RemoveDispatchAnnotation(size_t signature_index,
                                          StringView key) {
    const std::string key_string(key);
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelRemoveDispatchAnnotation(
        Get(), signature_index, key_string.c_str()));
    return {};
  }

  /// @brief Overloaded version for the default signature (index 0).
  Expected<void> SetDispatchAnnotation(StringView key, StringView value) {
    return SetDispatchAnnotation(0, key, value);
  }

  /// @brief Overloaded version for the default signature (index 0).
  Expected<std::optional<std::string>> GetDispatchAnnotation(StringView key) {
    return GetDispatchAnnotation(0, key);
  }

  /// @brief Overloaded version for the default signature (index 0).
  Expected<void> RemoveDispatchAnnotation(StringView key) {
    return RemoveDispatchAnnotation(0, key);
  }

  /// @brief Overloaded version that takes a signature name instead of an
  /// index.
  Expected<void> SetDispatchAnnotation(StringView signature_name,
                                       StringView key, StringView value) {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return SetDispatchAnnotation(signature_index, key, value);
  }

  /// @brief Overloaded version that takes a signature name instead of an
  /// index.
  Expected<std::optional<std::string>> GetDispatchAnnotation(
      StringView signature_name, StringView key) {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return GetDispatchAnnotation(signature_index, key);
  }

  /// @brief Overloaded version that takes a signature name instead of an
  /// index.
  Expected<void> RemoveDispatchAnnotation(StringView signature_name,
                                          StringView key) {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return RemoveDispatchAnnotation(signature_index, key);
  }

  /// @brief Reports an error to the compiled model's error reporter.
  ///
  /// Supports printf-style formatting for error messages.
  template <typename... Args>
  Expected<void> ReportError(const char* format, Args&&... args) const {
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelReportError(
        Get(), format, std::forward<Args>(args)...));
    return {};
  }

  /// @brief Clears all errors from the error reporter.
  /// @note This only works if the compiled model uses `BufferErrorReporter`,
  /// not `StderrReporter`.
  Expected<void> ClearErrors() const {
    LITERT_RETURN_IF_ERROR(env_.runtime->CompiledModelClearErrors(Get()));
    return {};
  }

  /// @brief Gets all error messages from the error reporter as a single
  /// string.
  ///
  /// @note This only works if the compiled model uses `BufferErrorReporter`,
  /// not `StderrReporter`. The C++ wrapper automatically manages memory using
  /// RAII.
  Expected<std::string> GetErrorMessages() const {
    char* error_messages = nullptr;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->CompiledModelGetErrorMessages(Get(), &error_messages));

    // Use unique_ptr with custom deleter to ensure automatic cleanup
    std::unique_ptr<char, decltype(&std::free)> error_messages_ptr(
        error_messages, &std::free);

    if (!error_messages) {
      return std::string();
    }
    return std::string(error_messages);
  }

  //----------------------------------------------------------------------------
  // Underlying model accessors
  //----------------------------------------------------------------------------

  /// @brief Returns the default signature key of the model.
  static StringView DefaultSignatureKey() { return kDefaultSignatureKey; }

  /// @brief Returns the number of signatures defined in the model.
  size_t GetNumSignatures() const {
    LiteRtParamIndex num_signatures;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetNumModelSignatures(model_.Get(), &num_signatures));
    return num_signatures;
  }

  /// @brief Returns the list of signature key names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureKeys() const {
    return GetSignatureKeysImpl();
  }

  /// @brief Returns the list of signatures defined in the model.
  Expected<std::vector<SimpleSignature>> GetSignatures() const {
    auto num_signatures = GetNumSignatures();
    std::vector<SimpleSignature> signatures;
    signatures.reserve(num_signatures);
    for (int i = 0; i < num_signatures; ++i) {
      LITERT_ASSIGN_OR_RETURN(auto signature, GetSignature(i));
      signatures.push_back(std::move(signature));
    }
    return std::move(signatures);
  }

  /// @brief Returns the signature at the given index.
  Expected<SimpleSignature> GetSignature(size_t signature_index) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    return SimpleSignature(
        internal::compiled_model_detail::FetchSignatureKey(env_,
                                                           lite_rt_signature),
        internal::compiled_model_detail::FetchSignatureInputNames(
            env_, lite_rt_signature),
        internal::compiled_model_detail::FetchSignatureInputTensors(
            env_, lite_rt_signature),
        internal::compiled_model_detail::FetchSignatureOutputNames(
            env_, lite_rt_signature),
        internal::compiled_model_detail::FetchSignatureOutputTensors(
            env_, lite_rt_signature));
  }

  /// @brief Returns the signature index for a given signature key.
  ///
  /// Returns 0 if the signature key is empty.
  Expected<size_t> GetSignatureIndex(StringView signature_key) const {
    if (signature_key.empty()) {
      return 0;
    }
    auto num_signatures = GetNumSignatures();
    for (int i = 0; i < num_signatures; ++i) {
      LiteRtSignature lite_rt_signature;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetModelSignature(model_.Get(), i, &lite_rt_signature));
      auto key = internal::compiled_model_detail::FetchSignatureKey(
          env_, lite_rt_signature);
      if (key == signature_key) {
        return i;
      }
    }
    return Unexpected(Status::kErrorNotFound,
                      "Signature not found: " + std::string(signature_key));
  }

  Expected<SimpleSignature> FindSignature(StringView signature_key) const {
    LITERT_ASSIGN_OR_RETURN(auto index, GetSignatureIndex(signature_key));
    return GetSignature(index);
  }

  /// @brief Returns the list of input names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureInputNames(
      size_t signature_index) const {
    return GetSignatureInputNamesImpl(signature_index);
  }

  /// @brief Returns the list of input names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureInputNames() const {
    return GetSignatureInputNames(/*signature_index=*/0);
  }

  /// @brief Returns the list of input names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureInputNames(
      StringView signature_key) const {
    LITERT_ASSIGN_OR_RETURN(auto signature_index,
                            GetSignatureIndex(signature_key));
    return GetSignatureInputNames(signature_index);
  }

  /// @brief Returns the list of output names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureOutputNames(
      size_t signature_index) const {
    return GetSignatureOutputNamesImpl(signature_index);
  }

  /// @brief Returns the list of output names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureOutputNames() const {
    return GetSignatureOutputNames(/*signature_index=*/0);
  }

  /// @brief Returns the list of output names defined in the signature.
  Expected<std::vector<StringView>> GetSignatureOutputNames(
      StringView signature_key) const {
    LITERT_ASSIGN_OR_RETURN(auto signature_index,
                            GetSignatureIndex(signature_key));
    return GetSignatureOutputNames(signature_index);
  }

  /// @brief Returns the tensor type for the n-th input tensor.
  Expected<RankedTensorType> GetInputTensorType(size_t signature_index,
                                                size_t input_index) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    LiteRtParamIndex num_inputs;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetNumSignatureInputs(lite_rt_signature, &num_inputs));
    if (input_index >= static_cast<size_t>(num_inputs)) {
      return Error(Status::kErrorInvalidArgument, "Input index out of bounds");
    }
    return internal::compiled_model_detail::
        FetchSignatureInputTensorTypeByIndex(
            env_, lite_rt_signature,
            static_cast<LiteRtParamIndex>(input_index));
  }

  /// @brief Returns the tensor type for a given input tensor name.
  Expected<RankedTensorType> GetInputTensorType(size_t signature_index,
                                                StringView input_name) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    // Resolve by signature input name first: signature keys are what the rest
    // of the API (e.g. GetSignatureInputNames) hands out, and they can differ
    // from the underlying graph tensor names.
    LiteRtParamIndex num_inputs;
    if (env_.runtime->GetNumSignatureInputs(lite_rt_signature, &num_inputs) ==
        kLiteRtStatusOk) {
      for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
        const char* name;
        if (env_.runtime->GetSignatureInputName(lite_rt_signature, i, &name) !=
            kLiteRtStatusOk) {
          continue;
        }
        if (StringView(name) == input_name) {
          return GetInputTensorType(signature_index, static_cast<size_t>(i));
        }
      }
    }
    // Fall back to matching the graph tensor names.
    auto input_tensors =
        internal::compiled_model_detail::FetchSignatureInputTensors(
            env_, lite_rt_signature);
    for (const auto& input_tensor : input_tensors) {
      if (input_tensor->Name() == input_name) {
        return input_tensor->RankedTensorType();
      }
    }
    return Error(Status::kErrorNotFound,
                 "Input tensor not found: " + std::string(input_name));
  }

  /// @brief Returns the tensor type for a given input tensor name.
  Expected<RankedTensorType> GetInputTensorType(StringView signature_key,
                                                StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(auto index, GetSignatureIndex(signature_key));
    return GetInputTensorType(index, input_name);
  }

  /// @brief Gets the input tensor type of the default signature for a given
  /// input name.
  Expected<RankedTensorType> GetInputTensorType(StringView input_name) const {
    return GetInputTensorType(/*signature_index=*/0, input_name);
  }

  /// @brief Returns the tensor type for the n-th output tensor.
  Expected<RankedTensorType> GetOutputTensorType(size_t signature_index,
                                                 size_t output_index) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    LiteRtParamIndex num_outputs;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetNumSignatureOutputs(lite_rt_signature, &num_outputs));
    if (output_index >= static_cast<size_t>(num_outputs)) {
      return Error(Status::kErrorInvalidArgument, "Output index out of bounds");
    }
    return internal::compiled_model_detail::
        FetchSignatureOutputTensorTypeByIndex(
            env_, lite_rt_signature,
            static_cast<LiteRtParamIndex>(output_index));
  }

  /// @brief Returns the tensor type for a given output tensor name.
  Expected<RankedTensorType> GetOutputTensorType(size_t signature_index,
                                                 StringView output_name) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    LiteRtParamIndex num_outputs;
    LITERT_RETURN_IF_ERROR(
        env_.runtime->GetNumSignatureOutputs(lite_rt_signature, &num_outputs));
    for (int i = 0; i < num_outputs; ++i) {
      const char* name;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetSignatureOutputName(lite_rt_signature, i, &name));
      if (StringView(name) == output_name) {
        return internal::compiled_model_detail::
            FetchSignatureOutputTensorTypeByIndex(env_, lite_rt_signature, i);
      }
    }
    return Error(Status::kErrorNotFound,
                 "Output tensor not found: " + std::string(output_name));
  }

  /// @brief Returns the tensor type for a given output tensor name.
  Expected<RankedTensorType> GetOutputTensorType(StringView signature_key,
                                                 StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(auto index, GetSignatureIndex(signature_key));
    return GetOutputTensorType(index, output_name);
  }

  /// @brief Gets the output tensor type of the default signature for a given
  /// output name.
  Expected<RankedTensorType> GetOutputTensorType(StringView output_name) const {
    return GetOutputTensorType(/*signature_index=*/0, output_name);
  }

  //----------------------------------------------------------------------------
  // Quantization parameter accessors (Legacy Approach)
  //----------------------------------------------------------------------------

  /// @brief Returns the quantization type ID for the n-th input tensor.
  Expected<QuantizationTypeId> GetInputTensorQTypeId(size_t signature_index,
                                                     size_t input_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_index));
    return tensor.QTypeId();
  }

  /// @brief Returns the quantization type ID for a given input tensor name.
  Expected<QuantizationTypeId> GetInputTensorQTypeId(
      size_t signature_index, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.QTypeId();
  }

  /// @brief Returns the quantization type ID for a given input tensor name.
  Expected<QuantizationTypeId> GetInputTensorQTypeId(
      StringView signature_key, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.QTypeId();
  }

  /// @brief Gets the input tensor quantization type ID of the default signature
  /// for a given input name.
  Expected<QuantizationTypeId> GetInputTensorQTypeId(
      StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.QTypeId();
  }

  /// @brief Returns the per-tensor quantization for the n-th input tensor.
  Expected<QuantizationPerTensor> GetInputTensorPerTensorQuantization(
      size_t signature_index, size_t input_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_index));
    return tensor.PerTensorQuantization();
  }

  /// @brief Returns the per-tensor quantization for a given input tensor name.
  Expected<QuantizationPerTensor> GetInputTensorPerTensorQuantization(
      size_t signature_index, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.PerTensorQuantization();
  }

  /// @brief Returns the per-tensor quantization for a given input tensor name.
  Expected<QuantizationPerTensor> GetInputTensorPerTensorQuantization(
      StringView signature_key, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.PerTensorQuantization();
  }

  /// @brief Gets the input tensor per-tensor quantization of the default
  /// signature for a given input name.
  Expected<QuantizationPerTensor> GetInputTensorPerTensorQuantization(
      StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.PerTensorQuantization();
  }

  /// @brief Returns the per-channel quantization for the n-th input tensor.
  Expected<QuantizationPerChannel> GetInputTensorPerChannelQuantization(
      size_t signature_index, size_t input_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_index));
    return tensor.PerChannelQuantization();
  }

  /// @brief Returns the per-channel quantization for a given input tensor name.
  Expected<QuantizationPerChannel> GetInputTensorPerChannelQuantization(
      size_t signature_index, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.PerChannelQuantization();
  }

  /// @brief Returns the per-channel quantization for a given input tensor name.
  Expected<QuantizationPerChannel> GetInputTensorPerChannelQuantization(
      StringView signature_key, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.PerChannelQuantization();
  }

  /// @brief Gets the input tensor per-channel quantization of the default
  /// signature for a given input name.
  Expected<QuantizationPerChannel> GetInputTensorPerChannelQuantization(
      StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.PerChannelQuantization();
  }

  /// @brief Returns the block-wise quantization for the n-th input tensor.
  Expected<QuantizationBlockWise> GetInputTensorBlockWiseQuantization(
      size_t signature_index, size_t input_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_index));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Returns the block-wise quantization for a given input tensor name.
  Expected<QuantizationBlockWise> GetInputTensorBlockWiseQuantization(
      size_t signature_index, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Returns the block-wise quantization for a given input tensor name.
  Expected<QuantizationBlockWise> GetInputTensorBlockWiseQuantization(
      StringView signature_key, StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Gets the input tensor block-wise quantization of the default
  /// signature for a given input name.
  Expected<QuantizationBlockWise> GetInputTensorBlockWiseQuantization(
      StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.InputTensor(input_name));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Returns the quantization type ID for the n-th output tensor.
  Expected<QuantizationTypeId> GetOutputTensorQTypeId(
      size_t signature_index, size_t output_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_index));
    return tensor.QTypeId();
  }

  /// @brief Returns the quantization type ID for a given output tensor name.
  Expected<QuantizationTypeId> GetOutputTensorQTypeId(
      size_t signature_index, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.QTypeId();
  }

  /// @brief Returns the quantization type ID for a given output tensor name.
  Expected<QuantizationTypeId> GetOutputTensorQTypeId(
      StringView signature_key, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.QTypeId();
  }

  /// @brief Gets the output tensor quantization type ID of the default
  /// signature for a given output name.
  Expected<QuantizationTypeId> GetOutputTensorQTypeId(
      StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.QTypeId();
  }

  /// @brief Returns the per-tensor quantization for the n-th output tensor.
  Expected<QuantizationPerTensor> GetOutputTensorPerTensorQuantization(
      size_t signature_index, size_t output_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_index));
    return tensor.PerTensorQuantization();
  }

  /// @brief Returns the per-tensor quantization for a given output tensor name.
  Expected<QuantizationPerTensor> GetOutputTensorPerTensorQuantization(
      size_t signature_index, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.PerTensorQuantization();
  }

  /// @brief Returns the per-tensor quantization for a given output tensor name.
  Expected<QuantizationPerTensor> GetOutputTensorPerTensorQuantization(
      StringView signature_key, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.PerTensorQuantization();
  }

  /// @brief Gets the output tensor per-tensor quantization of the default
  /// signature for a given output name.
  Expected<QuantizationPerTensor> GetOutputTensorPerTensorQuantization(
      StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.PerTensorQuantization();
  }

  /// @brief Returns the per-channel quantization for the n-th output tensor.
  Expected<QuantizationPerChannel> GetOutputTensorPerChannelQuantization(
      size_t signature_index, size_t output_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_index));
    return tensor.PerChannelQuantization();
  }

  /// @brief Returns the per-channel quantization for a given output tensor
  /// name.
  Expected<QuantizationPerChannel> GetOutputTensorPerChannelQuantization(
      size_t signature_index, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.PerChannelQuantization();
  }

  /// @brief Returns the per-channel quantization for a given output tensor
  /// name.
  Expected<QuantizationPerChannel> GetOutputTensorPerChannelQuantization(
      StringView signature_key, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.PerChannelQuantization();
  }

  /// @brief Gets the output tensor per-channel quantization of the default
  /// signature for a given output name.
  Expected<QuantizationPerChannel> GetOutputTensorPerChannelQuantization(
      StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.PerChannelQuantization();
  }

  /// @brief Returns the block-wise quantization for the n-th output tensor.
  Expected<QuantizationBlockWise> GetOutputTensorBlockWiseQuantization(
      size_t signature_index, size_t output_index) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_index));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Returns the block-wise quantization for a given output tensor name.
  Expected<QuantizationBlockWise> GetOutputTensorBlockWiseQuantization(
      size_t signature_index, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(signature_index));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Returns the block-wise quantization for a given output tensor name.
  Expected<QuantizationBlockWise> GetOutputTensorBlockWiseQuantization(
      StringView signature_key, StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            FindSignature(signature_key));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.BlockWiseQuantization();
  }

  /// @brief Gets the output tensor block-wise quantization of the default
  /// signature for a given output name.
  Expected<QuantizationBlockWise> GetOutputTensorBlockWiseQuantization(
      StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const SimpleSignature& signature,
                            GetSignature(/*signature_index=*/0));
    LITERT_ASSIGN_OR_RETURN(const SimpleTensor& tensor,
                            signature.OutputTensor(output_name));
    return tensor.BlockWiseQuantization();
  }

 protected:
  /// @internal
  /// @brief Creates a `CompiledModel` and takes ownership of `model`.
  ///
  /// This overload is intended for callers that must inspect a mutable model
  /// before compilation without keeping a second model instance alive. The
  /// model is consumed on success and remains locally owned until every error
  /// path has completed.
  template <typename ModelT,
            std::enable_if_t<std::is_same_v<std::decay_t<ModelT>, Model> &&
                                 std::is_rvalue_reference_v<ModelT&&>,
                             int> = 0>
  static Expected<CompiledModel> Create(const litert::Environment& env,
                                        ModelT&& model,
                                        Options& compilation_options) {
    if (!model || !model.IsOwned()) {
      return Error(Status::kErrorInvalidArgument,
                   "CompiledModel::Create requires an owned Model");
    }
    auto env_holder = env.GetHolder();
    LITERT_ASSIGN_OR_RETURN(
        auto owned_options,
        BuildOptions(std::move(compilation_options), env_holder));
    LiteRtCompiledModel compiled_model;
    LITERT_RETURN_IF_ERROR(env_holder.runtime->CreateCompiledModel(
        env_holder.handle, model.Get(), owned_options.get(), &compiled_model));
    return CompiledModel(env_holder, model.Release(),
                         /*model_owned=*/OwnHandle::kYes, compiled_model,
                         /*owned=*/OwnHandle::kYes, std::move(owned_options));
  }

  /// @internal
  /// @brief Creates a `CompiledModel` from a provided `LiteRtModel`.
  ///
  /// The model is loaded into memory, and the caller takes ownership of the
  /// returned `CompiledModel` object. The caller should keep the model alive
  /// until the `CompiledModel` is destroyed. The given `compilation_options`
  /// are used for model compilation, and `hardware_accelerators` selects the
  /// accelerator, regardless of whether the model is AOT or JIT compiled.
  ///
  /// @note The provided environment must outlive the compiled model and any
  /// executions running on it.
  /// @note Even if the model is fully AOT-compiled for an NPU, you must
  /// specify the NPU accelerator in `hardware_accelerators` to use it
  /// properly.
  /// @note Signature selection structurally prunes the provided model in place.
  /// Treat the model handle as consumed once compilation starts, including
  /// when compilation returns an error.
  static Expected<CompiledModel> Create(const litert::Environment& env,
                                        const LiteRtModel litert_model,
                                        Options& compilation_options) {
    auto env_holder = env.GetHolder();
    LITERT_ASSIGN_OR_RETURN(
        auto owned_options,
        BuildOptions(std::move(compilation_options), env_holder));
    LiteRtCompiledModel compiled_model;
    LITERT_RETURN_IF_ERROR(env_holder.runtime->CreateCompiledModel(
        env_holder.handle, litert_model, owned_options.get(), &compiled_model));
    return CompiledModel(env_holder, litert_model,
                         /*model_owned=*/OwnHandle::kNo, compiled_model,
                         /*owned=*/OwnHandle::kYes, std::move(owned_options));
  }

  /// @internal
  /// @brief A simplified version of `Create` that uses default compilation
  /// options.
  ///
  /// The provided hardware accelerator is used to select the target
  /// accelerator.
  /// @note This should be specified for both JIT and AOT compiled models.
  static Expected<CompiledModel> Create(
      const litert::Environment& env, const LiteRtModel litert_model,
      litert::HwAccelerators hardware_accelerators) {
    Options compilation_options;
    compilation_options.SetHardwareAccelerators(hardware_accelerators);
    return Create(env, litert_model, compilation_options);
  }

  /// @internal
  /// @brief Builds the options object and returns an owning handle.
  static Expected<internal::LiteRtOptionsPtr> BuildOptions(
      const Options& options, const internal::EnvironmentHolder& env) {
    LITERT_ASSIGN_OR_RETURN(
        auto options_handle,
        internal::LiteRtOptionsPtrBuilder::Build(options, env));
    return std::move(options_handle);
  }

  /// @brief Constructs a `CompiledModel` instance.
  ///
  /// @param model_owned Indicates whether the provided `litert_model` handle is
  /// owned by the `CompiledModel`.
  /// @param owned If `true`, the created object takes ownership of the
  /// `compiled_model` handle.
  explicit CompiledModel(const internal::EnvironmentHolder& env,
                         LiteRtModel litert_model, OwnHandle model_owned,
                         LiteRtCompiledModel compiled_model, OwnHandle owned,
                         internal::LiteRtOptionsPtr options = {})
      : internal::BaseHandle<LiteRtCompiledModel>(
            compiled_model,
            [runtime = env.runtime](LiteRtCompiledModel compiled_model) {
              runtime->DestroyCompiledModel(compiled_model);
            },
            owned),
        env_(env),
        options_(std::move(options)) {
    if (model_owned == OwnHandle::kYes) {
      model_ = internal::BaseHandle<LiteRtModel>(
          litert_model,
          [runtime = env.runtime](LiteRtModel model) {
            runtime->DestroyModel(model);
          },
          OwnHandle::kYes);
    } else {
      model_ = internal::NonOwnedHandle<LiteRtModel>(litert_model);
    }
  }

  static bool CheckCancelledWrapper(void* data) {
    CompiledModel* model = static_cast<CompiledModel*>(data);
    if (model && model->check_cancelled_func_) {
      return model->check_cancelled_func_();
    }
    return false;
  }

  /// @brief Returns the signature input index for a given input tensor name.
  Expected<size_t> FindInputIndex(size_t signature_index,
                                  StringView input_name) const {
    LITERT_ASSIGN_OR_RETURN(const auto input_names,
                            GetSignatureInputNames(signature_index));
    for (size_t i = 0; i < input_names.size(); ++i) {
      if (input_names[i] == input_name) {
        return i;
      }
    }
    return Unexpected(Status::kErrorNotFound,
                      "Failed to find input: " + std::string(input_name));
  }

  /// @brief Returns the signature output index for a given output tensor
  /// name.
  Expected<size_t> FindOutputIndex(size_t signature_index,
                                   StringView output_name) const {
    LITERT_ASSIGN_OR_RETURN(const auto output_names,
                            GetSignatureOutputNames(signature_index));
    for (size_t i = 0; i < output_names.size(); ++i) {
      if (output_names[i] == output_name) {
        return i;
      }
    }
    return Unexpected(Status::kErrorNotFound,
                      "Failed to find output: " + std::string(output_name));
  }

  /// @brief Creates a `TensorBuffer` with the given buffer requirements and
  /// tensor type.
  static Expected<TensorBuffer> CreateBufferImpl(
      const Environment& env,
      const TensorBufferRequirements& buffer_requirements,
      const RankedTensorType& tensor_type) {
    return TensorBuffer::CreateManagedFromRequirements(env, tensor_type,
                                                       buffer_requirements);
  }

  /// @brief Creates a `TensorBuffer` for a given signature index and tensor
  /// name.
  Expected<TensorBuffer> CreateInputOutputBuffer(size_t signature_index,
                                                 StringView tensor_name,
                                                 bool is_input) const {
    // Prefer the buffer context: it knows the dispatch endpoints of the tensor.
    {
      const std::string tensor_name_string(tensor_name.data(),
                                           tensor_name.size());
      LiteRtTensorBuffer tensor_buffer = nullptr;
      const LiteRtStatus contextual_status =
          env_.runtime->CompiledModelCreateBufferForIoTensor(
              Get(), signature_index, tensor_name_string.c_str(), is_input,
              &tensor_buffer);
      if (contextual_status == kLiteRtStatusOk) {
        LITERT_ASSIGN_OR_RETURN(auto env, GetEnvironment());
        return TensorBuffer::WrapCObject(env.GetHolder(), tensor_buffer,
                                         OwnHandle::kYes);
      }
      if (contextual_status != kLiteRtStatusErrorUnsupported &&
          contextual_status != kLiteRtStatusErrorNotFound) {
        return Unexpected(ToStatus(contextual_status),
                          "Failed to create contextual I/O tensor buffer");
      }
    }
    Expected<RankedTensorType> tensor_type_expected =
        is_input ? GetInputTensorType(signature_index, tensor_name)
                 : GetOutputTensorType(signature_index, tensor_name);
    LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type, tensor_type_expected);
    LITERT_ASSIGN_OR_RETURN(auto env, GetEnvironment());
    if (is_input) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBufferRequirements buffer_requirements,
          GetInputBufferRequirements(signature_index, tensor_name));
      LITERT_ASSIGN_OR_RETURN(size_t tensor_index,
                              FindInputIndex(signature_index, tensor_name));
      LiteRtLayout input_layout;
      if (env_.runtime->GetCompiledModelInputTensorLayout(
              Get(), signature_index, tensor_index, &input_layout) ==
          kLiteRtStatusOk) {
        Layout runtime_layout(input_layout);
        tensor_type = RankedTensorType(tensor_type.ElementType(),
                                       std::move(runtime_layout));
      }
      return CreateBufferImpl(env, buffer_requirements, tensor_type);
    } else {
      LITERT_ASSIGN_OR_RETURN(size_t tensor_index,
                              FindOutputIndex(signature_index, tensor_name));
      // Rank-0 outputs in the flatbuffer can carry no static shape until an
      // op's Prepare() runs during AllocateTensors().
      const bool needs_allocation_update =
          tensor_type.Layout().Rank() == 0 ||
          internal::compiled_model_detail::HasDynamicDimensions(
              tensor_type.Layout());
      LITERT_ASSIGN_OR_RETURN(
          std::vector<Layout> runtime_layouts,
          GetOutputTensorLayouts(
              signature_index,
              /*update_allocation=*/needs_allocation_update));
      tensor_type = RankedTensorType(tensor_type.ElementType(),
                                     std::move(runtime_layouts[tensor_index]));
      LITERT_ASSIGN_OR_RETURN(
          const TensorBufferRequirements& requirements,
          GetOutputBufferRequirements(signature_index, tensor_name));
      return CreateBufferImpl(env, requirements, tensor_type);
    }
  }

  /// @brief Creates a `TensorBuffer` for a given signature and tensor name.
  Expected<TensorBuffer> CreateInputOutputBuffer(StringView signature_name,
                                                 StringView tensor_name,
                                                 bool is_input) const {
    LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                            GetSignatureIndex(signature_name));
    return CreateInputOutputBuffer(signature_index, tensor_name, is_input);
  }

  /// @brief Creates a vector of `TensorBuffer`s for a given signature
  /// subgraph.
  Expected<std::vector<TensorBuffer>> CreateInputOutputBuffers(
      size_t signature_index, bool is_input) const {
    std::vector<TensorBuffer> tensor_buffers;
    Expected<std::vector<StringView>> tensor_names;
    tensor_names = is_input ? GetSignatureInputNames(signature_index)
                            : GetSignatureOutputNames(signature_index);
    if (!tensor_names) {
      return tensor_names.Error();
    }
    tensor_buffers.reserve(tensor_names->size());

    for (int i = 0; i < tensor_names->size(); ++i) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer tensor_buffer,
          CreateInputOutputBuffer(signature_index, tensor_names->at(i),
                                  is_input));
      tensor_buffers.push_back(std::move(tensor_buffer));
    }

    return tensor_buffers;
  }

  /// @internal
  /// @brief Returns the environment used to create this compiled model.
  ///
  /// The returned `Environment` does not own the underlying
  /// `LiteRtEnvironment`.
  Expected<Environment> GetEnvironment() const {
    return Environment::WrapCObject(env_, OwnHandle::kNo);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunCApiHelper(LiteRtParamIndex signature_index,
                               size_t num_input_buffers,
                               LiteRtTensorBuffer* input_buffers,
                               size_t num_output_buffers,
                               LiteRtTensorBuffer* output_buffers,
                               bool& async) const {
    return RunCApiHelper(signature_index, num_input_buffers, input_buffers,
                         num_output_buffers, output_buffers, async,
                         /*run_options=*/nullptr,
                         /*scheduling_info=*/nullptr);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunCApiHelper(LiteRtParamIndex signature_index,
                               size_t num_input_buffers,
                               LiteRtTensorBuffer* input_buffers,
                               size_t num_output_buffers,
                               LiteRtTensorBuffer* output_buffers, bool& async,
                               LiteRtOptions run_options) const {
    return RunCApiHelper(signature_index, num_input_buffers, input_buffers,
                         num_output_buffers, output_buffers, async, run_options,
                         /*scheduling_info=*/nullptr);
  }

  Expected<void> RunCApiHelper(
      LiteRtParamIndex signature_index, size_t num_input_buffers,
      LiteRtTensorBuffer* input_buffers, size_t num_output_buffers,
      LiteRtTensorBuffer* output_buffers, bool& async,
      LiteRtOptions run_options,
      const LiteRtSchedulingInfo* scheduling_info) const {
    if (run_options != nullptr && scheduling_info != nullptr) {
      return Unexpected(
          Status::kErrorInvalidArgument,
          "Run options and scheduling info are mutually exclusive");
    }

    LiteRtStatus status;
    if (scheduling_info != nullptr) {
      status =
          async
              ? env_.runtime->RunCompiledModelAsyncWithSchedulingInfo(
                    Get(), signature_index, num_input_buffers, input_buffers,
                    num_output_buffers, output_buffers, &async, scheduling_info)
              : env_.runtime->RunCompiledModelWithSchedulingInfo(
                    Get(), signature_index, num_input_buffers, input_buffers,
                    num_output_buffers, output_buffers, scheduling_info);
    } else if (run_options != nullptr) {
      status =
          async ? env_.runtime->RunCompiledModelAsyncWithOptions(
                      Get(), signature_index, num_input_buffers, input_buffers,
                      num_output_buffers, output_buffers, &async, run_options)
                : env_.runtime->RunCompiledModelWithOptions(
                      Get(), signature_index, num_input_buffers, input_buffers,
                      num_output_buffers, output_buffers, run_options);
    } else {
      status =
          async ? env_.runtime->RunCompiledModelAsync(
                      Get(), signature_index, num_input_buffers, input_buffers,
                      num_output_buffers, output_buffers, &async)
                : env_.runtime->RunCompiledModel(
                      Get(), signature_index, num_input_buffers, input_buffers,
                      num_output_buffers, output_buffers);
    }
    if (status != kLiteRtStatusOk) {
      return Unexpected(ToStatus(status),
                        "Failed to invoke the compiled model");
    }
    return {};
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunHelper(size_t signature_index,
                           Span<const TensorBuffer> input_buffers,
                           Span<const TensorBuffer> output_buffers,
                           bool& async) const {
    return RunHelper(signature_index, input_buffers, output_buffers, async,
                     /*run_options=*/nullptr,
                     /*scheduling_info=*/nullptr);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunHelper(size_t signature_index,
                           Span<const TensorBuffer> input_buffers,
                           Span<const TensorBuffer> output_buffers, bool& async,
                           LiteRtOptions run_options) const {
    return RunHelper(signature_index, input_buffers, output_buffers, async,
                     run_options,
                     /*scheduling_info=*/nullptr);
  }

  Expected<void> RunHelper(size_t signature_index,
                           Span<const TensorBuffer> input_buffers,
                           Span<const TensorBuffer> output_buffers, bool& async,
                           LiteRtOptions run_options,
                           const LiteRtSchedulingInfo* scheduling_info) const {
    auto input_buffers_ptr =
        std::make_unique<LiteRtTensorBuffer[]>(input_buffers.size());
    for (int i = 0; i < input_buffers.size(); ++i) {
      input_buffers_ptr[i] = input_buffers[i].Get();
    }
    auto output_buffers_ptr =
        std::make_unique<LiteRtTensorBuffer[]>(output_buffers.size());
    for (int i = 0; i < output_buffers.size(); ++i) {
      output_buffers_ptr[i] = output_buffers[i].Get();
    }
    return RunCApiHelper(signature_index, input_buffers.size(),
                         input_buffers_ptr.get(), output_buffers.size(),
                         output_buffers_ptr.get(), async, run_options,
                         scheduling_info);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunMapHelper(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map,
      bool& async) const {
    return RunMapHelper(signature_key, input_map, output_map, async,
                        /*run_options=*/nullptr,
                        /*scheduling_info=*/nullptr);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunMapHelper(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map, bool& async,
      LiteRtOptions run_options) const {
    auto signature_index = GetSignatureIndex(signature_key);
    return RunMapHelper(signature_key, input_map, output_map, async,
                        run_options,
                        /*scheduling_info=*/nullptr);
  }

  Expected<void> RunMapHelper(
      StringView signature_key,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map, bool& async,
      LiteRtOptions run_options,
      const LiteRtSchedulingInfo* scheduling_info) const {
    auto signature_index = GetSignatureIndex(signature_key);
    if (!signature_index) {
      return Unexpected(Status::kErrorNotFound,
                        "Failed to get signature_index");
    }
    return RunMapWithIndexHelper(*signature_index, input_map, output_map, async,
                                 run_options, scheduling_info);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunMapWithIndexHelper(
      size_t signature_index,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map,
      bool& async) const {
    return RunMapWithIndexHelper(signature_index, input_map, output_map, async,
                                 /*run_options=*/nullptr,
                                 /*scheduling_info=*/nullptr);
  }

  // Compatibility overload that routes to the richer helper with default args.
  Expected<void> RunMapWithIndexHelper(
      size_t signature_index,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map, bool& async,
      LiteRtOptions run_options) const {
    return RunMapWithIndexHelper(signature_index, input_map, output_map, async,
                                 run_options,
                                 /*scheduling_info=*/nullptr);
  }

  Expected<void> RunMapWithIndexHelper(
      size_t signature_index,
      const FlatHashMap<StringView, TensorBuffer>& input_map,
      const FlatHashMap<StringView, TensorBuffer>& output_map, bool& async,
      LiteRtOptions run_options,
      const LiteRtSchedulingInfo* scheduling_info) const {
    LITERT_ASSIGN_OR_RETURN(auto input_names,
                            GetSignatureInputNames(signature_index));
    size_t num_inputs = input_names.size();
    auto input_buffers_ptr = std::make_unique<LiteRtTensorBuffer[]>(num_inputs);
    for (int i = 0; i < num_inputs; ++i) {
      StringView input_name = input_names[i];
      auto it = input_map.find(input_name);
      if (it == input_map.end()) {
        input_buffers_ptr[i] = nullptr;
        continue;
      }
      input_buffers_ptr[i] = it->second.Get();
    }
    LITERT_ASSIGN_OR_RETURN(auto output_names,
                            GetSignatureOutputNames(signature_index));
    size_t num_outputs = output_names.size();
    auto output_buffers_ptr =
        std::make_unique<LiteRtTensorBuffer[]>(num_outputs);
    for (int i = 0; i < num_outputs; ++i) {
      StringView output_name = output_names[i];
      auto it = output_map.find(output_name);
      if (it == output_map.end()) {
        return Unexpected(Status::kErrorNotFound,
                          "The given map is missing some output TensorBuffers");
      }
      output_buffers_ptr[i] = it->second.Get();
    }
    return RunCApiHelper(signature_index, num_inputs, input_buffers_ptr.get(),
                         num_outputs, output_buffers_ptr.get(), async,
                         run_options, scheduling_info);
  }

  Expected<std::vector<StringView>> GetSignatureKeysImpl() const {
    size_t num_signatures = GetNumSignatures();
    std::vector<StringView> signature_keys;
    signature_keys.reserve(num_signatures);
    for (int i = 0; i < num_signatures; ++i) {
      LiteRtSignature lite_rt_signature;
      LITERT_RETURN_IF_ERROR(
          env_.runtime->GetModelSignature(model_.Get(), i, &lite_rt_signature));
      signature_keys.push_back(
          internal::compiled_model_detail::FetchSignatureKey(
              env_, lite_rt_signature));
    }
    return signature_keys;
  }
  Expected<std::vector<StringView>> GetSignatureInputNamesImpl(
      size_t signature_index) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    return internal::compiled_model_detail::FetchSignatureInputNames(
        env_, lite_rt_signature);
  }
  Expected<std::vector<StringView>> GetSignatureOutputNamesImpl(
      size_t signature_index) const {
    LiteRtSignature lite_rt_signature;
    LITERT_RETURN_IF_ERROR(env_.runtime->GetModelSignature(
        model_.Get(), signature_index, &lite_rt_signature));
    return internal::compiled_model_detail::FetchSignatureOutputNames(
        env_, lite_rt_signature);
  }

  internal::EnvironmentHolder env_;
  internal::LiteRtOptionsPtr options_;
  AnyInvocable<bool()> check_cancelled_func_;
  internal::BaseHandle<LiteRtModel> model_;
};

}  // namespace litert

#endif  // ODML_LITERT_LITERT_CC_LITERT_COMPILED_MODEL_H_
