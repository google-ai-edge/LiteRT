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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_LITERT_DISPATCH_INVOCATION_CONTEXT_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_LITERT_DISPATCH_INVOCATION_CONTEXT_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"
#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"
#include "litert/vendors/c/litert_dispatch.h"

class LiteRtDispatchInvocationContextT {
 public:
  using Ptr = std::unique_ptr<LiteRtDispatchInvocationContextT>;

  ~LiteRtDispatchInvocationContextT();

  static litert::Expected<Ptr> Create(
      const LiteRtRuntimeContext* runtime_context,
      LiteRtDispatchDeviceContext device_context,
      LiteRtDispatchExecutableType exec_type,
      const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
      int num_inputs, int num_outputs);

  litert::Expected<void> AttachInput(int index,
                                     LiteRtTensorBufferHandle handle);
  litert::Expected<void> AttachOutput(int index,
                                      LiteRtTensorBufferHandle handle);
  litert::Expected<void> DetachInput(int index,
                                     LiteRtTensorBufferHandle handle);
  litert::Expected<void> DetachOutput(int index,
                                      LiteRtTensorBufferHandle handle);

  litert::Expected<void> Invoke();

  litert::Expected<LiteRtTensorBufferRequirements> GetInputRequirements(
      int index, const LiteRtRankedTensorType& tensor_type);
  litert::Expected<LiteRtTensorBufferRequirements> GetOutputRequirements(
      int index, const LiteRtRankedTensorType& tensor_type);

 private:
  static constexpr LiteRtTensorBufferHandle kUnattachedBufferHandle = 0;

  LiteRtDispatchInvocationContextT(const LiteRtRuntimeContext* runtime_context,
                                   LiteRtDispatchDeviceContext device_context,
                                   int num_inputs, int num_outputs)
      : runtime_context_(runtime_context),
        device_context_(device_context),
        inputs_(num_inputs, kUnattachedBufferHandle),
        outputs_(num_outputs, kUnattachedBufferHandle) {}

  const LiteRtRuntimeContext* runtime_context_;
  LiteRtDispatchDeviceContext device_context_;

  std::vector<LiteRtTensorBufferHandle> inputs_;
  std::vector<LiteRtTensorBufferHandle> outputs_;

  std::shared_ptr<LiteRtDispatchDeviceContextT::LoadedModel> loaded_model_;
  CoreAiFunctionHandle function_handle_ = nullptr;

  std::optional<litert::apple_coreai::LcaiFunctionSpec> function_spec_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
};

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_LITERT_DISPATCH_INVOCATION_CONTEXT_H_
