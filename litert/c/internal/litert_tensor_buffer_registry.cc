// Copyright 2025 Google LLC.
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

#include "litert/c/internal/litert_tensor_buffer_registry.h"

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/environment.h"
#include "litert/runtime/tensor_buffer_registry.h"

LiteRtStatus LiteRtRegisterTensorBufferHandlers(
    LiteRtEnvironment env, LiteRtTensorBufferType buffer_type,
    CreateCustomTensorBuffer create_func,
    DestroyCustomTensorBuffer destroy_func, LockCustomTensorBuffer lock_func,
    UnlockCustomTensorBuffer unlock_func, ClearCustomTensorBuffer clear_func,
    ImportCustomTensorBuffer import_func, LiteRtEnvOptionTag device_tag,
    LiteRtEnvOptionTag queue_tag) {
  LiteRtCustomTensorBufferHandlersDef def = {};
  def.abi_header = {
      .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef),
      .major_version = 1,
      .minor_version = 1,
      .reserved = 0,
  };
  def.create_func = create_func;
  def.destroy_func = destroy_func;
  def.lock_func = lock_func;
  def.unlock_func = unlock_func;
  def.clear_func = clear_func;
  def.import_func = import_func;
  def.device_tag = device_tag;
  def.queue_tag = queue_tag;
  return LiteRtRegisterTensorBufferHandlersFromDef(env, buffer_type, device_tag,
                                                   queue_tag, &def);
}

LiteRtStatus LiteRtRegisterTensorBufferHandlersFromDef(
    LiteRtEnvironment env, LiteRtTensorBufferType buffer_type,
    LiteRtEnvOptionTag device_tag, LiteRtEnvOptionTag queue_tag,
    const LiteRtCustomTensorBufferHandlersDef* def) {
  if (env == nullptr || def == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!LITERT_ABI_HAS_MEMBER(def, /*req_major=*/1, create_func) ||
      !LITERT_ABI_HAS_MEMBER(def, /*req_major=*/1, destroy_func) ||
      !LITERT_ABI_HAS_MEMBER(def, /*req_major=*/1, lock_func) ||
      !LITERT_ABI_HAS_MEMBER(def, /*req_major=*/1, unlock_func)) {
    return kLiteRtStatusErrorWrongVersion;
  }
  if (def->create_func == nullptr || def->destroy_func == nullptr ||
      def->lock_func == nullptr || def->unlock_func == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto& registry = env->GetTensorBufferRegistry();
  litert::internal::CustomTensorBufferHandlers handlers = {
      .create_func = def->create_func,
      .destroy_func = def->destroy_func,
      .lock_func = def->lock_func,
      .unlock_func = def->unlock_func,
      .clear_func = LITERT_ABI_HAS_API(def, /*req_major=*/1, clear_func)
                        ? def->clear_func
                        : nullptr,
      .import_func = LITERT_ABI_HAS_API(def, /*req_major=*/1, import_func)
                         ? def->import_func
                         : nullptr,
      .copy_func = LITERT_ABI_HAS_API(def, /*req_major=*/1, copy_func)
                       ? def->copy_func
                       : nullptr,
      .device_tag = device_tag,
      .queue_tag = queue_tag,
  };
  LITERT_RETURN_IF_ERROR(registry.RegisterHandlers(buffer_type, handlers));
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetTensorBufferRegistry(LiteRtEnvironment env,
                                           void** registry) {
  *registry = reinterpret_cast<void*>(&env->GetTensorBufferRegistry());
  return kLiteRtStatusOk;
}
