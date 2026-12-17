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

#ifndef ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_LITERT_DISPATCH_INVOCATION_CONTEXT_H_
#define ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_LITERT_DISPATCH_INVOCATION_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "neuron/api/NeuronAdapter.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/mediatek/neuron_adapter_api.h"

class LiteRtDispatchInvocationContextT {
 public:
  using Ptr = std::unique_ptr<LiteRtDispatchInvocationContextT>;

  static litert::Expected<Ptr> Create(
      litert::mediatek::NeuronAdapterApi& neuron_adapter_api,
      LiteRtDispatchDeviceContext device_context,
      LiteRtDispatchExecutableType exec_type,
      const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
      int num_inputs, int num_outputs);

  ~LiteRtDispatchInvocationContextT();

  litert::Expected<LiteRtTensorBufferRequirements> GetInputRequirements(
      int input_index, const LiteRtRankedTensorType& tensor_type);

  litert::Expected<LiteRtTensorBufferRequirements> GetOutputRequirements(
      int output_index, const LiteRtRankedTensorType& tensor_type);

  litert::Expected<void> AttachInput(
      int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle);
  litert::Expected<void> AttachOutput(
      int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle);

  litert::Expected<void> DetachInput(
      int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle);
  litert::Expected<void> DetachOutput(
      int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle);

  litert::Expected<void> Invoke();

  litert::Expected<void> SetSchedulingInfo(
      const LiteRtSchedulingInfo* scheduling_info);

  // Applies per-run options (from `CompiledModel::Run(..., run_options)`).
  // Honors MediaTek `performance_mode` (when `NeuronExecution_setPreference` is
  // available) and `boost_hint` ([0, 100]) only when explicitly configured on
  // the options; unset fields preserve the original compile-time preference and
  // default boost hint (100). Passing `nullptr` (or options without a MediaTek
  // payload) restores the initial preference and default boost hint.
  litert::Expected<void> SetOptions(LiteRtOptions options);

  const LiteRtSchedulingInfo* GetSchedulingInfo() const {
    return scheduling_info_.has_value() ? &scheduling_info_.value() : nullptr;
  }

 private:
  static constexpr uint8_t kDefaultBoostHint = 100;
  static constexpr int32_t kUnsetPreference = -1;

  static uint8_t AlternateBoostHint(uint8_t target) {
    return (target == kDefaultBoostHint)
               ? static_cast<uint8_t>(kDefaultBoostHint - 1)
               : static_cast<uint8_t>(target + 1);
  }

  // Applies `target_preference_` and `target_boost_` in-place to `execution_`
  // if changed.
  litert::Expected<void> ApplyExecutionOptions();

  class IoRequirementsBuilder {
   public:
    IoRequirementsBuilder(size_t buffer_size,
                          const std::vector<uint32_t>& padded_dimensions,
                          const LiteRtRankedTensorType& tensor_type);
    litert::Expected<LiteRtTensorBufferRequirements> Create(
        const LiteRtRuntimeContext* runtime_context);

   private:
    size_t buffer_size_;
    std::vector<uint32_t> strides_;
  };

  LiteRtDispatchInvocationContextT(
      const litert::mediatek::NeuronAdapterApi& neuron_adapter_api,
      LiteRtDispatchDeviceContext device_context, NeuronModel* model,
      NeuronCompilation* compilation, NeuronExecution* execution,
      int num_inputs, int num_outputs, int32_t initial_preference)
      : neuron_adapter_api_(neuron_adapter_api),
        device_context_(device_context),
        model_(model),
        compilation_(compilation),
        execution_(execution),
        input_requirements_builders_(num_inputs),
        output_requirements_builders_(num_outputs),
        initial_preference_(initial_preference),
        target_preference_(initial_preference),
        applied_preference_(initial_preference) {}

  const litert::mediatek::NeuronAdapterApi& neuron_adapter_api_;
  LiteRtDispatchDeviceContext device_context_;
  NeuronModel* model_;
  NeuronCompilation* compilation_;
  NeuronExecution* execution_;
  std::vector<std::unique_ptr<IoRequirementsBuilder>>
      input_requirements_builders_;
  std::vector<std::unique_ptr<IoRequirementsBuilder>>
      output_requirements_builders_;
  std::optional<LiteRtSchedulingInfo> scheduling_info_;

  // Cached MediaTek TOML payload for debouncing repeated per-run SetOptions().
  std::string last_options_payload_;
  bool has_last_options_payload_ = false;
  // Execution preference queried from `execution_` at creation time (or
  // `kUnsetPreference` if unavailable), plus the requested/applied values.
  int32_t initial_preference_ = kUnsetPreference;
  int32_t target_preference_ = kUnsetPreference;
  int32_t applied_preference_ = kUnsetPreference;
  // Boost hint ([0, 100]) requested for the next compute and last applied to
  // `execution_`.
  uint8_t target_boost_ = kDefaultBoostHint;
  bool has_target_boost_ = false;
  uint8_t applied_boost_ = kDefaultBoostHint;
  bool has_qos_changed_ = false;
  bool use_alternate_boost_war_ = false;
};

#endif  // ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_LITERT_DISPATCH_INVOCATION_CONTEXT_H_
