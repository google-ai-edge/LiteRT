/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRAITS_BASED_DECODER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRAITS_BASED_DECODER_H_

// `TensorApiDecoder` over a `TextDecoderRuntime<ModelTraits>`: what a model
// package registers with the `DecoderRegistry`.
//
//   absl::StatusOr<std::unique_ptr<TensorApiDecoder>> CreateQwen3_5Decoder(
//       const DecoderOptions& options) {
//     std::unique_ptr<RuntimeBackend> backend = ...;  // From options.hardware.
//     return CreateTraitsBasedDecoder<Qwen3_5RuntimeTraits>(
//         "qwen3_5", options, std::move(backend));
//   }
//   LITERT_TENSOR_REGISTER_DECODER("qwen3_5", CreateQwen3_5Decoder);

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {

// Generic adapter that wraps a model-specific `TextDecoderRuntime<ModelTraits>`
// into the type-erased `TensorApiDecoder` interface. This allows each model
// package to register `CreateTraitsBasedDecoder<ModelTraits>` with
// `DecoderRegistry` without writing a custom `TensorApiDecoder` subclass.
template <class ModelTraits>
class TraitsBasedDecoder final : public TensorApiDecoder {
 public:
  using Runtime = TextDecoderRuntime<ModelTraits>;

  TraitsBasedDecoder(absl::string_view model_type,
                     std::unique_ptr<Runtime> runtime)
      : runtime_(std::move(runtime)) {
    info_.model_type = std::string(model_type);
    info_.model_name = std::string(ModelTraits::kName);
    info_.backend_name = std::string(runtime_->backend_name());
    info_.vocab_size = runtime_->layout().vocab_size;
    info_.hidden_size = runtime_->layout().hidden_size;
    info_.max_seq_len = runtime_->max_seq_len();
    const absl::Span<const int> prefill_buckets = runtime_->prefill_buckets();
    info_.prefill_buckets.assign(prefill_buckets.begin(),
                                 prefill_buckets.end());
    info_.supports_truncate = runtime_->SupportsTruncate();
  }

  const DecoderInfo& info() const override { return info_; }
  int position() const override { return runtime_->position(); }
  absl::StatusOr<std::vector<float>> Append(
      absl::Span<const int> tokens) override {
    return runtime_->Append(tokens);
  }
  absl::StatusOr<int> AppendNextToken(absl::Span<const int> tokens) override {
    return runtime_->AppendNextToken(tokens);
  }
  int MaxDeviceTopK() const override { return runtime_->MaxDeviceTopK(); }
  absl::StatusOr<TopKLogits> AppendTopK(absl::Span<const int> tokens,
                                        int top_k) override {
    return runtime_->AppendTopK(tokens, top_k);
  }
  absl::Status Truncate(int position) override {
    return runtime_->Truncate(position);
  }
  absl::Status Warmup() override { return runtime_->Warmup(); }
  bool IsEndOfTurn(int token) const override {
    return ModelTraits::IsEndOfTurn(token);
  }

  Runtime& runtime() { return *runtime_; }

 private:
  DecoderInfo info_;
  std::unique_ptr<Runtime> runtime_;
};

// Creates a `TraitsBasedDecoder<ModelTraits>` on `backend` for `options`: from
// the checkpoint in `options.model_dir`, or from synthetic weights for its
// `config.json` when `options.synthetic_weights` is set.
template <class ModelTraits>
absl::StatusOr<std::unique_ptr<TensorApiDecoder>> CreateTraitsBasedDecoder(
    absl::string_view model_type, const DecoderOptions& options,
    std::unique_ptr<RuntimeBackend<typename ModelTraits::Config>> backend) {
  LRT_TENSOR_RETURN_IF_ERROR(ValidateDecoderOptions(options));
  using Runtime = TextDecoderRuntime<ModelTraits>;
  const RuntimeOptions runtime_options = options.ToRuntimeOptions();
  std::unique_ptr<Runtime> runtime;
  if (options.synthetic_weights) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::string json,
        runtime_internal::ReadConfigJson(runtime_options));
    LRT_TENSOR_ASSIGN_OR_RETURN(const typename ModelTraits::Config config,
                                ModelTraits::ParseConfig(json));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        runtime,
        Runtime::CreateSynthetic(config, runtime_options, std::move(backend)));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        runtime, Runtime::Create(runtime_options, std::move(backend)));
  }
  return std::make_unique<TraitsBasedDecoder<ModelTraits>>(model_type,
                                                           std::move(runtime));
}

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRAITS_BASED_DECODER_H_
