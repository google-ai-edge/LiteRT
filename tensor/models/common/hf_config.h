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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_HF_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_HF_CONFIG_H_

// Typed reader over a Hugging Face `config.json`, for the `<model>_config`
// parsers under `tensor/models/`.
//
// Handles the conventions every text decoder bring-up re-implements:
//   * multimodal checkpoints nest the decoder under `text_config`; `text()`
//     resolves to it (or to the root for bare text configs);
//   * absent keys leave the destination untouched (so struct defaults are the
//     fallback) while present keys of the wrong type are errors;
//   * `model_type` lives on the root and/or the text config;
//   * RoPE parameters come either as `rope_parameters{...}` (transformers
//     >= 4.57) or as flat `rope_theta` / `partial_rotary_factor` fields.
//
// Typical use:
//
//   LRT_TENSOR_ASSIGN_OR_RETURN(HfConfigReader reader,
//                               HfConfigReader::Parse(json));
//   LRT_TENSOR_RETURN_IF_ERROR(
//       reader.ExpectModelType({"qwen3_5", "qwen3_5_text"}));
//   HfConfigReader text = reader.text();
//   LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_size", &config.hidden_size));
//   ...
//   LRT_TENSOR_RETURN_IF_ERROR(text.RequireKeys({"vocab_size", ...}));

#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/minijson.h"

namespace litert::tensor::models::common {

class HfConfigReader {
 public:
  // Parses `json`; fails when it is not a JSON object.
  static absl::StatusOr<HfConfigReader> Parse(absl::string_view json);

  // The root object of the file.
  HfConfigReader root() const;
  // The decoder config: `text_config` when present, else the root.
  HfConfigReader text() const;
  // Reader over the object at `key`, or an empty reader (every `Has` false,
  // every `Read` a no-op) when `key` is absent. Errors when `key` holds a
  // non-object.
  absl::StatusOr<HfConfigReader> Object(absl::string_view key) const;

  bool Has(absl::string_view key) const;
  // Reads a number / boolean / string at `key` into `*dst`. Absent keys leave
  // `*dst` untouched; present keys of another type are errors.
  absl::Status Read(absl::string_view key, int* dst) const;
  absl::Status Read(absl::string_view key, float* dst) const;
  absl::Status Read(absl::string_view key, double* dst) const;
  absl::Status Read(absl::string_view key, bool* dst) const;
  absl::Status Read(absl::string_view key, std::string* dst) const;
  // Reads an array of strings / integers at `key` (absent: `*dst` untouched).
  absl::Status Read(absl::string_view key, std::vector<std::string>* dst) const;
  absl::Status Read(absl::string_view key, std::vector<int>* dst) const;

  // Errors unless every key in `keys` is present on this object.
  absl::Status RequireKeys(absl::Span<const absl::string_view> keys) const;

  // Checks `model_type` on the root and on `text_config` (when nested): every
  // occurrence must be one of `accepted`, and at least one must exist unless
  // `required` is false.
  absl::Status ExpectModelType(absl::Span<const absl::string_view> accepted,
                               bool required = true) const;

  // Reads the RoPE base and partial-rotary factor from `rope_parameters`
  // (preferred) or the flat fields of this object. Absent values leave the
  // destinations untouched. `partial_rotary_factor` may be null.
  absl::Status ReadRopeParameters(float* rope_theta,
                                  float* partial_rotary_factor) const;

 private:
  HfConfigReader(std::shared_ptr<const minijson::value> root,
                 std::shared_ptr<const minijson::value> self)
      : root_(std::move(root)), self_(std::move(self)) {}

  const minijson::object* obj() const;
  // Returns the value at `key`, or false when absent.
  bool Lookup(absl::string_view key, minijson::value* out) const;

  // The parsed document (always an object) and the object this reader points
  // at (`minijson` hands out copies, so sub-objects are owned by their
  // reader). `self_` is null for an empty reader.
  std::shared_ptr<const minijson::value> root_;
  std::shared_ptr<const minijson::value> self_;
};

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_HF_CONFIG_H_
