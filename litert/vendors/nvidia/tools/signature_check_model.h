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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_MODEL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_MODEL_H_

// The model of a signature_check run (signature_check.h): a .tflite file, or
// a model section of a LiteRT-LM container (.litertlm) with the weight
// sections its flatbuffer names. The file is mapped, not read: a container
// with its weights does not fit in memory.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"
#include "litert/vendors/nvidia/tools/carve_container.h"
#include "litert/vendors/nvidia/tools/signature_check.h"

namespace litert::nvidia::signature_check {

class ModelFile {
 public:
  // Maps `path` and picks its model. Of a container: the model section of
  // type `section`, or, with no `section`, the first model section that has
  // the signature `signature` (the first model section, with neither).
  static Expected<std::unique_ptr<ModelFile>> Open(
      const std::string& path, const std::string& section,
      const std::string& signature);
  ~ModelFile();
  ModelFile(const ModelFile&) = delete;
  ModelFile& operator=(const ModelFile&) = delete;

  // The model's flatbuffer, valid while this object lives.
  BufferRef<uint8_t> model() const { return model_; }

  // The keys of the model's signatures, and the rows of one: the elements of
  // its positions input (`input_pos` or `positions`); 0 if it has none.
  std::vector<std::string> Signatures() const;
  int Rows(const std::string& signature) const;

  // Gives LiteRT the container's weight sections under the names of the
  // external buffer groups of the model, as LiteRT-LM resolves them: the
  // group `tflite_weights` is the weight section of the model's own type,
  // `tflite_weights:TYPE` that of the model type TYPE.
  Expected<void> SetExternalWeights(Options& options) const;

  // Detects LiteRT magic-number placeholder dimensions (prime >= 11 on mask,
  // idx_block, prefill positions, or decode logits) and plans replacements for
  // `max_num_tokens` (> 0). Empty when `max_num_tokens <= 0` or none exist.
  Expected<std::vector<MagicNumberReplacement>> PlanMagicNumbers(
      int max_num_tokens) const;
  bool HasMagicNumbers() const;

  // Underlying TFLite tensor names (sorted, unique) of rank-4 read-only
  // `kv_cache_*` inputs (not outputs) across `signatures`.
  ReadOnlyCacheNames ReadOnlyCacheTensorNames(
      const std::vector<std::string>& signatures) const;

  // JSON: the file's sections and, for each model (for the model of type
  // `section` only, if not empty), its external buffer groups and its
  // signatures with every input's and output's name, type and shape.
  static Expected<std::string> Describe(const std::string& path,
                                        const std::string& section);

 private:
  explicit ModelFile(std::string path) : path_(std::move(path)) {}
  Expected<void> Map();
  BufferRef<uint8_t> Section(const tools::ContainerSection& section) const;

  std::string path_;
  void* data_ = nullptr;
  size_t size_ = 0;
  std::vector<tools::ContainerSection> sections_;  // none for a .tflite
  std::string type_;                               // of the model's section
  BufferRef<uint8_t> model_;
};

}  // namespace litert::nvidia::signature_check

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_MODEL_H_
