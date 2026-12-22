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

#include "litert/vendors/nvidia/tools/signature_check_model.h"

#include <fcntl.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "litert/cc/internal/scoped_file.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/vendors/nvidia/tools/carve_container.h"
#include "litert/vendors/nvidia/tools/signature_check.h"
#include "litert/vendors/nvidia/tools/signature_check_index.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

#ifdef _WIN32
#define fstat NvidiaFstat
#define open NvidiaOpen
#define close _close
#endif

namespace litert::nvidia::signature_check {
namespace {

// The AnySectionDataType of a weight section, and the external buffer group
// of a model's own weights (LiteRT-LM's kModelWeightGroupName); the weights
// of another model type are the group `tflite_weights:TYPE`.
constexpr uint8_t kContainerWeights = 7;
constexpr absl::string_view kWeightGroup = "tflite_weights";

// The model in `bytes`, if its tables are sound: what the flatbuffer
// verifier checks, which leaves alone the weights a model keeps behind its
// flatbuffer (the verifier reads at most 2 GiB, and the tables are first).
const tflite::Model* ModelOf(BufferRef<uint8_t> bytes) {
  const size_t size = std::min<size_t>(bytes.Size(), (size_t{1} << 31) - 1);
  flatbuffers::Verifier verifier(bytes.Data(), size);
  if (size < 8 || !tflite::ModelBufferHasIdentifier(bytes.Data()) ||
      !tflite::VerifyModelBuffer(verifier)) {
    return nullptr;
  }
  return tflite::GetModel(bytes.Data());
}

// The signatures of `model` that name a subgraph it has.
std::vector<const tflite::SignatureDef*> SignaturesOf(
    const tflite::Model& model) {
  std::vector<const tflite::SignatureDef*> signatures;
  if (model.signature_defs() == nullptr || model.subgraphs() == nullptr) {
    return signatures;
  }
  for (const auto* signature : *model.signature_defs()) {
    if (signature != nullptr && signature->signature_key() != nullptr &&
        signature->subgraph_index() < model.subgraphs()->size()) {
      signatures.push_back(signature);
    }
  }
  return signatures;
}

bool HasSignature(const tflite::Model& model, const std::string& key) {
  for (const auto* signature : SignaturesOf(model)) {
    if (signature->signature_key()->str() == key) return true;
  }
  return false;
}

// The tensor a signature's `map` names, if the subgraph has it.
const tflite::Tensor* TensorOf(const tflite::SubGraph& graph,
                               const tflite::TensorMap* map) {
  if (map == nullptr || map->name() == nullptr || graph.tensors() == nullptr ||
      map->tensor_index() >= graph.tensors()->size()) {
    return nullptr;
  }
  return graph.tensors()->Get(map->tensor_index());
}

// The non-empty names of the model's external buffer groups.
std::vector<std::string> WeightGroups(const tflite::Model& model) {
  std::vector<std::string> names;
  if (model.external_buffer_groups() == nullptr) return names;
  for (const auto* group : *model.external_buffer_groups()) {
    if (group != nullptr && group->name() != nullptr &&
        !group->name()->str().empty()) {
      names.push_back(group->name()->str());
    }
  }
  return names;
}

void AppendTensors(
    const tflite::SubGraph& graph,
    const flatbuffers::Vector<flatbuffers::Offset<tflite::TensorMap>>* maps,
    std::string* json) {
  bool first = true;
  if (maps == nullptr) return;
  for (const auto* map : *maps) {
    const tflite::Tensor* tensor = TensorOf(graph, map);
    if (tensor == nullptr) continue;
    absl::StrAppend(json, first ? "\n" : ",\n",
                    "    {\"name\":", Quoted(map->name()->str()),
                    ",\"type\":\"", tflite::EnumNameTensorType(tensor->type()),
                    "\",\"shape\":[");
    if (tensor->shape() != nullptr) {
      for (size_t i = 0; i < tensor->shape()->size(); ++i) {
        absl::StrAppend(json, i == 0 ? "" : ",", tensor->shape()->Get(i));
      }
    }
    absl::StrAppend(json, "]}");
    first = false;
  }
}

// Whether a tensor of the model has quantization parameters: a scale, or
// the details of another scheme (the scales of blocks).
bool IsQuantized(const tflite::Model& model) {
  if (model.subgraphs() == nullptr) return false;
  for (const auto* graph : *model.subgraphs()) {
    if (graph->tensors() == nullptr) continue;
    for (const auto* tensor : *graph->tensors()) {
      const auto* quantization = tensor->quantization();
      if (quantization == nullptr) continue;
      if ((quantization->scale() != nullptr &&
           quantization->scale()->size() != 0) ||
          quantization->details_type() != tflite::QuantizationDetails_NONE) {
        return true;
      }
    }
  }
  return false;
}

// `"model_type":..,"external_weights":[..],"quantized":..,"signatures":[..]`
// of a model.
std::string DescribeModel(const tflite::Model& model, const std::string& type) {
  std::string json =
      absl::StrCat("\"model_type\":", Quoted(type), ",\"external_weights\":[");
  bool first = true;
  for (const std::string& group : WeightGroups(model)) {
    absl::StrAppend(&json, first ? "" : ",", Quoted(group));
    first = false;
  }
  absl::StrAppend(&json,
                  "],\"quantized\":", IsQuantized(model) ? "true" : "false",
                  ",\"signatures\":[");
  first = true;
  for (const auto* signature : SignaturesOf(model)) {
    const auto* graph = model.subgraphs()->Get(signature->subgraph_index());
    absl::StrAppend(&json, first ? "\n" : ",\n",
                    "  {\"key\":", Quoted(signature->signature_key()->str()),
                    ",\"inputs\":[");
    AppendTensors(*graph, signature->inputs(), &json);
    absl::StrAppend(&json, "],\n   \"outputs\":[");
    AppendTensors(*graph, signature->outputs(), &json);
    absl::StrAppend(&json, "]}");
    first = false;
  }
  return json + "]";
}

struct MagicNumbers {
  int64_t context_length = 0;
  // {P, R} when dim 1 of an idx_block input is a prime P and the signature's
  // mask last dimension is R * P (R >= 2). Ignored if context_length > 0.
  std::pair<int64_t, int64_t> idx_block = {0, 0};
  std::vector<int64_t> prefill_lengths;
  int64_t num_output_candidates = 0;
};

constexpr absl::string_view kPrefillPrefix = "prefill";
constexpr absl::string_view kDecodePrefix = "decode";
constexpr absl::string_view kVerifyPrefix = "verify";
constexpr absl::string_view kMaskSubstr = "mask";
constexpr absl::string_view kLocalMaskName = "local_mask";
constexpr absl::string_view kIdxBlockSubstr = "idx_block";
constexpr int kIdxBlockDimIndex = 1;
constexpr absl::string_view kPosSubstr = "pos";
constexpr absl::string_view kLogitsSubstr = "logits";
constexpr int64_t kDefaultTargetBase = 256;

bool IsGlobalMaskInputName(absl::string_view name) {
  return name != kLocalMaskName && absl::StrContains(name, kMaskSubstr);
}

bool IsMagicNumber(int64_t number) {
  if (number < 11 || number % 2 == 0) return false;
  for (int64_t i = 3; i <= number / i; i += 2) {
    if (number % i == 0) return false;
  }
  return true;
}

int64_t GetDefaultTargetNumber(int64_t magic_number) {
  if (magic_number > kDefaultTargetBase) {
    return magic_number / kDefaultTargetBase * kDefaultTargetBase;
  }
  int64_t target = kDefaultTargetBase;
  while (target > magic_number) target /= 2;
  return target;
}

int64_t GetTargetNumber(int64_t magic_number, int64_t hint) {
  if (hint > 0 && hint <= magic_number) return hint;
  const int64_t fallback = GetDefaultTargetNumber(magic_number);
  ABSL_LOG(WARNING) << "Magic number target hint " << hint
                    << " is 0 or larger than magic number " << magic_number
                    << "; using default target " << fallback;
  return fallback;
}

Expected<void> RecordPrimeDim(const tflite::Tensor& tensor, bool last_dim,
                              int64_t& magic_number) {
  if (tensor.shape() == nullptr || tensor.shape()->empty()) return {};
  const int64_t dim =
      last_dim ? tensor.shape()->Get(tensor.shape()->size() - 1)
               : tensor.shape()->Get(0);
  if (!IsMagicNumber(dim)) return {};
  if (magic_number == 0) {
    magic_number = dim;
    return {};
  }
  if (magic_number != dim) {
    return Invalid(absl::StrCat("conflicting magic numbers ", magic_number,
                                " and ", dim));
  }
  return {};
}

Expected<void> RecordIdxBlockIfPrime(
    const tflite::SubGraph& graph, const tflite::SignatureDef& signature,
    const tflite::Tensor& tensor, std::pair<int64_t, int64_t>& idx_block) {
  if (tensor.shape() == nullptr ||
      tensor.shape()->size() <= static_cast<size_t>(kIdxBlockDimIndex) ||
      signature.inputs() == nullptr) {
    return {};
  }
  const int64_t size = tensor.shape()->Get(kIdxBlockDimIndex);
  if (!IsMagicNumber(size)) return {};
  for (const auto* input : *signature.inputs()) {
    const tflite::Tensor* mask = TensorOf(graph, input);
    if (mask == nullptr || !IsGlobalMaskInputName(input->name()->str()) ||
        mask->shape() == nullptr || mask->shape()->empty()) {
      continue;
    }
    const int64_t mask_dim = mask->shape()->Get(mask->shape()->size() - 1);
    if (mask_dim % size != 0 || mask_dim / size < 2) return {};
    const std::pair<int64_t, int64_t> found = {size, mask_dim / size};
    if (idx_block.first == 0) {
      idx_block = found;
    } else if (idx_block != found) {
      return Invalid(absl::StrCat("conflicting idx_block magic numbers {",
                                  idx_block.first, ", ", idx_block.second,
                                  "} and {", found.first, ", ", found.second,
                                  "}"));
    }
    return {};
  }
  return {};
}

Expected<MagicNumbers> DetectMagicNumbers(const tflite::Model& model) {
  MagicNumbers magic;
  const auto scan_context_inputs =
      [&](const tflite::SubGraph& graph, const tflite::SignatureDef& signature,
          bool scan_prefill_pos) -> Expected<void> {
    if (signature.inputs() == nullptr) return {};
    for (const auto* input : *signature.inputs()) {
      const tflite::Tensor* tensor = TensorOf(graph, input);
      if (tensor == nullptr) continue;
      const std::string name = input->name()->str();
      if (IsGlobalMaskInputName(name)) {
        LITERT_RETURN_IF_ERROR(
            RecordPrimeDim(*tensor, /*last_dim=*/true, magic.context_length));
      } else if (scan_prefill_pos && absl::StrContains(name, kPosSubstr)) {
        int64_t prefill_len = 0;
        LITERT_RETURN_IF_ERROR(
            RecordPrimeDim(*tensor, /*last_dim=*/true, prefill_len));
        if (prefill_len > 0) magic.prefill_lengths.push_back(prefill_len);
      } else if (absl::StrContains(name, kIdxBlockSubstr)) {
        LITERT_RETURN_IF_ERROR(
            RecordIdxBlockIfPrime(graph, signature, *tensor, magic.idx_block));
      }
    }
    return {};
  };

  for (const auto* signature : SignaturesOf(model)) {
    const std::string key = signature->signature_key()->str();
    const auto* graph = model.subgraphs()->Get(signature->subgraph_index());
    if (absl::StartsWith(key, kPrefillPrefix)) {
      LITERT_RETURN_IF_ERROR(
          scan_context_inputs(*graph, *signature, /*scan_prefill_pos=*/true));
    } else if (absl::StartsWith(key, kDecodePrefix)) {
      LITERT_RETURN_IF_ERROR(
          scan_context_inputs(*graph, *signature, /*scan_prefill_pos=*/false));
      if (signature->outputs() != nullptr) {
        for (const auto* output : *signature->outputs()) {
          const tflite::Tensor* tensor = TensorOf(*graph, output);
          if (tensor == nullptr ||
              !absl::StrContains(output->name()->str(), kLogitsSubstr)) {
            continue;
          }
          LITERT_RETURN_IF_ERROR(RecordPrimeDim(*tensor, /*last_dim=*/false,
                                                magic.num_output_candidates));
        }
      }
    }
  }
  // Fall back to verify* signatures when a carved/standalone model has neither
  // decode nor prefill signatures.
  if (magic.context_length == 0 && magic.idx_block.first == 0) {
    for (const auto* signature : SignaturesOf(model)) {
      const std::string key = signature->signature_key()->str();
      if (!absl::StartsWith(key, kVerifyPrefix)) continue;
      const auto* graph = model.subgraphs()->Get(signature->subgraph_index());
      LITERT_RETURN_IF_ERROR(
          scan_context_inputs(*graph, *signature, /*scan_prefill_pos=*/false));
    }
  }

  std::sort(magic.prefill_lengths.begin(), magic.prefill_lengths.end());
  magic.prefill_lengths.erase(
      std::unique(magic.prefill_lengths.begin(), magic.prefill_lengths.end()),
      magic.prefill_lengths.end());
  if (magic.context_length > 0) {
    magic.idx_block = {0, 0};
  }
  return magic;
}

}  // namespace

ModelFile::~ModelFile() {
  if (data_ != nullptr) munmap(data_, size_);
}

Expected<void> ModelFile::Map() {
  const int fd = open(path_.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return Error(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("Cannot open ", path_, ": ", std::strerror(errno)));
  }
  NvidiaFileStat stat_buffer{};
  if (fstat(fd, &stat_buffer) != 0 || !S_ISREG(stat_buffer.st_mode) ||
      stat_buffer.st_size <= 0) {
    close(fd);
    return Error(kLiteRtStatusErrorFileIO,
                 path_ + " is not a file with a model");
  }
  const size_t size = static_cast<size_t>(stat_buffer.st_size);
  // Copy-on-write mapping: LiteRT's magic-number specialization mutates
  // flatbuffer tensor shapes in place without touching the file on disk.
  void* data =
      mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  const int mmap_errno = errno;
  close(fd);
  if (data == MAP_FAILED) {
    return Error(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("Cannot map ", path_, ": ", std::strerror(mmap_errno)));
  }
  data_ = data;
  size_ = size;
  return {};
}

BufferRef<uint8_t> ModelFile::Section(
    const tools::ContainerSection& section) const {
  return BufferRef<uint8_t>(static_cast<const uint8_t*>(data_) + section.begin,
                            static_cast<size_t>(section.end - section.begin));
}

Expected<std::unique_ptr<ModelFile>> ModelFile::Open(
    const std::string& path, const std::string& section,
    const std::string& signature) {
  std::unique_ptr<ModelFile> file(new ModelFile(path));
  LITERT_RETURN_IF_ERROR(file->Map());
  const BufferRef<uint8_t> all(file->data_, file->size_);
  if (!tools::IsContainer(all)) {
    if (!section.empty()) {
      return Invalid(path + " is not a container: it has no section " +
                     section);
    }
    if (ModelOf(all) == nullptr) return Invalid(path + " is not a model");
    file->model_ = all;
    return file;
  }
  auto sections = tools::ParseContainer(all);
  if (!sections.ok()) {
    return Invalid(absl::StrCat(path, ": ", sections.status().message()));
  }
  file->sections_ = std::move(*sections);
  std::string types;
  for (const auto& candidate : file->sections_) {
    if (candidate.data_type != tools::kContainerTfliteModel) continue;
    absl::StrAppend(&types, " ", candidate.model_type);
    const tflite::Model* model = ModelOf(file->Section(candidate));
    if (model == nullptr) continue;
    if (section.empty() ? signature.empty() || HasSignature(*model, signature)
                        : candidate.model_type == section) {
      file->model_ = file->Section(candidate);
      file->type_ = candidate.model_type;
      return file;
    }
  }
  return Invalid(absl::StrCat(
      path, " has no model section ",
      section.empty() ? "with the signature " + signature : section,
      "; its model sections:", types));
}

std::vector<std::string> ModelFile::Signatures() const {
  std::vector<std::string> keys;
  for (const auto* signature : SignaturesOf(*tflite::GetModel(model_.Data()))) {
    keys.push_back(signature->signature_key()->str());
  }
  return keys;
}

int ModelFile::Rows(const std::string& signature) const {
  const tflite::Model* model = tflite::GetModel(model_.Data());
  for (const auto* def : SignaturesOf(*model)) {
    if (def->signature_key()->str() != signature || def->inputs() == nullptr) {
      continue;
    }
    const auto* graph = model->subgraphs()->Get(def->subgraph_index());
    for (const auto* input : *def->inputs()) {
      const tflite::Tensor* tensor = TensorOf(*graph, input);
      if (tensor == nullptr) continue;
      const std::string name = input->name()->str();
      if (name != "input_pos" && name != "positions") continue;
      int rows = 1;
      if (tensor->shape() != nullptr) {
        for (const int32_t dim : *tensor->shape()) rows *= dim;
      }
      return rows;
    }
  }
  return 0;
}

Expected<void> ModelFile::SetExternalWeights(Options& options) const {
  if (sections_.empty()) return {};
  Options::ScopedWeightSectionMap weights;
  for (const std::string& group :
       WeightGroups(*tflite::GetModel(model_.Data()))) {
    absl::string_view type = group;
    if (group == kWeightGroup) {
      type = type_;
    } else if (!absl::ConsumePrefix(&type, kWeightGroup) ||
               !absl::ConsumePrefix(&type, ":")) {
      ABSL_LOG(WARNING) << "The model names the external buffer group " << group
                        << ", which is no weight section";
      continue;
    }
    bool found = false;
    for (const auto& section : sections_) {
      if (section.data_type != kContainerWeights ||
          section.model_type != type || section.end <= section.begin) {
        continue;
      }
      weights[group] = {section.begin, section.end - section.begin};
      found = true;
      break;
    }
    if (!found) {
      ABSL_LOG(WARNING) << path_ << " has no weight section of type " << type
                        << " for the external buffer group " << group;
    }
  }
  if (weights.empty()) return {};
  auto scoped = ScopedFile::Open(path_);
  if (!scoped.ok()) {
    return Error(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("Cannot open ", path_, ": ", scoped.status().message()));
  }
  return options.SetExternalWeightScopedFile(*scoped, std::move(weights));
}

Expected<std::vector<MagicNumberReplacement>> ModelFile::PlanMagicNumbers(
    int max_num_tokens) const {
  if (max_num_tokens <= 0) return std::vector<MagicNumberReplacement>{};
  LITERT_ASSIGN_OR_RETURN(const MagicNumbers magic,
                          DetectMagicNumbers(*tflite::GetModel(model_.Data())));
  if (magic.context_length == 0 && magic.idx_block.first == 0 &&
      magic.prefill_lengths.empty() && magic.num_output_candidates == 0) {
    return std::vector<MagicNumberReplacement>{};
  }

  std::vector<MagicNumberReplacement> replacements;
  const auto [idx_block_size, idx_block_multiple] = magic.idx_block;
  const int64_t context_magic =
      idx_block_size > 0 ? idx_block_size : magic.context_length;
  const int64_t context_multiple = idx_block_size > 0 ? idx_block_multiple : 1;
  int64_t target_context_units = 0;

  if (context_magic > 0) {
    const int64_t requested =
        (static_cast<int64_t>(max_num_tokens) + context_multiple - 1) /
        context_multiple;
    target_context_units = GetTargetNumber(context_magic, requested);
    replacements.push_back(
        MagicNumberReplacement{context_magic, target_context_units, ""});
  }
  if (magic.num_output_candidates > 0) {
    replacements.push_back(MagicNumberReplacement{
        magic.num_output_candidates,
        GetDefaultTargetNumber(magic.num_output_candidates),
        std::string(kDecodePrefix)});
  }
  const int64_t target_context_length =
      context_multiple * target_context_units;
  for (const int64_t prefill_magic : magic.prefill_lengths) {
    int64_t target = GetDefaultTargetNumber(prefill_magic);
    if (target_context_length > 0 && target > target_context_length) {
      target = target_context_length;
    }
    replacements.push_back(MagicNumberReplacement{
        prefill_magic, target, std::string(kPrefillPrefix)});
  }
  return replacements;
}

bool ModelFile::HasMagicNumbers() const {
  auto magic = DetectMagicNumbers(*tflite::GetModel(model_.Data()));
  if (!magic) return false;
  return magic->context_length > 0 || magic->idx_block.first > 0 ||
         !magic->prefill_lengths.empty() || magic->num_output_candidates > 0;
}

ReadOnlyCacheNames ModelFile::ReadOnlyCacheTensorNames(
    const std::vector<std::string>& signatures) const {
  ReadOnlyCacheNames names;
  if (signatures.empty()) return names;
  const std::set<std::string> selected(signatures.begin(), signatures.end());
  const tflite::Model* model = tflite::GetModel(model_.Data());
  for (const auto* def : SignaturesOf(*model)) {
    if (selected.count(def->signature_key()->str()) == 0 ||
        def->inputs() == nullptr) {
      continue;
    }
    std::set<std::string> output_names;
    if (def->outputs() != nullptr) {
      for (const auto* output : *def->outputs()) {
        if (output != nullptr && output->name() != nullptr) {
          output_names.insert(output->name()->str());
        }
      }
    }
    const auto* graph = model->subgraphs()->Get(def->subgraph_index());
    for (const auto* input : *def->inputs()) {
      const tflite::Tensor* tensor = TensorOf(*graph, input);
      if (tensor == nullptr || tensor->name() == nullptr ||
          tensor->name()->str().empty()) {
        continue;
      }
      const std::string sig_name = input->name()->str();
      if (!absl::StartsWith(sig_name, kStatePrefix) ||
          output_names.count(sig_name) != 0) {
        continue;
      }
      if (tensor->shape() == nullptr || tensor->shape()->size() != 4) {
        continue;
      }
      const std::string tensor_name = tensor->name()->str();
      names.shared.push_back(tensor_name);
      if (absl::StrContains(sig_name, "_v_")) {
        names.transposed_values.push_back(tensor_name);
      }
    }
  }
  const auto sort_unique = [](std::vector<std::string>& list) {
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
  };
  sort_unique(names.shared);
  sort_unique(names.transposed_values);
  return names;
}

Expected<std::string> ModelFile::Describe(const std::string& path,
                                          const std::string& section) {
  LITERT_ASSIGN_OR_RETURN(const auto file, Open(path, section, ""));
  std::string json =
      absl::StrCat("{\"file\":", Quoted(path), ",\"sections\":[");
  for (size_t i = 0; i < file->sections_.size(); ++i) {
    const auto& s = file->sections_[i];
    absl::StrAppend(&json, i == 0 ? "\n" : ",\n", " {\"index\":", i,
                    ",\"data_type\":", static_cast<int>(s.data_type),
                    ",\"model_type\":", Quoted(s.model_type),
                    ",\"begin\":", s.begin, ",\"end\":", s.end, "}");
  }
  absl::StrAppend(&json, "],\n\"models\":[");
  if (file->sections_.empty() || !section.empty()) {
    absl::StrAppend(
        &json, "\n {",
        DescribeModel(*tflite::GetModel(file->model_.Data()), file->type_),
        "}");
  } else {
    bool first = true;
    for (const auto& s : file->sections_) {
      const tflite::Model* model = s.data_type == tools::kContainerTfliteModel
                                       ? ModelOf(file->Section(s))
                                       : nullptr;
      if (model == nullptr) continue;
      absl::StrAppend(&json, first ? "\n {" : ",\n {",
                      DescribeModel(*model, s.model_type), "}");
      first = false;
    }
  }
  return json + "]}\n";
}

}  // namespace litert::nvidia::signature_check
