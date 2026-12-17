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

#include "litert/runtime/shape_specialization_utils.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/internal/litert_consts.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/core/model/model.h"
#include "litert/runtime/magic_number_utils.h"
#include "tflite/core/interpreter_builder.h"

namespace litert::internal {
namespace {

using Entry = LiteRtCompilerOptionsShapeSpecializationEntry;
using SubgraphSpecialization =
    tflite::InterpreterBuilder::SubgraphSpecialization;

// Kept out of line: the call sites only pass their arguments.
ABSL_ATTRIBUTE_NOINLINE Unexpected Fail(LiteRtStatus status,
                                        absl::string_view new_signature_key,
                                        absl::string_view message,
                                        absl::string_view subject = "") {
  return Unexpected(status,
                    absl::StrCat("Shape specialization '", new_signature_key,
                                 "': ", message, subject));
}

Unexpected Invalid(absl::string_view new_signature_key,
                   absl::string_view message, absl::string_view subject = "") {
  return Fail(kLiteRtStatusErrorInvalidArgument, new_signature_key, message,
              subject);
}

// Returns the signature that `key` names, which is the first one of the model
// if `key` is empty, or nullptr.
const LiteRtSignatureT* FindSourceSignature(const LiteRtModelT& model,
                                            absl::string_view key) {
  const LiteRtSignatureT* signature = nullptr;
  if (key.empty()) {
    if (!model.Signatures().empty()) {
      signature = model.Signatures().front();
    }
  } else if (Expected<LiteRtSignatureT::Ref> found = model.FindSignature(key)) {
    signature = &found->get();
  }
  // A model without signatures only has a placeholder, which the interpreter
  // would drop once a real signature is added.
  if (signature != nullptr && signature->Key() == kDefaultSignatureKey) {
    return nullptr;
  }
  return signature;
}

// Whether every dimension of `tensor` is known.
bool HasStaticShape(const LiteRtTensorT& tensor) {
  if (tensor.Type().first != kLiteRtRankedTensorType) {
    return false;
  }
  const LiteRtLayout& layout = tensor.Type().second.ranked_tensor_type.layout;
  for (size_t i = 0; i < layout.rank; ++i) {
    if (layout.dimensions[i] < 0) {
      return false;
    }
  }
  return true;
}

// Returns the position of `element` in `elements`, or -1.
template <typename Container, typename T>
int IndexOf(const Container& elements, const T* element) {
  int index = 0;
  for (const auto* e : elements) {
    if (e == element) {
      return index;
    }
    ++index;
  }
  return -1;
}

// The magic numbers of the source signature with the targets they get in one
// new signature.
struct MagicNumberTargets {
  // In the order the magic numbers are replaced. A target that differs from the
  // configured one is not `applied_to_model`.
  std::vector<MagicNumberReplacement> replacements;
  // Whether a dimension seen so far fixes the target, by replacement.
  std::vector<bool> fixed;
  // Whether a target differs from the configured one.
  bool any_new_target = false;
};

// Returns the index of the replacement whose magic number `dim` is a multiple
// of, or the number of replacements. Like replacing them does, the first one
// wins.
size_t FindMagicNumber(absl::Span<const MagicNumberReplacement> replacements,
                       int64_t dim) {
  if (dim <= 0) {
    return replacements.size();
  }
  size_t i = 0;
  for (; i < replacements.size(); ++i) {
    if (replacements[i].magic_number > 10 &&
        dim % replacements[i].magic_number == 0) {
      break;
    }
  }
  return i;
}

// Checks that static dimension `source_dim` of input `input_name` can become
// `new_dim`: it must stay as it is unless it is a multiple of a magic number,
// whose target in `targets` then follows from `new_dim`.
Expected<void> CheckNewStaticDim(absl::string_view new_key,
                                 absl::string_view input_name,
                                 int64_t source_dim, int64_t new_dim,
                                 MagicNumberTargets& targets) {
  const size_t r = FindMagicNumber(targets.replacements, source_dim);
  if (r == targets.replacements.size()) {
    if (source_dim != new_dim) {
      return Fail(kLiteRtStatusErrorUnsupported, new_key,
                  "only dynamic and registered magic number dimensions can "
                  "change, unlike those of input ",
                  input_name);
    }
    return {};
  }
  MagicNumberReplacement& replacement = targets.replacements[r];
  const int64_t factor = source_dim / replacement.magic_number;
  const int64_t target = new_dim / factor;
  if (new_dim % factor != 0 ||
      (targets.fixed[r] && replacement.target_number != target)) {
    return Invalid(new_key,
                   "a magic number gets inconsistent targets from input ",
                   input_name);
  }
  targets.fixed[r] = true;
  if (replacement.target_number == target) {
    return {};
  }
  // Replacing a magic number with itself changes nothing, so the new signature
  // would get the configured target instead.
  if (target == replacement.magic_number) {
    return Invalid(new_key,
                   "a magic number cannot be its own target, as for input ",
                   input_name);
  }
  // Only this new signature gets the target.
  replacement.target_number = target;
  replacement.applied_to_model = false;
  targets.any_new_target = true;
  return {};
}

// Checks the new shape `input` asks for against `layout`, the shape of that
// input in the source signature, and updates `targets`. Returns whether the
// input has a dynamic dimension, which `input` then makes static.
Expected<bool> CheckNewInputShape(absl::string_view new_key, const Entry& input,
                                  const LiteRtLayout& layout,
                                  MagicNumberTargets& targets) {
  if (layout.rank != input.dims.size()) {
    return Invalid(new_key, "different rank for input ", input.input_name);
  }
  bool has_dynamic_dim = false;
  for (size_t axis = 0; axis < input.dims.size(); ++axis) {
    if (input.dims[axis] <= 0) {
      return Invalid(new_key, "non-static shape for input ", input.input_name);
    }
    if (layout.dimensions[axis] < 0) {
      has_dynamic_dim = true;
      continue;
    }
    LITERT_RETURN_IF_ERROR(CheckNewStaticDim(new_key, input.input_name,
                                             layout.dimensions[axis],
                                             input.dims[axis], targets));
  }
  return has_dynamic_dim;
}

// Builds the specialization described by `inputs`, the entries that share one
// new signature key.
Expected<SubgraphWithSpecializedShapes> BuildSubgraphWithSpecializedShapes(
    const LiteRtModelT& model,
    const LiteRtMagicNumberConfigs* magic_number_configs,
    absl::Span<const Entry* const> inputs) {
  const std::string& new_key = inputs.front()->new_signature_key;
  if (new_key.empty()) {
    return Invalid(new_key, "the new signature key is empty");
  }
  if (model.FindSignature(new_key)) {
    return Invalid(new_key, "the model already has a signature with this key");
  }
  const LiteRtSignatureT* signature =
      FindSourceSignature(model, inputs.front()->source_signature_key);
  if (signature == nullptr) {
    return Invalid(new_key, "no source signature ",
                   inputs.front()->source_signature_key);
  }
  // All inputs must name it, by its key or as the first signature.
  for (const Entry* input : inputs) {
    if (FindSourceSignature(model, input->source_signature_key) != signature) {
      return Invalid(new_key, "inputs name different source signatures");
    }
  }
  const absl::string_view source_key = signature->Key();
  const LiteRtSubgraphT& subgraph = signature->GetSubgraph();

  SubgraphWithSpecializedShapes result;
  SubgraphSpecialization& spec = result.subgraph;
  spec.source_subgraph_index = IndexOf(model.Subgraphs(), &subgraph);
  spec.signature_key = new_key;
  spec.source_signature_key = std::string(source_key);

  MagicNumberTargets targets;
  if (magic_number_configs != nullptr) {
    targets.replacements =
        GetMagicNumberReplacements(*magic_number_configs, source_key);
  }
  targets.fixed.assign(targets.replacements.size(), false);
  // By position in the inputs of the subgraph.
  std::vector<bool> input_has_new_shape(subgraph.NumInputs(), false);

  for (const Entry* input : inputs) {
    const Expected<LiteRtTensor> found =
        signature->FindInputTensor(input->input_name);
    const LiteRtTensorT* tensor = found ? *found : nullptr;
    const int input_position =
        tensor == nullptr ? -1 : IndexOf(subgraph.Inputs(), tensor);
    if (tensor == nullptr || input_position < 0) {
      return Invalid(new_key, "the source signature has no input ",
                     input->input_name);
    }
    if (input_has_new_shape[input_position]) {
      return Invalid(new_key, "more than one shape for input ",
                     input->input_name);
    }
    input_has_new_shape[input_position] = true;
    if (tensor->Type().first != kLiteRtRankedTensorType) {
      return Invalid(new_key, "unranked input ", input->input_name);
    }
    LITERT_ASSIGN_OR_RETURN(
        const bool has_dynamic_dim,
        CheckNewInputShape(new_key, *input,
                           tensor->Type().second.ranked_tensor_type.layout,
                           targets));
    if (has_dynamic_dim) {
      spec.input_dims.emplace_back(
          input_position,
          std::vector<int>(input->dims.begin(), input->dims.end()));
    }
  }

  // The new signature must be static.
  for (size_t i = 0; i < signature->InputNames().size(); ++i) {
    const LiteRtTensorT* tensor = signature->GetInputTensor(i);
    const int input_position = IndexOf(subgraph.Inputs(), tensor);
    if ((input_position < 0 || !input_has_new_shape[input_position]) &&
        !HasStaticShape(*tensor)) {
      return Invalid(new_key, "no shape for dynamic input ",
                     signature->InputNames()[i]);
    }
  }

  // With the configured targets, the new signature is patched like its source
  // when the magic numbers of the model are replaced.
  // TODO: b/582311047 - Reject or specialize the subgraphs called by control
  // flow ops, which are shared with the source.
  // TODO: b/582311047 - Only override what the new targets change. The
  // overrides also hold the constants that only use configured targets, which
  // are then copied for each new signature instead of shared with the model.
  if (targets.any_new_target) {
    LITERT_ASSIGN_OR_RETURN(
        MagicNumberOverrides magic_number_overrides,
        ComputeMagicNumberOverrides(model, subgraph, targets.replacements));
    spec.tensor_dims = std::move(magic_number_overrides.tensor_dims);
    spec.constant_overrides =
        std::move(magic_number_overrides.constant_overrides);
    result.fully_delegated_only =
        magic_number_overrides.composite_decompositions_have_magic_numbers;
  }
  return result;
}

}  // namespace

Expected<std::vector<SubgraphWithSpecializedShapes>>
BuildSubgraphsWithSpecializedShapes(
    const LiteRtModelT& model,
    const LiteRtMagicNumberConfigs* magic_number_configs,
    absl::Span<const LiteRtCompilerOptionsShapeSpecializationEntry>
        input_shape_entries) {
  // Group the entries by new signature key, keeping the order of first use.
  std::vector<std::vector<const Entry*>> signature_groups;
  for (const Entry& entry : input_shape_entries) {
    auto group = signature_groups.begin();
    for (; group != signature_groups.end(); ++group) {
      if (group->front()->new_signature_key == entry.new_signature_key) {
        break;
      }
    }
    if (group == signature_groups.end()) {
      group = signature_groups.emplace(signature_groups.end());
    }
    group->push_back(&entry);
  }

  std::vector<SubgraphWithSpecializedShapes> results;
  results.reserve(signature_groups.size());
  for (const std::vector<const Entry*>& group : signature_groups) {
    LITERT_ASSIGN_OR_RETURN(
        SubgraphWithSpecializedShapes specialization,
        BuildSubgraphWithSpecializedShapes(model, magic_number_configs, group));
    results.push_back(std::move(specialization));
  }
  return results;
}

namespace {

// A signature to append: what is needed from its source and its shapes.
struct NewSignature {
  std::string key;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::vector<const LiteRtTensorT*> source_input_tensors;
  std::vector<const LiteRtTensorT*> source_output_tensors;
  std::vector<std::vector<int32_t>> input_dims;
  std::vector<std::vector<int32_t>> output_dims;
};

// Whether MakeClone() can copy the quantization parameters of `tensor`.
bool HasSupportedQuantization(const LiteRtTensorT& tensor) {
  switch (tensor.Qparams().first) {
    case kLiteRtQuantizationNone:
    case kLiteRtQuantizationPerTensor:
    case kLiteRtQuantizationPerChannel:
      return true;
    case kLiteRtQuantizationBlockWise: {
      // Its scales and zero points are tensors, which are copied as well.
      const auto& block_wise = tensor.Qparams().second.block_wise;
      return (block_wise.scales == nullptr ||
              HasSupportedQuantization(*block_wise.scales)) &&
             (block_wise.zero_points == nullptr ||
              HasSupportedQuantization(*block_wise.zero_points));
    }
    default:
      return false;
  }
}

// Checks that a copy of `source` can get the shape `dims`.
Expected<void> CheckTensorWithShape(absl::string_view new_key,
                                    const LiteRtTensorT& source,
                                    absl::Span<const int32_t> dims) {
  if (source.Type().first != kLiteRtRankedTensorType &&
      source.Type().first != kLiteRtUnrankedTensorType) {
    return Fail(kLiteRtStatusErrorUnsupported, new_key,
                "unsupported tensor type of ", source.Name());
  }
  if (!HasSupportedQuantization(source)) {
    return Fail(kLiteRtStatusErrorUnsupported, new_key,
                "unsupported quantization of ", source.Name());
  }
  if (dims.size() > LITERT_TENSOR_MAX_RANK) {
    return Invalid(new_key, "the rank is too high for ", source.Name());
  }
  return {};
}

// Adds to `subgraph` a copy of `source`, which CheckTensorWithShape() accepted,
// that has the shape `dims`. The copy owns its quantization parameters.
Expected<LiteRtTensor> AddTensorWithShape(LiteRtSubgraphT& subgraph,
                                          const LiteRtTensorT& source,
                                          absl::Span<const int32_t> dims) {
  const LiteRtElementType element_type =
      source.Type().first == kLiteRtRankedTensorType
          ? source.Type().second.ranked_tensor_type.element_type
          : source.Type().second.unranked_tensor_type.element_type;
  LITERT_ASSIGN_OR_RETURN(LiteRtTensorT * tensor, MakeClone(subgraph, source));
  tensor->SetType(MakeRankedTensorType(element_type, dims));
  return tensor;
}

}  // namespace

Expected<void> AppendSignaturesWithSpecializedShapes(
    LiteRtModelT& model,
    const std::vector<SubgraphWithSpecializedShapes>& specializations,
    SpecializedShapeFn shape_of) {
  // Everything that can fail is done before `model` is changed, so that a
  // failure leaves it as it was.
  std::vector<NewSignature> new_signatures;
  new_signatures.reserve(specializations.size());
  for (const SubgraphWithSpecializedShapes& specialization : specializations) {
    const tflite::InterpreterBuilder::SubgraphSpecialization& spec =
        specialization.subgraph;
    NewSignature new_signature;
    new_signature.key = spec.signature_key;
    if (new_signature.key.empty()) {
      return Invalid(new_signature.key, "the new signature key is empty");
    }
    bool key_is_taken = model.FindSignature(new_signature.key).HasValue();
    for (const NewSignature& other : new_signatures) {
      key_is_taken |= other.key == new_signature.key;
    }
    if (key_is_taken) {
      return Invalid(new_signature.key,
                     "there already is a signature with this key");
    }
    LITERT_ASSIGN_OR_RETURN(const LiteRtSignatureT& source_signature,
                            model.FindSignature(spec.source_signature_key));
    new_signature.input_names = source_signature.InputNames();
    new_signature.output_names = source_signature.OutputNames();
    for (size_t i = 0; i < new_signature.input_names.size(); ++i) {
      const LiteRtTensorT* source_tensor = source_signature.GetInputTensor(i);
      LITERT_ASSIGN_OR_RETURN(
          std::vector<int32_t> specialized_dims,
          shape_of(new_signature.key, new_signature.input_names[i],
                   /*is_input=*/true));
      LITERT_RETURN_IF_ERROR(CheckTensorWithShape(
          new_signature.key, *source_tensor, specialized_dims));
      new_signature.source_input_tensors.push_back(source_tensor);
      new_signature.input_dims.push_back(std::move(specialized_dims));
    }
    for (size_t i = 0; i < new_signature.output_names.size(); ++i) {
      const LiteRtTensorT* source_tensor = source_signature.GetOutputTensor(i);
      LITERT_ASSIGN_OR_RETURN(
          std::vector<int32_t> specialized_dims,
          shape_of(new_signature.key, new_signature.output_names[i],
                   /*is_input=*/false));
      LITERT_RETURN_IF_ERROR(CheckTensorWithShape(
          new_signature.key, *source_tensor, specialized_dims));
      new_signature.source_output_tensors.push_back(source_tensor);
      new_signature.output_dims.push_back(std::move(specialized_dims));
    }
    new_signatures.push_back(std::move(new_signature));
  }

  for (NewSignature& new_signature : new_signatures) {
    LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
    std::vector<LiteRtTensor> input_tensors;
    input_tensors.reserve(new_signature.input_names.size());
    for (size_t i = 0; i < new_signature.input_names.size(); ++i) {
      LITERT_ASSIGN_OR_RETURN(
          LiteRtTensor tensor,
          AddTensorWithShape(subgraph, *new_signature.source_input_tensors[i],
                             new_signature.input_dims[i]));
      subgraph.Inputs().push_back(tensor);
      input_tensors.push_back(tensor);
    }
    std::vector<LiteRtTensor> output_tensors;
    output_tensors.reserve(new_signature.output_names.size());
    for (size_t i = 0; i < new_signature.output_names.size(); ++i) {
      LITERT_ASSIGN_OR_RETURN(
          LiteRtTensor tensor,
          AddTensorWithShape(subgraph, *new_signature.source_output_tensors[i],
                             new_signature.output_dims[i]));
      subgraph.Outputs().push_back(tensor);
      output_tensors.push_back(tensor);
    }
    model.EmplaceSignature(
        &subgraph, std::move(new_signature.input_names),
        std::move(input_tensors), std::move(new_signature.output_names),
        std::move(output_tensors), std::move(new_signature.key));
  }
  return {};
}

}  // namespace litert::internal
