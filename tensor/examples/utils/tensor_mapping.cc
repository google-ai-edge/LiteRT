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

#include "tensor/examples/utils/tensor_mapping.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/safetensor_loader.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::examples {

LazyTensorMapping::LazyTensorMapping(
    const absl::flat_hash_map<std::string, std::string>& name_mapping,
    SafetensorLoader&& loader)
    : loader_(std::move(loader)) {
  for (const auto& [checkpoint_name, model_name] : name_mapping) {
    name_mapping_.emplace(model_name, checkpoint_name);
  }
}

LazyTensorMapping::LazyTensorMapping(
    const absl::flat_hash_map<std::string, std::string>& name_mapping,
    absl::AnyInvocable<absl::StatusOr<TensorHandle>(absl::string_view)>
        loader_fn)
    : loader_fn_(std::move(loader_fn)) {
  for (const auto& [checkpoint_name, model_name] : name_mapping) {
    name_mapping_.emplace(model_name, checkpoint_name);
  }
}

absl::StatusOr<TensorHandle> LazyTensorMapping::Get(
    absl::string_view model_name) {
  ++get_depth_;
  absl::StatusOr<TensorHandle> tensor = LookUpOrLoad(model_name);
  if (--get_depth_ == 0) {
    uncached_loaded_tensors_.clear();
  }
  return tensor;
}

absl::StatusOr<TensorHandle> LazyTensorMapping::LookUpOrLoad(
    absl::string_view model_name) {
  if (auto it = tensors_.find(model_name); it != tensors_.end()) {
    return it->second;
  }
  absl::StatusOr<TensorHandle> tensor_or = Load(model_name);
  bool provided_by_hooks = false;
  for (const std::unique_ptr<TensorMappingHooks>& hooks : hooks_) {
    if (!absl::IsNotFound(tensor_or.status())) {
      break;
    }
    tensor_or = hooks->OnNotFound(*this, model_name);
    provided_by_hooks = true;
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle tensor, std::move(tensor_or));
  // A hook may return a tensor that the mapping already holds (e.g. a tied
  // weight): its `OnLoaded()` hooks already ran, running them again would
  // e.g. convert it twice. A shallow clone is a new tensor, even if it shares
  // its buffer with a held one, and goes through `OnLoaded()`. Without
  // caching, `tensors_` misses the tensors that a nested `Get()` loaded.
  const bool already_held =
      provided_by_hooks &&
      (absl::c_any_of(tensors_,
                      [&](const auto& name_and_tensor) {
                        return name_and_tensor.second == tensor;
                      }) ||
       absl::c_linear_search(uncached_loaded_tensors_, tensor));
  if (!already_held) {
    for (const std::unique_ptr<TensorMappingHooks>& hooks : hooks_) {
      LRT_TENSOR_RETURN_IF_ERROR(hooks->OnLoaded(model_name, tensor));
    }
  }
  // The hooks may have added tensors to the cache, the lookup above can't be
  // reused.
  if (cache_loaded_tensors_) {
    tensors_.insert_or_assign(model_name, tensor);
  } else if (!already_held) {
    uncached_loaded_tensors_.push_back(tensor);
  }
  return tensor;
}

absl::Status LazyTensorMapping::Set(absl::string_view model_name,
                                    TensorHandle tensor) {
  pinned_names_.insert(std::string(model_name));
  tensors_.insert_or_assign(model_name, std::move(tensor));
  return absl::OkStatus();
}

size_t LazyTensorMapping::ReleaseTensorsNotPinned() {
  const bool has_loader = loader_.has_value() || loader_fn_ != nullptr;
  if (!has_loader || tensors_.empty()) {
    return 0;
  }
  return absl::erase_if(tensors_, [&](const auto& name_and_tensor) {
    return !pinned_names_.contains(name_and_tensor.first);
  });
}

void LazyTensorMapping::EvictReloadableCache() {
  const bool has_loader = loader_.has_value() || loader_fn_ != nullptr;
  if (!has_loader) return;
  absl::erase_if(tensors_, [&](const auto& name_and_tensor) {
    return name_mapping_.contains(name_and_tensor.first) &&
           !pinned_names_.contains(name_and_tensor.first);
  });
}

absl::StatusOr<TensorHandle> LazyTensorMapping::Load(
    absl::string_view model_name) {
  auto checkpoint_name_it = name_mapping_.find(model_name);
  if (checkpoint_name_it == name_mapping_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Could not find a tensor mapping to ", model_name));
  }

  if (!loader_fn_ && !loader_.has_value()) {
    return absl::NotFoundError(
        absl::StrCat("No loader for the tensor mapping to ", model_name));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      TensorHandle tensor,
      loader_fn_ ? loader_fn_(checkpoint_name_it->second)
                 : loader_->LoadTensor(checkpoint_name_it->second));
  if (loader_fn_) {
    // Detach metadata into a fresh handle so `SetName()` and `OnLoaded()`
    // hooks never mutate a `TensorHandle` retained by a caller's `loader_fn_`
    // across cache evictions or streaming reloads.
    tensor = tensor.ShallowClone();
  }
  tensor.SetName(std::string(model_name));
  return tensor;
}

}  // namespace litert::tensor::examples
