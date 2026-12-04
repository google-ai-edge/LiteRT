// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_ML_DRIFT_CUSTOM_OP_REGISTRY_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_ML_DRIFT_CUSTOM_OP_REGISTRY_H_

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/node_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/op_attrs.h"  // from @ml_drift
#include "ml_drift/common/op_base.h"  // from @ml_drift

namespace litert::ml_drift {

// A set of custom operators that an application adds to the GPU accelerator.
//
// Each operator is written against ML Drift's OpBase API (see
// ml_drift/common/op_api.h). The application registers its operators here and
// passes the address of the registry to LiteRT in the
// `kLiteRtEnvOptionTagMlDriftCustomOpRegistry` environment option:
//
//   litert::ml_drift::MlDriftCustomOpRegistry registry;
//   LITERT_RETURN_IF_ERROR(registry.Register<MyOp>("my_op"));
//   const std::vector<litert::EnvironmentOptions::Option> env_options = {
//       {litert::EnvironmentOptions::Tag::kMlDriftCustomOpRegistry, &registry},
//   };
//   auto env =
//       litert::Environment::Create(litert::EnvironmentOptions(env_options));
//
// Finish every Register() call before creating the environment. After that the
// registry is only read, so it is not synchronized. The registry must outlive
// the environment and every model created from it.
//
// The registry holds C++ objects from ML Drift, so the application and the GPU
// accelerator must be built together from source.
class MlDriftCustomOpRegistry {
 public:
  // Turns the custom data of a node into the attributes that the operator's
  // Build() receives. `custom_data` is the raw bytes stored with the node,
  // usually a FlexBuffer map. It is empty if the node has none.
  //
  // ML Drift matches attribute types exactly, so each value must have the
  // type that the operator declares for it in MLD_OP_ATTRS.
  using AttrReader = std::function<absl::StatusOr<::ml_drift::OpAttrs>(
      absl::Span<const uint8_t> custom_data)>;

  // Creates a new instance of a registered operator.
  using OpFactory = std::function<std::unique_ptr<::ml_drift::OpBaseImpl>()>;

  struct OpOptions {
    // If unset, no attributes are passed, so each attribute keeps its default.
    AttrReader read_attrs;
  };

  struct Entry {
    OpFactory factory;
    AttrReader read_attrs;
  };

  MlDriftCustomOpRegistry() = default;
  MlDriftCustomOpRegistry(const MlDriftCustomOpRegistry&) = delete;
  MlDriftCustomOpRegistry& operator=(const MlDriftCustomOpRegistry&) = delete;

  // Registers `OpType` for nodes whose custom operator name is `custom_name`.
  // The GPU delegate takes every such node, except nodes with constant or
  // omitted inputs, which it does not support yet.
  // `OpType` must derive from ::ml_drift::OpBase<OpType> and be default
  // constructible. Fails if the name is empty or already registered.
  template <typename OpType>
  absl::Status Register(std::string_view custom_name, OpOptions options = {}) {
    static_assert(std::is_base_of_v<::ml_drift::OpBase<OpType>, OpType>,
                  "OpType must derive from ::ml_drift::OpBase<OpType>.");
    static_assert(
        ::ml_drift::internal::HasExpectedBuild<OpType>::value,
        "OpType must declare a public member: absl::Status "
        "Build(GpuModelBuilder&, const std::vector<TensorHandle>&, Attrs&, "
        "std::vector<TensorHandle>&) const. (If the op uses MLD_OP_ATTRS, the "
        "macro must appear before Build.)");
    static_assert(std::is_default_constructible_v<OpType>,
                  "OpType must be default constructible.");
    return RegisterEntry(custom_name,
                         Entry{[]() -> std::unique_ptr<::ml_drift::OpBaseImpl> {
                                 return std::make_unique<OpType>();
                               },
                               std::move(options.read_attrs)});
  }

  // The methods below are for the GPU delegate.

  // Returns the entry registered for `custom_name`, or nullptr if there is
  // none. The pointer stays valid for the lifetime of the registry.
  const Entry* Find(std::string_view custom_name) const {
    const auto it = entries_.find(custom_name);
    return it == entries_.end() ? nullptr : &it->second;
  }

  // Returns the registered names in sorted order.
  std::vector<std::string> Names() const {
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (const auto& [name, unused_entry] : entries_) {
      names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    return names;
  }

 private:
  absl::Status RegisterEntry(std::string_view custom_name, Entry entry) {
    if (custom_name.empty()) {
      return absl::InvalidArgumentError(
          "The custom operator name must not be empty.");
    }
    const bool inserted =
        entries_.try_emplace(custom_name, std::move(entry)).second;
    if (!inserted) {
      return absl::AlreadyExistsError(absl::StrCat(
          "Custom operator \"", custom_name, "\" is already registered."));
    }
    return absl::OkStatus();
  }

  absl::node_hash_map<std::string, Entry> entries_;
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_ML_DRIFT_CUSTOM_OP_REGISTRY_H_
