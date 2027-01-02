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
//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
// <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0
//

#ifndef ODML_LITERT_LITERT_COMPILER_PLUGIN_COMPILER_PLUGIN_H_
#define ODML_LITERT_LITERT_COMPILER_PLUGIN_COMPILER_PLUGIN_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_compiler_options.h"
#include "litert/cc/internal/litert_shared_library.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_compiler_options.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/core/model/model.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"

// C++ wrappers and high-level functions for managing compiler plugins
// and applying them to models.

namespace litert::internal {

// Name and index of byte code.
using CallInformation = std::pair<absl::string_view, LiteRtParamIndex>;

// Wraps vendor compiled result. Must be outlived by the CompilerPlugin
// the generated it.
class CompiledResult {
 public:
  friend class CompilerPlugin;

  // Number of byte code modules compiled by the plugin.
  Expected<LiteRtParamIndex> NumByteCodeModules() const;

  // Get the single module of compiled byte code. This contains the
  // compilation result for all entry points.
  Expected<BufferRef<uint8_t>> ByteCode(
      LiteRtParamIndex byte_code_idx = 0) const;

  // Get information regarding the "ith" entry points in the compiled module.
  // There will be oe entry point for each subgraph compiled for.
  Expected<CallInformation> CallInfo(LiteRtParamIndex call_idx) const;

  // Get the opaque JIT executable handle to the compiled artifact for JIT
  // execution.
  Expected<LiteRtJitExecutable> GetHandle(
      LiteRtParamIndex byte_code_idx = 0) const;

  // Get the number of entry points in the compiled module. This will be equal
  // to the number of subgraphs passed to the compilation step.
  Expected<LiteRtParamIndex> NumCalls() const;

  explicit CompiledResult(const LiteRtCompilerPluginInterface_V1* parent_v1)
      : parent_v1_(parent_v1) {}

  CompiledResult(CompiledResult&& other) noexcept;
  CompiledResult& operator=(CompiledResult&& other) noexcept;
  CompiledResult(const CompiledResult& other) = delete;
  CompiledResult& operator=(const CompiledResult& other) = delete;

  ~CompiledResult();

 private:
  const LiteRtCompilerPluginInterface_V1* parent_v1_ = nullptr;
  LiteRtCompiledResult compiled_result_handle_ = nullptr;
};

// Wraps vendor compiler plugin.
class CompilerPlugin {
 public:
  friend class CompilerPluginFriend;
  // Get the number of transformations registered by the plugin.
  size_t GetNumTransformations() const { return transformations_.size(); }

  // Get the transformation at the given index.
  LiteRtTransformation GetTransformation(int index) const {
    return transformations_[index];
  }

  using Ref = std::reference_wrapper<CompilerPlugin>;

  std::string DebugString() const;

  size_t GetMaxTransformationIterations() const {
    return max_transformation_iterations_;
  }
  void SetMaxTransformationIterations(size_t max_transformation_iterations) {
    max_transformation_iterations_ = max_transformation_iterations;
  }

  // Get the compiler plugin's internal build/API version.
  Expected<LiteRtApiVersion> ApiVersion() const;

  // Get the negotiated C API version resolved with this plugin.
  LiteRtApiVersion NegotiatedVersion() const { return negotiated_version_; }

  // Get the supported HW accelerators (e.g., GPU, NPU).
  Expected<LiteRtHwAccelerators> SupportedHardware() const;

  // Get the SDK version of the vendor's compiler plugin.
  Expected<std::string> SdkVersion() const;

  // Get the manufacturer associated with this plugin. NOTE: SocManufacturer
  // string returned by the underlying plugin are expected to have static
  // lifetime.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::string_view SocManufacturer() const {
    if (!LITERT_ABI_HAS_API(plugin_api_v1_, /*req_major=*/1,
                            get_compiler_plugin_soc_manufacturer)) {
      return "";
    }
    const char* manufacturer =
        plugin_api_v1_->get_compiler_plugin_soc_manufacturer();
    return manufacturer != nullptr ? absl::string_view(manufacturer) : "";
  }

  // Get list of unique soc models targetable by this plugin.
  const std::vector<std::string>& SocModels() const { return soc_models_; }

  // True if the plugin implements `compiler_plugin_compile_v2`, i.e. it
  // accepts a partitions model laid out as `[entries..., helpers...]` with an
  // explicit entry count.
  bool AcceptsHelperSubgraphs() const;

  // Selects ops in `model`'s subgraph at `subgraph_index` for compilation.
  // Calls `compiler_plugin_partition_v2` if implemented, else falls back to
  // `compiler_plugin_partition` with `&model.Subgraph(subgraph_index)`.
  Expected<std::vector<LiteRtOpWithPartitionIndex>> Partition(
      LiteRtModelT& model, LiteRtParamIndex subgraph_index,
      absl::string_view soc_model = "");

  // Selects ops for the plugin to compile using the v1 partition hook.
  Expected<std::vector<LiteRtOpWithPartitionIndex>> Partition(
      LiteRtSubgraph subgraph, absl::string_view soc_model = "");

  // Compiles `partitions`, whose leading `num_entry_subgraphs` subgraphs are
  // entry points and the rest are helpers they reference. Fails if there are
  // helpers and the plugin does not implement `compiler_plugin_compile_v2`.
  // Result object must be outlived by this CompilerPlugin.
  Expected<CompiledResult> Compile(LiteRtModel partitions,
                                   LiteRtParamIndex num_entry_subgraphs,
                                   absl::string_view soc_model = "");

  // Compile given LiteRtSubgraphs, treating every subgraph as an entry. Result
  // object must be outlived by this CompilerPlugin.
  Expected<CompiledResult> Compile(LiteRtModel partitions,
                                   absl::string_view soc_model = "");

  // Register all transformations to the builder object owned by this plugin.
  Expected<void> RegisterAllTransformations();

  Expected<void> GreedyPatternMatchAndRewrite(LiteRtModelT& model,
                                              bool* model_modified = nullptr);

  // Search for shared library files with prefix "libLiteRtCompilerPlugin" in
  // the directories passed through "lib_search_paths". Populates
  // "loaded_plugins" with resolved plugin apis for each found library that can
  // be successfully loaded. Additionally initializes the compiler plugin
  // instances and stores handle.
  static Expected<std::vector<CompilerPlugin>> LoadPlugins(
      absl::Span<const absl::string_view> lib_search_paths,
      LiteRtEnvironmentOptions env = nullptr, LiteRtOptions options = nullptr);

  // Same as above but returns the plugin with matching Soc manufacturer if it
  // exists.
  static Expected<CompilerPlugin> FindPlugin(
      absl::string_view soc_manufacturer,
      absl::Span<const absl::string_view> lib_search_paths,
      LiteRtEnvironmentOptions env = nullptr, LiteRtOptions options = nullptr);

  // Returns the compiler options used to create this plugin.
  Expected<LiteRtCompilerOptionsT> CompilerOptions() const;

  // Returns the selected signature keys configured on the options used to
  // create this plugin, or an empty span if all signatures are active.
  absl::Span<const std::string> SelectedSignatureKeys() const;

  // Check if the compiler is compatible with the plugin.
  Expected<bool> CheckCompilerCompatibility(absl::string_view soc_model);

  CompilerPlugin(CompilerPlugin&& other);
  CompilerPlugin& operator=(CompilerPlugin&& other);
  CompilerPlugin(const CompilerPlugin& other) = delete;
  CompilerPlugin& operator=(const CompilerPlugin& other) = delete;

  // Destroys any living `LiteRtCompilerPlugin` and frees reference
  // to dynamically loaded library.
  ~CompilerPlugin();

 private:
  static Expected<CompilerPlugin> LoadPlugin(absl::string_view lib_path,
                                             LiteRtEnvironmentOptions env,
                                             LiteRtOptions options);
  CompilerPlugin() = default;

  std::vector<std::string> soc_models_;
  SharedLibrary lib_;
  LiteRtOptions options_ = nullptr;
  LiteRtEnvironmentOptions env_ = nullptr;
  const LiteRtCompilerPluginInterface_V1* plugin_api_v1_ = nullptr;
  LiteRtCompilerPlugin plugin_handle_ = nullptr;
  std::vector<LiteRtTransformation> transformations_;
  // Every successful rewrite restarts the scan and counts as one iteration, so
  // this bounds the total number of rewrites per subgraph. Transformer models
  // with per-layer rewrites (e.g. 16 layers x several patterns) easily exceed
  // a few hundred rewrites.
  size_t max_transformation_iterations_ = 1000;
  LiteRtApiVersion negotiated_version_ = {0, 0, 0};

  // Internal LiteRtCompiledResult wrapper.

  CompiledResult MakeResult() const { return CompiledResult(plugin_api_v1_); }
};

// Higher level functions for applying plugin to graph.
//===---------------------------------------------------------------------------

// Dispatch op references and their subgraph to be compiled contained within a
// new model. op[i]'s body is the model's ith subgraph, for i < op.size(). Any
// further subgraphs are private helpers referenced by ops in the entry
// subgraphs.
using PartitionResult = std::pair<std::vector<LiteRtOp>, LiteRtModelT>;

// Applies just the partition phase of the plugin on the model. Returns
// references newly allocated subgraphs removed from input and their
// corresponding dispatch ops in the input. If `subgraphs_to_partition` is not
// empty, only the CPU roots (signature subgraphs, the main subgraph, or
// unreferenced subgraphs) with those indices are partitioned, together with
// the bodies of control flow that stays on CPU in them; other CPU roots and
// everything they reference are left unchanged.
Expected<PartitionResult> PartitionModel(
    CompilerPlugin& compiler_plugin, LiteRtModelT& model,
    absl::string_view soc_model = "",
    const absl::flat_hash_set<uint32_t>& subgraphs_to_partition = {},
    bool* model_modified = nullptr);

// Same as "PartitionModel" choose partitions directly based on the selected
// ops. Selected ops may contain any ops in the the main subgraph of the model.
// This function will separate them into DAGs and slice the model accordingly.
Expected<PartitionResult> PartitionModelDirect(
    std::vector<LiteRtOpWithPartitionIndex> selected_ops, LiteRtModelT& model);

// Note: The following C++ structures and functions are internal utilities
// used within the LiteRT Runtime library (e.g., by CompiledModel).
// They are NOT exposed to or used by vendor compiler plugins, which only
// interact via the ABI-stable C API (litert_compiler_plugin.h).
// Therefore, they are safe from ABI version mismatches across the shared
// library boundary.
struct ApplyPluginsResult {
  size_t num_applied_plugins;
  std::string success_message;
  std::string error_message;

  // Set by ApplyPlugins() if a plugin failed after it started modifying the
  // model in place. The model must then not be used; fall back to the original.
  bool model_invalidated = false;

  // Keep the compiler plugins (and their loaded DLLs) alive.
  // MUST be declared before compiled_results so it is destroyed
  // AFTER compiled_results!
  std::vector<CompilerPlugin> compiler_plugins;

  // Holds opaque JIT executable handles keyed by the dispatch op name.
  absl::flat_hash_map<std::string, LiteRtJitExecutable> jit_executable_handles;

  // Keep compiled results that own JIT executable handles alive.
  std::vector<CompiledResult> compiled_results;
};

// Applies both the partition and compile steps to the model. Generated
// byte_code will be internalized within the model for later serialization.
Expected<void> ApplyPlugin(
    CompilerPlugin& compiler_plugin, LiteRtModelT& model,
    absl::string_view soc_model,
    const absl::flat_hash_set<uint32_t>& subgraphs_to_partition,
    ApplyPluginsResult& result);

// Applies the compilation step to the model given a predetermined partition.
Expected<void> ApplyPluginWithPartition(CompilerPlugin& compiler_plugin,
                                        LiteRtModelT& model,
                                        PartitionResult partitions,
                                        absl::string_view soc_model,
                                        ApplyPluginsResult& result);

// Applies the transformation registered by vendor plugin to the model. Sets
// `*model_modified` (if given) once the model may have been changed.
Expected<void> TransformModel(CompilerPlugin& compiler_plugin,
                              LiteRtModelT& model,
                              absl::string_view soc_model = "",
                              bool* model_modified = nullptr);

// Refines input shapes on `model` according to the `CompilerOptions` configured
// on `compiler_plugin` and propagates shapes through all affected subgraphs.
// Returns true if any input shapes were specified and applied, or false if no
// input shape overrides were configured.
Expected<bool> ApplyCompilerOptionsInputShapes(
    const CompilerPlugin& compiler_plugin, LiteRtModelT& model);

// Apply all available plugins providing the selected HW accelerators to the
// given model, modify the model accordingly, and return (1) the number of
// compiler plugins successfully applied, (2) a string listing the compiler
// plugins that were successfully applied, and (3) a string listing the compiler
// plugins that failed to apply with an associated error message. This mutates
// the given model.

Expected<ApplyPluginsResult> ApplyPlugins(
    LiteRtEnvironment environment, LiteRtOptions options, LiteRtModel model,
    LiteRtHwAcceleratorSet selected_hw_accelerators, bool* mutated = nullptr);

// Applies only the provided `compiler_plugins` to the given model.
Expected<ApplyPluginsResult> ApplyPlugins(
    LiteRtModel model, LiteRtHwAcceleratorSet selected_hw_accelerators,
    std::vector<CompilerPlugin>& compiler_plugins, bool* mutated = nullptr);

// A model larger than this is not copied in memory to run it without compiler
// plugins after they failed (CheckFallbackAfterPluginFailure). It is the size
// limit of a FlatBuffer: a larger model keeps its weights past the FlatBuffer,
// and a copy of it holds all of them a second time.
inline constexpr uint64_t kMaxModelBytesCopiedAfterPluginFailure = 1ULL << 31;

// Whether the caller of ApplyPlugins() may go on without compiler plugins
// after `result`. ApplyPlugins() reports the failure of a plugin in `result`
// instead of returning it, so that the caller can still run the model on the
// other accelerators. The plugins failed as a whole when one failed after it
// started modifying the model, or when none was applied and at least one
// failed; a plugin that fails while another one is applied is not a failure.
// After such a failure this returns an error that carries
// `result.error_message` if
// - `fail_on_plugin_error`: the caller wants the failure, not the fallback; or
// - `fallback_copies_model` and `model_bytes` (the size of the model's
//   FlatBuffer) is above kMaxModelBytesCopiedAfterPluginFailure: going on
//   would serialize the model again, weights included.
Expected<void> CheckFallbackAfterPluginFailure(const ApplyPluginsResult& result,
                                               bool fail_on_plugin_error,
                                               bool fallback_copies_model,
                                               uint64_t model_bytes);

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_COMPILER_PLUGIN_COMPILER_PLUGIN_H_
