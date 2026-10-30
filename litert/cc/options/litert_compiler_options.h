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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_COMPILER_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_COMPILER_OPTIONS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/options/litert_compiler_options.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_concrete_options_base.h"

namespace litert {

/// @brief Defines the C++ wrapper for LiteRT compiler options.
class CompilerOptions : public ConcreteOptionsBase {
 public:
  /// @brief Creates a new `CompilerOptions` instance with default values.
  static Expected<CompilerOptions> Create() {
    LrtCompilerOptions* options = nullptr;
    LITERT_RETURN_IF_ERROR(LrtCreateCompilerOptions(&options));
    return CompilerOptions(options);
  }

  /// @brief Sets the partition strategy.
  Expected<void> SetPartitionStrategy(
      LiteRtCompilerOptionsPartitionStrategy partition_strategy) {
    LITERT_RETURN_IF_ERROR(LrtSetCompilerOptionsPartitionStrategy(
        options_.get(), partition_strategy));
    return {};
  }

  /// @brief Gets the partition strategy.
  Expected<LiteRtCompilerOptionsPartitionStrategy> GetPartitionStrategy()
      const {
    LiteRtCompilerOptionsPartitionStrategy strategy;
    LITERT_RETURN_IF_ERROR(
        LrtGetCompilerOptionsPartitionStrategy(options_.get(), &strategy));
    return strategy;
  }

  /// @brief Sets the dummy option for testing.
  Expected<void> SetDummyOption(bool dummy_option) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCompilerOptionsDummyOption(options_.get(), dummy_option));
    return {};
  }

  /// @brief Gets the dummy option.
  Expected<bool> GetDummyOption() const {
    bool dummy_option;
    LITERT_RETURN_IF_ERROR(
        LrtGetCompilerOptionsDummyOption(options_.get(), &dummy_option));
    return dummy_option;
  }

  /// @brief Sets the maximum number of partitions allowed.
  Expected<void> SetMaxPartitions(size_t max_partitions) {
    LITERT_RETURN_IF_ERROR(
        LrtSetCompilerOptionsMaxPartitions(options_.get(), max_partitions));
    return {};
  }

  /// @brief Gets the maximum number of partitions allowed.
  Expected<size_t> GetMaxPartitions() const {
    size_t max_partitions;
    LITERT_RETURN_IF_ERROR(
        LrtGetCompilerOptionsMaxPartitions(options_.get(), &max_partitions));
    return max_partitions;
  }

  /// @brief Sets whether partial compilation should be rejected.
  /// When true, compiler-plugin partitioning fails (failing AOT compilation and
  /// rejecting plugin application in JIT mode) if any op in a partitioned
  /// subgraph is not selected by the compiler plugin (excluding explicit
  /// `odml.npu_call` composites, which are lowered to dispatch ops). Combine
  /// with `SetMaxPartitions(1)` to also restrict the compiled subgraph to a
  /// single NPU partition.
  Expected<void> SetRejectPartialCompilation(bool reject_partial_compilation) {
    LITERT_RETURN_IF_ERROR(LrtSetCompilerOptionsRejectPartialCompilation(
        options_.get(), reject_partial_compilation));
    return {};
  }

  /// @brief Gets whether partial compilation should be rejected.
  Expected<bool> GetRejectPartialCompilation() const {
    bool reject_partial_compilation;
    LITERT_RETURN_IF_ERROR(LrtGetCompilerOptionsRejectPartialCompilation(
        options_.get(), &reject_partial_compilation));
    return reject_partial_compilation;
  }

  /// @brief Sets the form of split-cache attention handed to the vendor
  /// compiler plugin. See `LiteRtCompilerOptionsSplitCacheAttention`.
  Expected<void> SetSplitCacheAttention(
      LiteRtCompilerOptionsSplitCacheAttention split_cache_attention) {
    LITERT_RETURN_IF_ERROR(LrtSetCompilerOptionsSplitCacheAttention(
        options_.get(), split_cache_attention));
    return {};
  }

  /// @brief Gets the form of split-cache attention handed to the vendor
  /// compiler plugin.
  Expected<LiteRtCompilerOptionsSplitCacheAttention> GetSplitCacheAttention()
      const {
    LiteRtCompilerOptionsSplitCacheAttention split_cache_attention;
    LITERT_RETURN_IF_ERROR(LrtGetCompilerOptionsSplitCacheAttention(
        options_.get(), &split_cache_attention));
    return split_cache_attention;
  }

  /// @name Input shape refinement
  /// Each override targets the subgraph of `signature_key`. An empty
  /// `signature_key` targets the default (first) signature, or the main
  /// subgraph if the model has no signatures. Pass an empty `dims` span for a
  /// 0-D scalar input. Each element of `dims` must be positive (> 0), or `-1`
  /// for dimensions that should remain dynamic during shape refinement; for
  /// refinement to produce a fully static subgraph, all specified dimensions
  /// must be positive (> 0) and any non-overridden subgraph inputs must already
  /// have static shapes. For a given signature, use exactly one addressing mode
  /// (positional, tensor name, or signature input name). For positional mode,
  /// call once per input in subgraph input order; for named modes, if called
  /// multiple times for the same input, the last call wins.
  ///
  /// Note: Input shape overrides only take effect when a compiler plugin is
  /// applied (NPU JIT or `apply_plugin`); with a CPU/GPU-only accelerator set
  /// they are ignored.
  /// @{

  /// @brief Appends a positional input shape override for the default
  /// signature. Call once per input, in input order.
  Expected<void> AddPositionalInputShape(Span<const int32_t> dims) {
    return AddPositionalInputShape(/*signature_key=*/"", dims);
  }

  /// @brief Appends a positional input shape override for `signature_key`.
  /// Call once per input, in input order.
  Expected<void> AddPositionalInputShape(StringView signature_key,
                                         Span<const int32_t> dims) {
    const std::string sig(signature_key);
    LITERT_RETURN_IF_ERROR(LrtAddCompilerOptionsPositionalInputShape(
        options_.get(), sig.c_str(), dims.data(), dims.size()));
    return {};
  }

  /// @brief Appends an input shape override addressed by internal tensor name
  /// in the default signature.
  Expected<void> AddTensorInputShape(StringView tensor_name,
                                     Span<const int32_t> dims) {
    return AddTensorInputShape(/*signature_key=*/"", tensor_name, dims);
  }

  /// @brief Appends an input shape override addressed by internal tensor name
  /// in `signature_key`'s subgraph.
  Expected<void> AddTensorInputShape(StringView signature_key,
                                     StringView tensor_name,
                                     Span<const int32_t> dims) {
    const std::string sig(signature_key);
    const std::string name(tensor_name);
    LITERT_RETURN_IF_ERROR(LrtAddCompilerOptionsTensorInputShape(
        options_.get(), sig.c_str(), name.c_str(), dims.data(), dims.size()));
    return {};
  }

  /// @brief Appends an input shape override addressed by signature input name
  /// in the default signature.
  Expected<void> AddSignatureInputShape(StringView input_name,
                                        Span<const int32_t> dims) {
    return AddSignatureInputShape(/*signature_key=*/"", input_name, dims);
  }

  /// @brief Appends an input shape override addressed by signature input name
  /// in `signature_key`. Call once per signature to refine several signatures
  /// (e.g. "prefill" and "decode") in a single compilation.
  Expected<void> AddSignatureInputShape(StringView signature_key,
                                        StringView input_name,
                                        Span<const int32_t> dims) {
    const std::string sig(signature_key);
    const std::string name(input_name);
    LITERT_RETURN_IF_ERROR(LrtAddCompilerOptionsSignatureInputShape(
        options_.get(), sig.c_str(), name.c_str(), dims.data(), dims.size()));
    return {};
  }

  /// @brief Appends one input shape of an "Add" shape specialization: the
  /// subgraph behind `source_signature_key` is instantiated again as a new,
  /// fully static signature `new_signature_key` with signature input
  /// `input_name` fixed to `dims` (all > 0). Call once per input to fix;
  /// inputs not listed keep their shape. Several specializations may share one
  /// source (e.g. "prefill" -> "prefill_128", "prefill_512"); the source stays
  /// available. See `LrtAddCompilerOptionsShapeSpecializationInputShape`.
  Expected<void> AddShapeSpecializationInputShape(
      StringView source_signature_key, StringView new_signature_key,
      StringView input_name, Span<const int32_t> dims) {
    const std::string src(source_signature_key);
    const std::string dst(new_signature_key);
    const std::string name(input_name);
    LITERT_RETURN_IF_ERROR(LrtAddCompilerOptionsShapeSpecializationInputShape(
        options_.get(), src.c_str(), dst.c_str(), name.c_str(), dims.data(),
        dims.size()));
    return {};
  }

  /// @brief Convenience overload that fixes several inputs of one
  /// specialization at once, e.g.
  /// `AddShapeSpecialization("decode", "decode_128",
  ///                         {{"tokens", {1, 128}}, {"positions", {1, 128}}})`.
  ///
  /// @note Inputs are added one at a time. If this returns an error, the
  /// inputs listed before the failing one may already have been added, so
  /// discard this `CompilerOptions` instead of reusing it.
  Expected<void> AddShapeSpecialization(
      StringView source_signature_key, StringView new_signature_key,
      const std::vector<std::pair<std::string, std::vector<int32_t>>>&
          input_shapes) {
    if (input_shapes.empty()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "A shape specialization needs at least one input");
    }
    for (const auto& [name, dims] : input_shapes) {
      LITERT_RETURN_IF_ERROR(AddShapeSpecializationInputShape(
          source_signature_key, new_signature_key, name,
          Span<const int32_t>(dims)));
    }
    return {};
  }
  /// @}

  /// @brief Returns the underlying C handle.
  LrtCompilerOptions* Get() { return options_.get(); }
  const LrtCompilerOptions* Get() const { return options_.get(); }

  static const char* Discriminator() {
    return LrtGetCompilerOptionsIdentifier();
  }

  LiteRtStatus GetOpaqueOptionsData(
      const char** identifier, void** payload,
      void (**payload_deleter)(void*)) const override {
    return LrtGetOpaqueCompilerOptionsData(Get(), identifier, payload,
                                           payload_deleter);
  }

 private:
  explicit CompilerOptions(LrtCompilerOptions* options) : options_(options) {}

  struct Deleter {
    void operator()(LrtCompilerOptions* ptr) const {
      LrtDestroyCompilerOptions(ptr);
    }
  };
  std::unique_ptr<LrtCompilerOptions, Deleter> options_;
};

}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_COMPILER_OPTIONS_H_
