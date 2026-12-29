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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TFLITE_WEIGHT_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TFLITE_WEIGHT_SOURCE_H_

// Zero-copy loader and graph inspector for TFLite FlatBuffer checkpoints
// (including `.litertlm` `tf_lite_prefill_decode`, `tf_lite_embedder`, and
// `tf_lite_per_layer_embedder` sections).
//
// Keeps the TFLite FlatBuffer schema out of public model/runtime headers while
// letting model packages:
//   * inspect tensor metadata and consumer operators in each subgraph,
//   * read small 1-D/scalar parameter constants to infer configs and verify
//     structural invariants,
//   * map graph weights cleanly onto zero-copy `Buffer` views (handling inline
//     `Buffer.data`, >2 GiB `Buffer.offset`/`size`, and `ExternalBuffer`), and
//   * serve multi-table per-layer embeddings (`PLE`) via a zero-materialization
//     `Buffer::TryReadRowAsFp32` view across `L` `[vocab, d]` quantized tables.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common {

// Logical `.litertlm` / TFLite model section role.
enum class TfliteModelRole {
  kPrefillDecode,
  kEmbedder,
  kPerLayerEmbedder,
};

// Raw TFLite FlatBuffer byte spans passed via `DecoderOptions` /
// `RuntimeOptions` (typically mmap'd section slices from a `.litertlm`
// container).
struct TfliteModelBuffers {
  // Keeps backing buffers (e.g., mmap'd `.litertlm` regions) alive as long as
  // any tensor `Buffer` created from this source remains live.
  std::shared_ptr<const void> keepalive;
  absl::string_view prefill_decode;
  absl::string_view embedder;
  absl::string_view per_layer_embedder;
  // Optional external weights payloads (`.litertlm` `TFLiteWeights` sections
  // referenced by `tflite::Tensor::external_buffer`).
  absl::string_view prefill_decode_weights;
  absl::string_view embedder_weights;
  absl::string_view per_layer_embedder_weights;
  // Set only when spans point into a read-only file-backed memory mapping, so
  // `ReleaseMaterializedData()` can safely issue page-aligned
  // `madvise(MADV_DONTNEED)` on strictly interior pages without modifying data.
  bool is_file_backed_mmap = false;
};

struct TfliteTensorRef {
  TfliteModelRole role = TfliteModelRole::kPrefillDecode;
  int subgraph_index = 0;
  int tensor_index = -1;

  friend bool operator==(const TfliteTensorRef& a, const TfliteTensorRef& b) {
    return a.role == b.role && a.subgraph_index == b.subgraph_index &&
           a.tensor_index == b.tensor_index;
  }
  friend bool operator!=(const TfliteTensorRef& a, const TfliteTensorRef& b) {
    return !(a == b);
  }
};

// Quantized activation/tensor range `scale * [qmin - zp, qmax - zp]` for
// per-tensor affine quantization.
struct TfliteStaticRange {
  float min = 0.0f;
  float max = 0.0f;

  friend bool operator==(const TfliteStaticRange& a,
                         const TfliteStaticRange& b) {
    return a.min == b.min && a.max == b.max;
  }
  friend bool operator!=(const TfliteStaticRange& a,
                         const TfliteStaticRange& b) {
    return !(a == b);
  }
};

// Operator consuming a TFLite tensor inside a subgraph.
struct TfliteConsumerInfo {
  // Uppercase `BuiltinOperator` name (e.g. `"FULLY_CONNECTED"`, `"MUL"`,
  // `"EMBEDDING_LOOKUP"`), or `"STABLEHLO_COMPOSITE:<name>"` when the consumer
  // is `STABLEHLO_COMPOSITE`.
  std::string op_name;
  int op_index = -1;
  int input_slot = -1;
  std::vector<int> input_tensor_indices;
  std::vector<int> output_tensor_indices;
  std::vector<std::string> output_names;
  std::vector<std::vector<int>> output_shapes;
};

// Metadata and consumer topology of a single TFLite tensor.
struct TfliteTensorMeta {
  TfliteTensorRef ref;
  std::string name;
  Type type = Type::kUnknown;
  std::vector<int> shape;
  size_t byte_size = 0;
  bool has_data = false;
  bool has_quantization = false;
  int quantized_dimension = 0;
  // Block size for blockwise quantization (0 for unquantized or per-channel).
  int block_size = 0;
  size_t num_scales = 0;
  // Smallest `|scale|` of per-tensor / per-channel quantization. Left at 0 for
  // `BlockwiseQuantization` and `MultiAxisQuantization`, whose scales live in
  // sibling tensors that inspection does not scan.
  float min_abs_scale = 0.0f;
  // Whether any zero-point is non-zero. Conservatively true for blockwise and
  // multi-axis quantization whenever a `zero_points` tensor is present.
  bool has_non_zero_zp = false;
  std::optional<TfliteStaticRange> static_range;
  std::vector<TfliteConsumerInfo> consumers;
};

struct TfliteSubgraphInfo {
  TfliteModelRole role = TfliteModelRole::kPrefillDecode;
  int subgraph_index = 0;
  std::string name;
  std::vector<int> input_tensor_indices;
  std::vector<int> output_tensor_indices;
  std::vector<TfliteTensorMeta> tensors;
};

// Zero-copy contiguous row slice `[offset, offset + count)` of a 2-D tensor.
struct TfliteRowSlice {
  int offset = 0;
  int count = 0;

  friend bool operator==(const TfliteRowSlice& a, const TfliteRowSlice& b) {
    return a.offset == b.offset && a.count == b.count;
  }
  friend bool operator!=(const TfliteRowSlice& a, const TfliteRowSlice& b) {
    return !(a == b);
  }
};

// Maps a Tensor API graph weight name onto one TFLite tensor (`single`), a
// stack of row-aligned `[vocab, d_i]` tables (`multi_table_rows`, e.g., PLE),
// or a small stack of equal-length 1-D/flattened vectors (`stack_rows`, e.g.,
// decomposed depthwise conv taps stacked into `[K, C]`).
struct TfliteWeightSpec {
  std::optional<TfliteTensorRef> single;
  std::vector<TfliteTensorRef> multi_table_rows;
  std::vector<TfliteTensorRef> stack_rows;
  // Optional zero-copy row slice of a 2-D `single` tensor (e.g., splitting a
  // fused `qkv_proj`, `in_proj_zba`, or `gate_up_proj` without copying).
  std::optional<TfliteRowSlice> row_slice;
  // Optional explicit shape override (e.g., scalar `[]` -> `{1}`). The product
  // of dimensions must match the source tensor (after `row_slice` if set).
  std::optional<Shape> reshape;
};

struct TfliteWeightMapping {
  absl::flat_hash_map<std::string, TfliteWeightSpec> graph_to_tflite;
};

// How `TfliteWeightSource::FindSignatureSubgraph` resolves `signature_key`.
enum class SignatureLookupMode {
  // Only a signature named `signature_key`.
  kExact,
  // When no signature matches `signature_key`, falls back to
  // `"serving_default"` or subgraph 0.
  kAllowFallback,
};

// What `TfliteWeightSource::LoadTensor` returns.
enum class TensorLoadMode {
  // A zero-copy `TensorHandle` over the tensor data.
  kWithData,
  // A bufferless metadata `TensorHandle` (warm persistent weight cache hits).
  kMetadataOnly,
};

// `.tflmeta` entry read by `LoadTfliteMetadataCache`.
struct TfliteMetadataCacheEntry {
  std::string config_blob;
  TfliteWeightMapping mapping;
};

class TfliteWeightSource {
 public:
  // Opens and validates the TFLite FlatBuffer headers in `buffers`.
  // `buffers.prefill_decode` must be non-empty.
  static absl::StatusOr<std::shared_ptr<const TfliteWeightSource>> Open(
      TfliteModelBuffers buffers);

  ~TfliteWeightSource();

  TfliteWeightSource(const TfliteWeightSource&) = delete;
  TfliteWeightSource& operator=(const TfliteWeightSource&) = delete;

  bool HasModel(TfliteModelRole role) const;

  // Returns true if `ref` points to an existing subgraph and tensor in this
  // source.
  bool IsValidTensorRef(TfliteTensorRef ref) const;

  // Returns the subgraph index matching `signature_key` (see
  // `SignatureLookupMode` for the fallbacks of `kAllowFallback`).
  absl::StatusOr<int> FindSignatureSubgraph(
      TfliteModelRole role, absl::string_view signature_key,
      SignatureLookupMode mode = SignatureLookupMode::kExact) const;

  absl::StatusOr<TfliteSubgraphInfo> InspectSubgraph(TfliteModelRole role,
                                                     int subgraph_index) const;

  // Decodes a small FP32/FP16/BF16/INT32/INT64 constant tensor to `float`.
  absl::StatusOr<std::vector<float>> ReadTensorAsFloatVector(
      TfliteTensorRef ref) const;

  // Returns true if `a` and `b` have identical type, shape, quantization scales
  // and zero-points, and raw byte contents.
  absl::StatusOr<bool> BuffersHaveIdenticalContent(TfliteTensorRef a,
                                                   TfliteTensorRef b) const;

  // Advises the OS to drop clean file-backed mmap pages interior to `ref`
  // without copying or freeing the underlying mapping. No-op for non-mmap
  // buffers or unsupported platforms.
  absl::Status ReleaseTensorPages(TfliteTensorRef ref) const;

  // Returns a fast structural + metadata hash across loaded TFLite section
  // sizes, signatures, subgraphs, tensor shapes/types/buffer indices, and
  // leading quantization parameters, without touching bulk weight payloads.
  uint64_t MetadataFingerprint() const;

  // Loads a single `TfliteWeightSpec` as a `TensorHandle` (see
  // `TensorLoadMode`).
  absl::StatusOr<TensorHandle> LoadTensor(
      absl::string_view graph_name, const TfliteWeightSpec& spec,
      TensorLoadMode mode = TensorLoadMode::kWithData) const;

  // Builds a lazy mapping backed by this `TfliteWeightSource` (captured via
  // `shared_from_this`-style shared ownership stored inside the source wrapper
  // or passed self reference). Callers must obtain `self` from `Open()`.
  static ::litert::tensor::examples::LazyTensorMapping CreateTensorMapping(
      std::shared_ptr<const TfliteWeightSource> self,
      TfliteWeightMapping mapping,
      std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data =
          nullptr);

 private:
  struct Impl;
  explicit TfliteWeightSource(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

// Reads a cached model config blob and `TfliteWeightMapping` persisted by
// `SaveTfliteMetadataCache` from `cache_path`. Returns `std::nullopt` (without
// error) when absent, malformed, or mismatched on `model_name`,
// `model_token`, or `source.MetadataFingerprint()`.
std::optional<TfliteMetadataCacheEntry> LoadTfliteMetadataCache(
    absl::string_view cache_path, absl::string_view model_name,
    absl::string_view model_token, const TfliteWeightSource& source);

// Best-effort atomic persistence of `config_blob` and `mapping` keyed by
// `model_name`, `model_token`, and `source.MetadataFingerprint()`.
void SaveTfliteMetadataCache(absl::string_view cache_path,
                             absl::string_view model_name,
                             absl::string_view model_token,
                             const TfliteWeightSource& source,
                             absl::string_view config_blob,
                             const TfliteWeightMapping& mapping);

// Returns the backing encoded byte count per 2-D row (including per-row or
// blockwise scale and asymmetric zero-point metadata) for TFLite-backed buffers
// created by `TfliteWeightSource`, or `std::nullopt` for other buffers.
std::optional<uint64_t> TryGetTfliteSourceRowBytes(const Buffer& buffer);

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TFLITE_WEIGHT_SOURCE_H_
