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

#ifndef ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_UTILS_LCAI_EXTRACTION_UTIL_H_
#define ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_UTILS_LCAI_EXTRACTION_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"

// Reader side of the LCAI (LiteRT CoreAI) container format.
//
// An LCAI container packs the files of a compiled CoreAI `.aimodel` bundle
// into one contiguous byte range: a size-prefixed FlatBuffer manifest followed
// by the raw file contents. The manifest may also carry the port contract of
// the bundle's functions (names, shapes and element types of their arguments
// and results), which the dispatch runtime uses to bind dispatch op tensors.
// The AOT compiler embeds containers in `.tflite` models as dispatch-op
// bytecode; the dispatch runtime uses this file to validate a container and to
// materialize the bundle on disk, where the CoreAI runtime can load it. The
// normative format description lives in
// `vendors/apple_coreai/schema/README.md`.
//
// All functions are thread-safe in the sense that concurrent calls on distinct
// arguments do not interfere. None of them throw.
namespace litert::apple_coreai {

// Container version understood by this reader. Containers that declare any
// other version are rejected with
// `kLiteRtStatusErrorIncompatibleByteCodeVersion`.
inline constexpr uint32_t kLcaiContainerVersion = 1;

// Alignment, in bytes, that the format requires of the payload base address,
// of `LcaiManifest.data_offset` and of every `LcaiFileEntry.offset`.
inline constexpr size_t kLcaiAlignment = 8;

// Upper bound on the number of files a manifest may list. Bounds the number of
// files that an extraction may create on disk.
inline constexpr size_t kLcaiMaxFileEntries = 1 << 16;

// Upper bound, in bytes, on the length of a single path component. Equals
// NAME_MAX on Linux and macOS, so a conforming path can always be created on
// the local filesystem.
inline constexpr size_t kLcaiMaxPathComponentLength = 255;

// Upper bound on the number of functions a manifest may describe.
inline constexpr size_t kLcaiMaxFunctionEntries = 1 << 12;

// Upper bound on the number of inputs, and separately on the number of
// outputs, of one function.
inline constexpr size_t kLcaiMaxPortEntries = 1 << 12;

// Upper bound on the number of ports summed over all functions and both
// directions. Bounds the parsing work even when functions share port vectors.
inline constexpr size_t kLcaiMaxTotalPorts = size_t{1} << 16;

// Upper bound on the rank of a port shape.
inline constexpr size_t kLcaiMaxPortRank = 8;

// Upper bound, in bytes, on the length of a function or port name.
inline constexpr size_t kLcaiMaxNameLength = 255;

// Name prefix of the directories that `ExtractedAiModel::Create` creates. The
// remainder of the name is a unique suffix chosen by `mkdtemp(3)`.
inline constexpr absl::string_view kLcaiExtractionDirectoryPrefix =
    "litert_coreai_";

// Name of the `.aimodel` bundle directory that an extraction creates inside
// its extraction directory. A compiled bundle (see `ParseLcaiContainer`) is
// extracted to `main.aimodelc` instead.
inline constexpr absl::string_view kLcaiAiModelDirectoryName = "main.aimodel";

// One regular file of the `.aimodel` bundle, located inside the payload that
// was passed to `ParseLcaiPayload`.
struct LcaiFileRange {
  // Validated relative POSIX path of the file inside the bundle, for example
  // "weights/main.mlirb". Every component is non-empty, is neither "." nor
  // "..", is at most `kLcaiMaxPathComponentLength` bytes long, is valid UTF-8
  // and contains no '/', '\\' or NUL byte.
  std::string path;
  // Byte offset of the first content byte, relative to the start of the
  // payload (not to `data_offset`). Always a multiple of `kLcaiAlignment` and
  // always within the payload.
  size_t offset;
  // Number of content bytes. May be zero. `offset + size` never exceeds the
  // payload size.
  size_t size;
};

// One argument or result of a compiled function.
struct LcaiPortSpec {
  // Validated port name: non-empty, valid UTF-8 without NUL bytes, at most
  // `kLcaiMaxNameLength` bytes, unique among the ports of the same direction.
  std::string name;
  // Static shape of at most `kLcaiMaxPortRank` dimensions; every dimension is
  // non-negative. Empty for scalars.
  std::vector<int64_t> shape;
  // Element type; always one of the schema's enumerators.
  schema::LcaiElementType element_type;
};

// One function of the bundle with its port contract. The i-th input (output)
// binds the i-th input (output) tensor of the dispatch op that names the
// function.
struct LcaiFunctionSpec {
  // Validated entry point name, subject to the same rules as port names and
  // unique within the container.
  std::string name;
  std::vector<LcaiPortSpec> inputs;
  std::vector<LcaiPortSpec> outputs;
};

// Everything a container declares: the packed files and the port contract.
struct LcaiContainer {
  // The packed files, in manifest order.
  std::vector<LcaiFileRange> files;
  // The functions, in manifest order. Empty when the container carries no
  // port contract (containers written before the `functions` field existed).
  std::vector<LcaiFunctionSpec> functions;
};

// Validates `payload` as an LCAI container and returns the files it packs and
// the functions it declares, without copying any file contents. The returned
// file ranges only index into `payload`; they hold no reference to it.
//
// Only the manifest is handed to the FlatBuffers verifier, so arbitrarily
// large file contents are never scanned. The payload must satisfy every rule of
// the format: `payload.data()` is aligned to `kLcaiAlignment`, the container
// starts with a size prefix and the "LCAI" identifier, the manifest verifies,
// `data_offset` is aligned and lies between the end of the manifest and the end
// of the payload, every file range is aligned, lies inside the payload and does
// not overlap any other file range, every path is valid, no two paths are
// equal, no path names a directory that another path uses as a file, the
// bundle is not both portable (root `main.mlirb`) and compiled (one root
// `main-<soc>.mlirb`) nor compiled for several device architectures, and the
// port contract, if present, respects the limits above with valid, unique
// function names, valid port names that are unique per direction, non-negative
// dimensions and known element types.
//
// Returns `kLiteRtStatusErrorInvalidArgument` if any of the rules above is
// violated or the payload is empty,
// `kLiteRtStatusErrorIncompatibleByteCodeVersion` if the manifest declares a
// version other than `kLcaiContainerVersion`.
Expected<LcaiContainer> ParseLcaiContainer(absl::Span<const uint8_t> payload);

// Validates `payload` exactly like `ParseLcaiContainer` and returns the files
// it packs, in manifest order. A malformed port contract is rejected here too,
// so a container that this function accepts is accepted by every reader.
Expected<std::vector<LcaiFileRange>> ParseLcaiPayload(
    absl::Span<const uint8_t> payload);

// Writes the files packed in `payload` below `aimodel_directory`, creating that
// directory and any intermediate directories (mode 0700) and every file
// (mode 0600, created with `O_EXCL | O_NOFOLLOW` so that a pre-existing entry
// or a symlink planted at the destination makes the call fail instead of being
// followed). `aimodel_directory` itself must not exist yet; its parent must
// exist and be writable. On any failure, everything that was created below
// `aimodel_directory`, including the directory itself, is removed again before
// the error is returned.
//
// Returns `kLiteRtStatusErrorInvalidArgument` or
// `kLiteRtStatusErrorIncompatibleByteCodeVersion` as `ParseLcaiPayload` does,
// `kLiteRtStatusErrorAlreadyExists` if `aimodel_directory` already exists and
// `kLiteRtStatusErrorFileIO` for any other filesystem failure.
Expected<void> ExtractLcaiPayload(absl::Span<const uint8_t> payload,
                                  absl::string_view aimodel_directory);

// A `.aimodel` bundle materialized on disk from an LCAI container, together
// with the private directory that holds it. The object owns that directory:
// it is removed, with everything below it, when the object is destroyed. Keep
// the object alive for as long as the CoreAI runtime may read from
// `aimodel_path()`.
//
// Move-only. A moved-from object owns nothing and removes nothing. Instances
// may be used from any thread, but a single instance must not be destroyed
// while another thread still uses its paths.
class ExtractedAiModel {
 public:
  // Creates a private extraction directory under `parent_directory` and
  // extracts `payload` into `<that directory>/main.aimodel` with
  // `ExtractLcaiPayload` (`main.aimodelc` for a compiled bundle, see
  // `ParseLcaiContainer`). An empty `parent_directory` selects the system
  // temporary directory (`std::filesystem::temp_directory_path()`, which honors
  // `TMPDIR`).
  //
  // When `keep_directory` is `false` (default):
  // - If a trusted cache directory
  //   `<parent_directory>/litert_coreai_cache_<digest>/main.aimodel` already
  //   exists from an earlier `keep_directory = true` call, adopts it without
  //   re-extracting and removes it when this object is destroyed.
  // - Otherwise, creates a uniquely named directory
  //   `<parent_directory>/litert_coreai_XXXXXX` (mode 0700, chosen by
  //   `mkdtemp(3)`), extracts `payload`, and removes the directory when this
  //   object is destroyed.
  //
  // When `keep_directory` is `true`:
  // - Uses the deterministic content-addressed directory
  //   `<parent_directory>/litert_coreai_cache_<digest>/main.aimodel` (reusing
  //   it if trusted) and preserves it on disk when this object is destroyed
  //   so subsequent processes can hit `AIModelCache.default`.
  //
  // The cache is Apple-only, like the CoreAI runtime; on other platforms every
  // call extracts privately as if `keep_directory` were `false`.
  //
  // `<digest>` is the hex SHA-256 of `payload`. A cache directory is trusted if
  // it is a real directory of the current user that nobody else can access and
  // holds every packed file with its declared size. An untrusted one is never
  // adopted, changed or removed; if it holds the name, `keep_directory = true`
  // extracts privately as if it were `false` (`keep_directory()` is `false`).
  //
  // Returns `kLiteRtStatusErrorInvalidArgument` or
  // `kLiteRtStatusErrorIncompatibleByteCodeVersion` if the payload is not a
  // valid container, and `kLiteRtStatusErrorFileIO` if the directory cannot be
  // created or populated. Nothing is left on disk when an error is returned.
  static Expected<ExtractedAiModel> Create(
      absl::Span<const uint8_t> payload,
      absl::string_view parent_directory = "", bool keep_directory = false);

  ExtractedAiModel(ExtractedAiModel&& other) noexcept
      : root_directory_(std::exchange(other.root_directory_, {})),
        aimodel_path_(std::exchange(other.aimodel_path_, {})),
        functions_(std::exchange(other.functions_, {})),
        keep_directory_(std::exchange(other.keep_directory_, false)) {}
  ExtractedAiModel& operator=(ExtractedAiModel&& other) noexcept;
  ExtractedAiModel(const ExtractedAiModel&) = delete;
  ExtractedAiModel& operator=(const ExtractedAiModel&) = delete;

  // Removes `root_directory()` and everything below it unless
  // `keep_directory()` is true. Removal failures are logged, not reported.
  ~ExtractedAiModel();

  // Path of the extracted `.aimodel` bundle directory, suitable for passing to
  // the CoreAI runtime. Empty for a moved-from object.
  const std::string& aimodel_path() const { return aimodel_path_; }

  // Path of the owned extraction directory, the parent of `aimodel_path()`.
  // Empty for a moved-from object.
  const std::string& root_directory() const { return root_directory_; }

  // Whether `root_directory()` is preserved on disk when this object is
  // destroyed.
  bool keep_directory() const { return keep_directory_; }

  // The port contract declared by the container, in manifest order. Empty if
  // the container carries none, and for a moved-from object.
  const std::vector<LcaiFunctionSpec>& functions() const { return functions_; }

 private:
  explicit ExtractedAiModel(std::string root_directory,
                            std::string aimodel_path,
                            std::vector<LcaiFunctionSpec> functions,
                            bool keep_directory = false)
      : root_directory_(std::move(root_directory)),
        aimodel_path_(std::move(aimodel_path)),
        functions_(std::move(functions)),
        keep_directory_(keep_directory) {}

  // Removes the owned directory tree, if any (and if `!keep_directory_`), and
  // leaves the object empty.
  void Reset();

  std::string root_directory_;
  std::string aimodel_path_;
  std::vector<LcaiFunctionSpec> functions_;
  bool keep_directory_ = false;
};

}  // namespace litert::apple_coreai

#endif  // ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_UTILS_LCAI_EXTRACTION_UTIL_H_
