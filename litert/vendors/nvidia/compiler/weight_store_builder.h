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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WEIGHT_STORE_BUILDER_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WEIGHT_STORE_BUILDER_H_

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/bytecode.h"

namespace litert::nvidia {

// Where the plugin of one launch reads its packed weights.
struct TensorRtWeightLocation {
  uint32_t segment = 0;  // index into TensorRtWeightStoreBuilder::segments()
  uint64_t offset = 0;   // of the weights in the segment
};

// One constant buffer of a launch and how its reader takes it.
struct TensorRtWeightMember {
  absl::Span<const uint8_t> bytes;
  // The member starts at a multiple of this many bytes in the segment, and
  // so in device memory: 1 for packed weights, 2 for FP16 scales, 4 for FP32
  // zero points.
  uint32_t alignment = 1;
};

// Where the plugin of one launch reads each of its members.
struct TensorRtWeightPlacement {
  uint32_t segment = 0;  // index into TensorRtWeightStoreBuilder::segments()
  // Of the members in the segment, in their order.
  std::vector<uint64_t> offsets;
};

// Lays out the packed plugin weights of the partitions of one model as
// segments made of pieces of the model file, so that the TensorRT plans can
// be built without the weights and the engines can share them on the device
// (bytecode.h, TensorRtWeightStore).
//
// The weights of a launch are the concatenation of constant buffers of the
// model ("members"), which must be views of the memory-mapped model file
// that still hold what the file holds. A member that is read as a wider type
// than bytes can ask for a start at a multiple of that type's size
// (AddAligned): bytes of padding then precede it where the members before it
// do not end on one.
// Launches with the same members get the same location, whichever partition
// asks: the partitions of one model read the same segments wherever they use
// the same weights. A partition's segments are final once EndPartition() has
// closed the one it was filling; later partitions add segments of their own.
//
// Members are the same when they hold the same bytes, wherever the file keeps
// them: the signatures of a model can each carry a copy of a constant (the
// scales and zero points of blockwise weights), and a member that repeats an
// earlier one is read from the place of the first. A model without such
// copies gets the store it gets without this.
class TensorRtWeightStoreBuilder {
 public:
  struct Segment {
    // A multiple of the granule once the segment is closed.
    uint64_t size = 0;
    bool closed = false;
    // Of the source file and the pieces; set when the segment is closed.
    TensorRtArtifactFingerprint key;
    std::vector<TensorRtWeightPiece> pieces;
  };

  // The launches of a segment start at multiples of this many bytes.
  static constexpr uint64_t kEntryAlignment = 128;

  // What telling the members of identical content apart took.
  struct ContentStats {
    // Members by their place in the file, and those of them that repeat an
    // earlier one.
    uint64_t members = 0;
    uint64_t shared_members = 0;
    uint64_t shared_bytes = 0;
    // Bytes of the file read for it, and the time it took.
    uint64_t bytes_read = 0;
    uint64_t microseconds = 0;
  };

  // A 128-bit digest of `size` bytes at `data`.
  using ContentDigest =
      std::function<TensorRtArtifactFingerprint(const void* data, size_t size)>;

  // `model_path` is the file the model was mapped from, `granule` the CUDA
  // virtual memory granule, and a segment is closed when the next launch
  // would take it past `segment_bytes` (a launch larger than that gets a
  // segment of its own). kLiteRtStatusErrorNotFound if no mapping of the file
  // is found in this process.
  static Expected<std::unique_ptr<TensorRtWeightStoreBuilder>> Create(
      const std::string& model_path, uint64_t granule, uint64_t segment_bytes);

  ~TensorRtWeightStoreBuilder();
  TensorRtWeightStoreBuilder(const TensorRtWeightStoreBuilder&) = delete;
  TensorRtWeightStoreBuilder& operator=(const TensorRtWeightStoreBuilder&) =
      delete;

  // kLiteRtStatusErrorNotFound if a member is not a view of the model file
  // or no longer holds the bytes of the file; the caller then keeps those
  // weights in the plan.
  Expected<TensorRtWeightLocation> Add(
      absl::Span<const absl::Span<const uint8_t>> members);

  // Add() for a launch with members that need an alignment, which gets the
  // offset of each member: the first member starts the launch, and each
  // later one starts at the first multiple of its alignment behind the
  // member before it. Members whose sizes are multiples of their alignment,
  // as arrays of their type are, follow each other without padding when they
  // have the same alignment. With every alignment 1 this is Add().
  // kLiteRtStatusErrorInvalidArgument for an alignment that is not a power
  // of two or is above kEntryAlignment.
  Expected<TensorRtWeightPlacement> AddAligned(
      absl::Span<const TensorRtWeightMember> members);

  // Closes the segment that is being filled.
  void EndPartition();

  const std::vector<Segment>& segments() const { return segments_; }
  uint64_t granule() const { return granule_; }
  const std::string& source_path() const { return source_path_; }
  uint64_t source_size() const { return source_size_; }

  // The offset in the model file of `bytes`, if they are a view of it that
  // holds what the file holds.
  Expected<uint64_t> SourceOffset(absl::Span<const uint8_t> bytes) const;
  const TensorRtAotFileIdentity& source_identity() const {
    return source_identity_;
  }

  // The offset in the model file that the store reads `bytes` from as a
  // member: SourceOffset(), or that of the first member of the same content.
  Expected<uint64_t> SharedSourceOffset(absl::Span<const uint8_t> bytes);

  // Whether members of identical content are one. On unless
  // LITERT_NVIDIA_TENSORRT_WEIGHT_STORE_SHARE_CONTENT=0; set it before the
  // first member is added.
  void set_share_identical_content(bool share) {
    share_identical_content_ = share;
  }
  bool share_identical_content() const { return share_identical_content_; }
  const ContentStats& content_stats() const { return content_stats_; }

  // Replaces the digest that members are told apart by before their bytes
  // are compared. Tests make digests collide with it.
  void SetContentDigestForTesting(ContentDigest digest) {
    content_digest_ = std::move(digest);
  }

 private:
  struct Mapping {
    uintptr_t begin = 0;
    uintptr_t end = 0;
    uint64_t file_offset = 0;
  };

  TensorRtWeightStoreBuilder() = default;

  // A member of content that no earlier member has.
  struct Content {
    uint64_t offset = 0;  // in the model file
    // Of all its bytes, once another member has the same size and probe.
    bool has_digest = false;
    TensorRtArtifactFingerprint digest;
  };

  // Whether the file holds `bytes` at `offset`.
  bool EqualsSource(absl::Span<const uint8_t> bytes, uint64_t offset) const;
  void CloseOpenSegment();

  // Reads `size` bytes of the model file at `offset`.
  bool ReadSource(uint64_t offset, uint8_t* out, size_t size);
  // The digest of a few blocks of the `size` bytes at `offset`, at places
  // that `size` alone decides, or of all of them when they are few
  // (`whole`).
  bool ProbeContent(uint64_t offset, uint64_t size,
                    TensorRtArtifactFingerprint& probe, bool& whole);
  // The digest of all of the `size` bytes at `offset`.
  bool DigestContent(uint64_t offset, uint64_t size,
                     TensorRtArtifactFingerprint& digest);
  // Whether the file holds the same `size` bytes at both offsets.
  bool SameContent(uint64_t first, uint64_t second, uint64_t size);
  // The offset of the first member that holds the `size` bytes at `offset`:
  // `offset` itself for content that no earlier member has.
  uint64_t SharedOffset(uint64_t offset, uint64_t size);
  // SharedOffset() of a member that is seen for the first time.
  uint64_t FindSharedOffset(uint64_t offset, uint64_t size);

  std::string source_path_;
  int source_fd_ = -1;
  uint64_t source_size_ = 0;
  TensorRtAotFileIdentity source_identity_;
  uint64_t granule_ = 0;
  uint64_t segment_bytes_ = 0;
  std::vector<Mapping> mappings_;
  std::vector<Segment> segments_;
  // The segment being filled and its fill, if any.
  bool has_open_segment_ = false;
  uint64_t fill_ = 0;
  // Launches by their members' (source offset, size, offset in the launch).
  std::map<std::vector<std::tuple<uint64_t, uint64_t, uint64_t>>,
           TensorRtWeightLocation>
      locations_;

  bool share_identical_content_ = true;
  ContentDigest content_digest_;
  ContentStats content_stats_;
  // The members seen, by (source offset, size): the offset of the first
  // member of the same content.
  std::map<std::pair<uint64_t, uint64_t>, uint64_t> shared_offsets_;
  // The members of distinct content, by (size, probe).
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>, std::vector<Content>>
      contents_;
  // What ReadSource() fills for the digests and the comparison.
  std::vector<uint8_t> content_buffers_[2];
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WEIGHT_STORE_BUILDER_H_
