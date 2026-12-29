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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_WEIGHT_STREAM_SOURCES_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_WEIGHT_STREAM_SOURCES_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/external_weight_loader_litert.h"

// The weight stream source table of a compiled model: where its streamed
// external buffers are in files.
//
// A streamed external buffer (an expert bank, see
// weight_loader/streaming/stream_packing.h) is never mapped for a compiled
// model. The compiled model locates each one in a file instead, when it is
// created, and tells the compiler plugin and the dispatch library with this
// table, which it attaches to the model's options as an opaque node
// (c/internal/litert_weight_stream_sources.h) for the time of the creation.

namespace litert::internal {

// What the two opaque nodes of weight streaming hash to. They are constants:
// the nodes say how and from where a model reads its streamed weights, never
// what it compiles to, so nothing in them may change a compilation cache key
// (and the table is binary: it must not be hashed as a string).
inline constexpr uint64_t kWeightStreamSourcesNodeHash = 0x7773735F74626C31u;
inline constexpr uint64_t kWeightStreamingOptionsNodeHash = 0x7773735F6F707431u;

// A streamed external buffer of a model, before it is located.
struct StreamedBufferInfo {
  // The id of the buffer in the model's external buffers.
  uint32_t external_buffer_id = 0;
  // The id of the buffer of the constant in the model being compiled
  // (LiteRtGetWeightsBufferId), -1 if no constant of it refers to the buffer.
  int32_t model_buffer_id = -1;
  std::string packing;
  // The name of the external buffer group of the buffer.
  std::string group_name;
  // Where the buffer is in its group, bytes.
  uint64_t group_offset = 0;
  uint64_t length = 0;
};

// Where an external buffer group is, as the weight streaming options say:
// bytes [offset, offset + length) of the file `path`; length 0 means to the
// end of the file.
struct WeightBankDescriptor {
  std::string group_name;
  std::string path;
  uint64_t offset = 0;
  uint64_t length = 0;
};

class WeightStreamSources {
 public:
  // Locates every buffer of `buffers` in a file and builds the table. A
  // buffer is located by, in this order:
  //   1. the descriptor of `banks` for its group: byte `group_offset` of the
  //      buffer is byte `offset + group_offset` of the descriptor's file;
  //   2. `loader->GetExternalWeightFileRange()` (`loader` may be null).
  // A buffer that neither locates, or whose file is shorter than the buffer
  // needs, fails with kLiteRtStatusErrorFileIO and a message that names the
  // group: a missing or truncated bank is found when the model is created,
  // not when the first record is read from its tail.
  //
  // The descriptors, handles and paths in the table are those of `banks` and
  // of `loader`: the table is valid while they are. A buffer that is listed
  // more than once (by its external buffer id) is located once.
  static Expected<std::unique_ptr<WeightStreamSources>> Build(
      std::vector<StreamedBufferInfo> buffers,
      const std::vector<WeightBankDescriptor>& banks,
      weight_loader::WeightLoader* loader);

  WeightStreamSources(const WeightStreamSources&) = delete;
  WeightStreamSources& operator=(const WeightStreamSources&) = delete;

  // The table: the payload of the opaque node. Valid while this object is.
  const LiteRtWeightStreamSources* table() const { return &table_; }

  size_t size() const { return sources_.size(); }

  // Sets `model_buffer_id` of every source to -1: the model that the ids
  // belong to has been compiled (or dropped), and the consumers that follow,
  // the dispatch library, identify buffers by `external_buffer_id`.
  void ClearModelBufferIds();

  // Creates the opaque node that carries the table: identifier
  // LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, the table as its payload (which
  // the node does not own), and a hash function that returns
  // kWeightStreamSourcesNodeHash. The caller owns the node.
  Expected<LiteRtOpaqueOptions> CreateOptionsNode() const;

 private:
  WeightStreamSources() = default;

  // The strings that the sources point at. A deque: growing it does not move
  // the strings that are already there.
  std::deque<std::string> strings_;
  std::vector<LiteRtWeightStreamSource> sources_;
  LiteRtWeightStreamSources table_ = {};
};

// The bank descriptors of the weight streaming options in the list `options`
// (c/options/litert_weight_streaming_options.h), none if the list has no such
// options. Fails if the options do not parse.
Expected<std::vector<WeightBankDescriptor>> GetWeightBankDescriptors(
    LiteRtOpaqueOptions options);

// Gives every weight streaming options node of the list `options` a hash
// function that returns kWeightStreamingOptionsNodeHash, so that the values
// in it do not change a compilation cache key. Returns how many nodes there
// were.
int SetConstantHashOnWeightStreamingOptions(LiteRtOpaqueOptions options);

// Removes the weight stream sources node from the end of the list
// `*options`, where the compiled model appended it. Returns false, and
// removes nothing, if the list has such a node elsewhere than at its end.
bool PopWeightStreamSourcesNode(LiteRtOpaqueOptions* options);

}  // namespace litert::internal

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_WEIGHT_STREAM_SOURCES_H_
