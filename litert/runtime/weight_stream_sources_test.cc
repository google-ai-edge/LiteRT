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

#include "litert/runtime/weight_stream_sources.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/external_weight_loader_litert.h"
#include "weight_loader/weight_file_range.h"

namespace litert::internal {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;

constexpr char kPacking[] = "odml.expert_records.v1";

// Writes a file of `size` bytes and returns its path.
std::string WriteFile(const std::string& name, size_t size) {
  const std::string path = ::testing::TempDir() + "/" + name;
  std::FILE* file = std::fopen(path.c_str(), "wb");
  EXPECT_NE(file, nullptr);
  if (file != nullptr) {
    const std::vector<char> bytes(size, 'w');
    EXPECT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
    EXPECT_EQ(std::fclose(file), 0);
  }
  return path;
}

// A weight loader that knows where some external buffers are, and nothing
// else.
class FakeLoader : public weight_loader::WeightLoader {
 public:
  // The buffer `id` is `length` bytes at `offset` of the file `path`.
  void SetRange(uint32_t id, std::string path, uint64_t offset,
                uint64_t length) {
    Range range;
    range.path = std::move(path);
    range.offset = offset;
    range.length = length;
    ranges_[id] = std::move(range);
  }
  // The buffer `id` is not in a file.
  void SetStatus(uint32_t id, LiteRtStatus status) { statuses_[id] = status; }

  LiteRtStatus GetExternalWeightFileRange(
      uint32_t external_buffer_id,
      weight_loader::WeightFileRange* range) override {
    ++calls;
    if (auto it = statuses_.find(external_buffer_id); it != statuses_.end()) {
      return it->second;
    }
    auto it = ranges_.find(external_buffer_id);
    if (it == ranges_.end()) {
      return kLiteRtStatusErrorNotFound;
    }
    range->path = it->second.path.c_str();
    range->offset = it->second.offset;
    range->length = it->second.length;
    return kLiteRtStatusOk;
  }

  absl::Span<const weight_loader::WeightInfo> GetWeightInfo() const override {
    return {};
  }
  LiteRtStatus PrepareAccess(const weight_loader::WeightAccessRequest&,
                             LiteRtEnvironmentT*) override {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtStatus PrepareAccessForBuffer(uint32_t,
                                      const weight_loader::WeightAccessRequest&,
                                      LiteRtEnvironmentT*) override {
    return kLiteRtStatusErrorUnsupported;
  }
  const weight_loader::WeightInfo* FindWeightInfoByBuffer(
      uint32_t) const override {
    return nullptr;
  }
  uint32_t GetCanonicalExternalBufferId(uint32_t id) const override {
    return id;
  }
  LiteRtStatus SetExternalWeightByBuffer(uint32_t,
                                         weight_loader::WeightAccess) override {
    return kLiteRtStatusErrorUnsupported;
  }
  const weight_loader::WeightAccess* GetExternalWeightByBuffer(
      uint32_t) const override {
    return nullptr;
  }
  LiteRtStatus DiscardExternalWeightByBuffer(uint32_t) override {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtStatus ReleaseExternalWeightByBuffer(uint32_t) override {
    return kLiteRtStatusErrorUnsupported;
  }

  int calls = 0;

 private:
  struct Range {
    std::string path;
    uint64_t offset = 0;
    uint64_t length = 0;
  };
  std::map<uint32_t, Range> ranges_;
  std::map<uint32_t, LiteRtStatus> statuses_;
};

StreamedBufferInfo Buffer(uint32_t id, int32_t model_buffer_id,
                          std::string group, uint64_t group_offset,
                          uint64_t length) {
  StreamedBufferInfo info;
  info.external_buffer_id = id;
  info.model_buffer_id = model_buffer_id;
  info.packing = kPacking;
  info.group_name = std::move(group);
  info.group_offset = group_offset;
  info.length = length;
  return info;
}

WeightBankDescriptor Bank(std::string group, std::string path, uint64_t offset,
                          uint64_t length) {
  WeightBankDescriptor bank;
  bank.group_name = std::move(group);
  bank.path = std::move(path);
  bank.offset = offset;
  bank.length = length;
  return bank;
}

// The status of Build(), and its message in `*message`.
LiteRtStatus BuildStatus(std::vector<StreamedBufferInfo> buffers,
                         const std::vector<WeightBankDescriptor>& banks,
                         weight_loader::WeightLoader* loader,
                         std::string* message = nullptr) {
  auto built = WeightStreamSources::Build(std::move(buffers), banks, loader);
  if (built.HasValue()) {
    return kLiteRtStatusOk;
  }
  if (message != nullptr) {
    *message = built.Error().Message();
  }
  return built.Error().Status();
}

TEST(WeightStreamSourcesTest, LocatesBuffersThroughTheLoader) {
  const std::string path = WriteFile("sources_loader.bin", 5 * 4096);
  FakeLoader loader;
  loader.SetRange(7, path, 4096, 8192);
  loader.SetRange(9, path, 12288 + 100, 4096);
  auto built = WeightStreamSources::Build(
      {Buffer(7, 3, "group_a", 0, 8192), Buffer(9, 5, "group_a", 8292, 4096)},
      /*banks=*/{}, &loader);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  const WeightStreamSources& sources = **built;
  EXPECT_EQ(sources.size(), 2);

  const LiteRtWeightStreamSources* table = sources.table();
  ASSERT_NE(table, nullptr);
  EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(table, 1, 0));
  EXPECT_EQ(table->abi_header.struct_size, sizeof(LiteRtWeightStreamSources));
  EXPECT_EQ(table->abi_header.major_version, 1);
  EXPECT_EQ(table->abi_header.minor_version, 0);
  EXPECT_EQ(table->num_sources, 2);
  EXPECT_EQ(table->source_struct_size, sizeof(LiteRtWeightStreamSource));

  const LiteRtWeightStreamSource* first = LiteRtGetWeightStreamSource(table, 0);
  EXPECT_EQ(first, &table->sources[0]);
  EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(first, 1, 0));
  EXPECT_EQ(first->abi_header.struct_size, sizeof(LiteRtWeightStreamSource));
  EXPECT_EQ(first->external_buffer_id, 7);
  EXPECT_EQ(first->model_buffer_id, 3);
  EXPECT_STREQ(first->packing, kPacking);
  EXPECT_STREQ(first->group_name, "group_a");
  EXPECT_EQ(first->group_offset, 0);
  EXPECT_EQ(first->length, 8192);
  EXPECT_EQ(first->fd, -1);
  EXPECT_EQ(first->os_file_handle, nullptr);
  EXPECT_EQ(std::string(first->path), path);
  EXPECT_EQ(first->file_offset, 4096);
  // The offset in the file is a multiple of 4096.
  EXPECT_EQ(first->flags, LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED);

  const LiteRtWeightStreamSource* second =
      LiteRtGetWeightStreamSource(table, 1);
  EXPECT_EQ(second, &table->sources[1]);
  EXPECT_EQ(second->external_buffer_id, 9);
  EXPECT_EQ(second->model_buffer_id, 5);
  EXPECT_EQ(second->group_offset, 8292);
  EXPECT_EQ(second->file_offset, 12388);
  // ... and this one is not.
  EXPECT_EQ(second->flags, 0);

  // Once the model is compiled its buffer ids mean nothing any more.
  (*built)->ClearModelBufferIds();
  EXPECT_EQ(table->sources[0].model_buffer_id, -1);
  EXPECT_EQ(table->sources[1].model_buffer_id, -1);
  EXPECT_EQ(table->sources[0].external_buffer_id, 7);
}

TEST(WeightStreamSourcesTest, OptionsBankComesBeforeTheLoader) {
  const std::string loader_path = WriteFile("sources_by_loader.bin", 4096);
  const std::string bank_path = WriteFile("sources_by_options.bin", 6 * 4096);
  FakeLoader loader;
  loader.SetRange(7, loader_path, 0, 4096);
  loader.SetRange(8, loader_path, 0, 4096);
  auto built = WeightStreamSources::Build(
      {Buffer(7, 3, "group_a", 4096, 4096), Buffer(8, 4, "group_b", 0, 4096)},
      {Bank("group_c", "/no/such/file", 0, 0),
       Bank("group_a", bank_path, 8192, 3 * 4096)},
      &loader);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  const LiteRtWeightStreamSources* table = (*built)->table();
  // group_a is where the options say: their file, their offset plus the
  // offset of the buffer in the group. The loader is not asked.
  EXPECT_EQ(std::string(table->sources[0].path), bank_path);
  EXPECT_EQ(table->sources[0].file_offset, 8192 + 4096);
  EXPECT_EQ(table->sources[0].fd, -1);
  // group_b has no descriptor: the loader locates it.
  EXPECT_EQ(std::string(table->sources[1].path), loader_path);
  EXPECT_EQ(loader.calls, 1);

  // Options alone are enough: no loader at all.
  auto without_loader = WeightStreamSources::Build(
      {Buffer(7, 3, "group_a", 0, 4096)}, {Bank("group_a", bank_path, 0, 0)},
      /*loader=*/nullptr);
  ASSERT_TRUE(without_loader.HasValue());
  EXPECT_EQ(std::string((*without_loader)->table()->sources[0].path),
            bank_path);
}

TEST(WeightStreamSourcesTest, ABufferThatIsInNoFileFails) {
  const std::string path = WriteFile("sources_some.bin", 4096);
  FakeLoader loader;
  loader.SetStatus(7, kLiteRtStatusErrorUnsupported);  // in host memory
  std::string message;
  EXPECT_EQ(BuildStatus({Buffer(7, 3, "group_in_memory", 0, 4096)}, {}, &loader,
                        &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("group_in_memory"));
  // The loader does not know the buffer.
  EXPECT_EQ(BuildStatus({Buffer(99, 3, "group_unknown", 0, 4096)}, {}, &loader,
                        &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("group_unknown"));
  // No loader and no descriptor.
  EXPECT_EQ(BuildStatus({Buffer(7, 3, "group_nowhere", 0, 4096)}, {}, nullptr,
                        &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("group_nowhere"));
  // The file that the loader names does not exist, or is a directory.
  loader.SetRange(8, ::testing::TempDir() + "/sources_no_such_file.bin", 0,
                  4096);
  EXPECT_EQ(BuildStatus({Buffer(8, 3, "group_missing", 0, 4096)}, {}, &loader,
                        &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("group_missing"));
  loader.SetRange(10, ::testing::TempDir(), 0, 4096);
  EXPECT_EQ(BuildStatus({Buffer(10, 3, "group_dir", 0, 4096)}, {}, &loader),
            kLiteRtStatusErrorFileIO);
  // The loader and the model disagree about the size of the buffer.
  loader.SetRange(11, path, 0, 2048);
  EXPECT_EQ(BuildStatus({Buffer(11, 3, "group_size", 0, 4096)}, {}, &loader,
                        &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("group_size"));
  // One bad buffer fails the table, whatever the others are.
  loader.SetRange(12, path, 0, 4096);
  EXPECT_EQ(BuildStatus({Buffer(12, 3, "group_ok", 0, 4096),
                         Buffer(7, 4, "group_in_memory", 0, 4096)},
                        {}, &loader),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(BuildStatus({Buffer(12, 3, "group_ok", 0, 4096)}, {}, &loader),
            kLiteRtStatusOk);
}

TEST(WeightStreamSourcesTest, ATruncatedFileFails) {
  const std::string path = WriteFile("sources_truncated.bin", 3 * 4096);
  FakeLoader loader;
  std::string message;
  // The buffer ends exactly at the end of the file: fine.
  loader.SetRange(1, path, 4096, 8192);
  EXPECT_EQ(BuildStatus({Buffer(1, 3, "g", 0, 8192)}, {}, &loader),
            kLiteRtStatusOk);
  // One byte more.
  loader.SetRange(2, path, 4097, 8192);
  EXPECT_EQ(
      BuildStatus({Buffer(2, 3, "group_cut", 0, 8192)}, {}, &loader, &message),
      kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("truncated"));
  EXPECT_THAT(message, HasSubstr("group_cut"));
  // Starting beyond the end.
  loader.SetRange(3, path, 4 * 4096, 4096);
  EXPECT_EQ(BuildStatus({Buffer(3, 3, "g", 0, 4096)}, {}, &loader),
            kLiteRtStatusErrorFileIO);
  // An end that does not fit 64 bits.
  loader.SetRange(4, path, std::numeric_limits<uint64_t>::max() - 100, 4096);
  EXPECT_EQ(BuildStatus({Buffer(4, 3, "g", 0, 4096)}, {}, &loader),
            kLiteRtStatusErrorFileIO);

  // The same through the options.
  EXPECT_EQ(BuildStatus({Buffer(5, 3, "g", 4096, 8192)},
                        {Bank("g", path, 0, 0)}, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(BuildStatus({Buffer(5, 3, "g", 4096, 8192)},
                        {Bank("g", path, 1, 0)}, nullptr, &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("truncated"));
  // A bank whose stated length is too short for the buffer, though the file
  // would be long enough.
  EXPECT_EQ(BuildStatus({Buffer(5, 3, "group_short", 4096, 8192)},
                        {Bank("group_short", path, 0, 4096 + 8191)}, nullptr,
                        &message),
            kLiteRtStatusErrorFileIO);
  EXPECT_THAT(message, HasSubstr("group_short"));
  EXPECT_EQ(BuildStatus({Buffer(5, 3, "g", 4096, 8192)},
                        {Bank("g", path, 0, 4096 + 8192)}, nullptr),
            kLiteRtStatusOk);
  // An offset of the bank that wraps with the offset of the buffer.
  EXPECT_EQ(
      BuildStatus({Buffer(5, 3, "g", 4096, 8192)},
                  {Bank("g", path, std::numeric_limits<uint64_t>::max(), 0)},
                  nullptr),
      kLiteRtStatusErrorFileIO);
}

TEST(WeightStreamSourcesTest, ABufferListedTwiceIsLocatedOnce) {
  const std::string path = WriteFile("sources_twice.bin", 4096);
  FakeLoader loader;
  loader.SetRange(7, path, 0, 4096);
  // First without a constant in the model, then with one: the id of the
  // constant is kept.
  auto built = WeightStreamSources::Build(
      {Buffer(7, -1, "g", 0, 4096), Buffer(7, 12, "g", 0, 4096),
       Buffer(7, 13, "g", 0, 4096)},
      {}, &loader);
  ASSERT_TRUE(built.HasValue());
  ASSERT_EQ((*built)->size(), 1);
  EXPECT_EQ((*built)->table()->sources[0].model_buffer_id, 12);
  EXPECT_EQ(loader.calls, 1);

  // No buffers: an empty table.
  auto empty = WeightStreamSources::Build({}, {}, nullptr);
  ASSERT_TRUE(empty.HasValue());
  EXPECT_EQ((*empty)->size(), 0);
  EXPECT_EQ((*empty)->table()->num_sources, 0);
}

uint64_t OtherHash(const void*) { return 4242; }

TEST(WeightStreamSourcesTest, TheNodeHashesToAConstant) {
  const std::string path = WriteFile("sources_node.bin", 2 * 4096);
  FakeLoader loader;
  loader.SetRange(7, path, 0, 4096);
  loader.SetRange(8, path, 4096, 4096);
  auto one =
      WeightStreamSources::Build({Buffer(7, 3, "g", 0, 4096)}, {}, &loader);
  auto two = WeightStreamSources::Build(
      {Buffer(7, 3, "g", 0, 4096), Buffer(8, 4, "g", 4096, 4096)}, {}, &loader);
  ASSERT_TRUE(one.HasValue());
  ASSERT_TRUE(two.HasValue());

  auto node = (*one)->CreateOptionsNode();
  ASSERT_TRUE(node.HasValue());
  const char* identifier = nullptr;
  ASSERT_EQ(LiteRtGetOpaqueOptionsIdentifier(*node, &identifier),
            kLiteRtStatusOk);
  EXPECT_STREQ(identifier, "litert.weight_stream_sources.v1");
  // The payload is the table, which stays with the sources object.
  void* payload = nullptr;
  ASSERT_EQ(LiteRtGetOpaqueOptionsData(*node, &payload), kLiteRtStatusOk);
  EXPECT_EQ(payload, (*one)->table());
  void* found = nullptr;
  ASSERT_EQ(LiteRtFindOpaqueOptionsData(
                *node, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &found),
            kLiteRtStatusOk);
  EXPECT_EQ(found, (*one)->table());

  // Two different tables hash to the same constant: the node has a hash
  // function, and its binary payload is never hashed as a string.
  auto other_node = (*two)->CreateOptionsNode();
  ASSERT_TRUE(other_node.HasValue());
  uint64_t hash = 0;
  uint64_t other_hash = 1;
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(*node, &hash), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(*other_node, &other_hash),
            kLiteRtStatusOk);
  EXPECT_EQ(hash, kWeightStreamSourcesNodeHash);
  EXPECT_EQ(other_hash, kWeightStreamSourcesNodeHash);

  // Destroying the node leaves the table alone.
  LiteRtDestroyOpaqueOptions(*other_node);
  LiteRtDestroyOpaqueOptions(*node);
  EXPECT_EQ((*one)->table()->sources[0].external_buffer_id, 7);
  EXPECT_EQ((*two)->table()->num_sources, 2);
}

// An opaque node with the payload of `streaming` (null: of default options).
LiteRtOpaqueOptions StreamingOptionsNode(
    const LrtWeightStreamingOptions* streaming) {
  LrtWeightStreamingOptions* defaults = nullptr;
  if (streaming == nullptr) {
    EXPECT_EQ(LrtCreateWeightStreamingOptions(&defaults), kLiteRtStatusOk);
    streaming = defaults;
  }
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(streaming, &identifier,
                                                   &payload, &payload_deleter),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions node = nullptr;
  EXPECT_EQ(
      LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter, &node),
      kLiteRtStatusOk);
  LrtDestroyWeightStreamingOptions(defaults);
  return node;
}

LiteRtOpaqueOptions PlainNode(const char* identifier) {
  static char payload[] = "payload";
  LiteRtOpaqueOptions node = nullptr;
  EXPECT_EQ(LiteRtCreateOpaqueOptions(
                identifier, payload, [](void*) {}, &node),
            kLiteRtStatusOk);
  return node;
}

TEST(WeightStreamSourcesTest, ReadsBankDescriptorsFromTheOptions) {
  // No options, and options without weight streaming options.
  auto none = GetWeightBankDescriptors(nullptr);
  ASSERT_TRUE(none.HasValue());
  EXPECT_THAT(*none, IsEmpty());
  LiteRtOpaqueOptions plain = PlainNode("something_else");
  auto unrelated = GetWeightBankDescriptors(plain);
  ASSERT_TRUE(unrelated.HasValue());
  EXPECT_THAT(*unrelated, IsEmpty());

  // Weight streaming options with two banks, behind another node.
  LrtWeightStreamingOptions* streaming = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&streaming), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(streaming, 3),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtAddWeightStreamingOptionsBank(streaming, "group_a",
                                             "/data/a.bank", 4096, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(
      LrtAddWeightStreamingOptionsBank(streaming, "group_b", "/data/b.bank",
                                       uint64_t{1} << 40, uint64_t{1} << 33),
      kLiteRtStatusOk);
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&plain, StreamingOptionsNode(streaming)),
            kLiteRtStatusOk);
  LrtDestroyWeightStreamingOptions(streaming);
  auto banks = GetWeightBankDescriptors(plain);
  ASSERT_TRUE(banks.HasValue());
  ASSERT_THAT(*banks, SizeIs(2));
  EXPECT_EQ((*banks)[0].group_name, "group_a");
  EXPECT_EQ((*banks)[0].path, "/data/a.bank");
  EXPECT_EQ((*banks)[0].offset, 4096);
  EXPECT_EQ((*banks)[0].length, 0);
  EXPECT_EQ((*banks)[1].group_name, "group_b");
  EXPECT_EQ((*banks)[1].path, "/data/b.bank");
  EXPECT_EQ((*banks)[1].offset, uint64_t{1} << 40);
  EXPECT_EQ((*banks)[1].length, uint64_t{1} << 33);
  LiteRtDestroyOpaqueOptions(plain);

  // Options that do not parse are an error, not "no banks".
  static char bad_payload[] = "io_threads = 0\n";
  LiteRtOpaqueOptions bad = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(
                LrtGetWeightStreamingOptionsIdentifier(), bad_payload,
                [](void*) {}, &bad),
            kLiteRtStatusOk);
  auto failed = GetWeightBankDescriptors(bad);
  EXPECT_FALSE(failed.HasValue());
  LiteRtDestroyOpaqueOptions(bad);
}

TEST(WeightStreamSourcesTest, GivesTheStreamingOptionsNodeAConstantHash) {
  LiteRtOpaqueOptions list = PlainNode("first");
  ASSERT_EQ(LiteRtSetOpaqueOptionsHash(list, &OtherHash), kLiteRtStatusOk);
  LiteRtOpaqueOptions streaming_node = StreamingOptionsNode(nullptr);
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, streaming_node), kLiteRtStatusOk);
  LiteRtOpaqueOptions last = PlainNode("last");
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, last), kLiteRtStatusOk);

  uint64_t before_first = 0;
  uint64_t before_last = 0;
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(list, &before_first), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(last, &before_last), kLiteRtStatusOk);
  EXPECT_EQ(before_first, 4242);

  EXPECT_EQ(SetConstantHashOnWeightStreamingOptions(list), 1);
  uint64_t hash = 0;
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(streaming_node, &hash), kLiteRtStatusOk);
  EXPECT_EQ(hash, kWeightStreamingOptionsNodeHash);
  // The other nodes hash as they did: their own function, or the default.
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(list, &hash), kLiteRtStatusOk);
  EXPECT_EQ(hash, before_first);
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(last, &hash), kLiteRtStatusOk);
  EXPECT_EQ(hash, before_last);

  // Nothing to do for a list without such a node, or for no list.
  EXPECT_EQ(SetConstantHashOnWeightStreamingOptions(last), 0);
  EXPECT_EQ(SetConstantHashOnWeightStreamingOptions(nullptr), 0);
  LiteRtDestroyOpaqueOptions(list);
}

TEST(WeightStreamSourcesTest, PopsItsNodeFromTheEndOfTheOptions) {
  const std::string path = WriteFile("sources_pop.bin", 4096);
  FakeLoader loader;
  loader.SetRange(7, path, 0, 4096);
  auto built =
      WeightStreamSources::Build({Buffer(7, 3, "g", 0, 4096)}, {}, &loader);
  ASSERT_TRUE(built.HasValue());
  const auto count = [](LiteRtOpaqueOptions list) {
    int nodes = 0;
    while (list != nullptr) {
      ++nodes;
      if (LiteRtGetNextOpaqueOptions(&list) != kLiteRtStatusOk) {
        break;
      }
    }
    return nodes;
  };

  // The node is the only one: the list is empty afterwards.
  LiteRtOpaqueOptions list = nullptr;
  auto node = (*built)->CreateOptionsNode();
  ASSERT_TRUE(node.HasValue());
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, *node), kLiteRtStatusOk);
  EXPECT_TRUE(PopWeightStreamSourcesNode(&list));
  EXPECT_EQ(list, nullptr);
  // Nothing to pop from an empty list, or from no list.
  EXPECT_TRUE(PopWeightStreamSourcesNode(&list));
  EXPECT_TRUE(PopWeightStreamSourcesNode(nullptr));

  // The node behind the caller's nodes: only it goes.
  list = PlainNode("first");
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, PlainNode("second")),
            kLiteRtStatusOk);
  node = (*built)->CreateOptionsNode();
  ASSERT_TRUE(node.HasValue());
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, *node), kLiteRtStatusOk);
  EXPECT_EQ(count(list), 3);
  EXPECT_TRUE(PopWeightStreamSourcesNode(&list));
  EXPECT_EQ(count(list), 2);
  void* payload = nullptr;
  EXPECT_NE(LiteRtFindOpaqueOptionsData(
                list, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &payload),
            kLiteRtStatusOk);
  // A list without the node is left as it is.
  EXPECT_TRUE(PopWeightStreamSourcesNode(&list));
  EXPECT_EQ(count(list), 2);

  // The node is not at the end: nothing is removed, and the caller is told.
  node = (*built)->CreateOptionsNode();
  ASSERT_TRUE(node.HasValue());
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, *node), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtAppendOpaqueOptions(&list, PlainNode("third")),
            kLiteRtStatusOk);
  EXPECT_FALSE(PopWeightStreamSourcesNode(&list));
  EXPECT_EQ(count(list), 4);
  LiteRtDestroyOpaqueOptions(list);
}

}  // namespace
}  // namespace litert::internal
