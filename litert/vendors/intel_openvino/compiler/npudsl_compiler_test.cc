// Copyright 2026 Intel Corporation.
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

#include "litert/vendors/intel_openvino/compiler/npudsl_compiler.h"

#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <map>
#include <string>
#include <system_error>  // NOLINT
#include <vector>

#include <gtest/gtest.h>

namespace litert::openvino::npudsl {
namespace {

namespace fs = std::filesystem;

void WriteFile(const fs::path& path, const std::string& content) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void WriteToyPackage(const fs::path& dir, const std::string& device_key,
                     bool with_aux = false) {
  std::string pipeline = with_aux
                             ? R"(, "pipeline": {
                                   "long_rope": {"from": 32, "table": "Rope", "file": "rope_long.bin"},
                                   "ngram_embedding": {"index": "ngram.idx"}
                                 })"
                             : "";
  std::string manifest =
      R"({"format":"npudsl-model","version":1,"name":"toy","target":{"device_key":")" +
      device_key +
      R"("},"limits":{"vocab":37,"max_seq":64},"kernels":{"decode":{"name":"toy_decode"},"prefill":{"name":"toy_prefill"}},"package":{"index":"idx.txt","globals":"g.bin","layers":["l0.bin"]})" +
      pipeline + "}";
  WriteFile(dir / "model.json", manifest);
  WriteFile(dir / ("npu" + device_key + "_toy_decode.elf"), "ELF-D");
  WriteFile(dir / ("npu" + device_key + "_toy_prefill.elf"), "ELF-P");
  WriteFile(dir / "idx.txt", "g.bin E 0 4\n");
  WriteFile(dir / "g.bin", "\x01\x02\x03\x04");
  WriteFile(dir / "l0.bin", std::string(100, '\x05'));
  if (with_aux) {
    WriteFile(dir / "rope_long.bin", "ROPE");
    WriteFile(dir / "ngram.idx", "ngram_table.bin\n4 0 16\n");
    WriteFile(dir / "ngram_table.bin", "NGRAM");
  }
}

std::map<std::string, std::string> ParseBundle(const std::string& b) {
  EXPECT_GE(b.size(), 16u);
  EXPECT_EQ(std::memcmp(b.data(), "NPUDSL\0\0", 8), 0);
  uint32_t version = 0, count = 0;
  std::memcpy(&version, b.data() + 8, 4);
  std::memcpy(&count, b.data() + 12, 4);
  EXPECT_EQ(version, 1u);
  std::map<std::string, std::string> files;
  size_t at = 16;
  for (uint32_t i = 0; i < count; ++i) {
    uint64_t off = 0, size = 0;
    uint32_t len = 0;
    std::memcpy(&off, b.data() + at, 8);
    std::memcpy(&size, b.data() + at + 8, 8);
    std::memcpy(&len, b.data() + at + 16, 4);
    std::string name(b.data() + at + 20, len);
    at += ((20 + static_cast<size_t>(len) + 7) / 8) * 8;
    EXPECT_EQ(off % 64u, 0u);
    EXPECT_LE(off + size, b.size());
    files[name] = b.substr(static_cast<size_t>(off), static_cast<size_t>(size));
  }
  return files;
}

TEST(NpuDslCompilerTest, FormatCallInfoDefaultAndReordered) {
  LlmSubgraphInfo decode_default{true, 0, 1, 0, 1, 262144};
  EXPECT_EQ(FormatCallInfo(decode_default), "decode");

  LlmSubgraphInfo prefill_default{false, 0, 1, -1, 1024, 0};
  EXPECT_EQ(FormatCallInfo(prefill_default), "prefill");

  LlmSubgraphInfo decode_reordered{true, 3, 2, 1, 1, 262144};
  EXPECT_EQ(FormatCallInfo(decode_reordered), "decode;3,2,1");

  LlmSubgraphInfo prefill_reordered{false, 5, 4, -1, 128, 0};
  EXPECT_EQ(FormatCallInfo(prefill_reordered), "prefill;5,4");
}

TEST(NpuDslCompilerTest, BuildBundleFromDirectoryAndAuxFiles) {
  const fs::path root = fs::path(::testing::TempDir()) / "npudsl_compiler_test";
  std::error_code ec;
  fs::remove_all(root, ec);
  WriteToyPackage(root / "toy_6010", "6010", /*with_aux=*/true);
  WriteToyPackage(root / "toy_5010", "5010", /*with_aux=*/false);

  // Passing the parent directory expands both packages.
  auto bundle = BuildBundleFromPackages({root.string()});
  ASSERT_TRUE(bundle.HasValue()) << bundle.Error().Message();

  const auto files = ParseBundle(bundle.Value());
  EXPECT_EQ(files.at("toy_6010/npu6010_toy_decode.elf"), "ELF-D");
  EXPECT_EQ(files.at("toy_6010/l0.bin"), std::string(100, '\x05'));
  EXPECT_EQ(files.at("toy_6010/rope_long.bin"), "ROPE");
  EXPECT_EQ(files.at("toy_6010/ngram.idx"), "ngram_table.bin\n4 0 16\n");
  EXPECT_EQ(files.at("toy_6010/ngram_table.bin"), "NGRAM");
  EXPECT_EQ(files.at("toy_5010/npu5010_toy_prefill.elf"), "ELF-P");

  fs::remove_all(root, ec);
}

TEST(NpuDslCompilerTest, BuildBundleFailsWhenFileMissing) {
  const fs::path root =
      fs::path(::testing::TempDir()) / "npudsl_compiler_missing";
  std::error_code ec;
  fs::remove_all(root, ec);
  WriteToyPackage(root / "toy_6010", "6010");
  fs::remove(root / "toy_6010" / "l0.bin", ec);

  auto bundle = BuildBundleFromPackages({(root / "toy_6010").string()});
  EXPECT_FALSE(bundle.HasValue());

  fs::remove_all(root, ec);
}

}  // namespace
}  // namespace litert::openvino::npudsl
