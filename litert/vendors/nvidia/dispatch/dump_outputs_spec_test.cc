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

#include "litert/vendors/nvidia/dispatch/dump_outputs_spec.h"

#include <cstddef>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(DumpOutputsSpecTest, NullAndEmptyUseDefaults) {
  const auto null_cfg = ParseDumpOutputsSpec(nullptr);
  EXPECT_EQ(null_cfg.dir, "");
  EXPECT_EQ(null_cfg.max_steps, 8);
  EXPECT_EQ(null_cfg.max_bytes, size_t{16} << 20);

  const auto empty_cfg = ParseDumpOutputsSpec("");
  EXPECT_EQ(empty_cfg.dir, "");
  EXPECT_EQ(empty_cfg.max_steps, 8);
  EXPECT_EQ(empty_cfg.max_bytes, size_t{16} << 20);
}

TEST(DumpOutputsSpecTest, PosixPathsWithOptionalLimits) {
  const auto dir_only = ParseDumpOutputsSpec("/tmp/dump_out");
  EXPECT_EQ(dir_only.dir, "/tmp/dump_out");
  EXPECT_EQ(dir_only.max_steps, 8);
  EXPECT_EQ(dir_only.max_bytes, size_t{16} << 20);

  const auto with_steps = ParseDumpOutputsSpec("/tmp/dump_out:12");
  EXPECT_EQ(with_steps.dir, "/tmp/dump_out");
  EXPECT_EQ(with_steps.max_steps, 12);
  EXPECT_EQ(with_steps.max_bytes, size_t{16} << 20);

  const auto with_both = ParseDumpOutputsSpec("/tmp/dump_out:12:64");
  EXPECT_EQ(with_both.dir, "/tmp/dump_out");
  EXPECT_EQ(with_both.max_steps, 12);
  EXPECT_EQ(with_both.max_bytes, size_t{64} << 20);
}

TEST(DumpOutputsSpecTest, WindowsDriveLetterBackslashAndForwardSlash) {
  const auto backslash_only = ParseDumpOutputsSpec(R"(C:\Users\dev\dump_out)");
  EXPECT_EQ(backslash_only.dir, R"(C:\Users\dev\dump_out)");
  EXPECT_EQ(backslash_only.max_steps, 8);
  EXPECT_EQ(backslash_only.max_bytes, size_t{16} << 20);

  const auto backslash_steps =
      ParseDumpOutputsSpec(R"(C:\Users\dev\dump_out:16)");
  EXPECT_EQ(backslash_steps.dir, R"(C:\Users\dev\dump_out)");
  EXPECT_EQ(backslash_steps.max_steps, 16);
  EXPECT_EQ(backslash_steps.max_bytes, size_t{16} << 20);

  const auto backslash_both =
      ParseDumpOutputsSpec(R"(C:\Users\dev\dump_out:16:32)");
  EXPECT_EQ(backslash_both.dir, R"(C:\Users\dev\dump_out)");
  EXPECT_EQ(backslash_both.max_steps, 16);
  EXPECT_EQ(backslash_both.max_bytes, size_t{32} << 20);

  const auto forward_lower = ParseDumpOutputsSpec("d:/work/out:4:128");
  EXPECT_EQ(forward_lower.dir, "d:/work/out");
  EXPECT_EQ(forward_lower.max_steps, 4);
  EXPECT_EQ(forward_lower.max_bytes, size_t{128} << 20);

  const auto drive_root_with_steps = ParseDumpOutputsSpec(R"(C:\:5)");
  EXPECT_EQ(drive_root_with_steps.dir, R"(C:\)");
  EXPECT_EQ(drive_root_with_steps.max_steps, 5);
  EXPECT_EQ(drive_root_with_steps.max_bytes, size_t{16} << 20);

  const auto extended = ParseDumpOutputsSpec(R"(\\?\C:\long\path:9:48)");
  EXPECT_EQ(extended.dir, R"(\\?\C:\long\path)");
  EXPECT_EQ(extended.max_steps, 9);
  EXPECT_EQ(extended.max_bytes, size_t{48} << 20);
}

TEST(DumpOutputsSpecTest, SingleLetterRelativeDirStillSplitsOnColon) {
  const auto rel = ParseDumpOutputsSpec("a:12");
  EXPECT_EQ(rel.dir, "a");
  EXPECT_EQ(rel.max_steps, 12);
  EXPECT_EQ(rel.max_bytes, size_t{16} << 20);

  const auto rel_both = ParseDumpOutputsSpec("x:3:24");
  EXPECT_EQ(rel_both.dir, "x");
  EXPECT_EQ(rel_both.max_steps, 3);
  EXPECT_EQ(rel_both.max_bytes, size_t{24} << 20);
}

TEST(DumpOutputsSpecTest, InvalidOrZeroLimitsFallBackToDefaults) {
  const auto empty_steps = ParseDumpOutputsSpec(R"(C:\tmp\out::32)");
  EXPECT_EQ(empty_steps.dir, R"(C:\tmp\out)");
  EXPECT_EQ(empty_steps.max_steps, 8);
  EXPECT_EQ(empty_steps.max_bytes, size_t{32} << 20);

  const auto zero_and_negative = ParseDumpOutputsSpec(R"(C:\tmp\out:0:-5)");
  EXPECT_EQ(zero_and_negative.dir, R"(C:\tmp\out)");
  EXPECT_EQ(zero_and_negative.max_steps, 8);
  EXPECT_EQ(zero_and_negative.max_bytes, size_t{16} << 20);

  const auto non_numeric = ParseDumpOutputsSpec("/tmp/out:abc:def");
  EXPECT_EQ(non_numeric.dir, "/tmp/out");
  EXPECT_EQ(non_numeric.max_steps, 8);
  EXPECT_EQ(non_numeric.max_bytes, size_t{16} << 20);
}

TEST(DumpOutputsSpecTest, ShortStringsAreSafe) {
  EXPECT_EQ(ParseDumpOutputsSpec("a").dir, "a");
  EXPECT_EQ(ParseDumpOutputsSpec(R"(\)").dir, R"(\)");
  EXPECT_EQ(ParseDumpOutputsSpec(R"(\\)").dir, R"(\\)");
  EXPECT_EQ(ParseDumpOutputsSpec(R"(\\?)").dir, R"(\\?)");
  EXPECT_EQ(ParseDumpOutputsSpec(R"(\\?\)").dir, R"(\\?\)");
  EXPECT_EQ(ParseDumpOutputsSpec("C:").dir, "C");
}

TEST(DumpOutputsSpecTest, GraphDebugTagDisambiguatesMultiModelFunctions) {
  // First context for a function keeps the bare name (single-model compat).
  EXPECT_EQ(FormatGraphDebugTag("tensorrt_partition_1", 0, 1),
            "tensorrt_partition_1");
  // Second model reusing the same function name gets a non-colliding suffix
  // that does not match "<bare>_" DOT prefixes.
  const std::string second = FormatGraphDebugTag("tensorrt_partition_1", 1, 6);
  EXPECT_EQ(second, "tensorrt_partition_1.c6");
  EXPECT_EQ(second.rfind("tensorrt_partition_1_", 0), std::string::npos);
  EXPECT_EQ(FormatGraphDebugTag("tensorrt_partition_0", 2, 9),
            "tensorrt_partition_0.c9");
}

TEST(DumpOutputsSpecTest, PathBasenameHandlesPosixAndWindowsPaths) {
  EXPECT_EQ(PathBasename(""), "");
  EXPECT_EQ(PathBasename("/"), "");
  EXPECT_EQ(PathBasename("model.litertlm"), "model.litertlm");
  EXPECT_EQ(PathBasename("/a/b/model.litertlm"), "model.litertlm");
  EXPECT_EQ(PathBasename("/a/b/dir/"), "dir");
  EXPECT_EQ(PathBasename(R"(C:\models\drafter.tflite)"), "drafter.tflite");
  EXPECT_EQ(PathBasename(R"(C:\models\dir\)"), "dir");
}

}  // namespace
}  // namespace litert::nvidia
