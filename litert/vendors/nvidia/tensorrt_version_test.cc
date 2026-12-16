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

#include "litert/vendors/nvidia/tensorrt_version.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::AllOf;
using ::testing::HasSubstr;

constexpr TensorRtVersion k171 = {1, 7, 1, 116};
constexpr TensorRtVersion k181 = {1, 8, 1, 40};

TEST(TensorRtVersionTest, DecodesWhatTheRuntimeReports) {
  // getInferLibVersion() and getInferLibBuildVersion() of the two SDKs.
  EXPECT_EQ(TensorRtVersionFromRuntime(10701, 116), k171);
  EXPECT_EQ(TensorRtVersionFromRuntime(10801, 40), k181);
  EXPECT_EQ(TensorRtVersionFromRuntime(21203, 7),
            (TensorRtVersion{2, 12, 3, 7}));
  EXPECT_EQ(TensorRtVersionFromRuntime(10000, 0),
            (TensorRtVersion{1, 0, 0, 0}));
}

TEST(TensorRtVersionTest, FormatsFourComponents) {
  EXPECT_EQ(TensorRtVersionString(k171), "1.7.1.116");
  EXPECT_EQ(TensorRtVersionString(k181), "1.8.1.40");
  EXPECT_EQ(TensorRtVersionString({}), "0.0.0.0");
}

TEST(TensorRtVersionTest, VersionLine) {
  EXPECT_EQ(TensorRtRuntimeVersionLine(k181, k171,
                                       "/opt/sdk/lib/libtensorrt_rtx.so.1.8.1"),
            "NVIDIA TensorRT-RTX runtime version 1.8.1.40 (headers 1.7.1.116) "
            "library=/opt/sdk/lib/libtensorrt_rtx.so.1.8.1");
  EXPECT_EQ(TensorRtRuntimeVersionLine(k171, k171, ""),
            "NVIDIA TensorRT-RTX runtime version 1.7.1.116 (headers 1.7.1.116) "
            "library=unknown");
}

TEST(TensorRtVersionTest, ReleaseOrderIgnoresTheBuild) {
  EXPECT_TRUE(TensorRtReleaseIsOlder(k171, k181));  // Though 116 > 40.
  EXPECT_FALSE(TensorRtReleaseIsOlder(k181, k171));
  EXPECT_TRUE(TensorRtReleaseIsOlder({1, 9, 9, 999}, {2, 0, 0, 0}));
  EXPECT_TRUE(TensorRtReleaseIsOlder({1, 7, 0, 500}, k171));
  EXPECT_FALSE(TensorRtReleaseIsOlder({1, 7, 1, 100}, k171));
  EXPECT_FALSE(TensorRtReleaseIsOlder(k171, {1, 7, 1, 100}));
  EXPECT_FALSE(TensorRtReleaseIsOlder(k171, k171));
}

// (headers, runtime) -> accepted?
TEST(TensorRtVersionTest, CompatibilityTable) {
  struct Case {
    TensorRtVersion headers;
    TensorRtVersion runtime;
    bool compatible;
  };
  const Case cases[] = {
      {k171, k171, true},
      {k181, k181, true},
      // A newer release of the same major version.
      {k171, k181, true},
      {k171, {1, 7, 2, 0}, true},
      // Another build of the headers' release, older or newer.
      {k171, {1, 7, 1, 100}, true},
      {k171, {1, 7, 1, 117}, true},
      // An older release.
      {k181, k171, false},
      {k171, {1, 6, 9, 999}, false},
      {k171, {1, 7, 0, 500}, false},
      // Another major version, newer or older.
      {k171, {2, 0, 0, 1}, false},
      {{2, 0, 0, 1}, k181, false},
  };
  for (const Case& c : cases) {
    EXPECT_EQ(TensorRtRuntimeIncompatibility(c.runtime, c.headers).empty(),
              c.compatible)
        << "headers " << TensorRtVersionString(c.headers) << ", runtime "
        << TensorRtVersionString(c.runtime);
  }
}

TEST(TensorRtVersionTest, OlderRuntimeIsRefusedWithBothVersions) {
  EXPECT_THAT(TensorRtRuntimeIncompatibility(k171, k181),
              AllOf(HasSubstr("older than the headers"),
                    HasSubstr("runtime version 1.7.1.116"),
                    HasSubstr("headers 1.8.1.40")));
  EXPECT_THAT(TensorRtRuntimeIncompatibility({1, 6, 9, 999}, k171),
              AllOf(HasSubstr("older than the headers"),
                    HasSubstr("runtime version 1.6.9.999"),
                    HasSubstr("headers 1.7.1.116")));
}

TEST(TensorRtVersionTest, AnotherMajorIsRefusedWithBothVersions) {
  // Newer major.
  EXPECT_THAT(TensorRtRuntimeIncompatibility({2, 0, 0, 1}, k181),
              AllOf(HasSubstr("another major version"),
                    HasSubstr("runtime version 2.0.0.1"),
                    HasSubstr("headers 1.8.1.40")));
  // Older major: reported as the major mismatch it is.
  EXPECT_THAT(TensorRtRuntimeIncompatibility(k181, {2, 0, 0, 1}),
              AllOf(HasSubstr("another major version"),
                    HasSubstr("runtime version 1.8.1.40"),
                    HasSubstr("headers 2.0.0.1")));
}

TEST(TensorRtVersionTest, RanksTheRuntimeLibraryAmongLoadedObjects) {
  // Without the variable: the library's own names.
  for (const char* name :
       {"libtensorrt_rtx.so", "libtensorrt_rtx.so.1",
        "libtensorrt_rtx.so.1.8.1", "tensorrt_rtx_1_8.dll"}) {
    EXPECT_EQ(TensorRtRtxLibraryFileNameRank(name, nullptr), 1) << name;
    EXPECT_EQ(TensorRtRtxLibraryFileNameRank(name, ""), 1) << name;
  }
  for (const char* name :
       {"libtensorrt_onnxparser_rtx.so.1", "libtensorrt_shim.so",
        "libLiteRtDispatch_Nvidia.so", "libc.so.6", ""}) {
    EXPECT_EQ(TensorRtRtxLibraryFileNameRank(name, nullptr), 0) << name;
  }
  // The file the variable names ranks first, whatever it is called; only the
  // last component of the variable's value counts.
  EXPECT_EQ(TensorRtRtxLibraryFileNameRank("libtrt_custom.so",
                                           "/opt/x/libtrt_custom.so"),
            2);
  EXPECT_EQ(
      TensorRtRtxLibraryFileNameRank("libtrt_custom.so", "libtrt_custom.so"),
      2);
  EXPECT_EQ(TensorRtRtxLibraryFileNameRank("libtensorrt_rtx.so.1",
                                           "/sdk/lib/libtensorrt_rtx.so.1"),
            2);
  // Another library still ranks by its own name.
  EXPECT_EQ(TensorRtRtxLibraryFileNameRank("libtensorrt_rtx.so.1",
                                           "/opt/x/libtrt_custom.so"),
            1);
  EXPECT_EQ(
      TensorRtRtxLibraryFileNameRank("libc.so.6", "/opt/x/libtrt_custom.so"),
      0);
  // A directory of the variable's value is not a file name.
  EXPECT_EQ(TensorRtRtxLibraryFileNameRank("x", "/opt/x/libtrt_custom.so"), 0);
  EXPECT_EQ(TensorRtRtxLibraryFileNameRank("", "/opt/x/"), 0);
}

}  // namespace
}  // namespace litert::nvidia
