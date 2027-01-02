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

#include "tensor/models/common/ml_drift_runtime_backend.h"

#if defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <string>
#include <vector>
#endif

#if defined(__linux__)
#include <gmock/gmock.h>
#endif
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#if defined(__linux__)
#include "absl/status/status_matchers.h"  // from @com_google_absl
#endif
#include "absl/status/statusor.h"  // from @com_google_absl
#if defined(__linux__)
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#endif
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/tensor_api_decoder.h"

namespace litert::tensor::models::common {
namespace {

struct StubConfig {
  int hidden_size = 16;
};

struct StubModelTraits {
  using Config = StubConfig;
  static DecoderLayout Layout(const Config&) { return {}; }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config&, examples::TensorMapping&, int, int) {
    return absl::UnimplementedError("stub");
  }
};

TEST(ToMlDriftGpuApiTest, MapsEveryDecoderGpuApi) {
  EXPECT_EQ(ToMlDriftGpuApi(DecoderGpuApi::kAuto),
            MlDriftBackendOptions::GpuApi::kAuto);
  EXPECT_EQ(ToMlDriftGpuApi(DecoderGpuApi::kNative),
            MlDriftBackendOptions::GpuApi::kNative);
  EXPECT_EQ(ToMlDriftGpuApi(DecoderGpuApi::kWebGpu),
            MlDriftBackendOptions::GpuApi::kWebGpu);
}

TEST(MlDriftRuntimeBackendTest, ReportsNativeSubblockCapabilities) {
  MlDriftRuntimeBackend<StubModelTraits> backend;
  EXPECT_TRUE(backend.SupportsNativeSubblockQuantization());
  EXPECT_FALSE(backend.SupportsNativeSubblockStackedExperts());
}

#if defined(__linux__)
std::string MakeProgramCacheTestDir(const std::string& name, mode_t mode) {
  const std::string dir = absl::StrCat(::testing::TempDir(), "/", name);
  mkdir(dir.c_str(), 0700);
  chmod(dir.c_str(), mode);
  return dir;
}

TEST(MlDriftProgramCacheTest, RoundTripsAndReportsMissingInPrivateDir) {
  const std::string dir = MakeProgramCacheTestDir("clcache_private", 0700);
  const std::string path = absl::StrCat(dir, "/cache.clcache");
  EXPECT_THAT(internal::ReadProgramCacheFileForTesting(path),
              ::absl_testing::StatusIs(absl::StatusCode::kNotFound));

  const std::vector<uint8_t> payload = {1, 2, 3, 4, 5};
  ASSERT_THAT(internal::WriteProgramCacheFileForTesting(path, payload),
              ::absl_testing::IsOk());
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> read_back,
                       internal::ReadProgramCacheFileForTesting(path));
  EXPECT_EQ(read_back, payload);

  const std::vector<uint8_t> updated = {9, 8, 7};
  ASSERT_THAT(internal::WriteProgramCacheFileForTesting(path, updated),
              ::absl_testing::IsOk());
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> read_updated,
                       internal::ReadProgramCacheFileForTesting(path));
  EXPECT_EQ(read_updated, updated);

  struct stat st;
  ASSERT_EQ(lstat(path.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600);
}

TEST(MlDriftProgramCacheTest, RejectsWritableParentDirAndAllowsStickyDir) {
  const std::string dir = MakeProgramCacheTestDir("clcache_writable", 0777);
  const std::string path = absl::StrCat(dir, "/cache.clcache");
  const std::vector<uint8_t> payload = {1, 2, 3};
  for (const mode_t mode : {mode_t{0770}, mode_t{0777}}) {
    chmod(dir.c_str(), mode);
    EXPECT_THAT(internal::WriteProgramCacheFileForTesting(path, payload),
                ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied));
    EXPECT_THAT(internal::ReadProgramCacheFileForTesting(path),
                ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied));
  }

  chmod(dir.c_str(), 01777);
  ASSERT_THAT(internal::WriteProgramCacheFileForTesting(path, payload),
              ::absl_testing::IsOk());
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> read_back,
                       internal::ReadProgramCacheFileForTesting(path));
  EXPECT_EQ(read_back, payload);
}

TEST(MlDriftProgramCacheTest, RejectsSymlinkFifoAndGroupWritableTargets) {
  const std::string dir = MakeProgramCacheTestDir("clcache_files", 0700);
  const std::string target = absl::StrCat(dir, "/target.clcache");
  const std::vector<uint8_t> initial = {42};
  ASSERT_THAT(internal::WriteProgramCacheFileForTesting(target, initial),
              ::absl_testing::IsOk());

  const std::string link = absl::StrCat(dir, "/link.clcache");
  ASSERT_EQ(symlink(target.c_str(), link.c_str()), 0);
  const std::string fifo = absl::StrCat(dir, "/fifo.clcache");
  ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
  const std::string shared = absl::StrCat(dir, "/shared.clcache");
  ASSERT_THAT(internal::WriteProgramCacheFileForTesting(shared, initial),
              ::absl_testing::IsOk());
  chmod(shared.c_str(), 0660);

  const std::string world = absl::StrCat(dir, "/world.clcache");
  ASSERT_THAT(internal::WriteProgramCacheFileForTesting(world, initial),
              ::absl_testing::IsOk());
  chmod(world.c_str(), 0602);

  const std::vector<uint8_t> replacement = {99};
  for (const std::string& bad : {link, fifo, shared, world}) {
    EXPECT_THAT(internal::ReadProgramCacheFileForTesting(bad),
                ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied));
    EXPECT_THAT(internal::WriteProgramCacheFileForTesting(bad, replacement),
                ::absl_testing::StatusIs(absl::StatusCode::kPermissionDenied));
  }
  // Confirm symlink remains intact and its target was not overwritten.
  struct stat link_st;
  ASSERT_EQ(lstat(link.c_str(), &link_st), 0);
  EXPECT_TRUE(S_ISLNK(link_st.st_mode));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> target_after,
                       internal::ReadProgramCacheFileForTesting(target));
  EXPECT_EQ(target_after, initial);
  const std::string nul_path = absl::StrCat(dir, "/cache") + '\0' + ".clcache";
  EXPECT_THAT(internal::ReadProgramCacheFileForTesting(nul_path),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(internal::WriteProgramCacheFileForTesting(nul_path, replacement),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(internal::WriteProgramCacheFileForTesting(
                  absl::StrCat(dir, "/"), replacement),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}
#endif  // defined(__linux__)

}  // namespace
}  // namespace litert::tensor::models::common
