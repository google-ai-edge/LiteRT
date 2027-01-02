// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/context_config_builder.h"

#include <cerrno>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include <gtest/gtest.h>
#include "QnnContext.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "GPU/QnnGpuContext.h"  // from @qairt
#include "HTP/QnnHtpContext.h"  // from @qairt
#include "litert/vendors/qualcomm/core/common.h"

namespace qnn {
namespace {

const QnnGpuContext_CustomConfig_t* AsGpuConfig(const QnnContext_Config_t* c) {
  return static_cast<const QnnGpuContext_CustomConfig_t*>(c->customConfig);
}

const QnnHtpContext_CustomConfig_t* AsHtpConfig(const QnnContext_Config_t* c) {
  return static_cast<const QnnHtpContext_CustomConfig_t*>(c->customConfig);
}

TEST(ContextConfigBuilderTest, EmptyBuilderHasOnlyTerminator) {
  const auto configs = ContextConfigsBuilder().Build();
  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 1);
  EXPECT_EQ(span[0], nullptr);
}

TEST(ContextConfigBuilderTest, PriorityConfig) {
  ContextConfigsBuilder builder;
  builder.Emplace<PriorityConfig>(QNN_PRIORITY_HIGH);
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 2);
  EXPECT_EQ(span[1], nullptr);
  EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_OPTION_PRIORITY);
  EXPECT_EQ(span[0]->priority, QNN_PRIORITY_HIGH);
}

TEST(ContextConfigBuilderTest, EnableGraphsConfig) {
  ContextConfigsBuilder builder;
  builder.Emplace<EnableGraphsConfig>(
      std::vector<std::string>{"prefill", "decode"});
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 2);
  EXPECT_EQ(span[1], nullptr);
  EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_ENABLE_GRAPHS);
  const char* const* graphs = span[0]->enableGraphs;
  ASSERT_NE(graphs, nullptr);
  EXPECT_STREQ(graphs[0], "prefill");
  EXPECT_STREQ(graphs[1], "decode");
  EXPECT_EQ(graphs[2], nullptr);
}

TEST(ContextConfigBuilderTest, EnableGraphsConfigSingleGraph) {
  ContextConfigsBuilder builder;
  builder.Emplace<EnableGraphsConfig>(std::vector<std::string>{"only"});
  const auto configs = std::move(builder).Build();

  const char* const* graphs = configs.NullTerminatedConfigs()[0]->enableGraphs;
  ASSERT_NE(graphs, nullptr);
  EXPECT_STREQ(graphs[0], "only");
  EXPECT_EQ(graphs[1], nullptr);
}

struct GpuModeCase {
  GpuPerformanceMode mode;
  QnnGpuContext_PerfHint_t expected;
};

class GpuPerformanceConfigTest : public ::testing::TestWithParam<GpuModeCase> {
};

TEST_P(GpuPerformanceConfigTest, MapsModeToPerfHint) {
  ContextConfigsBuilder builder;
  builder.Emplace<GpuPerformanceConfig>(GetParam().mode);
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 2);
  EXPECT_EQ(span[1], nullptr);
  EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_OPTION_CUSTOM);
  const auto* gpu = AsGpuConfig(span[0]);
  ASSERT_NE(gpu, nullptr);
  EXPECT_EQ(gpu->option, QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT);
  EXPECT_EQ(gpu->perfHint, GetParam().expected);
}

INSTANTIATE_TEST_SUITE_P(
    AllModes, GpuPerformanceConfigTest,
    ::testing::Values(
        GpuModeCase{GpuPerformanceMode::kHigh, QNN_GPU_CONTEXT_PERF_HINT_HIGH},
        GpuModeCase{GpuPerformanceMode::kNormal,
                    QNN_GPU_CONTEXT_PERF_HINT_NORMAL},
        GpuModeCase{GpuPerformanceMode::kLow, QNN_GPU_CONTEXT_PERF_HINT_LOW},
        // kDefault follows the QNN default, which is HIGH.
        GpuModeCase{GpuPerformanceMode::kDefault,
                    QNN_GPU_CONTEXT_PERF_HINT_HIGH}));

class HtpWeightSharingConfigTest : public ::testing::TestWithParam<bool> {};

TEST_P(HtpWeightSharingConfigTest, SetsEnabledFlag) {
  ContextConfigsBuilder builder;
  builder.Emplace<HtpWeightSharingConfig>(GetParam());
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 2);
  EXPECT_EQ(span[1], nullptr);
  EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_OPTION_CUSTOM);
  const auto* htp = AsHtpConfig(span[0]);
  ASSERT_NE(htp, nullptr);
  EXPECT_EQ(htp->option, QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED);
  EXPECT_EQ(htp->weightSharingEnabled, GetParam());
}

INSTANTIATE_TEST_SUITE_P(EnabledAndDisabled, HtpWeightSharingConfigTest,
                         ::testing::Bool());

TEST(ContextConfigBuilderTest, HtpFileReadMemoryBudgetConfig) {
  ContextConfigsBuilder builder;
  builder.Emplace<HtpFileReadMemoryBudgetConfig>(16);
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 2);
  EXPECT_EQ(span[1], nullptr);
  EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_OPTION_CUSTOM);
  const auto* htp = AsHtpConfig(span[0]);
  ASSERT_NE(htp, nullptr);
  EXPECT_EQ(htp->option, QNN_HTP_CONTEXT_CONFIG_OPTION_FILE_READ_MEMORY_BUDGET);
  EXPECT_EQ(htp->fileReadMemoryBudgetInMb, 16);
}

class HtpInitAccelerationConfigTest : public ::testing::TestWithParam<bool> {};

TEST_P(HtpInitAccelerationConfigTest, SetsEnabledFlag) {
  ContextConfigsBuilder builder;
  builder.Emplace<HtpInitAccelerationConfig>(GetParam());
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 2);
  EXPECT_EQ(span[1], nullptr);
  EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_OPTION_CUSTOM);
  const auto* htp = AsHtpConfig(span[0]);
  ASSERT_NE(htp, nullptr);
  EXPECT_EQ(htp->option, QNN_HTP_CONTEXT_CONFIG_OPTION_INIT_ACCELERATION);
  EXPECT_EQ(htp->initAcceleration, GetParam());
}

INSTANTIATE_TEST_SUITE_P(EnabledAndDisabled, HtpInitAccelerationConfigTest,
                         ::testing::Bool());

#if !defined(_WIN32)
TEST(ContextConfigBuilderTest, HtpConcurrentDeserializationPatchConfig) {
  const std::filesystem::path patch_path =
      std::filesystem::path(::testing::TempDir()) / "context.patch";
  std::filesystem::remove(patch_path);
  int patch_fd = -1;
  {
    auto patch_config =
        HtpConcurrentDeserializationPatchConfig::Open(patch_path.string());
    ASSERT_TRUE(patch_config.has_value());
    EXPECT_TRUE(std::filesystem::exists(patch_path));

    ContextConfigsBuilder builder;
    builder.Emplace<HtpConcurrentDeserializationPatchConfig>(
        std::move(*patch_config));
    const auto configs = std::move(builder).Build();

    const auto span = configs.NullTerminatedConfigs();
    ASSERT_EQ(span.size(), 2);
    EXPECT_EQ(span[1], nullptr);
    EXPECT_EQ(span[0]->option, QNN_CONTEXT_CONFIG_OPTION_CUSTOM);
    const auto* htp = AsHtpConfig(span[0]);
    ASSERT_NE(htp, nullptr);
    EXPECT_EQ(htp->option,
              QNN_HTP_CONTEXT_CONFIG_OPTION_CONCURRENT_DESERIALIZATION_PATCH);
    patch_fd = htp->concurrentDeserializationPatchFd;
    EXPECT_NE(fcntl(patch_fd, F_GETFD), -1);

    // Another open of the same file cannot take the lock while it is held.
    const int other_fd = open(patch_path.c_str(), O_RDWR);
    ASSERT_GE(other_fd, 0);
    EXPECT_NE(flock(other_fd, LOCK_EX | LOCK_NB), 0);
    EXPECT_EQ(errno, EWOULDBLOCK);
    close(other_fd);
  }
  EXPECT_EQ(fcntl(patch_fd, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);

  const int other_fd = open(patch_path.c_str(), O_RDWR);
  ASSERT_GE(other_fd, 0);
  EXPECT_EQ(flock(other_fd, LOCK_EX | LOCK_NB), 0);
  close(other_fd);
}

TEST(ContextConfigBuilderTest,
     HtpConcurrentDeserializationPatchConfigOpenFailure) {
  const std::filesystem::path patch_path =
      std::filesystem::path(::testing::TempDir()) / "missing_dir" /
      "context.patch";
  EXPECT_FALSE(
      HtpConcurrentDeserializationPatchConfig::Open(patch_path.string()));
}
#endif

// Many entries make the builder's vector grow and the entries move. The
// pointers handed to QNN must still reference the final storage.
TEST(ContextConfigBuilderTest, PointersStayValidAfterBuilderGrows) {
  ContextConfigsBuilder builder;
  for (int i = 0; i < 32; ++i) {
    builder.Emplace<HtpFileReadMemoryBudgetConfig>(i);
  }
  builder.Emplace<EnableGraphsConfig>(std::vector<std::string>{"a", "b"});
  const auto configs = std::move(builder).Build();

  const auto span = configs.NullTerminatedConfigs();
  ASSERT_EQ(span.size(), 34);
  EXPECT_EQ(span[33], nullptr);
  for (int i = 0; i < 32; ++i) {
    EXPECT_EQ(AsHtpConfig(span[i])->fileReadMemoryBudgetInMb,
              static_cast<uint32_t>(i));
  }
  const char* const* graphs = span[32]->enableGraphs;
  ASSERT_NE(graphs, nullptr);
  EXPECT_STREQ(graphs[0], "a");
  EXPECT_STREQ(graphs[1], "b");
  EXPECT_EQ(graphs[2], nullptr);
}

}  // namespace
}  // namespace qnn
