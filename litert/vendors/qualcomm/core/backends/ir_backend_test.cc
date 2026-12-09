// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/backends/ir_backend.h"

#include <cstddef>
#include <memory>
#include <optional>

#include "IR/QnnIrGraph.h"  // from @qairt
#include "QnnCommon.h"  // from @qairt
#include "QnnGraph.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt
#include <gtest/gtest.h>
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"
#include "litert/vendors/qualcomm/core/utils/miscs.h"

namespace qnn {
namespace {

constexpr auto kDefaultSocInfo = FindSocInfo("SM8750");
static_assert(kDefaultSocInfo.has_value());

class IrBackendTest : public testing::Test {
 public:
  void SetUp() override {
    // empty string for lib path means use default
    handle_ = ::qnn::CreateDLHandle(::qnn::IrBackend::GetLibraryName());
    backend_ = std::make_unique<::qnn::IrBackend>(::qnn::ResolveQnnApi(
        handle_.get(), ::qnn::IrBackend::GetExpectedBackendVersion()));
  }

  DLHandle handle_;
  std::unique_ptr<IrBackend> backend_;
};

TEST_F(IrBackendTest, DISABLED_InitializeWithLogLevelOffTest) {
  Options options;
  options.SetLogLevel(LogLevel::kOff);

  options.SetBackendType(BackendType::kIrBackend);
  ASSERT_TRUE(backend_->Init(options, kDefaultSocInfo));
  ASSERT_FALSE(backend_->GetDeviceHandle());

  ASSERT_TRUE(backend_->GetBackendHandle());
  ASSERT_FALSE(backend_->GetLogHandle());
  EXPECT_EQ(backend_->GetSocInfo().soc_model, kDefaultSocInfo->soc_model);
}

TEST_F(IrBackendTest, DISABLED_InitializeWithLogLevelVerboseTest) {
  Options options;
  options.SetLogLevel(LogLevel::kVerbose);

  options.SetBackendType(BackendType::kIrBackend);
  ASSERT_TRUE(backend_->Init(options, kDefaultSocInfo));
  ASSERT_FALSE(backend_->GetDeviceHandle());

  ASSERT_TRUE(backend_->GetBackendHandle());
  ASSERT_TRUE(backend_->GetLogHandle());
  EXPECT_EQ(backend_->GetSocInfo().soc_model, kDefaultSocInfo->soc_model);
}

TEST(IrBackendGraphConfigTest, ConfigsCarrySerializationAndDlcPath) {
  QNN_INTERFACE_VER_TYPE api{};
  IrBackend backend(&api);

  Options options;
  options.SetDlcDir("/tmp/dlc");
  auto config_builder = backend.BuildGraphConfigs(options, "my_graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

#if (QNN_API_VERSION_MAJOR > 2) || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 42)
  constexpr size_t kExpectedSize = 3u;  // serialization + target backend + null
#else
  constexpr size_t kExpectedSize = 2u;  // serialization + null
#endif
  ASSERT_EQ(configs.size(), kExpectedSize);
  ASSERT_NE(configs[0], nullptr);
  EXPECT_EQ(configs[kExpectedSize - 1], nullptr);
  EXPECT_EQ(configs[0]->option, QNN_GRAPH_CONFIG_OPTION_CUSTOM);

  auto* custom =
      static_cast<QnnIrGraph_CustomConfig_t*>(configs[0]->customConfig);
  ASSERT_NE(custom, nullptr);
  EXPECT_EQ(custom->option, QNN_IR_GRAPH_CONFIG_OPTION_SERIALIZATION);
  EXPECT_EQ(custom->serializationOption.serializationType,
            QNN_IR_GRAPH_SERIALIZATION_TYPE_FLAT_BUFFER);
  EXPECT_STREQ(custom->serializationOption.outputPath, "/tmp/dlc/my_graph.dlc");
}

#if (QNN_API_VERSION_MAJOR > 2) || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 42)
struct BackendNameCase {
  BackendType type;
  const char* expected_name;
};

TEST(IrBackendGraphConfigTest, ConfigsCarryTargetBackend) {
  constexpr BackendNameCase kCases[] = {
      {BackendType::kHtpBackend, "HTP"},
      {BackendType::kGpuBackend, "GPU"},
      {BackendType::kDspBackend, "DSP"},
      {BackendType::kLpaiBackend, "LPAI"},
  };

  for (const auto& tc : kCases) {
    QNN_INTERFACE_VER_TYPE api{};
    IrBackend backend(&api);

    Options options;
    options.SetDlcDir("/tmp/dlc");
    options.SetBackendType(tc.type);
    auto config_builder = backend.BuildGraphConfigs(options, "graph");
    auto configs = config_builder.GetNullTerminatedConfigs();

    ASSERT_EQ(configs.size(), 3u);
    auto* target =
        static_cast<QnnIrGraph_CustomConfig_t*>(configs[1]->customConfig);
    ASSERT_NE(target, nullptr);
    EXPECT_EQ(target->option, QNN_IR_GRAPH_CONFIG_OPTION_TARGET_BACKEND);
    EXPECT_STREQ(target->targetBackendOption.backendName, tc.expected_name);
  }
}
#endif

}  // namespace
}  // namespace qnn
