// Copyright 2025 Google LLC.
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

#include "litert/c/options/litert_qualcomm_options.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/test/matchers.h"

namespace litert::qualcomm {
namespace {

QualcommOptions SerializeAndParse(LrtQualcommOptions options) {
  const char* identifier;
  void* payload;
  void (*payload_deleter)(void*);
  EXPECT_EQ(LrtGetOpaqueQualcommOptionsData(options, &identifier, &payload,
                                            &payload_deleter),
            kLiteRtStatusOk);

  LiteRtOpaqueOptions opaque_options;
  EXPECT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_options),
            kLiteRtStatusOk);

  void* opaque_payload;
  EXPECT_EQ(LiteRtGetOpaqueOptionsData(opaque_options, &opaque_payload),
            kLiteRtStatusOk);
  absl::string_view toml(static_cast<const char*>(opaque_payload));
  LrtQualcommOptions options_handle = nullptr;
  EXPECT_EQ(LrtCreateQualcommOptionsFromToml(toml.data(), &options_handle),
            kLiteRtStatusOk);
  auto result = litert::qualcomm::QualcommOptions(options_handle);

  LiteRtDestroyOpaqueOptions(opaque_options);
  return result;
}

TEST(LiteRtQualcommOptionsTest, CreateAndGet) {
  EXPECT_NE(LrtCreateQualcommOptions(nullptr), kLiteRtStatusOk);

  LrtQualcommOptions options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&options));

  LiteRtOpaqueOptions opaque_options;
  const char* id1;
  void* pl1;
  void (*pl_del1)(void*);
  LITERT_ASSERT_OK(
      LrtGetOpaqueQualcommOptionsData(options, &id1, &pl1, &pl_del1));
  LITERT_ASSERT_OK(
      LiteRtCreateOpaqueOptions(id1, pl1, pl_del1, &opaque_options));

  const char* id;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsIdentifier(opaque_options, &id));
  EXPECT_STREQ(id, "qualcomm");

  LiteRtDestroyOpaqueOptions(opaque_options);
  LrtDestroyQualcommOptions(options);
}

TEST(LiteRtQualcommOptionsTest, LogLevel) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetLogLevel(qualcomm_options,
                                                 kLiteRtQualcommLogLevelWarn));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetLogLevel(), QualcommOptions::LogLevel::kWarn);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, UseInt64BiasAsInt32) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetUseInt64BiasAsInt32(qualcomm_options, false));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_FALSE(parsed.GetUseInt64BiasAsInt32());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, Backend) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetBackend(qualcomm_options,
                                                kLiteRtQualcommBackendDsp));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetBackend(), QualcommOptions::Backend::kDsp);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, EnableWeightSharing) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetEnableWeightSharing(qualcomm_options, false));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_FALSE(parsed.GetEnableWeightSharing());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, UseConvHMX) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetUseConvHMX(qualcomm_options, false));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_FALSE(parsed.GetUseConvHMX());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, UseFoldReLU) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetUseFoldReLU(qualcomm_options, false));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_FALSE(parsed.GetUseFoldReLU());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, OpNameFormat) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetOpNameFormat(
      qualcomm_options, kLiteRtQualcommOpNameFormatBasic));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetOpNameFormat(),
            litert::qualcomm::QualcommOptions::OpNameFormat::kBasic);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetOpNameFormat(
      qualcomm_options, kLiteRtQualcommOpNameFormatDetailed));

  auto parsed_detailed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed_detailed.GetOpNameFormat(),
            litert::qualcomm::QualcommOptions::OpNameFormat::kDetailed);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpWeightSharingChannelTileSize) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  std::int32_t default_value;
  LITERT_ASSERT_OK(LrtQualcommOptionsGetHtpWeightSharingChannelTileSize(
      qualcomm_options, &default_value));
  EXPECT_EQ(default_value, 0);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpWeightSharingChannelTileSize(
      qualcomm_options, 64));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpWeightSharingChannelTileSize(), 64);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpWeightSharingChannelTileSize(
      qualcomm_options, 0));
  auto parsed_zero = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed_zero.GetHtpWeightSharingChannelTileSize(), 0);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpDlbc) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpDlbc(qualcomm_options, true));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_TRUE(parsed.GetHtpDlbc());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpDlbcWeights) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpDlbcWeights(qualcomm_options, true));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_TRUE(parsed.GetHtpDlbcWeights());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpPerformanceMode) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpPerformanceMode(
      qualcomm_options, kLiteRtQualcommHtpPerformanceModeBurst));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpPerformanceMode(),
            QualcommOptions::HtpPerformanceMode::kBurst);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DspPerformanceMode) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetDspPerformanceMode(
      qualcomm_options, kLiteRtQualcommDspPerformanceModeBurst));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetDspPerformanceMode(),
            QualcommOptions::DspPerformanceMode::kBurst);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpPerfCtrlMode) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpPerfCtrlMode(
      qualcomm_options, kLiteRtQualcommHtpPerfCtrlModeAuto));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpPerfCtrlMode(),
            QualcommOptions::HtpPerfCtrlMode::kAuto);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpPdSession) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LrtQualcommOptionsHtpPdSession default_value;
  LITERT_ASSERT_OK(
      LrtQualcommOptionsGetHtpPdSession(qualcomm_options, &default_value));
  EXPECT_EQ(default_value, kLiteRtQualcommHtpUnsignedPd);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpPdSession(
      qualcomm_options, kLiteRtQualcommHtpAdaptivePd));
  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpPdSession(),
            QualcommOptions::HtpPdSession::kAdaptive);

  EXPECT_EQ(
      LrtQualcommOptionsSetHtpPdSession(
          qualcomm_options,
          static_cast<LrtQualcommOptionsHtpPdSession>(
              static_cast<int>(QualcommOptions::HtpPdSession::kAdaptive) +
              1)),
      kLiteRtStatusErrorInvalidArgument);
  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DspPerfCtrlMode) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetDspPerfCtrlMode(
      qualcomm_options, kLiteRtQualcommDspPerfCtrlModeAuto));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetDspPerfCtrlMode(),
            QualcommOptions::DspPerfCtrlMode::kAuto);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DspPdSession) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LrtQualcommOptionsDspPdSession default_value;
  LITERT_ASSERT_OK(
      LrtQualcommOptionsGetDspPdSession(qualcomm_options, &default_value));
  EXPECT_EQ(default_value, kLiteRtQualcommDspUnsignedPd);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetDspPdSession(
      qualcomm_options, kLiteRtQualcommDspAdaptivePd));
  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetDspPdSession(), QualcommOptions::DspPdSession::kAdaptive);

  EXPECT_EQ(
      LrtQualcommOptionsSetDspPdSession(
          qualcomm_options,
          static_cast<LrtQualcommOptionsDspPdSession>(
              static_cast<int>(QualcommOptions::DspPdSession::kAdaptive) +
              1)),
      kLiteRtStatusErrorInvalidArgument);
  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DspEncoding) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  EXPECT_EQ(LrtQualcommOptionsSetDspEncoding(
                nullptr, kLiteRtQualcommDspEncodingDynamic),
            kLiteRtStatusErrorInvalidArgument);

  LrtQualcommOptions invalid_options = nullptr;
  EXPECT_EQ(
      LrtCreateQualcommOptionsFromToml("dsp_encoding = 2", &invalid_options),
      kLiteRtStatusErrorInvalidArgument);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetDspEncoding(
      qualcomm_options, kLiteRtQualcommDspEncodingDynamic));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetDspEncoding(), QualcommOptions::DspEncoding::kDynamic);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, TensorDumpDir) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, QualcommOptions::Create());
  const char* dir = nullptr;
  LITERT_ASSERT_OK(LrtQualcommOptionsGetTensorDumpDir(options.Get(), &dir));
  EXPECT_STREQ(dir, "");
  EXPECT_EQ(SerializeAndParse(options.Get()).GetTensorDumpDir(), "");

  std::string input_dir = "/tmp/dump";
  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetTensorDumpDir(options.Get(), input_dir.c_str()));
  input_dir.assign("changed");
  LITERT_ASSERT_OK(LrtQualcommOptionsGetTensorDumpDir(options.Get(), &dir));
  EXPECT_STREQ(dir, "/tmp/dump");
  EXPECT_EQ(SerializeAndParse(options.Get()).GetTensorDumpDir(), "/tmp/dump");
}

TEST(LiteRtQualcommOptionsTest, TensorDumpDirInvalidArguments) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, QualcommOptions::Create());
  const char* dir = nullptr;
  EXPECT_EQ(LrtQualcommOptionsSetTensorDumpDir(nullptr, "/tmp/dump"),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtQualcommOptionsSetTensorDumpDir(options.Get(), nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtQualcommOptionsGetTensorDumpDir(nullptr, &dir),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtQualcommOptionsGetTensorDumpDir(options.Get(), nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(options.GetTensorDumpDir(), "");
}

TEST(LiteRtQualcommOptionsTest, IrJsonDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetIrJsonDir(qualcomm_options, "test_dir"));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetIrJsonDir(), "test_dir");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DlcDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetDlcDir(qualcomm_options, "test_dir"));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetDlcDir(), "test_dir");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, LpaiPrepareConfig) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  EXPECT_EQ(LrtQualcommOptionsSetLpaiPrepareConfig(nullptr, "config.json"),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtQualcommOptionsSetLpaiPrepareConfig(qualcomm_options, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  const char* lpai_prepare_config = nullptr;
  EXPECT_EQ(
      LrtQualcommOptionsGetLpaiPrepareConfig(nullptr, &lpai_prepare_config),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtQualcommOptionsGetLpaiPrepareConfig(qualcomm_options, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LITERT_ASSERT_OK(LrtQualcommOptionsSetLpaiPrepareConfig(
      qualcomm_options, "/tmp/lpai_prepare.json"));

  const QualcommOptions default_options;
  EXPECT_EQ(default_options.GetLpaiPrepareConfig(), "");

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetLpaiPrepareConfig(),
            "/tmp/lpai_prepare.json");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, GraphTransform) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetGraphTransform(qualcomm_options, "option1,option2"));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetGraphTransform(), "option1,option2");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, VtcmSize) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetVtcmSize(qualcomm_options, 4));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetVtcmSize(), 4);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpDeviceId) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpDeviceId(qualcomm_options, 1));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpDeviceId(), 1);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpFileReadMemoryBudgetMB) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  // Default is 0 (feature disabled).
  std::uint32_t default_budget = 123;
  LITERT_ASSERT_OK(LrtQualcommOptionsGetHtpFileReadMemoryBudgetMB(
      qualcomm_options, &default_budget));
  EXPECT_EQ(default_budget, 0);

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetHtpFileReadMemoryBudgetMB(qualcomm_options, 16));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpFileReadMemoryBudgetMB(), 16);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpContextInitAcceleration) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  bool enabled = true;
  LITERT_ASSERT_OK(LrtQualcommOptionsGetHtpContextInitAcceleration(
      qualcomm_options, &enabled));
  EXPECT_FALSE(enabled);

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetHtpContextInitAcceleration(qualcomm_options, true));
  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_TRUE(parsed.GetHtpContextInitAcceleration());

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, HtpConcurrentDeserializationPatchDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  const char* patch_path = nullptr;
  LITERT_ASSERT_OK(LrtQualcommOptionsGetHtpConcurrentDeserializationPatchDir(
      qualcomm_options, &patch_path));
  EXPECT_STREQ(patch_path, "");

  LITERT_ASSERT_OK(LrtQualcommOptionsSetHtpConcurrentDeserializationPatchDir(
      qualcomm_options, "/data/local/tmp/context.patch"));
  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetHtpConcurrentDeserializationPatchDir(),
            "/data/local/tmp/context.patch");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, NumHvxThreads) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetNumHvxThreads(qualcomm_options, 4));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetNumHvxThreads(), 4);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, OptimizationLevel) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetOptimizationLevel(
      qualcomm_options, kHtpOptimizeForPrepare));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetOptimizationLevel(),
            QualcommOptions::OptimizationLevel::kOptimizeForPrepare);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, GraphPriority) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetGraphPriority(
      qualcomm_options, kLiteRTQualcommGraphPriorityHigh));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetGraphPriority(), QualcommOptions::GraphPriority::kHigh);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, SaverOutputDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetSaverOutputDir(qualcomm_options, "test_dir"));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetSaverOutputDir(), "test_dir");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, SchematicDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetSchematicDir(qualcomm_options, "test_dir"));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetSchematicDir(), "test_dir");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, GraphIOTensorMemType) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetGraphIOTensorMemType(
      qualcomm_options, kLiteRtQualcommGraphIOTensorMemTypeRaw));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetGraphIOTensorMemType(),
            QualcommOptions::GraphIOTensorMemType::kRaw);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, Profiling) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetProfiling(
      qualcomm_options, kLiteRtQualcommProfilingDetailed));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetProfiling(), QualcommOptions::Profiling::kDetailed);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DumpTensorIds) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  const std::int32_t test_ids[] = {1, 2, 3};
  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetDumpTensorIds(qualcomm_options, test_ids, 3));

  auto parsed = SerializeAndParse(qualcomm_options);
  for (size_t i = 0; i < 3; i++) {
    EXPECT_EQ(parsed.GetDumpTensorIds()[i], test_ids[i]);
  }

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, CustomOpPackageSetGet) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetCustomOpPackage(
      qualcomm_options, "pkg", "provider", "compile.so", "dispatch.so", "HTP"));

  const char* name = nullptr;
  const char* interface_provider = nullptr;
  const char* compile_package_path = nullptr;
  const char* dispatch_package_path = nullptr;
  const char* target = nullptr;
  LITERT_ASSERT_OK(LrtQualcommOptionsGetCustomOpPackage(
      qualcomm_options, &name, &interface_provider, &compile_package_path,
      &dispatch_package_path, &target));

  EXPECT_STREQ(name, "pkg");
  EXPECT_STREQ(interface_provider, "provider");
  EXPECT_STREQ(compile_package_path, "compile.so");
  EXPECT_STREQ(dispatch_package_path, "dispatch.so");
  EXPECT_STREQ(target, "HTP");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, CustomOpPackageRoundTrip) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetCustomOpPackage(
      qualcomm_options, "pkg", "provider", "compile.so", "dispatch.so", "HTP"));

  auto parsed = SerializeAndParse(qualcomm_options);
  const auto custom_op_package = parsed.GetCustomOpPackage();
  EXPECT_EQ(custom_op_package.name, "pkg");
  EXPECT_EQ(custom_op_package.interface_provider, "provider");
  EXPECT_EQ(custom_op_package.compile_package_path, "compile.so");
  EXPECT_EQ(custom_op_package.dispatch_package_path, "dispatch.so");
  EXPECT_EQ(custom_op_package.target, "HTP");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(QualcommOptionsTest, CppWrapper) {
  auto options = QualcommOptions::Create();
  ASSERT_TRUE(options);

  options->SetLogLevel(QualcommOptions::LogLevel::kWarn);
  EXPECT_EQ(options->GetLogLevel(), QualcommOptions::LogLevel::kWarn);

  EXPECT_FALSE(options->GetUseHtpPreference());
  options->SetUseHtpPreference(true);
  EXPECT_FALSE(options->GetUseHtpPreference());

  EXPECT_FALSE(options->GetUseQint16AsQuint16());
  options->SetUseQint16AsQuint16(true);
  EXPECT_FALSE(options->GetUseQint16AsQuint16());

  EXPECT_TRUE(options->GetUseInt64BiasAsInt32());
  options->SetUseInt64BiasAsInt32(false);
  EXPECT_FALSE(options->GetUseInt64BiasAsInt32());

  EXPECT_EQ(options->GetHtpPerformanceMode(),
            QualcommOptions::HtpPerformanceMode::kDefault);
  options->SetHtpPerformanceMode(QualcommOptions::HtpPerformanceMode::kBurst);
  EXPECT_EQ(options->GetHtpPerformanceMode(),
            QualcommOptions::HtpPerformanceMode::kBurst);

  EXPECT_EQ(options->GetHtpPdSession(),
            QualcommOptions::HtpPdSession::kUnsigned);
  options->SetHtpPdSession(QualcommOptions::HtpPdSession::kAdaptive);
  EXPECT_EQ(options->GetHtpPdSession(),
            QualcommOptions::HtpPdSession::kAdaptive);

  EXPECT_EQ(options->GetDspPerformanceMode(),
            QualcommOptions::DspPerformanceMode::kDefault);
  options->SetDspPerformanceMode(QualcommOptions::DspPerformanceMode::kBurst);
  EXPECT_EQ(options->GetDspPerformanceMode(),
            QualcommOptions::DspPerformanceMode::kBurst);

  EXPECT_EQ(options->GetDspPdSession(),
            QualcommOptions::DspPdSession::kUnsigned);
  options->SetDspPdSession(QualcommOptions::DspPdSession::kAdaptive);
  EXPECT_EQ(options->GetDspPdSession(),
            QualcommOptions::DspPdSession::kAdaptive);

  EXPECT_EQ(options->GetDspEncoding(), QualcommOptions::DspEncoding::kStatic);
  options->SetDspEncoding(QualcommOptions::DspEncoding::kDynamic);
  EXPECT_EQ(options->GetDspEncoding(),
            QualcommOptions::DspEncoding::kDynamic);

  EXPECT_EQ(options->GetProfiling(), QualcommOptions::Profiling::kOff);
  options->SetProfiling(QualcommOptions::Profiling::kDetailed);
  EXPECT_EQ(options->GetProfiling(), QualcommOptions::Profiling::kDetailed);

  EXPECT_EQ(options->GetTensorDumpDir(), "");
  options->SetTensorDumpDir("tmp");
  EXPECT_EQ(options->GetTensorDumpDir(), "tmp");

  const std::vector<std::int32_t> kDumpTensorIds{1, 2, 3};
  EXPECT_TRUE(options->GetDumpTensorIds().empty());
  options->SetDumpTensorIds(kDumpTensorIds);
  auto ids = options->GetDumpTensorIds();
  for (size_t i = 0; i < kDumpTensorIds.size(); i++) {
    EXPECT_EQ(ids[i], kDumpTensorIds[i]);
  }

  EXPECT_EQ(options->GetIrJsonDir(), "");
  options->SetIrJsonDir("tmp");
  EXPECT_EQ(options->GetIrJsonDir(), "tmp");

  EXPECT_EQ(options->GetDlcDir(), "");
  options->SetDlcDir("tmp");
  EXPECT_EQ(options->GetDlcDir(), "tmp");

  EXPECT_EQ(options->GetLpaiPrepareConfig(), "");
  options->SetLpaiPrepareConfig("tmp/lpai_prepare.json");
  EXPECT_EQ(options->GetLpaiPrepareConfig(), "tmp/lpai_prepare.json");

  EXPECT_EQ(options->GetGraphTransform(), "");
  options->SetGraphTransform("option1,option2");
  EXPECT_EQ(options->GetGraphTransform(), "option1,option2");

  EXPECT_EQ(options->GetVtcmSize(), 0);
  options->SetVtcmSize(4);
  EXPECT_EQ(options->GetVtcmSize(), 4);

  EXPECT_EQ(options->GetHtpDeviceId(), 0);
  options->SetHtpDeviceId(1);
  EXPECT_EQ(options->GetHtpDeviceId(), 1);

  EXPECT_EQ(options->GetHtpFileReadMemoryBudgetMB(), 0);
  options->SetHtpFileReadMemoryBudgetMB(16);
  EXPECT_EQ(options->GetHtpFileReadMemoryBudgetMB(), 16);

  EXPECT_FALSE(options->GetHtpContextInitAcceleration());
  options->SetHtpContextInitAcceleration(true);
  EXPECT_TRUE(options->GetHtpContextInitAcceleration());

  EXPECT_EQ(options->GetHtpConcurrentDeserializationPatchDir(), "");
  options->SetHtpConcurrentDeserializationPatchDir("context.patch");
  EXPECT_EQ(options->GetHtpConcurrentDeserializationPatchDir(),
            "context.patch");

  EXPECT_EQ(options->GetNumHvxThreads(), 0);
  options->SetNumHvxThreads(4);
  EXPECT_EQ(options->GetNumHvxThreads(), 4);

  EXPECT_EQ(options->GetOptimizationLevel(),
            QualcommOptions::OptimizationLevel::kOptimizeForInferenceO3);
  options->SetOptimizationLevel(
      QualcommOptions::OptimizationLevel::kOptimizeForPrepare);
  EXPECT_EQ(options->GetOptimizationLevel(),
            QualcommOptions::OptimizationLevel::kOptimizeForPrepare);

  EXPECT_EQ(options->GetGraphPriority(),
            QualcommOptions::GraphPriority::kDefault);
  options->SetGraphPriority(QualcommOptions::GraphPriority::kHigh);
  EXPECT_EQ(options->GetGraphPriority(), QualcommOptions::GraphPriority::kHigh);

  EXPECT_TRUE(options->GetUseConvHMX());
  options->SetUseConvHMX(false);
  EXPECT_FALSE(options->GetUseConvHMX());

  EXPECT_TRUE(options->GetUseFoldReLU());
  options->SetUseFoldReLU(false);
  EXPECT_FALSE(options->GetUseFoldReLU());

  EXPECT_EQ(options->GetOpNameFormat(),
            litert::qualcomm::QualcommOptions::OpNameFormat::kBasic);
  options->SetOpNameFormat(
      litert::qualcomm::QualcommOptions::OpNameFormat::kDetailed);
  EXPECT_EQ(options->GetOpNameFormat(),
            litert::qualcomm::QualcommOptions::OpNameFormat::kDetailed);

  EXPECT_EQ(options->GetHtpWeightSharingChannelTileSize(), 0);
  options->SetHtpWeightSharingChannelTileSize(64);
  EXPECT_EQ(options->GetHtpWeightSharingChannelTileSize(), 64);
  options->SetHtpWeightSharingChannelTileSize(0);
  EXPECT_EQ(options->GetHtpWeightSharingChannelTileSize(), 0);

  EXPECT_FALSE(options->GetHtpDlbc());
  options->SetHtpDlbc(true);
  EXPECT_TRUE(options->GetHtpDlbc());
  options->SetHtpDlbc(false);
  EXPECT_FALSE(options->GetHtpDlbc());

  EXPECT_FALSE(options->GetHtpDlbcWeights());
  options->SetHtpDlbcWeights(true);
  EXPECT_TRUE(options->GetHtpDlbcWeights());
  options->SetHtpDlbcWeights(false);
  EXPECT_FALSE(options->GetHtpDlbcWeights());

  EXPECT_EQ(options->GetBackend(), QualcommOptions::Backend::kHtp);
  options->SetBackend(QualcommOptions::Backend::kDsp);
  EXPECT_EQ(options->GetBackend(), QualcommOptions::Backend::kDsp);

  EXPECT_EQ(options->GetSaverOutputDir(), "");
  options->SetSaverOutputDir("tmp");
  EXPECT_EQ(options->GetSaverOutputDir(), "tmp");

  EXPECT_EQ(options->GetSchematicDir(), "");
  options->SetSchematicDir("tmp");
  EXPECT_EQ(options->GetSchematicDir(), "tmp");

  EXPECT_EQ(options->GetGraphIOTensorMemType(),
            QualcommOptions::GraphIOTensorMemType::kMemHandle);
  options->SetGraphIOTensorMemType(QualcommOptions::GraphIOTensorMemType::kRaw);
  EXPECT_EQ(options->GetGraphIOTensorMemType(),
            QualcommOptions::GraphIOTensorMemType::kRaw);
  options->SetGraphIOTensorMemType(
      QualcommOptions::GraphIOTensorMemType::kMemHandle);
  EXPECT_EQ(options->GetGraphIOTensorMemType(),
            QualcommOptions::GraphIOTensorMemType::kMemHandle);

  QualcommOptions::CustomOpPackage pkg;
  pkg.name = "pkg";
  pkg.interface_provider = "provider";
  pkg.compile_package_path = "compile.so";
  pkg.dispatch_package_path = "dispatch.so";
  pkg.target = "HTP";
  EXPECT_EQ(options->SetCustomOpPackage(pkg), kLiteRtStatusOk);
  const auto custom_op_package = options->GetCustomOpPackage();
  EXPECT_EQ(custom_op_package.name, "pkg");
  EXPECT_EQ(custom_op_package.interface_provider, "provider");
  EXPECT_EQ(custom_op_package.compile_package_path, "compile.so");
  EXPECT_EQ(custom_op_package.dispatch_package_path, "dispatch.so");
  EXPECT_EQ(custom_op_package.target, "HTP");

  EXPECT_EQ(options->GetLpaiTarget(), QualcommOptions::LpaiTarget::kAdsp);
  options->SetLpaiTarget(QualcommOptions::LpaiTarget::kX86);
  EXPECT_EQ(options->GetLpaiTarget(), QualcommOptions::LpaiTarget::kX86);

  EXPECT_EQ(options->GetLpaiFps(), 1);
  options->SetLpaiFps(30);
  EXPECT_EQ(options->GetLpaiFps(), 30);

  EXPECT_EQ(options->GetLpaiFtrtRatio(), 10);
  options->SetLpaiFtrtRatio(20);
  EXPECT_EQ(options->GetLpaiFtrtRatio(), 20);

  EXPECT_EQ(options->GetLpaiClientPerfType(),
            QualcommOptions::LpaiClientPerfType::kDefault);
  options->SetLpaiClientPerfType(
      QualcommOptions::LpaiClientPerfType::kRealTime);
  EXPECT_EQ(options->GetLpaiClientPerfType(),
            QualcommOptions::LpaiClientPerfType::kRealTime);

  EXPECT_EQ(options->GetLpaiCoreAffinityType(),
            QualcommOptions::LpaiCoreAffinityType::kDefault);
  options->SetLpaiCoreAffinityType(
      QualcommOptions::LpaiCoreAffinityType::kHard);
  EXPECT_EQ(options->GetLpaiCoreAffinityType(),
            QualcommOptions::LpaiCoreAffinityType::kHard);

  EXPECT_EQ(options->GetLpaiCoreSelection(), 0);
  options->SetLpaiCoreSelection(0x01);
  EXPECT_EQ(options->GetLpaiCoreSelection(), 0x01u);

  EXPECT_EQ(options->GetQnnLibDir(), "");
  options->SetQnnLibDir("/path/to/qnn/lib");
  EXPECT_EQ(options->GetQnnLibDir(), "/path/to/qnn/lib");

  EXPECT_EQ(options->GetDspSkelDir(), "");
  options->SetDspSkelDir("/path/to/dsp/skel");
  EXPECT_EQ(options->GetDspSkelDir(), "/path/to/dsp/skel");
}

TEST(LiteRtQualcommOptionsTest, LpaiOptions) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  LITERT_ASSERT_OK(LrtQualcommOptionsSetLpaiTarget(
      qualcomm_options, kLiteRtQualcommLpaiTargetX86));
  LITERT_ASSERT_OK(LrtQualcommOptionsSetLpaiFps(qualcomm_options, 30));
  LITERT_ASSERT_OK(LrtQualcommOptionsSetLpaiFtrtRatio(qualcomm_options, 10));
  LITERT_ASSERT_OK(LrtQualcommOptionsSetLpaiClientPerfType(
      qualcomm_options, kLiteRtQualcommLpaiClientPerfTypeRealTime));
  LITERT_ASSERT_OK(LrtQualcommOptionsSetLpaiCoreAffinityType(
      qualcomm_options, kLiteRtQualcommLpaiCoreAffinityTypeHard));
  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetLpaiCoreSelection(qualcomm_options, 0x01));

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetLpaiTarget(), QualcommOptions::LpaiTarget::kX86);
  EXPECT_EQ(parsed.GetLpaiFps(), 30);
  EXPECT_EQ(parsed.GetLpaiFtrtRatio(), 10);
  EXPECT_EQ(parsed.GetLpaiClientPerfType(),
            QualcommOptions::LpaiClientPerfType::kRealTime);
  EXPECT_EQ(parsed.GetLpaiCoreAffinityType(),
            QualcommOptions::LpaiCoreAffinityType::kHard);
  EXPECT_EQ(parsed.GetLpaiCoreSelection(), 0x01u);

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, QnnLibDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  const char* qnn_lib_dir = nullptr;
  LITERT_ASSERT_OK(
      LrtQualcommOptionsGetQnnLibDir(qualcomm_options, &qnn_lib_dir));
  EXPECT_STREQ(qnn_lib_dir, "");

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetQnnLibDir(qualcomm_options, "/path/to/qnn/lib"));
  LITERT_ASSERT_OK(
      LrtQualcommOptionsGetQnnLibDir(qualcomm_options, &qnn_lib_dir));
  EXPECT_STREQ(qnn_lib_dir, "/path/to/qnn/lib");

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetQnnLibDir(), "/path/to/qnn/lib");

  LrtDestroyQualcommOptions(qualcomm_options);
}

TEST(LiteRtQualcommOptionsTest, DspSkelDir) {
  LrtQualcommOptions qualcomm_options;
  LITERT_ASSERT_OK(LrtCreateQualcommOptions(&qualcomm_options));

  const char* dsp_skel_dir = nullptr;
  LITERT_ASSERT_OK(
      LrtQualcommOptionsGetDspSkelDir(qualcomm_options, &dsp_skel_dir));
  EXPECT_STREQ(dsp_skel_dir, "");

  LITERT_ASSERT_OK(
      LrtQualcommOptionsSetDspSkelDir(qualcomm_options, "/path/to/dsp/skel"));
  LITERT_ASSERT_OK(
      LrtQualcommOptionsGetDspSkelDir(qualcomm_options, &dsp_skel_dir));
  EXPECT_STREQ(dsp_skel_dir, "/path/to/dsp/skel");

  auto parsed = SerializeAndParse(qualcomm_options);
  EXPECT_EQ(parsed.GetDspSkelDir(), "/path/to/dsp/skel");

  LrtDestroyQualcommOptions(qualcomm_options);
}

}  // namespace
}  // namespace litert::qualcomm
