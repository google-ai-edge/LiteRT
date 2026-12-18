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

#include "litert/tools/flags/vendors/qualcomm_flags.h"

#include <string>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_qualcomm_options.h"

namespace litert::qualcomm {
namespace {

TEST(LogLevelFlagTest, Malformed) {
  std::string error;
  QualcommOptions::LogLevel value;

  EXPECT_FALSE(AbslParseFlag("oogabooga", &value, &error));
}

TEST(LogLevelFlagTest, Parse) {
  std::string error;
  QualcommOptions::LogLevel value;

  {
    static constexpr absl::string_view kLevel = "off";
    static constexpr QualcommOptions::LogLevel kLevelEnum =
        QualcommOptions::LogLevel::kOff;
    EXPECT_TRUE(AbslParseFlag(kLevel, &value, &error));
    EXPECT_EQ(value, kLevelEnum);
    EXPECT_EQ(kLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kLevel = "error";
    static constexpr QualcommOptions::LogLevel kLevelEnum =
        QualcommOptions::LogLevel::kError;
    EXPECT_TRUE(AbslParseFlag(kLevel, &value, &error));
    EXPECT_EQ(value, kLevelEnum);
    EXPECT_EQ(kLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kLevel = "warn";
    static constexpr QualcommOptions::LogLevel kLevelEnum =
        QualcommOptions::LogLevel::kWarn;
    EXPECT_TRUE(AbslParseFlag(kLevel, &value, &error));
    EXPECT_EQ(value, kLevelEnum);
    EXPECT_EQ(kLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kLevel = "info";
    static constexpr QualcommOptions::LogLevel kLevelEnum =
        QualcommOptions::LogLevel::kInfo;
    EXPECT_TRUE(AbslParseFlag(kLevel, &value, &error));
    EXPECT_EQ(value, kLevelEnum);
    EXPECT_EQ(kLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kLevel = "verbose";
    static constexpr QualcommOptions::LogLevel kLevelEnum =
        QualcommOptions::LogLevel::kVerbose;
    EXPECT_TRUE(AbslParseFlag(kLevel, &value, &error));
    EXPECT_EQ(value, kLevelEnum);
    EXPECT_EQ(kLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kLevel = "debug";
    static constexpr QualcommOptions::LogLevel kLevelEnum =
        QualcommOptions::LogLevel::kDebug;
    EXPECT_TRUE(AbslParseFlag(kLevel, &value, &error));
    EXPECT_EQ(value, kLevelEnum);
    EXPECT_EQ(kLevel, AbslUnparseFlag(value));
  }
}

TEST(HtpPerformanceModeTest, Malformed) {
  std::string error;
  QualcommOptions::HtpPerformanceMode value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(HtpPerformanceModeTest, Parse) {
  std::string error;
  QualcommOptions::HtpPerformanceMode value;

  {
    static constexpr absl::string_view kMode = "default";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kDefault;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "sustained_high_performance";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kSustainedHighPerformance;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "burst";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kBurst;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "high_performance";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kHighPerformance;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "power_saver";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kPowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "low_power_saver";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kLowPowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "high_power_saver";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kHighPowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "low_balanced";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kLowBalanced;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "balanced";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kBalanced;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "extreme_power_saver";
    static constexpr QualcommOptions::HtpPerformanceMode kModeEnum =
        QualcommOptions::HtpPerformanceMode::kExtremePowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }
}

TEST(DspPerformanceModeTest, Malformed) {
  std::string error;
  QualcommOptions::DspPerformanceMode value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(DspPerformanceModeTest, Parse) {
  std::string error;
  QualcommOptions::DspPerformanceMode value;

  {
    static constexpr absl::string_view kMode = "default";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kDefault;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "sustained_high_performance";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kSustainedHighPerformance;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "burst";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kBurst;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "high_performance";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kHighPerformance;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "power_saver";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kPowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "low_power_saver";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kLowPowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "high_power_saver";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kHighPowerSaver;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "low_balanced";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kLowBalanced;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "balanced";
    static constexpr QualcommOptions::DspPerformanceMode kModeEnum =
        QualcommOptions::DspPerformanceMode::kBalanced;
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, kModeEnum);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }
}

TEST(HtpPerfCtrlModeTest, Malformed) {
  std::string error;
  QualcommOptions::HtpPerfCtrlMode value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(HtpPerfCtrlModeTest, Parse) {
  std::string error;
  QualcommOptions::HtpPerfCtrlMode value;

  {
    static constexpr absl::string_view kMode = "manual";
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, QualcommOptions::HtpPerfCtrlMode::kManual);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "auto";
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, QualcommOptions::HtpPerfCtrlMode::kAuto);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }
}

TEST(HtpPdSessionTest, Malformed) {
  std::string error;
  QualcommOptions::HtpPdSession value;
  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(HtpPdSessionTest, Parse) {
  std::string error;
  QualcommOptions::HtpPdSession value;

  EXPECT_TRUE(AbslParseFlag("unsigned", &value, &error));
  EXPECT_EQ(value, QualcommOptions::HtpPdSession::kUnsigned);
  EXPECT_EQ("unsigned", AbslUnparseFlag(value));

  EXPECT_TRUE(AbslParseFlag("signed", &value, &error));
  EXPECT_EQ(value, QualcommOptions::HtpPdSession::kSigned);
  EXPECT_EQ("signed", AbslUnparseFlag(value));

  EXPECT_TRUE(AbslParseFlag("adaptive", &value, &error));
  EXPECT_EQ(value, QualcommOptions::HtpPdSession::kAdaptive);
  EXPECT_EQ("adaptive", AbslUnparseFlag(value));
}

TEST(DspPerfCtrlModeTest, Malformed) {
  std::string error;
  QualcommOptions::DspPerfCtrlMode value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(DspPerfCtrlModeTest, Parse) {
  std::string error;
  QualcommOptions::DspPerfCtrlMode value;

  {
    static constexpr absl::string_view kMode = "manual";
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, QualcommOptions::DspPerfCtrlMode::kManual);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMode = "auto";
    EXPECT_TRUE(AbslParseFlag(kMode, &value, &error));
    EXPECT_EQ(value, QualcommOptions::DspPerfCtrlMode::kAuto);
    EXPECT_EQ(kMode, AbslUnparseFlag(value));
  }
}

TEST(DspPdSessionTest, Malformed) {
  std::string error;
  QualcommOptions::DspPdSession value;
  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(DspPdSessionTest, Parse) {
  std::string error;
  QualcommOptions::DspPdSession value;

  EXPECT_TRUE(AbslParseFlag("unsigned", &value, &error));
  EXPECT_EQ(value, QualcommOptions::DspPdSession::kUnsigned);
  EXPECT_EQ("unsigned", AbslUnparseFlag(value));

  EXPECT_TRUE(AbslParseFlag("signed", &value, &error));
  EXPECT_EQ(value, QualcommOptions::DspPdSession::kSigned);
  EXPECT_EQ("signed", AbslUnparseFlag(value));

  EXPECT_TRUE(AbslParseFlag("adaptive", &value, &error));
  EXPECT_EQ(value, QualcommOptions::DspPdSession::kAdaptive);
  EXPECT_EQ("adaptive", AbslUnparseFlag(value));
}

TEST(DspEncodingTest, Malformed) {
  std::string error;
  QualcommOptions::DspEncoding value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(DspEncodingTest, Parse) {
  std::string error;
  QualcommOptions::DspEncoding value;

  {
    static constexpr absl::string_view kEncoding = "static";
    EXPECT_TRUE(AbslParseFlag(kEncoding, &value, &error));
    EXPECT_EQ(value, QualcommOptions::DspEncoding::kStatic);
    EXPECT_EQ(kEncoding, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kEncoding = "dynamic";
    EXPECT_TRUE(AbslParseFlag(kEncoding, &value, &error));
    EXPECT_EQ(value, QualcommOptions::DspEncoding::kDynamic);
    EXPECT_EQ(kEncoding, AbslUnparseFlag(value));
  }
}

TEST(ProfilingTest, Malformed) {
  std::string error;
  QualcommOptions::Profiling value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(ProfilingTest, Parse) {
  std::string error;
  QualcommOptions::Profiling value;

  {
    static constexpr absl::string_view kProfiling = "off";
    static constexpr QualcommOptions::Profiling kProfilingEnum =
        QualcommOptions::Profiling::kOff;
    EXPECT_TRUE(AbslParseFlag(kProfiling, &value, &error));
    EXPECT_EQ(value, kProfilingEnum);
    EXPECT_EQ(kProfiling, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kProfiling = "basic";
    static constexpr QualcommOptions::Profiling kProfilingEnum =
        QualcommOptions::Profiling::kBasic;
    EXPECT_TRUE(AbslParseFlag(kProfiling, &value, &error));
    EXPECT_EQ(value, kProfilingEnum);
    EXPECT_EQ(kProfiling, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kProfiling = "detailed";
    static constexpr QualcommOptions::Profiling kProfilingEnum =
        QualcommOptions::Profiling::kDetailed;
    EXPECT_TRUE(AbslParseFlag(kProfiling, &value, &error));
    EXPECT_EQ(value, kProfilingEnum);
    EXPECT_EQ(kProfiling, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kProfiling = "linting";
    static constexpr QualcommOptions::Profiling kProfilingEnum =
        QualcommOptions::Profiling::kLinting;
    EXPECT_TRUE(AbslParseFlag(kProfiling, &value, &error));
    EXPECT_EQ(value, kProfilingEnum);
    EXPECT_EQ(kProfiling, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kProfiling = "optrace";
    static constexpr QualcommOptions::Profiling kProfilingEnum =
        QualcommOptions::Profiling::kOptrace;
    EXPECT_TRUE(AbslParseFlag(kProfiling, &value, &error));
    EXPECT_EQ(value, kProfilingEnum);
    EXPECT_EQ(kProfiling, AbslUnparseFlag(value));
  }
}

TEST(OpNameFormatTest, Malformed) {
  std::string error;
  QualcommOptions::OpNameFormat value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(OpNameFormatTest, Parse) {
  std::string error;
  QualcommOptions::OpNameFormat value;

  {
    static constexpr absl::string_view kFormat = "detailed";
    static constexpr QualcommOptions::OpNameFormat kEnum =
        QualcommOptions::OpNameFormat::kDetailed;
    EXPECT_TRUE(AbslParseFlag(kFormat, &value, &error));
    EXPECT_EQ(value, kEnum);
    EXPECT_EQ(kFormat, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kFormat = "basic";
    static constexpr QualcommOptions::OpNameFormat kEnum =
        QualcommOptions::OpNameFormat::kBasic;
    EXPECT_TRUE(AbslParseFlag(kFormat, &value, &error));
    EXPECT_EQ(value, kEnum);
    EXPECT_EQ(kFormat, AbslUnparseFlag(value));
  }
}

TEST(OptimizationLevelTest, Parse) {
  std::string error;
  QualcommOptions::OptimizationLevel value;

  {
    static constexpr absl::string_view kOptimizationLevel = "O1";
    static constexpr QualcommOptions::OptimizationLevel kOptimizationLevelEnum =
        QualcommOptions::OptimizationLevel::kOptimizeForInference;
    EXPECT_TRUE(AbslParseFlag(kOptimizationLevel, &value, &error));
    EXPECT_EQ(value, kOptimizationLevelEnum);
    EXPECT_EQ(kOptimizationLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kOptimizationLevel = "O2";
    static constexpr QualcommOptions::OptimizationLevel kOptimizationLevelEnum =
        QualcommOptions::OptimizationLevel::kOptimizeForPrepare;
    EXPECT_TRUE(AbslParseFlag(kOptimizationLevel, &value, &error));
    EXPECT_EQ(value, kOptimizationLevelEnum);
    EXPECT_EQ(kOptimizationLevel, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kOptimizationLevel = "O3";
    static constexpr QualcommOptions::OptimizationLevel kOptimizationLevelEnum =
        QualcommOptions::OptimizationLevel::kOptimizeForInferenceO3;
    EXPECT_TRUE(AbslParseFlag(kOptimizationLevel, &value, &error));
    EXPECT_EQ(value, kOptimizationLevelEnum);
    EXPECT_EQ(kOptimizationLevel, AbslUnparseFlag(value));
  }
}

TEST(GraphPriorityTest, Parse) {
  std::string error;
  QualcommOptions::GraphPriority value;

  {
    static constexpr absl::string_view kGraphPriority = "default";
    static constexpr QualcommOptions::GraphPriority kGraphPriorityEnum =
        QualcommOptions::GraphPriority::kDefault;
    EXPECT_TRUE(AbslParseFlag(kGraphPriority, &value, &error));
    EXPECT_EQ(value, kGraphPriorityEnum);
    EXPECT_EQ(kGraphPriority, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kGraphPriority = "low";
    static constexpr QualcommOptions::GraphPriority kGraphPriorityEnum =
        QualcommOptions::GraphPriority::kLow;
    EXPECT_TRUE(AbslParseFlag(kGraphPriority, &value, &error));
    EXPECT_EQ(value, kGraphPriorityEnum);
    EXPECT_EQ(kGraphPriority, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kGraphPriority = "normal";
    static constexpr QualcommOptions::GraphPriority kGraphPriorityEnum =
        QualcommOptions::GraphPriority::kNormal;
    EXPECT_TRUE(AbslParseFlag(kGraphPriority, &value, &error));
    EXPECT_EQ(value, kGraphPriorityEnum);
    EXPECT_EQ(kGraphPriority, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kGraphPriority = "normal_high";
    static constexpr QualcommOptions::GraphPriority kGraphPriorityEnum =
        QualcommOptions::GraphPriority::kNormalHigh;
    EXPECT_TRUE(AbslParseFlag(kGraphPriority, &value, &error));
    EXPECT_EQ(value, kGraphPriorityEnum);
    EXPECT_EQ(kGraphPriority, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kGraphPriority = "high";
    static constexpr QualcommOptions::GraphPriority kGraphPriorityEnum =
        QualcommOptions::GraphPriority::kHigh;
    EXPECT_TRUE(AbslParseFlag(kGraphPriority, &value, &error));
    EXPECT_EQ(value, kGraphPriorityEnum);
    EXPECT_EQ(kGraphPriority, AbslUnparseFlag(value));
  }
}

TEST(BackendTest, Parse) {
  std::string error;
  QualcommOptions::Backend value;

  {
    static constexpr absl::string_view kBackend = "gpu";
    static constexpr QualcommOptions::Backend kBackendEnum =
        QualcommOptions::Backend::kGpu;
    EXPECT_TRUE(AbslParseFlag(kBackend, &value, &error));
    EXPECT_EQ(value, kBackendEnum);
    EXPECT_EQ(kBackend, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kBackend = "htp";
    static constexpr QualcommOptions::Backend kBackendEnum =
        QualcommOptions::Backend::kHtp;
    EXPECT_TRUE(AbslParseFlag(kBackend, &value, &error));
    EXPECT_EQ(value, kBackendEnum);
    EXPECT_EQ(kBackend, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kBackend = "dsp";
    static constexpr QualcommOptions::Backend kBackendEnum =
        QualcommOptions::Backend::kDsp;
    EXPECT_TRUE(AbslParseFlag(kBackend, &value, &error));
    EXPECT_EQ(value, kBackendEnum);
    EXPECT_EQ(kBackend, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kBackend = "ir";
    static constexpr QualcommOptions::Backend kBackendEnum =
        QualcommOptions::Backend::kIr;
    EXPECT_TRUE(AbslParseFlag(kBackend, &value, &error));
    EXPECT_EQ(value, kBackendEnum);
    EXPECT_EQ(kBackend, AbslUnparseFlag(value));
  }
}

TEST(GraphIOTensorMemTypeTest, Parse) {
  std::string error;
  QualcommOptions::GraphIOTensorMemType value;

  {
    static constexpr absl::string_view kRaw = "raw";
    static constexpr QualcommOptions::GraphIOTensorMemType kRawEnum =
        QualcommOptions::GraphIOTensorMemType::kRaw;
    EXPECT_TRUE(AbslParseFlag(kRaw, &value, &error));
    EXPECT_EQ(value, kRawEnum);
    EXPECT_EQ(kRaw, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kMemHandle = "memhandle";
    static constexpr QualcommOptions::GraphIOTensorMemType kMemHandleEnum =
        QualcommOptions::GraphIOTensorMemType::kMemHandle;
    EXPECT_TRUE(AbslParseFlag(kMemHandle, &value, &error));
    EXPECT_EQ(value, kMemHandleEnum);
    EXPECT_EQ(kMemHandle, AbslUnparseFlag(value));
  }
}

TEST(LpaiTargetTest, Malformed) {
  std::string error;
  QualcommOptions::LpaiTarget value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(LpaiTargetTest, Parse) {
  std::string error;
  QualcommOptions::LpaiTarget value;

  {
    static constexpr absl::string_view kEnv = "x86";
    static constexpr QualcommOptions::LpaiTarget kEnvEnum =
        QualcommOptions::LpaiTarget::kX86;
    EXPECT_TRUE(AbslParseFlag(kEnv, &value, &error));
    EXPECT_EQ(value, kEnvEnum);
    EXPECT_EQ(kEnv, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kEnv = "arm";
    static constexpr QualcommOptions::LpaiTarget kEnvEnum =
        QualcommOptions::LpaiTarget::kArm;
    EXPECT_TRUE(AbslParseFlag(kEnv, &value, &error));
    EXPECT_EQ(value, kEnvEnum);
    EXPECT_EQ(kEnv, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kEnv = "adsp";
    static constexpr QualcommOptions::LpaiTarget kEnvEnum =
        QualcommOptions::LpaiTarget::kAdsp;
    EXPECT_TRUE(AbslParseFlag(kEnv, &value, &error));
    EXPECT_EQ(value, kEnvEnum);
    EXPECT_EQ(kEnv, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kEnv = "tensilica";
    static constexpr QualcommOptions::LpaiTarget kEnvEnum =
        QualcommOptions::LpaiTarget::kTensilica;
    EXPECT_TRUE(AbslParseFlag(kEnv, &value, &error));
    EXPECT_EQ(value, kEnvEnum);
    EXPECT_EQ(kEnv, AbslUnparseFlag(value));
  }
}

TEST(LpaiClientPerfTypeTest, Malformed) {
  std::string error;
  QualcommOptions::LpaiClientPerfType value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(LpaiClientPerfTypeTest, Parse) {
  std::string error;
  QualcommOptions::LpaiClientPerfType value;

  {
    static constexpr absl::string_view kType = "default";
    static constexpr QualcommOptions::LpaiClientPerfType kTypeEnum =
        QualcommOptions::LpaiClientPerfType::kDefault;
    EXPECT_TRUE(AbslParseFlag(kType, &value, &error));
    EXPECT_EQ(value, kTypeEnum);
    EXPECT_EQ(kType, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kType = "real_time";
    static constexpr QualcommOptions::LpaiClientPerfType kTypeEnum =
        QualcommOptions::LpaiClientPerfType::kRealTime;
    EXPECT_TRUE(AbslParseFlag(kType, &value, &error));
    EXPECT_EQ(value, kTypeEnum);
    EXPECT_EQ(kType, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kType = "non_real_time";
    static constexpr QualcommOptions::LpaiClientPerfType kTypeEnum =
        QualcommOptions::LpaiClientPerfType::kNonRealTime;
    EXPECT_TRUE(AbslParseFlag(kType, &value, &error));
    EXPECT_EQ(value, kTypeEnum);
    EXPECT_EQ(kType, AbslUnparseFlag(value));
  }
}

TEST(LpaiCoreAffinityTypeTest, Malformed) {
  std::string error;
  QualcommOptions::LpaiCoreAffinityType value;

  EXPECT_FALSE(AbslParseFlag("boogabooga", &value, &error));
}

TEST(LpaiCoreAffinityTypeTest, Parse) {
  std::string error;
  QualcommOptions::LpaiCoreAffinityType value;

  {
    static constexpr absl::string_view kAffinity = "default";
    static constexpr QualcommOptions::LpaiCoreAffinityType kAffinityEnum =
        QualcommOptions::LpaiCoreAffinityType::kDefault;
    EXPECT_TRUE(AbslParseFlag(kAffinity, &value, &error));
    EXPECT_EQ(value, kAffinityEnum);
    EXPECT_EQ(kAffinity, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kAffinity = "soft";
    static constexpr QualcommOptions::LpaiCoreAffinityType kAffinityEnum =
        QualcommOptions::LpaiCoreAffinityType::kSoft;
    EXPECT_TRUE(AbslParseFlag(kAffinity, &value, &error));
    EXPECT_EQ(value, kAffinityEnum);
    EXPECT_EQ(kAffinity, AbslUnparseFlag(value));
  }

  {
    static constexpr absl::string_view kAffinity = "hard";
    static constexpr QualcommOptions::LpaiCoreAffinityType kAffinityEnum =
        QualcommOptions::LpaiCoreAffinityType::kHard;
    EXPECT_TRUE(AbslParseFlag(kAffinity, &value, &error));
    EXPECT_EQ(value, kAffinityEnum);
    EXPECT_EQ(kAffinity, AbslUnparseFlag(value));
  }
}

TEST(CustomOpPackageFlagTest, ParseUnparse) {
  std::string error;
  QualcommOptions::CustomOpPackage value;
  static constexpr absl::string_view kFlagValue =
      "name:pkg;interface_provider:provider;compile_package_path:compile.so;"
      "dispatch_package_path:dispatch.so;target:HTP;";
  EXPECT_TRUE(AbslParseFlag(kFlagValue, &value, &error));
  EXPECT_EQ(value.name, "pkg");
  EXPECT_EQ(value.interface_provider, "provider");
  EXPECT_EQ(value.compile_package_path, "compile.so");
  EXPECT_EQ(value.dispatch_package_path, "dispatch.so");
  EXPECT_EQ(value.target, "HTP");
  EXPECT_EQ(AbslUnparseFlag(value), kFlagValue);
}

TEST(QualcommOptionsFromFlagsTest, DefaultValue) {
  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_EQ(options.Value().GetLogLevel(), QualcommOptions::LogLevel::kInfo);
  EXPECT_EQ(options.Value().GetProfiling(), QualcommOptions::Profiling::kOff);
  EXPECT_FALSE(options.Value().GetEnableWeightSharing());
  EXPECT_TRUE(options.Value().GetUseConvHMX());
  EXPECT_TRUE(options.Value().GetUseFoldReLU());
  EXPECT_EQ(options.Value().GetOpNameFormat(),
            QualcommOptions::OpNameFormat::kBasic);
  EXPECT_FALSE(options.Value().GetHtpDlbc());
  EXPECT_FALSE(options.Value().GetHtpDlbcWeights());
  EXPECT_EQ(options.Value().GetHtpPPoint(), 0);
  EXPECT_EQ(options.Value().GetHtpWeightSharingChannelTileSize(), 0);
  EXPECT_EQ(options.Value().GetHtpPerformanceMode(),
            QualcommOptions::HtpPerformanceMode::kDefault);
  EXPECT_EQ(options.Value().GetDspPerformanceMode(),
            QualcommOptions::DspPerformanceMode::kDefault);
  EXPECT_EQ(options.Value().GetHtpPerfCtrlMode(),
            QualcommOptions::HtpPerfCtrlMode::kManual);
  EXPECT_EQ(options.Value().GetHtpPdSession(),
            QualcommOptions::HtpPdSession::kUnsigned);
  EXPECT_EQ(options.Value().GetDspPerfCtrlMode(),
            QualcommOptions::DspPerfCtrlMode::kManual);
  EXPECT_EQ(options.Value().GetDspPdSession(),
            QualcommOptions::DspPdSession::kUnsigned);
  EXPECT_EQ(options.Value().GetDspEncoding(),
            QualcommOptions::DspEncoding::kStatic);
  EXPECT_TRUE(options.Value().GetDumpTensorIds().empty());
  EXPECT_EQ(options.Value().GetVtcmSize(), 0);
  EXPECT_EQ(options.Value().GetHtpDeviceId(), 0);
  EXPECT_FALSE(options.Value().GetHtpContextInitAcceleration());
  EXPECT_EQ(options.Value().GetNumHvxThreads(), 0);
  EXPECT_EQ(options.Value().GetHtpFileReadMemoryBudgetMB(), 0);
  EXPECT_EQ(options.Value().GetOptimizationLevel(),
            QualcommOptions::OptimizationLevel::kOptimizeForInferenceO3);
  EXPECT_EQ(options.Value().GetGraphPriority(),
            QualcommOptions::GraphPriority::kDefault);
  EXPECT_EQ(options.Value().GetBackend(), QualcommOptions::Backend::kHtp);
  EXPECT_EQ(options.Value().GetGraphIOTensorMemType(),
            QualcommOptions::GraphIOTensorMemType::kMemHandle);
  EXPECT_EQ(options.Value().GetLpaiTarget(),
            QualcommOptions::LpaiTarget::kAdsp);
  EXPECT_EQ(options.Value().GetLpaiFps(), 1);
  EXPECT_EQ(options.Value().GetLpaiFtrtRatio(), 10);
  EXPECT_EQ(options.Value().GetLpaiClientPerfType(),
            QualcommOptions::LpaiClientPerfType::kDefault);
  EXPECT_EQ(options.Value().GetLpaiCoreAffinityType(),
            QualcommOptions::LpaiCoreAffinityType::kDefault);
  EXPECT_EQ(options.Value().GetLpaiCoreSelection(), 0);
  EXPECT_EQ(options.Value().GetLpaiPrepareConfig(), "");
  EXPECT_EQ(options.Value().GetQnnLibDir(), "");
  EXPECT_EQ(options.Value().GetDspSkelDir(), "");
  EXPECT_EQ(options.Value().GetCustomOpOverrideOps(), "");
}

TEST(QualcommOptionsFromFlagsTest, TensorDumpDir) {
  absl::SetFlag(&FLAGS_qualcomm_tensor_dump_dir, "/custom/tensor_dumps");

  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_EQ(options.Value().GetTensorDumpDir(), "/custom/tensor_dumps");

  absl::SetFlag(&FLAGS_qualcomm_tensor_dump_dir, "");
}

TEST(QualcommOptionsFromFlagsTest, CustomQnnLibAndDspSkelDirs) {
  absl::SetFlag(&FLAGS_qualcomm_qnn_lib_dir, "/custom/qnn/lib");
  absl::SetFlag(&FLAGS_qualcomm_dsp_skel_dir, "/custom/dsp/skel");

  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_EQ(options.Value().GetQnnLibDir(), "/custom/qnn/lib");
  EXPECT_EQ(options.Value().GetDspSkelDir(), "/custom/dsp/skel");

  absl::SetFlag(&FLAGS_qualcomm_qnn_lib_dir, "");
  absl::SetFlag(&FLAGS_qualcomm_dsp_skel_dir, "");
}

TEST(QualcommOptionsFromFlagsTest, CustomLpaiPrepareConfig) {
  absl::SetFlag(&FLAGS_qualcomm_lpai_prepare_config,
                "/tmp/lpai_prepare.json");

  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_EQ(options.Value().GetLpaiPrepareConfig(),
            "/tmp/lpai_prepare.json");

  absl::SetFlag(&FLAGS_qualcomm_lpai_prepare_config, "");
}

TEST(QualcommOptionsFromFlagsTest, CustomOpOverrideOps) {
  absl::SetFlag(&FLAGS_qualcomm_custom_op_override_ops, "Softmax,Conv2d");

  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());

  const auto ops = options.Value().GetCustomOpOverrideOps();
  ASSERT_EQ(ops.size(), 2);
  EXPECT_TRUE(std::find(ops.begin(), ops.end(), kLiteRtOpCodeTflSoftmax) !=
              ops.end());
  EXPECT_TRUE(std::find(ops.begin(), ops.end(), kLiteRtOpCodeTflConv2d) !=
              ops.end());

  absl::SetFlag(&FLAGS_qualcomm_custom_op_override_ops, "");
}

TEST(QualcommOptionsFromFlagsTest, CustomOpOverrideOpsInvalidName) {
  absl::SetFlag(&FLAGS_qualcomm_custom_op_override_ops, "InvalidOpName");

  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  EXPECT_FALSE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());

  absl::SetFlag(&FLAGS_qualcomm_custom_op_override_ops, "");
}

TEST(QualcommOptionsFromFlagsTest, HtpDeviceId) {
  absl::SetFlag(&FLAGS_qualcomm_htp_device_id, 2);
  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_EQ(options.Value().GetHtpDeviceId(), 2);
  absl::SetFlag(&FLAGS_qualcomm_htp_device_id, 0);
}

TEST(QualcommOptionsFromFlagsTest, HtpWeightSharingChannelTileSize) {
  absl::SetFlag(&FLAGS_qualcomm_htp_weight_sharing_channel_tile_size, 64);
  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_EQ(options.Value().GetHtpWeightSharingChannelTileSize(), 64);
  absl::SetFlag(&FLAGS_qualcomm_htp_weight_sharing_channel_tile_size, 0);
}

TEST(QualcommOptionsFromFlagsTest, DlbcFlags) {
  absl::SetFlag(&FLAGS_qualcomm_htp_dlbc, true);
  absl::SetFlag(&FLAGS_qualcomm_htp_dlbc_weights, true);

  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_TRUE(options.Value().GetHtpDlbc());
  EXPECT_TRUE(options.Value().GetHtpDlbcWeights());

  absl::SetFlag(&FLAGS_qualcomm_htp_dlbc, false);
  absl::SetFlag(&FLAGS_qualcomm_htp_dlbc_weights, false);
}

TEST(QualcommOptionsFromFlagsTest, HtpContextInitAcceleration) {
  absl::SetFlag(&FLAGS_qualcomm_htp_context_init_acceleration, true);
  Expected<QualcommOptions> options = QualcommOptions::Create();
  ASSERT_TRUE(options.HasValue());
  ASSERT_TRUE(UpdateQualcommOptionsFromFlags(options.Value()).HasValue());
  EXPECT_TRUE(options.Value().GetHtpContextInitAcceleration());
  absl::SetFlag(&FLAGS_qualcomm_htp_context_init_acceleration, false);
}

}  // namespace
}  // namespace litert::qualcomm
