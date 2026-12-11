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

#include "litert/vendors/nvidia/compiler/aux_stream_policy.h"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;

constexpr AuxStreamEngineKind kAllKinds[] = {
    AuxStreamEngineKind::kOther,   AuxStreamEngineKind::kPrefill,
    AuxStreamEngineKind::kDecode,  AuxStreamEngineKind::kVerify,
    AuxStreamEngineKind::kDrafter,
};

// A process environment that is a map: a variable not in it is unset.
std::function<const char*(const char*)> Environment(
    const std::map<std::string, std::string>& variables) {
  return [&variables](const char* name) -> const char* {
    const auto found = variables.find(name);
    return found == variables.end() ? nullptr : found->second.c_str();
  };
}

AuxStreamEngine EngineOf(AuxStreamEngineKind kind) {
  AuxStreamEngine engine;
  engine.kind = kind;
  engine.rows = 1;
  engine.context = 4096;
  engine.compute_capability = 89;
  return engine;
}

TEST(AuxStreamPolicyTest, TheKindIsTheSignatureInFrontOfTheInputNames) {
  EXPECT_EQ(AuxStreamEngineKindOf(
                {"verify_embeddings", "verify_input_pos", "kv_cache_k_0"},
                /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kVerify);
  EXPECT_EQ(AuxStreamEngineKindOf({"decode_embeddings", "decode_input_pos:0"},
                                  /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kDecode);
  EXPECT_EQ(AuxStreamEngineKindOf(
                {"prefill_1024_embeddings", "prefill_1024_input_pos"},
                /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kPrefill);
  // The signature's inputs need not come first.
  EXPECT_EQ(AuxStreamEngineKindOf({"kv_cache_k_0", "decode_embeddings"},
                                  /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kDecode);
}

TEST(AuxStreamPolicyTest, InputsWithoutASignatureNameAreOfNoKind) {
  EXPECT_EQ(AuxStreamEngineKindOf({}, /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kOther);
  EXPECT_EQ(AuxStreamEngineKindOf({"embeddings", "input_pos", "kv_cache_k_0"},
                                  /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kOther);
  // The signature's name is a prefix up to its underscore, not a substring.
  EXPECT_EQ(AuxStreamEngineKindOf(
                {"decoder_state", "verifying", "prefilled", "my_decode_input"},
                /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kOther);
}

TEST(AuxStreamPolicyTest, AnEngineThatReadsSharedCachesIsADrafter) {
  for (const std::vector<std::string>& names :
       {std::vector<std::string>{},
        std::vector<std::string>{"decode_embeddings", "decode_input_pos"},
        std::vector<std::string>{"verify_embeddings"},
        std::vector<std::string>{"prefill_1024_embeddings"}}) {
    EXPECT_EQ(AuxStreamEngineKindOf(names, /*reads_shared_caches=*/true),
              AuxStreamEngineKind::kDrafter);
  }
}

TEST(AuxStreamPolicyTest, AVerifyInputDecidesBeforeTheOtherSignatures) {
  // The rule of the builder's batched engines: any verify_ input.
  EXPECT_EQ(AuxStreamEngineKindOf({"decode_embeddings", "verify_input_pos"},
                                  /*reads_shared_caches=*/false),
            AuxStreamEngineKind::kVerify);
  // Between decode and prefill the first such input decides.
  EXPECT_EQ(
      AuxStreamEngineKindOf({"prefill_1024_embeddings", "decode_embeddings"},
                            /*reads_shared_caches=*/false),
      AuxStreamEngineKind::kPrefill);
}

TEST(AuxStreamPolicyTest, OnlyTheKindsWithASignatureHaveAVariable) {
  EXPECT_EQ(AuxStreamKindVariable(AuxStreamEngineKind::kOther), nullptr);
  EXPECT_STREQ(AuxStreamKindVariable(AuxStreamEngineKind::kPrefill),
               "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL");
  EXPECT_STREQ(AuxStreamKindVariable(AuxStreamEngineKind::kDecode),
               "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE");
  EXPECT_STREQ(AuxStreamKindVariable(AuxStreamEngineKind::kVerify),
               "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY");
  EXPECT_STREQ(AuxStreamKindVariable(AuxStreamEngineKind::kDrafter),
               "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER");
  EXPECT_STREQ(AuxStreamEngineKindName(AuxStreamEngineKind::kOther), "other");
  EXPECT_STREQ(AuxStreamEngineKindName(AuxStreamEngineKind::kPrefill),
               "prefill");
  EXPECT_STREQ(AuxStreamEngineKindName(AuxStreamEngineKind::kDecode), "decode");
  EXPECT_STREQ(AuxStreamEngineKindName(AuxStreamEngineKind::kVerify), "verify");
  EXPECT_STREQ(AuxStreamEngineKindName(AuxStreamEngineKind::kDrafter),
               "drafter");
}

TEST(AuxStreamPolicyTest, ParsesTheCountsAndTheHeuristic) {
  for (int32_t count = 0; count <= 8; ++count) {
    const AuxStreamSetting setting =
        ParseAuxStreamSetting(std::to_string(count).c_str());
    EXPECT_TRUE(setting.valid) << count;
    EXPECT_EQ(setting.max_aux_streams, std::optional<int32_t>(count));
  }
  for (const char* heuristic : {"auto", "-1"}) {
    const AuxStreamSetting setting = ParseAuxStreamSetting(heuristic);
    EXPECT_TRUE(setting.valid) << heuristic;
    EXPECT_FALSE(setting.max_aux_streams.has_value()) << heuristic;
  }
}

TEST(AuxStreamPolicyTest, RejectsEverythingElse) {
  for (const char* value : {"9", "-2", "2x", "", "x2", "AUTO", "auto ", "2 ",
                            "1.5", "99999999999", "-99999999999", "0x2"}) {
    const AuxStreamSetting setting = ParseAuxStreamSetting(value);
    EXPECT_FALSE(setting.valid) << "'" << value << "'";
    EXPECT_FALSE(setting.max_aux_streams.has_value()) << "'" << value << "'";
  }
  EXPECT_FALSE(ParseAuxStreamSetting(nullptr).valid);
}

TEST(AuxStreamPolicyTest, VersionOneOfTheTableIsTwoForEveryEngine) {
  ASSERT_EQ(kAuxStreamPolicyVersion, 1)
      << "a later table needs its own expectations here";
  for (AuxStreamEngineKind kind : kAllKinds) {
    for (int64_t rows : {0, 1, 2, 5, 8, 128, 1024}) {
      for (int64_t context :
           {0, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144}) {
        for (int compute_capability : {0, 75, 86, 89, 90, 100, 120}) {
          AuxStreamEngine engine;
          engine.kind = kind;
          engine.rows = rows;
          engine.context = context;
          engine.compute_capability = compute_capability;
          EXPECT_EQ(DefaultMaxAuxStreams(engine), std::optional<int32_t>(2))
              << AuxStreamEngineKindName(kind) << " rows=" << rows
              << " context=" << context << " sm=" << compute_capability;
        }
      }
    }
  }
}

TEST(AuxStreamPolicyTest, OnlyALaterTableIsInTheCacheKey) {
  // The engines of version 1 are those built before the table: no line, so
  // that their keys stay what they were.
  EXPECT_EQ(AuxStreamPolicyCacheKeyToken(1), "");
  EXPECT_EQ(AuxStreamPolicyCacheKeyToken(2), "aux_stream_policy=2\n");
  EXPECT_EQ(AuxStreamPolicyCacheKeyToken(17), "aux_stream_policy=17\n");
  EXPECT_NE(AuxStreamPolicyCacheKeyToken(2), AuxStreamPolicyCacheKeyToken(3));
  EXPECT_EQ(AuxStreamPolicyCacheKeyToken(),
            AuxStreamPolicyCacheKeyToken(kAuxStreamPolicyVersion));
}

TEST(AuxStreamPolicyTest, WithoutVariablesTheTableChooses) {
  const std::map<std::string, std::string> variables;
  for (AuxStreamEngineKind kind : kAllKinds) {
    const AuxStreamEngine engine = EngineOf(kind);
    const AuxStreamChoice choice =
        ResolveMaxAuxStreams(engine, Environment(variables));
    EXPECT_EQ(choice.max_aux_streams, DefaultMaxAuxStreams(engine));
    EXPECT_EQ(choice.source, "policy");
    EXPECT_THAT(choice.ignored, IsEmpty());
  }
}

TEST(AuxStreamPolicyTest, TheVariableOfTheKindWinsOverTheGlobalOne) {
  const std::map<std::string, std::string> variables = {
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "4"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY", "0"},
      {"LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS", "0"},
  };
  const AuxStreamChoice verify = ResolveMaxAuxStreams(
      EngineOf(AuxStreamEngineKind::kVerify), Environment(variables));
  EXPECT_EQ(verify.max_aux_streams, std::optional<int32_t>(0));
  EXPECT_EQ(verify.source, "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY");
  EXPECT_THAT(verify.ignored, IsEmpty());
}

TEST(AuxStreamPolicyTest, TheGlobalVariableWinsOverTheTable) {
  for (const char* adaptive : {"1", "0"}) {
    const std::map<std::string, std::string> variables = {
        {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "4"},
        {"LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS", adaptive},
    };
    for (AuxStreamEngineKind kind : kAllKinds) {
      const AuxStreamChoice choice =
          ResolveMaxAuxStreams(EngineOf(kind), Environment(variables));
      EXPECT_EQ(choice.max_aux_streams, std::optional<int32_t>(4));
      EXPECT_EQ(choice.source, "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS");
      EXPECT_THAT(choice.ignored, IsEmpty());
    }
  }
}

TEST(AuxStreamPolicyTest, AVariableCanLeaveTheNumberToTensorRt) {
  for (const char* heuristic : {"auto", "-1"}) {
    const std::map<std::string, std::string> global = {
        {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", heuristic},
    };
    const AuxStreamChoice all = ResolveMaxAuxStreams(
        EngineOf(AuxStreamEngineKind::kDecode), Environment(global));
    EXPECT_FALSE(all.max_aux_streams.has_value());
    EXPECT_EQ(all.source, "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS");

    const std::map<std::string, std::string> kind = {
        {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "3"},
        {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER", heuristic},
    };
    const AuxStreamChoice drafter = ResolveMaxAuxStreams(
        EngineOf(AuxStreamEngineKind::kDrafter), Environment(kind));
    EXPECT_FALSE(drafter.max_aux_streams.has_value());
    EXPECT_EQ(drafter.source, "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER");
  }
}

TEST(AuxStreamPolicyTest, WithTheTableOffEveryEngineGetsTheLegacyTwo) {
  const std::map<std::string, std::string> variables = {
      {"LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS", "0"},
  };
  for (AuxStreamEngineKind kind : kAllKinds) {
    const AuxStreamChoice choice =
        ResolveMaxAuxStreams(EngineOf(kind), Environment(variables));
    EXPECT_EQ(choice.max_aux_streams, std::optional<int32_t>(2));
    EXPECT_EQ(choice.source, "legacy");
    EXPECT_THAT(choice.ignored, IsEmpty());
  }
}

TEST(AuxStreamPolicyTest, TheTableIsOnUnlessItsSwitchIsZero) {
  for (const char* adaptive : {"", "1", "true", "00"}) {
    const std::map<std::string, std::string> variables = {
        {"LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS", adaptive},
    };
    const AuxStreamChoice choice = ResolveMaxAuxStreams(
        EngineOf(AuxStreamEngineKind::kDecode), Environment(variables));
    EXPECT_EQ(choice.source, "policy") << "'" << adaptive << "'";
  }
}

TEST(AuxStreamPolicyTest, AVariableOfOneKindLeavesTheOtherKindsAlone) {
  const struct {
    AuxStreamEngineKind kind;
    const char* variable;
  } kKinds[] = {
      {AuxStreamEngineKind::kPrefill,
       "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL"},
      {AuxStreamEngineKind::kDecode,
       "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE"},
      {AuxStreamEngineKind::kVerify,
       "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY"},
      {AuxStreamEngineKind::kDrafter,
       "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER"},
  };
  for (const auto& set : kKinds) {
    SCOPED_TRACE(set.variable);
    const std::map<std::string, std::string> variables = {{set.variable, "7"}};
    for (AuxStreamEngineKind kind : kAllKinds) {
      SCOPED_TRACE(AuxStreamEngineKindName(kind));
      const AuxStreamEngine engine = EngineOf(kind);
      const AuxStreamChoice choice =
          ResolveMaxAuxStreams(engine, Environment(variables));
      if (kind == set.kind) {
        EXPECT_EQ(choice.max_aux_streams, std::optional<int32_t>(7));
        EXPECT_EQ(choice.source, set.variable);
      } else {
        EXPECT_EQ(choice.max_aux_streams, DefaultMaxAuxStreams(engine));
        EXPECT_EQ(choice.source, "policy");
      }
      EXPECT_THAT(choice.ignored, IsEmpty());
    }
  }
}

TEST(AuxStreamPolicyTest, AnEmptyVariableIsAnUnsetOne) {
  const std::map<std::string, std::string> variables = {
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", ""},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE", ""},
  };
  const AuxStreamChoice choice = ResolveMaxAuxStreams(
      EngineOf(AuxStreamEngineKind::kDecode), Environment(variables));
  EXPECT_EQ(choice.max_aux_streams, std::optional<int32_t>(2));
  EXPECT_EQ(choice.source, "policy");
  EXPECT_THAT(choice.ignored, IsEmpty());
}

TEST(AuxStreamPolicyTest, AnInvalidVariableIsSkippedAndReported) {
  // The variable of the kind is skipped for the global one.
  const std::map<std::string, std::string> kind_invalid = {
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "5"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL", "9"},
  };
  const AuxStreamChoice prefill = ResolveMaxAuxStreams(
      EngineOf(AuxStreamEngineKind::kPrefill), Environment(kind_invalid));
  EXPECT_EQ(prefill.max_aux_streams, std::optional<int32_t>(5));
  EXPECT_EQ(prefill.source, "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS");
  EXPECT_THAT(
      prefill.ignored,
      ElementsAre(Pair("LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL", "9")));
  // Another kind never reads it.
  const AuxStreamChoice decode = ResolveMaxAuxStreams(
      EngineOf(AuxStreamEngineKind::kDecode), Environment(kind_invalid));
  EXPECT_EQ(decode.max_aux_streams, std::optional<int32_t>(5));
  EXPECT_THAT(decode.ignored, IsEmpty());

  // Both skipped: the table, as before the variables of the kinds (an invalid
  // global value gave the default 2).
  const std::map<std::string, std::string> both_invalid = {
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "2x"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY", "-2"},
  };
  const AuxStreamChoice verify = ResolveMaxAuxStreams(
      EngineOf(AuxStreamEngineKind::kVerify), Environment(both_invalid));
  EXPECT_EQ(verify.max_aux_streams, std::optional<int32_t>(2));
  EXPECT_EQ(verify.source, "policy");
  EXPECT_THAT(
      verify.ignored,
      ElementsAre(Pair("LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY", "-2"),
                  Pair("LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "2x")));
}

TEST(AuxStreamPolicyTest, AnEngineOfNoKindReadsOnlyTheGlobalVariable) {
  const std::map<std::string, std::string> variables = {
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS", "1"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL", "5"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE", "6"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY", "7"},
      {"LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER", "8"},
  };
  const AuxStreamChoice choice = ResolveMaxAuxStreams(
      EngineOf(AuxStreamEngineKind::kOther), Environment(variables));
  EXPECT_EQ(choice.max_aux_streams, std::optional<int32_t>(1));
  EXPECT_EQ(choice.source, "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS");
}

}  // namespace
}  // namespace litert::nvidia
