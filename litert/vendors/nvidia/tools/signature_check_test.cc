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

#include "litert/vendors/nvidia/tools/signature_check.h"

#include <filesystem>  // NOLINT
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl

namespace litert::nvidia::signature_check {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

void WriteAll(const std::string& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary) << bytes;
}

std::string Floats(const std::vector<float>& values) {
  return std::string(reinterpret_cast<const char*>(values.data()),
                     values.size() * sizeof(float));
}

// A run's directory with one tensor of one call.
std::string OneTensor(const std::string& name, const std::string& tensor,
                      const std::string& dtype, const std::string& shape,
                      int next_pos, const std::string& bytes) {
  const std::string dir = ::testing::TempDir() + "/" + name;
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/t.raw", bytes);
  WriteAll(dir + "/index.jsonl",
           absl::StrCat("{\"call\":0,\"signature\":\"decode\",\"tensor\":\"",
                        tensor, "\",\"kind\":\"state\",\"state\":\"", tensor,
                        "\",\"dtype\":\"", dtype, "\",\"shape\":", shape,
                        ",\"pos\":", next_pos - 1,
                        ",\"rows\":1,\"width\":1,\"next_pos\":", next_pos,
                        ",\"stale\":false,\"file\":\"t.raw\"}\n"));
  return dir;
}

TEST(SignatureCheckCompareTest, FloatsCompareToTheTolerance) {
  const std::string ref = OneTensor("f_ref", "kv_cache_r_0", "float32", "[1,4]",
                                    1, Floats({1, -2, 4, 0}));
  const std::string near_run =
      OneTensor("f_near", "kv_cache_r_0", "float32", "[1,4]", 1,
                Floats({1, -2, 4.002f, 0}));
  auto same = Compare(ref, ref, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok);
  EXPECT_EQ(same->compared, 1);
  EXPECT_THAT(same->report,
              HasSubstr("call 0 decode kv_cache_r_0: relative 0 (0 of 4) "
                        "equal bits\n"));
  // 0.002 of 4 is 5e-4.
  auto loose = Compare(ref, near_run, 1e-3, "");
  ASSERT_TRUE(loose);
  EXPECT_TRUE(loose->ok) << loose->report;
  EXPECT_THAT(loose->report, Not(HasSubstr("equal bits")));
  auto tight = Compare(ref, near_run, 1e-4, "");
  ASSERT_TRUE(tight);
  EXPECT_FALSE(tight->ok);
  EXPECT_THAT(tight->report, HasSubstr("call 0 decode kv_cache_r_0"));
  EXPECT_THAT(tight->report, HasSubstr("(!)"));
}

TEST(SignatureCheckCompareTest, IntegersCompareExactly) {
  const std::string a(8, '\1');
  std::string b = a;
  b[5] = '\2';
  const std::string ref =
      OneTensor("i_ref", "draft_ids", "int32", "[1,2]", 1, a);
  const std::string test =
      OneTensor("i_test", "draft_ids", "int32", "[1,2]", 1, b);
  auto same = Compare(ref, ref, 1.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok);
  auto differ = Compare(ref, test, 1.0, "");
  ASSERT_TRUE(differ);
  EXPECT_FALSE(differ->ok);
  EXPECT_THAT(differ->report, HasSubstr("draft_ids: 1 of 2 differ (!)"));
}

TEST(SignatureCheckCompareTest, AnOpenBlockComparesItsLiveSlotsOnly) {
  // A ring of 4 slots, 2 wide, before position 6: slots 0 and 1 are live.
  const std::vector<float> ring = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<float> dead = ring, live = ring;
  dead[4] = dead[7] = 100;
  live[3] = 100;
  const char* name = "kv_cache_idx_ring_k_1";
  const std::string ref =
      OneTensor("r_ref", name, "float32", "[1,4,2]", 6, Floats(ring));
  auto fine = Compare(
      ref, OneTensor("r_dead", name, "float32", "[1,4,2]", 6, Floats(dead)),
      0.0, "");
  ASSERT_TRUE(fine);
  EXPECT_TRUE(fine->ok) << fine->report;
  auto wrong = Compare(
      ref, OneTensor("r_live", name, "float32", "[1,4,2]", 6, Floats(live)),
      0.0, "");
  ASSERT_TRUE(wrong);
  EXPECT_FALSE(wrong->ok);
  // The same bytes under another name are compared whole.
  auto whole = Compare(
      OneTensor("w_ref", "kv_cache_r_0", "float32", "[1,4,2]", 6, Floats(ring)),
      OneTensor("w_dead", "kv_cache_r_0", "float32", "[1,4,2]", 6,
                Floats(dead)),
      0.0, "");
  ASSERT_TRUE(whole);
  EXPECT_FALSE(whole->ok);
  // And a per-row copy of the ring under the ring's rule.
  const char* copy = "kv_cache_vstep0_idx_ring_k_1";
  auto step =
      Compare(OneTensor("s_ref", copy, "float32", "[1,4,2]", 6, Floats(ring)),
              OneTensor("s_dead", copy, "float32", "[1,4,2]", 6, Floats(dead)),
              0.0, "");
  ASSERT_TRUE(step);
  EXPECT_TRUE(step->ok) << step->report;
}

TEST(SignatureCheckCompareTest, AMissingTensorOrRunFails) {
  const std::string ref =
      OneTensor("m_ref", "kv_cache_r_0", "float32", "[1,1]", 1, Floats({1}));
  const std::string other =
      OneTensor("m_other", "kv_cache_r_1", "float32", "[1,1]", 1, Floats({1}));
  auto missing = Compare(ref, other, 1.0, "");
  ASSERT_TRUE(missing);
  EXPECT_FALSE(missing->ok);
  EXPECT_THAT(missing->report,
              HasSubstr("kv_cache_r_0: the test has no such tensor"));
  EXPECT_FALSE(Compare(ref, ::testing::TempDir() + "/no_such_run", 1.0, ""));
  const std::string failed = ::testing::TempDir() + "/m_failed";
  std::filesystem::create_directories(failed);
  WriteAll(
      failed + "/index.jsonl",
      "{\"call\":0,\"signature\":\"decode\",\"error\":\"it \\\"broke\\\"\"}\n");
  auto broken = Compare(ref, failed, 1.0, "");
  ASSERT_TRUE(broken);
  EXPECT_FALSE(broken->ok);
  EXPECT_THAT(broken->report, HasSubstr("the test failed: it \"broke\""));
  auto empty = Compare(failed, failed, 1.0, "");
  ASSERT_TRUE(empty);
  EXPECT_FALSE(empty->ok);
}

// An index line of a float32 tensor of a call of `width` rows from `pos`.
std::string Line(int call, const std::string& signature,
                 const std::string& tensor, const std::string& state,
                 const std::string& shape, int pos, int width, int next_pos,
                 bool stale, const std::string& file) {
  return absl::StrCat(
      "{\"call\":", call, ",\"signature\":\"", signature, "\",\"tensor\":\"",
      tensor, "\",\"kind\":\"", state.empty() ? "output" : "state",
      "\",\"state\":\"", state, "\",\"dtype\":\"float32\",\"shape\":", shape,
      ",\"pos\":", pos, ",\"rows\":", width, ",\"width\":", width,
      ",\"next_pos\":", next_pos, ",\"stale\":", stale ? "true" : "false",
      ",\"file\":\"", file, "\"}\n");
}

TEST(SignatureCheckConsistencyTest, RowsAndStatesMatchByPosition) {
  const std::string narrow = ::testing::TempDir() + "/c_narrow";
  const std::string wide = ::testing::TempDir() + "/c_wide";
  std::filesystem::create_directories(narrow);
  std::filesystem::create_directories(wide);
  // Two one-row calls from position 4, and one call of two rows.
  WriteAll(narrow + "/l4", Floats({1, 2}));
  WriteAll(narrow + "/l5", Floats({3, 4}));
  WriteAll(narrow + "/s5", Floats({5}));
  WriteAll(narrow + "/s6", Floats({6}));
  const char* state = "kv_cache_c_0";
  WriteAll(
      narrow + "/index.jsonl",
      Line(0, "decode", "logits", "", "[1,1,2]", 4, 1, 5, false, "l4") +
          Line(0, "decode", state, state, "[1,1]", 4, 1, 5, false, "s5") +
          Line(1, "decode", "logits", "", "[1,1,2]", 5, 1, 6, false, "l5") +
          Line(1, "decode", state, state, "[1,1]", 5, 1, 6, false, "s6"));
  WriteAll(wide + "/l", Floats({1, 2, 3, 4}));
  WriteAll(wide + "/s5", Floats({5}));
  WriteAll(wide + "/s6", Floats({6}));
  WriteAll(wide + "/old", Floats({7}));
  // The last line is a state that a rollback left alone: not compared.
  const std::string index =
      Line(0, "verify_2", "logits", "", "[1,2,2]", 4, 2, 6, false, "l") +
      Line(0, "verify_2", "kv_cache_vstep0_c_0", state, "[1,1]", 4, 2, 5, false,
           "s5") +
      Line(0, "verify_2", state, state, "[1,1]", 4, 2, 6, false, "s6") +
      Line(1, "decode", "kv_cache_k_1", "kv_cache_k_1", "[1,1]", 5, 1, 6, true,
           "old");
  WriteAll(wide + "/index.jsonl", index);
  auto verdict = Consistency(narrow, wide, 0.0);
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;
  EXPECT_EQ(verdict->compared, 4);
  EXPECT_THAT(verdict->report,
              HasSubstr("call 0 verify_2 logits row 1 (position 5): relative 0 "
                        "(0 of 4) equal bits"));
  EXPECT_THAT(verdict->report,
              HasSubstr("call 0 verify_2 kv_cache_vstep0_c_0 (kv_cache_c_0 "
                        "before position 5): relative 0 (0 of 5)"));
  // The second row's values in the first row's place.
  WriteAll(wide + "/l", Floats({3, 4, 3, 4}));
  auto rows = Consistency(narrow, wide, 0.1);
  ASSERT_TRUE(rows);
  EXPECT_FALSE(rows->ok);
  EXPECT_THAT(rows->report,
              HasSubstr("logits row 0 (position 4): relative 1 (2 of 2) (!)"));
  EXPECT_THAT(
      rows->report,
      HasSubstr("logits row 1 (position 5): relative 0 (0 of 4) equal"));
  WriteAll(wide + "/l", Floats({1, 2, 3, 4}));
  // A state after a position the other run did not reach has no counterpart.
  WriteAll(wide + "/index.jsonl", index + Line(1, "decode", state, state,
                                               "[1,1]", 6, 1, 7, false, "s6"));
  auto later = Consistency(narrow, wide, 0.1);
  ASSERT_TRUE(later);
  EXPECT_FALSE(later->ok);
  EXPECT_THAT(later->report,
              HasSubstr(absl::StrCat("call 1 decode kv_cache_c_0 (kv_cache_c_0 "
                                     "before position 7): ",
                                     narrow, " has no such state (!)")));
}

TEST(SignatureCheckCompareTest, ANaNMatchesNothingAndAnInfinityItself) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const auto run = [](const std::string& name,
                      const std::vector<float>& values) {
    return OneTensor(name, "logits", "float32", "[1,2]", 1, Floats(values));
  };
  const std::string nans = run("n_nan", {1, nan});
  for (const auto& [ref, test] :
       std::vector<std::pair<std::string, std::string>>{
           {nans, nans},
           {run("n_ref", {1, 2}), nans},
           {nans, run("n_test", {1, 2})},
           {run("n_all", {nan, nan}), run("n_all_too", {nan, nan})},
           {run("n_inf", {1, inf}), run("n_minus_inf", {1, -inf})}}) {
    auto verdict = Compare(ref, test, 1.0, "");
    ASSERT_TRUE(verdict);
    EXPECT_FALSE(verdict->ok) << verdict->report;
    EXPECT_THAT(verdict->report, HasSubstr("not finite (!)"));
    auto consistent = Consistency(ref, test, 1.0);
    ASSERT_TRUE(consistent);
    EXPECT_FALSE(consistent->ok) << consistent->report;
  }
  const std::string infinite = run("n_inf_too", {1, inf});
  auto same = Compare(infinite, infinite, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
}

TEST(SignatureCheckCompareTest, AnotherSignatureOrShapeIsNotTheTensor) {
  const std::string values = Floats({1, 2, 3, 4, 5, 6, 7, 8});
  const auto run = [&](const std::string& name, const std::string& signature,
                       const std::string& shape, int width) {
    const std::string dir = ::testing::TempDir() + "/" + name;
    std::filesystem::create_directories(dir);
    WriteAll(dir + "/t", values);
    WriteAll(dir + "/index.jsonl", Line(0, signature, "logits", "", shape, 0,
                                        width, width, false, "t"));
    return dir;
  };
  const std::string ref = run("t_ref", "decode", "[1,2,4]", 2);
  auto same = Compare(ref, ref, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  auto shape = Compare(ref, run("t_shape", "decode", "[1,4,2]", 4), 1.0, "");
  ASSERT_TRUE(shape);
  EXPECT_FALSE(shape->ok);
  EXPECT_THAT(shape->report,
              HasSubstr("call 0 decode logits: float32 [1,2,4], the test's is "
                        "of decode: float32 [1,4,2] (!)"));
  auto signature =
      Compare(ref, run("t_signature", "verify_2", "[1,2,4]", 2), 1.0, "");
  ASSERT_TRUE(signature);
  EXPECT_FALSE(signature->ok);
  // Rows of four values do not match rows of two that hold the same bytes.
  auto rows = Consistency(ref, run("t_rows", "decode", "[1,4,2]", 4), 1.0);
  ASSERT_TRUE(rows);
  EXPECT_FALSE(rows->ok);
  EXPECT_THAT(rows->report, HasSubstr("has no such row (!)"));
}

TEST(SignatureCheckCompareTest, AFileThatIsNotTheTensorFails) {
  const std::string ref = OneTensor("b_ref", "kv_cache_r_0", "float32", "[1,4]",
                                    1, Floats({1, 2, 3, 4}));
  // Fewer bytes than the shape says, none, and no file at all, on both sides.
  const std::string cut = OneTensor("b_cut", "kv_cache_r_0", "float32", "[1,4]",
                                    1, Floats({1, 2, 3}));
  const std::string empty =
      OneTensor("b_empty", "kv_cache_r_0", "float32", "[1,4]", 1, "");
  const std::string none =
      OneTensor("b_none", "kv_cache_r_0", "float32", "[0,4]", 1, "");
  const std::string directory =
      OneTensor("b_directory", "kv_cache_r_0", "float32", "[1,4]", 1, "");
  std::filesystem::remove(directory + "/t.raw");
  std::filesystem::create_directories(directory + "/t.raw");
  for (const std::string& broken : {cut, empty, none, directory}) {
    for (const auto& [a, b] : std::vector<std::pair<std::string, std::string>>{
             {ref, broken}, {broken, ref}, {broken, broken}}) {
      auto verdict = Compare(a, b, 1.0, "");
      ASSERT_TRUE(verdict);
      EXPECT_FALSE(verdict->ok) << broken << ": " << verdict->report;
      EXPECT_EQ(verdict->compared, 0);
      auto consistent = Consistency(a, b, 1.0);
      ASSERT_TRUE(consistent);
      EXPECT_FALSE(consistent->ok) << broken << ": " << consistent->report;
    }
  }
  auto bytes = Compare(ref, cut, 1.0, "");
  ASSERT_TRUE(bytes);
  EXPECT_THAT(bytes->report,
              HasSubstr("b_cut/t.raw holds 12 bytes, the tensor 16 (!)"));
}

TEST(SignatureCheckCompareTest, AnIndexLineWithoutItsFieldsIsMalformed) {
  const std::string dir = ::testing::TempDir() + "/x_malformed";
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/t", Floats({1, 2}));
  const std::string good =
      Line(0, "decode", "logits", "", "[1,1,2]", 0, 1, 1, false, "t");
  for (const auto& [from, to] :
       std::vector<std::pair<std::string, std::string>>{
           {"\"width\":1", "\"width\":0"},
           {"\"rows\":1", "\"rows\":0"},
           {"\"rows\":1", "\"rows\":2"},
           {"[1,1,2]", "[1,-1,2]"},
           {"\"file\":\"t\"", "\"file\":\"\""},
           {"\"kind\":\"output\"", "\"kind\":\"\""},
           {"\"dtype\":\"float32\"", "\"dtype\":\"\""},
           {"{\"call\"", "\"call\""},
           {"\"file\":\"t\"}", "\"file\":\"t"}}) {
    std::string line = good;
    line.replace(line.find(from), from.size(), to);
    WriteAll(dir + "/index.jsonl", line);
    auto compared = Compare(dir, dir, 1.0, "");
    ASSERT_FALSE(compared) << line;
    EXPECT_THAT(compared.Error().Message(), HasSubstr("Malformed index line"));
    EXPECT_FALSE(Consistency(dir, dir, 1.0)) << line;
  }
  WriteAll(dir + "/index.jsonl", good);
  auto fine = Consistency(dir, dir, 0.0);
  ASSERT_TRUE(fine);
  EXPECT_TRUE(fine->ok) << fine->report;
}

TEST(SignatureCheckCompareTest, TheRecordsAreJsonWhateverTheNames) {
  const std::string dir = ::testing::TempDir() + "/j_names";
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/t", Floats({1, 2}));
  // A quote (escaped in the index) and a tab in the tensor's name.
  WriteAll(dir + "/index.jsonl",
           Line(0, "decode", "a\\\"b\tc", "", "[1,1,2]", 0, 1, 1, false, "t"));
  const std::string json = dir + "/compare.json";
  auto verdict = Compare(dir, dir, 0.0, json);
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;
  std::ifstream in(json);
  std::string line;
  std::getline(in, line);
  EXPECT_EQ(line,
            "{\"call\":0,\"signature\":\"decode\",\"tensor\":\"a\\\"b c\","
            "\"ok\":true,\"relative\":0,\"error\":0,\"largest\":2,"
            "\"equal_bits\":true}");
}

}  // namespace
}  // namespace litert::nvidia::signature_check
