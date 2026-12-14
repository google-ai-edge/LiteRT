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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "litert/vendors/nvidia/tools/tflite_builder.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::signature_check {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

std::string ReadAll(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void WriteAll(const std::string& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary) << bytes;
}

// The lines of `text` that have `part`.
int Lines(const std::string& text, const std::string& part) {
  int count = 0;
  for (const auto line : absl::StrSplit(text, '\n')) {
    count += line.find(part) != line.npos;
  }
  return count;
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

// ---------------------------------------------------------------------------
// Runs of a toy model: a row's activations are the sum of its embedding and
// of the three before it (the state, a shift register), plus terms of its
// position and of what its mask row hides; the logits are a projection.
// `decode` has one row, `verify_2` two and the state after its first.
// ---------------------------------------------------------------------------

constexpr int kWidth = 8;
constexpr int kTaps = 3;
constexpr int kContext = 16;
constexpr int kVocab = 12;

void AddSignature(artifact::Builder& b, const std::string& key, int rows,
                  bool unknown_input) {
  const int32_t graph = b.NewSubgraph(key);
  const int32_t x = b.Input(b.F32("embeddings", {1, rows, kWidth}));
  const int32_t positions = b.Input(b.I32("input_pos", {rows}));
  const int32_t mask = b.Input(b.F32("mask", {1, 1, rows, kContext}));
  const int32_t state = b.Input(b.F32("state", {1, kTaps, kWidth}));
  std::vector<std::pair<std::string, int32_t>> inputs = {
      {"embeddings", x},
      {"input_pos", positions},
      {"mask", mask},
      {"kv_cache_c_0", state}};
  const int32_t all = b.Concat({state, x}, 1, {1, kTaps + rows, kWidth});
  std::vector<int32_t> sums;
  for (int r = 0; r < rows; ++r) {
    sums.push_back(b.Reduce(tflite::BuiltinOperator_SUM,
                            b.Slice(all, {0, r, 0}, {1, kTaps + 1, kWidth}),
                            {1}, true, {1, 1, kWidth}));
  }
  int32_t hidden = rows == 1 ? sums[0] : b.Concat(sums, 1, {1, rows, kWidth});
  const int32_t eighth = b.ScalarF32("eighth", 0.125f);
  hidden =
      b.AddF(hidden,
             b.MulF(b.Reshape(b.Cast(positions, tflite::TensorType_FLOAT32),
                              {1, rows, 1}),
                    eighth, {1, rows, 1}),
             {1, rows, kWidth});
  // -1 per hidden position of the row: the mask is 0 or far below -1.
  const int32_t hides =
      b.Reduce(tflite::BuiltinOperator_SUM,
               b.Binary(tflite::BuiltinOperator_MAXIMUM, mask,
                        b.ScalarF32("minus_one", -1.0f),
                        tflite::TensorType_FLOAT32, {1, 1, rows, kContext}),
               {3}, false, {1, 1, rows});
  hidden = b.AddF(hidden,
                  b.MulF(b.Reshape(hides, {1, rows, 1}), eighth, {1, rows, 1}),
                  {1, rows, kWidth});
  if (unknown_input) {
    const int32_t extra = b.Input(b.F32("extra", {1, rows, kWidth}));
    inputs.emplace_back("temperature", extra);
    hidden = b.AddF(hidden, extra, {1, rows, kWidth});
  }
  const int32_t logits = b.BatchMatMul(
      hidden,
      b.ConstF32("head", {1, kWidth, kVocab},
                 artifact::Random(5).Values(kWidth * kVocab, 0.5f)),
      false, {1, rows, kVocab});
  std::vector<std::pair<std::string, int32_t>> outputs = {
      {"logits", logits},
      {"mtp_hidden", hidden},
      {"kv_cache_c_0", b.Slice(all, {0, rows, 0}, {1, kTaps, kWidth})}};
  for (int t = 0; t + 1 < rows; ++t) {
    outputs.emplace_back(absl::StrCat("kv_cache_vstep", t, "_c_0"),
                         b.Slice(all, {0, t + 1, 0}, {1, kTaps, kWidth}));
  }
  for (const auto& [name, tensor] : outputs) b.Output(tensor);
  b.Signature(key, graph, inputs, outputs);
}

class SignatureCheckRunTest : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = absl::StrCat(
        ::testing::TempDir(), "/",
        ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::create_directories(root_);
  }

  void WriteModel(bool unknown_input) {
    artifact::Builder b;
    AddSignature(b, "decode", 1, unknown_input);
    AddSignature(b, "verify_2", 2, false);
    WriteAll(root_ + "/toy.tflite", b.Pack());
  }

  RunOptions Options(const std::string& trajectory, const std::string& name) {
    RunOptions options;
    options.model = root_ + "/toy.tflite";
    options.out_dir = root_ + "/" + name;
    options.trajectory = trajectory;
    options.steps = 6;
    options.start = 3;
    return options;
  }

  std::string RunTo(const std::string& trajectory, const std::string& name) {
    const RunOptions options = Options(trajectory, name);
    auto run = signature_check::Run(options);
    EXPECT_TRUE(run) << trajectory << ": " << run.Error();
    return options.out_dir;
  }

  std::string root_;
};

TEST_F(SignatureCheckRunTest, AWideCallIsItsRowsOneAtATime) {
  WriteModel(false);
  const std::string decode = RunTo("decode", "decode");
  // Six calls, each its logits, its activations and the state.
  EXPECT_EQ(Lines(ReadAll(decode + "/index.jsonl"), "\"call\""), 18);
  // With one kept row the calls after the wide one read the state after its
  // first row: they match the one-row calls only if the rollback restored it.
  for (const int kept : {1, 2}) {
    const std::string verify =
        RunTo(absl::StrCat("verify:2:", kept), absl::StrCat("kept_", kept));
    auto verdict = Consistency(decode, verify, 1e-6);
    ASSERT_TRUE(verdict);
    EXPECT_TRUE(verdict->ok) << verdict->report;
    // Three one-row calls (a row of each output and the state), and the two
    // rows of each output, the state and its copy after the first row.
    EXPECT_EQ(verdict->compared, 9 + 6) << verdict->report;
    EXPECT_THAT(verdict->report,
                HasSubstr("call 1 verify_2 kv_cache_vstep0_c_0 (kv_cache_c_0 "
                          "before position 5)"));
    EXPECT_THAT(verdict->report,
                HasSubstr("call 1 verify_2 logits row 1 (position 5)"));
    EXPECT_EQ(Lines(verdict->report, "(!)"), 0);
    // The calls after it are at the positions after the kept rows.
    EXPECT_THAT(ReadAll(verify + "/index.jsonl"),
                HasSubstr(absl::StrCat(
                    "{\"call\":2,\"signature\":\"decode\",\"tensor\":"
                    "\"logits\",\"kind\":\"output\",\"state\":\"\","
                    "\"dtype\":\"float32\",\"shape\":[1,1,12],\"pos\":",
                    4 + kept, ",")));
  }
}

TEST_F(SignatureCheckRunTest, AWrongPerRowStateOrRowIsNamed) {
  WriteModel(false);
  const std::string decode = RunTo("decode", "decode");
  const std::string verify = RunTo("verify:2:1", "verify");
  for (const char* file : {"c001.kv_cache_vstep0_c_0.raw", "c001.logits.raw"}) {
    const std::string original = ReadAll(verify + "/" + file);
    ASSERT_FALSE(original.empty()) << file;
    std::string flipped = original;
    flipped[flipped.size() - 1] ^= 0x40;  // the last value's exponent
    WriteAll(verify + "/" + file, flipped);
    auto verdict = Consistency(decode, verify, 1e-6);
    ASSERT_TRUE(verdict);
    EXPECT_FALSE(verdict->ok) << file;
    EXPECT_EQ(Lines(verdict->report, "(!)"), 1) << verdict->report;
    WriteAll(verify + "/" + file, original);
  }
  auto restored = Consistency(decode, verify, 1e-6);
  ASSERT_TRUE(restored);
  EXPECT_TRUE(restored->ok);
}

TEST_F(SignatureCheckRunTest,
       ARunComparesWithItselfExactlyAndNamesAFlippedByte) {
  WriteModel(false);
  const std::string run = RunTo("verify:2:1", "run");
  const std::string json = root_ + "/compare.json";
  auto same = Compare(run, run, 0.0, json);
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  EXPECT_EQ(same->compared, 13);
  EXPECT_EQ(Lines(same->report, "relative 0 (0 of "), 13);
  EXPECT_EQ(Lines(same->report, "equal bits"), 13);
  EXPECT_EQ(Lines(ReadAll(json), "\"ok\":true"), 13);
  const std::string copy = root_ + "/copy";
  std::filesystem::copy(run, copy);
  std::string bytes = ReadAll(copy + "/c001.mtp_hidden.raw");
  ASSERT_FALSE(bytes.empty());
  bytes[0] ^= 1;  // the lowest bit of the first value
  WriteAll(copy + "/c001.mtp_hidden.raw", bytes);
  auto differ = Compare(run, copy, 0.0, "");
  ASSERT_TRUE(differ);
  EXPECT_FALSE(differ->ok);
  EXPECT_EQ(Lines(differ->report, "(!)"), 1);
  EXPECT_THAT(differ->report,
              HasSubstr("call 1 verify_2 mtp_hidden: relative"));
  // Within a tolerance.
  auto close = Compare(run, copy, 1e-3, "");
  ASSERT_TRUE(close);
  EXPECT_TRUE(close->ok) << close->report;
}

TEST_F(SignatureCheckRunTest, ADecodeRunThatIsTooShortFailsTheCheck) {
  WriteModel(false);
  RunOptions options = Options("decode", "short");
  options.steps = 2;
  ASSERT_TRUE(signature_check::Run(options));
  const std::string verify = RunTo("verify:2:1", "verify");
  auto verdict = Consistency(options.out_dir, verify, 1e-6);
  ASSERT_TRUE(verdict);
  EXPECT_FALSE(verdict->ok);
  EXPECT_THAT(verdict->report, HasSubstr("has no such row (!)"));
  EXPECT_THAT(verdict->report, HasSubstr("has no such state (!)"));
}

TEST_F(SignatureCheckRunTest, RunsDependOnTheSeedAndTheStartOnly) {
  WriteModel(false);
  const std::string a = RunTo("decode", "a");
  const std::string b = RunTo("decode", "b");
  auto same = Compare(a, b, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  RunOptions seeded = Options("decode", "seeded");
  seeded.seed = 2;
  ASSERT_TRUE(signature_check::Run(seeded));
  auto other = Compare(a, seeded.out_dir, 1e-3, "");
  ASSERT_TRUE(other);
  EXPECT_FALSE(other->ok);
  // The masked value is not in the result: a row's mask hides whole
  // positions, whatever stands for hidden.
  RunOptions masked = Options("decode", "masked");
  masked.masked_value = -1e4f;
  ASSERT_TRUE(signature_check::Run(masked));
  auto hidden = Compare(a, masked.out_dir, 0.0, "");
  ASSERT_TRUE(hidden);
  EXPECT_TRUE(hidden->ok) << hidden->report;
}

TEST_F(SignatureCheckRunTest, AnInputWithoutARuleFailsTheCallAndIsNamed) {
  WriteModel(true);
  const RunOptions options = Options("verify:2:1", "unknown");
  auto run = signature_check::Run(options);
  EXPECT_FALSE(run);
  const std::string index = ReadAll(options.out_dir + "/index.jsonl");
  // The three decode calls fail, the wide call between them is written.
  EXPECT_EQ(Lines(index, "there is no rule to fill input temperature"), 3);
  EXPECT_EQ(Lines(index, "\"signature\":\"verify_2\",\"tensor\""), 4);
  auto verdict = Compare(options.out_dir, options.out_dir, 1.0, "");
  ASSERT_TRUE(verdict);
  EXPECT_FALSE(verdict->ok);
}

TEST_F(SignatureCheckRunTest, TrajectoriesTheModelCannotRunAreErrors) {
  WriteModel(false);
  EXPECT_FALSE(signature_check::Run(Options("verify:3:1", "no_width")));
  EXPECT_FALSE(signature_check::Run(Options("verify:2:3", "kept_too_many")));
  EXPECT_FALSE(signature_check::Run(Options("prefill", "unknown")));
  for (int field = 0; field < 3; ++field) {
    RunOptions options = Options("decode", "out_of_range");
    (field == 0   ? options.start
     : field == 1 ? options.steps
                  : options.max_dump_mb) = -1;
    auto run = signature_check::Run(options);
    ASSERT_FALSE(run) << field;
    EXPECT_THAT(run.Error().Message(), HasSubstr("The start is 0 or more"));
  }
  RunOptions none = Options("decode", "no_steps");
  none.steps = 0;
  EXPECT_FALSE(signature_check::Run(none));
  RunOptions missing = Options("decode", "missing");
  missing.model = root_ + "/none.tflite";
  EXPECT_FALSE(signature_check::Run(missing));
  EXPECT_THAT(ReadAll(missing.out_dir + "/index.jsonl"),
              HasSubstr("\"signature\":\"the model\",\"error\":"));
}

}  // namespace
}  // namespace litert::nvidia::signature_check
