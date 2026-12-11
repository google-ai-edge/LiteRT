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

// `CompiledMlDriftModelRunner<MlDriftWebGpuBackend>` on the WebGPU (Dawn)
// device of the machine (Vulkan on Linux, D3D12 on Windows).

#include "tensor/runners/ml_drift/ml_drift_webgpu_model_runner.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/datatypes.h"
#include "tensor/runners/litert/litert_buffer.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor {
namespace {

using Runner = CompiledMlDriftModelRunner<MlDriftWebGpuBackend>;
using TensorMLD = Tensor<MlDriftMixinTag>;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;

std::vector<uint8_t> Bytes(absl::string_view s) {
  return std::vector<uint8_t>(s.begin(), s.end());
}

// `RewriteTernariesAsWgslSelect`, or the error message.
std::string Rewrite(absl::string_view code) {
  absl::StatusOr<std::string> rewritten = RewriteTernariesAsWgslSelect(code);
  return rewritten.ok() ? *std::move(rewritten)
                        : absl::StrCat("error: ", rewritten.status().message());
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void WriteFile(const std::string& path, absl::string_view contents) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
}

// A cache file header claiming `count` entries.
std::string CacheHeader(uint32_t count) {
  std::string header = "LRTWGPC1";
  header.append(reinterpret_cast<const char*>(&count), sizeof(count));
  return header;
}

// A cache file entry header for a `size`-byte value.
std::string EntryHeader(uint64_t a, uint64_t b, uint32_t size) {
  std::string header;
  header.append(reinterpret_cast<const char*>(&a), sizeof(a));
  header.append(reinterpret_cast<const char*>(&b), sizeof(b));
  header.append(reinterpret_cast<const char*>(&size), sizeof(size));
  return header;
}

TEST(WebGpuPipelineDiskCacheTest, RoundTripsEntriesThroughTheFile) {
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/webgpu_pipeline_cache.bin");
  {
    WebGpuPipelineDiskCache cache(path);
    cache.Load();  // Missing file: empty.
    EXPECT_EQ(cache.num_entries(), 0);
    cache.StoreEntry(Bytes("key-a"), Bytes("value-a"));
    cache.StoreEntry(Bytes("key-b"), Bytes("a much longer value b"));
    cache.StoreEntry(Bytes("key-a"), Bytes("value-a2"));
    EXPECT_EQ(cache.num_entries(), 2);
    ASSERT_THAT(cache.Save(), IsOk());
  }
  WebGpuPipelineDiskCache cache(path);
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 2);
  // Size query, then load.
  EXPECT_EQ(cache.LoadEntry(Bytes("key-a"), {}), 8);
  std::vector<uint8_t> value(8);
  EXPECT_EQ(cache.LoadEntry(Bytes("key-a"), absl::MakeSpan(value)), 8);
  EXPECT_EQ(std::string(value.begin(), value.end()), "value-a2");
  // Too small a destination and missing keys load nothing.
  std::vector<uint8_t> small(3);
  EXPECT_EQ(cache.LoadEntry(Bytes("key-b"), absl::MakeSpan(small)), 0);
  EXPECT_EQ(cache.LoadEntry(Bytes("key-c"), {}), 0);
  EXPECT_EQ(cache.num_hits(), 1);
}

TEST(WebGpuPipelineDiskCacheTest, IgnoresCorruptFiles) {
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/webgpu_pipeline_cache_bad.bin");
  {
    WebGpuPipelineDiskCache cache(path);
    cache.StoreEntry(Bytes("k"), Bytes("v"));
    ASSERT_THAT(cache.Save(), IsOk());
  }
  // Truncate the file in the middle of the entry.
  {
    std::string contents;
    {
      std::ifstream in(path, std::ios::binary);
      contents.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(contents.data(), contents.size() - 3);
  }
  WebGpuPipelineDiskCache cache(path);
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 0);

  // Corrupt 12-byte header claiming a huge entry count must not OOM.
  const std::string huge_path =
      absl::StrCat(::testing::TempDir(), "/webgpu_pipeline_cache_huge.bin");
  {
    std::ofstream out(huge_path, std::ios::binary | std::ios::trunc);
    out.write("LRTWGPC1", 8);
    const uint32_t huge_count = 0xFFFFFFFFu;
    out.write(reinterpret_cast<const char*>(&huge_count), sizeof(huge_count));
  }
  WebGpuPipelineDiskCache huge_cache(huge_path);
  huge_cache.Load();
  EXPECT_EQ(huge_cache.num_entries(), 0);
}

TEST(WebGpuPipelineDiskCacheTest, IgnoresEntriesLargerThanTheFile) {
  // A 32-byte file claiming a 64 MB entry must not allocate it.
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/webgpu_pipeline_cache_short.bin");
  WriteFile(path, absl::StrCat(CacheHeader(1), EntryHeader(1, 2, 64u << 20)));
  WebGpuPipelineDiskCache cache(path);
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 0);
  // Over the 64 MB entry limit.
  WriteFile(path,
            absl::StrCat(CacheHeader(1), EntryHeader(1, 2, (64u << 20) + 1)));
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 0);
  // A well-formed entry loads.
  WriteFile(path, absl::StrCat(CacheHeader(1), EntryHeader(1, 2, 3), "abc"));
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 1);
}

TEST(WebGpuPipelineDiskCacheTest, BoundsTheTotalBytes) {
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/webgpu_pipeline_cache_total.bin");
  {
    WebGpuPipelineDiskCache cache(path, /*max_total_bytes=*/8);
    cache.StoreEntry(Bytes("a"), Bytes("12345"));
    cache.StoreEntry(Bytes("b"), Bytes("12345"));  // Over the budget.
    EXPECT_EQ(cache.num_entries(), 1);
    cache.StoreEntry(Bytes("a"), Bytes("12345678"));  // Replaces "a".
    EXPECT_EQ(cache.num_entries(), 1);
    EXPECT_EQ(cache.LoadEntry(Bytes("a"), {}), 8);
    ASSERT_THAT(cache.Save(), IsOk());
  }
  // A file over the budget of the loading cache is ignored.
  WebGpuPipelineDiskCache small_cache(path, /*max_total_bytes=*/4);
  small_cache.Load();
  EXPECT_EQ(small_cache.num_entries(), 0);
  WebGpuPipelineDiskCache cache(path);
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 1);
}

#if !defined(_WIN32)
TEST(WebGpuPipelineDiskCacheTest, WritesAPrivateFileThroughSymlinks) {
  const std::string dir =
      absl::StrCat(::testing::TempDir(), "/webgpu_pipeline_cache_dir");
  ASSERT_EQ(mkdir(dir.c_str(), 0700), 0);
  const std::string victim = absl::StrCat(dir, "/victim.txt");
  WriteFile(victim, "keep me");
  // A symlink pre-created at the cache path is replaced, not written through.
  const std::string path = absl::StrCat(dir, "/cache.bin");
  ASSERT_EQ(symlink(victim.c_str(), path.c_str()), 0);
  {
    WebGpuPipelineDiskCache cache(path);
    cache.Load();  // Doesn't load the symlink target.
    EXPECT_EQ(cache.num_entries(), 0);
    cache.StoreEntry(Bytes("k"), Bytes("v"));
    ASSERT_THAT(cache.Save(), IsOk());
  }
  EXPECT_EQ(ReadFile(victim), "keep me");
  struct stat st;
  ASSERT_EQ(lstat(path.c_str(), &st), 0);
  EXPECT_TRUE(S_ISREG(st.st_mode));
  EXPECT_EQ(st.st_mode & 0777, 0600);
  WebGpuPipelineDiskCache cache(path);
  cache.Load();
  EXPECT_EQ(cache.num_entries(), 1);

  // Files other users may write are not loaded.
  ASSERT_EQ(chmod(path.c_str(), 0666), 0);
  WebGpuPipelineDiskCache shared_cache(path);
  shared_cache.Load();
  EXPECT_EQ(shared_cache.num_entries(), 0);

  // Nor written into directories other users may write.
  ASSERT_EQ(chmod(dir.c_str(), 0777), 0);
  shared_cache.StoreEntry(Bytes("k"), Bytes("v"));
  EXPECT_THAT(shared_cache.Save(),
              StatusIs(absl::StatusCode::kPermissionDenied));
  ASSERT_EQ(chmod(dir.c_str(), 0700), 0);
}
#endif  // !defined(_WIN32)

TEST(RewriteTernariesAsWgslSelectTest, RewritesStatementsAndExpressions) {
  EXPECT_EQ(Rewrite("float x = c > 0 ? a : b;"),
            "float x = select(b, a, c > 0);");
  // Nested chains, innermost (rightmost) first.
  EXPECT_EQ(Rewrite("int e = (k == 0) ? v.x : ((k == 1) ? v.y : v.z);"),
            "int e = select(( select(v.z, v.y, (k == 1))), v.x, (k == 0));");
  // Embedded in a larger expression and in call arguments.
  EXPECT_EQ(Rewrite("int k0 = (in_c ? t : t - n) * 8;"),
            "int k0 = ( select(t - n, t, in_c)) * 8;");
  EXPECT_EQ(Rewrite("f(a, b <= 2 ? c : d, e);"),
            "f(a, select(d, c, b <= 2), e);");
  EXPECT_EQ(Rewrite("int e = t < n ? (p ? c : k) : 0;"),
            "int e = select(0, ( select(k, c, p)), t < n);");
  EXPECT_EQ(Rewrite("x += a == b ? 1 : 2;"), "x += select(2, 1, a == b);");
  EXPECT_EQ(Rewrite("return a != b ? 1 : 2;"), "return select(2, 1, a != b);");
  EXPECT_EQ(Rewrite("if (a) return c ? 1 : 2;"),
            "if (a) return select(2, 1, c);");
  // `::` is not a conditional's `:`; line and block comments are left alone.
  EXPECT_EQ(Rewrite("args.t::type v = c ? a : b;"),
            "args.t::type v = select(b, a, c);");
  EXPECT_EQ(Rewrite("// why? because: yes\nint a;"),
            "// why? because: yes\nint a;");
  EXPECT_EQ(Rewrite("/* why? because: yes */\nint a;"),
            "/* why? because: yes */\nint a;");
  EXPECT_EQ(Rewrite("float x = c /* ? : */ > 0 ? a /* : */ : b;"),
            "float x = select(b, a /* : */, c /* ? : */ > 0);");
  // Guarded buffer / array reads lower to `if` / `else` instead of `select()`.
  EXPECT_EQ(Rewrite("float4 kv = (k_idx < args.cache_len) ? "
                    "args.k_cache.Read(k_idx, h_kv, tid) : "
                    "args.k.Read(k_idx - args.cache_len, h_kv, tid);"),
            "float4 kv; if ((k_idx < args.cache_len)) { kv = "
            "args.k_cache.Read(k_idx, h_kv, tid); } else { kv = "
            "args.k.Read(k_idx - args.cache_len, h_kv, tid); }");
  EXPECT_EQ(
      Rewrite("k0 = (k_idx < args.cache_len) ? args.k_cache.Read(k_idx) : "
              "args.k.Read(k_idx - args.cache_len);"),
      "if ((k_idx < args.cache_len)) { k0 = args.k_cache.Read(k_idx); } else "
      "{ k0 = args.k.Read(k_idx - args.cache_len); }");
  EXPECT_EQ(Rewrite("int i0 = (k0 < args.top_k) ? chosen_idx[k0] : 0;"),
            "int i0; if ((k0 < args.top_k)) { i0 = chosen_idx[k0]; } else { "
            "i0 = 0; }");
}

TEST(RewriteTernariesAsWgslSelectTest, LowersTemplatedAndOtherReadAccessors) {
  // `.Read<T>(` (e.g. ML Drift's resampler / pooling / conv kernels).
  EXPECT_EQ(Rewrite("float4 s = (in_x && in_y) ? "
                    "args.src_tensor.Read<float>(x, y, s) : "
                    "ucl::Init<float4>(0.0f);"),
            "float4 s; if ((in_x && in_y)) { s = "
            "args.src_tensor.Read<float>(x, y, s); } else { s = "
            "ucl::Init<float4>(0.0f); }");
  EXPECT_EQ(Rewrite("r += !outside ? args.src_tensor.Read<float>(c) : z;"),
            "if (!outside) { r += args.src_tensor.Read<float>(c); } else { "
            "r += z; }");
  EXPECT_EQ(Rewrite("float4 s = ok ? args.t.ReadNearest(c) : z;"),
            "float4 s; if (ok) { s = args.t.ReadNearest(c); } else { s = z; }");
  // `Reader` members and `.Read` in comments are not reads.
  EXPECT_EQ(Rewrite("int a = c ? args.Reader : 0;"),
            "int a = select(0, args.Reader, c);");
  EXPECT_EQ(Rewrite("int a = c ? 1 /* .Read( */ : 0;"),
            "int a = select(0, 1 /* .Read( */, c);");
}

TEST(RewriteTernariesAsWgslSelectTest, RejectsGuardedReadsOutsideStatements) {
  // `select()` would read out of bounds: these must not be rewritten.
  EXPECT_THAT(RewriteTernariesAsWgslSelect(
                  "f(c ? args.src_tensor.Read<float>(x) : z);"),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(RewriteTernariesAsWgslSelect("return c ? a.Read(i) : 0;"),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(RewriteTernariesAsWgslSelect(
                  "int e = c1 ? a.Read(i) : (c2 ? b.Read(j) : 0);"),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(RewriteTernariesAsWgslSelect("int e = (c ? v[i] : 0) * 2;"),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RenameWgslReservedLocalsTest, RenamesDeclaredReservedWords) {
  EXPECT_EQ(RenameWgslReservedLocals(
                "bool active = x < 1;\nif (!active) return;\nargs.active = 1;"),
            "bool lrt_active = x < 1;\nif (!lrt_active) return;\n"
            "args.active = 1;");
  // Undeclared (e.g. member or builtin) names are kept.
  EXPECT_EQ(RenameWgslReservedLocals("int y = args.target;"),
            "int y = args.target;");
}

TEST(MlDriftWebGpuBackendTest, AddsOnTheGpu) {
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 2, 5}});
  TensorMLD y = Add(x, x);
  y.SetName("y");
  Runner runner({x}, {y}, ml_drift::CalculationsPrecision::kF32);
  ASSERT_THAT(runner.BuildModel(), IsOk());
  const std::vector<float> input = {1, 2, 3, 4, 5, -1, -2, -3, -4, -5};
  TensorMLD fed(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2, 5}, .buffer = input});
  ASSERT_THAT(runner.SetInput("x", fed), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual,
                                  runner.GetFloatOutput("y"));
  EXPECT_THAT(actual, ElementsAre(2, 4, 6, 8, 10, -2, -4, -6, -8, -10));
}

class MlDriftWebGpuFullyConnectedTest
    : public ::testing::TestWithParam<ml_drift::CalculationsPrecision> {};

TEST_P(MlDriftWebGpuFullyConnectedTest, ConstantFp32Weights) {
  constexpr int kBatch = 3;
  constexpr int kIn = 37;
  constexpr int kOut = 18;
  std::vector<float> weights(kOut * kIn);
  for (int i = 0; i < weights.size(); ++i) {
    weights[i] = 0.01f * (i % 13) - 0.05f;
  }
  std::vector<float> input(kBatch * kIn);
  for (int i = 0; i < input.size(); ++i) input[i] = 0.1f * (i % 5) - 0.2f;

  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, kBatch, kIn}});
  TensorMLD w({.name = "w",
               .type = Type::kFP32,
               .shape = {kOut, kIn},
               .buffer = weights});
  TensorMLD y = FullyConnected(x, w);
  y.SetName("y");

  Runner runner({x}, {y}, GetParam());
  ASSERT_THAT(runner.BuildModel(), IsOk());
  TensorMLD fed({.name = "x",
                 .type = Type::kFP32,
                 .shape = {1, kBatch, kIn},
                 .buffer = input});
  ASSERT_THAT(runner.SetInput("x", fed), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual,
                                  runner.GetFloatOutput("y"));

  std::vector<float> expected(kBatch * kOut, 0.0f);
  for (int b = 0; b < kBatch; ++b) {
    for (int o = 0; o < kOut; ++o) {
      for (int i = 0; i < kIn; ++i) {
        expected[b * kOut + o] += input[b * kIn + i] * weights[o * kIn + i];
      }
    }
  }
  const float tol =
      GetParam() == ml_drift::CalculationsPrecision::kF32 ? 1e-5f : 2e-2f;
  EXPECT_THAT(actual, Pointwise(FloatNear(tol), expected));
}

TEST_P(MlDriftWebGpuFullyConnectedTest, ConstantInt8Weights) {
  constexpr int kBatch = 2;
  constexpr int kIn = 64;
  constexpr int kOut = 20;
  std::vector<int8_t> qweights(kOut * kIn);
  for (int i = 0; i < qweights.size(); ++i) {
    qweights[i] = static_cast<int8_t>((i % 11) - 5);
  }
  std::vector<float> scales(kOut);
  for (int o = 0; o < kOut; ++o) scales[o] = 0.01f * static_cast<float>(o + 1);
  std::vector<float> input(kBatch * kIn);
  for (int i = 0; i < input.size(); ++i) {
    input[i] = 0.1f * static_cast<float>((i % 7) - 3);
  }

  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, kBatch, kIn}});
  TensorMLD w({.name = "w",
               .type = Type::kI8,
               .shape = {kOut, kIn},
               .buffer = qweights,
               .quantization = std::make_shared<PerChannelAffineQuantization>(
                   scales, std::vector<int64_t>(kOut, 0),
                   /*quantized_dimension=*/0)});
  TensorMLD y = FullyConnected(x, w);
  y.SetName("y");

  Runner runner({x}, {y}, GetParam());
  ASSERT_THAT(runner.BuildModel(), IsOk());
  TensorMLD fed({.name = "x",
                 .type = Type::kFP32,
                 .shape = {1, kBatch, kIn},
                 .buffer = input});
  ASSERT_THAT(runner.SetInput("x", fed), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual,
                                  runner.GetFloatOutput("y"));

  std::vector<float> expected(kBatch * kOut, 0.0f);
  for (int b = 0; b < kBatch; ++b) {
    for (int o = 0; o < kOut; ++o) {
      for (int i = 0; i < kIn; ++i) {
        expected[b * kOut + o] +=
            input[b * kIn + i] *
            (static_cast<float>(qweights[o * kIn + i]) * scales[o]);
      }
    }
  }
  const float tol =
      GetParam() == ml_drift::CalculationsPrecision::kF32 ? 1e-4f : 2e-2f;
  EXPECT_THAT(actual, Pointwise(FloatNear(tol), expected));
}

INSTANTIATE_TEST_SUITE_P(
    Precisions, MlDriftWebGpuFullyConnectedTest,
    ::testing::Values(ml_drift::CalculationsPrecision::kF32,
                      ml_drift::CalculationsPrecision::kF16),
    [](const ::testing::TestParamInfo<ml_drift::CalculationsPrecision>& info) {
      return info.param == ml_drift::CalculationsPrecision::kF32 ? "F32"
                                                                 : "F16";
    });

// Shared weights are uploaded through `ConstTensorUploadBatch` and reused by a
// second runner compiled against the same environment.
TEST(MlDriftWebGpuBackendTest, SharesWeightsAcrossRunners) {
  constexpr int kIn = 16;
  constexpr int kOut = 8;
  std::vector<float> weights(kOut * kIn);
  for (int i = 0; i < weights.size(); ++i) weights[i] = 0.02f * (i % 9) - 0.08f;
  const std::vector<float> input(kIn, 0.5f);

  MlDriftWebGpuEnvironment env;
  ASSERT_THAT(env.Init(), IsOk());
  Runner::SharedWeightsCache shared;
  std::vector<std::vector<float>> outputs;
  for (int pass = 0; pass < 2; ++pass) {
    TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 1, kIn}});
    TensorMLD w({.name = "w",
                 .type = Type::kFP32,
                 .shape = {kOut, kIn},
                 .buffer = weights});
    TensorMLD y = FullyConnected(x, w);
    y.SetName("y");
    Runner runner({x}, {y}, ml_drift::CalculationsPrecision::kF32, &env,
                  &shared);
    ASSERT_THAT(runner.BuildModel(), IsOk());
    TensorMLD fed({.name = "x",
                   .type = Type::kFP32,
                   .shape = {1, 1, kIn},
                   .buffer = input});
    ASSERT_THAT(runner.SetInput("x", fed), IsOk());
    ASSERT_THAT(runner.Run(), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual,
                                    runner.GetFloatOutput("y"));
    outputs.push_back(std::move(actual));
  }
  EXPECT_EQ(shared.cache_misses, 1);
  EXPECT_EQ(shared.cache_hits, 1);
  std::vector<float> expected(kOut, 0.0f);
  for (int o = 0; o < kOut; ++o) {
    for (int i = 0; i < kIn; ++i)
      expected[o] += input[i] * weights[o * kIn + i];
  }
  EXPECT_THAT(outputs[0], Pointwise(FloatNear(1e-5f), expected));
  EXPECT_THAT(outputs[1], Pointwise(FloatNear(1e-5f), expected));
}

TEST(MlDriftWebGpuBackendTest, RejectsNonWebGpuLitertBuffers) {
  auto env = litert::Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<LitertBuffer> host_buffer,
      LitertBuffer::CreateManagedHost(*env, {4}, litert::ElementType::Float32,
                                      4 * sizeof(float)));
  EXPECT_THAT(GetLitertWebGpuBuffer(*host_buffer, /*min_size=*/16),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// A second environment with the same pipeline cache file loads the pipelines
// that the first one compiled.
TEST(MlDriftWebGpuBackendTest, PersistsCompiledPipelines) {
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/webgpu_runner_pipelines.bin");
  for (int run = 0; run < 2; ++run) {
    MlDriftWebGpuEnvironment env;
    env.SetOptions({.pipeline_cache_path = path});
    ASSERT_THAT(env.Init(), IsOk());
    TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 1, 8}});
    TensorMLD y = Add(x, x);
    y.SetName("y");
    Runner runner({x}, {y}, ml_drift::CalculationsPrecision::kF32, &env);
    ASSERT_THAT(runner.BuildModel(), IsOk());
    ASSERT_NE(env.pipeline_cache(), nullptr);
    if (run == 0) {
      env.SavePipelineCache();
    } else if (env.pipeline_cache()->num_entries() > 0) {
      // Dawn backends without blob caching store nothing.
      EXPECT_GT(env.pipeline_cache()->num_hits(), 0);
    }
  }
}

TEST(MlDriftWebGpuBackendTest, InitializesWithExplicitBackendType) {
#ifdef __APPLE__
  constexpr wgpu::BackendType kBackend = wgpu::BackendType::Metal;
#elif defined(_WIN32)
  constexpr wgpu::BackendType kBackend = wgpu::BackendType::D3D12;
#else
  constexpr wgpu::BackendType kBackend = wgpu::BackendType::Vulkan;
#endif
  MlDriftWebGpuEnvironment env(kBackend);
  EXPECT_THAT(env.Init(), IsOk());
}

}  // namespace
}  // namespace litert::tensor
