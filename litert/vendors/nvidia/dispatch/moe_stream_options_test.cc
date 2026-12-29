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

#include "litert/vendors/nvidia/dispatch/moe_stream_options.h"

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/stream_packing.h"
#include "weight_loader/streaming/testing/fake_expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::DirectIoMode;
using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::ExpertRecordSource;
using ::weight_loader::streaming::IoExecutor;
using ::weight_loader::streaming::kExpertRecordsPackingV1;
using ::weight_loader::streaming::stream_testing::FakeExpertRecordSource;
using ::weight_loader::streaming::stream_testing::MakeSyntheticExpertBank;

LiteRtRuntimeContext MakeRuntimeContext() {
  LiteRtRuntimeContext ctx{};
  ctx.abi_header = {sizeof(LiteRtRuntimeContext), 1, 0, 0};
  ctx.get_opaque_options = LiteRtGetOpaqueOptions;
  ctx.find_opaque_options_data = LiteRtFindOpaqueOptionsData;
  return ctx;
}

struct ScopedLiteRtOptions {
  LiteRtOptions ptr = nullptr;
  ScopedLiteRtOptions() { EXPECT_EQ(LiteRtCreateOptions(&ptr), kLiteRtStatusOk); }
  ~ScopedLiteRtOptions() {
    if (ptr != nullptr) LiteRtDestroyOptions(ptr);
  }
};

struct ScopedWsOptions {
  LrtWeightStreamingOptions* ptr = nullptr;
  ScopedWsOptions() {
    EXPECT_EQ(LrtCreateWeightStreamingOptions(&ptr), kLiteRtStatusOk);
  }
  ~ScopedWsOptions() {
    if (ptr != nullptr) LrtDestroyWeightStreamingOptions(ptr);
  }
};

void AttachWeightStreamingOptions(LiteRtOptions options,
                                  const LrtWeightStreamingOptions* ws) {
  const char* id = nullptr;
  void* payload = nullptr;
  void (*deleter)(void*) = nullptr;
  ASSERT_EQ(
      LrtGetOpaqueWeightStreamingOptionsData(ws, &id, &payload, &deleter),
      kLiteRtStatusOk);
  LiteRtOpaqueOptions node = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(id, payload, deleter, &node),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtAddOpaqueOptions(options, node), kLiteRtStatusOk);
}

void AttachRawOpaqueNode(LiteRtOptions options, const char* id, void* payload,
                         void (*deleter)(void*)) {
  LiteRtOpaqueOptions node = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(id, payload, deleter, &node),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtAddOpaqueOptions(options, node), kLiteRtStatusOk);
}

MoeStreamEnvLookup EmptyEnv() {
  return [](const char*) -> const char* { return nullptr; };
}

MoeStreamEnvLookup MapEnv(std::unordered_map<std::string, std::string> values) {
  return [m = std::move(values)](const char* name) -> const char* {
    auto it = m.find(name);
    return it == m.end() ? nullptr : it->second.c_str();
  };
}

TEST(MoeStreamOptionsTest, OptionsFromOpaqueNodeReachTheSession) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  ScopedLiteRtOptions opts;
  ScopedWsOptions ws;
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws.ptr, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(
      LrtSetWeightStreamingOptionsHostStagingBytes(ws.ptr, int64_t{512} << 10),
      kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws.ptr, 2), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDirectIo(
                ws.ptr, kLrtWeightStreamingDirectIoOff),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(ws.ptr, 2400),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(ws.ptr, 2000),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsPrefetchInitialWindow(ws.ptr, false),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtAddWeightStreamingOptionsBank(ws.ptr, "bank_g0",
                                             "/tmp/bank_g0.bin", 4096, 65536),
            kLiteRtStatusOk);
  AttachWeightStreamingOptions(opts.ptr, ws.ptr);

  // Also attach a LiteRtWeightStreamSources table (with a real fd on POSIX to
  // verify descriptor duplication leaves the caller's fd untouched).
  std::string temp_path = ::testing::TempDir() + "/moe_stream_opts_test.bin";
  {
    std::FILE* f = std::fopen(temp_path.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    std::vector<uint8_t> zeros(8192, 0xAB);
    ASSERT_EQ(std::fwrite(zeros.data(), 1, zeros.size(), f), zeros.size());
    std::fclose(f);
  }

  int caller_fd = -1;
#ifndef _WIN32
  caller_fd = open(temp_path.c_str(), O_RDONLY);
  ASSERT_GE(caller_fd, 0);
  ASSERT_EQ(lseek(caller_fd, 123, SEEK_SET), 123);
#endif

  LiteRtWeightStreamSource src{};
  src.abi_header = {sizeof(LiteRtWeightStreamSource),
                    LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                    LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
  src.external_buffer_id = 42;
  src.model_buffer_id = -1;
  src.packing = kExpertRecordsPackingV1;
  src.group_name = "bank_g0";
  src.group_offset = 0;
  src.length = 8192;
  src.fd = caller_fd;
  src.flags = LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED;
  src.os_file_handle = nullptr;
  src.path = temp_path.c_str();
  src.file_offset = 0;

  LiteRtWeightStreamSources table{};
  table.abi_header = {sizeof(LiteRtWeightStreamSources),
                      LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                      LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
  table.num_sources = 1;
  table.source_struct_size = sizeof(LiteRtWeightStreamSource);
  table.sources = &src;

  AttachRawOpaqueNode(opts.ptr, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &table,
                      [](void*) {});

  // Parse with empty env lookup to test pure opaque-node plumbing.
  auto parsed_or = ParseMoeStreamConfigWithEnvForTest(&ctx, opts.ptr, EmptyEnv());
  ASSERT_TRUE(parsed_or.HasValue()) << parsed_or.Error().Message();
  const MoeStreamParsedConfig& cfg = *parsed_or;

  EXPECT_TRUE(cfg.has_streaming_options);
  EXPECT_TRUE(cfg.has_stream_sources);
  EXPECT_FALSE(cfg.env_override_applied);
  EXPECT_EQ(cfg.session_config.device_cache_bytes, 0);
  EXPECT_EQ(cfg.session_config.host_staging_bytes, int64_t{512} << 10);
  EXPECT_EQ(cfg.session_config.io_threads, 2);
  EXPECT_EQ(cfg.direct_io, DirectIoMode::kOff);
  EXPECT_EQ(cfg.session_config.watchdog_timeout_ms, 2400);
  EXPECT_EQ(cfg.session_config.heartbeat_period_us, 2000);
  EXPECT_FALSE(cfg.session_config.prefetch_initial_window);
  ASSERT_EQ(cfg.option_banks.size(), 1u);
  EXPECT_EQ(cfg.option_banks[0].group_name, "bank_g0");
  EXPECT_EQ(cfg.option_banks[0].path, "/tmp/bank_g0.bin");
  EXPECT_EQ(cfg.option_banks[0].offset, 4096u);
  EXPECT_EQ(cfg.option_banks[0].length, 65536u);

  auto src_it = cfg.sources.find(42);
  ASSERT_NE(src_it, cfg.sources.end());
  EXPECT_EQ(src_it->second.group_name, "bank_g0");
  EXPECT_EQ(src_it->second.length, 8192u);
  EXPECT_EQ(src_it->second.path, temp_path);
#ifndef _WIN32
  EXPECT_GE(src_it->second.fd, 0);
  EXPECT_NE(src_it->second.fd, caller_fd);
  // Caller's fd position must remain untouched.
  EXPECT_EQ(lseek(caller_fd, 0, SEEK_CUR), 123);
#endif

  // Verify the parsed config reaches a real MoeStreamSession and controls it.
  const ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(/*num_experts=*/16, /*ffw_dim=*/64,
                                    /*latent_dim=*/32, /*weight_bits=*/2,
                                    /*zero_point_offset=*/1.5f);
  const std::vector<uint8_t> bank =
      MakeSyntheticExpertBank(layout, /*seed=*/7);

  MoeStreamSessionConfig session_cfg = cfg.session_config;
  session_cfg.enable_calibration = false;
  auto session_or = MoeStreamSession::Create(
      session_cfg,
      [&](uint32_t, const ExpertRecordLayout& l, uint64_t,
          IoExecutor* exec) -> Expected<std::unique_ptr<ExpertRecordSource>> {
        return std::unique_ptr<ExpertRecordSource>(
            std::make_unique<FakeExpertRecordSource>(l, bank, exec));
      },
      CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true));
  ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
  std::shared_ptr<MoeStreamSession> session = *session_or;

  MoeStreamSession::GroupSpec spec;
  spec.external_buffer_id = 42;
  spec.bank_length = layout.bank_bytes();
  spec.window = 4;
  spec.layout = layout;
  spec.initial_ids = {0, 1, 2, 3};
  auto group_or = session->AttachGroup(spec);
  ASSERT_TRUE(group_or.HasValue()) << group_or.Error().Message();

  // device_cache_bytes == 0 disables the device ring.
  EXPECT_FALSE(group_or->has_device_ring());
  // wait_timeout_ticks = watchdog_timeout_ms * 1000 / heartbeat_period_us
  //                    = 2400 * 1000 / 2000 = 1200.
  EXPECT_EQ(group_or->host_mailbox()->wait_timeout_ticks, 1200u);
  // prefetch_initial_window == false -> no initial reads issued.
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.prefetches, 0);
  EXPECT_EQ(snap.device_bytes, 0);
  EXPECT_EQ(snap.pinned_host_bytes,
            static_cast<int64_t>(spec.window) * layout.record_stride);

  // FindGroup returns the attached group.
  auto found_or = session->FindGroup(42);
  ASSERT_TRUE(found_or.HasValue());
  EXPECT_EQ(found_or->host_mailbox(), group_or->host_mailbox());
  EXPECT_FALSE(session->FindGroup(999).HasValue());

  session->Stop();

  // Destroying `parsed_or` closes its duplicate fd without affecting caller_fd.
  parsed_or = MoeStreamParsedConfig{};
#ifndef _WIN32
  EXPECT_EQ(lseek(caller_fd, 0, SEEK_CUR), 123);
  uint8_t byte = 0;
  EXPECT_EQ(read(caller_fd, &byte, 1), 1);
  EXPECT_EQ(byte, 0xAB);
  close(caller_fd);
#endif
  std::remove(temp_path.c_str());
}

TEST(MoeStreamOptionsTest, EnvOverrideIsAppliedAndLogged) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  ScopedLiteRtOptions opts;
  ScopedWsOptions ws;
  ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(ws.ptr, 9000),
            kLiteRtStatusOk);
  AttachWeightStreamingOptions(opts.ptr, ws.ptr);

  // Production ParseMoeStreamConfig reads the real environment configured via
  // Bazel `env = {"LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS": "3456"}`.
  const char* real_env = std::getenv("LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS");
  ASSERT_NE(real_env, nullptr)
      << "LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS must be set via Bazel env";
  ASSERT_STREQ(real_env, "3456");

  testing::internal::CaptureStderr();
  auto parsed_or = ParseMoeStreamConfig(&ctx, opts.ptr);
  const std::string log = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(parsed_or.HasValue()) << parsed_or.Error().Message();
  EXPECT_TRUE(parsed_or->env_override_applied);
  EXPECT_EQ(parsed_or->session_config.watchdog_timeout_ms, 3456);
  EXPECT_NE(log.find("LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS"), std::string::npos)
      << log;
  EXPECT_NE(log.find("3456"), std::string::npos) << log;

  // Verify all 6 §6.9 environment overrides are applied and logged.
  testing::internal::CaptureStderr();
  auto all_or = ParseMoeStreamConfigWithEnvForTest(
      &ctx, opts.ptr,
      MapEnv({
          {"LITERT_NVIDIA_MOE_STREAM_DEVICE_CACHE_MB", "64"},
          {"LITERT_NVIDIA_MOE_STREAM_HOST_STAGING_MB", "128"},
          {"LITERT_NVIDIA_MOE_STREAM_IO_THREADS", "6"},
          {"LITERT_NVIDIA_MOE_STREAM_DIRECT_IO", "1"},
          {"LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS", "2222"},
          {"LITERT_NVIDIA_MOE_STREAM_HOST_RING_ONLY", "1"},
      }));
  const std::string all_log = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(all_or.HasValue()) << all_or.Error().Message();
  EXPECT_EQ(all_or->session_config.device_cache_bytes, int64_t{64} << 20);
  EXPECT_EQ(all_or->session_config.host_staging_bytes, int64_t{128} << 20);
  EXPECT_EQ(all_or->session_config.io_threads, 6);
  EXPECT_EQ(all_or->direct_io, DirectIoMode::kRequired);
  EXPECT_EQ(all_or->session_config.watchdog_timeout_ms, 2222);
  EXPECT_TRUE(all_or->session_config.host_ring_only);
  EXPECT_NE(all_log.find("LITERT_NVIDIA_MOE_STREAM_DEVICE_CACHE_MB"),
            std::string::npos);
  EXPECT_NE(all_log.find("LITERT_NVIDIA_MOE_STREAM_HOST_STAGING_MB"),
            std::string::npos);
  EXPECT_NE(all_log.find("LITERT_NVIDIA_MOE_STREAM_IO_THREADS"),
            std::string::npos);
  EXPECT_NE(all_log.find("LITERT_NVIDIA_MOE_STREAM_DIRECT_IO"),
            std::string::npos);
  EXPECT_NE(all_log.find("LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS"),
            std::string::npos);
  EXPECT_NE(all_log.find("LITERT_NVIDIA_MOE_STREAM_HOST_RING_ONLY"),
            std::string::npos);

  // Malformed env override fails parsing.
  auto bad_env = ParseMoeStreamConfigWithEnvForTest(
      &ctx, nullptr, MapEnv({{"LITERT_NVIDIA_MOE_STREAM_IO_THREADS", "0"}}));
  EXPECT_FALSE(bad_env.HasValue());
  auto bad_dio = ParseMoeStreamConfigWithEnvForTest(
      &ctx, nullptr, MapEnv({{"LITERT_NVIDIA_MOE_STREAM_DIRECT_IO", "bogus"}}));
  EXPECT_FALSE(bad_dio.HasValue());
}

TEST(MoeStreamOptionsTest, RejectsMalformedTomlAndBadSources) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  {
    ScopedLiteRtOptions opts;
    char* bad_toml = static_cast<char*>(std::malloc(32));
    std::strcpy(bad_toml, "io_threads = [broken");
    AttachRawOpaqueNode(opts.ptr, LrtGetWeightStreamingOptionsIdentifier(),
                        bad_toml, std::free);
    auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, opts.ptr, EmptyEnv());
    EXPECT_FALSE(res.HasValue());
  }
  {
    ScopedLiteRtOptions opts;
    LiteRtWeightStreamSources bad_table{};
    bad_table.abi_header = {sizeof(LiteRtWeightStreamSources), 99, 0, 0};
    AttachRawOpaqueNode(opts.ptr, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID,
                        &bad_table, [](void*) {});
    auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, opts.ptr, EmptyEnv());
    EXPECT_FALSE(res.HasValue());
  }
  {
    // Tightly heap-allocated 8-byte LiteRtAbiHeader must be rejected without
    // reading past abi_header (ASan regression for struct_size check).
    ScopedLiteRtOptions opts;
    auto* truncated_table = new LiteRtAbiHeader{
        sizeof(LiteRtAbiHeader), LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
        LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
    AttachRawOpaqueNode(
        opts.ptr, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, truncated_table,
        [](void* p) { delete static_cast<LiteRtAbiHeader*>(p); });
    auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, opts.ptr, EmptyEnv());
    EXPECT_FALSE(res.HasValue());
  }
  {
    // Entry with abi_header.struct_size == 8 must be rejected.
    ScopedLiteRtOptions opts;
    LiteRtWeightStreamSource bad_entry{};
    bad_entry.abi_header = {sizeof(LiteRtAbiHeader),
                            LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                            LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
    bad_entry.external_buffer_id = 1;
    bad_entry.packing = kExpertRecordsPackingV1;
    bad_entry.group_name = "g";
    bad_entry.length = 4096;
    bad_entry.fd = -1;
    bad_entry.path = "/tmp/fake.bin";
    LiteRtWeightStreamSources table{};
    table.abi_header = {sizeof(LiteRtWeightStreamSources),
                        LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                        LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
    table.num_sources = 1;
    table.source_struct_size = sizeof(LiteRtWeightStreamSource);
    table.sources = &bad_entry;
    AttachRawOpaqueNode(opts.ptr, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID,
                        &table, [](void*) {});
    auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, opts.ptr, EmptyEnv());
    EXPECT_FALSE(res.HasValue());
  }
  {
    ScopedLiteRtOptions opts;
    LiteRtWeightStreamSource dups[2] = {};
    for (auto& s : dups) {
      s.abi_header = {sizeof(LiteRtWeightStreamSource),
                      LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                      LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
      s.external_buffer_id = 7;
      s.model_buffer_id = -1;
      s.packing = kExpertRecordsPackingV1;
      s.group_name = "g";
      s.length = 4096;
      s.fd = -1;
      s.path = "/tmp/fake.bin";
    }
    LiteRtWeightStreamSources table{};
    table.abi_header = {sizeof(LiteRtWeightStreamSources),
                        LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                        LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
    table.num_sources = 2;
    table.source_struct_size = sizeof(LiteRtWeightStreamSource);
    table.sources = dups;
    AttachRawOpaqueNode(opts.ptr, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID,
                        &table, [](void*) {});
    auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, opts.ptr, EmptyEnv());
    EXPECT_FALSE(res.HasValue());
  }
}

TEST(MoeStreamOptionsTest, DynamicOptionsParseAndFlagIgnoredStaticFields) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  {
    ScopedLiteRtOptions opts;
    ScopedWsOptions ws;
    ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(ws.ptr, 1500),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(ws.ptr, 500),
              kLiteRtStatusOk);
    AttachWeightStreamingOptions(opts.ptr, ws.ptr);

    auto dyn = ParseMoeStreamDynamicOptions(&ctx, opts.ptr);
    ASSERT_TRUE(dyn.HasValue()) << dyn.Error().Message();
    EXPECT_TRUE(dyn->has_watchdog_timeout_ms);
    EXPECT_EQ(dyn->watchdog_timeout_ms, 1500);
    EXPECT_TRUE(dyn->has_heartbeat_period_us);
    EXPECT_EQ(dyn->heartbeat_period_us, 500);
    EXPECT_FALSE(dyn->has_ignored_static_fields);
  }
  {
    ScopedLiteRtOptions opts;
    ScopedWsOptions ws;
    ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(ws.ptr, 700),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws.ptr, 4),
              kLiteRtStatusOk);
    AttachWeightStreamingOptions(opts.ptr, ws.ptr);

    auto dyn = ParseMoeStreamDynamicOptions(&ctx, opts.ptr);
    ASSERT_TRUE(dyn.HasValue()) << dyn.Error().Message();
    EXPECT_TRUE(dyn->has_watchdog_timeout_ms);
    EXPECT_EQ(dyn->watchdog_timeout_ms, 700);
    EXPECT_FALSE(dyn->has_heartbeat_period_us);
    EXPECT_TRUE(dyn->has_ignored_static_fields);
  }
}

// LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK, by the rule of the overrides of
// this parser: "1" and "0" are values, anything else is an error.
TEST(MoeStreamOptionsTest, SkipScaleCheckEnv) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  constexpr char kName[] = "LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK";

  // Not set, or set to nothing: the scales are checked, as before.
  auto unset = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr, EmptyEnv());
  ASSERT_TRUE(unset.HasValue()) << unset.Error().Message();
  EXPECT_FALSE(unset->skip_scale_check);
  EXPECT_FALSE(unset->env_override_applied);
  auto empty =
      ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr, MapEnv({{kName, ""}}));
  ASSERT_TRUE(empty.HasValue()) << empty.Error().Message();
  EXPECT_FALSE(empty->skip_scale_check);
  EXPECT_FALSE(empty->env_override_applied);

  // "1": skipped, and logged as the other overrides are.
  testing::internal::CaptureStderr();
  auto on =
      ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr, MapEnv({{kName, "1"}}));
  const std::string log = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(on.HasValue()) << on.Error().Message();
  EXPECT_TRUE(on->skip_scale_check);
  EXPECT_TRUE(on->env_override_applied);
  EXPECT_NE(log.find(kName), std::string::npos) << log;
  // Nothing else of the configuration moves.
  EXPECT_EQ(on->direct_io, unset->direct_io);
  EXPECT_EQ(on->session_config.io_threads, unset->session_config.io_threads);
  EXPECT_EQ(on->session_config.watchdog_timeout_ms,
            unset->session_config.watchdog_timeout_ms);
  EXPECT_EQ(on->session_config.host_ring_only,
            unset->session_config.host_ring_only);
  EXPECT_EQ(on->session_config.device_cache_bytes,
            unset->session_config.device_cache_bytes);

  // "0": checked.
  auto off =
      ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr, MapEnv({{kName, "0"}}));
  ASSERT_TRUE(off.HasValue()) << off.Error().Message();
  EXPECT_FALSE(off->skip_scale_check);
  EXPECT_TRUE(off->env_override_applied);

  // Anything else is refused, with the name of the variable.
  for (const char* bad : {"yes", "true", "2", "01", "1 ", " 1", "on"}) {
    auto parsed = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr,
                                                     MapEnv({{kName, bad}}));
    ASSERT_FALSE(parsed.HasValue()) << "'" << bad << "'";
    EXPECT_EQ(parsed.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(parsed.Error().Message().find(kName), std::string::npos)
        << parsed.Error().Message();
  }

  // What the switch decides, for each packing: the pool records are never
  // checked by their source, the others unless the switch is on.
  MoeStreamBankSource windowed;
  windowed.packing = kExpertRecordsPackingV1;
  MoeStreamBankSource pool;
  pool.packing = ::weight_loader::streaming::kMoeExpertRecordsPackingV1;
  EXPECT_TRUE(MoeStreamValidatesScales(*unset, windowed));
  EXPECT_FALSE(MoeStreamValidatesScales(*unset, pool));
  EXPECT_TRUE(MoeStreamValidatesScales(*off, windowed));
  EXPECT_FALSE(MoeStreamValidatesScales(*off, pool));
  EXPECT_FALSE(MoeStreamValidatesScales(*on, windowed));
  EXPECT_FALSE(MoeStreamValidatesScales(*on, pool));
  // A configuration that nothing parsed checks.
  EXPECT_TRUE(MoeStreamValidatesScales(MoeStreamParsedConfig(), windowed));

  // Format-2 packing is also checked unless skip_scale_check is on.
  MoeStreamBankSource windowed_v2;
  windowed_v2.packing = ::weight_loader::streaming::kExpertRecordsPackingV2;
  EXPECT_TRUE(MoeStreamValidatesScales(*unset, windowed_v2));
  EXPECT_TRUE(MoeStreamValidatesScales(*off, windowed_v2));
  EXPECT_FALSE(MoeStreamValidatesScales(*on, windowed_v2));
}

TEST(WindowedMoeOpV2Test, ParsesV2AndRejectsPackingOrLengthMismatch) {
  using ::weight_loader::streaming::kExpertRecordFormatV2;
  using ::weight_loader::streaming::kExpertRecordsPackingV2;
  using ::weight_loader::streaming::kWindowedMoeOp;
  using ::weight_loader::streaming::SerializeWindowedMoe;
  using ::weight_loader::streaming::WindowedMoeParams;

  auto build_and_parse = [](const ExpertRecordLayout& layout,
                            const std::string& packing, uint64_t bank_length,
                            bool as_composite, ParsedWindowedMoeOp* out,
                            const char** reason) -> bool {
    LiteRtModelT model;
    LiteRtSubgraphT& sg = model.EmplaceSubgraph();
    auto make_t = [&](const std::string& name, LiteRtElementType dtype,
                      std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = sg.EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(dtype, std::move(dims)));
      return t;
    };
    auto& z_in = make_t("z_in", kLiteRtElementTypeFloat32,
                        {1, 1, static_cast<int32_t>(layout.latent_dim)});
    auto& trace = make_t("trace", kLiteRtElementTypeInt32, {1, 9});
    auto& weights = make_t("weights", kLiteRtElementTypeFloat32, {1, 8});
    auto& bank = make_t("bank", kLiteRtElementTypeUInt8,
                        {static_cast<int32_t>(layout.num_experts),
                         static_cast<int32_t>(layout.record_stride)});
    auto& z_out = make_t("z_out", kLiteRtElementTypeFloat32,
                         {1, 1, static_cast<int32_t>(layout.latent_dim)});

    SetWeightsFromUnownedBuffer(bank.Weights(), ::litert::BufferRef<uint8_t>());
    const int32_t model_buf_id =
        static_cast<int32_t>(bank.Weights().GetBufferId());
    WindowedMoeStreamSourceMap sources;
    WindowedMoeStreamSourceEntry entry;
    entry.external_buffer_id = 42;
    entry.model_buffer_id = model_buf_id;
    entry.length = bank_length;
    entry.packing = packing;
    sources[model_buf_id] = entry;

    WindowedMoeParams params;
    params.layout = layout;
    params.window_size = 8;
    params.rows = 1;
    const std::vector<uint8_t> attrs = SerializeWindowedMoe(params);

    auto& op = sg.EmplaceOp();
    if (as_composite) {
      op.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT comp;
      comp.name = kWindowedMoeOp;
      comp.decomposition_subgraph_index = 0;
      comp.version = 1;
      comp.composite_attributes = attrs;
      tflite::BuiltinOptions2Union tfl_opts;
      tfl_opts.Set(std::move(comp));
      ::litert::internal::SetTflOptions2(op, std::move(tfl_opts));
    } else {
      op.SetOpCode(kLiteRtOpCodeTflCustom);
      op.SetCustomCode(kWindowedMoeOp);
      op.SetCustomOptions(attrs.data(), attrs.size());
    }
    ::litert::internal::AttachInput(&z_in, op);
    ::litert::internal::AttachInput(&trace, op);
    ::litert::internal::AttachInput(&weights, op);
    ::litert::internal::AttachInput(&bank, op);
    ::litert::internal::AttachOutput(&z_out, op);

    return ParseNvidiaWindowedMoeOp(
        litert::compiler::Op(LrtGetCompilerContext(), &op), &sources, out,
        reason, /*switch_enabled=*/true);
  };

  const ExpertRecordLayout v2 = ExpertRecordLayout::CanonicalV2(
      /*num_experts=*/64, /*ffw_dim=*/96, /*latent_dim=*/64, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);
  const ExpertRecordLayout v1 = ExpertRecordLayout::Canonical(
      /*num_experts=*/64, /*ffw_dim=*/96, /*latent_dim=*/64, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);

  // Valid v2 custom and composite ops are accepted.
  for (bool composite : {false, true}) {
    ParsedWindowedMoeOp parsed;
    const char* reason = "unset";
    EXPECT_TRUE(build_and_parse(v2, kExpertRecordsPackingV2, v2.bank_bytes(),
                                composite, &parsed, &reason));
    EXPECT_EQ(reason, nullptr);
    EXPECT_EQ(parsed.params.layout.record_format, kExpertRecordFormatV2);
    EXPECT_EQ(parsed.bank_length, v2.bank_bytes());
    EXPECT_EQ(parsed.external_buffer_id, 42u);
  }

  // Packing / attribute disagreements -> bank_not_streamed.
  {
    const char* reason = nullptr;
    EXPECT_FALSE(build_and_parse(v2, kExpertRecordsPackingV1, v2.bank_bytes(),
                                 false, nullptr, &reason));
    EXPECT_STREQ(reason, "bank_not_streamed");
  }
  {
    const char* reason = nullptr;
    EXPECT_FALSE(build_and_parse(v1, kExpertRecordsPackingV2, v1.bank_bytes(),
                                 false, nullptr, &reason));
    EXPECT_STREQ(reason, "bank_not_streamed");
  }

  // Wrong v2 bank length -> dims.
  {
    const char* reason = nullptr;
    EXPECT_FALSE(build_and_parse(
        v2, kExpertRecordsPackingV2,
        uint64_t{v2.num_experts} * v2.record_stride, false, nullptr, &reason));
    EXPECT_STREQ(reason, "dims");
  }
  {
    const char* reason = nullptr;
    EXPECT_FALSE(build_and_parse(v2, kExpertRecordsPackingV2,
                                 v2.bank_bytes() - 4096, false, nullptr,
                                 &reason));
    EXPECT_STREQ(reason, "dims");
  }
}

TEST(MoeStreamOptionsTest, VictimSlotEnvVarsParseAndValidate) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  // Unset -> floor (0, 0).
  {
    auto parsed = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr, EmptyEnv());
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_EQ(parsed->session_config.host_victim_slots, 0);
    EXPECT_EQ(parsed->session_config.device_victim_slots, 0);
    EXPECT_FALSE(parsed->env_override_applied);
  }
  // Valid non-negative integers reach session_config and log.
  {
    testing::internal::CaptureStderr();
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({
            {"LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS", "8"},
            {"LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS", "4"},
        }));
    const std::string log = testing::internal::GetCapturedStderr();
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_TRUE(parsed->env_override_applied);
    EXPECT_EQ(parsed->session_config.host_victim_slots, 8);
    EXPECT_EQ(parsed->session_config.device_victim_slots, 4);
    EXPECT_NE(log.find("LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS"),
              std::string::npos);
    EXPECT_NE(log.find("LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS"),
              std::string::npos);
  }
  // Explicit zero is valid.
  {
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({
            {"LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS", "0"},
            {"LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS", "0"},
        }));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_EQ(parsed->session_config.host_victim_slots, 0);
    EXPECT_EQ(parsed->session_config.device_victim_slots, 0);
  }
  // Empty string is treated as unset (matching all other options env vars).
  {
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({
            {"LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS", ""},
            {"LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS", ""},
        }));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_EQ(parsed->session_config.host_victim_slots, 0);
    EXPECT_EQ(parsed->session_config.device_victim_slots, 0);
    EXPECT_FALSE(parsed->env_override_applied);
  }
  // Malformed values fail parsing.
  for (const char* name : {"LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS",
                           "LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS"}) {
    for (const char* bad :
         {"-1", "4 ", "abc", "1.5", "99999999999999999999"}) {
      SCOPED_TRACE(testing::Message() << name << "='" << bad << "'");
      auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr,
                                                    MapEnv({{name, bad}}));
      EXPECT_FALSE(res.HasValue());
      if (!res.HasValue()) {
        EXPECT_EQ(res.Error().Status(), kLiteRtStatusErrorInvalidArgument);
      }
    }
  }
}

TEST(MoeStreamOptionsTest, CacheDebugSwitchesParseAndValidate) {
  const LiteRtRuntimeContext ctx = MakeRuntimeContext();
  {
    auto parsed = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr, EmptyEnv());
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    // No inline fills unless asked for: the host serves every miss.
    EXPECT_EQ(parsed->inline_fill_max, 0);
    EXPECT_EQ(MoeStreamParsedConfig().inline_fill_max, 0);
    EXPECT_EQ(parsed->fill_ctas, 16);
    EXPECT_EQ(MoeStreamParsedConfig().fill_ctas, 16);
    EXPECT_FALSE(parsed->log_metrics);
    // The cache I/O ring and the chunks of a host tier: the session's
    // defaults (a ring of 0 bytes is the default ring).
    EXPECT_EQ(parsed->session_config.cache_ring_bytes, 0);
    EXPECT_EQ(parsed->session_config.cache_ring_granule_bytes, 256 << 10);
    EXPECT_EQ(parsed->session_config.cache_host_chunk_bytes, 128 << 20);
    EXPECT_EQ(parsed->session_config.cache_host_grow_duty_pct, 100);
    EXPECT_TRUE(parsed->two_pass);
    EXPECT_TRUE(parsed->borrow_activation_arena);
    EXPECT_EQ(parsed->device_reserve_bytes, 512ull << 20);
#ifdef _WIN32
    EXPECT_TRUE(parsed->pin_in_place);
#else
    EXPECT_FALSE(parsed->pin_in_place);
#endif
  }
  {
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({
            {"LITERT_NVIDIA_MOE_STREAM_INLINE_FILLS", "0"},
            {"LITERT_NVIDIA_MOE_STREAM_TWO_PASS", "0"},
            {"LITERT_NVIDIA_MOE_STREAM_BORROW", "0"},
            {"LITERT_NVIDIA_MOE_STREAM_PIN_IN_PLACE", "1"},
            {"LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "1024"},
            {"LITERT_NVIDIA_MOE_STREAM_LOG_METRICS", "1"},
            {"LITERT_NVIDIA_MOE_STREAM_RING_MB", "256"},
            {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "512"},
            {"LITERT_NVIDIA_MOE_STREAM_HOST_CHUNK_MB", "8"},
            {"LITERT_NVIDIA_MOE_STREAM_HOST_GROW_DUTY_PCT", "60"},
            {"LITERT_NVIDIA_MOE_STREAM_FILL_CTAS", "32"},
        }));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_TRUE(parsed->env_override_applied);
    EXPECT_EQ(parsed->inline_fill_max, 0);
    EXPECT_TRUE(parsed->log_metrics);
    EXPECT_EQ(parsed->session_config.cache_ring_bytes, int64_t{256} << 20);
    EXPECT_EQ(parsed->session_config.cache_ring_granule_bytes, 512 << 10);
    EXPECT_EQ(parsed->session_config.cache_host_chunk_bytes, 8 << 20);
    EXPECT_EQ(parsed->session_config.cache_host_grow_duty_pct, 60);
    EXPECT_EQ(parsed->fill_ctas, 32);
    EXPECT_FALSE(parsed->two_pass);
    EXPECT_FALSE(parsed->borrow_activation_arena);
    EXPECT_TRUE(parsed->pin_in_place);
    EXPECT_EQ(parsed->device_reserve_bytes, 1024ull << 20);
  }
  {
    // Inline fills are opt-in, up to the planner's batch limit.
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({{"LITERT_NVIDIA_MOE_STREAM_INLINE_FILLS", "1024"},
                {"LITERT_NVIDIA_MOE_STREAM_LOG_METRICS", "0"}}));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_EQ(parsed->inline_fill_max, 1024);
    EXPECT_FALSE(parsed->log_metrics);
  }
  // The bounds of the ring and chunk knobs.
  for (const auto& [name, value, bytes] :
       std::vector<std::tuple<std::string, std::string, int64_t>>{
           {"LITERT_NVIDIA_MOE_STREAM_RING_MB", "1", int64_t{1} << 20},
           {"LITERT_NVIDIA_MOE_STREAM_RING_MB", "4096", int64_t{4096} << 20},
           {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "4", 4096},
           {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "2048", 2 << 20},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_CHUNK_MB", "1", int64_t{1} << 20},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_CHUNK_MB", "4096",
            int64_t{4096} << 20},
       }) {
    SCOPED_TRACE(name + "=" + value);
    auto parsed = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr,
                                                     MapEnv({{name, value}}));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    const MoeStreamSessionConfig& s = parsed->session_config;
    const int64_t got =
        name.find("GRANULE") != std::string::npos
            ? s.cache_ring_granule_bytes
            : name.find("RING") != std::string::npos ? s.cache_ring_bytes
                                                     : s.cache_host_chunk_bytes;
    EXPECT_EQ(got, bytes);
  }
  {
    // An empty value is no value: the default stays.
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({{"LITERT_NVIDIA_MOE_STREAM_INLINE_FILLS", ""},
                {"LITERT_NVIDIA_MOE_STREAM_LOG_METRICS", ""}}));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_FALSE(parsed->env_override_applied);
    EXPECT_EQ(parsed->inline_fill_max, 0);
    EXPECT_FALSE(parsed->log_metrics);
  }
  {
    // Device reserve below 512 MiB is clamped up to 512 MiB.
    auto parsed = ParseMoeStreamConfigWithEnvForTest(
        &ctx, nullptr,
        MapEnv({{"LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "128"}}));
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    EXPECT_EQ(parsed->device_reserve_bytes, 512ull << 20);
  }
  for (const auto& [name, bad] :
       std::vector<std::pair<std::string, std::string>>{
           {"LITERT_NVIDIA_MOE_STREAM_INLINE_FILLS", "-1"},
           {"LITERT_NVIDIA_MOE_STREAM_INLINE_FILLS", "1025"},
           {"LITERT_NVIDIA_MOE_STREAM_TWO_PASS", "2"},
           {"LITERT_NVIDIA_MOE_STREAM_BORROW", "yes"},
           {"LITERT_NVIDIA_MOE_STREAM_PIN_IN_PLACE", "true"},
           {"LITERT_NVIDIA_MOE_STREAM_LOG_METRICS", "2"},
           {"LITERT_NVIDIA_MOE_STREAM_LOG_METRICS", "on"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_MB", "0"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_MB", "4097"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_MB", "64MB"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "2"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "4096"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "300"},
           {"LITERT_NVIDIA_MOE_STREAM_RING_GRANULE_KB", "-256"},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_CHUNK_MB", "0"},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_CHUNK_MB", "4097"},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_CHUNK_MB", "1.5"},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_GROW_DUTY_PCT", "0"},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_GROW_DUTY_PCT", "101"},
           {"LITERT_NVIDIA_MOE_STREAM_HOST_GROW_DUTY_PCT", "25%"},
           {"LITERT_NVIDIA_MOE_STREAM_FILL_CTAS", "0"},
           {"LITERT_NVIDIA_MOE_STREAM_FILL_CTAS", "65"},
           {"LITERT_NVIDIA_MOE_STREAM_FILL_CTAS", "-1"},
           {"LITERT_NVIDIA_MOE_STREAM_FILL_CTAS", "wide"},
           {"LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "-10"},
       }) {
    auto res = ParseMoeStreamConfigWithEnvForTest(&ctx, nullptr,
                                                  MapEnv({{name, bad}}));
    EXPECT_FALSE(res.HasValue()) << name << "=" << bad;
  }
}

}  // namespace
}  // namespace litert::nvidia
