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

#include "litert/cc/options/litert_weight_streaming_options.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/cc/options/litert_concrete_options_base.h"
#include "litert/test/matchers.h"

namespace litert {
namespace {

using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::testing::StrEq;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

// The serialized payload of `options`, as `litert::Options` attaches it.
std::string Serialize(const ConcreteOptionsBase& options) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  EXPECT_EQ(
      options.GetOpaqueOptionsData(&identifier, &payload, &payload_deleter),
      kLiteRtStatusOk);
  if (payload == nullptr) {
    return "<no payload>";
  }
  EXPECT_THAT(identifier, StrEq("weight_streaming_options_string"));
  std::string result(static_cast<const char*>(payload));
  payload_deleter(payload);
  return result;
}

TEST(WeightStreamingOptionsTest, IsAConcreteOptionsType) {
  static_assert(std::is_base_of_v<ConcreteOptionsBase, WeightStreamingOptions>);
  static_assert(std::is_move_constructible_v<WeightStreamingOptions>);
  EXPECT_THAT(WeightStreamingOptions::Discriminator(),
              StrEq("weight_streaming_options_string"));
  EXPECT_THAT(WeightStreamingOptions::Discriminator(),
              StrEq(LrtGetWeightStreamingOptionsIdentifier()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, WeightStreamingOptions::Create());
  EXPECT_NE(options.Get(), nullptr);
  const WeightStreamingOptions& const_options = options;
  EXPECT_EQ(const_options.Get(), options.Get());
  // The enum values are those of the C API.
  EXPECT_EQ(static_cast<int>(WeightStreamingOptions::DirectIo::kAuto),
            kLrtWeightStreamingDirectIoAuto);
  EXPECT_EQ(static_cast<int>(WeightStreamingOptions::DirectIo::kRequired),
            kLrtWeightStreamingDirectIoRequired);
  EXPECT_EQ(static_cast<int>(WeightStreamingOptions::DirectIo::kOff),
            kLrtWeightStreamingDirectIoOff);
}

TEST(WeightStreamingOptionsTest, RoundTripsEveryFieldThroughToml) {
  constexpr int64_t kDeviceCacheBytes = int64_t{3} << 32;
  constexpr int64_t kHostStagingBytes = int64_t{5} << 40;
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, WeightStreamingOptions::Create());
  EXPECT_THAT(options.SetDeviceCacheBytes(kDeviceCacheBytes), IsOk());
  EXPECT_THAT(options.SetHostStagingBytes(kHostStagingBytes), IsOk());
  EXPECT_THAT(options.SetIoThreads(12), IsOk());
  EXPECT_THAT(options.SetDirectIo(WeightStreamingOptions::DirectIo::kOff),
              IsOk());
  EXPECT_THAT(options.SetWatchdogTimeoutMs(750), IsOk());
  EXPECT_THAT(options.SetHeartbeatPeriodUs(250), IsOk());
  EXPECT_THAT(options.SetPrefetchInitialWindow(false), IsOk());
  EXPECT_THAT(options.AddBank("bank", "/data/model.bank", 8192, 1 << 20),
              IsOk());

  // The setters are read back by the getters.
  LITERT_ASSERT_OK_AND_ASSIGN(int64_t device, options.GetDeviceCacheBytes());
  EXPECT_EQ(device, kDeviceCacheBytes);
  LITERT_ASSERT_OK_AND_ASSIGN(int64_t host, options.GetHostStagingBytes());
  EXPECT_EQ(host, kHostStagingBytes);
  LITERT_ASSERT_OK_AND_ASSIGN(int32_t threads, options.GetIoThreads());
  EXPECT_EQ(threads, 12);

  // The payload, parsed as a consumer parses it, has every field.
  const std::string payload = Serialize(options);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto parsed, WeightStreamingOptions::CreateFromToml(payload.c_str()));
  LITERT_ASSERT_OK_AND_ASSIGN(device, parsed.GetDeviceCacheBytes());
  EXPECT_EQ(device, kDeviceCacheBytes);
  LITERT_ASSERT_OK_AND_ASSIGN(host, parsed.GetHostStagingBytes());
  EXPECT_EQ(host, kHostStagingBytes);
  LITERT_ASSERT_OK_AND_ASSIGN(threads, parsed.GetIoThreads());
  EXPECT_EQ(threads, 12);
  LITERT_ASSERT_OK_AND_ASSIGN(auto direct_io, parsed.GetDirectIo());
  EXPECT_EQ(direct_io, WeightStreamingOptions::DirectIo::kOff);
  LITERT_ASSERT_OK_AND_ASSIGN(int32_t watchdog, parsed.GetWatchdogTimeoutMs());
  EXPECT_EQ(watchdog, 750);
  LITERT_ASSERT_OK_AND_ASSIGN(int32_t heartbeat, parsed.GetHeartbeatPeriodUs());
  EXPECT_EQ(heartbeat, 250);
  LITERT_ASSERT_OK_AND_ASSIGN(bool prefetch, parsed.GetPrefetchInitialWindow());
  EXPECT_FALSE(prefetch);
  LITERT_ASSERT_OK_AND_ASSIGN(auto banks, parsed.GetBanks());
  ASSERT_THAT(banks, SizeIs(1));
  EXPECT_EQ(banks[0].group_name, "bank");
  EXPECT_EQ(banks[0].path, "/data/model.bank");
  EXPECT_EQ(banks[0].offset, 8192);
  EXPECT_EQ(banks[0].length, 1 << 20);
  EXPECT_EQ(Serialize(parsed), payload);

  // The C API parses the same payload to the same values.
  LrtWeightStreamingOptions* c_options = nullptr;
  LITERT_ASSERT_OK(
      LrtCreateWeightStreamingOptionsFromToml(payload.c_str(), &c_options));
  int32_t c_threads = 0;
  LITERT_EXPECT_OK(
      LrtGetWeightStreamingOptionsIoThreads(c_options, &c_threads));
  EXPECT_EQ(c_threads, 12);
  LrtDestroyWeightStreamingOptions(c_options);

  // The other direct I/O modes and `true`.
  for (const auto mode : {WeightStreamingOptions::DirectIo::kAuto,
                          WeightStreamingOptions::DirectIo::kRequired}) {
    EXPECT_THAT(options.SetDirectIo(mode), IsOk());
    EXPECT_THAT(options.SetPrefetchInitialWindow(true), IsOk());
    const std::string other_payload = Serialize(options);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto other,
        WeightStreamingOptions::CreateFromToml(other_payload.c_str()));
    LITERT_ASSERT_OK_AND_ASSIGN(auto other_mode, other.GetDirectIo());
    EXPECT_EQ(other_mode, mode);
    LITERT_ASSERT_OK_AND_ASSIGN(bool other_prefetch,
                                other.GetPrefetchInitialWindow());
    EXPECT_TRUE(other_prefetch);
  }
}

TEST(WeightStreamingOptionsTest, UnsetFieldsReportNotFound) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, WeightStreamingOptions::Create());
  EXPECT_THAT(options.GetDeviceCacheBytes(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(options.GetHostStagingBytes(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(options.GetIoThreads(), IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(options.GetDirectIo(), IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(options.GetWatchdogTimeoutMs(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(options.GetHeartbeatPeriodUs(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(options.GetPrefetchInitialWindow(),
              IsError(kLiteRtStatusErrorNotFound));
  LITERT_ASSERT_OK_AND_ASSIGN(auto banks, options.GetBanks());
  EXPECT_THAT(banks, IsEmpty());
  // Nothing set: nothing serialized.
  EXPECT_THAT(Serialize(options), IsEmpty());

  // Null and empty payloads are options with nothing set.
  for (const char* payload : {static_cast<const char*>(nullptr), ""}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto parsed, WeightStreamingOptions::CreateFromToml(payload));
    EXPECT_THAT(parsed.GetIoThreads(), IsError(kLiteRtStatusErrorNotFound));
    EXPECT_THAT(parsed.GetPrefetchInitialWindow(),
                IsError(kLiteRtStatusErrorNotFound));
  }

  // One field set: the others stay unset, also after a round trip.
  EXPECT_THAT(options.SetWatchdogTimeoutMs(100), IsOk());
  const std::string payload = Serialize(options);
  EXPECT_EQ(payload, "watchdog_timeout_ms = 100\n");
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto parsed, WeightStreamingOptions::CreateFromToml(payload.c_str()));
  LITERT_ASSERT_OK_AND_ASSIGN(int32_t watchdog, parsed.GetWatchdogTimeoutMs());
  EXPECT_EQ(watchdog, 100);
  EXPECT_THAT(parsed.GetDeviceCacheBytes(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(parsed.GetHostStagingBytes(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(parsed.GetIoThreads(), IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(parsed.GetDirectIo(), IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(parsed.GetHeartbeatPeriodUs(),
              IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(parsed.GetPrefetchInitialWindow(),
              IsError(kLiteRtStatusErrorNotFound));
}

TEST(WeightStreamingOptionsTest, BanksRoundTrip) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, WeightStreamingOptions::Create());
  // Offset and length default to the whole file.
  EXPECT_THAT(options.AddBank("whole_file", "/data/a.bank"), IsOk());
  EXPECT_THAT(options.AddBank("section, of a container",
                              "C:\\models\\it's a model.litertlm",
                              uint64_t{1} << 40, uint64_t{1} << 33),
              IsOk());
  EXPECT_THAT(options.AddBank("third", "relative/c.bank", 4096), IsOk());

  const std::string payload = Serialize(options);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto parsed, WeightStreamingOptions::CreateFromToml(payload.c_str()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto banks, parsed.GetBanks());
  ASSERT_THAT(banks, SizeIs(3));
  EXPECT_EQ(banks[0].group_name, "whole_file");
  EXPECT_EQ(banks[0].path, "/data/a.bank");
  EXPECT_EQ(banks[0].offset, 0);
  EXPECT_EQ(banks[0].length, 0);
  EXPECT_EQ(banks[1].group_name, "section, of a container");
  EXPECT_EQ(banks[1].path, "C:\\models\\it's a model.litertlm");
  EXPECT_EQ(banks[1].offset, uint64_t{1} << 40);
  EXPECT_EQ(banks[1].length, uint64_t{1} << 33);
  EXPECT_EQ(banks[2].group_name, "third");
  EXPECT_EQ(banks[2].path, "relative/c.bank");
  EXPECT_EQ(banks[2].offset, 4096);
  EXPECT_EQ(banks[2].length, 0);

  // A group that is added again is replaced in place.
  EXPECT_THAT(options.AddBank("whole_file", "/data/replaced.bank", 16, 32),
              IsOk());
  LITERT_ASSERT_OK_AND_ASSIGN(auto replaced, options.GetBanks());
  ASSERT_THAT(replaced, SizeIs(3));
  EXPECT_EQ(replaced[0].group_name, "whole_file");
  EXPECT_EQ(replaced[0].path, "/data/replaced.bank");
  EXPECT_EQ(replaced[0].offset, 16);
  EXPECT_EQ(replaced[0].length, 32);
  EXPECT_EQ(replaced[1].group_name, "section, of a container");
}

TEST(WeightStreamingOptionsTest, RejectsOutOfRangeValues) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, WeightStreamingOptions::Create());
  EXPECT_THAT(options.SetDeviceCacheBytes(-1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.SetHostStagingBytes(-1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.SetIoThreads(0),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.SetIoThreads(65),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      options.SetDirectIo(static_cast<WeightStreamingOptions::DirectIo>(3)),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.SetWatchdogTimeoutMs(0),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.SetHeartbeatPeriodUs(-10),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.AddBank("", "/p"),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.AddBank("g", ""),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.AddBank("g", "/a \"quoted\" path"),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      options.AddBank("g", "/p", std::numeric_limits<uint64_t>::max(), 2),
      IsError(kLiteRtStatusErrorInvalidArgument));
  // Nothing was set.
  EXPECT_THAT(options.GetIoThreads(), IsError(kLiteRtStatusErrorNotFound));
  EXPECT_THAT(Serialize(options), IsEmpty());

  // The limits are accepted.
  EXPECT_THAT(options.SetDeviceCacheBytes(0), IsOk());
  EXPECT_THAT(options.SetIoThreads(1), IsOk());
  EXPECT_THAT(options.SetIoThreads(64), IsOk());
  EXPECT_THAT(options.SetWatchdogTimeoutMs(1), IsOk());
  EXPECT_THAT(options.SetHeartbeatPeriodUs(1), IsOk());

  // A payload with a value out of range is an error for a consumer.
  for (const char* payload :
       {"io_threads = 0\n", "io_threads = 65\n", "direct_io = 3\n",
        "device_cache_bytes = \"-1\"\n", "watchdog_timeout_ms = 0\n",
        "heartbeat_period_us = -1\n", "prefetch_initial_window = yes\n",
        "bank_group_names = [\"a\"]\n"}) {
    EXPECT_THAT(WeightStreamingOptions::CreateFromToml(payload),
                IsError(kLiteRtStatusErrorInvalidArgument))
        << payload;
  }
}

// The opaque node of these options has no hash of its own: the wrapper gives
// `litert::Options` an identifier, a payload and a deleter, and no hash
// function.
TEST(WeightStreamingOptionsTest, OpaqueNodeHasNoHash) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, WeightStreamingOptions::Create());
  EXPECT_THAT(options.SetIoThreads(6), IsOk());
  EXPECT_THAT(options.SetDirectIo(WeightStreamingOptions::DirectIo::kRequired),
              IsOk());

  // What litert::Options does with a ConcreteOptionsBase.
  const ConcreteOptionsBase& base = options;
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(base.GetOpaqueOptionsData(&identifier, &payload, &payload_deleter),
            kLiteRtStatusOk);
  const std::string payload_text(static_cast<const char*>(payload));
  LITERT_ASSERT_OK_AND_ASSIGN(
      OpaqueOptions node,
      OpaqueOptions::Create(identifier, payload, payload_deleter));
  LITERT_ASSERT_OK_AND_ASSIGN(auto node_identifier, node.GetIdentifier());
  EXPECT_EQ(node_identifier, WeightStreamingOptions::Discriminator());

  // The node hashes as a plain node of another kind with the same bytes does:
  // no hash function was installed for it.
  char* copy = new char[payload_text.size() + 1];
  std::memcpy(copy, payload_text.c_str(), payload_text.size() + 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      OpaqueOptions plain,
      OpaqueOptions::Create("some_plain_node", copy, [](void* data) {
        delete[] static_cast<char*>(data);
      }));
  LITERT_ASSERT_OK_AND_ASSIGN(const uint64_t node_hash, node.Hash());
  LITERT_ASSERT_OK_AND_ASSIGN(const uint64_t plain_hash, plain.Hash());
  EXPECT_EQ(node_hash, plain_hash);

  // A consumer finds the payload by the identifier and parses it.
  LITERT_ASSERT_OK_AND_ASSIGN(
      const char* found, FindOpaqueData<const char>(
                             node, WeightStreamingOptions::Discriminator()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto parsed,
                              WeightStreamingOptions::CreateFromToml(found));
  LITERT_ASSERT_OK_AND_ASSIGN(int32_t threads, parsed.GetIoThreads());
  EXPECT_EQ(threads, 6);
  LITERT_ASSERT_OK_AND_ASSIGN(auto direct_io, parsed.GetDirectIo());
  EXPECT_EQ(direct_io, WeightStreamingOptions::DirectIo::kRequired);
}

}  // namespace
}  // namespace litert
