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

#include "litert/c/options/litert_weight_streaming_options.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/test/matchers.h"

namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StrEq;

struct OptionsDeleter {
  void operator()(LrtWeightStreamingOptions* options) const {
    LrtDestroyWeightStreamingOptions(options);
  }
};
using OptionsPtr = std::unique_ptr<LrtWeightStreamingOptions, OptionsDeleter>;

OptionsPtr CreateOptions() {
  LrtWeightStreamingOptions* options = nullptr;
  EXPECT_EQ(LrtCreateWeightStreamingOptions(&options), kLiteRtStatusOk);
  return OptionsPtr(options);
}

// The serialized payload of `options`.
std::string Serialize(const LrtWeightStreamingOptions* options) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(options, &identifier,
                                                   &payload, &payload_deleter),
            kLiteRtStatusOk);
  if (payload == nullptr) {
    return "<no payload>";
  }
  EXPECT_STREQ(identifier, "weight_streaming_options_string");
  std::string result(static_cast<const char*>(payload));
  payload_deleter(payload);
  return result;
}

// Options parsed from `payload`, or null with `*status` set.
OptionsPtr Parse(const std::string& payload, LiteRtStatus* status = nullptr) {
  LrtWeightStreamingOptions* options = nullptr;
  const LiteRtStatus result =
      LrtCreateWeightStreamingOptionsFromToml(payload.c_str(), &options);
  if (status != nullptr) {
    *status = result;
  } else {
    EXPECT_EQ(result, kLiteRtStatusOk) << payload;
  }
  return OptionsPtr(options);
}

struct Bank {
  std::string group_name;
  std::string path;
  uint64_t offset;
  uint64_t length;

  bool operator==(const Bank& other) const {
    return group_name == other.group_name && path == other.path &&
           offset == other.offset && length == other.length;
  }
};

std::vector<Bank> GetBanks(const LrtWeightStreamingOptions* options) {
  int num_banks = -1;
  EXPECT_EQ(LrtGetNumWeightStreamingOptionsBanks(options, &num_banks),
            kLiteRtStatusOk);
  std::vector<Bank> banks;
  for (int i = 0; i < num_banks; ++i) {
    const char* group_name = nullptr;
    const char* path = nullptr;
    uint64_t offset = 0;
    uint64_t length = 0;
    EXPECT_EQ(LrtGetWeightStreamingOptionsBank(options, i, &group_name, &path,
                                               &offset, &length),
              kLiteRtStatusOk);
    banks.push_back({group_name, path, offset, length});
  }
  return banks;
}

// Expects every scalar field of `options` to be unset.
void ExpectAllUnset(const LrtWeightStreamingOptions* options) {
  int64_t bytes = 0;
  int32_t value = 0;
  LrtWeightStreamingDirectIo direct_io = kLrtWeightStreamingDirectIoAuto;
  bool flag = false;
  EXPECT_EQ(LrtGetWeightStreamingOptionsDeviceCacheBytes(options, &bytes),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHostStagingBytes(options, &bytes),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsIoThreads(options, &value),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsDirectIo(options, &direct_io),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsWatchdogTimeoutMs(options, &value),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHeartbeatPeriodUs(options, &value),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsPrefetchInitialWindow(options, &flag),
            kLiteRtStatusErrorNotFound);
}

TEST(LrtWeightStreamingOptionsTest, IdentifierIsStable) {
  EXPECT_THAT(LrtGetWeightStreamingOptionsIdentifier(),
              StrEq("weight_streaming_options_string"));
}

TEST(LrtWeightStreamingOptionsTest, RoundTripsEveryFieldThroughToml) {
  constexpr int64_t kDeviceCacheBytes = int64_t{1} << 33;  // more than 32 bits
  constexpr int64_t kHostStagingBytes = std::numeric_limits<int64_t>::max();
  OptionsPtr options = CreateOptions();
  ASSERT_NE(options, nullptr);
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsDeviceCacheBytes(
      options.get(), kDeviceCacheBytes));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsHostStagingBytes(
      options.get(), kHostStagingBytes));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsIoThreads(options.get(), 8));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsDirectIo(
      options.get(), kLrtWeightStreamingDirectIoRequired));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsWatchdogTimeoutMs(options.get(), 2500));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsHeartbeatPeriodUs(options.get(), 500));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsPrefetchInitialWindow(options.get(), false));
  LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(
      options.get(), "bank_a", "/data/model.bank", 4096, 8192));
  LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(
      options.get(), "bank_b", "relative/other.bank", 0, 0));

  // The keys are the names of the fields; 64-bit values are decimal strings.
  const std::string payload = Serialize(options.get());
  EXPECT_THAT(payload, HasSubstr("device_cache_bytes = \"8589934592\"\n"));
  EXPECT_THAT(payload,
              HasSubstr("host_staging_bytes = \"9223372036854775807\"\n"));
  EXPECT_THAT(payload, HasSubstr("io_threads = 8\n"));
  EXPECT_THAT(payload, HasSubstr("direct_io = 1\n"));
  EXPECT_THAT(payload, HasSubstr("watchdog_timeout_ms = 2500\n"));
  EXPECT_THAT(payload, HasSubstr("heartbeat_period_us = 500\n"));
  EXPECT_THAT(payload, HasSubstr("prefetch_initial_window = false\n"));
  EXPECT_THAT(payload,
              HasSubstr("bank_group_names = [\"bank_a\", \"bank_b\"]\n"));
  EXPECT_THAT(payload, HasSubstr("bank_paths = [\"/data/model.bank\", "
                                 "\"relative/other.bank\"]\n"));
  EXPECT_THAT(payload, HasSubstr("bank_offsets = [\"4096\", \"0\"]\n"));
  EXPECT_THAT(payload, HasSubstr("bank_lengths = [\"8192\", \"0\"]\n"));

  // A consumer gets every field back.
  OptionsPtr parsed = Parse(payload);
  ASSERT_NE(parsed, nullptr);
  int64_t bytes = 0;
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsDeviceCacheBytes(parsed.get(), &bytes));
  EXPECT_EQ(bytes, kDeviceCacheBytes);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsHostStagingBytes(parsed.get(), &bytes));
  EXPECT_EQ(bytes, kHostStagingBytes);
  int32_t value = 0;
  LITERT_ASSERT_OK(LrtGetWeightStreamingOptionsIoThreads(parsed.get(), &value));
  EXPECT_EQ(value, 8);
  LrtWeightStreamingDirectIo direct_io = kLrtWeightStreamingDirectIoAuto;
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsDirectIo(parsed.get(), &direct_io));
  EXPECT_EQ(direct_io, kLrtWeightStreamingDirectIoRequired);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsWatchdogTimeoutMs(parsed.get(), &value));
  EXPECT_EQ(value, 2500);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsHeartbeatPeriodUs(parsed.get(), &value));
  EXPECT_EQ(value, 500);
  bool prefetch = true;
  LITERT_ASSERT_OK(LrtGetWeightStreamingOptionsPrefetchInitialWindow(
      parsed.get(), &prefetch));
  EXPECT_FALSE(prefetch);
  EXPECT_THAT(
      GetBanks(parsed.get()),
      testing::ElementsAre(Bank{"bank_a", "/data/model.bank", 4096, 8192},
                           Bank{"bank_b", "relative/other.bank", 0, 0}));

  // And serializes to the same payload.
  EXPECT_EQ(Serialize(parsed.get()), payload);

  // The other value of every field round-trips too.
  OptionsPtr other = CreateOptions();
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsDeviceCacheBytes(other.get(), 0));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsHostStagingBytes(other.get(), 0));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsIoThreads(other.get(), 64));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsDirectIo(
      other.get(), kLrtWeightStreamingDirectIoOff));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(
      other.get(), std::numeric_limits<int32_t>::max()));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsHeartbeatPeriodUs(other.get(), 1));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsPrefetchInitialWindow(other.get(), true));
  OptionsPtr other_parsed = Parse(Serialize(other.get()));
  ASSERT_NE(other_parsed, nullptr);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsDeviceCacheBytes(other_parsed.get(), &bytes));
  EXPECT_EQ(bytes, 0);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsHostStagingBytes(other_parsed.get(), &bytes));
  EXPECT_EQ(bytes, 0);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsIoThreads(other_parsed.get(), &value));
  EXPECT_EQ(value, 64);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsDirectIo(other_parsed.get(), &direct_io));
  EXPECT_EQ(direct_io, kLrtWeightStreamingDirectIoOff);
  LITERT_ASSERT_OK(LrtGetWeightStreamingOptionsWatchdogTimeoutMs(
      other_parsed.get(), &value));
  EXPECT_EQ(value, std::numeric_limits<int32_t>::max());
  LITERT_ASSERT_OK(LrtGetWeightStreamingOptionsHeartbeatPeriodUs(
      other_parsed.get(), &value));
  EXPECT_EQ(value, 1);
  LITERT_ASSERT_OK(LrtGetWeightStreamingOptionsPrefetchInitialWindow(
      other_parsed.get(), &prefetch));
  EXPECT_TRUE(prefetch);
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsDirectIo(
      other.get(), kLrtWeightStreamingDirectIoAuto));
  other_parsed = Parse(Serialize(other.get()));
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsDirectIo(other_parsed.get(), &direct_io));
  EXPECT_EQ(direct_io, kLrtWeightStreamingDirectIoAuto);
}

TEST(LrtWeightStreamingOptionsTest, UnsetFieldsReportNotFound) {
  // Fresh options: nothing is set, there are no banks, the payload is empty.
  OptionsPtr options = CreateOptions();
  ASSERT_NE(options, nullptr);
  ExpectAllUnset(options.get());
  EXPECT_THAT(GetBanks(options.get()), IsEmpty());
  EXPECT_THAT(Serialize(options.get()), IsEmpty());

  // An empty payload, and no payload, parse to the same.
  OptionsPtr from_empty = Parse("");
  ASSERT_NE(from_empty, nullptr);
  ExpectAllUnset(from_empty.get());
  LrtWeightStreamingOptions* from_null = nullptr;
  LITERT_ASSERT_OK(
      LrtCreateWeightStreamingOptionsFromToml(nullptr, &from_null));
  ASSERT_NE(from_null, nullptr);
  ExpectAllUnset(from_null);
  LrtDestroyWeightStreamingOptions(from_null);

  // A getter leaves its output alone when the field is unset.
  int32_t threads = 1234;
  EXPECT_EQ(LrtGetWeightStreamingOptionsIoThreads(options.get(), &threads),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(threads, 1234);

  // Setting one field sets only that field, also across serialization: a
  // field that was never set is not written, and stays unset when parsed.
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsIoThreads(options.get(), 3));
  const std::string payload = Serialize(options.get());
  EXPECT_EQ(payload, "io_threads = 3\n");
  OptionsPtr parsed = Parse(payload);
  ASSERT_NE(parsed, nullptr);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsIoThreads(parsed.get(), &threads));
  EXPECT_EQ(threads, 3);
  int64_t bytes = 0;
  bool flag = false;
  LrtWeightStreamingDirectIo direct_io = kLrtWeightStreamingDirectIoAuto;
  EXPECT_EQ(LrtGetWeightStreamingOptionsDeviceCacheBytes(parsed.get(), &bytes),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHostStagingBytes(parsed.get(), &bytes),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(LrtGetWeightStreamingOptionsDirectIo(parsed.get(), &direct_io),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(
      LrtGetWeightStreamingOptionsWatchdogTimeoutMs(parsed.get(), &threads),
      kLiteRtStatusErrorNotFound);
  EXPECT_EQ(
      LrtGetWeightStreamingOptionsHeartbeatPeriodUs(parsed.get(), &threads),
      kLiteRtStatusErrorNotFound);
  EXPECT_EQ(
      LrtGetWeightStreamingOptionsPrefetchInitialWindow(parsed.get(), &flag),
      kLiteRtStatusErrorNotFound);
  EXPECT_THAT(GetBanks(parsed.get()), IsEmpty());

  // A value that equals a default is still a set value: `false`, 0 and "auto"
  // are not the same as unset.
  OptionsPtr zeros = CreateOptions();
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsDeviceCacheBytes(zeros.get(), 0));
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsDirectIo(
      zeros.get(), kLrtWeightStreamingDirectIoAuto));
  LITERT_ASSERT_OK(
      LrtSetWeightStreamingOptionsPrefetchInitialWindow(zeros.get(), false));
  OptionsPtr zeros_parsed = Parse(Serialize(zeros.get()));
  ASSERT_NE(zeros_parsed, nullptr);
  bytes = -1;
  LITERT_EXPECT_OK(
      LrtGetWeightStreamingOptionsDeviceCacheBytes(zeros_parsed.get(), &bytes));
  EXPECT_EQ(bytes, 0);
  direct_io = kLrtWeightStreamingDirectIoOff;
  LITERT_EXPECT_OK(
      LrtGetWeightStreamingOptionsDirectIo(zeros_parsed.get(), &direct_io));
  EXPECT_EQ(direct_io, kLrtWeightStreamingDirectIoAuto);
  flag = true;
  LITERT_EXPECT_OK(LrtGetWeightStreamingOptionsPrefetchInitialWindow(
      zeros_parsed.get(), &flag));
  EXPECT_FALSE(flag);
  EXPECT_EQ(
      LrtGetWeightStreamingOptionsHostStagingBytes(zeros_parsed.get(), &bytes),
      kLiteRtStatusErrorNotFound);
}

TEST(LrtWeightStreamingOptionsTest, BanksRoundTrip) {
  constexpr uint64_t kHugeOffset = (uint64_t{1} << 63) + 12345;
  OptionsPtr options = CreateOptions();
  ASSERT_NE(options, nullptr);
  // Names and paths with characters that a careless encoding would break:
  // spaces, commas, apostrophes, backslashes, brackets, '=', '#', UTF-8.
  const std::vector<Bank> banks = {
      {"routed_expert_bank", "/models/model.litertlm", 1 << 20, 64 << 20},
      {"group with, comma", "C:\\Users\\me\\My Models\\bank.bin", 0, 0},
      {"it's = a #group", "/tmp/[weird], 'dir'/b=1#x.bin", 4096, 1},
      {" leading and trailing ", "relative/\xC3\xA9xperts.bin", kHugeOffset,
       std::numeric_limits<uint64_t>::max() - kHugeOffset},
      {"]", "[", std::numeric_limits<uint64_t>::max(), 0},
  };
  for (const Bank& bank : banks) {
    LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(
        options.get(), bank.group_name.c_str(), bank.path.c_str(), bank.offset,
        bank.length));
  }
  EXPECT_EQ(GetBanks(options.get()), banks);

  // Through the payload, in the same order.
  const std::string payload = Serialize(options.get());
  OptionsPtr parsed = Parse(payload);
  ASSERT_NE(parsed, nullptr);
  EXPECT_EQ(GetBanks(parsed.get()), banks);
  EXPECT_EQ(Serialize(parsed.get()), payload);
  // Banks do not set any scalar field.
  ExpectAllUnset(parsed.get());

  // The strings are copied: the caller's buffers can go away.
  {
    std::string group = "temporary_group";
    std::string path = "/temporary/path";
    LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(
        options.get(), group.c_str(), path.c_str(), 7, 9));
    group.assign(group.size(), 'x');
    path.assign(path.size(), 'y');
  }
  std::vector<Bank> expected = banks;
  expected.push_back({"temporary_group", "/temporary/path", 7, 9});
  EXPECT_EQ(GetBanks(options.get()), expected);

  // Adding a group again replaces its descriptor and keeps its place.
  LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(
      options.get(), "group with, comma", "/new/path.bin", 16, 32));
  expected[1] = {"group with, comma", "/new/path.bin", 16, 32};
  EXPECT_EQ(GetBanks(options.get()), expected);
  EXPECT_EQ(GetBanks(Parse(Serialize(options.get())).get()), expected);

  // Out-of-range indices.
  const char* group_name = nullptr;
  const char* path = nullptr;
  uint64_t offset = 0;
  uint64_t length = 0;
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(options.get(), -1, &group_name,
                                             &path, &offset, &length),
            kLiteRtStatusErrorIndexOOB);
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(
                options.get(), static_cast<int>(expected.size()), &group_name,
                &path, &offset, &length),
            kLiteRtStatusErrorIndexOOB);
  OptionsPtr empty = CreateOptions();
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(empty.get(), 0, &group_name, &path,
                                             &offset, &length),
            kLiteRtStatusErrorIndexOOB);

  // A payload written by hand, with single quotes and loose spacing.
  OptionsPtr by_hand = Parse(
      "# banks\n"
      "bank_group_names=['a',\"b\"]\n"
      "  bank_paths = [ \"/x/a.bin\" ,'/x/b.bin' ]  \n"
      "bank_offsets = [\"0\", \"4096\"]\n"
      "bank_lengths = [\"100\", \"0\"]\n");
  ASSERT_NE(by_hand, nullptr);
  EXPECT_THAT(GetBanks(by_hand.get()),
              testing::ElementsAre(Bank{"a", "/x/a.bin", 0, 100},
                                   Bank{"b", "/x/b.bin", 4096, 0}));
  // Empty arrays are no banks.
  OptionsPtr no_banks = Parse(
      "bank_group_names = []\nbank_paths = []\nbank_offsets = []\n"
      "bank_lengths = []\n");
  ASSERT_NE(no_banks, nullptr);
  EXPECT_THAT(GetBanks(no_banks.get()), IsEmpty());
}

TEST(LrtWeightStreamingOptionsTest, RejectsOutOfRangeValues) {
  OptionsPtr options = CreateOptions();
  ASSERT_NE(options, nullptr);
  LrtWeightStreamingOptions* o = options.get();
  const LiteRtStatus kInvalid = kLiteRtStatusErrorInvalidArgument;

  EXPECT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(o, -1), kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(
                o, std::numeric_limits<int64_t>::min()),
            kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(o, -4096), kInvalid);
  for (const int32_t threads :
       {0, -1, 65, 1000, std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int32_t>::min()}) {
    EXPECT_EQ(LrtSetWeightStreamingOptionsIoThreads(o, threads), kInvalid)
        << threads;
  }
  // 3 is the one value that is in the range of the enum and is not a mode.
  EXPECT_EQ(LrtSetWeightStreamingOptionsDirectIo(
                o, static_cast<LrtWeightStreamingDirectIo>(3)),
            kInvalid);
  for (const int32_t value : {0, -1, std::numeric_limits<int32_t>::min()}) {
    EXPECT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(o, value), kInvalid)
        << value;
    EXPECT_EQ(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(o, value), kInvalid)
        << value;
  }
  // Nothing was set by the rejected calls.
  ExpectAllUnset(o);

  // The limits themselves are accepted.
  LITERT_EXPECT_OK(LrtSetWeightStreamingOptionsDeviceCacheBytes(o, 0));
  LITERT_EXPECT_OK(LrtSetWeightStreamingOptionsHostStagingBytes(
      o, std::numeric_limits<int64_t>::max()));
  LITERT_EXPECT_OK(LrtSetWeightStreamingOptionsIoThreads(o, 1));
  LITERT_EXPECT_OK(LrtSetWeightStreamingOptionsIoThreads(o, 64));
  LITERT_EXPECT_OK(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(o, 1));
  LITERT_EXPECT_OK(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(o, 1));
  // A rejected call keeps the value that was set before.
  EXPECT_EQ(LrtSetWeightStreamingOptionsIoThreads(o, 65), kInvalid);
  int32_t threads = 0;
  LITERT_ASSERT_OK(LrtGetWeightStreamingOptionsIoThreads(o, &threads));
  EXPECT_EQ(threads, 64);

  // Banks: a name and a path are required, must be serializable, and the end
  // of the bank must be an offset.
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, nullptr, "/p", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g", nullptr, 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "", "/p", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g", "", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g\"q", "/p", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g", "/p\"q", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g\n", "/p", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g", "/p\nq", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g", "/p\rq", 0, 0), kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(
                o, "g", "/p", std::numeric_limits<uint64_t>::max(), 1),
            kInvalid);
  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(o, "g", "/p", uint64_t{1} << 63,
                                             uint64_t{1} << 63),
            kInvalid);
  EXPECT_THAT(GetBanks(o), IsEmpty());
  // Whatever was accepted serializes.
  EXPECT_THAT(Serialize(o), Not(IsEmpty()));

  // A payload with a value out of range does not parse, and gives no object.
  const char* const kBadPayloads[] = {
      "io_threads = 0\n",
      "io_threads = 65\n",
      "io_threads = -2\n",
      "io_threads = 4294967297\n",  // 1 after wrapping to 32 bits
      "io_threads = four\n",
      "io_threads = 4.5\n",
      "io_threads = \n",
      "direct_io = 3\n",
      "direct_io = -1\n",
      "direct_io = auto\n",
      "device_cache_bytes = \"-1\"\n",
      "device_cache_bytes = -1\n",
      "device_cache_bytes = \"99999999999999999999\"\n",  // above int64
      "host_staging_bytes = \"-4096\"\n",
      "host_staging_bytes = \"lots\"\n",
      "watchdog_timeout_ms = 0\n",
      "watchdog_timeout_ms = -5\n",
      "watchdog_timeout_ms = 2147483648\n",
      "heartbeat_period_us = 0\n",
      "heartbeat_period_us = 4294967296\n",
      "prefetch_initial_window = 1\n",
      "prefetch_initial_window = maybe\n",
      // A valid field does not excuse an invalid one.
      "io_threads = 4\nwatchdog_timeout_ms = 0\n",
      // Banks: all four arrays, of one length, with valid entries.
      "bank_group_names = [\"a\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"0\"]\n",
      "bank_paths = [\"/p\"]\nbank_offsets = [\"0\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\", \"b\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"0\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"0\", \"1\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"-1\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"zero\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"18446744073709551616\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"18446744073709551615\"]\nbank_lengths = [\"1\"]\n",
      "bank_group_names = [\"\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"0\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"\"]\n"
      "bank_offsets = [\"0\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = \"a\"\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"0\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [a]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [\"0\"]\nbank_lengths = [\"0\"]\n",
      "bank_group_names = [\"a\"]\nbank_paths = [\"/p\"]\n"
      "bank_offsets = [0]\nbank_lengths = [\"0\"]\n",
  };
  for (const char* payload : kBadPayloads) {
    SCOPED_TRACE(payload);
    // A stale pointer in the output must not survive a failure.
    LrtWeightStreamingOptions* parsed = o;
    EXPECT_NE(LrtCreateWeightStreamingOptionsFromToml(payload, &parsed),
              kLiteRtStatusOk);
    EXPECT_EQ(parsed, nullptr);
  }

  // Keys that this version does not know are ignored, as are comments and
  // lines that are not `key = value`.
  OptionsPtr tolerant = Parse(
      "# a comment\n"
      "\n"
      "some_future_option = 7\n"
      "not a key value line\n"
      "io_threads = 2\n"
      "another_future_option = [\"x\"]\n");
  ASSERT_NE(tolerant, nullptr);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsIoThreads(tolerant.get(), &threads));
  EXPECT_EQ(threads, 2);
  // The last value of a repeated key wins.
  OptionsPtr repeated = Parse("io_threads = 2\nio_threads = 5\n");
  ASSERT_NE(repeated, nullptr);
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsIoThreads(repeated.get(), &threads));
  EXPECT_EQ(threads, 5);
  // 64-bit values are accepted with and without quotes.
  OptionsPtr unquoted = Parse("device_cache_bytes = 8589934592\n");
  ASSERT_NE(unquoted, nullptr);
  int64_t bytes = 0;
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsDeviceCacheBytes(unquoted.get(), &bytes));
  EXPECT_EQ(bytes, int64_t{1} << 33);
}

TEST(LrtWeightStreamingOptionsTest, NullArgumentsAreInvalid) {
  const LiteRtStatus kInvalid = kLiteRtStatusErrorInvalidArgument;
  OptionsPtr options = CreateOptions();
  LrtWeightStreamingOptions* o = options.get();
  int64_t bytes = 0;
  int32_t value = 0;
  bool flag = false;
  LrtWeightStreamingDirectIo direct_io = kLrtWeightStreamingDirectIoAuto;

  EXPECT_EQ(LrtCreateWeightStreamingOptions(nullptr), kInvalid);
  EXPECT_EQ(LrtCreateWeightStreamingOptionsFromToml("", nullptr), kInvalid);
  LrtDestroyWeightStreamingOptions(nullptr);  // A no-op.

  EXPECT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(nullptr, 1), kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsDeviceCacheBytes(nullptr, &bytes),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsDeviceCacheBytes(o, nullptr), kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(nullptr, 1), kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHostStagingBytes(nullptr, &bytes),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHostStagingBytes(o, nullptr), kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsIoThreads(nullptr, 1), kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsIoThreads(nullptr, &value), kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsIoThreads(o, nullptr), kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsDirectIo(
                nullptr, kLrtWeightStreamingDirectIoOff),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsDirectIo(nullptr, &direct_io),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsDirectIo(o, nullptr), kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(nullptr, 1),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsWatchdogTimeoutMs(nullptr, &value),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsWatchdogTimeoutMs(o, nullptr),
            kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(nullptr, 1),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHeartbeatPeriodUs(nullptr, &value),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsHeartbeatPeriodUs(o, nullptr),
            kInvalid);
  EXPECT_EQ(LrtSetWeightStreamingOptionsPrefetchInitialWindow(nullptr, true),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsPrefetchInitialWindow(nullptr, &flag),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsPrefetchInitialWindow(o, nullptr),
            kInvalid);

  EXPECT_EQ(LrtAddWeightStreamingOptionsBank(nullptr, "g", "/p", 0, 0),
            kInvalid);
  int num_banks = 0;
  EXPECT_EQ(LrtGetNumWeightStreamingOptionsBanks(nullptr, &num_banks),
            kInvalid);
  EXPECT_EQ(LrtGetNumWeightStreamingOptionsBanks(o, nullptr), kInvalid);
  LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(o, "g", "/p", 0, 0));
  const char* group_name = nullptr;
  const char* path = nullptr;
  uint64_t offset = 0;
  uint64_t length = 0;
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(nullptr, 0, &group_name, &path,
                                             &offset, &length),
            kInvalid);
  EXPECT_EQ(
      LrtGetWeightStreamingOptionsBank(o, 0, nullptr, &path, &offset, &length),
      kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(o, 0, &group_name, nullptr,
                                             &offset, &length),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(o, 0, &group_name, &path, nullptr,
                                             &length),
            kInvalid);
  EXPECT_EQ(LrtGetWeightStreamingOptionsBank(o, 0, &group_name, &path, &offset,
                                             nullptr),
            kInvalid);

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(nullptr, &identifier,
                                                   &payload, &payload_deleter),
            kInvalid);
  EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(o, nullptr, &payload,
                                                   &payload_deleter),
            kInvalid);
  EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(o, &identifier, nullptr,
                                                   &payload_deleter),
            kInvalid);
  EXPECT_EQ(
      LrtGetOpaqueWeightStreamingOptionsData(o, &identifier, &payload, nullptr),
      kInvalid);
  EXPECT_EQ(payload, nullptr);
}

// The opaque node of these options has no hash of its own: the library hands
// out an identifier, a payload and a deleter, and no hash function. (The
// options are runtime settings; the runtime leaves the node out of the
// compilation cache key.)
TEST(LrtWeightStreamingOptionsTest, OpaqueNodeHasNoHash) {
  OptionsPtr options = CreateOptions();
  ASSERT_NE(options, nullptr);
  LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsIoThreads(options.get(), 6));
  LITERT_ASSERT_OK(LrtAddWeightStreamingOptionsBank(
      options.get(), "bank", "/data/model.bank", 4096, 0));

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueWeightStreamingOptionsData(
      options.get(), &identifier, &payload, &payload_deleter));
  ASSERT_NE(payload, nullptr);
  ASSERT_NE(payload_deleter, nullptr);
  const std::string payload_text(static_cast<const char*>(payload));

  // The node holds the identifier and the payload, as text.
  LiteRtOpaqueOptions node = nullptr;
  LITERT_ASSERT_OK(
      LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter, &node));
  const char* node_identifier = nullptr;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsIdentifier(node, &node_identifier));
  EXPECT_THAT(node_identifier, StrEq(LrtGetWeightStreamingOptionsIdentifier()));
  void* node_payload = nullptr;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsData(node, &node_payload));
  EXPECT_EQ(node_payload, payload);
  void* found = nullptr;
  LITERT_ASSERT_OK(LiteRtFindOpaqueOptionsData(
      node, LrtGetWeightStreamingOptionsIdentifier(), &found));
  EXPECT_EQ(found, payload);

  // No hash function was installed for the node: it hashes exactly as a
  // plain node of some other kind that holds the same bytes, which is what
  // the opaque options do when a node has no hash of its own.
  char* copy = new char[payload_text.size() + 1];
  std::memcpy(copy, payload_text.c_str(), payload_text.size() + 1);
  LiteRtOpaqueOptions plain = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(
      "some_plain_node", copy,
      [](void* data) { delete[] static_cast<char*>(data); }, &plain));
  uint64_t node_hash = 1;
  uint64_t plain_hash = 2;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsHash(node, &node_hash));
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsHash(plain, &plain_hash));
  EXPECT_EQ(node_hash, plain_hash);

  // A consumer parses the payload of the node.
  OptionsPtr parsed = Parse(static_cast<const char*>(node_payload));
  ASSERT_NE(parsed, nullptr);
  int32_t threads = 0;
  LITERT_ASSERT_OK(
      LrtGetWeightStreamingOptionsIoThreads(parsed.get(), &threads));
  EXPECT_EQ(threads, 6);
  EXPECT_THAT(GetBanks(parsed.get()),
              testing::ElementsAre(Bank{"bank", "/data/model.bank", 4096, 0}));

  LiteRtDestroyOpaqueOptions(plain);
  LiteRtDestroyOpaqueOptions(node);
}

}  // namespace
