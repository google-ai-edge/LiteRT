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

#include "tensor/runners/ml_drift/kernel_tuning_cache.h"

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/ml_drift_tuning_config.h"
#include "tensor/runners/ml_drift/persistent_weight_cache.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Optional;

TuningDeviceIdentity MakeDevice(const char* api = "opencl",
                                const char* dev = "Adreno 830",
                                const char* drv = "E031.47") {
  return ComputeTuningDeviceIdentity(api, "Qualcomm", dev, "12:1024:1:0", drv,
                                     "OpenCL 3.0");
}

std::string TempPath(const char* name) {
  return absl::StrCat(::testing::TempDir(), "/", name);
}

std::string ReadBytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void WriteBytes(const std::string& path, const std::string& data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

void WriteU32(std::string& data, size_t offset, uint32_t value) {
  for (size_t i = 0; i < 4; ++i) {
    data[offset + i] = static_cast<char>((value >> (i * 8)) & 0xFFu);
  }
}

void RefreshCrc(std::string& data) {
  const uint32_t crc = static_cast<uint32_t>(absl::ExtendCrc32c(
      absl::ComputeCrc32c(absl::string_view(data).substr(0, 36)),
      absl::string_view(data).substr(40)));
  WriteU32(data, 36, crc);
}

TEST(KernelTuningCacheTest, ComputeDeviceIdentityMatchesWeightCacheIdentifier) {
  const TuningDeviceIdentity id = MakeDevice();
  const uint64_t exp_dev =
      WeightCacheIdentifier("Qualcomm", "Adreno 830", "12:1024:1:0");
  const uint64_t exp_drv =
      WeightCacheIdentifier("opencl", "E031.47", "OpenCL 3.0");
  EXPECT_EQ(id.device_id, exp_dev);
  EXPECT_EQ(id.driver_id, exp_drv);
  EXPECT_EQ(id.formatted, absl::StrCat("opencl:", exp_dev, ":", exp_drv));
}

TEST(KernelTuningCacheTest, RoundTripAndDeterministicBytes) {
  const TuningDeviceIdentity dev = MakeDevice();
  KernelTuningTable table;
  const KernelTuningKey fc_key =
      KernelTuningKey::ForFullyConnected(64, 2048, 1024, 4, 2, 32, 1);
  const KernelTuningConfig fc_cfg{
      .fc_variant = FcKernelVariant::kPrefillTiled,
      .fc_tiled_preset = FcTiledPreset::k64x128,
  };
  const KernelTuningKey pre_key =
      KernelTuningKey::ForSdpaPrefill(64, 64, 8, 2, 128, 2, 1);
  const KernelTuningConfig pre_cfg{
      .sdpa_prefill_family = SdpaPrefillFamily::kFlash,
      .sdpa_flash_threads = 128,
      .sdpa_flash_threads_per_row = 8,
      .sdpa_flash_key_block = 16,
      .sdpa_flash_q_per_thread = 1,
  };
  const KernelTuningKey dec_key =
      KernelTuningKey::ForSdpaDecode(512, 8, 2, 128, 2, 1);
  const KernelTuningConfig dec_cfg{
      .sdpa_decode_family = SdpaDecodeFamily::kWgWide,
      .sdpa_decode_splits = 16,
      .sdpa_decode_heads = 4,
  };
  const KernelTuningKey moe_key =
      KernelTuningKey::ForGroupedMoe(1, 8, 512, 1024, 2, 4, 2, 32, 1);
  const KernelTuningConfig moe_cfg{
      .moe_mode = MoeKernelMode::kGrouped,
      .moe_wg_size = 128,
  };
  EXPECT_TRUE(table.Insert(moe_key, moe_cfg));
  EXPECT_TRUE(table.Insert(fc_key, fc_cfg));
  EXPECT_TRUE(table.Insert(dec_key, dec_cfg));
  EXPECT_TRUE(table.Insert(pre_key, pre_cfg));

  // Reverse insertion order must serialize to identical bytes.
  KernelTuningTable rev;
  EXPECT_TRUE(rev.Insert(pre_key, pre_cfg));
  EXPECT_TRUE(rev.Insert(dec_key, dec_cfg));
  EXPECT_TRUE(rev.Insert(fc_key, fc_cfg));
  EXPECT_TRUE(rev.Insert(moe_key, moe_cfg));

  const std::string p1 = TempPath("kct_roundtrip_1.bin");
  const std::string p2 = TempPath("kct_roundtrip_2.bin");
  ASSERT_THAT(SaveKernelTuningCache(p1, dev, table), IsOk());
  ASSERT_THAT(SaveKernelTuningCache(p2, dev, rev), IsOk());
  EXPECT_EQ(ReadBytes(p1), ReadBytes(p2));

  ASSERT_OK_AND_ASSIGN(KernelTuningTable loaded,
                       LoadKernelTuningCache(p1, dev));
  EXPECT_EQ(loaded.size(), 4u);
  EXPECT_THAT(loaded.Lookup(fc_key), Optional(fc_cfg));
  EXPECT_THAT(loaded.Lookup(pre_key), Optional(pre_cfg));
  EXPECT_THAT(loaded.Lookup(dec_key), Optional(dec_cfg));
  EXPECT_THAT(loaded.Lookup(moe_key), Optional(moe_cfg));
}

TEST(KernelTuningCacheTest, RejectsMissingMismatchCorruptionAndSymlink) {
  const TuningDeviceIdentity dev = MakeDevice();
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_missing.bin"), dev),
              StatusIs(absl::StatusCode::kNotFound));

  KernelTuningTable table;
  EXPECT_TRUE(table.Insert(
      KernelTuningKey::ForSdpaDecode(512, 8, 2, 128, 2, 1),
      KernelTuningConfig{.sdpa_decode_splits = 8, .sdpa_decode_heads = 2}));
  const std::string path = TempPath("kct_valid.bin");
  ASSERT_THAT(SaveKernelTuningCache(path, dev, table), IsOk());
  const std::string orig = ReadBytes(path);

  // Cross-device and cross-driver mismatch.
  EXPECT_THAT(LoadKernelTuningCache(path, MakeDevice("opencl", "Adreno 840")),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(LoadKernelTuningCache(
                  path, MakeDevice("opencl", "Adreno 830", "E031.50")),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Unrefreshed header bit flip (flags at offset 12) triggers CRC32C failure.
  std::string bad_header_crc = orig;
  bad_header_crc[12] ^= 0x01;
  WriteBytes(TempPath("kct_bad_header_crc.bin"), bad_header_crc);
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_header_crc.bin"), dev),
              StatusIs(absl::StatusCode::kDataLoss));

  // Schema version mismatch (offset 8) with refreshed CRC32C.
  std::string bad_schema = orig;
  bad_schema[8] ^= 0x01;
  RefreshCrc(bad_schema);
  WriteBytes(TempPath("kct_bad_schema.bin"), bad_schema);
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_schema.bin"), dev),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Format version mismatch (offset 4) and non-zero flags (offset 12).
  std::string bad_version = orig;
  WriteU32(bad_version, 4, kKernelTuningCacheFormatVersion + 1);
  RefreshCrc(bad_version);
  WriteBytes(TempPath("kct_bad_version.bin"), bad_version);
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_version.bin"), dev),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  std::string bad_flags = orig;
  WriteU32(bad_flags, 12, 1);
  RefreshCrc(bad_flags);
  WriteBytes(TempPath("kct_bad_flags.bin"), bad_flags);
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_flags.bin"), dev),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Magic mismatch (offset 0).
  std::string bad_magic = orig;
  bad_magic[0] = 'X';
  WriteBytes(TempPath("kct_bad_magic.bin"), bad_magic);
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_magic.bin"), dev),
              StatusIs(absl::StatusCode::kDataLoss));

  // Payload bit flip triggers CRC32C failure.
  std::string bad_crc = orig;
  bad_crc.back() ^= 0x01;
  WriteBytes(TempPath("kct_bad_crc.bin"), bad_crc);
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_crc.bin"), dev),
              StatusIs(absl::StatusCode::kDataLoss));

  // Trailing byte rejected.
  WriteBytes(TempPath("kct_trailing.bin"), orig + "x");
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_trailing.bin"), dev),
              StatusIs(absl::StatusCode::kDataLoss));

  // Truncated header rejected.
  WriteBytes(TempPath("kct_short.bin"), orig.substr(0, 12));
  EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_short.bin"), dev),
              StatusIs(absl::StatusCode::kDataLoss));

#if !defined(_WIN32)
  const std::string link_path = TempPath("kct_symlink.bin");
  ::unlink(link_path.c_str());
  ASSERT_EQ(::symlink(path.c_str(), link_path.c_str()), 0);
  EXPECT_THAT(LoadKernelTuningCache(link_path, dev),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_THAT(SaveKernelTuningCache(link_path, dev, table),
              StatusIs(absl::StatusCode::kPermissionDenied));
#endif
}

TEST(KernelTuningCacheTest,
     EmptyTableOverwriteAndCraftedPayloadRejections) {
  const TuningDeviceIdentity dev = MakeDevice();
  const std::string path = TempPath("kct_empty_and_overwrite.bin");

  // Empty table round-trip.
  ASSERT_THAT(SaveKernelTuningCache(path, dev, KernelTuningTable{}), IsOk());
  ASSERT_OK_AND_ASSIGN(KernelTuningTable loaded_empty,
                       LoadKernelTuningCache(path, dev));
  EXPECT_TRUE(loaded_empty.empty());

  // Overwrite existing cache with new contents.
  KernelTuningTable two;
  const KernelTuningKey k1 =
      KernelTuningKey::ForFullyConnected(32, 128, 128, 4, 2, 32, 1);
  const KernelTuningKey k2 =
      KernelTuningKey::ForFullyConnected(64, 128, 128, 4, 2, 32, 1);
  ASSERT_TRUE(two.Insert(k1, KernelTuningConfig{.fc_variant = FcKernelVariant::kDefault}));
  ASSERT_TRUE(two.Insert(k2, KernelTuningConfig{.fc_variant = FcKernelVariant::kPrefillTiled}));
  ASSERT_THAT(SaveKernelTuningCache(path, dev, two), IsOk());
  ASSERT_OK_AND_ASSIGN(KernelTuningTable loaded_two,
                       LoadKernelTuningCache(path, dev));
  EXPECT_EQ(loaded_two.size(), 2u);

  const std::string two_bytes = ReadBytes(path);
  constexpr size_t kHeader = 40;
  constexpr size_t kRecord = 52;
  ASSERT_EQ(two_bytes.size(), kHeader + 2 * kRecord);

  // Non-zero reserved byte (offset 32 + 15) and reserved16 (offset 32 + 18).
  for (size_t rel : {size_t{47}, size_t{50}, size_t{51}}) {
    std::string bad_pad = two_bytes;
    bad_pad[kHeader + rel] = 1;
    RefreshCrc(bad_pad);
    const std::string p = TempPath(absl::StrCat("kct_pad_", rel, ".bin").c_str());
    WriteBytes(p, bad_pad);
    EXPECT_THAT(LoadKernelTuningCache(p, dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }

  // Duplicate entry with valid CRC.
  {
    std::string dup = two_bytes;
    dup.replace(kHeader + kRecord, kRecord, dup.substr(kHeader, kRecord));
    RefreshCrc(dup);
    WriteBytes(TempPath("kct_dup.bin"), dup);
    EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_dup.bin"), dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }

  // Out-of-order entries with valid CRC.
  {
    std::string swapped = two_bytes.substr(0, kHeader) +
                          two_bytes.substr(kHeader + kRecord, kRecord) +
                          two_bytes.substr(kHeader, kRecord);
    RefreshCrc(swapped);
    WriteBytes(TempPath("kct_swapped.bin"), swapped);
    EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_swapped.bin"), dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }

  // Valid-CRC invalid config (fc_variant = 99 at offset 32).
  {
    std::string bad_cfg = two_bytes;
    bad_cfg[kHeader + 32] = 99;
    RefreshCrc(bad_cfg);
    WriteBytes(TempPath("kct_bad_cfg.bin"), bad_cfg);
    EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_cfg.bin"), dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }

  // Valid-CRC invalid key (dim0 = 0 at offset 8 for FC).
  {
    std::string bad_key = two_bytes;
    WriteU32(bad_key, kHeader + 8, 0);
    RefreshCrc(bad_key);
    WriteBytes(TempPath("kct_bad_key.bin"), bad_key);
    EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_key.bin"), dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }

  // entry_count > kMaxEntries with valid CRC.
  {
    std::string bad_count = two_bytes;
    WriteU32(bad_count, 32,
             static_cast<uint32_t>(KernelTuningTable::kMaxEntries + 1));
    RefreshCrc(bad_count);
    WriteBytes(TempPath("kct_bad_count.bin"), bad_count);
    EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_bad_count.bin"), dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }

  // Oversized file (> kKernelTuningCacheMaxFileBytes).
  {
    const std::string big(kKernelTuningCacheMaxFileBytes + 1, '\0');
    WriteBytes(TempPath("kct_oversized.bin"), big);
    EXPECT_THAT(LoadKernelTuningCache(TempPath("kct_oversized.bin"), dev),
                StatusIs(absl::StatusCode::kDataLoss));
  }
}

}  // namespace
}  // namespace litert::tensor
