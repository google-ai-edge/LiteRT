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

#include "weight_loader/streaming/expert_bank_converter.h"

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif  // !defined(_WIN32)

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/packed_expert_codec.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"

namespace weight_loader::streaming {
namespace {

using stream_testing::MakeSyntheticExpertBank;
using stream_testing::MakeSyntheticExpertRecord;
using stream_testing::WriteSyntheticExpertBankFile;
using testing::HasSubstr;

constexpr uint64_t kSeed = 77;

ExpertBankReadFn ReadFromVector(const std::vector<uint8_t>& buf) {
  return [&buf](uint64_t offset, void* dst, size_t size) -> LiteRtStatus {
    if (offset > buf.size() || size > buf.size() - offset) {
      return kLiteRtStatusErrorFileIO;
    }
    if (size > 0) {
      std::memcpy(dst, buf.data() + offset, size);
    }
    return kLiteRtStatusOk;
  };
}

ExpertBankWriteFn WriteToVector(std::vector<uint8_t>* buf) {
  return [buf](uint64_t offset, const void* src, size_t size) -> LiteRtStatus {
    if (size == 0) {
      return kLiteRtStatusOk;
    }
    if (offset + size > buf->size()) {
      buf->resize(static_cast<size_t>(offset + size), 0xEEu);
    }
    std::memcpy(buf->data() + offset, src, size);
    return kLiteRtStatusOk;
  };
}

int RunCli(const std::vector<std::string>& args, std::string* stdout_out,
           std::string* stderr_out) {
  std::vector<const char*> argv;
  argv.reserve(args.size() + 1);
  argv.push_back("convert_expert_bank_v1_to_v2");
  for (const std::string& arg : args) {
    argv.push_back(arg.c_str());
  }
  return RunConvertExpertBankV1ToV2Cli(static_cast<int>(argv.size()),
                                       argv.data(), stdout_out, stderr_out);
}

std::vector<uint8_t> ReadFileBytes(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  EXPECT_NE(f, nullptr) << path;
  if (f == nullptr) return {};
  EXPECT_EQ(std::fseek(f, 0, SEEK_END), 0);
  const long len = std::ftell(f);
  EXPECT_GE(len, 0);
  EXPECT_EQ(std::fseek(f, 0, SEEK_SET), 0);
  std::vector<uint8_t> out(static_cast<size_t>(len));
  if (len > 0) {
    EXPECT_EQ(std::fread(out.data(), 1, out.size(), f), out.size());
  }
  EXPECT_EQ(std::fclose(f), 0);
  return out;
}

void WriteFileBytes(const std::string& path, const std::vector<uint8_t>& data) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr) << path;
  if (!data.empty()) {
    ASSERT_EQ(std::fwrite(data.data(), 1, data.size(), f), data.size());
  }
  ASSERT_EQ(std::fclose(f), 0);
}

void VerifyRoundTrip(const ExpertRecordLayout& v1) {
  std::string layout_err;
  ASSERT_EQ(ValidateExpertRecordLayout(v1, /*bank_length=*/0, &layout_err),
            kLiteRtStatusOk)
      << layout_err;

  const std::vector<uint8_t> v1_bank = MakeSyntheticExpertBank(v1, kSeed);
  std::vector<uint8_t> v2_bank;
  ExpertRecordLayout v2;
  std::string error;
  ASSERT_EQ(ConvertExpertBankV1ToV2(v1, ReadFromVector(v1_bank),
                                    WriteToVector(&v2_bank),
                                    ExpertBankConvertOptions{}, &v2, &error),
            kLiteRtStatusOk)
      << error;

  EXPECT_EQ(v2.record_format, kExpertRecordFormatV2);
  EXPECT_TRUE(v2.resident_scales());
  EXPECT_EQ(v2.num_experts, v1.num_experts);
  EXPECT_EQ(v2.ffw_dim, v1.ffw_dim);
  EXPECT_EQ(v2.latent_dim, v1.latent_dim);
  EXPECT_EQ(v2.weight_bits, v1.weight_bits);
  EXPECT_EQ(v2.weight_zero_point_offset, v1.weight_zero_point_offset);
  EXPECT_EQ(v2.record_alignment, v1.record_alignment);
  EXPECT_EQ(v2_bank.size(), v2.bank_bytes());

  // InferExpertRecordFormat must unambiguously detect v2.
  ExpertRecordLayout inferred = v2;
  inferred.record_format = kExpertRecordFormatV1;
  EXPECT_TRUE(InferExpertRecordFormat(&inferred, v2_bank.size()));
  EXPECT_EQ(inferred.record_format, kExpertRecordFormatV2);

  // Region 0 padding bytes [E * S, B) must be zero.
  for (uint64_t i = v2.scale_table_bytes(); i < v2.weights_base_offset(); ++i) {
    ASSERT_EQ(v2_bank[static_cast<size_t>(i)], 0u)
        << "non-zero scale table padding at byte " << i;
  }

  // Every expert materializes back identically to its v1 record, and v2 record
  // padding bytes [payload_bytes(), record_stride) are zero.
  std::vector<uint8_t> materialized(v1.record_stride, 0xAAu);
  for (uint32_t e = 0; e < v1.num_experts; ++e) {
    const uint8_t* scale_entry =
        v2_bank.data() + static_cast<size_t>(e) * v2.scale_entry_bytes();
    const uint8_t* weight_record =
        v2_bank.data() + static_cast<size_t>(v2.record_offset(e));

    for (uint32_t i = v2.payload_bytes(); i < v2.record_stride; ++i) {
      ASSERT_EQ(weight_record[i], 0u)
          << "non-zero weight padding for expert " << e << " at byte " << i;
    }

    MaterializeExpertRecordV1(v2, v1, scale_entry, weight_record,
                              materialized.data());
    const std::vector<uint8_t> expected =
        MakeSyntheticExpertRecord(v1, kSeed, e);
    ASSERT_EQ(materialized.size(), expected.size());
    ASSERT_EQ(0, std::memcmp(materialized.data(), expected.data(),
                             expected.size()))
        << "expert " << e;
  }
}

TEST(ExpertBankConverterTest, LayoutV2CanonicalDimensions) {
  for (const uint32_t alignment : {4096u, 16384u}) {
    const ExpertRecordLayout v1 =
        ExpertRecordLayout::Canonical(16384, 256, 1024, 2, 1.5f, alignment);
    const ExpertRecordLayout v2 = ExpertRecordLayoutV2From(v1);
    EXPECT_EQ(v2.record_format, kExpertRecordFormatV2);
    EXPECT_EQ(v2.record_stride, 131072u);
    EXPECT_EQ(v2.record_alignment, alignment);
    EXPECT_EQ(v2.gate_packed_offset, 0u);
    EXPECT_EQ(v2.down_packed_offset, 65536u);
    EXPECT_EQ(v2.gate_scale_offset, 0u);
    EXPECT_EQ(v2.down_scale_offset, 512u);
    EXPECT_EQ(v2.scale_entry_bytes(), 2560u);
    EXPECT_EQ(v2.scale_table_bytes(), uint64_t{16384} * 2560u);
    EXPECT_EQ(v2.weights_base_offset(), 41943040u);
    EXPECT_EQ(v2.aligned_payload_bytes(), 131072u);
  }
}

TEST(ExpertBankConverterTest, RoundTripCanonicalLayouts) {
  // 4 KiB and 16 KiB alignment, 2-bit and 4-bit, including a layout whose
  // stride shrinks from 8192 (v1) to 4096 (v2) when scales move out.
  const ExpertRecordLayout shrink =
      ExpertRecordLayout::Canonical(12, 64, 128, 2, 1.5f, 4096);
  EXPECT_EQ(shrink.record_stride, 8192u);
  EXPECT_EQ(ExpertRecordLayoutV2From(shrink).record_stride, 4096u);

  for (const ExpertRecordLayout& layout : {
           ExpertRecordLayout::Canonical(1, 16, 8, 2, 1.5f, 4096),
           ExpertRecordLayout::Canonical(19, 16, 8, 2, 1.5f, 4096),
           ExpertRecordLayout::Canonical(19, 16, 8, 2, 1.5f, 16384),
           shrink,
           ExpertRecordLayout::Canonical(9, 64, 128, 2, 1.5f, 16384),
           ExpertRecordLayout::Canonical(7, 32, 64, 4, 8.0f, 4096),
           ExpertRecordLayout::Canonical(7, 32, 64, 4, 8.0f, 16384),
       }) {
    SCOPED_TRACE(testing::Message()
                 << "E=" << layout.num_experts << " F=" << layout.ffw_dim
                 << " L=" << layout.latent_dim << " bits=" << layout.weight_bits
                 << " align=" << layout.record_alignment);
    ASSERT_NO_FATAL_FAILURE(VerifyRoundTrip(layout));
  }
}

TEST(ExpertBankConverterTest, RoundTripReorderedV1Layout) {
  for (const uint32_t alignment : {4096u, 16384u}) {
    SCOPED_TRACE(alignment);
    ExpertRecordLayout reordered;
    reordered.num_experts = 13;
    reordered.ffw_dim = 64;
    reordered.latent_dim = 128;
    reordered.weight_bits = 2;
    reordered.weight_zero_point_offset = 1.5f;
    reordered.record_alignment = alignment;
    reordered.record_stride = 16384;
    // Non-canonical order with gaps between every field.
    reordered.down_scale_offset = 64;
    reordered.down_packed_offset = 512;
    reordered.gate_scale_offset = 4096;
    reordered.gate_packed_offset = 4608;
    ASSERT_NO_FATAL_FAILURE(VerifyRoundTrip(reordered));
  }
}

TEST(ExpertBankConverterTest, RejectsNonFiniteScalesUnlessDisabled) {
  const ExpertRecordLayout v1 =
      ExpertRecordLayout::Canonical(8, 16, 32, 2, 1.5f, 4096);

  struct BadScale {
    uint32_t expert;
    bool is_gate;
    uint32_t index;
    uint16_t bits;
  };
  const BadScale cases[] = {
      {0, true, 0, 0x7C00u},    // +inf in gate
      {3, true, 15, 0xFC00u},   // -inf in gate
      {5, false, 0, 0x7C01u},   // +sNaN in down
      {7, false, 31, 0xFFFFu},  // -qNaN in down
  };

  for (const BadScale& c : cases) {
    SCOPED_TRACE(c.expert);
    std::vector<uint8_t> bank = MakeSyntheticExpertBank(v1, kSeed);
    uint8_t* rec =
        bank.data() + static_cast<size_t>(c.expert) * v1.record_stride;
    const uint32_t field_off =
        c.is_gate ? v1.gate_scale_offset : v1.down_scale_offset;
    StoreLittleEndian16(rec + field_off + 2 * c.index, c.bits);

    std::vector<uint8_t> v2_bank;
    ExpertRecordLayout v2;
    std::string error;
    EXPECT_EQ(ConvertExpertBankV1ToV2(v1, ReadFromVector(bank),
                                      WriteToVector(&v2_bank),
                                      ExpertBankConvertOptions{true}, &v2,
                                      &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_FALSE(error.empty());

    // With validate_scales=false, conversion succeeds and preserves the bits.
    v2_bank.clear();
    error.clear();
    ASSERT_EQ(ConvertExpertBankV1ToV2(v1, ReadFromVector(bank),
                                      WriteToVector(&v2_bank),
                                      ExpertBankConvertOptions{false}, &v2,
                                      &error),
              kLiteRtStatusOk)
        << error;
    const uint8_t* scale_entry =
        v2_bank.data() + static_cast<size_t>(c.expert) * v2.scale_entry_bytes();
    const uint32_t v2_field_off =
        c.is_gate ? v2.gate_scale_offset : v2.down_scale_offset;
    EXPECT_EQ(LoadLittleEndian16(scale_entry + v2_field_off + 2 * c.index),
              c.bits);
  }
}

TEST(ExpertBankConverterTest, RejectsInvalidInputsAndPropagatesIoErrors) {
  const ExpertRecordLayout v1 =
      ExpertRecordLayout::Canonical(4, 16, 8, 2, 1.5f, 4096);
  const std::vector<uint8_t> v1_bank = MakeSyntheticExpertBank(v1, kSeed);
  std::vector<uint8_t> v2_bank;
  ExpertRecordLayout v2;
  std::string error;

  // Rejects v2 layout passed as input.
  const ExpertRecordLayout already_v2 = ExpertRecordLayoutV2From(v1);
  EXPECT_EQ(ConvertExpertBankV1ToV2(already_v2, ReadFromVector(v1_bank),
                                    WriteToVector(&v2_bank), {}, &v2, &error),
            kLiteRtStatusErrorInvalidArgument);

  // Rejects invalid layout.
  ExpertRecordLayout bad = v1;
  bad.down_packed_offset = 1;
  EXPECT_EQ(ConvertExpertBankV1ToV2(bad, ReadFromVector(v1_bank),
                                    WriteToVector(&v2_bank), {}, &v2, &error),
            kLiteRtStatusErrorInvalidArgument);

  // Rejects null callbacks.
  EXPECT_EQ(ConvertExpertBankV1ToV2(v1, nullptr, WriteToVector(&v2_bank), {},
                                    &v2, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ConvertExpertBankV1ToV2(v1, ReadFromVector(v1_bank), nullptr, {},
                                    &v2, &error),
            kLiteRtStatusErrorInvalidArgument);

  // Propagates read error.
  auto failing_read = [&](uint64_t off, void* dst, size_t sz) -> LiteRtStatus {
    if (off >= 2 * uint64_t{v1.record_stride}) {
      return kLiteRtStatusErrorFileIO;
    }
    return ReadFromVector(v1_bank)(off, dst, sz);
  };
  EXPECT_EQ(ConvertExpertBankV1ToV2(v1, failing_read, WriteToVector(&v2_bank),
                                    {}, &v2, &error),
            kLiteRtStatusErrorFileIO);

  // Propagates write error on weight record.
  int writes = 0;
  auto failing_record_write = [&](uint64_t, const void*, size_t) {
    return (++writes == 2) ? kLiteRtStatusErrorFileIO : kLiteRtStatusOk;
  };
  EXPECT_EQ(ConvertExpertBankV1ToV2(v1, ReadFromVector(v1_bank),
                                    failing_record_write, {}, &v2, &error),
            kLiteRtStatusErrorFileIO);

  // Propagates write error on final scale table write (offset 0).
  auto failing_table_write = [&](uint64_t off, const void*, size_t) {
    return off == 0 ? kLiteRtStatusErrorFileIO : kLiteRtStatusOk;
  };
  EXPECT_EQ(ConvertExpertBankV1ToV2(v1, ReadFromVector(v1_bank),
                                    failing_table_write, {}, &v2, &error),
            kLiteRtStatusErrorFileIO);
}

TEST(ExpertBankConverterTest, FormatsManifestJsonWithAllRequiredFields) {
  const ExpertRecordLayout v2 =
      ExpertRecordLayout::CanonicalV2(16, 256, 1024, 2, 1.5f, 16384);
  const std::string json = FormatExpertBankV2ManifestJson(v2);
  EXPECT_THAT(json, HasSubstr("\"packing\": \"odml.expert_records.v2\""));
  EXPECT_THAT(json,
              HasSubstr("\"length\": " + std::to_string(v2.bank_bytes())));
  EXPECT_THAT(json, HasSubstr("\"record_format\": 2"));
  EXPECT_THAT(json, HasSubstr("\"record_stride\": 131072"));
  EXPECT_THAT(json, HasSubstr("\"record_alignment\": 16384"));
  EXPECT_THAT(json, HasSubstr("\"gate_packed_offset\": 0"));
  EXPECT_THAT(json, HasSubstr("\"down_packed_offset\": 65536"));
  EXPECT_THAT(json, HasSubstr("\"gate_scale_offset\": 0"));
  EXPECT_THAT(json, HasSubstr("\"down_scale_offset\": 512"));
  EXPECT_THAT(json, HasSubstr("\"weights_base_offset\": " +
                              std::to_string(v2.weights_base_offset())));
  EXPECT_THAT(json, HasSubstr("\"scale_entry_bytes\": 2560"));
}

TEST(ExpertBankConverterTest, CliSmokeWithManifestAndOffsets) {
  const ExpertRecordLayout v1 =
      ExpertRecordLayout::Canonical(6, 64, 128, 2, 1.5f, 16384);
  const ExpertRecordLayout expected_v2 = ExpertRecordLayoutV2From(v1);

  const std::string in_path = testing::TempDir() + "/cli_smoke_v1.bin";
  const std::string out_path = testing::TempDir() + "/cli_smoke_v2.bin";
  const std::string manifest_path =
      testing::TempDir() + "/cli_smoke_manifest.json";

  constexpr uint64_t kInOffset = 4096;
  constexpr uint64_t kOutOffset = 8192;
  ASSERT_TRUE(WriteSyntheticExpertBankFile(in_path, v1, kSeed, kInOffset, 128));

  // Pre-seed output file with prefix bytes to verify --output_offset preserves
  // them.
  const std::vector<uint8_t> prefix(kOutOffset, 0x5Au);
  WriteFileBytes(out_path, prefix);

  std::string out;
  std::string err;
  const int code = RunCli(
      {
          "--input=" + in_path,
          "--input_offset=4096",
          "--output=" + out_path,
          "--output_offset=8192",
          "--num_experts=6",
          "--expert_ffw_dim=64",
          "--latent_dim=128",
          "--weight_bits=2",
          "--record_alignment=16384",
          "--manifest=" + manifest_path,
      },
      &out, &err);
  ASSERT_EQ(code, 0) << err;
  EXPECT_TRUE(err.empty());

  const std::string expected_json = FormatExpertBankV2ManifestJson(expected_v2);
  EXPECT_EQ(out, expected_json);
  const std::vector<uint8_t> manifest_bytes = ReadFileBytes(manifest_path);
  EXPECT_EQ(std::string(manifest_bytes.begin(), manifest_bytes.end()),
            expected_json);

  const std::vector<uint8_t> v2_file = ReadFileBytes(out_path);
  ASSERT_EQ(v2_file.size(), kOutOffset + expected_v2.bank_bytes());
  EXPECT_EQ(0, std::memcmp(v2_file.data(), prefix.data(), kOutOffset));

  const uint8_t* bank = v2_file.data() + kOutOffset;
  std::vector<uint8_t> materialized(v1.record_stride, 0xCCu);
  for (uint32_t e = 0; e < v1.num_experts; ++e) {
    MaterializeExpertRecordV1(
        expected_v2, v1, bank + static_cast<size_t>(e) * expected_v2.scale_entry_bytes(),
        bank + static_cast<size_t>(expected_v2.record_offset(e)),
        materialized.data());
    const std::vector<uint8_t> expected =
        MakeSyntheticExpertRecord(v1, kSeed, e);
    ASSERT_EQ(0, std::memcmp(materialized.data(), expected.data(),
                             expected.size()))
        << "expert " << e;
  }
}

TEST(ExpertBankConverterTest, CliExitCodesAndFailurePreservesExistingOutput) {
  const ExpertRecordLayout v1 =
      ExpertRecordLayout::Canonical(4, 16, 8, 2, 1.5f, 4096);
  const std::string valid_in = testing::TempDir() + "/cli_valid.bin";
  ASSERT_TRUE(WriteSyntheticExpertBankFile(valid_in, v1, kSeed));

  const std::string out_path = testing::TempDir() + "/cli_err_out.bin";
  const std::vector<uint8_t> existing_content(4096, 0x77u);
  WriteFileBytes(out_path, existing_content);

  std::string out;
  std::string err;

  // Exit 1: usage error (misaligned offset).
  EXPECT_EQ(RunCli({"--input=" + valid_in, "--input_offset=100",
                    "--output=" + out_path, "--num_experts=4",
                    "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            1);
  EXPECT_EQ(ReadFileBytes(out_path), existing_content);

  // Exit 1: 64-bit output_offset wraparound must be rejected before touching
  // the existing output file.
  EXPECT_EQ(RunCli({"--input=" + valid_in, "--output=" + out_path,
                    "--output_offset=18446744073709547520", "--num_experts=4",
                    "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            1);
  EXPECT_EQ(ReadFileBytes(out_path), existing_content);

  // Exit 2: missing input file.
  EXPECT_EQ(RunCli({"--input=" + testing::TempDir() + "/no_such_v1.bin",
                    "--output=" + out_path, "--num_experts=4",
                    "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            2);
  EXPECT_EQ(ReadFileBytes(out_path), existing_content);

  // Exit 3: invalid layout (--weight_bits=3).
  EXPECT_EQ(RunCli({"--input=" + valid_in, "--output=" + out_path,
                    "--num_experts=4", "--expert_ffw_dim=16", "--latent_dim=8",
                    "--weight_bits=3"},
                   &out, &err),
            3);
  EXPECT_EQ(ReadFileBytes(out_path), existing_content);

  // Exit 3: non-finite scale in the last expert must NOT destroy an existing
  // output file or leave behind a partial file.
  std::vector<uint8_t> bad_bank = MakeSyntheticExpertBank(v1, kSeed);
  StoreLittleEndian16(bad_bank.data() + size_t{3} * v1.record_stride +
                          v1.gate_scale_offset,
                      0x7C00u);
  const std::string bad_in = testing::TempDir() + "/cli_bad_scale.bin";
  WriteFileBytes(bad_in, bad_bank);

  EXPECT_EQ(RunCli({"--input=" + bad_in, "--output=" + out_path,
                    "--num_experts=4", "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            3);
  EXPECT_EQ(ReadFileBytes(out_path), existing_content);

  // Non-existent output target must not be left behind on scale error.
  const std::string fresh_out = testing::TempDir() + "/cli_no_partial.bin";
  EXPECT_EQ(RunCli({"--input=" + bad_in, "--output=" + fresh_out,
                    "--num_experts=4", "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            3);
  EXPECT_EQ(std::fopen(fresh_out.c_str(), "rb"), nullptr);
}

TEST(ExpertBankConverterTest, CliProtectsSameFileOverlapsAndAllowsDisjoint) {
  const ExpertRecordLayout v1 =
      ExpertRecordLayout::Canonical(4, 16, 8, 2, 1.5f, 4096);
  const ExpertRecordLayout v2 = ExpertRecordLayoutV2From(v1);
  ASSERT_EQ(v1.bank_bytes(), 16384u);
  ASSERT_EQ(v2.bank_bytes(), 20480u);

  const std::string same_path = testing::TempDir() + "/cli_same_file.bin";
  const std::vector<uint8_t> orig_bank = MakeSyntheticExpertBank(v1, kSeed);
  WriteFileBytes(same_path, orig_bank);

  std::string out;
  std::string err;

  // Same path + overlapping offset -> exit 1, input untouched.
  EXPECT_EQ(RunCli({"--input=" + same_path, "--output=" + same_path,
                    "--output_offset=4096", "--num_experts=4",
                    "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            1);
  EXPECT_EQ(ReadFileBytes(same_path), orig_bank);

  // Aliased path (/./) -> exit 1, input NOT truncated.
  const std::string alias_path = testing::TempDir() + "/./cli_same_file.bin";
  EXPECT_EQ(RunCli({"--input=" + same_path, "--output=" + alias_path,
                    "--num_experts=4", "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            1);
  EXPECT_EQ(ReadFileBytes(same_path), orig_bank);

#if !defined(_WIN32)
  // Symlink and hardlink aliases -> exit 1, input NOT truncated.
  const std::string sym_path = testing::TempDir() + "/cli_same_sym.bin";
  const std::string hard_path = testing::TempDir() + "/cli_same_hard.bin";
  ASSERT_EQ(symlink(same_path.c_str(), sym_path.c_str()), 0);
  ASSERT_EQ(link(same_path.c_str(), hard_path.c_str()), 0);

  EXPECT_EQ(RunCli({"--input=" + same_path, "--output=" + sym_path,
                    "--num_experts=4", "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            1);
  EXPECT_EQ(ReadFileBytes(same_path), orig_bank);

  EXPECT_EQ(RunCli({"--input=" + same_path, "--output=" + hard_path,
                    "--num_experts=4", "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            1);
  EXPECT_EQ(ReadFileBytes(same_path), orig_bank);

  // Read-only existing output file -> exit 2, content untouched. The
  // superuser may write to a read-only file, so this needs another user.
  if (geteuid() != 0) {
    const std::string ro_path = testing::TempDir() + "/cli_readonly_out.bin";
    WriteFileBytes(ro_path, orig_bank);
    ASSERT_EQ(chmod(ro_path.c_str(), 0444), 0);
    EXPECT_EQ(RunCli({"--input=" + same_path, "--output=" + ro_path,
                      "--num_experts=4", "--expert_ffw_dim=16",
                      "--latent_dim=8"},
                     &out, &err),
              2);
    EXPECT_EQ(chmod(ro_path.c_str(), 0644), 0);
    EXPECT_EQ(ReadFileBytes(ro_path), orig_bank);
  }
#endif

  // Disjoint windows in the same file ([0, 16384) input, [16384, 36864) output)
  // succeed without truncating or corrupting the input region.
  ASSERT_EQ(RunCli({"--input=" + same_path, "--output=" + same_path,
                    "--output_offset=16384", "--num_experts=4",
                    "--expert_ffw_dim=16", "--latent_dim=8"},
                   &out, &err),
            0)
      << err;
  const std::vector<uint8_t> combined = ReadFileBytes(same_path);
  ASSERT_EQ(combined.size(), v1.bank_bytes() + v2.bank_bytes());
  EXPECT_EQ(0, std::memcmp(combined.data(), orig_bank.data(), v1.bank_bytes()));
  const uint8_t* v2_region = combined.data() + v1.bank_bytes();
  std::vector<uint8_t> mat(v1.record_stride);
  for (uint32_t e = 0; e < v1.num_experts; ++e) {
    MaterializeExpertRecordV1(
        v2, v1, v2_region + static_cast<size_t>(e) * v2.scale_entry_bytes(),
        v2_region + static_cast<size_t>(v2.record_offset(e)), mat.data());
    ASSERT_EQ(0, std::memcmp(mat.data(),
                             MakeSyntheticExpertRecord(v1, kSeed, e).data(),
                             v1.record_stride))
        << e;
  }
}

}  // namespace
}  // namespace weight_loader::streaming
