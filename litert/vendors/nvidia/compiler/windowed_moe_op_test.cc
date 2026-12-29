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

#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/stream_packing.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::kExpertRecordsPackingV1;
using ::weight_loader::streaming::kMoeExpertRecordsPackingV1;
using ::weight_loader::streaming::kWindowedMoeOp;
using ::weight_loader::streaming::kWindowedRouterSelectOp;
using ::weight_loader::streaming::SerializeWindowedMoe;
using ::weight_loader::streaming::SerializeWindowedRouterSelect;
using ::weight_loader::streaming::WindowedMoeParams;
using ::weight_loader::streaming::WindowedRouterParams;

void AttachCustomOpOptions(LiteRtOpT& op, const std::string& custom_code,
                           const std::vector<uint8_t>& attrs) {
  op.SetOpCode(kLiteRtOpCodeTflCustom);
  op.SetCustomCode(custom_code);
  op.SetCustomOptions(attrs.data(), attrs.size());
}

void AttachCompositeOpOptions(LiteRtOpT& op, const std::string& name,
                              const std::vector<uint8_t>& attrs) {
  op.SetOpCode(kLiteRtOpCodeShloComposite);
  tflite::StableHLOCompositeOptionsT comp;
  comp.name = name;
  comp.decomposition_subgraph_index = 0;
  comp.version = 1;
  comp.composite_attributes = attrs;
  tflite::BuiltinOptions2Union tfl_opts;
  tfl_opts.Set(std::move(comp));
  ::litert::internal::SetTflOptions2(op, std::move(tfl_opts));
}

struct RouterFixture {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  LiteRtOpT* op = nullptr;

  bool as_composite = false;
  WindowedRouterParams params;
  LiteRtElementType logits_dtype = kLiteRtElementTypeFloat32;
  LiteRtElementType state_dtype = kLiteRtElementTypeInt32;
  LiteRtElementType weights_dtype = kLiteRtElementTypeFloat32;
  std::vector<int32_t> logits_dims = {1, 1, 64};
  std::vector<int32_t> state_in_dims = {1, 9};
  std::vector<int32_t> state_out_dims = {1, 9};
  std::vector<int32_t> trace_dims = {1, 9};
  std::vector<int32_t> weights_dims = {1, 8};

  RouterFixture() {
    params.num_experts = 64;
    params.window_size = 8;
    params.rows = 1;
    params.combine = WindowedRouterParams::kSqrtSoftmax;
    params.initial_window_ids = {0, 1, 2, 3, 4, 5, 6, 7};
  }

  litert::compiler::Op Build() {
    sg = &model.EmplaceSubgraph();
    auto make_t = [&](const std::string& name, LiteRtElementType dtype,
                      std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = sg->EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(dtype, std::move(dims)));
      return t;
    };
    auto& logits = make_t("logits", logits_dtype, logits_dims);
    auto& state_in = make_t("state_in", state_dtype, state_in_dims);
    auto& state_out = make_t("state_out", state_dtype, state_out_dims);
    auto& trace = make_t("trace", kLiteRtElementTypeInt32, trace_dims);
    auto& weights = make_t("weights", weights_dtype, weights_dims);

    op = &sg->EmplaceOp();
    const std::vector<uint8_t> attrs = SerializeWindowedRouterSelect(params);
    if (as_composite) {
      AttachCompositeOpOptions(*op, kWindowedRouterSelectOp, attrs);
    } else {
      AttachCustomOpOptions(*op, kWindowedRouterSelectOp, attrs);
    }
    ::litert::internal::AttachInput(&logits, *op);
    ::litert::internal::AttachInput(&state_in, *op);
    ::litert::internal::AttachOutput(&state_out, *op);
    ::litert::internal::AttachOutput(&trace, *op);
    ::litert::internal::AttachOutput(&weights, *op);
    return litert::compiler::Op(LrtGetCompilerContext(), op);
  }
};

struct MoeOpFixture {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  LiteRtOpT* op = nullptr;

  bool as_composite = false;
  WindowedMoeParams params;
  LiteRtElementType z_in_dtype = kLiteRtElementTypeFloat32;
  LiteRtElementType z_out_dtype = kLiteRtElementTypeFloat32;
  std::vector<int32_t> z_in_dims = {1, 1, 64};
  std::vector<int32_t> z_out_dims = {1, 1, 64};
  std::vector<int32_t> trace_dims = {1, 9};
  std::vector<int32_t> weights_dims = {1, 8};
  std::vector<int32_t> bank_dims;
  bool bank_in_stream_table = true;
  bool bank_is_op_output = false;
  std::string bank_packing = kExpertRecordsPackingV1;
  uint32_t external_buffer_id = 7;
  uint64_t override_bank_length = 0;

  WindowedMoeStreamSourceMap stream_sources;

  MoeOpFixture() {
    params.layout = ExpertRecordLayout::Canonical(
        /*num_experts=*/64, /*ffw_dim=*/96, /*latent_dim=*/64,
        /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
    params.window_size = 8;
    params.rows = 1;
    params.activation_quant = WindowedMoeParams::kNone;
    bank_dims = {static_cast<int32_t>(params.layout.num_experts),
                 static_cast<int32_t>(params.layout.record_stride)};
  }

  litert::compiler::Op Build() {
    sg = &model.EmplaceSubgraph();
    auto make_t = [&](const std::string& name, LiteRtElementType dtype,
                      std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = sg->EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(dtype, std::move(dims)));
      return t;
    };
    auto& z_in = make_t("z_in", z_in_dtype, z_in_dims);
    auto& trace = make_t("trace", kLiteRtElementTypeInt32, trace_dims);
    auto& weights = make_t("weights", kLiteRtElementTypeFloat32, weights_dims);
    auto& bank = make_t("bank", kLiteRtElementTypeUInt8, bank_dims);
    auto& z_out = make_t("z_out", z_out_dtype, z_out_dims);

    if (bank_is_op_output) {
      auto& dummy = sg->EmplaceOp();
      dummy.SetOpCode(kLiteRtOpCodeTflCustom);
      dummy.SetCustomCode("dummy");
      ::litert::internal::AttachOutput(&bank, dummy);
    } else {
      // Streamed bank: registered buffer with empty bytes (size 0), matching C5.
      SetWeightsFromUnownedBuffer(bank.Weights(),
                                  ::litert::BufferRef<uint8_t>());
      const int32_t model_buf_id =
          static_cast<int32_t>(bank.Weights().GetBufferId());
      if (bank_in_stream_table) {
        WindowedMoeStreamSourceEntry entry;
        entry.external_buffer_id = external_buffer_id;
        entry.model_buffer_id = model_buf_id;
        entry.length = override_bank_length != 0 ? override_bank_length
                                                 : params.layout.bank_bytes();
        entry.packing = bank_packing;
        stream_sources[model_buf_id] = entry;
      }
    }

    op = &sg->EmplaceOp();
    const std::vector<uint8_t> attrs = SerializeWindowedMoe(params);
    if (as_composite) {
      AttachCompositeOpOptions(*op, kWindowedMoeOp, attrs);
    } else {
      AttachCustomOpOptions(*op, kWindowedMoeOp, attrs);
    }
    ::litert::internal::AttachInput(&z_in, *op);
    ::litert::internal::AttachInput(&trace, *op);
    ::litert::internal::AttachInput(&weights, *op);
    ::litert::internal::AttachInput(&bank, *op);
    ::litert::internal::AttachOutput(&z_out, *op);
    return litert::compiler::Op(LrtGetCompilerContext(), op);
  }
};

TEST(WindowedMoeOpTest, ParsesBothCustomAndCompositeForms) {
  for (bool as_composite : {false, true}) {
    for (LiteRtElementType dtype :
         {kLiteRtElementTypeFloat32, kLiteRtElementTypeFloat16,
          kLiteRtElementTypeBFloat16}) {
      RouterFixture rf;
      rf.as_composite = as_composite;
      rf.logits_dtype = dtype;
      auto rop = rf.Build();
      EXPECT_TRUE(IsWindowedRouterSelectOp(rop));
      EXPECT_FALSE(IsWindowedMoeOp(rop));
      ParsedWindowedRouterOp parsed_r;
      const char* reason = "unset";
      EXPECT_TRUE(
          ParseNvidiaWindowedRouterSelectOp(rop, &parsed_r, &reason, true))
          << (reason != nullptr ? reason : "");
      EXPECT_EQ(reason, nullptr);
      EXPECT_EQ(parsed_r.params.num_experts, 64);
      EXPECT_EQ(parsed_r.params.window_size, 8);
      EXPECT_EQ(parsed_r.params.rows, 1);

      MoeOpFixture mf;
      mf.as_composite = as_composite;
      mf.z_in_dtype = dtype;
      mf.z_out_dtype = dtype;
      auto mop = mf.Build();
      EXPECT_TRUE(IsWindowedMoeOp(mop));
      EXPECT_FALSE(IsWindowedRouterSelectOp(mop));
      ParsedWindowedMoeOp parsed_m;
      reason = "unset";
      EXPECT_TRUE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, &parsed_m,
                                           &reason, true))
          << (reason != nullptr ? reason : "");
      EXPECT_EQ(reason, nullptr);
      EXPECT_EQ(parsed_m.external_buffer_id, 7u);
      EXPECT_EQ(parsed_m.bank_length, mf.params.layout.bank_bytes());
      EXPECT_EQ(parsed_m.params.rows, 1);
    }
  }
}

TEST(WindowedMoeOpTest, AcceptsLargeEAndWindow256) {
  RouterFixture rf;
  rf.params.num_experts = 100000;
  rf.params.window_size = 256;
  rf.params.initial_window_ids.resize(256);
  for (int32_t k = 0; k < 256; ++k) rf.params.initial_window_ids[k] = k;
  rf.logits_dims = {1, 4, 100000};
  rf.state_in_dims = {1, 257};
  rf.state_out_dims = {1, 257};
  rf.trace_dims = {4, 257};
  rf.weights_dims = {4, 256};
  auto rop = rf.Build();
  ParsedWindowedRouterOp parsed;
  const char* reason = nullptr;
  EXPECT_TRUE(ParseNvidiaWindowedRouterSelectOp(rop, &parsed, &reason, true));
  EXPECT_EQ(parsed.params.num_experts, 100000);
  EXPECT_EQ(parsed.params.window_size, 256);
  EXPECT_EQ(parsed.params.rows, 4);
}

TEST(WindowedMoeOpTest, RejectsUnsupportedForm) {
  // max_active_experts != 0 -> unsupported_form.
  {
    RouterFixture rf;
    rf.params.max_active_experts = 4;
    auto rop = rf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(
        ParseNvidiaWindowedRouterSelectOp(rop, nullptr, &reason, true));
    EXPECT_STREQ(reason, "unsupported_form");
  }
  // activation_quant == dynamic_int8 -> unsupported_form.
  {
    MoeOpFixture mf;
    mf.params.activation_quant = WindowedMoeParams::kDynamicInt8;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "unsupported_form");
  }
  // Mismatched z_in / z_out element types -> unsupported_form.
  {
    MoeOpFixture mf;
    mf.z_in_dtype = kLiteRtElementTypeFloat16;
    mf.z_out_dtype = kLiteRtElementTypeFloat32;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "unsupported_form");
  }
  // Non-constant bank (produced by an op) -> unsupported_form.
  {
    MoeOpFixture mf;
    mf.bank_is_op_output = true;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "unsupported_form");
  }
}

TEST(WindowedMoeOpTest, RejectsBankNotStreamed) {
  // Missing from stream source table -> bank_not_streamed.
  {
    MoeOpFixture mf;
    mf.bank_in_stream_table = false;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "bank_not_streamed");
  }
  // Wrong packing in stream source table -> bank_not_streamed.
  {
    MoeOpFixture mf;
    mf.bank_packing = kMoeExpertRecordsPackingV1;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "bank_not_streamed");
  }
}

TEST(WindowedMoeOpTest, RejectsDims) {
  // Window > 256 -> dims.
  {
    RouterFixture rf;
    rf.params.num_experts = 300;
    rf.params.window_size = 257;
    rf.params.initial_window_ids.clear();
    rf.logits_dims = {1, 1, 300};
    rf.state_in_dims = {1, 258};
    rf.state_out_dims = {1, 258};
    rf.trace_dims = {1, 258};
    rf.weights_dims = {1, 257};
    auto rop = rf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(
        ParseNvidiaWindowedRouterSelectOp(rop, nullptr, &reason, true));
    EXPECT_STREQ(reason, "dims");
  }
  // Latent not multiple of 32 -> dims.
  {
    MoeOpFixture mf;
    mf.params.layout = ExpertRecordLayout::Canonical(64, 96, 48, 2, 1.5f);
    mf.z_in_dims = {1, 1, 48};
    mf.z_out_dims = {1, 1, 48};
    mf.bank_dims = {64, static_cast<int32_t>(mf.params.layout.record_stride)};
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "dims");
  }
  // Wrong bank length -> dims.
  {
    MoeOpFixture mf;
    mf.override_bank_length = mf.params.layout.bank_bytes() - 4096;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "dims");
  }
}

TEST(WindowedMoeOpTest, RejectsRows) {
  // Batch > 1 -> rows.
  {
    RouterFixture rf;
    rf.logits_dims = {2, 1, 64};
    auto rop = rf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(
        ParseNvidiaWindowedRouterSelectOp(rop, nullptr, &reason, true));
    EXPECT_STREQ(reason, "rows");
  }
  // Dynamic T (-1) -> rows.
  {
    MoeOpFixture mf;
    mf.z_in_dims = {1, -1, 64};
    mf.z_out_dims = {1, -1, 64};
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "rows");
  }
  // T > 4096 -> rows.
  {
    MoeOpFixture mf;
    mf.z_in_dims = {1, 4097, 64};
    mf.z_out_dims = {1, 4097, 64};
    mf.trace_dims = {4097, 9};
    mf.weights_dims = {4097, 8};
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, true));
    EXPECT_STREQ(reason, "rows");
  }
}

TEST(WindowedMoeOpTest, RejectsSwitchOff) {
  {
    RouterFixture rf;
    auto rop = rf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(
        ParseNvidiaWindowedRouterSelectOp(rop, nullptr, &reason, false));
    EXPECT_STREQ(reason, "switch_off");
  }
  {
    MoeOpFixture mf;
    auto mop = mf.Build();
    const char* reason = nullptr;
    EXPECT_FALSE(ParseNvidiaWindowedMoeOp(mop, &mf.stream_sources, nullptr,
                                          &reason, false));
    EXPECT_STREQ(reason, "switch_off");
  }
}

TEST(WindowedMoeOpTest, BuildsStreamSourceMapFromCTable) {
  LiteRtWeightStreamSource src{};
  src.abi_header.struct_size = sizeof(src);
  src.abi_header.major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  src.abi_header.minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  src.external_buffer_id = 42;
  src.model_buffer_id = 9;
  src.packing = kExpertRecordsPackingV1;
  src.group_name = "bank";
  src.length = 65536;
  src.path = "";

  LiteRtWeightStreamSources table{};
  table.abi_header.struct_size = sizeof(table);
  table.abi_header.major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  table.abi_header.minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  table.num_sources = 1;
  table.source_struct_size = sizeof(src);
  table.sources = &src;

  const auto map = BuildWindowedMoeStreamSourceMap(&table);
  ASSERT_EQ(map.size(), 1u);
  const auto it = map.find(9);
  ASSERT_NE(it, map.end());
  EXPECT_EQ(it->second.external_buffer_id, 42u);
  EXPECT_EQ(it->second.length, 65536u);
  EXPECT_EQ(it->second.packing, kExpertRecordsPackingV1);
}

TEST(WindowedMoeOpTest, RejectsTruncatedStreamSourceTableAndEntries) {
  // Tightly heap-allocated 8-byte header must not over-read past abi_header.
  auto truncated_table = std::make_unique<LiteRtAbiHeader>();
  truncated_table->struct_size = sizeof(LiteRtAbiHeader);
  truncated_table->major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  truncated_table->minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  EXPECT_TRUE(BuildWindowedMoeStreamSourceMap(
                  reinterpret_cast<const LiteRtWeightStreamSources*>(
                      truncated_table.get()))
                  .empty());

  // Undersized source_struct_size must not read past the entry header.
  auto truncated_entry = std::make_unique<LiteRtAbiHeader>();
  truncated_entry->struct_size = sizeof(LiteRtAbiHeader);
  truncated_entry->major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  truncated_entry->minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  LiteRtWeightStreamSources table{};
  table.abi_header.struct_size = sizeof(table);
  table.abi_header.major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  table.abi_header.minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  table.num_sources = 1;
  table.source_struct_size = sizeof(LiteRtAbiHeader);
  table.sources =
      reinterpret_cast<const LiteRtWeightStreamSource*>(truncated_entry.get());
  EXPECT_TRUE(BuildWindowedMoeStreamSourceMap(&table).empty());

  // Full table stride with truncated per-entry abi_header.struct_size is
  // skipped without reading fields beyond abi_header.
  LiteRtWeightStreamSource bad_src{};
  bad_src.abi_header.struct_size = sizeof(LiteRtAbiHeader);
  bad_src.abi_header.major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  bad_src.abi_header.minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  bad_src.external_buffer_id = 7;
  bad_src.model_buffer_id = 3;
  bad_src.packing = kExpertRecordsPackingV1;
  bad_src.length = 4096;
  table.source_struct_size = sizeof(LiteRtWeightStreamSource);
  table.sources = &bad_src;
  EXPECT_TRUE(BuildWindowedMoeStreamSourceMap(&table).empty());
}

}  // namespace
}  // namespace litert::nvidia
