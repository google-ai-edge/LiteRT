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

// What the plugins of odml.gdp3_block, odml.wide_residual_read and
// odml.wide_residual_write decide on the host: their fields, their types and
// the launches they resolve from their tensors. Needs neither TensorRT nor a
// GPU: only the plugins' headers.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/gdp3_plugin.h"
#include "litert/vendors/nvidia/compiler/wide_residual_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/gdp3_block.h"
#include "litert/vendors/nvidia/trtllm/wide_residual.h"

namespace litert::nvidia {
namespace {

using nvinfer1::DataType;

uint32_t Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

nvinfer1::Dims Dims(std::initializer_list<int64_t> sizes) {
  nvinfer1::Dims dims{};
  dims.nbDims = static_cast<int32_t>(sizes.size());
  int i = 0;
  for (const int64_t size : sizes) dims.d[i++] = size;
  return dims;
}

nvinfer1::PluginTensorDesc Desc(DataType type, const nvinfer1::Dims& dims) {
  nvinfer1::PluginTensorDesc desc{};
  desc.dims = dims;
  desc.type = type;
  desc.format = nvinfer1::TensorFormat::kLINEAR;
  desc.scale = -1.0f;
  return desc;
}

// A collection over `values` under `names`.
template <size_t kCount>
struct FieldSet {
  FieldSet(const std::array<const char*, kCount>& names,
           const std::array<int32_t, kCount>& field_values)
      : values(field_values) {
    for (size_t i = 0; i < kCount; ++i) {
      fields[i] = {names[i], &values[i], nvinfer1::PluginFieldType::kINT32, 1};
    }
    collection = {static_cast<int32_t>(kCount), fields.data()};
  }
  std::array<int32_t, kCount> values;
  std::array<nvinfer1::PluginField, kCount> fields;
  nvinfer1::PluginFieldCollection collection;
};

// ---------------------------------------------------------------------------
// odml.gdp3_block
// ---------------------------------------------------------------------------

Gdp3PluginParams Gdp3Params(bool has_valid_len = false) {
  Gdp3PluginParams params;
  params.heads = 24;
  params.key_dim = 128;
  params.value_dim = 64;
  params.householder = 3;
  params.has_valid_len = has_valid_len;
  return params;
}

// The inputs of the contract for `batch` rows of `tokens`.
std::vector<nvinfer1::PluginTensorDesc> Gdp3Inputs(const Gdp3PluginParams& p,
                                                   int64_t batch,
                                                   int64_t tokens,
                                                   DataType act) {
  const int64_t h = p.heads, dk = p.key_dim, dv = p.value_dim;
  const int64_t r = p.householder;
  std::vector<nvinfer1::PluginTensorDesc> in = {
      Desc(act, Dims({batch, tokens, h * (dk + r * (dk + dv))})),
      Desc(act, Dims({batch, tokens, h})),
      Desc(act, Dims({batch, tokens, r * h})),
      Desc(act, Dims({batch, tokens, h * dv})),
      Desc(DataType::kFLOAT, Dims({h})),
      Desc(DataType::kFLOAT, Dims({h})),
      Desc(DataType::kFLOAT, Dims({h * dv})),
      Desc(DataType::kFLOAT, Dims({batch, h, dv, dk})),
  };
  if (p.has_valid_len) in.push_back(Desc(DataType::kINT32, Dims({1})));
  return in;
}

bool Gdp3Resolves(const Gdp3PluginParams& p,
                  const std::vector<nvinfer1::PluginTensorDesc>& in,
                  LiteRtNvidiaGdp3Params* launch = nullptr) {
  LiteRtNvidiaGdp3Params local;
  return Gdp3PluginResolve(p, in.data(), static_cast<int32_t>(in.size()),
                           launch != nullptr ? launch : &local);
}

TEST(Gdp3PluginHostTest, NameAndFieldNames) {
  EXPECT_STREQ(kGdp3PluginName, "LiteRtNvidiaGdp3Block");
  const std::array<const char*, 8> names = {
      "heads",       "key_dim",      "value_dim",      "householder",
      "l2_eps_bits", "rms_eps_bits", "decay_min_bits", "has_valid_len"};
  for (size_t i = 0; i < names.size(); ++i) {
    EXPECT_STREQ(kGdp3PluginFieldNames[i], names[i]);
  }
}

TEST(Gdp3PluginHostTest, FieldsRoundTripBitForBit) {
  for (const bool has_valid_len : {false, true}) {
    Gdp3PluginParams params = Gdp3Params(has_valid_len);
    params.l2_eps = 1.25e-7f;
    params.rms_eps = 3.5e-5f;
    params.decay_min = -0.5f;
    const std::array<int32_t, 8> values = Gdp3PluginToFields(params);
    EXPECT_EQ(values[0], 24);
    EXPECT_EQ(values[1], 128);
    EXPECT_EQ(values[2], 64);
    EXPECT_EQ(values[3], 3);
    EXPECT_EQ(static_cast<uint32_t>(values[4]), Bits(1.25e-7f));
    EXPECT_EQ(static_cast<uint32_t>(values[5]), Bits(3.5e-5f));
    EXPECT_EQ(static_cast<uint32_t>(values[6]), Bits(-0.5f));
    EXPECT_EQ(values[7], has_valid_len ? 1 : 0);

    FieldSet<8> set(kGdp3PluginFieldNames, values);
    Gdp3PluginParams read;
    ASSERT_TRUE(Gdp3PluginFromFields(&set.collection, &read));
    EXPECT_EQ(read.heads, params.heads);
    EXPECT_EQ(read.key_dim, params.key_dim);
    EXPECT_EQ(read.value_dim, params.value_dim);
    EXPECT_EQ(read.householder, params.householder);
    EXPECT_EQ(Bits(read.l2_eps), Bits(params.l2_eps));
    EXPECT_EQ(Bits(read.rms_eps), Bits(params.rms_eps));
    EXPECT_EQ(Bits(read.decay_min), Bits(params.decay_min));
    EXPECT_EQ(read.has_valid_len, has_valid_len);
    EXPECT_EQ(Gdp3PluginToFields(read), values);
  }
  // Any bits survive, a NaN's payload and a negative zero included.
  std::array<int32_t, 8> odd = {
      7,          64, 32, 8, 0x7fc01234, static_cast<int32_t>(0x80000000u),
      0x00000001, 1};
  FieldSet<8> set(kGdp3PluginFieldNames, odd);
  Gdp3PluginParams read;
  ASSERT_TRUE(Gdp3PluginFromFields(&set.collection, &read));
  EXPECT_EQ(Gdp3PluginToFields(read), odd);
}

TEST(Gdp3PluginHostTest, FieldsInAnyOrderAmongOthers) {
  const std::array<int32_t, 8> values = Gdp3PluginToFields(Gdp3Params(true));
  int32_t reversed[8];
  nvinfer1::PluginField fields[9];
  int32_t other = 99;
  fields[0] = {"something_else", &other, nvinfer1::PluginFieldType::kINT32, 1};
  for (int i = 0; i < 8; ++i) {
    reversed[i] = values[7 - i];
    fields[1 + i] = {kGdp3PluginFieldNames[7 - i], &reversed[i],
                     nvinfer1::PluginFieldType::kINT32, 1};
  }
  const nvinfer1::PluginFieldCollection collection = {9, fields};
  Gdp3PluginParams read;
  ASSERT_TRUE(Gdp3PluginFromFields(&collection, &read));
  EXPECT_EQ(Gdp3PluginToFields(read), values);
}

TEST(Gdp3PluginHostTest, MissingOrMistypedFieldsRefuse) {
  const std::array<int32_t, 8> values = Gdp3PluginToFields(Gdp3Params());
  Gdp3PluginParams read;
  EXPECT_FALSE(Gdp3PluginFromFields(nullptr, &read));
  {
    FieldSet<8> set(kGdp3PluginFieldNames, values);
    EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, nullptr));
    set.collection.fields = nullptr;
    EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
  }
  {
    const nvinfer1::PluginFieldCollection empty = {0, nullptr};
    EXPECT_FALSE(Gdp3PluginFromFields(&empty, &read));
  }
  for (int i = 0; i < 8; ++i) {
    SCOPED_TRACE(kGdp3PluginFieldNames[i]);
    {
      // Missing: under another name.
      FieldSet<8> set(kGdp3PluginFieldNames, values);
      set.fields[i].name = "renamed";
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
    }
    {
      // Missing: the collection ends before it.
      FieldSet<8> set(kGdp3PluginFieldNames, values);
      std::swap(set.fields[i], set.fields[7]);
      set.collection.nbFields = 7;
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
    }
    {
      FieldSet<8> set(kGdp3PluginFieldNames, values);
      set.fields[i].type = nvinfer1::PluginFieldType::kFLOAT32;
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
    }
    {
      FieldSet<8> set(kGdp3PluginFieldNames, values);
      set.fields[i].length = 2;
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
      set.fields[i].length = 0;
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
    }
    {
      FieldSet<8> set(kGdp3PluginFieldNames, values);
      set.fields[i].data = nullptr;
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
    }
    {
      // Twice.
      FieldSet<8> set(kGdp3PluginFieldNames, values);
      set.fields[(i + 1) % 8].name = kGdp3PluginFieldNames[i];
      EXPECT_FALSE(Gdp3PluginFromFields(&set.collection, &read));
    }
  }
}

TEST(Gdp3PluginHostTest, NumInputs) {
  EXPECT_EQ(Gdp3PluginNumInputs(Gdp3Params(false)), 8);
  EXPECT_EQ(Gdp3PluginNumInputs(Gdp3Params(true)), 9);
}

TEST(Gdp3PluginHostTest, OutputTypesFollowTheActivations) {
  for (const bool has_valid_len : {false, true}) {
    const Gdp3PluginParams params = Gdp3Params(has_valid_len);
    const int32_t n = Gdp3PluginNumInputs(params);
    for (const DataType act :
         {DataType::kFLOAT, DataType::kHALF, DataType::kBF16}) {
      DataType in[9] = {act,
                        act,
                        act,
                        act,
                        DataType::kFLOAT,
                        DataType::kFLOAT,
                        DataType::kFLOAT,
                        DataType::kFLOAT,
                        DataType::kINT32};
      DataType out[2] = {DataType::kINT8, DataType::kINT8};
      ASSERT_TRUE(Gdp3PluginOutputTypes(params, in, n, out, 2));
      EXPECT_EQ(out[0], act);
      EXPECT_EQ(out[1], DataType::kFLOAT);

      // Wrong counts.
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, in, n - 1, out, 2));
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, in, n + 1, out, 2));
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, in, n, out, 1));
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, in, n, out, 3));
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, nullptr, n, out, 2));
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, in, n, nullptr, 2));
      // Mixed activations.
      for (int i = 1; i < 4; ++i) {
        DataType mixed[9];
        std::copy(in, in + 9, mixed);
        mixed[i] = act == DataType::kBF16 ? DataType::kHALF : DataType::kBF16;
        EXPECT_FALSE(Gdp3PluginOutputTypes(params, mixed, n, out, 2)) << i;
      }
      // Constants and the state are FP32, the valid length INT32.
      for (int i = 4; i < n; ++i) {
        DataType bad[9];
        std::copy(in, in + 9, bad);
        bad[i] = DataType::kHALF;
        EXPECT_FALSE(Gdp3PluginOutputTypes(params, bad, n, out, 2)) << i;
      }
    }
    for (const DataType bad : {DataType::kINT8, DataType::kINT32,
                               DataType::kBOOL, DataType::kINT64}) {
      DataType in[9] = {bad,
                        bad,
                        bad,
                        bad,
                        DataType::kFLOAT,
                        DataType::kFLOAT,
                        DataType::kFLOAT,
                        DataType::kFLOAT,
                        DataType::kINT32};
      DataType out[2];
      EXPECT_FALSE(Gdp3PluginOutputTypes(params, in, n, out, 2));
    }
  }
}

TEST(Gdp3PluginHostTest, ResolvesTheContractShapes) {
  for (const bool has_valid_len : {false, true}) {
    Gdp3PluginParams params = Gdp3Params(has_valid_len);
    params.l2_eps = 2e-6f;
    params.rms_eps = 3e-5f;
    params.decay_min = 0.001f;
    for (const int64_t batch : {1, 2}) {
      for (const int64_t tokens : {1, 2, 128, 512, 1024}) {
        const struct {
          DataType type;
          int32_t act;
        } types[] = {{DataType::kFLOAT, kLiteRtNvidiaGdp3Float32},
                     {DataType::kHALF, kLiteRtNvidiaGdp3Float16},
                     {DataType::kBF16, kLiteRtNvidiaGdp3BFloat16}};
        for (const auto& type : types) {
          LiteRtNvidiaGdp3Params launch{};
          ASSERT_TRUE(Gdp3Resolves(
              params, Gdp3Inputs(params, batch, tokens, type.type), &launch))
              << batch << " " << tokens;
          EXPECT_EQ(launch.batch, batch);
          EXPECT_EQ(launch.tokens, tokens);
          EXPECT_EQ(launch.heads, 24);
          EXPECT_EQ(launch.key_dim, 128);
          EXPECT_EQ(launch.value_dim, 64);
          EXPECT_EQ(launch.householder, 3);
          EXPECT_EQ(launch.act_type, type.act);
          EXPECT_EQ(launch.l2_eps, 2e-6f);
          EXPECT_EQ(launch.rms_eps, 3e-5f);
          EXPECT_EQ(launch.decay_min, 0.001f);
          EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&launch));
          EXPECT_EQ(LiteRtNvidiaGdp3WorkspaceBytes(&launch), 0u);
        }
      }
    }
  }
  // Every key and value size, and the ends of the update range.
  for (const int key_dim : {64, 128, 256}) {
    for (const int value_dim : {32, 64, 128}) {
      for (const int householder : {1, 8}) {
        Gdp3PluginParams params = Gdp3Params();
        params.heads = 3;
        params.key_dim = key_dim;
        params.value_dim = value_dim;
        params.householder = householder;
        EXPECT_TRUE(
            Gdp3Resolves(params, Gdp3Inputs(params, 2, 7, DataType::kBF16)))
            << key_dim << " " << value_dim << " " << householder;
      }
    }
  }
  // The constants in any rank of the right size; the valid length a scalar.
  {
    const Gdp3PluginParams params = Gdp3Params(true);
    auto in = Gdp3Inputs(params, 2, 128, DataType::kFLOAT);
    in[4].dims = Dims({1, 24});
    in[5].dims = Dims({24, 1});
    in[6].dims = Dims({24, 64});
    in[8].dims = Dims({});
    EXPECT_TRUE(Gdp3Resolves(params, in));
    in[8].dims = Dims({1, 1});
    EXPECT_TRUE(Gdp3Resolves(params, in));
  }
}

TEST(Gdp3PluginHostTest, ResolveRefusesEverythingElse) {
  const Gdp3PluginParams params = Gdp3Params(true);
  const auto good = Gdp3Inputs(params, 2, 128, DataType::kBF16);
  ASSERT_TRUE(Gdp3Resolves(params, good));
  LiteRtNvidiaGdp3Params launch;
  EXPECT_FALSE(Gdp3PluginResolve(params, nullptr, 9, &launch));
  EXPECT_FALSE(Gdp3PluginResolve(params, good.data(), 9, nullptr));

  // The input count: without the valid length, or with one too many.
  EXPECT_FALSE(Gdp3PluginResolve(params, good.data(), 8, &launch));
  {
    auto in = good;
    in.push_back(in.back());
    EXPECT_FALSE(Gdp3Resolves(params, in));
    EXPECT_FALSE(Gdp3Resolves(Gdp3Params(false),
                              Gdp3Inputs(params, 2, 128, DataType::kBF16)));
  }
  // A wrong rank, input by input.
  for (size_t i = 0; i < 8; ++i) {
    auto in = good;
    in[i].dims.d[in[i].dims.nbDims] = 1;
    ++in[i].dims.nbDims;
    // An extra dim of 1 keeps the size of a constant: any rank is theirs.
    EXPECT_EQ(Gdp3Resolves(params, in), i >= 4 && i <= 6) << i;
    in = good;
    --in[i].dims.nbDims;
    EXPECT_FALSE(Gdp3Resolves(params, in)) << i;
  }
  {
    auto in = good;
    in[8].dims = Dims({2});
    EXPECT_FALSE(Gdp3Resolves(params, in));
  }
  // A wrong dim, dim by dim.
  for (size_t i = 0; i < 8; ++i) {
    for (int d = 0; d < good[i].dims.nbDims; ++d) {
      for (const int64_t delta : {-1, 1}) {
        auto in = good;
        in[i].dims.d[d] += delta;
        EXPECT_FALSE(Gdp3Resolves(params, in)) << i << " " << d << " " << delta;
      }
      auto in = good;
      in[i].dims.d[d] = -1;  // a runtime dim
      EXPECT_FALSE(Gdp3Resolves(params, in)) << i << " " << d;
      in[i].dims.d[d] = 0;
      EXPECT_FALSE(Gdp3Resolves(params, in)) << i << " " << d;
    }
  }
  // A wrong type, input by input: mixed activations included.
  for (size_t i = 0; i < 9; ++i) {
    for (const DataType type :
         {DataType::kFLOAT, DataType::kHALF, DataType::kBF16, DataType::kINT32,
          DataType::kINT8}) {
      if (type == good[i].type) continue;
      auto in = good;
      in[i].type = type;
      EXPECT_FALSE(Gdp3Resolves(params, in))
          << i << " " << static_cast<int>(type);
    }
  }
  {
    auto in = good;
    for (int i = 0; i < 4; ++i) in[i].type = DataType::kINT8;
    EXPECT_FALSE(Gdp3Resolves(params, in));
  }
  // A wrong format, input by input.
  for (size_t i = 0; i < 9; ++i) {
    auto in = good;
    in[i].format = nvinfer1::TensorFormat::kCHW4;
    EXPECT_FALSE(Gdp3Resolves(params, in)) << i;
  }
  // Fields the kernel does not take, over tensors that match them.
  const auto refuses = [](void (*change)(Gdp3PluginParams*)) {
    Gdp3PluginParams p = Gdp3Params(true);
    change(&p);
    if (p.heads < 1 || p.key_dim < 1 || p.value_dim < 1 || p.householder < 1) {
      Gdp3PluginParams shapes = Gdp3Params(true);
      return !Gdp3Resolves(p, Gdp3Inputs(shapes, 2, 4, DataType::kFLOAT));
    }
    return !Gdp3Resolves(p, Gdp3Inputs(p, 2, 4, DataType::kFLOAT));
  };
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->heads = 0; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->heads = 65536; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->key_dim = 96; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->key_dim = 0; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->value_dim = 48; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->value_dim = -64; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->householder = 9; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->householder = 0; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) { p->l2_eps = -1.0f; }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) {
    p->rms_eps = std::numeric_limits<float>::quiet_NaN();
  }));
  EXPECT_TRUE(refuses([](Gdp3PluginParams* p) {
    p->decay_min = std::numeric_limits<float>::infinity();
  }));
  // More rows than a launch takes.
  EXPECT_FALSE(
      Gdp3Resolves(Gdp3Params(false),
                   Gdp3Inputs(Gdp3Params(false), 65536, 1, DataType::kFLOAT)));
}

// ---------------------------------------------------------------------------
// odml.wide_residual_read
// ---------------------------------------------------------------------------

WideResidualReadPluginParams ReadParams(int32_t streams = 3,
                                        int32_t dim = 3072) {
  WideResidualReadPluginParams params;
  params.streams = streams;
  params.dim = dim;
  params.eps = 2e-5f;
  for (int s = 0; s < 8; ++s) params.read_w[s] = 0.125f * (s + 1);
  return params;
}

std::vector<nvinfer1::PluginTensorDesc> ReadInputs(
    const WideResidualReadPluginParams& p, int64_t batch, int64_t tokens,
    DataType act) {
  return {Desc(act, Dims({batch, tokens, p.streams, p.dim})),
          Desc(DataType::kFLOAT, Dims({p.dim}))};
}

bool ReadResolves(const WideResidualReadPluginParams& p,
                  const std::vector<nvinfer1::PluginTensorDesc>& in,
                  LiteRtNvidiaWideResidualParams* launch = nullptr) {
  LiteRtNvidiaWideResidualParams local;
  return WideResidualReadPluginResolve(p, in.data(),
                                       static_cast<int32_t>(in.size()),
                                       launch != nullptr ? launch : &local);
}

TEST(WideResidualReadPluginHostTest, NameAndFieldNames) {
  EXPECT_STREQ(kWideResidualReadPluginName, "LiteRtNvidiaWideResidualRead");
  const std::array<const char*, 11> names = {
      "streams",      "dim",          "eps_bits",     "read_w0_bits",
      "read_w1_bits", "read_w2_bits", "read_w3_bits", "read_w4_bits",
      "read_w5_bits", "read_w6_bits", "read_w7_bits"};
  for (size_t i = 0; i < names.size(); ++i) {
    EXPECT_STREQ(kWideResidualReadPluginFieldNames[i], names[i]);
  }
}

TEST(WideResidualReadPluginHostTest, FieldsRoundTripBitForBit) {
  const WideResidualReadPluginParams params = ReadParams();
  const std::array<int32_t, 11> values = WideResidualReadPluginToFields(params);
  EXPECT_EQ(values[0], 3);
  EXPECT_EQ(values[1], 3072);
  EXPECT_EQ(static_cast<uint32_t>(values[2]), Bits(2e-5f));
  for (int s = 0; s < 8; ++s) {
    EXPECT_EQ(static_cast<uint32_t>(values[3 + s]), Bits(0.125f * (s + 1)));
  }
  FieldSet<11> set(kWideResidualReadPluginFieldNames, values);
  WideResidualReadPluginParams read;
  ASSERT_TRUE(WideResidualReadPluginFromFields(&set.collection, &read));
  EXPECT_EQ(read.streams, 3);
  EXPECT_EQ(read.dim, 3072);
  EXPECT_EQ(Bits(read.eps), Bits(params.eps));
  for (int s = 0; s < 8; ++s) {
    EXPECT_EQ(Bits(read.read_w[s]), Bits(params.read_w[s]));
  }
  EXPECT_EQ(WideResidualReadPluginToFields(read), values);
  // Any bits survive.
  std::array<int32_t, 11> odd = {
      8,  4, 0x7fc01234, static_cast<int32_t>(0x80000000u),
      1,  2, 3,          static_cast<int32_t>(0xff800000u),
      -1, 0, 7};
  FieldSet<11> odd_set(kWideResidualReadPluginFieldNames, odd);
  ASSERT_TRUE(WideResidualReadPluginFromFields(&odd_set.collection, &read));
  EXPECT_EQ(WideResidualReadPluginToFields(read), odd);
}

TEST(WideResidualReadPluginHostTest, MissingOrMistypedFieldsRefuse) {
  const std::array<int32_t, 11> values =
      WideResidualReadPluginToFields(ReadParams());
  WideResidualReadPluginParams read;
  EXPECT_FALSE(WideResidualReadPluginFromFields(nullptr, &read));
  {
    FieldSet<11> set(kWideResidualReadPluginFieldNames, values);
    EXPECT_FALSE(WideResidualReadPluginFromFields(&set.collection, nullptr));
    set.collection.fields = nullptr;
    EXPECT_FALSE(WideResidualReadPluginFromFields(&set.collection, &read));
  }
  for (int i = 0; i < 11; ++i) {
    SCOPED_TRACE(kWideResidualReadPluginFieldNames[i]);
    FieldSet<11> missing(kWideResidualReadPluginFieldNames, values);
    missing.fields[i].name = "renamed";
    EXPECT_FALSE(WideResidualReadPluginFromFields(&missing.collection, &read));
    FieldSet<11> typed(kWideResidualReadPluginFieldNames, values);
    typed.fields[i].type = nvinfer1::PluginFieldType::kFLOAT32;
    EXPECT_FALSE(WideResidualReadPluginFromFields(&typed.collection, &read));
    FieldSet<11> length(kWideResidualReadPluginFieldNames, values);
    length.fields[i].length = 2;
    EXPECT_FALSE(WideResidualReadPluginFromFields(&length.collection, &read));
    FieldSet<11> null_data(kWideResidualReadPluginFieldNames, values);
    null_data.fields[i].data = nullptr;
    EXPECT_FALSE(
        WideResidualReadPluginFromFields(&null_data.collection, &read));
    FieldSet<11> twice(kWideResidualReadPluginFieldNames, values);
    twice.fields[(i + 1) % 11].name = kWideResidualReadPluginFieldNames[i];
    EXPECT_FALSE(WideResidualReadPluginFromFields(&twice.collection, &read));
  }
}

TEST(WideResidualReadPluginHostTest, OutputTypeFollowsTheStreams) {
  const WideResidualReadPluginParams params = ReadParams();
  EXPECT_EQ(WideResidualReadPluginNumInputs(params), 2);
  for (const DataType act :
       {DataType::kFLOAT, DataType::kHALF, DataType::kBF16}) {
    const DataType in[2] = {act, DataType::kFLOAT};
    DataType out = DataType::kINT8;
    ASSERT_TRUE(WideResidualReadPluginOutputTypes(params, in, 2, &out, 1));
    EXPECT_EQ(out, act);
    EXPECT_FALSE(WideResidualReadPluginOutputTypes(params, in, 1, &out, 1));
    EXPECT_FALSE(WideResidualReadPluginOutputTypes(params, in, 3, &out, 1));
    EXPECT_FALSE(WideResidualReadPluginOutputTypes(params, in, 2, &out, 2));
    EXPECT_FALSE(
        WideResidualReadPluginOutputTypes(params, nullptr, 2, &out, 1));
    EXPECT_FALSE(WideResidualReadPluginOutputTypes(params, in, 2, nullptr, 1));
    // The norm weights are FP32 whatever the streams.
    const DataType half_norm[2] = {act, DataType::kHALF};
    EXPECT_FALSE(
        WideResidualReadPluginOutputTypes(params, half_norm, 2, &out, 1));
  }
  for (const DataType bad : {DataType::kINT8, DataType::kINT32}) {
    const DataType in[2] = {bad, DataType::kFLOAT};
    DataType out;
    EXPECT_FALSE(WideResidualReadPluginOutputTypes(params, in, 2, &out, 1));
  }
}

TEST(WideResidualReadPluginHostTest, ResolvesTheContractShapes) {
  const WideResidualReadPluginParams params = ReadParams();
  const struct {
    DataType type;
    int32_t act;
  } types[] = {{DataType::kFLOAT, kLiteRtNvidiaWideResidualFloat32},
               {DataType::kHALF, kLiteRtNvidiaWideResidualFloat16},
               {DataType::kBF16, kLiteRtNvidiaWideResidualBFloat16}};
  for (const int64_t batch : {1, 2}) {
    for (const int64_t tokens : {1, 2, 128, 512, 1024}) {
      for (const auto& type : types) {
        LiteRtNvidiaWideResidualParams launch{};
        ASSERT_TRUE(ReadResolves(
            params, ReadInputs(params, batch, tokens, type.type), &launch));
        EXPECT_EQ(launch.rows, batch * tokens);
        EXPECT_EQ(launch.streams, 3);
        EXPECT_EQ(launch.dim, 3072);
        EXPECT_EQ(launch.act_type, type.act);
        EXPECT_EQ(launch.eps, 2e-5f);
        for (int s = 0; s < 8; ++s) {
          EXPECT_EQ(launch.w0[s], params.read_w[s]);
          EXPECT_EQ(launch.w1[s], 0.0f);
        }
        EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&launch));
      }
    }
  }
  // Every stream count; one row dim or three; norm weights of any rank.
  for (int32_t streams = 1; streams <= 8; ++streams) {
    const WideResidualReadPluginParams p = ReadParams(streams, 64);
    EXPECT_TRUE(ReadResolves(p, ReadInputs(p, 2, 3, DataType::kBF16)));
    LiteRtNvidiaWideResidualParams launch{};
    EXPECT_TRUE(ReadResolves(p,
                             {Desc(DataType::kHALF, Dims({7, streams, 64})),
                              Desc(DataType::kFLOAT, Dims({1, 1, 64}))},
                             &launch));
    EXPECT_EQ(launch.rows, 7);
    EXPECT_TRUE(
        ReadResolves(p,
                     {Desc(DataType::kHALF, Dims({2, 3, 5, streams, 64})),
                      Desc(DataType::kFLOAT, Dims({64}))},
                     &launch));
    EXPECT_EQ(launch.rows, 30);
  }
}

TEST(WideResidualReadPluginHostTest, ResolveRefusesEverythingElse) {
  const WideResidualReadPluginParams params = ReadParams();
  const auto good = ReadInputs(params, 2, 128, DataType::kBF16);
  ASSERT_TRUE(ReadResolves(params, good));
  LiteRtNvidiaWideResidualParams launch;
  EXPECT_FALSE(WideResidualReadPluginResolve(params, nullptr, 2, &launch));
  EXPECT_FALSE(WideResidualReadPluginResolve(params, good.data(), 2, nullptr));
  EXPECT_FALSE(WideResidualReadPluginResolve(params, good.data(), 1, &launch));
  EXPECT_FALSE(WideResidualReadPluginResolve(params, good.data(), 3, &launch));
  // The rank: streams without a row dim, norm weights without a dim.
  EXPECT_FALSE(
      ReadResolves(params, {Desc(DataType::kBF16, Dims({3, 3072})), good[1]}));
  EXPECT_FALSE(
      ReadResolves(params, {good[0], Desc(DataType::kFLOAT, Dims({}))}));
  // A wrong dim, dim by dim.
  for (int d = 0; d < 4; ++d) {
    for (const int64_t bad : {int64_t{-1}, int64_t{0}}) {
      auto in = good;
      in[0].dims.d[d] = bad;
      EXPECT_FALSE(ReadResolves(params, in)) << d << " " << bad;
    }
  }
  for (const int d : {2, 3}) {
    auto in = good;
    in[0].dims.d[d] += 4;
    EXPECT_FALSE(ReadResolves(params, in)) << d;
  }
  {
    auto in = good;
    in[1].dims.d[0] = 3068;
    EXPECT_FALSE(ReadResolves(params, in));
  }
  // A wrong type or format.
  for (const DataType type : {DataType::kINT8, DataType::kINT32}) {
    auto in = good;
    in[0].type = type;
    EXPECT_FALSE(ReadResolves(params, in));
  }
  for (const DataType type :
       {DataType::kHALF, DataType::kBF16, DataType::kINT32}) {
    auto in = good;
    in[1].type = type;
    EXPECT_FALSE(ReadResolves(params, in));
  }
  for (int i = 0; i < 2; ++i) {
    auto in = good;
    in[i].format = nvinfer1::TensorFormat::kCHW4;
    EXPECT_FALSE(ReadResolves(params, in)) << i;
  }
  // Fields the kernel does not take, over tensors that match them.
  for (const int32_t streams : {0, 9, -1}) {
    WideResidualReadPluginParams p = ReadParams(streams, 64);
    EXPECT_FALSE(ReadResolves(
        p, {Desc(DataType::kFLOAT, Dims({2, 4, streams, 64})), good[1]}));
  }
  for (const int32_t dim : {0, 2, 6, 3073, 65540}) {
    WideResidualReadPluginParams p = ReadParams(3, dim);
    EXPECT_FALSE(ReadResolves(p, ReadInputs(p, 2, 4, DataType::kFLOAT))) << dim;
  }
  {
    WideResidualReadPluginParams p = ReadParams();
    p.eps = -1.0f;
    EXPECT_FALSE(ReadResolves(p, good));
    p = ReadParams();
    p.read_w[2] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(ReadResolves(p, good));
    // A weight past the last stream does not count.
    p = ReadParams();
    p.read_w[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(ReadResolves(p, good));
  }
}

// ---------------------------------------------------------------------------
// odml.wide_residual_write
// ---------------------------------------------------------------------------

WideResidualWritePluginParams WriteParams(int32_t streams = 3,
                                          int32_t dim = 3072) {
  WideResidualWritePluginParams params;
  params.streams = streams;
  params.dim = dim;
  for (int s = 0; s < 8; ++s) {
    params.ret_w[s] = 1.0f - 0.0625f * s;
    params.write_w[s] = 0.25f * (s + 1);
  }
  return params;
}

std::vector<nvinfer1::PluginTensorDesc> WriteInputs(
    const WideResidualWritePluginParams& p, int64_t batch, int64_t tokens,
    DataType act) {
  return {Desc(act, Dims({batch, tokens, p.streams, p.dim})),
          Desc(act, Dims({batch, tokens, p.dim}))};
}

bool WriteResolves(const WideResidualWritePluginParams& p,
                   const std::vector<nvinfer1::PluginTensorDesc>& in,
                   LiteRtNvidiaWideResidualParams* launch = nullptr) {
  LiteRtNvidiaWideResidualParams local;
  return WideResidualWritePluginResolve(p, in.data(),
                                        static_cast<int32_t>(in.size()),
                                        launch != nullptr ? launch : &local);
}

TEST(WideResidualWritePluginHostTest, NameAndFieldNames) {
  EXPECT_STREQ(kWideResidualWritePluginName, "LiteRtNvidiaWideResidualWrite");
  const std::array<const char*, 18> names = {
      "streams",       "dim",           "ret_w0_bits",   "ret_w1_bits",
      "ret_w2_bits",   "ret_w3_bits",   "ret_w4_bits",   "ret_w5_bits",
      "ret_w6_bits",   "ret_w7_bits",   "write_w0_bits", "write_w1_bits",
      "write_w2_bits", "write_w3_bits", "write_w4_bits", "write_w5_bits",
      "write_w6_bits", "write_w7_bits"};
  for (size_t i = 0; i < names.size(); ++i) {
    EXPECT_STREQ(kWideResidualWritePluginFieldNames[i], names[i]);
  }
}

TEST(WideResidualWritePluginHostTest, FieldsRoundTripBitForBit) {
  const WideResidualWritePluginParams params = WriteParams();
  const std::array<int32_t, 18> values =
      WideResidualWritePluginToFields(params);
  EXPECT_EQ(values[0], 3);
  EXPECT_EQ(values[1], 3072);
  for (int s = 0; s < 8; ++s) {
    EXPECT_EQ(static_cast<uint32_t>(values[2 + s]), Bits(params.ret_w[s]));
    EXPECT_EQ(static_cast<uint32_t>(values[10 + s]), Bits(params.write_w[s]));
  }
  FieldSet<18> set(kWideResidualWritePluginFieldNames, values);
  WideResidualWritePluginParams read;
  ASSERT_TRUE(WideResidualWritePluginFromFields(&set.collection, &read));
  EXPECT_EQ(read.streams, 3);
  EXPECT_EQ(read.dim, 3072);
  for (int s = 0; s < 8; ++s) {
    EXPECT_EQ(Bits(read.ret_w[s]), Bits(params.ret_w[s]));
    EXPECT_EQ(Bits(read.write_w[s]), Bits(params.write_w[s]));
  }
  EXPECT_EQ(WideResidualWritePluginToFields(read), values);
  // Any bits survive.
  std::array<int32_t, 18> odd{};
  for (int i = 0; i < 18; ++i) {
    odd[i] = static_cast<int32_t>(0x9e3779b9u * static_cast<uint32_t>(i + 1));
  }
  FieldSet<18> odd_set(kWideResidualWritePluginFieldNames, odd);
  ASSERT_TRUE(WideResidualWritePluginFromFields(&odd_set.collection, &read));
  EXPECT_EQ(WideResidualWritePluginToFields(read), odd);
}

TEST(WideResidualWritePluginHostTest, MissingOrMistypedFieldsRefuse) {
  const std::array<int32_t, 18> values =
      WideResidualWritePluginToFields(WriteParams());
  WideResidualWritePluginParams read;
  EXPECT_FALSE(WideResidualWritePluginFromFields(nullptr, &read));
  {
    FieldSet<18> set(kWideResidualWritePluginFieldNames, values);
    EXPECT_FALSE(WideResidualWritePluginFromFields(&set.collection, nullptr));
    set.collection.fields = nullptr;
    EXPECT_FALSE(WideResidualWritePluginFromFields(&set.collection, &read));
  }
  for (int i = 0; i < 18; ++i) {
    SCOPED_TRACE(kWideResidualWritePluginFieldNames[i]);
    FieldSet<18> missing(kWideResidualWritePluginFieldNames, values);
    missing.fields[i].name = "renamed";
    EXPECT_FALSE(WideResidualWritePluginFromFields(&missing.collection, &read));
    FieldSet<18> typed(kWideResidualWritePluginFieldNames, values);
    typed.fields[i].type = nvinfer1::PluginFieldType::kFLOAT32;
    EXPECT_FALSE(WideResidualWritePluginFromFields(&typed.collection, &read));
    FieldSet<18> length(kWideResidualWritePluginFieldNames, values);
    length.fields[i].length = 2;
    EXPECT_FALSE(WideResidualWritePluginFromFields(&length.collection, &read));
    FieldSet<18> null_data(kWideResidualWritePluginFieldNames, values);
    null_data.fields[i].data = nullptr;
    EXPECT_FALSE(
        WideResidualWritePluginFromFields(&null_data.collection, &read));
    FieldSet<18> twice(kWideResidualWritePluginFieldNames, values);
    twice.fields[(i + 1) % 18].name = kWideResidualWritePluginFieldNames[i];
    EXPECT_FALSE(WideResidualWritePluginFromFields(&twice.collection, &read));
  }
}

TEST(WideResidualWritePluginHostTest, OutputTypeFollowsTheStreams) {
  const WideResidualWritePluginParams params = WriteParams();
  EXPECT_EQ(WideResidualWritePluginNumInputs(params), 2);
  for (const DataType act :
       {DataType::kFLOAT, DataType::kHALF, DataType::kBF16}) {
    const DataType in[2] = {act, act};
    DataType out = DataType::kINT8;
    ASSERT_TRUE(WideResidualWritePluginOutputTypes(params, in, 2, &out, 1));
    EXPECT_EQ(out, act);
    EXPECT_FALSE(WideResidualWritePluginOutputTypes(params, in, 1, &out, 1));
    EXPECT_FALSE(WideResidualWritePluginOutputTypes(params, in, 3, &out, 1));
    EXPECT_FALSE(WideResidualWritePluginOutputTypes(params, in, 2, &out, 2));
    EXPECT_FALSE(
        WideResidualWritePluginOutputTypes(params, nullptr, 2, &out, 1));
    EXPECT_FALSE(WideResidualWritePluginOutputTypes(params, in, 2, nullptr, 1));
    // Mixed activations.
    const DataType mixed[2] = {
        act, act == DataType::kBF16 ? DataType::kHALF : DataType::kBF16};
    EXPECT_FALSE(WideResidualWritePluginOutputTypes(params, mixed, 2, &out, 1));
  }
  const DataType bad[2] = {DataType::kINT8, DataType::kINT8};
  DataType out;
  EXPECT_FALSE(WideResidualWritePluginOutputTypes(params, bad, 2, &out, 1));
}

TEST(WideResidualWritePluginHostTest, ResolvesTheContractShapes) {
  const WideResidualWritePluginParams params = WriteParams();
  const struct {
    DataType type;
    int32_t act;
  } types[] = {{DataType::kFLOAT, kLiteRtNvidiaWideResidualFloat32},
               {DataType::kHALF, kLiteRtNvidiaWideResidualFloat16},
               {DataType::kBF16, kLiteRtNvidiaWideResidualBFloat16}};
  for (const int64_t batch : {1, 2}) {
    for (const int64_t tokens : {1, 2, 128, 512, 1024}) {
      for (const auto& type : types) {
        LiteRtNvidiaWideResidualParams launch{};
        ASSERT_TRUE(WriteResolves(
            params, WriteInputs(params, batch, tokens, type.type), &launch));
        EXPECT_EQ(launch.rows, batch * tokens);
        EXPECT_EQ(launch.streams, 3);
        EXPECT_EQ(launch.dim, 3072);
        EXPECT_EQ(launch.act_type, type.act);
        for (int s = 0; s < 8; ++s) {
          EXPECT_EQ(launch.w0[s], params.ret_w[s]);
          EXPECT_EQ(launch.w1[s], params.write_w[s]);
        }
        EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&launch));
      }
    }
  }
  for (int32_t streams = 1; streams <= 8; ++streams) {
    const WideResidualWritePluginParams p = WriteParams(streams, 64);
    EXPECT_TRUE(WriteResolves(p, WriteInputs(p, 2, 3, DataType::kBF16)));
    LiteRtNvidiaWideResidualParams launch{};
    EXPECT_TRUE(WriteResolves(p,
                              {Desc(DataType::kHALF, Dims({7, streams, 64})),
                               Desc(DataType::kHALF, Dims({7, 64}))},
                              &launch));
    EXPECT_EQ(launch.rows, 7);
  }
}

TEST(WideResidualWritePluginHostTest, ResolveRefusesEverythingElse) {
  const WideResidualWritePluginParams params = WriteParams();
  const auto good = WriteInputs(params, 2, 128, DataType::kBF16);
  ASSERT_TRUE(WriteResolves(params, good));
  LiteRtNvidiaWideResidualParams launch;
  EXPECT_FALSE(WideResidualWritePluginResolve(params, nullptr, 2, &launch));
  EXPECT_FALSE(WideResidualWritePluginResolve(params, good.data(), 2, nullptr));
  EXPECT_FALSE(WideResidualWritePluginResolve(params, good.data(), 1, &launch));
  EXPECT_FALSE(WideResidualWritePluginResolve(params, good.data(), 3, &launch));
  // The rank: an update with a stream dim, or without the row dims.
  EXPECT_FALSE(WriteResolves(params, {good[0], good[0]}));
  EXPECT_FALSE(
      WriteResolves(params, {good[0], Desc(DataType::kBF16, Dims({3072}))}));
  EXPECT_FALSE(WriteResolves(params, {Desc(DataType::kBF16, Dims({3, 3072})),
                                      Desc(DataType::kBF16, Dims({3072}))}));
  // A wrong dim, dim by dim: the update follows the streams' rows.
  for (int i = 0; i < 2; ++i) {
    for (int d = 0; d < good[i].dims.nbDims; ++d) {
      for (const int64_t delta : {int64_t{-4}, int64_t{4}}) {
        auto in = good;
        in[i].dims.d[d] += delta;
        EXPECT_FALSE(WriteResolves(params, in)) << i << " " << d;
      }
      auto in = good;
      in[i].dims.d[d] = -1;
      EXPECT_FALSE(WriteResolves(params, in)) << i << " " << d;
    }
  }
  // A wrong type, mixed activations included, or a wrong format.
  for (int i = 0; i < 2; ++i) {
    for (const DataType type :
         {DataType::kFLOAT, DataType::kHALF, DataType::kINT8}) {
      auto in = good;
      in[i].type = type;
      EXPECT_FALSE(WriteResolves(params, in)) << i;
    }
    auto in = good;
    in[i].format = nvinfer1::TensorFormat::kCHW4;
    EXPECT_FALSE(WriteResolves(params, in)) << i;
  }
  // Fields the kernel does not take, over tensors that match them.
  for (const int32_t dim : {0, 2, 6, 3073, 65540}) {
    WideResidualWritePluginParams p = WriteParams(3, dim);
    EXPECT_FALSE(WriteResolves(p, WriteInputs(p, 2, 4, DataType::kFLOAT)))
        << dim;
  }
  for (const int32_t streams : {0, 9}) {
    WideResidualWritePluginParams p = WriteParams(streams, 64);
    EXPECT_FALSE(
        WriteResolves(p, {Desc(DataType::kFLOAT, Dims({2, 4, streams, 64})),
                          Desc(DataType::kFLOAT, Dims({2, 4, 64}))}));
  }
  {
    WideResidualWritePluginParams p = WriteParams();
    p.ret_w[0] = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(WriteResolves(p, good));
    p = WriteParams();
    p.write_w[2] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(WriteResolves(p, good));
    p = WriteParams();
    p.write_w[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(WriteResolves(p, good));
  }
}

}  // namespace
}  // namespace litert::nvidia
