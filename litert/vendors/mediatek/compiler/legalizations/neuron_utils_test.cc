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

#include "litert/vendors/mediatek/compiler/legalizations/neuron_utils.h"

#include <cstdint>

#include "neuron/api/NeuronAdapter.h"
#include <gtest/gtest.h>
#include "litert/vendors/mediatek/neuron_adapter_api.h"

namespace litert::mediatek {
namespace {

TEST(NeuronUtilsTest, IsPerChannelQuantizedTypeCoversQuant2) {
  EXPECT_TRUE(
      IsPerChannelQuantizedType(NEURON_EXT_TENSOR_QUANT2_SYMM_PER_CHANNEL));
  EXPECT_TRUE(IsPerChannelQuantizedType(
      NEURON_EXT_TENSOR_QUANT2_ASYMM_SIGNED_PER_CHANNEL));
  EXPECT_TRUE(
      IsPerChannelQuantizedType(NEURON_EXT_TENSOR_QUANT4_SYMM_PER_CHANNEL));
  EXPECT_TRUE(
      IsPerChannelQuantizedType(NEURON_EXT_TENSOR_QUANT4_ASYMM_PER_CHANNEL));
  EXPECT_TRUE(IsPerChannelQuantizedType(
      NEURON_TENSOR_QUANT4_ASYMM_SIGNED_PER_CHANNEL));
  EXPECT_TRUE(IsPerChannelQuantizedType(NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL));
  EXPECT_TRUE(
      IsPerChannelQuantizedType(NEURON_EXT_TENSOR_QUANT8_ASYMM_PER_CHANNEL));
  EXPECT_TRUE(IsPerChannelQuantizedType(
      NEURON_EXT_TENSOR_QUANT8_ASYMM_SIGNED_PER_CHANNEL));
  EXPECT_TRUE(
      IsPerChannelQuantizedType(NEURON_EXT_TENSOR_INT32_SYMM_PER_CHANNEL));

  EXPECT_FALSE(IsPerChannelQuantizedType(NEURON_EXT_TENSOR_QUANT2_SYMM));
  EXPECT_FALSE(
      IsPerChannelQuantizedType(NEURON_EXT_TENSOR_QUANT2_ASYMM_SIGNED));
  EXPECT_FALSE(IsPerChannelQuantizedType(NEURON_TENSOR_QUANT8_SYMM));
  EXPECT_FALSE(IsPerChannelQuantizedType(NEURON_TENSOR_FLOAT32));
}

TEST(NeuronUtilsTest, IsQuantizedTypeCoversQuant2) {
  for (NeuronTensorType q2_type : {
           NEURON_EXT_TENSOR_QUANT2_SYMM,
           NEURON_EXT_TENSOR_QUANT2_SYMM_PER_CHANNEL,
           NEURON_EXT_TENSOR_QUANT2_ASYMM_SIGNED,
           NEURON_EXT_TENSOR_QUANT2_ASYMM_SIGNED_PER_CHANNEL,
       }) {
    auto res = IsQuantizedType(q2_type);
    ASSERT_TRUE(res.HasValue()) << "type=" << q2_type;
    EXPECT_TRUE(*res) << "type=" << q2_type;
  }

  auto float_type = IsQuantizedType(NEURON_TENSOR_FLOAT32);
  ASSERT_TRUE(float_type.HasValue());
  EXPECT_FALSE(*float_type);
}

TEST(NeuronUtilsTest, GetNeuronDataSizeSupportedAndUnsupportedTypes) {
  auto expect_size = [](NeuronTensorType type, uint32_t expected_bytes) {
    auto size = GetNeuronDataSize(type);
    ASSERT_TRUE(size.HasValue()) << "type=" << type;
    EXPECT_EQ(*size, expected_bytes) << "type=" << type;
  };

  expect_size(NEURON_EXT_TENSOR_INT64, 8);
  expect_size(NEURON_EXT_TENSOR_UINT64, 8);

  expect_size(NEURON_FLOAT32, 4);
  expect_size(NEURON_TENSOR_FLOAT32, 4);
  expect_size(NEURON_INT32, 4);
  expect_size(NEURON_TENSOR_INT32, 4);
  expect_size(NEURON_UINT32, 4);
  expect_size(NEURON_EXT_TENSOR_UINT32, 4);
  expect_size(NEURON_EXT_TENSOR_INT32_SYMM_PER_CHANNEL, 4);

  expect_size(NEURON_FLOAT16, 2);
  expect_size(NEURON_TENSOR_FLOAT16, 2);
  expect_size(NEURON_TENSOR_QUANT16_SYMM, 2);
  expect_size(NEURON_TENSOR_QUANT16_ASYMM, 2);
  expect_size(NEURON_EXT_TENSOR_QUANT16_ASYMM_SIGNED, 2);

  expect_size(NEURON_BOOL, 1);
  expect_size(NEURON_TENSOR_BOOL8, 1);
  expect_size(NEURON_TENSOR_QUANT8_ASYMM, 1);
  expect_size(NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 1);
  expect_size(NEURON_EXT_TENSOR_QUANT4_SYMM, 1);
  expect_size(NEURON_EXT_TENSOR_QUANT2_SYMM, 1);
  expect_size(NEURON_EXT_TENSOR_QUANT2_SYMM_PER_CHANNEL, 1);
  expect_size(NEURON_EXT_TENSOR_QUANT2_ASYMM_SIGNED, 1);
  expect_size(NEURON_EXT_TENSOR_QUANT2_ASYMM_SIGNED_PER_CHANNEL, 1);

  EXPECT_FALSE(GetNeuronDataSize(NEURON_MODEL).HasValue());
  EXPECT_FALSE(GetNeuronDataSize(NEURON_EXT_TENSOR_RAW).HasValue());
}

}  // namespace
}  // namespace litert::mediatek
