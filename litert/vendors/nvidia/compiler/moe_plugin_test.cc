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

#include "litert/vendors/nvidia/compiler/moe_plugin.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "litert/vendors/nvidia/upload_buffer.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"

namespace litert::nvidia {
namespace {

// The scalar conversions the loader's results are held to.
float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = (bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1f;
  const uint32_t mantissa = bits & 0x3ff;
  uint32_t word;
  if (exponent == 0) {
    if (mantissa == 0) {
      word = sign;
    } else {
      int shift = 0;
      uint32_t m = mantissa;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        ++shift;
      }
      word = sign | ((127 - 15 - shift + 1) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exponent == 0x1f) {
    word = sign | 0x7f800000u | (mantissa << 13);
  } else {
    word = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 112;
  uint32_t mantissa = bits & 0x7fffffu;
  if (((bits >> 23) & 0xff) == 0xff) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mantissa != 0 ? 0x200u : 0));
  }
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    const int shift = 14 - exponent;
    uint32_t half = mantissa >> shift;
    const uint32_t remainder = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half & 1u))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (half & 1u))) {
    ++half;
  }
  return static_cast<uint16_t>(sign | half);
}

struct Random {
  uint64_t state;
  uint64_t Next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
  void Fill(std::vector<uint8_t>* bytes) {
    size_t at = 0;
    for (; at + 8 <= bytes->size(); at += 8) {
      const uint64_t word = Next();
      std::memcpy(bytes->data() + at, &word, 8);
    }
    for (; at < bytes->size(); ++at)
      (*bytes)[at] = static_cast<uint8_t>(Next());
  }
};

struct Shape {
  int experts;
  int model_dim;
  int hidden_dim;
  int dense_hidden;
  int scale_type;  // the experts', the router's and the dense rows': 0 FP32
  // The input columns to a scale of the experts: a multiple of the 32 that
  // the kernels read, and that the router and the dense rows have.
  int scale_block = 32;
};

// Block scales as a model file holds them, FP32 or FP16: ordinary positive
// scales, and among them rows of zeros and rows of arbitrary bit patterns
// (denormals, infinities, NaNs, negative values) unless `odd_rows` is off.
std::vector<uint8_t> MakeScales(size_t rows, size_t blocks, int scale_type,
                                Random* random, bool odd_rows) {
  const size_t width = scale_type == 0 ? 4 : 2;
  std::vector<uint8_t> bytes(rows * blocks * width);
  for (size_t r = 0; r < rows; ++r) {
    const int kind = !odd_rows ? 0 : r % 53 == 7 ? 1 : r % 61 == 11 ? 2 : 0;
    for (size_t b = 0; b < blocks; ++b) {
      uint8_t* out = bytes.data() + (r * blocks + b) * width;
      const uint64_t bits = random->Next();
      if (scale_type == 0) {
        float value =
            1e-3f + 0.05f * static_cast<float>(bits >> 40) / 16777216.0f;
        if (kind == 1) value = 0.0f;
        if (kind == 2) {
          const uint32_t raw = static_cast<uint32_t>(bits);
          std::memcpy(&value, &raw, 4);
        }
        std::memcpy(out, &value, 4);
      } else {
        // FP16 in [2^-10, 2^-4) for ordinary rows.
        uint16_t half = static_cast<uint16_t>(0x1400u + (bits >> 40) % 0x1800u);
        if (kind == 1) half = 0;
        if (kind == 2) half = static_cast<uint16_t>(bits);
        std::memcpy(out, &half, 2);
      }
    }
  }
  return bytes;
}

// The scales as the arena holds them when they are not compact: FP16.
std::vector<uint8_t> AsHalves(const std::vector<uint8_t>& file,
                              int scale_type) {
  if (scale_type != 0) return file;
  std::vector<uint8_t> halves(file.size() / 2);
  for (size_t v = 0; v < file.size() / 4; ++v) {
    float value;
    std::memcpy(&value, file.data() + v * 4, 4);
    const uint16_t half = FloatToHalfBits(value);
    std::memcpy(halves.data() + v * 2, &half, 2);
  }
  return halves;
}

// Block scales as the kernels read them, one per 32 columns: every scale of
// `file` for each of the `repeat` blocks it covers.
std::vector<uint8_t> Repeated(const std::vector<uint8_t>& file, int scale_type,
                              size_t repeat) {
  if (repeat == 1) return file;
  const size_t width = scale_type == 0 ? 4 : 2;
  std::vector<uint8_t> blocks(file.size() * repeat);
  for (size_t s = 0; s < file.size() / width; ++s) {
    for (size_t b = 0; b < repeat; ++b) {
      std::memcpy(blocks.data() + (s * repeat + b) * width,
                  file.data() + s * width, width);
    }
  }
  return blocks;
}

// A layer of a model file and what its arena has to hold.
struct Layer {
  MoeExpertSource source;
  Shape shape;
  std::vector<uint8_t> gate, up, down;
  std::vector<uint8_t> gate_fractions, up_fractions, down_fractions;
  std::vector<uint16_t> gate_max, up_max, down_max;
  std::vector<uint8_t> router, router_scales;
  std::vector<uint8_t> dense_gate_up, dense_gate_up_scales;
  std::vector<uint8_t> dense_down, dense_down_scales;
};

// The compact form of a piece of block scales: per row the FP16 maximum and
// a byte per block.
void Compact(const std::vector<uint8_t>& file, size_t rows, size_t blocks,
             int scale_type, std::vector<uint8_t>* fractions,
             std::vector<uint16_t>* maxima) {
  fractions->resize(rows * blocks);
  maxima->resize(rows);
  std::vector<float> row(blocks);
  for (size_t r = 0; r < rows; ++r) {
    for (size_t b = 0; b < blocks; ++b) {
      if (scale_type == 0) {
        std::memcpy(&row[b], file.data() + (r * blocks + b) * 4, 4);
      } else {
        uint16_t half;
        std::memcpy(&half, file.data() + (r * blocks + b) * 2, 2);
        row[b] = HalfBitsToFloat(half);
      }
    }
    LiteRtNvidiaCompactScaleRow(row.data(), static_cast<int32_t>(blocks),
                                fractions->data() + r * blocks,
                                maxima->data() + r);
  }
}

// Writes a model file of `count` layers of `shape`, their pieces apart from
// each other and out of order.
std::vector<Layer> WriteModel(const std::string& path, const Shape& shape,
                              int count, uint64_t seed, bool odd_rows = true) {
  Random random{seed};
  const size_t gate_rows =
      static_cast<size_t>(shape.hidden_dim) * shape.experts;
  const size_t down_rows = static_cast<size_t>(shape.model_dim) * shape.experts;
  const size_t model_blocks = shape.model_dim / 32;
  const size_t hidden_blocks = shape.hidden_dim / 32;
  const size_t dense_blocks = shape.dense_hidden / 32;
  // The kernels' blocks to a scale of the experts.
  const size_t repeat = shape.scale_block / 32;
  const size_t dense = shape.dense_hidden;
  std::vector<Layer> layers(count);
  std::FILE* file = std::fopen(path.c_str(), "wb");
  EXPECT_NE(file, nullptr);
  if (file == nullptr) return {};
  uint64_t offset = 0;
  std::vector<uint8_t> padding;
  const auto write = [&](const std::vector<uint8_t>& bytes, Layer* layer,
                         int piece) {
    padding.assign(1 + random.Next() % 4099, 0xa5);
    std::fwrite(padding.data(), 1, padding.size(), file);
    offset += padding.size();
    layer->source.offsets[piece] = offset;
    layer->source.sizes[piece] = bytes.size();
    std::fwrite(bytes.data(), 1, bytes.size(), file);
    offset += bytes.size();
  };
  for (Layer& layer : layers) {
    layer.shape = shape;
    layer.source.model_path = path;
    layer.source.scale_type = shape.scale_type;
    layer.source.router_scale_type = shape.scale_type;
    layer.source.dense_scale_type = shape.scale_type;
    layer.source.dense_hidden = shape.dense_hidden;
    layer.gate.resize(gate_rows * shape.model_dim / 2);
    layer.up.resize(layer.gate.size());
    layer.down.resize(down_rows * shape.hidden_dim / 2);
    layer.router.resize(static_cast<size_t>(shape.experts) * shape.model_dim /
                        2);
    std::vector<uint8_t> dense_gate(dense * shape.model_dim / 2);
    std::vector<uint8_t> dense_up(dense_gate.size());
    layer.dense_down.resize(static_cast<size_t>(shape.model_dim) * dense / 2);
    for (auto* bytes : {&layer.gate, &layer.up, &layer.down, &layer.router,
                        &dense_gate, &dense_up, &layer.dense_down}) {
      random.Fill(bytes);
    }
    const auto gate_s = MakeScales(gate_rows, model_blocks / repeat,
                                   shape.scale_type, &random, odd_rows);
    const auto up_s = MakeScales(gate_rows, model_blocks / repeat,
                                 shape.scale_type, &random, odd_rows);
    const auto down_s = MakeScales(down_rows, hidden_blocks / repeat,
                                   shape.scale_type, &random, odd_rows);
    const auto router_s = MakeScales(shape.experts, model_blocks,
                                     shape.scale_type, &random, odd_rows);
    const auto dense_gate_s =
        MakeScales(dense, model_blocks, shape.scale_type, &random, odd_rows);
    const auto dense_up_s =
        MakeScales(dense, model_blocks, shape.scale_type, &random, odd_rows);
    const auto dense_down_s = MakeScales(shape.model_dim, dense_blocks,
                                         shape.scale_type, &random, odd_rows);
    // Out of the pieces' order, as a model file may hold them.
    write(layer.down, &layer, 2);
    write(dense_up_s, &layer, 11);
    write(gate_s, &layer, 3);
    write(layer.gate, &layer, 0);
    write(router_s, &layer, 7);
    write(dense_gate, &layer, 8);
    write(down_s, &layer, 5);
    write(layer.up, &layer, 1);
    write(layer.dense_down, &layer, 12);
    write(up_s, &layer, 4);
    write(layer.router, &layer, 6);
    write(dense_gate_s, &layer, 10);
    write(dense_up, &layer, 9);
    write(dense_down_s, &layer, 13);
    Compact(Repeated(gate_s, shape.scale_type, repeat), gate_rows, model_blocks,
            shape.scale_type, &layer.gate_fractions, &layer.gate_max);
    Compact(Repeated(up_s, shape.scale_type, repeat), gate_rows, model_blocks,
            shape.scale_type, &layer.up_fractions, &layer.up_max);
    Compact(Repeated(down_s, shape.scale_type, repeat), down_rows,
            hidden_blocks, shape.scale_type, &layer.down_fractions,
            &layer.down_max);
    layer.router_scales = AsHalves(router_s, shape.scale_type);
    layer.dense_gate_up = dense_gate;
    layer.dense_gate_up.insert(layer.dense_gate_up.end(), dense_up.begin(),
                               dense_up.end());
    layer.dense_gate_up_scales = AsHalves(dense_gate_s, shape.scale_type);
    const auto up_halves = AsHalves(dense_up_s, shape.scale_type);
    layer.dense_gate_up_scales.insert(layer.dense_gate_up_scales.end(),
                                      up_halves.begin(), up_halves.end());
    layer.dense_down_scales = AsHalves(dense_down_s, shape.scale_type);
  }
  padding.assign(777, 0xa5);
  std::fwrite(padding.data(), 1, padding.size(), file);
  offset += padding.size();
  EXPECT_EQ(std::fclose(file), 0);
  for (Layer& layer : layers) layer.source.model_size = offset;
  return layers;
}

std::unique_ptr<nvinfer1::IPluginV3> MakePlugin(const Layer& layer) {
  return std::unique_ptr<nvinfer1::IPluginV3>(CreateMoePlugin(
      layer.shape.experts, /*top_k=*/2, layer.shape.model_dim,
      layer.shape.hidden_dim, /*gate=*/1, layer.source, /*routed=*/true,
      /*norm_eps=*/1e-6f, /*router_multiplier=*/1.0f, /*block=*/true,
      /*dense_gate=*/1, /*residual_multiplier=*/1.0f));
}

// The plugin as an engine being deserialized creates it.
std::unique_ptr<nvinfer1::IPluginV3> Deserialize(const Layer& layer) {
  const auto built = MakePlugin(layer);
  if (built == nullptr) return nullptr;
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  if (creator == nullptr) return nullptr;
  auto* core = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      built->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  return std::unique_ptr<nvinfer1::IPluginV3>(creator->createPlugin(
      "moe", core->getFieldsToSerialize(), nvinfer1::TensorRTPhase::kRUNTIME));
}

// The plugin attached to an execution context: its arena is loaded.
std::unique_ptr<nvinfer1::IPluginV3> Attach(nvinfer1::IPluginV3* plugin) {
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  return std::unique_ptr<nvinfer1::IPluginV3>(
      runtime->attachToContext(nullptr));
}

// The rows of an expert piece as an arena holds them: in the model's order
// (row channel * experts + expert) or expert by expert.
template <typename T>
std::vector<T> ArenaOrder(const std::vector<T>& model, size_t experts,
                          size_t channels, bool expert_major) {
  if (!expert_major) return model;
  const size_t row = model.size() / (experts * channels);
  std::vector<T> arena(model.size());
  for (size_t c = 0; c < channels; ++c) {
    for (size_t e = 0; e < experts; ++e) {
      std::copy_n(model.begin() + (c * experts + e) * row, row,
                  arena.begin() + (e * channels + c) * row);
    }
  }
  return arena;
}

void ExpectBytes(const void* arena, const void* expected, size_t bytes,
                 const char* what) {
  SCOPED_TRACE(what);
  ASSERT_NE(arena, nullptr);
  std::vector<uint8_t> actual(bytes);
  ASSERT_EQ(cudaMemcpy(actual.data(), arena, bytes, cudaMemcpyDefault),
            cudaSuccess);
  if (std::memcmp(actual.data(), expected, bytes) == 0) return;
  const auto* want = static_cast<const uint8_t*>(expected);
  size_t first = 0;
  while (actual[first] == want[first]) ++first;
  ADD_FAILURE() << "differs from byte " << first << " of " << bytes << ": "
                << static_cast<int>(actual[first]) << " for "
                << static_cast<int>(want[first]);
}

void ExpectArenaPieces(const Layer& layer, const LiteRtNvidiaMoeArena& arena,
                       bool on_device, bool expect_device,
                       bool expect_expert_major) {
  SCOPED_TRACE(::testing::Message()
               << "experts at " << layer.source.offsets[0]);
  EXPECT_EQ(on_device, expect_device);
  EXPECT_EQ(arena.host_memory != 0, !expect_device);
  EXPECT_EQ(arena.compact_scales, 1);
  EXPECT_EQ(arena.expert_major != 0, expect_expert_major);
  const size_t experts = layer.shape.experts;
  const size_t hidden = layer.shape.hidden_dim;
  const size_t model = layer.shape.model_dim;
  const bool by_expert = arena.expert_major != 0;
  const auto expect_rows = [&](const void* pointer, const auto& rows,
                               size_t channels, const char* what) {
    const auto expected = ArenaOrder(rows, experts, channels, by_expert);
    ExpectBytes(pointer, expected.data(), expected.size() * sizeof(expected[0]),
                what);
  };
  expect_rows(arena.gate, layer.gate, hidden, "gate");
  expect_rows(arena.up, layer.up, hidden, "up");
  expect_rows(arena.down, layer.down, model, "down");
  expect_rows(arena.gate_scales, layer.gate_fractions, hidden,
              "gate fractions");
  expect_rows(arena.up_scales, layer.up_fractions, hidden, "up fractions");
  expect_rows(arena.down_scales, layer.down_fractions, model, "down fractions");
  expect_rows(arena.gate_scale_max, layer.gate_max, hidden, "gate maxima");
  expect_rows(arena.up_scale_max, layer.up_max, hidden, "up maxima");
  expect_rows(arena.down_scale_max, layer.down_max, model, "down maxima");
  ExpectBytes(arena.router, layer.router.data(), layer.router.size(), "router");
  ExpectBytes(arena.router_scales, layer.router_scales.data(),
              layer.router_scales.size(), "router scales");
  ExpectBytes(arena.dense_gate_up, layer.dense_gate_up.data(),
              layer.dense_gate_up.size(), "dense gate and up");
  ExpectBytes(arena.dense_gate_up_scales, layer.dense_gate_up_scales.data(),
              layer.dense_gate_up_scales.size(), "dense gate and up scales");
  ExpectBytes(arena.dense_down, layer.dense_down.data(),
              layer.dense_down.size(), "dense down");
  ExpectBytes(arena.dense_down_scales, layer.dense_down_scales.data(),
              layer.dense_down_scales.size(), "dense down scales");
}

// The arena of `layer` holds what the scalar conversions make of the file.
void ExpectArena(const Layer& layer, bool expect_device,
                 bool expect_expert_major) {
  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  ASSERT_TRUE(LoadMoeArena(layer.source, layer.shape.experts,
                           layer.shape.model_dim, layer.shape.hidden_dim,
                           &arena, &on_device));
  ExpectArenaPieces(layer, arena, on_device, expect_device,
                    expect_expert_major);
}

size_t LoadedBytes() {
  size_t device = 0;
  size_t host = 0;
  MoeArenaBytes(&device, &host);
  return device + host;
}

// The parameter: LITERT_NVIDIA_MOE_EXPERT_MAJOR, empty for the default.
class MoePluginTest : public testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    SetMoeArenaLoadingEnabled(true);
    SetMoeFailDeviceAllocForTest(false);
    // Empty: the defaults.
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
    setenv("LITERT_NVIDIA_MOE_LOAD_THREADS", "", 1);
    setenv("LITERT_NVIDIA_MOE_EXPERT_MAJOR", GetParam(), 1);
    unsetenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB");
    unsetenv("LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS");
  }
  void TearDown() override {
    ClearAnnouncedMoeArenasForTest();
    SetMoeFailDeviceAllocForTest(false);
    unsetenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB");
    for (const std::string& path : paths_) std::remove(path.c_str());
  }
  // A file of this test and layout alone: arenas are kept by file.
  std::string Path(const std::string& name) {
    paths_.push_back(::testing::TempDir() + "/moe_" + name + "_" + GetParam() +
                     ".bin");
    return paths_.back();
  }
  bool ExpertMajor() const { return std::strcmp(GetParam(), "0") != 0; }

  std::vector<std::string> paths_;
};

INSTANTIATE_TEST_SUITE_P(Layouts, MoePluginTest, testing::Values("", "0", "1"));

// Gemma 4 26B-A4B's layer: every expert piece spans several staging buffers.
TEST_P(MoePluginTest, AttachLoadsTheBytesOfTheFile) {
  const std::vector<Layer> layers =
      WriteModel(Path("26b_layer"), {128, 2816, 704, 2112, 1}, 1, 1);
  ASSERT_EQ(layers.size(), 1u);
  const auto plugin = MakePlugin(layers[0]);
  ASSERT_NE(plugin, nullptr);
  const size_t before = LoadedBytes();
  const auto attached = Attach(plugin.get());
  ASSERT_NE(attached, nullptr);
  EXPECT_GT(LoadedBytes(), before);
  ExpectArena(layers[0], /*expect_device=*/true, ExpertMajor());
}

// The layers of a deserialized engine load together when the first of them
// is attached, by one thread or several, FP32 scales converted on the way.
TEST_P(MoePluginTest, AttachLoadsTheAnnouncedArenas) {
  int seed = 100;
  for (const char* threads : {"1", "3", "16"}) {
    SCOPED_TRACE(threads);
    setenv("LITERT_NVIDIA_MOE_LOAD_THREADS", threads, 1);
    const std::vector<Layer> layers =
        WriteModel(Path(std::string("layers_") + threads), {12, 256, 96, 64, 0},
                   7, ++seed);
    ASSERT_EQ(layers.size(), 7u);
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
    for (const Layer& layer : layers) {
      plugins.push_back(Deserialize(layer));
      ASSERT_NE(plugins.back(), nullptr);
    }
    const size_t before = LoadedBytes();
    const auto attached = Attach(plugins[0].get());
    ASSERT_NE(attached, nullptr);
    const size_t after = LoadedBytes();
    EXPECT_GT(after, before);
    for (const Layer& layer : layers) {
      ExpectArena(layer, /*expect_device=*/true, ExpertMajor());
    }
    // Checking them loaded nothing more.
    EXPECT_EQ(LoadedBytes(), after);
  }
}

// Arenas in page-locked host memory (a device short of memory) are filled
// in place.
TEST_P(MoePluginTest, LoadsHostArenas) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host", 1);
  for (const int scale_type : {0, 1}) {
    const std::vector<Layer> layers =
        WriteModel(Path("host_" + std::to_string(scale_type)),
                   {16, 704, 128, 96, scale_type}, 3, 7 + scale_type);
    ASSERT_EQ(layers.size(), 3u);
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
    for (const Layer& layer : layers) plugins.push_back(Deserialize(layer));
    for (const Layer& layer : layers) {
      ExpectArena(layer, /*expect_device=*/false, ExpertMajor());
    }
  }
}

// Automatic placement respects LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB: a huge
// reserve moves every arena to pinned host memory, while zero keeps them on
// the device.
TEST_P(MoePluginTest, AutomaticReservePlacesOnHostAndDevice) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  {
    setenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "1048576", 1);
    const std::vector<Layer> layers =
        WriteModel(Path("auto_reserve_host"), {16, 256, 96, 64, 0}, 3, 41);
    ASSERT_EQ(layers.size(), 3u);
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
    for (const Layer& layer : layers) {
      plugins.push_back(Deserialize(layer));
      ASSERT_NE(plugins.back(), nullptr);
    }
    for (const Layer& layer : layers) {
      ExpectArena(layer, /*expect_device=*/false, ExpertMajor());
    }
  }
  {
    setenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "0", 1);
    const std::vector<Layer> layers =
        WriteModel(Path("auto_reserve_device"), {16, 256, 96, 64, 0}, 2, 42);
    ASSERT_EQ(layers.size(), 2u);
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
    for (const Layer& layer : layers) {
      plugins.push_back(Deserialize(layer));
      ASSERT_NE(plugins.back(), nullptr);
    }
    for (const Layer& layer : layers) {
      ExpectArena(layer, /*expect_device=*/true, ExpertMajor());
    }
  }
}

// A failed device cudaMalloc falls back to pinned host memory instead of
// dropping the layer.
TEST_P(MoePluginTest, FailedDeviceAllocationFallsBackToHost) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  setenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "0", 1);
  struct ScopedFailDeviceAlloc {
    ScopedFailDeviceAlloc() { SetMoeFailDeviceAllocForTest(true); }
    ~ScopedFailDeviceAlloc() { SetMoeFailDeviceAllocForTest(false); }
  } fail_alloc;
  const std::vector<Layer> layers =
      WriteModel(Path("device_alloc_fallback"), {16, 256, 96, 64, 0}, 2, 43);
  ASSERT_EQ(layers.size(), 2u);
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
  for (const Layer& layer : layers) {
    plugins.push_back(Deserialize(layer));
    ASSERT_NE(plugins.back(), nullptr);
  }
  for (const Layer& layer : layers) {
    ExpectArena(layer, /*expect_device=*/false, ExpertMajor());
  }
}

// A failed cudaHostAlloc loads the arena into device memory, where the device
// has room for it, instead of dropping the layer.
TEST_P(MoePluginTest, HostAllocFailureFallsBackToDevice) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host", 1);
  struct ScopedFailHostAlloc {
    ScopedFailHostAlloc() { SetMoeFailHostAllocForTest(true); }
    ~ScopedFailHostAlloc() {
      SetMoeFailHostAllocForTest(false);
      SetMoeDeviceFreeBytesForTest(-1);
    }
  } fail_alloc;
  {
    const std::vector<Layer> layers =
        WriteModel(Path("host_alloc_fallback"), {16, 256, 96, 64, 0}, 2, 44);
    ASSERT_EQ(layers.size(), 2u);
    size_t device_before = 0;
    size_t host_before = 0;
    MoeArenaBytes(&device_before, &host_before);
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
    for (const Layer& layer : layers) {
      plugins.push_back(Deserialize(layer));
      ASSERT_NE(plugins.back(), nullptr);
    }
    for (const Layer& layer : layers) {
      ExpectArena(layer, /*expect_device=*/true, ExpertMajor());
    }
    size_t device_after = 0;
    size_t host_after = 0;
    MoeArenaBytes(&device_after, &host_after);
    EXPECT_EQ(host_after, host_before);
    EXPECT_GT(device_after, device_before);
  }
  {
    // Without the arena's bytes free over the 512 MiB headroom the layer
    // fails to load, as it did.
    const std::vector<Layer> layers =
        WriteModel(Path("host_alloc_no_room"), {16, 256, 96, 64, 0}, 1, 45);
    ASSERT_EQ(layers.size(), 1u);
    SetMoeDeviceFreeBytesForTest(int64_t{513} << 20);
    const std::unique_ptr<nvinfer1::IPluginV3> plugin = Deserialize(layers[0]);
    ASSERT_NE(plugin, nullptr);
    LiteRtNvidiaMoeArena arena{};
    bool on_device = false;
    EXPECT_FALSE(LoadMoeArena(layers[0].source, layers[0].shape.experts,
                              layers[0].shape.model_dim,
                              layers[0].shape.hidden_dim, &arena, &on_device));
    // With them free it loads into device memory.
    SetMoeDeviceFreeBytesForTest(int64_t{514} << 20);
    ExpectArena(layers[0], /*expect_device=*/true, ExpertMajor());
  }
}

// The loader's staging and working buffers in pageable host memory, as they
// are where the driver gives out no page-locked memory for them: the arenas
// hold the bytes of the file all the same, in device memory and in host
// memory.
TEST_P(MoePluginTest, LoadsArenasThroughPageableBuffers) {
  struct ScopedPageableBuffers {
    ScopedPageableBuffers() {
      setenv("LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS", "0", 1);
    }
    ~ScopedPageableBuffers() {
      unsetenv("LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS");
    }
  } pageable;
  {
    // Gemma 4 26B-A4B's layer: every expert piece spans several staging
    // buffers, which take turns.
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", "device", 1);
    const std::vector<Layer> layers = WriteModel(
        Path("pageable_26b_layer"), {128, 2816, 704, 2112, 1}, 1, 46);
    ASSERT_EQ(layers.size(), 1u);
    const std::unique_ptr<nvinfer1::IPluginV3> plugin = Deserialize(layers[0]);
    ASSERT_NE(plugin, nullptr);
    ExpectArena(layers[0], /*expect_device=*/true, ExpertMajor());
  }
  int seed = 47;
  for (const char* placement : {"device", "host"}) {
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", placement, 1);
    const bool on_device = std::strcmp(placement, "device") == 0;
    // FP32 scales are converted in the working buffers, FP16 ones are not.
    for (const int scale_type : {0, 1}) {
      SCOPED_TRACE(::testing::Message()
                   << placement << ", scale type " << scale_type);
      const std::vector<Layer> layers = WriteModel(
          Path(std::string("pageable_") + placement + "_" +
               std::to_string(scale_type)),
          {16, 704, 128, 96, scale_type}, 3, ++seed);
      ASSERT_EQ(layers.size(), 3u);
      std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
      for (const Layer& layer : layers) {
        plugins.push_back(Deserialize(layer));
        ASSERT_NE(plugins.back(), nullptr);
      }
      for (const Layer& layer : layers) {
        ExpectArena(layer, on_device, ExpertMajor());
      }
    }
  }
}

// A hosted arena keeps its router and dense pieces in device memory: the
// kernels are handed pointers into that copy, which holds the bytes of the
// file, and the experts stay in host memory.
TEST_P(MoePluginTest, BlockArenaHostedPinsRouterAndDense) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host", 1);
  struct ScopedPinDense {
    ~ScopedPinDense() { SetMoePinDenseOverrideForTest(-1); }
  } restore;
  for (const int pin : {1, 0}) {
    SCOPED_TRACE(::testing::Message() << "pin " << pin);
    SetMoePinDenseOverrideForTest(pin);
    const std::vector<Layer> layers =
        WriteModel(Path("pin_dense_" + std::to_string(pin)),
                   {16, 256, 96, 64, 0}, 2, 46 + pin);
    ASSERT_EQ(layers.size(), 2u);
    size_t device_before = 0;
    size_t host_before = 0;
    MoeArenaBytes(&device_before, &host_before);
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
    for (const Layer& layer : layers) {
      plugins.push_back(Deserialize(layer));
      ASSERT_NE(plugins.back(), nullptr);
    }
    for (const Layer& layer : layers) {
      // The pieces hold the file's bytes wherever the kernels read them.
      ExpectArena(layer, /*expect_device=*/false, ExpertMajor());
      LiteRtNvidiaMoeArena arena{};
      bool on_device = true;
      ASSERT_TRUE(LoadMoeArena(layer.source, layer.shape.experts,
                               layer.shape.model_dim, layer.shape.hidden_dim,
                               &arena, &on_device));
      MoeArenaOffloadInfo info;
      ASSERT_TRUE(GetMoeArenaOffloadInfoForTest(layer.source, &info));
      EXPECT_FALSE(info.on_device);
      const auto* pinned = static_cast<const uint8_t*>(info.pinned_memory);
      const auto in_pinned = [&](const void* pointer, size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(pointer);
        return pinned != nullptr && p >= pinned &&
               p + bytes <= pinned + info.pinned_bytes;
      };
      const std::pair<const void*, size_t> tail[] = {
          {arena.router, layer.router.size()},
          {arena.router_scales, layer.router_scales.size()},
          {arena.dense_gate_up, layer.dense_gate_up.size()},
          {arena.dense_gate_up_scales, layer.dense_gate_up_scales.size()},
          {arena.dense_down, layer.dense_down.size()},
          {arena.dense_down_scales, layer.dense_down_scales.size()},
      };
      size_t tail_bytes = 0;
      for (const auto& piece : tail) {
        ASSERT_NE(piece.first, nullptr);
        EXPECT_EQ(in_pinned(piece.first, piece.second), pin != 0);
        tail_bytes += piece.second;
      }
      // The experts are read in host memory either way.
      EXPECT_FALSE(in_pinned(arena.gate, 1));
      EXPECT_FALSE(in_pinned(arena.up, 1));
      EXPECT_FALSE(in_pinned(arena.down, 1));
      EXPECT_FALSE(in_pinned(arena.gate_scales, 1));
      EXPECT_FALSE(in_pinned(arena.down_scale_max, 1));
      if (pin != 0) {
        ASSERT_NE(info.pinned_memory, nullptr);
        // The pieces and the padding between them, and nothing of the experts.
        EXPECT_GE(info.pinned_bytes, tail_bytes);
        EXPECT_LT(info.pinned_bytes, tail_bytes + 8 * 256);
      } else {
        EXPECT_EQ(info.pinned_memory, nullptr);
        EXPECT_EQ(info.pinned_bytes, 0u);
      }
    }
    // The copy is not an arena: the accounting is that of two host arenas.
    size_t device_after = 0;
    size_t host_after = 0;
    MoeArenaBytes(&device_after, &host_after);
    EXPECT_EQ(device_after, device_before);
    EXPECT_GT(host_after, host_before);
  }
}

// Experts whose rows of one output channel are larger than the loader's
// staging buffers (1,024 experts of 4,112-byte rows: 4.2 MB) are loaded all
// the same, in the model's row order.
TEST_P(MoePluginTest, KeepsTheModelsOrderForChannelsLargerThanTheStaging) {
  if (std::strcmp(GetParam(), "1") != 0) {
    GTEST_SKIP() << "Runs once, with expert-major arenas asked for.";
  }
  const std::vector<Layer> layers =
      WriteModel(Path("wide_channels"), {1024, 8224, 32, 64, 1}, 1, 11);
  ASSERT_EQ(layers.size(), 1u);
  ExpectArena(layers[0], /*expect_device=*/true, /*expect_expert_major=*/false);
}

// Standalone LoadMoeArena() retains every arena it hands out even with no live
// plugin, and ClearAnnouncedMoeArenasForTest() releases them back to baseline.
TEST_P(MoePluginTest, LoadMoeArenaKeepsPiecesValidWithoutAPlugin) {
  ClearAnnouncedMoeArenasForTest();
  size_t dev_before = 0;
  size_t host_before = 0;
  MoeArenaBytes(&dev_before, &host_before);

  const std::vector<Layer> layers_a =
      WriteModel(Path("standalone_a"), {12, 256, 96, 64, 0}, 1, 801);
  const std::vector<Layer> layers_b =
      WriteModel(Path("standalone_b"), {12, 256, 96, 64, 1}, 1, 802);
  ASSERT_EQ(layers_a.size(), 1u);
  ASSERT_EQ(layers_b.size(), 1u);

  LiteRtNvidiaMoeArena pieces_a{};
  bool on_device_a = false;
  ASSERT_TRUE(LoadMoeArena(layers_a[0].source, layers_a[0].shape.experts,
                           layers_a[0].shape.model_dim,
                           layers_a[0].shape.hidden_dim, &pieces_a,
                           &on_device_a));

  LiteRtNvidiaMoeArena pieces_b{};
  bool on_device_b = false;
  ASSERT_TRUE(LoadMoeArena(layers_b[0].source, layers_b[0].shape.experts,
                           layers_b[0].shape.model_dim,
                           layers_b[0].shape.hidden_dim, &pieces_b,
                           &on_device_b));

  // Re-loading arena A reuses the same retained arena without adding bytes.
  const size_t loaded_after_two = LoadedBytes();
  EXPECT_GT(loaded_after_two, dev_before + host_before);
  LiteRtNvidiaMoeArena pieces_a_again{};
  bool on_device_a_again = false;
  ASSERT_TRUE(LoadMoeArena(layers_a[0].source, layers_a[0].shape.experts,
                           layers_a[0].shape.model_dim,
                           layers_a[0].shape.hidden_dim, &pieces_a_again,
                           &on_device_a_again));
  EXPECT_EQ(pieces_a_again.gate, pieces_a.gate);
  EXPECT_EQ(LoadedBytes(), loaded_after_two);

  // Both arenas' original pointers remain readable and match their files.
  ExpectArenaPieces(layers_a[0], pieces_a, on_device_a, /*expect_device=*/true,
                    ExpertMajor());
  ExpectArenaPieces(layers_b[0], pieces_b, on_device_b, /*expect_device=*/true,
                    ExpertMajor());

  ClearAnnouncedMoeArenasForTest();
  size_t dev_after = 0;
  size_t host_after = 0;
  MoeArenaBytes(&dev_after, &host_after);
  EXPECT_EQ(dev_after, dev_before);
  EXPECT_EQ(host_after, host_before);
}

// A file that is not the one the plan was built from is not loaded.
TEST_P(MoePluginTest, RejectsAFileOfAnotherSize) {
  std::vector<Layer> layers =
      WriteModel(Path("resized"), {12, 256, 96, 64, 1}, 1, 3);
  ASSERT_EQ(layers.size(), 1u);
  layers[0].source.model_size += 1;
  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  EXPECT_FALSE(LoadMoeArena(layers[0].source, 12, 256, 96, &arena, &on_device));
}

// Expert scales of blocks wider than the kernels' (a scale to 64 and to 128
// input columns): the arena holds each scale for every block of 32 that it
// covers, in device and in host memory, from FP32 and from FP16 scales.
TEST_P(MoePluginTest, RepeatsTheScalesOfWiderBlocks) {
  int seed = 300;
  for (const char* placement : {"", "host"}) {
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", placement, 1);
    for (const int block : {64, 128}) {
      for (const int scale_type : {0, 1}) {
        SCOPED_TRACE(::testing::Message()
                     << "placement=" << placement << " block=" << block
                     << " scale_type=" << scale_type);
        const std::vector<Layer> layers =
            WriteModel(Path("blocks_" + std::to_string(block) + "_" +
                            std::to_string(scale_type) + "_" + placement),
                       {12, 512, 384, 64, scale_type, block}, 2, ++seed);
        ASSERT_EQ(layers.size(), 2u);
        std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
        for (const Layer& layer : layers) {
          plugins.push_back(Deserialize(layer));
          ASSERT_NE(plugins.back(), nullptr);
        }
        for (const Layer& layer : layers) {
          ExpectArena(layer, /*expect_device=*/placement[0] == '\0',
                      ExpertMajor());
        }
      }
    }
  }
  // Pieces whose scales take several of the loader's chunks, the last one
  // short.
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  const std::vector<Layer> layers =
      WriteModel(Path("blocks_chunks"), {64, 1024, 768, 64, 0, 64}, 1, 399);
  ASSERT_EQ(layers.size(), 1u);
  ExpectArena(layers[0], /*expect_device=*/true, ExpertMajor());
}

// Scales that are not one to a whole number of the kernels' blocks are not
// loaded: two to the 96 input columns of a row.
TEST_P(MoePluginTest, RejectsScalesOfBlocksTheKernelsCannotRead) {
  std::vector<Layer> layers =
      WriteModel(Path("ragged"), {12, 256, 96, 64, 1}, 1, 5);
  ASSERT_EQ(layers.size(), 1u);
  layers[0].source.sizes[5] = layers[0].source.sizes[5] / 3 * 2;
  EXPECT_EQ(MakePlugin(layers[0]), nullptr);
  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  EXPECT_FALSE(LoadMoeArena(layers[0].source, 12, 256, 96, &arena, &on_device));
}

struct CudaFree {
  void operator()(void* p) const { cudaFree(p); }
};
using DeviceBytes = std::unique_ptr<void, CudaFree>;

DeviceBytes ToDevice(const void* data, size_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  if (data != nullptr) cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice);
  return DeviceBytes(p);
}

// The slot-rows form of a layer block (the rows of a batched decode step's
// slots): every row of a launch over several rows against the block on that
// row alone, through the plugins' enqueue.
TEST_P(MoePluginTest, SlotRowsMatchEachRowAlone) {
  constexpr int kExperts = 64, kDim = 704, kHidden = 128, kDense = 96;
  constexpr int kRows = 5;
  const std::vector<Layer> layers =
      WriteModel(Path("slot_rows"), {kExperts, kDim, kHidden, kDense, 1}, 1, 21,
                 /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  const auto plugin = MakePlugin(layers[0]);
  ASSERT_NE(plugin, nullptr);
  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  const std::unique_ptr<nvinfer1::IPluginV3> form(MoeSlotRowsPlugin(*plugin));
  ASSERT_NE(form, nullptr);
  // The form serializes its field after the block's own, which stay as
  // they are, and an engine makes the form again from them.
  const int32_t block_fields =
      runtime_of(plugin.get())->getFieldsToSerialize()->nbFields;
  const auto* form_fields = runtime_of(form.get())->getFieldsToSerialize();
  ASSERT_EQ(form_fields->nbFields, block_fields + 1);
  EXPECT_STREQ(form_fields->fields[block_fields].name, "slot_rows");
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
      "moe", form_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(runtime_of(restored.get())->getFieldsToSerialize()->nbFields,
            block_fields + 1);
  // The form of a form is the form; a plain routed plugin has none.
  const std::unique_ptr<nvinfer1::IPluginV3> again(MoeSlotRowsPlugin(*form));
  EXPECT_NE(again, nullptr);

  const auto block = Attach(plugin.get());
  const auto rows_block = Attach(restored.get());
  ASSERT_NE(block, nullptr);
  ASSERT_NE(rows_block, nullptr);
  // BF16 rows of both signs near one, each row its own.
  std::vector<uint16_t> x(kRows * kDim);
  for (int r = 0; r < kRows; ++r) {
    for (int i = 0; i < kDim; ++i) {
      const float value =
          static_cast<float>((i * 31 + r * 17) % 103 - 51) / 37.0f;
      uint32_t bits;
      std::memcpy(&bits, &value, 4);
      x[r * kDim + i] = static_cast<uint16_t>(bits >> 16);
    }
  }
  std::vector<float> expert_scale(kExperts), norm(kDim);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.98f + 0.0003f * e;
  for (int i = 0; i < kDim; ++i) norm[i] = 0.8f + 0.0005f * (i % 61);
  const size_t row_bytes = kDim * sizeof(uint16_t);
  const DeviceBytes d_x = ToDevice(x.data(), kRows * row_bytes);
  const DeviceBytes d_scale = ToDevice(expert_scale.data(), kExperts * 4);
  const DeviceBytes d_norm = ToDevice(norm.data(), kDim * 4);
  const DeviceBytes d_y = ToDevice(nullptr, kRows * row_bytes);
  const DeviceBytes d_expected = ToDevice(nullptr, kRows * row_bytes);
  const LiteRtNvidiaMoeShape rows_shape = {kRows, 2,       kExperts,
                                           kDim,  kHidden, 1};
  const DeviceBytes d_workspace =
      ToDevice(nullptr, LiteRtNvidiaMoeBlockWorkspaceBytes(&rows_shape, kDense,
                                                           /*dense_gate=*/1));
  ASSERT_TRUE(d_x && d_scale && d_norm && d_y && d_expected && d_workspace);
  const auto run = [&](nvinfer1::IPluginV3* p, int rows, const void* in,
                       void* out) {
    nvinfer1::PluginTensorDesc descs[8] = {};
    descs[0].dims = nvinfer1::Dims3{rows, 1, kDim};
    descs[0].type = nvinfer1::DataType::kBF16;
    nvinfer1::PluginTensorDesc out_desc = descs[0];
    const void* inputs[8] = {in,           d_scale.get(), d_norm.get(),
                             d_norm.get(), d_norm.get(),  d_norm.get(),
                             d_norm.get(), d_norm.get()};
    void* outputs[1] = {out};
    return runtime_of(p)->enqueue(descs, &out_desc, inputs, outputs,
                                  d_workspace.get(), nullptr);
  };
  for (int r = 0; r < kRows; ++r) {
    ASSERT_EQ(
        run(block.get(), 1, static_cast<const char*>(d_x.get()) + r * row_bytes,
            static_cast<char*>(d_expected.get()) + r * row_bytes),
        0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
  ASSERT_EQ(run(rows_block.get(), kRows, d_x.get(), d_y.get()), 0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> y(kRows * kDim), expected(kRows * kDim);
  ASSERT_EQ(cudaMemcpy(y.data(), d_y.get(), kRows * row_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(expected.data(), d_expected.get(), kRows * row_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(y, expected);
  int finite = 0, changed = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    finite += (y[i] & 0x7f80) != 0x7f80;
    changed += y[i] != x[i];
  }
  EXPECT_EQ(finite, kRows * kDim);
  EXPECT_GT(changed, kRows * kDim / 2);
  // The block over the same rows takes the tensor cores for the dense
  // feed-forward: not the bits of the rows alone, which is why the form
  // exists.
  ASSERT_EQ(run(block.get(), kRows, d_x.get(), d_y.get()), 0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(y.data(), d_y.get(), kRows * row_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_NE(y, expected);
}

// How prefill's rows reach the experts' GEMM is the build's choice
// (LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS when the plugin is created), which
// the plugin serializes and an engine keeps whatever the environment says
// when it is deserialized; an engine serialized before the field existed has
// the rows gathered ahead of the GEMM, with that way's (larger) workspace. A
// prefill chunk through the plugins' enqueue gives the same bits each way,
// each plugin in a workspace of the size it asks for.
TEST_P(MoePluginTest, PrefillRowsFollowTheBuildsSwitchAndOldEnginesKeepTheirs) {
  constexpr int kExperts = 64, kDim = 704, kHidden = 128, kDense = 128;
  constexpr int kRows = 256;
  constexpr char kSwitch[] = "LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS";
  const std::vector<Layer> layers = WriteModel(
      Path("unique_rows"), {kExperts, kDim, kHidden, kDense, 1}, 1, 23,
      /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  // The field's value among the fields a plugin serializes, -1 without it.
  const auto unique_rows_of = [&](nvinfer1::IPluginV3* p) {
    const auto* fields = runtime_of(p)->getFieldsToSerialize();
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      if (std::strcmp(fields->fields[i].name, "unique_rows") == 0) {
        return *static_cast<const int32_t*>(fields->fields[i].data);
      }
    }
    return -1;
  };
  const auto workspace_of = [&](nvinfer1::IPluginV3* p) {
    auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
    nvinfer1::DynamicPluginTensorDesc inputs[8] = {};
    inputs[0].desc.dims = nvinfer1::Dims3{kRows, 1, kDim};
    inputs[0].desc.type = nvinfer1::DataType::kBF16;
    inputs[0].min = inputs[0].opt = inputs[0].max = inputs[0].desc.dims;
    nvinfer1::DynamicPluginTensorDesc output = inputs[0];
    return build->getWorkspaceSize(inputs, 8, &output, 1);
  };
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);

  ASSERT_EQ(unsetenv(kSwitch), 0);
  const auto unique = MakePlugin(layers[0]);
  ASSERT_EQ(setenv(kSwitch, "0", 1), 0);
  const auto ahead = MakePlugin(layers[0]);
  ASSERT_NE(unique, nullptr);
  ASSERT_NE(ahead, nullptr);
  EXPECT_EQ(unique_rows_of(unique.get()), 1);
  EXPECT_EQ(unique_rows_of(ahead.get()), 0);
  // Deserialized under the other value of the switch: the build's choice.
  const std::unique_ptr<nvinfer1::IPluginV3> unique_restored(
      creator->createPlugin("moe",
                            runtime_of(unique.get())->getFieldsToSerialize(),
                            nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_EQ(unsetenv(kSwitch), 0);
  const std::unique_ptr<nvinfer1::IPluginV3> ahead_restored(
      creator->createPlugin("moe",
                            runtime_of(ahead.get())->getFieldsToSerialize(),
                            nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(unique_restored, nullptr);
  ASSERT_NE(ahead_restored, nullptr);
  EXPECT_EQ(unique_rows_of(unique_restored.get()), 1);
  EXPECT_EQ(unique_rows_of(ahead_restored.get()), 0);
  // The fields of an engine from before the field: every other one.
  const auto* fields = runtime_of(unique.get())->getFieldsToSerialize();
  std::vector<nvinfer1::PluginField> before;
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    if (std::strcmp(fields->fields[i].name, "unique_rows") != 0) {
      before.push_back(fields->fields[i]);
    }
  }
  ASSERT_EQ(before.size(), static_cast<size_t>(fields->nbFields - 1));
  const nvinfer1::PluginFieldCollection before_fields = {
      static_cast<int32_t>(before.size()), before.data()};
  const std::unique_ptr<nvinfer1::IPluginV3> old_engine(creator->createPlugin(
      "moe", &before_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(old_engine, nullptr);
  EXPECT_EQ(unique_rows_of(old_engine.get()), 0);
  const size_t ahead_workspace = workspace_of(ahead_restored.get());
  EXPECT_GT(ahead_workspace, 0u);
  EXPECT_EQ(workspace_of(old_engine.get()), ahead_workspace);
  EXPECT_EQ(workspace_of(ahead.get()), ahead_workspace);
  EXPECT_EQ(workspace_of(unique.get()), workspace_of(unique_restored.get()));
  // Each token's row scaled once: no padded rows in the workspace.
  EXPECT_LT(workspace_of(unique.get()), ahead_workspace);

  std::vector<uint16_t> x(kRows * kDim);
  for (int r = 0; r < kRows; ++r) {
    for (int i = 0; i < kDim; ++i) {
      const float value =
          static_cast<float>((i * 31 + r * 17) % 103 - 51) / 37.0f;
      uint32_t bits;
      std::memcpy(&bits, &value, 4);
      x[r * kDim + i] = static_cast<uint16_t>(bits >> 16);
    }
  }
  std::vector<float> expert_scale(kExperts), norm(kDim);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.98f + 0.0003f * e;
  for (int i = 0; i < kDim; ++i) norm[i] = 0.8f + 0.0005f * (i % 61);
  const size_t bytes = static_cast<size_t>(kRows) * kDim * sizeof(uint16_t);
  const DeviceBytes d_x = ToDevice(x.data(), bytes);
  const DeviceBytes d_scale = ToDevice(expert_scale.data(), kExperts * 4);
  const DeviceBytes d_norm = ToDevice(norm.data(), kDim * 4);
  const DeviceBytes d_y = ToDevice(nullptr, bytes);
  ASSERT_TRUE(d_x && d_scale && d_norm && d_y);
  // The chunk through an attached plugin, its output's bits. The workspace is
  // the plugin's own size, with bytes after it that the launch must leave.
  constexpr size_t kGuard = 4096;
  const auto run = [&](nvinfer1::IPluginV3* p, std::vector<uint16_t>* y) {
    const auto attached = Attach(p);
    ASSERT_NE(attached, nullptr);
    const size_t workspace_bytes = workspace_of(p);
    ASSERT_GT(workspace_bytes, 0u);
    const DeviceBytes d_workspace = ToDevice(nullptr, workspace_bytes + kGuard);
    ASSERT_TRUE(d_workspace);
    ASSERT_EQ(
        cudaMemset(static_cast<char*>(d_workspace.get()) + workspace_bytes,
                   0xa5, kGuard),
        cudaSuccess);
    nvinfer1::PluginTensorDesc descs[8] = {};
    descs[0].dims = nvinfer1::Dims3{kRows, 1, kDim};
    descs[0].type = nvinfer1::DataType::kBF16;
    nvinfer1::PluginTensorDesc out_desc = descs[0];
    const void* inputs[8] = {d_x.get(),    d_scale.get(), d_norm.get(),
                             d_norm.get(), d_norm.get(),  d_norm.get(),
                             d_norm.get(), d_norm.get()};
    void* outputs[1] = {d_y.get()};
    ASSERT_EQ(cudaMemset(d_y.get(), 0xff, bytes), cudaSuccess);
    ASSERT_EQ(runtime_of(attached.get())
                  ->enqueue(descs, &out_desc, inputs, outputs,
                            d_workspace.get(), nullptr),
              0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    y->resize(x.size());
    ASSERT_EQ(cudaMemcpy(y->data(), d_y.get(), bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<uint8_t> guard(kGuard);
    ASSERT_EQ(cudaMemcpy(
                  guard.data(),
                  static_cast<const char*>(d_workspace.get()) + workspace_bytes,
                  kGuard, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuard))
        << "the launch wrote past its workspace";
  };
  std::vector<uint16_t> y_unique, y_ahead, y_old;
  run(unique_restored.get(), &y_unique);
  if (::testing::Test::HasFatalFailure()) return;
  run(ahead_restored.get(), &y_ahead);
  if (::testing::Test::HasFatalFailure()) return;
  run(old_engine.get(), &y_old);
  if (::testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(y_unique, y_ahead);
  EXPECT_EQ(y_old, y_ahead);
  int finite = 0, changed = 0;
  for (size_t i = 0; i < y_ahead.size(); ++i) {
    finite += (y_ahead[i] & 0x7f80) != 0x7f80;
    changed += y_ahead[i] != x[i];
  }
  EXPECT_EQ(finite, kRows * kDim);
  EXPECT_GT(changed, kRows * kDim / 2);
}

TEST_P(MoePluginTest, LogitsRoutedSerializationAndEnqueueParity) {
  constexpr int kExperts = 64, kTopK = 4, kDim = 128, kHidden = 64;
  constexpr int kOffset = 64, kStride = 192;
  const std::vector<Layer> layers = WriteModel(
      Path("logits_routed"), {kExperts, kDim, kHidden, /*dense_hidden=*/64, 1},
      1, 71, /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  MoeExpertSource source = layers[0].source;
  // Logits-routed mode uses no router or dense pieces in the arena.
  source.router_scale_type = -1;
  source.dense_scale_type = -1;
  source.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    source.offsets[i] = 0;
    source.sizes[i] = 0;
  }

  // Invalid configurations are rejected.
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3,
                            layers[0].source, /*routed=*/true, 1e-6f, 1.0f,
                            /*block=*/false, 0, 1.0f, /*slot_rows=*/false,
                            /*logits_routed=*/true),
            nullptr);
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                            false, -1.0f, 1.0f, false, 0, 1.0f, false,
                            /*logits_routed=*/true, /*logits_offset=*/-1),
            nullptr);
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                            false, -1.0f, 1.0f, false, 0, 1.0f, false,
                            /*logits_routed=*/false, /*logits_offset=*/16),
            nullptr);
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                            false, -1.0f, 1.0f, false, 0, 1.0f, false,
                            /*logits_routed=*/false, 0, true,
                            /*select_bf16_prob=*/true),
            nullptr);

  const std::unique_ptr<nvinfer1::IPluginV3> logits_plugin(CreateMoePlugin(
      kExperts, kTopK, kDim, kHidden, /*gate=*/3, source, false, -1.0f, 1.0f,
      false, 0, 1.0f, false, /*logits_routed=*/true, kOffset,
      /*logits_renormalize=*/true, /*select_bf16_prob=*/true));
  ASSERT_NE(logits_plugin, nullptr);
  EXPECT_EQ(MoeSlotRowsPlugin(*logits_plugin), nullptr);

  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  const auto build_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneBuild*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  };
  const auto field_i32 = [&](nvinfer1::IPluginV3* p, const char* name) {
    const auto* f = runtime_of(p)->getFieldsToSerialize();
    for (int32_t i = 0; i < f->nbFields; ++i) {
      if (std::strcmp(f->fields[i].name, name) == 0) {
        return *static_cast<const int32_t*>(f->fields[i].data);
      }
    }
    return -1;
  };

  const auto* fields = runtime_of(logits_plugin.get())->getFieldsToSerialize();
  ASSERT_EQ(fields->nbFields, 24);
  EXPECT_EQ(field_i32(logits_plugin.get(), "logits_routed"), 1);
  EXPECT_EQ(field_i32(logits_plugin.get(), "logits_offset"), kOffset);
  EXPECT_EQ(field_i32(logits_plugin.get(), "logits_renormalize"), 1);
  EXPECT_EQ(field_i32(logits_plugin.get(), "select_bf16_prob"), 1);

  // Clone and serialization round-trip preserve all fields.
  const std::unique_ptr<nvinfer1::IPluginV3> cloned(logits_plugin->clone());
  ASSERT_NE(cloned, nullptr);
  EXPECT_EQ(field_i32(cloned.get(), "logits_offset"), kOffset);
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> restored(
      creator->createPlugin("moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(runtime_of(restored.get())->getFieldsToSerialize()->nbFields, 24);
  EXPECT_EQ(field_i32(restored.get(), "logits_routed"), 1);
  EXPECT_EQ(field_i32(restored.get(), "logits_offset"), kOffset);
  EXPECT_EQ(field_i32(restored.get(), "logits_renormalize"), 1);
  EXPECT_EQ(field_i32(restored.get(), "select_bf16_prob"), 1);

  // Backward compatibility: omitting the 4 logits fields yields a plain
  // 4-input plugin.
  std::vector<nvinfer1::PluginField> legacy(fields->fields,
                                            fields->fields + 20);
  const nvinfer1::PluginFieldCollection legacy_col = {
      static_cast<int32_t>(legacy.size()), legacy.data()};
  const std::unique_ptr<nvinfer1::IPluginV3> legacy_plugin(
      creator->createPlugin("moe", &legacy_col,
                            nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(legacy_plugin, nullptr);
  EXPECT_EQ(runtime_of(legacy_plugin.get())->getFieldsToSerialize()->nbFields,
            20);
  nvinfer1::DataType out_type = nvinfer1::DataType::kFLOAT;
  const nvinfer1::DataType plain_types[4] = {
      nvinfer1::DataType::kBF16, nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kINT32, nvinfer1::DataType::kFLOAT};
  const nvinfer1::DataType logits_types[3] = {nvinfer1::DataType::kBF16,
                                              nvinfer1::DataType::kBF16,
                                              nvinfer1::DataType::kFLOAT};
  EXPECT_EQ(build_of(legacy_plugin.get())
                ->getOutputDataTypes(&out_type, 1, plain_types, 4),
            0);
  EXPECT_NE(build_of(legacy_plugin.get())
                ->getOutputDataTypes(&out_type, 1, logits_types, 3),
            0);
  EXPECT_EQ(build_of(restored.get())
                ->getOutputDataTypes(&out_type, 1, logits_types, 3),
            0);
  EXPECT_EQ(out_type, nvinfer1::DataType::kBF16);

  // onShapeChange rejects undersized logits stride and row mismatch.
  {
    nvinfer1::PluginTensorDesc in[3] = {};
    in[0].dims = nvinfer1::Dims3{1, 1, kDim};
    in[1].dims = nvinfer1::Dims3{1, 1, kOffset + kExperts - 1};
    in[2].dims = nvinfer1::Dims{1, {kExperts}};
    nvinfer1::PluginTensorDesc out = in[0];
    EXPECT_NE(runtime_of(restored.get())->onShapeChange(in, 3, &out, 1), 0);
    in[1].dims = nvinfer1::Dims3{1, 2, kStride};
    EXPECT_NE(runtime_of(restored.get())->onShapeChange(in, 3, &out, 1), 0);
    in[1].dims = nvinfer1::Dims3{1, 1, kStride};
    EXPECT_EQ(runtime_of(restored.get())->onShapeChange(in, 3, &out, 1), 0);
  }

  // Enqueue parity against plain 4-input plugin across decode, verify, and
  // prefill row counts.
  const auto to_bf16 = [](float v) -> uint16_t {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
  };
  const auto from_bf16 = [](uint16_t h) -> float {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
  };

  const std::unique_ptr<nvinfer1::IPluginV3> plain_plugin(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source));
  ASSERT_NE(plain_plugin, nullptr);
  const auto attached_logits = Attach(restored.get());
  const auto attached_plain = Attach(plain_plugin.get());
  ASSERT_NE(attached_logits, nullptr);
  ASSERT_NE(attached_plain, nullptr);

  std::vector<float> expert_scale(kExperts);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.7f + 0.01f * e;
  const DeviceBytes d_scale = ToDevice(expert_scale.data(), kExperts * 4);
  ASSERT_TRUE(d_scale);

  for (const int rows : {1, 4, 128}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * kDim);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered =
          static_cast<int>((i * 23 + static_cast<size_t>(rows) * 7) % 89) - 44;
      x[i] = to_bf16(static_cast<float>(centered) / 20.0f);
    }
    std::vector<uint16_t> logits(static_cast<size_t>(rows) * kStride,
                                 to_bf16(50.0f));
    std::vector<int32_t> top_idx(static_cast<size_t>(rows) * kTopK);
    std::vector<float> top_w(static_cast<size_t>(rows) * kTopK);
    for (int r = 0; r < rows; ++r) {
      uint16_t* row =
          logits.data() + static_cast<size_t>(r) * kStride + kOffset;
      std::vector<float> probs(kExperts);
      float largest = -INFINITY;
      for (int e = 0; e < kExperts; ++e) {
        const int perm = (e * 17 + r * 11 + 5) % kExperts;
        row[e] = to_bf16(-2.5f + 5.0f * perm / kExperts);
        probs[e] = from_bf16(row[e]);
        largest = std::max(largest, probs[e]);
      }
      float sum = 0.0f;
      for (int e = 0; e < kExperts; ++e) {
        probs[e] = std::exp(probs[e] - largest);
        sum += probs[e];
      }
      for (int e = 0; e < kExperts; ++e) {
        probs[e] = from_bf16(to_bf16(probs[e] / sum));
      }
      float chosen_sum = 0.0f;
      for (int j = 0; j < kTopK; ++j) {
        float best = -1.0f;
        int best_e = kExperts;
        for (int e = 0; e < kExperts; ++e) {
          if (probs[e] > best || (probs[e] == best && e < best_e)) {
            best = probs[e];
            best_e = e;
          }
        }
        top_idx[r * kTopK + j] = best_e;
        top_w[r * kTopK + j] = best;
        chosen_sum += best;
        probs[best_e] = -1.0f;
      }
      const float denom = from_bf16(to_bf16(chosen_sum));
      for (int j = 0; j < kTopK; ++j) {
        top_w[r * kTopK + j] = from_bf16(to_bf16(top_w[r * kTopK + j] / denom));
      }
    }

    const size_t y_bytes = static_cast<size_t>(rows) * kDim * 2;
    const DeviceBytes d_x = ToDevice(x.data(), y_bytes);
    const DeviceBytes d_logits = ToDevice(logits.data(), logits.size() * 2);
    const DeviceBytes d_idx = ToDevice(top_idx.data(), top_idx.size() * 4);
    const DeviceBytes d_w = ToDevice(top_w.data(), top_w.size() * 4);
    const DeviceBytes d_y_logits = ToDevice(nullptr, y_bytes);
    const DeviceBytes d_y_plain = ToDevice(nullptr, y_bytes);
    ASSERT_TRUE(d_x && d_logits && d_idx && d_w && d_y_logits && d_y_plain);

    nvinfer1::DynamicPluginTensorDesc dyn_in[3] = {};
    dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, kDim};
    dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
    dyn_in[0].min = dyn_in[0].opt = dyn_in[0].max = dyn_in[0].desc.dims;
    dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, kStride};
    dyn_in[1].desc.type = nvinfer1::DataType::kBF16;
    dyn_in[1].min = dyn_in[1].opt = dyn_in[1].max = dyn_in[1].desc.dims;
    dyn_in[2].desc.dims = nvinfer1::Dims{1, {kExperts}};
    dyn_in[2].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[2].min = dyn_in[2].opt = dyn_in[2].max = dyn_in[2].desc.dims;
    nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
    const size_t ws_bytes =
        build_of(restored.get())->getWorkspaceSize(dyn_in, 3, &dyn_out, 1);
    ASSERT_GT(ws_bytes, 0u);
    constexpr size_t kGuard = 4096;
    const DeviceBytes d_ws = ToDevice(nullptr, ws_bytes + kGuard);
    ASSERT_TRUE(d_ws);
    ASSERT_EQ(
        cudaMemset(static_cast<char*>(d_ws.get()) + ws_bytes, 0x5a, kGuard),
        cudaSuccess);

    nvinfer1::PluginTensorDesc l_descs[3] = {};
    l_descs[0].dims = nvinfer1::Dims3{1, rows, kDim};
    l_descs[0].type = nvinfer1::DataType::kBF16;
    l_descs[1].dims = nvinfer1::Dims3{1, rows, kStride};
    l_descs[1].type = nvinfer1::DataType::kBF16;
    l_descs[2].dims = nvinfer1::Dims{1, {kExperts}};
    l_descs[2].type = nvinfer1::DataType::kFLOAT;
    nvinfer1::PluginTensorDesc out_desc = l_descs[0];
    const void* l_in[3] = {d_x.get(), d_logits.get(), d_scale.get()};
    void* l_out[1] = {d_y_logits.get()};
    ASSERT_EQ(
        runtime_of(attached_logits.get())
            ->enqueue(l_descs, &out_desc, l_in, l_out, d_ws.get(), nullptr),
        0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> guard(kGuard);
    ASSERT_EQ(cudaMemcpy(guard.data(),
                         static_cast<const char*>(d_ws.get()) + ws_bytes,
                         kGuard, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0x5a),
              static_cast<std::ptrdiff_t>(kGuard));

    nvinfer1::PluginTensorDesc p_descs[4] = {};
    p_descs[0] = l_descs[0];
    p_descs[1].dims = nvinfer1::Dims3{1, rows, kTopK};
    p_descs[1].type = nvinfer1::DataType::kFLOAT;
    p_descs[2].dims = nvinfer1::Dims3{1, rows, kTopK};
    p_descs[2].type = nvinfer1::DataType::kINT32;
    p_descs[3] = l_descs[2];
    const void* p_in[4] = {d_x.get(), d_w.get(), d_idx.get(), d_scale.get()};
    void* p_out[1] = {d_y_plain.get()};
    ASSERT_EQ(
        runtime_of(attached_plain.get())
            ->enqueue(p_descs, &out_desc, p_in, p_out, d_ws.get(), nullptr),
        0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> y_logits(x.size()), y_plain(x.size());
    ASSERT_EQ(cudaMemcpy(y_logits.data(), d_y_logits.get(), y_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(y_plain.data(), d_y_plain.get(), y_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(y_logits, y_plain);
    double energy = 0.0;
    for (size_t i = 0; i < y_logits.size(); ++i) {
      const float value = from_bf16(y_logits[i]);
      ASSERT_TRUE(std::isfinite(value)) << i;
      energy += std::fabs(value);
    }
    EXPECT_GT(energy, 1e-2);
    EXPECT_LT(energy, 1e6 * rows);
  }
}

struct ScopedC4TestOverrides {
  ScopedC4TestOverrides() {
    SetMoePostArenaHintForBuild(0);
    SetMoeDeviceFreeBytesForTest(-1);
    SetMoePromoteOverrideForTest(-1);
    SetMoeFinalFreeMbOverrideForTest(false, 0);
    SetMoePostAllocMbOverrideForTest(-1);
    SetMoeFailDeviceAllocForTest(false);
  }
  ~ScopedC4TestOverrides() {
    SetMoePostArenaHintForBuild(0);
    SetMoeDeviceFreeBytesForTest(-1);
    SetMoePromoteOverrideForTest(-1);
    SetMoeFinalFreeMbOverrideForTest(false, 0);
    SetMoePostAllocMbOverrideForTest(-1);
    SetMoeFailDeviceAllocForTest(false);
  }
};

struct ScopedArenaLoading {
  explicit ScopedArenaLoading(bool enabled) : prev_(MoeArenaLoadingEnabled()) {
    SetMoeArenaLoadingEnabled(enabled);
  }
  ~ScopedArenaLoading() { SetMoeArenaLoadingEnabled(prev_); }
  bool prev_;
};

MoeExpertSource PlainSourceFromLayer(const Layer& layer) {
  MoeExpertSource source = layer.source;
  source.router_scale_type = -1;
  source.dense_scale_type = -1;
  source.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    source.offsets[i] = 0;
    source.sizes[i] = 0;
  }
  return source;
}

TEST_P(MoePluginTest, PostAllocHintFieldSerializationRoundTrip) {
  ScopedC4TestOverrides guard;
  const std::vector<Layer> layers =
      WriteModel(Path("post_alloc_hint_rt"), {16, 256, 96, 64, 1}, 1, 701,
                 /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  const MoeExpertSource plain_src = PlainSourceFromLayer(layers[0]);

  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  const auto find_field =
      [&](nvinfer1::IPluginV3* p,
          const char* name) -> const nvinfer1::PluginField* {
    const auto* f = runtime_of(p)->getFieldsToSerialize();
    for (int32_t i = 0; i < f->nbFields; ++i) {
      if (std::strcmp(f->fields[i].name, name) == 0) {
        return &f->fields[i];
      }
    }
    return nullptr;
  };
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);

  // When the hint is 0, no post_alloc_bytes field is serialized (exact 20 /
  // 24).
  SetMoePostArenaHintForBuild(0);
  EXPECT_EQ(MoePostArenaHintForBuild(), 0u);
  {
    const auto block_zero = MakePlugin(layers[0]);
    ASSERT_NE(block_zero, nullptr);
    EXPECT_EQ(runtime_of(block_zero.get())->getFieldsToSerialize()->nbFields,
              20);
    EXPECT_EQ(find_field(block_zero.get(), "post_alloc_bytes"), nullptr);

    const std::unique_ptr<nvinfer1::IPluginV3> logits_zero(CreateMoePlugin(
        16, 2, 256, 96, 1, plain_src, /*routed=*/false, -1.0f, 1.0f,
        /*block=*/false, 0, 1.0f, /*slot_rows=*/false, /*logits_routed=*/true));
    ASSERT_NE(logits_zero, nullptr);
    EXPECT_EQ(runtime_of(logits_zero.get())->getFieldsToSerialize()->nbFields,
              24);
    EXPECT_EQ(find_field(logits_zero.get(), "post_alloc_bytes"), nullptr);
  }

  // When the hint is nonzero, exactly one INT64 field is added and survives
  // clone, kRUNTIME deserialization, and MoeSlotRowsPlugin.
  constexpr uint64_t kHint = uint64_t{512} << 20;
  SetMoePostArenaHintForBuild(kHint);
  EXPECT_EQ(MoePostArenaHintForBuild(), kHint);
  {
    // Disable arena announcements during pure serialization round-trips so no
    // unattached plugin lingers in the registry's announced queue.
    ScopedArenaLoading no_load(false);

    const auto block_hint = MakePlugin(layers[0]);
    ASSERT_NE(block_hint, nullptr);
    const auto* fields = runtime_of(block_hint.get())->getFieldsToSerialize();
    ASSERT_EQ(fields->nbFields, 21);
    const auto* f = find_field(block_hint.get(), "post_alloc_bytes");
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(f->type, nvinfer1::PluginFieldType::kINT64);
    EXPECT_EQ(f->length, 1);
    EXPECT_EQ(*static_cast<const int64_t*>(f->data),
              static_cast<int64_t>(kHint));

    const std::unique_ptr<nvinfer1::IPluginV3> cloned(block_hint->clone());
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(runtime_of(cloned.get())->getFieldsToSerialize()->nbFields, 21);
    const auto* cf = find_field(cloned.get(), "post_alloc_bytes");
    ASSERT_NE(cf, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(cf->data),
              static_cast<int64_t>(kHint));

    const std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
        "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(runtime_of(restored.get())->getFieldsToSerialize()->nbFields, 21);
    const auto* rf = find_field(restored.get(), "post_alloc_bytes");
    ASSERT_NE(rf, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(rf->data),
              static_cast<int64_t>(kHint));

    const std::unique_ptr<nvinfer1::IPluginV3> slot_form(
        MoeSlotRowsPlugin(*block_hint));
    ASSERT_NE(slot_form, nullptr);
    EXPECT_EQ(runtime_of(slot_form.get())->getFieldsToSerialize()->nbFields,
              22);
    const auto* sf = find_field(slot_form.get(), "post_alloc_bytes");
    ASSERT_NE(sf, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(sf->data),
              static_cast<int64_t>(kHint));

    const std::unique_ptr<nvinfer1::IPluginV3> logits_hint(CreateMoePlugin(
        16, 2, 256, 96, 1, plain_src, /*routed=*/false, -1.0f, 1.0f,
        /*block=*/false, 0, 1.0f, /*slot_rows=*/false, /*logits_routed=*/true));
    ASSERT_NE(logits_hint, nullptr);
    const auto* lfields = runtime_of(logits_hint.get())->getFieldsToSerialize();
    ASSERT_EQ(lfields->nbFields, 25);
    const std::unique_ptr<nvinfer1::IPluginV3> logits_restored(
        creator->createPlugin("moe", lfields,
                              nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(logits_restored, nullptr);
    EXPECT_EQ(
        runtime_of(logits_restored.get())->getFieldsToSerialize()->nbFields,
        25);
    const auto* lrf = find_field(logits_restored.get(), "post_alloc_bytes");
    ASSERT_NE(lrf, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(lrf->data),
              static_cast<int64_t>(kHint));
  }

  // Clearing the hint returns to the exact 20-field baseline.
  SetMoePostArenaHintForBuild(0);
  const auto after_clear = MakePlugin(layers[0]);
  ASSERT_NE(after_clear, nullptr);
  EXPECT_EQ(runtime_of(after_clear.get())->getFieldsToSerialize()->nbFields,
            20);
  EXPECT_EQ(find_field(after_clear.get(), "post_alloc_bytes"), nullptr);
}

TEST_P(MoePluginTest, PostAllocDeviceHintSerializationRoundTrip) {
  ScopedC4TestOverrides guard;
  const std::vector<Layer> layers =
      WriteModel(Path("post_alloc_device_rt"), {16, 256, 96, 64, 1}, 1, 702,
                 /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);

  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  const auto find_field =
      [&](nvinfer1::IPluginV3* p,
          const char* name) -> const nvinfer1::PluginField* {
    const auto* f = runtime_of(p)->getFieldsToSerialize();
    for (int32_t i = 0; i < f->nbFields; ++i) {
      if (std::strcmp(f->fields[i].name, name) == 0) {
        return &f->fields[i];
      }
    }
    return nullptr;
  };
  // A plugin of `count` fields whose hint is `hint` bytes on the device.
  const auto expect_device_hint = [&](nvinfer1::IPluginV3* p, int32_t count,
                                      uint64_t hint) {
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(runtime_of(p)->getFieldsToSerialize()->nbFields, count);
    const auto* bytes = find_field(p, "post_alloc_bytes");
    ASSERT_NE(bytes, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(bytes->data),
              static_cast<int64_t>(hint));
    const auto* device = find_field(p, "post_alloc_device");
    ASSERT_NE(device, nullptr);
    EXPECT_EQ(device->type, nvinfer1::PluginFieldType::kINT32);
    EXPECT_EQ(device->length, 1);
    EXPECT_EQ(*static_cast<const int32_t*>(device->data), 1);
  };
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  // No announcement of the arenas of plugins that are only serialized.
  ScopedArenaLoading no_load(false);

  // A hint in device bytes adds the mark after the bytes: 22 fields for a
  // block plugin, kept by clone, kRUNTIME deserialization and the slot-rows
  // form.
  constexpr uint64_t kHint = uint64_t{384} << 20;
  SetMoePostArenaDeviceBytesForBuild(kHint);
  EXPECT_EQ(MoePostArenaHintForBuild(), kHint);
  {
    const auto block_hint = MakePlugin(layers[0]);
    expect_device_hint(block_hint.get(), 22, kHint);
    const std::unique_ptr<nvinfer1::IPluginV3> cloned(block_hint->clone());
    expect_device_hint(cloned.get(), 22, kHint);
    const std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
        "moe", runtime_of(block_hint.get())->getFieldsToSerialize(),
        nvinfer1::TensorRTPhase::kRUNTIME));
    expect_device_hint(restored.get(), 22, kHint);
    const std::unique_ptr<nvinfer1::IPluginV3> slot_form(
        MoeSlotRowsPlugin(*block_hint));
    expect_device_hint(slot_form.get(), 23, kHint);
  }

  // A hint in the model's bytes carries no mark, and setting one clears the
  // mark of the hint before it: 21 fields, as before the mark existed.
  SetMoePostArenaHintForBuild(kHint);
  {
    const auto model_hint = MakePlugin(layers[0]);
    ASSERT_NE(model_hint, nullptr);
    EXPECT_EQ(runtime_of(model_hint.get())->getFieldsToSerialize()->nbFields,
              21);
    EXPECT_NE(find_field(model_hint.get(), "post_alloc_bytes"), nullptr);
    EXPECT_EQ(find_field(model_hint.get(), "post_alloc_device"), nullptr);
  }

  // No hint, no fields: a device hint of 0 is no hint, and clearing the hint
  // clears the mark.
  SetMoePostArenaDeviceBytesForBuild(0);
  EXPECT_EQ(MoePostArenaHintForBuild(), 0u);
  {
    const auto no_hint = MakePlugin(layers[0]);
    ASSERT_NE(no_hint, nullptr);
    EXPECT_EQ(runtime_of(no_hint.get())->getFieldsToSerialize()->nbFields, 20);
    EXPECT_EQ(find_field(no_hint.get(), "post_alloc_bytes"), nullptr);
    EXPECT_EQ(find_field(no_hint.get(), "post_alloc_device"), nullptr);
  }
  SetMoePostArenaDeviceBytesForBuild(kHint);
  SetMoePostArenaHintForBuild(0);
  {
    const auto cleared = MakePlugin(layers[0]);
    ASSERT_NE(cleared, nullptr);
    EXPECT_EQ(runtime_of(cleared.get())->getFieldsToSerialize()->nbFields, 20);
    EXPECT_EQ(find_field(cleared.get(), "post_alloc_device"), nullptr);
  }
}

TEST_P(MoePluginTest, PlacementAndPromotionWithInjectedFreeMemory) {
  ScopedC4TestOverrides guard;
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  unsetenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB");

  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kDim = 256;
  constexpr int32_t kHidden = 128;
  constexpr int32_t kDense = 64;
  constexpr int32_t kRows = 1;
  // Each plain arena is ~0.81 MiB, which rounds to 2 MiB on the 2 MiB granule.
  // Hint 512 MiB biases post_alloc to 512 + 64 + 256 = 832 MiB; injecting
  // 834 MiB leaves capacity 2 MiB (above default 128 MiB headroom), placing
  // layer 0 on device and layer 1 on host.
  constexpr uint64_t kHintBytes = uint64_t{512} << 20;
  constexpr int64_t kLoadFreeBytes = int64_t{834} << 20;

  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);

  auto deserialize_plain = [&](const MoeExpertSource& src, uint64_t hint) {
    SetMoePostArenaHintForBuild(hint);
    std::unique_ptr<nvinfer1::IPluginV3> built(
        CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/1, src));
    SetMoePostArenaHintForBuild(0);
    EXPECT_NE(built, nullptr);
    return std::unique_ptr<nvinfer1::IPluginV3>(creator->createPlugin(
        "moe", runtime_of(built.get())->getFieldsToSerialize(),
        nvinfer1::TensorRTPhase::kRUNTIME));
  };

  // Shared inputs for bit-exact comparison before and after promotion.
  std::vector<uint16_t> x(kRows * kDim);
  for (int i = 0; i < kRows * kDim; ++i) {
    const float v = static_cast<float>((i * 29 + 13) % 97 - 48) / 32.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    x[i] = static_cast<uint16_t>(bits >> 16);
  }
  const std::vector<int32_t> top_idx = {3, 11};
  const std::vector<float> top_w = {0.625f, 0.375f};
  std::vector<float> expert_scale(kExperts);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.85f + 0.01f * e;

  const size_t y_bytes = static_cast<size_t>(kRows) * kDim * sizeof(uint16_t);
  const DeviceBytes d_x = ToDevice(x.data(), y_bytes);
  const DeviceBytes d_w = ToDevice(top_w.data(), top_w.size() * sizeof(float));
  const DeviceBytes d_idx =
      ToDevice(top_idx.data(), top_idx.size() * sizeof(int32_t));
  const DeviceBytes d_scale =
      ToDevice(expert_scale.data(), expert_scale.size() * sizeof(float));
  const DeviceBytes d_y = ToDevice(nullptr, y_bytes);
  const LiteRtNvidiaMoeShape shape = {kRows, kTopK, kExperts, kDim, kHidden, 1};
  const size_t ws_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
  ASSERT_GT(ws_bytes, 0u);
  const DeviceBytes d_ws = ToDevice(nullptr, ws_bytes);
  ASSERT_TRUE(d_x && d_w && d_idx && d_scale && d_y && d_ws);

  auto run_enqueue = [&](nvinfer1::IPluginV3* attached, cudaStream_t stream,
                         std::vector<uint16_t>* out) {
    nvinfer1::PluginTensorDesc descs[4] = {};
    descs[0].dims = nvinfer1::Dims3{1, kRows, kDim};
    descs[0].type = nvinfer1::DataType::kBF16;
    descs[1].dims = nvinfer1::Dims3{1, kRows, kTopK};
    descs[1].type = nvinfer1::DataType::kFLOAT;
    descs[2].dims = nvinfer1::Dims3{1, kRows, kTopK};
    descs[2].type = nvinfer1::DataType::kINT32;
    descs[3].dims = nvinfer1::Dims{1, {kExperts}};
    descs[3].type = nvinfer1::DataType::kFLOAT;
    nvinfer1::PluginTensorDesc out_desc = descs[0];
    const void* in_ptrs[4] = {d_x.get(), d_w.get(), d_idx.get(), d_scale.get()};
    void* out_ptrs[1] = {d_y.get()};
    ASSERT_EQ(runtime_of(attached)->enqueue(descs, &out_desc, in_ptrs, out_ptrs,
                                            d_ws.get(), stream),
              0);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    out->resize(x.size());
    ASSERT_EQ(
        cudaMemcpy(out->data(), d_y.get(), y_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
  };

  // Batch 1 (seed 777): LITERT_NVIDIA_MOE_PROMOTE=0 keeps layer 1 on host even
  // when plenty of device memory is free on first run.
  std::vector<uint16_t> y_host_disabled;
  {
    const std::vector<Layer> layers =
        WriteModel(Path("promo_off"), {kExperts, kDim, kHidden, kDense, 1}, 2,
                   777, /*odd_rows=*/false);
    ASSERT_EQ(layers.size(), 2u);
    const MoeExpertSource s0 = PlainSourceFromLayer(layers[0]);
    const MoeExpertSource s1 = PlainSourceFromLayer(layers[1]);
    size_t dev_before = 0, host_before = 0;
    MoeArenaBytes(&dev_before, &host_before);
    SetMoeDeviceFreeBytesForTest(kLoadFreeBytes);
    auto p0 = deserialize_plain(s0, kHintBytes);
    auto p1 = deserialize_plain(s1, kHintBytes);
    ASSERT_NE(p0, nullptr);
    ASSERT_NE(p1, nullptr);
    auto a0 = Attach(p0.get());
    auto a1 = Attach(p1.get());
    ASSERT_NE(a0, nullptr);
    ASSERT_NE(a1, nullptr);

    size_t dev_loaded = 0, host_loaded = 0;
    MoeArenaBytes(&dev_loaded, &host_loaded);
    EXPECT_GT(dev_loaded, dev_before);
    EXPECT_GT(host_loaded, host_before);
    EXPECT_EQ(dev_loaded - dev_before, host_loaded - host_before);

    SetMoePromoteOverrideForTest(0);
    SetMoeDeviceFreeBytesForTest(int64_t{256} << 20);
    run_enqueue(a1.get(), nullptr, &y_host_disabled);
    if (::testing::Test::HasFatalFailure()) return;

    LiteRtNvidiaMoeArena info0{}, info1{};
    bool dev0 = false, dev1 = true;
    ASSERT_TRUE(LoadMoeArena(s0, kExperts, kDim, kHidden, &info0, &dev0));
    ASSERT_TRUE(LoadMoeArena(s1, kExperts, kDim, kHidden, &info1, &dev1));
    EXPECT_TRUE(dev0);
    EXPECT_EQ(info0.host_memory, 0);
    EXPECT_FALSE(dev1);
    EXPECT_EQ(info1.host_memory, 1);
  }

  // Batch 2 (same seed 777 -> identical weights): first uncaptured enqueue
  // promotes layer 1 to device with bit-identical output and updated
  // MoeArenaBytes accounting, and a subsequent captured graph replays
  // bit-identical output.
  {
    const std::vector<Layer> layers =
        WriteModel(Path("promo_on"), {kExperts, kDim, kHidden, kDense, 1}, 2,
                   777, /*odd_rows=*/false);
    ASSERT_EQ(layers.size(), 2u);
    const MoeExpertSource s0 = PlainSourceFromLayer(layers[0]);
    const MoeExpertSource s1 = PlainSourceFromLayer(layers[1]);
    size_t dev_initial = 0, host_initial = 0;
    MoeArenaBytes(&dev_initial, &host_initial);
    SetMoeDeviceFreeBytesForTest(kLoadFreeBytes);
    auto p0 = deserialize_plain(s0, kHintBytes);
    auto p1 = deserialize_plain(s1, kHintBytes);
    ASSERT_NE(p0, nullptr);
    ASSERT_NE(p1, nullptr);
    auto a0 = Attach(p0.get());
    auto a1 = Attach(p1.get());
    ASSERT_NE(a0, nullptr);
    ASSERT_NE(a1, nullptr);

    size_t dev_before = 0, host_before = 0;
    MoeArenaBytes(&dev_before, &host_before);
    EXPECT_GT(dev_before, dev_initial);
    EXPECT_GT(host_before, host_initial);
    EXPECT_EQ(dev_before - dev_initial, host_before - host_initial);

    // First uncaptured enqueue promotes layer 1 to device.
    SetMoePromoteOverrideForTest(1);
    SetMoeFinalFreeMbOverrideForTest(true, 64);
    SetMoeDeviceFreeBytesForTest(int64_t{256} << 20);
    std::vector<uint16_t> y_promoted;
    run_enqueue(a1.get(), nullptr, &y_promoted);
    if (::testing::Test::HasFatalFailure()) return;

    size_t dev_after = 0, host_after = 0;
    MoeArenaBytes(&dev_after, &host_after);
    LiteRtNvidiaMoeArena info0{}, info1{};
    bool dev0 = false, dev1 = false;
    ASSERT_TRUE(LoadMoeArena(s0, kExperts, kDim, kHidden, &info0, &dev0));
    ASSERT_TRUE(LoadMoeArena(s1, kExperts, kDim, kHidden, &info1, &dev1));
    EXPECT_TRUE(dev0);
    EXPECT_EQ(info0.host_memory, 0);
    EXPECT_TRUE(dev1);
    EXPECT_EQ(info1.host_memory, 0);
    EXPECT_GT(dev_after, dev_before);
    EXPECT_LT(host_after, host_before);
    EXPECT_EQ(dev_after - dev_before, host_before - host_after);
    EXPECT_EQ(host_after, host_initial);
    EXPECT_EQ(y_promoted, y_host_disabled);

    // Capturing after promotion replays bit-equal output.
    cudaStream_t cap_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(
        cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal),
        cudaSuccess);
    nvinfer1::PluginTensorDesc descs[4] = {};
    descs[0].dims = nvinfer1::Dims3{1, kRows, kDim};
    descs[0].type = nvinfer1::DataType::kBF16;
    descs[1].dims = nvinfer1::Dims3{1, kRows, kTopK};
    descs[1].type = nvinfer1::DataType::kFLOAT;
    descs[2].dims = nvinfer1::Dims3{1, kRows, kTopK};
    descs[2].type = nvinfer1::DataType::kINT32;
    descs[3].dims = nvinfer1::Dims{1, {kExperts}};
    descs[3].type = nvinfer1::DataType::kFLOAT;
    nvinfer1::PluginTensorDesc out_desc = descs[0];
    const void* in_ptrs[4] = {d_x.get(), d_w.get(), d_idx.get(), d_scale.get()};
    void* out_ptrs[1] = {d_y.get()};
    EXPECT_EQ(runtime_of(a1.get())->enqueue(descs, &out_desc, in_ptrs, out_ptrs,
                                            d_ws.get(), cap_stream),
              0);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(d_y.get(), 0xff, y_bytes, cap_stream),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, cap_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
    std::vector<uint16_t> y_captured(x.size());
    ASSERT_EQ(cudaMemcpy(y_captured.data(), d_y.get(), y_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cap_stream);

    EXPECT_EQ(y_captured, y_promoted);
    int finite = 0, changed = 0;
    for (size_t i = 0; i < y_promoted.size(); ++i) {
      finite += (y_promoted[i] & 0x7f80) != 0x7f80;
      changed += y_promoted[i] != x[i];
    }
    EXPECT_EQ(finite, static_cast<int>(y_promoted.size()));
    EXPECT_GT(changed, static_cast<int>(y_promoted.size() / 2));
  }

  // Batch 3: LITERT_NVIDIA_MOE_POST_ALLOC_MB override + 2 MiB granule check
  // (free 513 MiB - post_alloc 512 MiB = 1 MiB < 2 MiB granule -> hosted).
  {
    const std::vector<Layer> layers = WriteModel(
        Path("granule_override"), {kExperts, kDim, kHidden, kDense, 1}, 1, 779,
        /*odd_rows=*/false);
    ASSERT_EQ(layers.size(), 1u);
    const MoeExpertSource s0 = PlainSourceFromLayer(layers[0]);
    SetMoePostAllocMbOverrideForTest(512);
    SetMoeDeviceFreeBytesForTest(int64_t{513} << 20);
    LiteRtNvidiaMoeArena info{};
    bool on_device = true;
    ASSERT_TRUE(LoadMoeArena(s0, kExperts, kDim, kHidden, &info, &on_device));
    EXPECT_FALSE(on_device);
    EXPECT_EQ(info.host_memory, 1);
  }
}

// A layer block's inputs, output and workspace on the device, for up to
// `max_rows` rows of the plugins made by MakePlugin (top_k 2), through their
// enqueue.
class BlockRig {
 public:
  BlockRig(const Shape& shape, int max_rows)
      : shape_(shape), max_rows_(max_rows) {
    std::vector<float> expert_scale(shape.experts), norm(shape.model_dim);
    for (int e = 0; e < shape.experts; ++e) {
      expert_scale[e] = 0.98f + 0.0003f * e;
    }
    for (int i = 0; i < shape.model_dim; ++i) {
      norm[i] = 0.8f + 0.0005f * (i % 61);
    }
    d_scale_ = ToDevice(expert_scale.data(), expert_scale.size() * 4);
    d_norm_ = ToDevice(norm.data(), norm.size() * 4);
    d_x_ = ToDevice(nullptr, bytes(max_rows));
    d_y_ = ToDevice(nullptr, bytes(max_rows));
    // Either way prefill's rows reach the experts (the build's switch).
    size_t workspace = 0;
    for (int rows = 1; rows <= max_rows; ++rows) {
      for (const int unique_rows : {0, 1}) {
        const LiteRtNvidiaMoeShape launch = {
            rows, 2,          shape.experts, shape.model_dim, shape.hidden_dim,
            1,    unique_rows};
        workspace = std::max(
            workspace, LiteRtNvidiaMoeBlockWorkspaceBytes(
                           &launch, shape.dense_hidden, /*dense_gate=*/1));
      }
    }
    d_workspace_ = ToDevice(nullptr, workspace);
    if (ok()) Fill(0);
  }

  bool ok() const {
    return d_scale_ && d_norm_ && d_x_ && d_y_ && d_workspace_;
  }
  size_t bytes(int rows) const {
    return static_cast<size_t>(rows) * shape_.model_dim * sizeof(uint16_t);
  }

  // BF16 rows of both signs near one, each row and each `seed` its own.
  void Fill(int seed) {
    std::vector<uint16_t> x(static_cast<size_t>(max_rows_) * shape_.model_dim);
    for (int r = 0; r < max_rows_; ++r) {
      for (int i = 0; i < shape_.model_dim; ++i) {
        const float value =
            static_cast<float>((i * 31 + r * 17 + seed * 7) % 103 - 51) / 37.0f;
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        x[static_cast<size_t>(r) * shape_.model_dim + i] =
            static_cast<uint16_t>(bits >> 16);
      }
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x_.get(), x.data(), bytes(max_rows_),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  // Enqueues the block of `plugin` over the first `rows` rows on `stream`,
  // writing `out` (the rig's own output where null). The enqueue's status.
  int Enqueue(nvinfer1::IPluginV3* plugin, int rows, cudaStream_t stream,
              void* out = nullptr) {
    auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    nvinfer1::PluginTensorDesc descs[8] = {};
    descs[0].dims = nvinfer1::Dims3{rows, 1, shape_.model_dim};
    descs[0].type = nvinfer1::DataType::kBF16;
    nvinfer1::PluginTensorDesc out_desc = descs[0];
    const void* inputs[8] = {d_x_.get(),    d_scale_.get(), d_norm_.get(),
                             d_norm_.get(), d_norm_.get(),  d_norm_.get(),
                             d_norm_.get(), d_norm_.get()};
    void* outputs[1] = {out != nullptr ? out : d_y_.get()};
    return runtime->enqueue(descs, &out_desc, inputs, outputs,
                            d_workspace_.get(), stream);
  }

  // The `rows` rows of `out` (the rig's own output where null), once the
  // device is idle.
  std::vector<uint16_t> Output(int rows, const void* out = nullptr) {
    std::vector<uint16_t> y(static_cast<size_t>(rows) * shape_.model_dim);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(y.data(), out != nullptr ? out : d_y_.get(),
                         bytes(rows), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return y;
  }

  // The block of `plugin` over `rows` rows, eagerly.
  std::vector<uint16_t> Run(nvinfer1::IPluginV3* plugin, int rows) {
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemset(d_y_.get(), 0xff, bytes(rows)), cudaSuccess);
    EXPECT_EQ(Enqueue(plugin, rows, nullptr), 0);
    return Output(rows);
  }

 private:
  const Shape shape_;
  const int max_rows_;
  DeviceBytes d_scale_, d_norm_, d_x_, d_y_, d_workspace_;
};

// The shape of the offload tests: an arena of about 9.0 MiB, nearly all of
// it the experts' (0.14 MiB an expert), the rest its router and dense pieces.
// At the 2 MiB granule of the plans: 10 MiB on the device, and as a hosted
// arena 2 MiB for those pieces, 2 MiB for a stage of up to 14 slots (10 take
// five rows of top_k 2 in one wave) and the 10 MiB prefetch buffer the hosted
// arenas share.
constexpr Shape kOffloadShape = {64, 704, 128, 96, 1};
constexpr size_t kOffloadGranule = size_t{2} << 20;
// Less than an arena, more than any other buffer of these tests.
constexpr size_t kOffloadArenaAtLeast = size_t{8} << 20;

// Restores what the offload tests override. Pins all-device completion off
// during tests that exercise the 512 MiB tier ladder; restores the environment
// default on destruction.
struct ScopedOffloadOverrides {
  ScopedOffloadOverrides() { Reset(); }
  ~ScopedOffloadOverrides() {
    Reset();
    SetMoeAllDeviceFreeMbOverrideForTest(-1);
  }
  static void Reset() {
    SetMoePostArenaHintForBuild(0);
    SetMoeDeviceFreeBytesForTest(-1);
    SetMoePromoteOverrideForTest(-1);
    SetMoeFinalFreeMbOverrideForTest(false, 0);
    SetMoePostAllocMbOverrideForTest(-1);
    SetMoeFailDeviceAllocForTest(false);
    SetMoeFailHostAllocForTest(false);
    SetMoeFailHostAllocAfterBytesForTest(-1);
    SetMoeSafePromoteOverrideForTest(-1);
    SetMoePromoteHeadroomMbOverrideForTest(-1);
    SetMoeAllDeviceFreeMbOverrideForTest(0);
    SetMoePrefetchMinHostedOverrideForTest(-1);
    SetMoePinDenseOverrideForTest(-1);
    SetMoeBlockStagingOverrideForTest(-1);
    SetMoeStageRowsOverrideForTest(-1);
    SetMoeHostSpreadOverrideForTest(-1);
    SetMoeHostPinnedBudgetBytesForTest(-1);
    SetMoePrefillPrefetchOverrideForTest(-1);
    SetMoeStageSlotsOverrideForTest(-1);
    SetMoeHostStagingOverrideForTest(-1);
  }
};

struct ScopedStderrCapture {
  ScopedStderrCapture() { ::testing::internal::CaptureStderr(); }
  ~ScopedStderrCapture() {
    if (!finished) {
      std::fflush(stderr);
      static_cast<void>(::testing::internal::GetCapturedStderr());
    }
  }
  std::string Finish() {
    finished = true;
    std::fflush(stderr);
    return ::testing::internal::GetCapturedStderr();
  }
  bool finished = false;
};

// A batch of layers of one shape (kOffloadShape unless given), as an
// engine's: deserialized together and attached, which loads their arenas in
// one plan.
struct OffloadBatch {
  std::vector<Layer> layers;
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> attached;

  void Load(const std::string& path, int count, int seed,
            const Shape& shape = kOffloadShape) {
    layers = WriteModel(path, shape, count, seed, /*odd_rows=*/false);
    ASSERT_EQ(layers.size(), static_cast<size_t>(count));
    for (const Layer& layer : layers) {
      plugins.push_back(Deserialize(layer));
      ASSERT_NE(plugins.back(), nullptr);
    }
    for (const auto& plugin : plugins) {
      attached.push_back(Attach(plugin.get()));
      ASSERT_NE(attached.back(), nullptr);
    }
  }

  MoeArenaOffloadInfo Info(size_t i) const {
    MoeArenaOffloadInfo info;
    EXPECT_TRUE(GetMoeArenaOffloadInfoForTest(layers[i].source, &info)) << i;
    return info;
  }

  // The layers whose arenas are on the device.
  std::vector<int> OnDevice() const {
    std::vector<int> on_device;
    for (size_t i = 0; i < layers.size(); ++i) {
      if (Info(i).on_device) on_device.push_back(static_cast<int>(i));
    }
    return on_device;
  }
};

// Loads a layer of kOffloadShape in host memory with a stage and returns the
// owning plugin so its arena stays loaded and keeps the shared prefetch buffer
// in use for the duration of the calling test.
std::unique_ptr<nvinfer1::IPluginV3> HoldSharedPrefetchBuffer(
    const std::string& path, int seed) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host_staged", 1);
  const std::vector<Layer> layers =
      WriteModel(path, kOffloadShape, 1, seed, /*odd_rows=*/false);
  if (layers.size() != 1u) {
    ADD_FAILURE() << "expected 1 layer";
    return nullptr;
  }
  auto plugin = MakePlugin(layers[0]);
  if (plugin == nullptr || Attach(plugin.get()) == nullptr) {
    ADD_FAILURE() << "failed to create/attach prefetch holder plugin";
    return nullptr;
  }
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  MoeArenaOffloadInfo info;
  EXPECT_TRUE(GetMoeArenaOffloadInfoForTest(layers[0].source, &info));
  EXPECT_FALSE(info.on_device);
  EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast);
  return plugin;
}

// Six layers placed with 632 MiB free and 600 MiB to stay free for what is
// allocated after the arenas, the prefetch buffer shared at no cost: one
// arena on the device (10 MiB) and five in host memory (4 MiB of the device
// each) are 30 of the 32 MiB; a second device arena would make it 36.
void LoadSpilledBatch(const std::string& path, int seed, OffloadBatch* batch) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  unsetenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB");
  SetMoePostAllocMbOverrideForTest(600);
  SetMoeDeviceFreeBytesForTest(int64_t{632} << 20);
  batch->Load(path, 6, seed);
}

// A hosted layer block's arena is planned with a stage sized for the rows of
// a step, the prefetch buffer and its router and dense pieces on the device,
// and its decode and verify steps read the experts from the stage: the bits
// of the same layer in device memory, eagerly and from a captured graph.
TEST_P(MoePluginTest, BlockArenaHostStagedMatchesDeviceBitForBit) {
  ScopedOffloadOverrides overrides;
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "device", 1);
  const std::vector<Layer> device_layers =
      WriteModel(Path("block_staged_device"), kOffloadShape, 1, 61,
                 /*odd_rows=*/false);
  ASSERT_EQ(device_layers.size(), 1u);
  const auto device_plugin = MakePlugin(device_layers[0]);
  ASSERT_NE(device_plugin, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> device_form(
      MoeSlotRowsPlugin(*device_plugin));
  ASSERT_NE(device_form, nullptr);
  const auto device_block = Attach(device_plugin.get());
  const auto device_rows = Attach(device_form.get());
  ASSERT_NE(device_block, nullptr);
  ASSERT_NE(device_rows, nullptr);

  // The same weights from a file of its own, in host memory.
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host_staged", 1);
  const std::vector<Layer> host_layers =
      WriteModel(Path("block_staged_host"), kOffloadShape, 1, 61,
                 /*odd_rows=*/false);
  ASSERT_EQ(host_layers.size(), 1u);
  const auto host_plugin = MakePlugin(host_layers[0]);
  ASSERT_NE(host_plugin, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> host_form(
      MoeSlotRowsPlugin(*host_plugin));
  ASSERT_NE(host_form, nullptr);
  const auto host_block = Attach(host_plugin.get());
  const auto host_rows = Attach(host_form.get());
  ASSERT_NE(host_block, nullptr);
  ASSERT_NE(host_rows, nullptr);
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);

  MoeArenaOffloadInfo device_info;
  ASSERT_TRUE(
      GetMoeArenaOffloadInfoForTest(device_layers[0].source, &device_info));
  EXPECT_TRUE(device_info.on_device);
  EXPECT_EQ(device_info.stage_buffer, nullptr);
  EXPECT_EQ(device_info.pinned_memory, nullptr);
  MoeArenaOffloadInfo info;
  ASSERT_TRUE(GetMoeArenaOffloadInfoForTest(host_layers[0].source, &info));
  EXPECT_FALSE(info.on_device);
  EXPECT_TRUE(info.multi_row_stage);
  ASSERT_NE(info.stage_buffer, nullptr);
  // Five rows of top_k 2 in one wave.
  EXPECT_EQ(info.stage_slots, 10);
  EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast);
  EXPECT_NE(info.pinned_memory, nullptr);
  const LiteRtNvidiaMoeStage stage = {info.stage_buffer, info.stage_slots,
                                      info.stage_sticky};

  BlockRig rig(kOffloadShape, 5);
  ASSERT_TRUE(rig.ok());
  uint64_t hits = 0;
  uint64_t copies = 0;
  // A decode step's row and a verify step's rows, each step twice so that
  // the second finds its experts in the stage, and the slot-rows form.
  for (const int rows : {1, 5}) {
    for (int step = 0; step < 6; ++step) {
      SCOPED_TRACE(::testing::Message() << rows << " rows, step " << step);
      rig.Fill(rows * 100 + step / 2);
      if (::testing::Test::HasFatalFailure()) return;
      const std::vector<uint16_t> expected = rig.Run(device_block.get(), rows);
      const std::vector<uint16_t> actual = rig.Run(host_block.get(), rows);
      EXPECT_EQ(actual, expected);
      int changed = 0;
      for (const uint16_t value : actual) changed += value != 0xffff;
      EXPECT_GT(changed, static_cast<int>(actual.size() / 2));
    }
  }
  ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage, &hits, &copies), cudaSuccess);
  EXPECT_GT(hits, 0u);
  EXPECT_GT(copies, 0u);
  for (int step = 0; step < 3; ++step) {
    SCOPED_TRACE(::testing::Message() << "slot rows, step " << step);
    rig.Fill(700 + step);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(rig.Run(host_rows.get(), 3), rig.Run(device_rows.get(), 3));
  }

  // A captured verify step, replayed over other rows: the stage carries on
  // from what the step before left in it.
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  EXPECT_EQ(rig.Enqueue(host_block.get(), 5, stream), 0);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  uint64_t hits_before = 0;
  uint64_t copies_before = 0;
  ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage, &hits_before, &copies_before),
            cudaSuccess);
  for (int rep = 0; rep < 3; ++rep) {
    SCOPED_TRACE(::testing::Message() << "replay " << rep);
    rig.Fill(900 + rep);
    if (::testing::Test::HasFatalFailure()) break;
    const std::vector<uint16_t> expected = rig.Run(device_block.get(), 5);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(rig.Output(5), expected);
  }
  ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage, &hits, &copies), cudaSuccess);
  EXPECT_GT(hits + copies, hits_before + copies_before);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

// Prefill over hosted layer blocks reads their experts from the shared
// prefetch buffer and their router and dense pieces where the arenas keep
// them: the bits of the same layers in device memory, with the copies inline
// (a first pass) and from a captured pass, which copies a layer's experts on
// the side stream after the layer before it.
TEST_P(MoePluginTest, BlockArenaPrefillPrefetchMatchesDevice) {
  ScopedOffloadOverrides overrides;
  constexpr int kLayers = 3;
  constexpr int kRows = 256;
  // A shape whose block takes prefill's rows: the dense feed-forward's GEMMs
  // read their inputs 64 dims at a time, which kOffloadShape's dense rows of
  // 96 are not a multiple of.
  constexpr Shape kPrefillShape = {64, 704, 128, 128, 1};
  for (const int unique_rows : {0, 1}) {
    const LiteRtNvidiaMoeShape launch = {kRows,
                                         2,
                                         kPrefillShape.experts,
                                         kPrefillShape.model_dim,
                                         kPrefillShape.hidden_dim,
                                         1,
                                         unique_rows};
    ASSERT_GT(LiteRtNvidiaMoeBlockWorkspaceBytes(
                  &launch, kPrefillShape.dense_hidden, /*dense_gate=*/1),
              0u)
        << "the layer block does not take " << kRows << " rows of this shape";
  }
  SetMoePrefillPrefetchOverrideForTest(1);
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "device", 1);
  OffloadBatch device;
  device.Load(Path("block_prefill_device"), kLayers, 71, kPrefillShape);
  if (::testing::Test::HasFatalFailure()) return;

  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host_staged", 1);
  OffloadBatch host;
  host.layers = WriteModel(Path("block_prefill_host"), kPrefillShape, kLayers,
                           71, /*odd_rows=*/false);
  ASSERT_EQ(host.layers.size(), static_cast<size_t>(kLayers));
  // One execution context for the layers: its identity only, as the plugins
  // use it.
  auto* const context = reinterpret_cast<nvinfer1::IPluginResourceContext*>(
      static_cast<uintptr_t>(0x7101));
  for (const Layer& layer : host.layers) {
    host.plugins.push_back(Deserialize(layer));
    ASSERT_NE(host.plugins.back(), nullptr);
  }
  for (const auto& plugin : host.plugins) {
    auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    host.attached.emplace_back(runtime->attachToContext(context));
    ASSERT_NE(host.attached.back(), nullptr);
  }
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  for (int i = 0; i < kLayers; ++i) {
    EXPECT_TRUE(device.Info(i).on_device) << i;
    const MoeArenaOffloadInfo info = host.Info(i);
    EXPECT_FALSE(info.on_device) << i;
    EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast) << i;
    EXPECT_NE(info.pinned_memory, nullptr) << i;
  }

  BlockRig rig(kPrefillShape, kRows);
  ASSERT_TRUE(rig.ok());
  std::vector<DeviceBytes> outputs;
  for (int i = 0; i < kLayers; ++i) {
    outputs.push_back(ToDevice(nullptr, rig.bytes(kRows)));
    ASSERT_TRUE(outputs.back());
  }
  const auto expected_of = [&](int layer) {
    return rig.Run(device.attached[layer].get(), kRows);
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  // The first pass learns the order of the layers and copies inline. The
  // layers in device memory first: what the rig asks of a block is theirs to
  // refuse.
  for (int i = 0; i < kLayers; ++i) {
    SCOPED_TRACE(::testing::Message() << "inline, layer " << i);
    const std::vector<uint16_t> expected = expected_of(i);
    if (::testing::Test::HasFailure()) break;
    ASSERT_EQ(
        rig.Enqueue(host.attached[i].get(), kRows, stream, outputs[i].get()),
        0);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(rig.Output(kRows, outputs[i].get()), expected);
  }
  if (::testing::Test::HasFailure()) {
    cudaStreamDestroy(stream);
    return;
  }

  // A captured pass, replayed over other rows.
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  for (int i = 0; i < kLayers; ++i) {
    EXPECT_EQ(
        rig.Enqueue(host.attached[i].get(), kRows, stream, outputs[i].get()), 0)
        << i;
  }
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int rep = 0; rep < 3; ++rep) {
    rig.Fill(40 + rep);
    if (::testing::Test::HasFatalFailure()) break;
    std::vector<std::vector<uint16_t>> expected;
    for (int i = 0; i < kLayers; ++i) expected.push_back(expected_of(i));
    for (int i = 0; i < kLayers; ++i) {
      ASSERT_EQ(cudaMemset(outputs[i].get(), 0xff, rig.bytes(kRows)),
                cudaSuccess);
    }
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int i = 0; i < kLayers; ++i) {
      SCOPED_TRACE(::testing::Message()
                   << "captured, replay " << rep << ", layer " << i);
      EXPECT_EQ(rig.Output(kRows, outputs[i].get()), expected[i]);
    }
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

// The first run plans the hosted arenas of a batch of layer blocks again
// from the free memory it measures, keeping the headroom free: it promotes
// what fits with the buffers of the arenas that stay hosted, and gives those
// a stage each, their router and dense pieces and (with the default
// prefetch_min_hosted = 1; 3 restores the Drop 1.1 threshold) the prefetch
// buffer. A promoted arena keeps no buffer.
TEST_P(MoePluginTest, SafePromotionKeepsHeadroomAndAttachesBuffers) {
  ScopedOffloadOverrides overrides;
  const auto hold = HoldSharedPrefetchBuffer(Path("safe_promotion_hold"), 80);
  if (::testing::Test::HasFatalFailure()) return;
  BlockRig rig(kOffloadShape, 1);
  ASSERT_TRUE(rig.ok());
  // What the plan decides for the five hosted arenas (20 MiB of buffers
  // given back) with 512 MiB to stay free:
  //   524 MiB free: 32 MiB to plan: two arenas promoted (20 MiB) and three
  //     hosted (12 MiB), which share the prefetch buffer;
  //   530 MiB free: 38 MiB to plan: three promoted (30 MiB) and two hosted
  //     (8 MiB), which share the prefetch buffer by default (min_hosted = 1)
  //     and drop it when LITERT_NVIDIA_MOE_PREFETCH_MIN_HOSTED=3.
  // The promoted arenas are spaced among the five.
  {
    // A load with nothing free over the reserve hosts every arena and gives
    // it nothing of the device: no stage, no prefetch buffer and no router
    // and dense pieces either.
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
    SetMoePostAllocMbOverrideForTest(600);
    SetMoeDeviceFreeBytesForTest(int64_t{600} << 20);
    OffloadBatch batch;
    batch.Load(Path("safe_promotion_no_room"), 3, 79);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_TRUE(batch.OnDevice().empty());
    for (size_t i = 0; i < batch.layers.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "layer without room " << i);
      const MoeArenaOffloadInfo info = batch.Info(i);
      EXPECT_TRUE(info.promotable);
      EXPECT_EQ(info.stage_buffer, nullptr);
      EXPECT_EQ(info.prefetch_bytes, 0u);
      EXPECT_EQ(info.pinned_memory, nullptr);
    }
  }
  struct Case {
    const char* name;
    int64_t first_run_free_mb;
    int32_t prefetch_min_hosted;
    std::vector<int> on_device;
    bool prefetch;
  };
  const Case cases[] = {
      {"three_hosted", 524, -1, {0, 1, 3}, true},
      {"two_hosted", 530, -1, {0, 1, 2, 4}, true},
      {"two_hosted_min3", 530, 3, {0, 1, 2, 4}, false},
  };
  int seed = 81;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    ScopedOffloadOverrides::Reset();
    SetMoePrefetchMinHostedOverrideForTest(c.prefetch_min_hosted);
    size_t device_before = 0;
    size_t host_before = 0;
    MoeArenaBytes(&device_before, &host_before);
    OffloadBatch batch;
    LoadSpilledBatch(Path(std::string("safe_promotion_") + c.name), seed++,
                     &batch);
    if (::testing::Test::HasFatalFailure()) return;

    // The load: the first arena on the device, the others hosted with their
    // buffers and to be planned again.
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0}));
    for (size_t i = 1; i < batch.layers.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "loaded layer " << i);
      const MoeArenaOffloadInfo info = batch.Info(i);
      EXPECT_TRUE(info.promotable);
      EXPECT_TRUE(info.multi_row_stage);
      EXPECT_NE(info.stage_buffer, nullptr);
      EXPECT_GE(info.stage_slots, 10);
      EXPECT_LE(info.stage_bytes, kOffloadGranule);
      EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast);
      EXPECT_NE(info.pinned_memory, nullptr);
    }

    // The first run, on a stream that is not capturing.
    SetMoeDeviceFreeBytesForTest(c.first_run_free_mb << 20);
    EXPECT_EQ(rig.Enqueue(batch.attached[0].get(), 1, nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(batch.OnDevice(), c.on_device);
    size_t device_bytes = 0;
    size_t buffer_bytes = 0;
    for (size_t i = 0; i < batch.layers.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "layer " << i);
      const MoeArenaOffloadInfo info = batch.Info(i);
      if (info.on_device) {
        // No buffer of a hosted arena is left with it.
        EXPECT_EQ(info.stage_buffer, nullptr);
        EXPECT_EQ(info.stage_slots, 0);
        EXPECT_EQ(info.prefetch_bytes, 0u);
        EXPECT_EQ(info.pinned_memory, nullptr);
        if (i != 0) device_bytes += 5 * kOffloadGranule;
        continue;
      }
      // A stage of the five rows' slots or more, and the pieces.
      EXPECT_NE(info.stage_buffer, nullptr);
      EXPECT_GE(info.stage_slots, 10);
      EXPECT_LE(info.stage_slots, 64);
      EXPECT_NE(info.pinned_memory, nullptr);
      EXPECT_EQ(info.prefetch_bytes >= kOffloadArenaAtLeast, c.prefetch);
      if (!c.prefetch) EXPECT_EQ(info.prefetch_bytes, 0u);
      buffer_bytes += kOffloadGranule;
      buffer_bytes += (info.stage_bytes + kOffloadGranule - 1) /
                      kOffloadGranule * kOffloadGranule;
    }
    // The headroom: what the first run placed fits what it measured and
    // what the hosted arenas gave back (five times 4 MiB), less 512 MiB.
    const size_t free_mb = static_cast<size_t>(c.first_run_free_mb);
    EXPECT_LE(device_bytes + buffer_bytes,
              (free_mb + 20 - 512) * (size_t{1} << 20));

    // The accounting follows the promotions: six arenas of one size.
    size_t device_after = 0;
    size_t host_after = 0;
    MoeArenaBytes(&device_after, &host_after);
    const size_t arena_bytes =
        (device_after - device_before + host_after - host_before) / 6;
    EXPECT_GT(arena_bytes, kOffloadArenaAtLeast);
    EXPECT_LE(arena_bytes, 5 * kOffloadGranule);
    EXPECT_EQ(device_after - device_before, c.on_device.size() * arena_bytes);
    EXPECT_EQ(host_after - host_before,
              (batch.layers.size() - c.on_device.size()) * arena_bytes);

    // Every layer runs where it ended up.
    for (size_t i = 0; i < batch.layers.size(); ++i) {
      EXPECT_EQ(rig.Enqueue(batch.attached[i].get(), 1, nullptr), 0) << i;
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
}

// Each switch of the offload, off, gives what there was before it.
TEST_P(MoePluginTest, OffloadSwitchesOffRevertToBaseline) {
  ScopedOffloadOverrides overrides;
  const auto hold = HoldSharedPrefetchBuffer(Path("switches_hold"), 90);
  if (::testing::Test::HasFatalFailure()) return;
  BlockRig rig(kOffloadShape, 1);
  ASSERT_TRUE(rig.ok());
  const auto load_hosted = [&](const std::string& name, int seed,
                               MoeArenaOffloadInfo* info) {
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host_staged", 1);
    const std::vector<Layer> layers =
        WriteModel(Path(name), kOffloadShape, 1, seed, /*odd_rows=*/false);
    ASSERT_EQ(layers.size(), 1u);
    const auto plugin = MakePlugin(layers[0]);
    ASSERT_NE(plugin, nullptr);
    const auto attached = Attach(plugin.get());
    ASSERT_NE(attached, nullptr);
    setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
    ASSERT_TRUE(GetMoeArenaOffloadInfoForTest(layers[0].source, info));
    // The layer runs either way.
    EXPECT_EQ(rig.Enqueue(attached.get(), 1, nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  };
  {
    // LITERT_NVIDIA_MOE_BLOCK_STAGING=0: a hosted layer block has neither
    // a stage nor the prefetch buffer. Its pieces stay on the device.
    SetMoeBlockStagingOverrideForTest(0);
    MoeArenaOffloadInfo info;
    load_hosted("switches_block_staging", 91, &info);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_FALSE(info.on_device);
    EXPECT_FALSE(info.multi_row_stage);
    EXPECT_EQ(info.stage_buffer, nullptr);
    EXPECT_EQ(info.stage_slots, 0);
    EXPECT_EQ(info.prefetch_bytes, 0u);
    EXPECT_NE(info.pinned_memory, nullptr);
    SetMoeBlockStagingOverrideForTest(-1);
  }
  {
    // LITERT_NVIDIA_MOE_PIN_DENSE=0: the router and dense pieces stay in
    // host memory. The stage and the prefetch buffer are as with it on.
    SetMoePinDenseOverrideForTest(0);
    MoeArenaOffloadInfo info;
    load_hosted("switches_pin_dense", 92, &info);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_FALSE(info.on_device);
    EXPECT_EQ(info.pinned_memory, nullptr);
    EXPECT_EQ(info.pinned_bytes, 0u);
    EXPECT_NE(info.stage_buffer, nullptr);
    EXPECT_EQ(info.stage_slots, 10);
    EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast);
    SetMoePinDenseOverrideForTest(-1);
  }
  {
    // LITERT_NVIDIA_MOE_STAGE_ROWS=1: a stage of top_k slots.
    SetMoeStageRowsOverrideForTest(1);
    MoeArenaOffloadInfo info;
    load_hosted("switches_stage_rows", 93, &info);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_NE(info.stage_buffer, nullptr);
    EXPECT_EQ(info.stage_slots, 2);
    SetMoeStageRowsOverrideForTest(-1);
  }
  {
    // LITERT_NVIDIA_MOE_SAFE_PROMOTE=0: the first run promotes with the
    // margin of before (64 MiB to stay free, or 128 MiB past what is free on
    // Windows) and plans no buffer: with the 524 MiB free at which the safe
    // first run promotes two of the five hosted arenas and keeps 512 MiB
    // free, all five are promoted.
    OffloadBatch batch;
    LoadSpilledBatch(Path("switches_safe_promote"), 94, &batch);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0}));
    SetMoeSafePromoteOverrideForTest(0);
    SetMoeDeviceFreeBytesForTest(int64_t{524} << 20);
    EXPECT_EQ(rig.Enqueue(batch.attached[0].get(), 1, nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0, 1, 2, 3, 4, 5}));
    for (size_t i = 0; i < batch.layers.size(); ++i) {
      const MoeArenaOffloadInfo info = batch.Info(i);
      EXPECT_EQ(info.stage_buffer, nullptr) << i;
      EXPECT_EQ(info.pinned_memory, nullptr) << i;
    }
  }
  {
    // LITERT_NVIDIA_MOE_HOST_SPREAD=0: the hosted arenas are the last ones.
    // (Two device arenas of six take 20 + 16 of 36 MiB; spaced, they are the
    // first and the fourth.)
    for (const int spread : {0, 1}) {
      SCOPED_TRACE(::testing::Message() << "spread " << spread);
      ScopedOffloadOverrides::Reset();
      SetMoeHostSpreadOverrideForTest(spread);
      setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
      SetMoePostAllocMbOverrideForTest(600);
      SetMoeDeviceFreeBytesForTest(int64_t{636} << 20);
      OffloadBatch batch;
      batch.Load(Path("switches_spread_" + std::to_string(spread)), 6,
                 95 + spread);
      if (::testing::Test::HasFatalFailure()) return;
      EXPECT_EQ(batch.OnDevice(), spread != 0 ? (std::vector<int>{0, 3})
                                              : (std::vector<int>{0, 1}));
    }
  }
}

// Page-locked host memory that runs out partway through a batch: the arenas
// up to the limit are hosted, the ones after it are loaded into device
// memory, and every arena holds the bytes of the file.
TEST_P(MoePluginTest, HostAllocLimitHostsArenasUpToItAndFallsBackAfter) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host", 1);
  struct ScopedLimit {
    ~ScopedLimit() { SetMoeFailHostAllocAfterBytesForTest(-1); }
  } restore;
  const Shape shape = {16, 256, 96, 64, 0};
  // The bytes of an arena of the shape, from one that is hosted.
  size_t device_before = 0;
  size_t host_before = 0;
  MoeArenaBytes(&device_before, &host_before);
  {
    const std::vector<Layer> probe =
        WriteModel(Path("host_alloc_limit_probe"), shape, 1, 53);
    ASSERT_EQ(probe.size(), 1u);
    const std::unique_ptr<nvinfer1::IPluginV3> plugin = Deserialize(probe[0]);
    ASSERT_NE(plugin, nullptr);
    ExpectArena(probe[0], /*expect_device=*/false, ExpertMajor());
  }
  size_t device_start = 0;
  size_t host_start = 0;
  MoeArenaBytes(&device_start, &host_start);
  ASSERT_EQ(device_start, device_before);
  ASSERT_GT(host_start, host_before);
  const size_t arena_bytes = host_start - host_before;

  // Page-locked memory for one more arena and half of another.
  SetMoeFailHostAllocAfterBytesForTest(
      static_cast<int64_t>(host_start + arena_bytes + arena_bytes / 2));
  const std::vector<Layer> layers =
      WriteModel(Path("host_alloc_limit"), shape, 3, 54);
  ASSERT_EQ(layers.size(), 3u);
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
  for (const Layer& layer : layers) {
    plugins.push_back(Deserialize(layer));
    ASSERT_NE(plugins.back(), nullptr);
  }
  ScopedStderrCapture capture;
  int hosted = 0;
  for (const Layer& layer : layers) {
    LiteRtNvidiaMoeArena arena{};
    bool on_device = false;
    ASSERT_TRUE(LoadMoeArena(layer.source, layer.shape.experts,
                             layer.shape.model_dim, layer.shape.hidden_dim,
                             &arena, &on_device));
    if (!on_device) ++hosted;
    ExpectArena(layer, on_device, ExpertMajor());
  }
  const std::string log = capture.Finish();
  EXPECT_EQ(hosted, 1);
  size_t device_after = 0;
  size_t host_after = 0;
  MoeArenaBytes(&device_after, &host_after);
  EXPECT_EQ(host_after - host_start, arena_bytes);
  EXPECT_EQ(device_after - device_start, 2 * arena_bytes);
  // The limit refuses two arenas, each with a warning of its own, and the
  // batch says how many went to the device.
  const std::string refusal = "simulated out of memory; loading the arena";
  const size_t first_refusal = log.find(refusal);
  ASSERT_NE(first_refusal, std::string::npos) << log;
  const size_t second_refusal = log.find(refusal, first_refusal + 1);
  EXPECT_NE(second_refusal, std::string::npos) << log;
  if (second_refusal != std::string::npos) {
    EXPECT_EQ(log.find(refusal, second_refusal + 1), std::string::npos) << log;
  }
  EXPECT_NE(log.find("2 of the batch's arenas went to device memory"),
            std::string::npos)
      << log;
}

// A hosted arena that fails to load gives the page-locked bytes the limit
// counted for it back: with one loading thread and room for one arena, the
// layer after one whose read of the file fails is hosted all the same.
TEST_P(MoePluginTest, HostAllocLimitGetsBackTheBytesOfAnArenaThatFailsToLoad) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host", 1);
  // One loading thread: the arenas of a batch load one after the other.
  setenv("LITERT_NVIDIA_MOE_LOAD_THREADS", "1", 1);
  struct ScopedLimit {
    ~ScopedLimit() {
      SetMoeFailHostAllocAfterBytesForTest(-1);
      setenv("LITERT_NVIDIA_MOE_LOAD_THREADS", "", 1);
    }
  } restore;
  // Nothing that was announced and not loaded joins the batches.
  ClearAnnouncedMoeArenasForTest();
  const Shape shape = {16, 256, 96, 64, 0};
  // The bytes of an arena of the shape, from one that is hosted.
  size_t device_before = 0;
  size_t host_before = 0;
  MoeArenaBytes(&device_before, &host_before);
  {
    const std::vector<Layer> probe =
        WriteModel(Path("host_alloc_refund_probe"), shape, 1, 55);
    ASSERT_EQ(probe.size(), 1u);
    const std::unique_ptr<nvinfer1::IPluginV3> plugin = Deserialize(probe[0]);
    ASSERT_NE(plugin, nullptr);
    ExpectArena(probe[0], /*expect_device=*/false, ExpertMajor());
  }
  size_t device_start = 0;
  size_t host_start = 0;
  MoeArenaBytes(&device_start, &host_start);
  ASSERT_EQ(device_start, device_before);
  ASSERT_GT(host_start, host_before);
  const size_t arena_bytes = host_start - host_before;

  // Page-locked memory for one more arena and half of another.
  SetMoeFailHostAllocAfterBytesForTest(
      static_cast<int64_t>(host_start + arena_bytes + arena_bytes / 2));
  const std::vector<Layer> layers =
      WriteModel(Path("host_alloc_refund"), shape, 2, 56);
  ASSERT_EQ(layers.size(), 2u);
  // The first layer with its first piece where the file ends: its arena is
  // page-locked, and the read into it fails.
  MoeExpertSource failing = layers[0].source;
  failing.offsets[0] = failing.model_size;
  // The second layer is announced, so that it loads in the batch of the
  // first, which is the one asked for: after it.
  const std::unique_ptr<nvinfer1::IPluginV3> plugin = Deserialize(layers[1]);
  ASSERT_NE(plugin, nullptr);
  ASSERT_EQ(AnnouncedMoeArenasForTest().size(), 1u);
  ScopedStderrCapture capture;
  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  EXPECT_FALSE(LoadMoeArena(failing, shape.experts, shape.model_dim,
                            shape.hidden_dim, &arena, &on_device));
  const std::string log = capture.Finish();
  // One thread loaded the batch, the read of the first layer failed, and no
  // arena was refused page-locked memory or went to the device.
  EXPECT_NE(log.find(" by 1 threads"), std::string::npos) << log;
  EXPECT_NE(log.find("failed: read failed: unexpected end of file"),
            std::string::npos)
      << log;
  EXPECT_EQ(log.find("simulated out of memory"), std::string::npos) << log;
  EXPECT_EQ(log.find("device memory"), std::string::npos) << log;
  // The second layer is loaded by now, in page-locked host memory: the one
  // arena more that the limit has room for. The first is not loaded.
  MoeArenaOffloadInfo info;
  ASSERT_TRUE(GetMoeArenaOffloadInfoForTest(layers[1].source, &info));
  EXPECT_FALSE(info.on_device);
  EXPECT_FALSE(GetMoeArenaOffloadInfoForTest(failing, &info));
  size_t device_after = 0;
  size_t host_after = 0;
  MoeArenaBytes(&device_after, &host_after);
  EXPECT_EQ(host_after - host_start, arena_bytes);
  EXPECT_EQ(device_after, device_start);
  ExpectArena(layers[1], /*expect_device=*/false, ExpertMajor());
  // Checking it loaded nothing more.
  MoeArenaBytes(&device_after, &host_after);
  EXPECT_EQ(host_after - host_start, arena_bytes);
  EXPECT_EQ(device_after, device_start);
}

// The line a batch logs about its fallbacks counts the arenas that are in
// device memory when it is written: one that fell back and then failed to
// load gave the device its bytes back, and is not among them.
TEST_P(MoePluginTest, FallbackSummaryCountsTheArenasThatLoaded) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "host", 1);
  struct ScopedLimit {
    ~ScopedLimit() { SetMoeFailHostAllocAfterBytesForTest(-1); }
  } restore;
  // Nothing that was announced and not loaded joins the batches.
  ClearAnnouncedMoeArenasForTest();
  const Shape shape = {16, 256, 96, 64, 0};
  const std::vector<Layer> layers =
      WriteModel(Path("fallback_summary"), shape, 2, 57);
  ASSERT_EQ(layers.size(), 2u);
  // The first layer with its first piece where the file ends: the read into
  // its arena fails.
  MoeExpertSource failing = layers[0].source;
  failing.offsets[0] = failing.model_size;
  size_t device_start = 0;
  size_t host_start = 0;
  MoeArenaBytes(&device_start, &host_start);
  // No page-locked memory for any arena: every one takes the fallback.
  SetMoeFailHostAllocAfterBytesForTest(0);
  const std::string summary = " of the batch's arenas went to device memory";
  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  {
    // Alone, the layer falls back and fails: no arena of the batch is in
    // device memory, and the batch has no such line.
    ScopedStderrCapture capture;
    EXPECT_FALSE(LoadMoeArena(failing, shape.experts, shape.model_dim,
                              shape.hidden_dim, &arena, &on_device));
    const std::string log = capture.Finish();
    EXPECT_NE(log.find("simulated out of memory; loading the arena"),
              std::string::npos)
        << log;
    EXPECT_NE(log.find("failed: read failed: unexpected end of file"),
              std::string::npos)
        << log;
    EXPECT_EQ(log.find(summary), std::string::npos) << log;
  }
  size_t device_after = 0;
  size_t host_after = 0;
  MoeArenaBytes(&device_after, &host_after);
  EXPECT_EQ(device_after, device_start);
  EXPECT_EQ(host_after, host_start);

  // In a batch with a layer that loads, one arena went to the device: the
  // layer that loads.
  const std::unique_ptr<nvinfer1::IPluginV3> plugin = Deserialize(layers[1]);
  ASSERT_NE(plugin, nullptr);
  ASSERT_EQ(AnnouncedMoeArenasForTest().size(), 1u);
  {
    ScopedStderrCapture capture;
    EXPECT_FALSE(LoadMoeArena(failing, shape.experts, shape.model_dim,
                              shape.hidden_dim, &arena, &on_device));
    const std::string log = capture.Finish();
    EXPECT_NE(log.find("WARNING: 1" + summary), std::string::npos) << log;
    EXPECT_EQ(log.find("WARNING: 2" + summary), std::string::npos) << log;
  }
  MoeArenaOffloadInfo info;
  ASSERT_TRUE(GetMoeArenaOffloadInfoForTest(layers[1].source, &info));
  EXPECT_TRUE(info.on_device);
  EXPECT_FALSE(GetMoeArenaOffloadInfoForTest(failing, &info));
  MoeArenaBytes(&device_after, &host_after);
  EXPECT_GT(device_after, device_start);
  EXPECT_EQ(host_after, host_start);
  ExpectArena(layers[1], /*expect_device=*/true, ExpertMajor());
}

// The hosted arenas of a load stay within the pinned host budget: the plan
// gives up some of the reserve for what is allocated after the arenas, down
// to the headroom at most, to keep more arenas on the device.
TEST_P(MoePluginTest, HostPinnedBudgetMovesArenasToDevice) {
  ScopedOffloadOverrides overrides;
  const auto hold = HoldSharedPrefetchBuffer(Path("host_budget_hold"), 100);
  if (::testing::Test::HasFatalFailure()) return;
  {
    // Without a budget in the way: one device arena and five hosted ones.
    SetMoeHostPinnedBudgetBytesForTest(0);
    OffloadBatch batch;
    LoadSpilledBatch(Path("host_budget_off"), 101, &batch);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0}));
  }
  {
    // 20 MiB of pinned host memory over what is loaded take two arenas
    // (9.02 MiB each), so four must be on the device: 40 MiB and the 8 MiB of
    // the two hosted ones' buffers fit with 584 MiB reserved instead of 600.
    size_t device_before = 0;
    size_t host_before = 0;
    MoeArenaBytes(&device_before, &host_before);
    SetMoeHostPinnedBudgetBytesForTest(
        static_cast<int64_t>(host_before + (size_t{20} << 20)));
    OffloadBatch batch;
    LoadSpilledBatch(Path("host_budget_on"), 102, &batch);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0, 1, 3, 4}));
    for (const int i : {2, 5}) {
      const MoeArenaOffloadInfo info = batch.Info(i);
      EXPECT_NE(info.stage_buffer, nullptr) << i;
      EXPECT_GE(info.stage_slots, 2) << i;
      EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast) << i;
      EXPECT_NE(info.pinned_memory, nullptr) << i;
    }
    size_t device_after = 0;
    size_t host_after = 0;
    MoeArenaBytes(&device_after, &host_after);
    EXPECT_EQ((host_after - host_before) * 2, device_after - device_before);
    EXPECT_GT(host_after - host_before, 2 * kOffloadArenaAtLeast);
    EXPECT_LE(host_after - host_before, size_t{20} << 20);
  }
}

// A device-bytes post-allocation hint sets the repair floor to its own
// reserve: when the pinned host budget is too small to hold the hosted arenas,
// the reserve is kept, the plan stays staged, and a WARNING is logged.
TEST_P(MoePluginTest, DeviceHintReserveSurvivesSmallHostBudget) {
  ScopedOffloadOverrides overrides;
  const auto hold =
      HoldSharedPrefetchBuffer(Path("device_hint_budget_hold"), 110);
  if (::testing::Test::HasFatalFailure()) return;

  size_t device_before = 0;
  size_t host_before = 0;
  MoeArenaBytes(&device_before, &host_before);
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "", 1);
  unsetenv("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB");
  // 1024 MiB device hint -> 1024 + 128 + 256 + 768 = 2176 MiB reserve.
  // 2208 MiB free leaves 32 MiB: 1 device arena (10 MiB) + 5 hosted (20 MiB).
  // A 20 MiB pinned host budget allows only 2 hosted arenas, so the budget is
  // unmet, but the device-hint floor keeps the 2176 MiB reserve intact.
  SetMoePostArenaDeviceBytesForBuild(uint64_t{1024} << 20);
  SetMoeDeviceFreeBytesForTest(int64_t{2208} << 20);
  SetMoeHostPinnedBudgetBytesForTest(
      static_cast<int64_t>(host_before + (size_t{20} << 20)));

  OffloadBatch batch;
  std::string log;
  {
    ScopedStderrCapture capture;
    batch.Load(Path("device_hint_small_budget"), 6, 111);
    log = capture.Finish();
  }
  SetMoePostArenaHintForBuild(0);
  if (::testing::Test::HasFatalFailure()) return;

  EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0}));
  for (size_t i = 1; i < batch.layers.size(); ++i) {
    SCOPED_TRACE(::testing::Message() << "hosted layer " << i);
    const MoeArenaOffloadInfo info = batch.Info(i);
    EXPECT_FALSE(info.on_device);
    EXPECT_NE(info.stage_buffer, nullptr);
    EXPECT_GE(info.stage_slots, 2);
    EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast);
    EXPECT_NE(info.pinned_memory, nullptr);
  }
  size_t device_after = 0;
  size_t host_after = 0;
  MoeArenaBytes(&device_after, &host_after);
  EXPECT_GT(host_after - host_before, size_t{20} << 20);
  EXPECT_NE(log.find("reserve 2176.0 of 2176.0 MiB"), std::string::npos) << log;
  EXPECT_NE(log.find("(over the budget)"), std::string::npos) << log;
  EXPECT_NE(log.find("[LiteRtNvidiaMoe] WARNING: the hosted arenas ("),
            std::string::npos)
      << log;
  EXPECT_NE(log.find("exceed the pinned host budget"), std::string::npos)
      << log;
  EXPECT_NE(log.find("the reserve of 2176.0 MiB is kept"), std::string::npos)
      << log;

  // The over-budget staged hosted arenas still execute cleanly.
  SetMoePromoteOverrideForTest(0);
  BlockRig rig(kOffloadShape, 1);
  ASSERT_TRUE(rig.ok());
  for (size_t i = 0; i < batch.layers.size(); ++i) {
    EXPECT_EQ(rig.Enqueue(batch.attached[i].get(), 1, nullptr), 0) << i;
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// First-run all-device completion promotes every hosted arena and drops every
// offload buffer when all movable arenas fit with at least
// LITERT_NVIDIA_MOE_ALL_DEVICE_FREE_MB (default 96 MiB) free, while keeping
// the 512 MiB headroom whenever the floor is not met or disabled.
TEST_P(MoePluginTest, AllDeviceCompletionPromotesEverything) {
  ScopedOffloadOverrides overrides;
  const auto hold = HoldSharedPrefetchBuffer(Path("all_device_hold"), 115);
  if (::testing::Test::HasFatalFailure()) return;
  BlockRig rig(kOffloadShape, 1);
  ASSERT_TRUE(rig.ok());

  // 1. Default 96 MiB all-device floor: 150 MiB free + 20 MiB released - 50
  // MiB (five 10 MiB arenas) = 120 MiB >= 96 MiB (well below 512 MiB) -> all
  // arenas promote and drop their offload buffers.
  {
    ScopedOffloadOverrides::Reset();
    SetMoeAllDeviceFreeMbOverrideForTest(-1);
    size_t device_before = 0;
    size_t host_before = 0;
    MoeArenaBytes(&device_before, &host_before);
    OffloadBatch batch;
    LoadSpilledBatch(Path("all_device_default"), 116, &batch);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0}));

    SetMoeDeviceFreeBytesForTest(int64_t{150} << 20);
    std::string log;
    {
      ScopedStderrCapture capture;
      EXPECT_EQ(rig.Enqueue(batch.attached[0].get(), 1, nullptr), 0);
      log = capture.Finish();
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0, 1, 2, 3, 4, 5}));
    for (size_t i = 0; i < batch.layers.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "all-device layer " << i);
      const MoeArenaOffloadInfo info = batch.Info(i);
      EXPECT_TRUE(info.on_device);
      EXPECT_EQ(info.stage_buffer, nullptr);
      EXPECT_EQ(info.stage_slots, 0);
      EXPECT_EQ(info.prefetch_bytes, 0u);
      EXPECT_EQ(info.pinned_memory, nullptr);
    }
    size_t device_after = 0;
    size_t host_after = 0;
    MoeArenaBytes(&device_after, &host_after);
    EXPECT_EQ(host_after, host_before);
    EXPECT_GT(device_after - device_before, 6 * kOffloadArenaAtLeast);
    EXPECT_NE(log.find("[LiteRtNvidiaMoe] first run: all arenas promoted, "
                       "120.0 MiB free after (all-device floor 96.0 MiB)"),
              std::string::npos)
        << log;
    for (size_t i = 0; i < batch.layers.size(); ++i) {
      EXPECT_EQ(rig.Enqueue(batch.attached[i].get(), 1, nullptr), 0) << i;
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  // 2. Floor above the all-device free margin (500 > 494 MiB at 524 MiB free)
  // stays on the 512 MiB tier ladder: 2 promoted, 3 hosted with buffers.
  {
    ScopedOffloadOverrides::Reset();
    SetMoeAllDeviceFreeMbOverrideForTest(500);
    OffloadBatch batch;
    LoadSpilledBatch(Path("all_device_high_floor"), 117, &batch);
    if (::testing::Test::HasFatalFailure()) return;

    SetMoeDeviceFreeBytesForTest(int64_t{524} << 20);
    std::string log;
    {
      ScopedStderrCapture capture;
      EXPECT_EQ(rig.Enqueue(batch.attached[0].get(), 1, nullptr), 0);
      log = capture.Finish();
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0, 1, 3}));
    for (const int i : {2, 4, 5}) {
      const MoeArenaOffloadInfo info = batch.Info(i);
      EXPECT_FALSE(info.on_device) << i;
      EXPECT_NE(info.stage_buffer, nullptr) << i;
      EXPECT_GE(info.prefetch_bytes, kOffloadArenaAtLeast) << i;
      EXPECT_NE(info.pinned_memory, nullptr) << i;
    }
    EXPECT_EQ(log.find("all arenas promoted"), std::string::npos) << log;
    EXPECT_NE(log.find("plan tier 3 with 512.0 MiB headroom"),
              std::string::npos)
        << log;
  }

  // 3. Floor 0 disables all-device completion: at 150 MiB free (< 512 MiB
  // headroom), no hosted arena is promoted.
  {
    ScopedOffloadOverrides::Reset();
    SetMoeAllDeviceFreeMbOverrideForTest(0);
    OffloadBatch batch;
    LoadSpilledBatch(Path("all_device_disabled"), 118, &batch);
    if (::testing::Test::HasFatalFailure()) return;

    SetMoeDeviceFreeBytesForTest(int64_t{150} << 20);
    EXPECT_EQ(rig.Enqueue(batch.attached[0].get(), 1, nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(batch.OnDevice(), (std::vector<int>{0}));
  }
}

// The waves the kernels run a staged layer block in are those the planner
// counts when it sizes a stage.
TEST_P(MoePluginTest, StageWavesMatchThePlanner) {
  if (std::strcmp(GetParam(), "") != 0) {
    GTEST_SKIP() << "Runs once: no arena is loaded.";
  }
  struct Routing {
    int32_t experts;
    int32_t top_k;
  };
  int waved = 0;
  for (const Routing layer :
       {Routing{128, 8}, Routing{64, 2}, Routing{16, 2}}) {
    for (int32_t rows = 0; rows <= 9; ++rows) {
      for (int32_t slots = 0; slots <= 66; ++slots) {
        for (const int group_rows : {0, 1}) {
          for (const int slot_rows : {0, 1}) {
            const LiteRtNvidiaMoeShape shape = {
                rows, layer.top_k, layer.experts, 704, 128, 1};
            LiteRtNvidiaMoeArena arena{};
            arena.compact_scales = 1;
            arena.group_rows = group_rows;
            // The kernels group the rows of a launch of two or more.
            const bool grouped = group_rows != 0 && slot_rows == 0 && rows >= 2;
            const int32_t waves = LiteRtNvidiaMoeBlockStageWaves(
                &shape, &arena, slots, slot_rows);
            EXPECT_EQ(waves,
                      MoeStageWavesForTest(rows, layer.top_k, layer.experts,
                                           slots, grouped))
                << rows << " rows, top_k " << layer.top_k << ", "
                << layer.experts << " experts, " << slots << " slots, grouped "
                << grouped;
            waved += waves > 1;
          }
        }
      }
    }
  }
  EXPECT_GT(waved, 0);
}

TEST_P(MoePluginTest, SoftcapSerializationAndEnqueueMatchesReference) {
  constexpr int kExperts = 16, kTopK = 4, kDim = 128, kHidden = 64;
  const std::vector<Layer> layers = WriteModel(
      Path("softcap_silu"), {kExperts, kDim, kHidden, /*dense_hidden=*/64, 0},
      1, 83, /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  MoeExpertSource source = layers[0].source;
  source.router_scale_type = -1;
  source.dense_scale_type = -1;
  source.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    source.offsets[i] = 0;
    source.sizes[i] = 0;
  }

  const auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  const auto build_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneBuild*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  };
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);

  const auto to_bf16 = [](float v) -> uint16_t {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
  };
  const auto from_bf16 = [](uint16_t h) -> float {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
  };
  const auto decode_int4 = [](const std::vector<uint8_t>& w, size_t idx) {
    const int nibble = (w[idx / 2] >> (4 * (idx % 2))) & 0xf;
    return nibble >= 8 ? nibble - 16 : nibble;
  };
  const auto dot_compact = [&](const std::vector<uint8_t>& w,
                               const std::vector<uint8_t>& frac,
                               const std::vector<uint16_t>& maxima, int row,
                               int k, const std::vector<float>& x) {
    const int blocks = k / 32;
    const float row_max = HalfBitsToFloat(maxima[row]);
    float total = 0.0f;
    for (int b = 0; b < blocks; ++b) {
      float partial = 0.0f;
      for (int c = b * 32; c < (b + 1) * 32; ++c) {
        partial = std::fma(x[c],
                           static_cast<float>(decode_int4(
                               w, static_cast<size_t>(row) * k + c)),
                           partial);
      }
      const float scale =
          row_max * (1.0f / 255.0f) *
          static_cast<float>(frac[static_cast<size_t>(row) * blocks + b]);
      total += partial * scale;
    }
    return total;
  };

  std::vector<float> expert_scale(kExperts);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.7f + 0.02f * e;
  const DeviceBytes d_scale = ToDevice(expert_scale.data(), kExperts * 4);
  ASSERT_TRUE(d_scale);

  // Verify both capped (4.0, 25.0) and uncapped (0.0, 0.0) across decode (1),
  // grouped verify (4), and prefill (32) in both device and host placements.
  std::vector<uint16_t> capped_decode;
  std::vector<uint16_t> uncapped_decode;
  for (const auto [gate_cap, up_cap] :
       {std::pair<float, float>{4.0f, 25.0f}, {0.0f, 0.0f}}) {
    SCOPED_TRACE(::testing::Message()
                 << "gate_softcap=" << gate_cap << " up_softcap=" << up_cap);
    const std::unique_ptr<nvinfer1::IPluginV3> built(
        CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                        false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                        true, false, /*logits_fp32=*/false, gate_cap, up_cap));
    ASSERT_NE(built, nullptr);
    const auto* fields = runtime_of(built.get())->getFieldsToSerialize();
    ASSERT_EQ(fields->nbFields, gate_cap > 0.0f ? 22 : 20);
    const std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
        "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    const auto attached = Attach(restored.get());
    ASSERT_NE(attached, nullptr);

    for (const int rows : {1, 4, 32}) {
      SCOPED_TRACE(::testing::Message() << "rows=" << rows);
      std::vector<uint16_t> x(static_cast<size_t>(rows) * kDim);
      for (size_t i = 0; i < x.size(); ++i) {
        const int centered =
            static_cast<int>((i * 19 + static_cast<size_t>(rows) * 11) % 89) -
            44;
        // Large scale so gate/up dots strongly exceed 4.0 and 25.0.
        x[i] = to_bf16(static_cast<float>(centered) * 0.6f);
      }
      std::vector<int32_t> top_idx(static_cast<size_t>(rows) * kTopK);
      std::vector<float> top_w(static_cast<size_t>(rows) * kTopK);
      for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < kTopK; ++j) {
          top_idx[static_cast<size_t>(r) * kTopK + j] =
              (r * 3 + j * 5) % kExperts;
          top_w[static_cast<size_t>(r) * kTopK + j] = 0.15f + 0.1f * j;
        }
      }
      const size_t y_bytes = static_cast<size_t>(rows) * kDim * 2;
      const DeviceBytes d_x = ToDevice(x.data(), y_bytes);
      const DeviceBytes d_idx = ToDevice(top_idx.data(), top_idx.size() * 4);
      const DeviceBytes d_w = ToDevice(top_w.data(), top_w.size() * 4);
      const DeviceBytes d_y = ToDevice(nullptr, y_bytes);
      ASSERT_TRUE(d_x && d_idx && d_w && d_y);

      nvinfer1::DynamicPluginTensorDesc dyn_in[4] = {};
      dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, kDim};
      dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
      dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, kTopK};
      dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
      dyn_in[2].desc.dims = nvinfer1::Dims3{1, rows, kTopK};
      dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
      dyn_in[3].desc.dims = nvinfer1::Dims{1, {kExperts}};
      dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
      for (auto& d : dyn_in) d.min = d.opt = d.max = d.desc.dims;
      nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
      const size_t ws_bytes =
          build_of(restored.get())->getWorkspaceSize(dyn_in, 4, &dyn_out, 1);
      ASSERT_GT(ws_bytes, 0u);
      const DeviceBytes d_ws = ToDevice(nullptr, ws_bytes);
      ASSERT_TRUE(d_ws);

      nvinfer1::PluginTensorDesc descs[4] = {dyn_in[0].desc, dyn_in[1].desc,
                                             dyn_in[2].desc, dyn_in[3].desc};
      nvinfer1::PluginTensorDesc out_desc = descs[0];
      const void* in[4] = {d_x.get(), d_w.get(), d_idx.get(), d_scale.get()};
      void* out[1] = {d_y.get()};
      ASSERT_EQ(runtime_of(attached.get())
                    ->enqueue(descs, &out_desc, in, out, d_ws.get(), nullptr),
                0);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> got(x.size());
      ASSERT_EQ(
          cudaMemcpy(got.data(), d_y.get(), y_bytes, cudaMemcpyDeviceToHost),
          cudaSuccess);
      if (rows == 1) {
        if (gate_cap > 0.0f) {
          capped_decode = got;
        } else {
          uncapped_decode = got;
        }
      }

      // Compare against FP32 CPU reference using the same compact scales.
      const Layer& layer = layers[0];
      std::vector<float> xr(kDim);
      std::vector<float> hidden(kHidden);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < kDim; ++c) {
          xr[c] = from_bf16(x[static_cast<size_t>(r) * kDim + c]);
        }
        std::vector<float> expected(kDim, 0.0f);
        std::vector<double> abs_sum(kDim, 0.0);
        for (int j = 0; j < kTopK; ++j) {
          const int e = top_idx[static_cast<size_t>(r) * kTopK + j];
          const float w =
              top_w[static_cast<size_t>(r) * kTopK + j] * expert_scale[e];
          for (int o = 0; o < kHidden; ++o) {
            const int row = o * kExperts + e;
            const float g = dot_compact(layer.gate, layer.gate_fractions,
                                        layer.gate_max, row, kDim, xr);
            const float u = dot_compact(layer.up, layer.up_fractions,
                                        layer.up_max, row, kDim, xr);
            const float gc =
                gate_cap > 0.0f ? gate_cap * std::tanh(g / gate_cap) : g;
            const float uc = up_cap > 0.0f ? up_cap * std::tanh(u / up_cap) : u;
            hidden[o] = (gc / (1.0f + std::exp(-g))) * uc;
          }
          for (int o = 0; o < kDim; ++o) {
            const float delta =
                w * dot_compact(layer.down, layer.down_fractions,
                                layer.down_max, o * kExperts + e, kHidden,
                                hidden);
            expected[o] += delta;
            abs_sum[o] += std::fabs(static_cast<double>(delta));
          }
        }
        double err = 0.0;
        double norm = 0.0;
        for (int o = 0; o < kDim; ++o) {
          const float actual =
              from_bf16(got[static_cast<size_t>(r) * kDim + o]);
          ASSERT_TRUE(std::isfinite(actual));
          err += static_cast<double>(actual - expected[o]) *
                 (actual - expected[o]);
          norm += abs_sum[o] * abs_sum[o];
        }
        const double tol = rows > 8 ? 2.5e-2 : 1e-2;
        EXPECT_LE(std::sqrt(err), tol * std::sqrt(norm) + 1e-3)
            << "r=" << r << " rel=" << std::sqrt(err / std::max(norm, 1e-30));
      }
    }
  }
  EXPECT_NE(capped_decode, uncapped_decode);
}

// What the tests below have answer the loader's requests for page-locked
// memory in the driver's place (CudaPageLockCallForTest): the status it
// answers with, how often it was asked, how often the driver's own call
// failed, and whether the call that fails left its error behind.
std::atomic<int> g_page_lock_answer{0};
std::atomic<int> g_page_lock_calls{0};
std::atomic<int> g_page_lock_failures{0};
std::atomic<bool> g_page_lock_left_error{false};

// Answers g_page_lock_answer and gives no memory, after a cudaMallocHost
// that fails: a failed call leaves its error behind for cudaGetLastError,
// and so does this one.
int AnswerPageLock(void** data, size_t bytes) {
  static_cast<void>(bytes);
  g_page_lock_calls.fetch_add(1);
  *data = nullptr;
  // More than any host has: the driver refuses at once.
  void* unused = nullptr;
  if (cudaMallocHost(&unused, size_t{1} << 60) == cudaSuccess) {
    cudaFreeHost(unused);
  }
  g_page_lock_left_error.store(cudaPeekAtLastError() != cudaSuccess);
  return g_page_lock_answer.load();
}

// The driver's own call, counted.
int CountPageLock(void** data, size_t bytes) {
  g_page_lock_calls.fetch_add(1);
  const cudaError_t status = cudaMallocHost(data, bytes);
  if (status != cudaSuccess) g_page_lock_failures.fetch_add(1);
  return static_cast<int>(status);
}

// Has the loader ask for page-locked buffers, whatever the environment of
// the run says and whatever the driver refused before, and has `call` answer
// in the driver's place. Puts back, when it goes, the environment, the
// refusal that was remembered, the driver's call and a CUDA with no error
// left behind.
class ScopedPageLockCall {
 public:
  ScopedPageLockCall(CudaPageLockCall call, int answer)
      : refused_(PinnedUploadBuffersRefused().exchange(false)) {
    if (const char* pinned = std::getenv(kPinnedUploadBuffersEnv)) {
      had_pinned_ = true;
      pinned_ = pinned;
    }
    setenv(kPinnedUploadBuffersEnv, "1", 1);
    static_cast<void>(cudaGetLastError());
    Use(call, answer);
  }
  ~ScopedPageLockCall() {
    CudaPageLockCallForTest().store(nullptr);
    PinnedUploadBuffersRefused().store(refused_);
    if (had_pinned_) {
      setenv(kPinnedUploadBuffersEnv, pinned_.c_str(), 1);
    } else {
      unsetenv(kPinnedUploadBuffersEnv);
    }
    static_cast<void>(cudaGetLastError());
  }

  // `call` from here on, with `answer` and the counts starting over.
  void Use(CudaPageLockCall call, int answer) {
    g_page_lock_answer.store(answer);
    g_page_lock_calls.store(0);
    g_page_lock_failures.store(0);
    g_page_lock_left_error.store(false);
    CudaPageLockCallForTest().store(call);
  }

 private:
  const bool refused_;
  bool had_pinned_ = false;
  std::string pinned_;
};

// A driver that refuses page-locked memory for a buffer of the loader, with
// either status a refusal comes with: the arena is loaded through pageable
// buffers, the error of the refusal is not left behind, and the driver is
// not asked again.
TEST_P(MoePluginTest, PageLockRefusalLeavesTheLoaderBuffersPageable) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "device", 1);
  // The one arena of each batch below is loaded on this thread.
  ClearAnnouncedMoeArenasForTest();
  int seed = 400;
  for (const int status :
       {kCudaErrorMemoryAllocation, kCudaErrorAlreadyMapped}) {
    SCOPED_TRACE(status);
    const std::vector<Layer> layers =
        WriteModel(Path("page_lock_refused_" + std::to_string(status)),
                   {16, 704, 128, 96, 0}, 1, ++seed);
    ASSERT_EQ(layers.size(), 1u);
    const Layer& layer = layers[0];
    ScopedPageLockCall call(AnswerPageLock, status);
    LiteRtNvidiaMoeArena arena{};
    bool on_device = false;
    ASSERT_TRUE(LoadMoeArena(layer.source, layer.shape.experts,
                             layer.shape.model_dim, layer.shape.hidden_dim,
                             &arena, &on_device));
    // The refusal left its error behind, and the loader took it away.
    EXPECT_TRUE(g_page_lock_left_error.load());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    // Asked once, for the first buffer: the ones after it are pageable
    // unasked.
    EXPECT_EQ(g_page_lock_calls.load(), 1);
    EXPECT_TRUE(PinnedUploadBuffersRefused().load());
    ExpectArena(layer, /*expect_device=*/true, ExpertMajor());
  }
}

// Any other error of cudaMallocHost fails the load and is not taken for a
// refusal: nothing is remembered, and the load after it asks the driver, is
// given page-locked buffers and succeeds.
TEST_P(MoePluginTest, AnotherPageLockErrorFailsTheLoadAndIsNotRemembered) {
  setenv("LITERT_NVIDIA_MOE_PLACEMENT", "device", 1);
  // The one arena of each batch below is loaded on this thread.
  ClearAnnouncedMoeArenasForTest();
  const std::vector<Layer> layers =
      WriteModel(Path("page_lock_failed"), {16, 704, 128, 96, 0}, 1, 403);
  ASSERT_EQ(layers.size(), 1u);
  const Layer& layer = layers[0];
  ScopedPageLockCall call(AnswerPageLock,
                          static_cast<int>(cudaErrorInvalidValue));
  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  {
    ScopedStderrCapture capture;
    EXPECT_FALSE(LoadMoeArena(layer.source, layer.shape.experts,
                              layer.shape.model_dim, layer.shape.hidden_dim,
                              &arena, &on_device));
    const std::string log = capture.Finish();
    EXPECT_NE(log.find("failed: cudaMallocHost failed: "), std::string::npos)
        << log;
  }
  EXPECT_EQ(g_page_lock_calls.load(), 1);
  EXPECT_FALSE(PinnedUploadBuffersRefused().load());
  // The error the failing call left behind is this test's to take away.
  static_cast<void>(cudaGetLastError());

  call.Use(CountPageLock, 0);
  ExpectArena(layer, /*expect_device=*/true, ExpertMajor());
  EXPECT_GT(g_page_lock_calls.load(), 0);
  EXPECT_EQ(g_page_lock_failures.load(), 0);
  EXPECT_FALSE(PinnedUploadBuffersRefused().load());
}

// --- §7 Dynamic storage-tier streaming tests for tfl.custom("moe") ----------

class InMemoryPoolBankSource final
    : public weight_loader::streaming::ExpertRecordSource {
 public:
  InMemoryPoolBankSource(
      const weight_loader::streaming::ExpertRecordLayout& layout,
      std::vector<uint8_t> bank,
      weight_loader::streaming::IoExecutor* executor)
      : layout_(layout), bank_(std::move(bank)), executor_(executor) {}

  void FailExpert(int32_t expert, LiteRtStatus status) {
    fail_expert_.store(expert, std::memory_order_release);
    fail_status_.store(status, std::memory_order_release);
  }

  const weight_loader::streaming::ExpertRecordLayout& layout() const override {
    return layout_;
  }
  bool direct_io() const override { return false; }

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    if (expert >= layout_.num_experts || dst == nullptr ||
        reinterpret_cast<uintptr_t>(dst) % layout_.record_alignment != 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (static_cast<int32_t>(expert) ==
        fail_expert_.load(std::memory_order_acquire)) {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
      return fail_status_.load(std::memory_order_acquire);
    }
    const size_t off = static_cast<size_t>(expert) * layout_.record_stride;
    std::memcpy(dst, bank_.data() + off, layout_.record_stride);
    reads_.fetch_add(1, std::memory_order_relaxed);
    bytes_read_.fetch_add(layout_.record_stride, std::memory_order_relaxed);
    return kLiteRtStatusOk;
  }

  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    if (executor_ == nullptr) {
      done(ReadRecord(expert, dst));
      return;
    }
    executor_->Submit(
        [this, expert, dst, done = std::move(done)](bool cancelled) {
          done(cancelled ? kLiteRtStatusCancelled : ReadRecord(expert, dst));
        });
  }

  weight_loader::streaming::StreamCounters counters() const override {
    weight_loader::streaming::StreamCounters c;
    c.reads = reads_.load(std::memory_order_relaxed);
    c.bytes_read = bytes_read_.load(std::memory_order_relaxed);
    c.read_errors = read_errors_.load(std::memory_order_relaxed);
    return c;
  }

 private:
  weight_loader::streaming::ExpertRecordLayout layout_;
  std::vector<uint8_t> bank_;
  weight_loader::streaming::IoExecutor* executor_;
  std::atomic<int32_t> fail_expert_{-1};
  std::atomic<LiteRtStatus> fail_status_{kLiteRtStatusOk};
  std::atomic<uint64_t> reads_{0};
  std::atomic<uint64_t> bytes_read_{0};
  std::atomic<uint64_t> read_errors_{0};
};

// Packs the six expert pieces from a resident model file written by WriteModel
// into expert-major "odml.moe_expert_records.v1" records (input order 3..8,
// each field 16-byte padded, record_stride multiple of 4096).
bool BuildMoeExpertRecordsBankFromResident(const MoeExpertSource& resident,
                                           int32_t experts, int32_t model_dim,
                                           int32_t hidden_dim,
                                           std::vector<uint8_t>* bank_out,
                                           uint32_t* record_stride_out) {
  std::FILE* f = std::fopen(resident.model_path.c_str(), "rb");
  if (f == nullptr) return false;
  std::vector<uint8_t> pieces[6];
  for (int i = 0; i < 6; ++i) {
    pieces[i].resize(static_cast<size_t>(resident.sizes[i]));
    if (std::fseek(f, static_cast<long>(resident.offsets[i]), SEEK_SET) != 0 ||
        std::fread(pieces[i].data(), 1, pieces[i].size(), f) !=
            pieces[i].size()) {
      std::fclose(f);
      return false;
    }
  }
  std::fclose(f);

  // Input order 3..8 = [gate_w(0), gate_s(3), up_w(1), up_s(4), down_w(2),
  // down_s(5)].
  const int piece_idx[6] = {0, 3, 1, 4, 2, 5};
  const size_t channels[6] = {
      static_cast<size_t>(hidden_dim), static_cast<size_t>(hidden_dim),
      static_cast<size_t>(hidden_dim), static_cast<size_t>(hidden_dim),
      static_cast<size_t>(model_dim),  static_cast<size_t>(model_dim),
  };
  size_t row_bytes[6] = {};
  size_t field_off[6] = {};
  size_t cursor = 0;
  for (int k = 0; k < 6; ++k) {
    const size_t rows = channels[k] * static_cast<size_t>(experts);
    row_bytes[k] = pieces[piece_idx[k]].size() / rows;
    cursor = (cursor + 15u) / 16u * 16u;
    field_off[k] = cursor;
    cursor += channels[k] * row_bytes[k];
  }
  const size_t stride = ((cursor + 15u) / 16u * 16u + 4095u) / 4096u * 4096u;
  bank_out->assign(static_cast<size_t>(experts) * stride, 0);
  for (int32_t e = 0; e < experts; ++e) {
    uint8_t* rec = bank_out->data() + static_cast<size_t>(e) * stride;
    for (int k = 0; k < 6; ++k) {
      const uint8_t* src = pieces[piece_idx[k]].data();
      uint8_t* dst = rec + field_off[k];
      for (size_t c = 0; c < channels[k]; ++c) {
        const size_t model_row =
            c * static_cast<size_t>(experts) + static_cast<size_t>(e);
        std::memcpy(dst + c * row_bytes[k], src + model_row * row_bytes[k],
                    row_bytes[k]);
      }
    }
  }
  *record_stride_out = static_cast<uint32_t>(stride);
  return true;
}

class SessionPoolBinder final : public MoePoolBinder {
 public:
  SessionPoolBinder(std::shared_ptr<MoeStreamSession> session,
                    int32_t pool_slots, int32_t stage_slots)
      : session_(std::move(session)),
        pool_slots_(pool_slots),
        stage_slots_(stage_slots) {}

  bool BindPool(const MoePoolBindSpec& spec,
                MoePoolBinding* out) noexcept override {
    if (session_ == nullptr || out == nullptr) return false;
    MoeStreamSession::PoolGroupSpec s;
    s.external_buffer_id = spec.external_buffer_id;
    s.bank_length = spec.bank_length;
    s.experts = spec.experts;
    s.top_k = spec.top_k;
    s.model_dim = spec.model_dim;
    s.hidden_dim = spec.hidden_dim;
    s.scale_type = spec.scale_type;
    s.weight_encoding = spec.weight_encoding;
    for (int i = 0; i < 3; ++i) s.scale_repeat[i] = spec.scale_repeat[i];
    s.record_stride = spec.record_stride;
    s.record_alignment = 4096;
    s.pool_slots = pool_slots_;
    auto handle_or = session_->AttachPoolGroup(s);
    if (!handle_or) return false;
    last_handle_ = *handle_or;
    out->device_mailbox = handle_or->device_mailbox();
    out->device_pool_slot = handle_or->device_pool_slot();
    out->device_pool_records = handle_or->device_pool_records();
    out->pool_slots = handle_or->pool_slots();
    out->pool_slot_stride = handle_or->pool_slot_stride();
    for (int p = 0; p < 9; ++p) out->piece_offsets[p] = handle_or->piece_offset(p);
    out->compact_scales = handle_or->compact_scales();
    out->weight_bits = handle_or->weight_bits();
    out->centered = handle_or->centered();
    out->stage_slots = stage_slots_;
    out->owner = handle_or->owner();
    return true;
  }

  const MoeStreamSession::PoolGroupHandle& last_handle() const {
    return last_handle_;
  }

 private:
  std::shared_ptr<MoeStreamSession> session_;
  int32_t pool_slots_;
  int32_t stage_slots_;
  MoeStreamSession::PoolGroupHandle last_handle_;
};

std::string StreamingTestPath(const char* name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/moe_stream_" + name +
         ".bin";
}

uint16_t FloatToBf16Bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

std::vector<uint16_t> RunPlainMoePlugin(nvinfer1::IPluginV3* proto_for_ws,
                                        nvinfer1::IPluginV3* attached,
                                        int32_t rows, int32_t experts,
                                        int32_t top_k, int32_t model_dim,
                                        const std::vector<uint16_t>& x,
                                        const std::vector<float>& top_w,
                                        const std::vector<int32_t>& top_idx,
                                        const std::vector<float>& expert_scale,
                                        cudaStream_t stream,
                                        int32_t* enqueue_rc_out = nullptr) {
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      proto_for_ws->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      attached->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  const size_t y_bytes = static_cast<size_t>(rows) * model_dim * 2;
  const DeviceBytes d_x = ToDevice(x.data(), y_bytes);
  const DeviceBytes d_w = ToDevice(top_w.data(), top_w.size() * sizeof(float));
  const DeviceBytes d_idx =
      ToDevice(top_idx.data(), top_idx.size() * sizeof(int32_t));
  const DeviceBytes d_scale =
      ToDevice(expert_scale.data(), expert_scale.size() * sizeof(float));
  const DeviceBytes d_y = ToDevice(nullptr, y_bytes);
  EXPECT_TRUE(d_x && d_w && d_idx && d_scale && d_y);

  nvinfer1::DynamicPluginTensorDesc dyn_in[4] = {};
  dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, model_dim};
  dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
  dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, top_k};
  dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
  dyn_in[2].desc.dims = nvinfer1::Dims3{1, rows, top_k};
  dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
  dyn_in[3].desc.dims = nvinfer1::Dims{1, {experts}};
  dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
  for (auto& d : dyn_in) d.min = d.opt = d.max = d.desc.dims;
  nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
  const size_t ws_bytes = build->getWorkspaceSize(dyn_in, 4, &dyn_out, 1);
  EXPECT_GT(ws_bytes, 0u);
  const DeviceBytes d_ws = ToDevice(nullptr, ws_bytes);
  EXPECT_TRUE(d_ws);

  nvinfer1::PluginTensorDesc descs[4] = {dyn_in[0].desc, dyn_in[1].desc,
                                         dyn_in[2].desc, dyn_in[3].desc};
  nvinfer1::PluginTensorDesc out_desc = descs[0];
  const void* in[4] = {d_x.get(), d_w.get(), d_idx.get(), d_scale.get()};
  void* out[1] = {d_y.get()};
  const int32_t rc =
      rt->enqueue(descs, &out_desc, in, out, d_ws.get(), stream);
  if (enqueue_rc_out != nullptr) *enqueue_rc_out = rc;
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> got(static_cast<size_t>(rows) * model_dim, 0);
  EXPECT_EQ(cudaMemcpy(got.data(), d_y.get(), y_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  return got;
}

TEST(MoePluginStreamingTest, StreamedExpertsMatchResidentBitExact) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;

  const std::string path = StreamingTestPath("bit_exact");
  const std::vector<Layer> layers = WriteModel(
      path, {kExperts, kDim, kHidden, /*dense_hidden=*/64, /*scale_type=*/0}, 1,
      101, /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  MoeExpertSource resident = layers[0].source;
  resident.router_scale_type = -1;
  resident.dense_scale_type = -1;
  resident.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    resident.offsets[i] = 0;
    resident.sizes[i] = 0;
  }

  std::vector<uint8_t> bank;
  uint32_t record_stride = 0;
  ASSERT_TRUE(BuildMoeExpertRecordsBankFromResident(
      resident, kExperts, kDim, kHidden, &bank, &record_stride));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  // Resident reference plugin via runtime-local creator.
  auto res_creator = NewMoePluginCreator(/*loading_enabled=*/true);
  const std::unique_ptr<nvinfer1::IPluginV3> res_built(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, resident));
  ASSERT_NE(res_built, nullptr);
  auto* res_rt_fields =
      static_cast<nvinfer1::IPluginV3OneRuntime*>(
          res_built->getCapabilityInterface(
              nvinfer1::PluginCapabilityType::kRUNTIME))
          ->getFieldsToSerialize();
  const std::unique_ptr<nvinfer1::IPluginV3> res_runtime(
      res_creator->createPlugin("moe", res_rt_fields,
                                nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(res_runtime, nullptr);
  const auto res_attached = Attach(res_runtime.get());
  ASSERT_NE(res_attached, nullptr);

  std::vector<float> expert_scale(kExperts);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.5f + 0.03f * e;

  // Test two pool sizes including the minimum (pool_slots == top_k).
  for (const int32_t pool_slots : {kTopK, kExperts / 2}) {
    SCOPED_TRACE(::testing::Message() << "pool_slots=" << pool_slots);
    auto factory = [&](uint32_t,
                       const weight_loader::streaming::ExpertRecordLayout& l,
                       uint64_t, weight_loader::streaming::IoExecutor* exec)
        -> Expected<
            std::unique_ptr<weight_loader::streaming::ExpertRecordSource>> {
      return std::unique_ptr<weight_loader::streaming::ExpertRecordSource>(
          std::make_unique<InMemoryPoolBankSource>(l, bank, exec));
    };
    MoeStreamSessionConfig cfg;
    cfg.heartbeat_period_us = 1000;
    cfg.watchdog_timeout_ms = 5000;
    auto session_or = MoeStreamSession::Create(
        cfg, factory, CreateCudaMoeStreamDeviceBackend());
    ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
    auto session = *session_or;
    SessionPoolBinder binder(session, pool_slots, /*stage_slots=*/kTopK);

    MoeExpertSource streamed;
    streamed.scale_type = resident.scale_type;
    for (int i = 0; i < 6; ++i) streamed.sizes[i] = resident.sizes[i];
    streamed.stream_external_buffer_id = 11;
    streamed.stream_record_stride = record_stride;

    const std::unique_ptr<nvinfer1::IPluginV3> str_built(
        CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, streamed));
    ASSERT_NE(str_built, nullptr);
    auto* str_fields =
        static_cast<nvinfer1::IPluginV3OneRuntime*>(
            str_built->getCapabilityInterface(
                nvinfer1::PluginCapabilityType::kRUNTIME))
            ->getFieldsToSerialize();
    auto str_creator = NewMoePluginCreator(/*loading_enabled=*/true, &binder);
    const std::unique_ptr<nvinfer1::IPluginV3> str_runtime(
        str_creator->createPlugin("moe", str_fields,
                                  nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(str_runtime, nullptr);
    const auto str_attached = Attach(str_runtime.get());
    ASSERT_NE(str_attached, nullptr);

    // Decode (1), verify (4), and prefill waves (32).
    for (const int32_t rows : {1, 4, 32}) {
      SCOPED_TRACE(::testing::Message() << "rows=" << rows);
      std::vector<uint16_t> x(static_cast<size_t>(rows) * kDim);
      for (size_t i = 0; i < x.size(); ++i) {
        const int v = static_cast<int>((i * 13 + rows * 7) % 61) - 30;
        x[i] = FloatToBf16Bits(static_cast<float>(v) * 0.08f);
      }
      std::vector<int32_t> top_idx(static_cast<size_t>(rows) * kTopK);
      std::vector<float> top_w(static_cast<size_t>(rows) * kTopK);
      for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < kTopK; ++j) {
          top_idx[static_cast<size_t>(r) * kTopK + j] =
              (r * 3 + j * 5) % kExperts;
          top_w[static_cast<size_t>(r) * kTopK + j] = 0.2f + 0.05f * j;
        }
      }
      const std::vector<uint16_t> expected =
          RunPlainMoePlugin(res_runtime.get(), res_attached.get(), rows,
                            kExperts, kTopK, kDim, x, top_w, top_idx,
                            expert_scale, stream);
      const std::vector<uint16_t> actual =
          RunPlainMoePlugin(str_runtime.get(), str_attached.get(), rows,
                            kExperts, kTopK, kDim, x, top_w, top_idx,
                            expert_scale, stream);
      EXPECT_EQ(actual, expected);
      EXPECT_TRUE(session->CheckStatus().HasValue());
    }
    session->Stop();
  }
  cudaStreamDestroy(stream);
  std::remove(path.c_str());
}

TEST(MoePluginStreamingTest, PureHitLaunchesRingNoDoorbell) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;

  const std::string path = StreamingTestPath("pure_hit");
  const std::vector<Layer> layers = WriteModel(
      path, {kExperts, kDim, kHidden, /*dense_hidden=*/64, /*scale_type=*/0}, 1,
      103, /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  MoeExpertSource resident = layers[0].source;
  resident.router_scale_type = -1;
  resident.dense_scale_type = -1;
  resident.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    resident.offsets[i] = 0;
    resident.sizes[i] = 0;
  }

  std::vector<uint8_t> bank;
  uint32_t record_stride = 0;
  ASSERT_TRUE(BuildMoeExpertRecordsBankFromResident(
      resident, kExperts, kDim, kHidden, &bank, &record_stride));

  auto factory = [&](uint32_t,
                     const weight_loader::streaming::ExpertRecordLayout& l,
                     uint64_t, weight_loader::streaming::IoExecutor* exec)
      -> Expected<
          std::unique_ptr<weight_loader::streaming::ExpertRecordSource>> {
    return std::unique_ptr<weight_loader::streaming::ExpertRecordSource>(
        std::make_unique<InMemoryPoolBankSource>(l, bank, exec));
  };
  MoeStreamSessionConfig cfg;
  auto session_or = MoeStreamSession::Create(
      cfg, factory, CreateCudaMoeStreamDeviceBackend());
  ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
  auto session = *session_or;
  // Pool holds 8 experts while stage holds 4 so we exercise BOTH T0 stage hits
  // AND T1 host-pool hits without ringing any doorbell.
  SessionPoolBinder binder(session, /*pool_slots=*/8, /*stage_slots=*/4);

  MoeExpertSource streamed;
  streamed.scale_type = resident.scale_type;
  for (int i = 0; i < 6; ++i) streamed.sizes[i] = resident.sizes[i];
  streamed.stream_external_buffer_id = 12;
  streamed.stream_record_stride = record_stride;

  const std::unique_ptr<nvinfer1::IPluginV3> built(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, streamed));
  ASSERT_NE(built, nullptr);
  auto* fields = static_cast<nvinfer1::IPluginV3OneRuntime*>(
                     built->getCapabilityInterface(
                         nvinfer1::PluginCapabilityType::kRUNTIME))
                     ->getFieldsToSerialize();
  auto creator = NewMoePluginCreator(/*loading_enabled=*/true, &binder);
  const std::unique_ptr<nvinfer1::IPluginV3> runtime(creator->createPlugin(
      "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  const auto attached = Attach(runtime.get());
  ASSERT_NE(attached, nullptr);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  std::vector<uint16_t> x(kDim, FloatToBf16Bits(0.25f));
  std::vector<float> top_w(kTopK, 0.25f);
  std::vector<float> expert_scale(kExperts, 1.0f);

  // Warm up pool with {0,1,2,3} then {4,5,6,7}.
  const std::vector<int32_t> set_a = {0, 1, 2, 3};
  const std::vector<int32_t> set_b = {4, 5, 6, 7};
  RunPlainMoePlugin(runtime.get(), attached.get(), 1, kExperts, kTopK, kDim, x,
                    top_w, set_a, expert_scale, stream);
  RunPlainMoePlugin(runtime.get(), attached.get(), 1, kExperts, kTopK, kDim, x,
                    top_w, set_b, expert_scale, stream);

  const MoeStreamMetricsSnapshot after_warmup = session->SnapshotMetrics();
  ASSERT_GT(after_warmup.doorbells, 0);

  // Hit-only sequence: repeat T0 stage hits (set_b) and T1 pool hits
  // (alternating set_a / set_b — every stage miss is in the 8-slot host pool).
  for (int step = 0; step < 6; ++step) {
    RunPlainMoePlugin(runtime.get(), attached.get(), 1, kExperts, kTopK, kDim,
                      x, top_w, (step % 2 == 0) ? set_b : set_a, expert_scale,
                      stream);
  }
  const MoeStreamMetricsSnapshot after_hits = session->SnapshotMetrics();
  EXPECT_EQ(after_hits.doorbells, after_warmup.doorbells);
  EXPECT_GT(after_hits.bypassed_doorbells, after_warmup.bypassed_doorbells);
  EXPECT_EQ(after_hits.reads, after_warmup.reads);
  EXPECT_TRUE(session->CheckStatus().HasValue());

  session->Stop();
  cudaStreamDestroy(stream);
  std::remove(path.c_str());
}

TEST(MoePluginStreamingTest, ReadErrorFailsTheLaunchWithoutGarbage) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;

  const std::string path = StreamingTestPath("read_error");
  const std::vector<Layer> layers = WriteModel(
      path, {kExperts, kDim, kHidden, /*dense_hidden=*/64, /*scale_type=*/0}, 1,
      107, /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  MoeExpertSource resident = layers[0].source;
  resident.router_scale_type = -1;
  resident.dense_scale_type = -1;
  resident.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    resident.offsets[i] = 0;
    resident.sizes[i] = 0;
  }

  std::vector<uint8_t> bank;
  uint32_t record_stride = 0;
  ASSERT_TRUE(BuildMoeExpertRecordsBankFromResident(
      resident, kExperts, kDim, kHidden, &bank, &record_stride));

  InMemoryPoolBankSource* raw_source = nullptr;
  auto factory = [&](uint32_t,
                     const weight_loader::streaming::ExpertRecordLayout& l,
                     uint64_t, weight_loader::streaming::IoExecutor* exec)
      -> Expected<
          std::unique_ptr<weight_loader::streaming::ExpertRecordSource>> {
    auto src = std::make_unique<InMemoryPoolBankSource>(l, bank, exec);
    raw_source = src.get();
    return std::unique_ptr<weight_loader::streaming::ExpertRecordSource>(
        std::move(src));
  };
  MoeStreamSessionConfig cfg;
  auto session_or = MoeStreamSession::Create(
      cfg, factory, CreateCudaMoeStreamDeviceBackend());
  ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
  auto session = *session_or;
  SessionPoolBinder binder(session, /*pool_slots=*/kTopK,
                           /*stage_slots=*/kTopK);

  MoeExpertSource streamed;
  streamed.scale_type = resident.scale_type;
  for (int i = 0; i < 6; ++i) streamed.sizes[i] = resident.sizes[i];
  streamed.stream_external_buffer_id = 13;
  streamed.stream_record_stride = record_stride;

  const std::unique_ptr<nvinfer1::IPluginV3> built(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, streamed));
  ASSERT_NE(built, nullptr);
  auto* fields = static_cast<nvinfer1::IPluginV3OneRuntime*>(
                     built->getCapabilityInterface(
                         nvinfer1::PluginCapabilityType::kRUNTIME))
                     ->getFieldsToSerialize();
  auto creator = NewMoePluginCreator(/*loading_enabled=*/true, &binder);
  const std::unique_ptr<nvinfer1::IPluginV3> runtime(creator->createPlugin(
      "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  const auto attached = Attach(runtime.get());
  ASSERT_NE(attached, nullptr);
  ASSERT_NE(raw_source, nullptr);

  // Fail expert 9 on read: all routed experts in this launch are {9, 9, 9, 9}
  // so the output must be exact zeros (no slot-0 fallback garbage) and
  // device_status + CheckStatus() must fail.
  raw_source->FailExpert(9, kLiteRtStatusErrorFileIO);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  std::vector<uint16_t> x(kDim, FloatToBf16Bits(1.0f));
  std::vector<float> top_w(kTopK, 1.0f);
  std::vector<int32_t> top_idx(kTopK, 9);
  std::vector<float> expert_scale(kExperts, 1.0f);

  const std::vector<uint16_t> out = RunPlainMoePlugin(
      runtime.get(), attached.get(), 1, kExperts, kTopK, kDim, x, top_w,
      top_idx, expert_scale, stream);
  for (size_t i = 0; i < out.size(); ++i) {
    EXPECT_EQ(out[i], 0u) << "expected exact zero at col=" << i;
  }
  const auto* mb = binder.last_handle().host_mailbox();
  ASSERT_NE(mb, nullptr);
  EXPECT_NE(MoePoolHostLoadDeviceStatus(mb), 0u);
  auto st = session->CheckStatus();
  ASSERT_FALSE(st.HasValue());
  EXPECT_EQ(st.Error().Status(), kLiteRtStatusErrorFileIO);

  session->Stop();
  cudaStreamDestroy(stream);
  std::remove(path.c_str());
}

TEST(MoePluginStreamingTest, ArenasAreFreedWithTheLastEngine) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 256;
  constexpr int32_t kHidden = 128;

  ClearAnnouncedMoeArenasForTest();
  size_t dev0 = 0;
  size_t host0 = 0;
  MoeArenaBytes(&dev0, &host0);
  size_t free0 = 0;
  size_t total0 = 0;
  ASSERT_EQ(cudaMemGetInfo(&free0, &total0), cudaSuccess);

  const std::string path = StreamingTestPath("arena_lifetime");
  const std::vector<Layer> layers = WriteModel(
      path, {kExperts, kDim, kHidden, /*dense_hidden=*/64, /*scale_type=*/0}, 1,
      109, /*odd_rows=*/false);
  ASSERT_EQ(layers.size(), 1u);
  MoeExpertSource src = layers[0].source;
  src.router_scale_type = -1;
  src.dense_scale_type = -1;
  src.dense_hidden = 0;
  for (int i = 6; i < 14; ++i) {
    src.offsets[i] = 0;
    src.sizes[i] = 0;
  }

  const std::unique_ptr<nvinfer1::IPluginV3> proto(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, src));
  ASSERT_NE(proto, nullptr);
  auto* fields = static_cast<nvinfer1::IPluginV3OneRuntime*>(
                     proto->getCapabilityInterface(
                         nvinfer1::PluginCapabilityType::kRUNTIME))
                     ->getFieldsToSerialize();

  auto creator = NewMoePluginCreator(/*loading_enabled=*/true);
  // Two runtime engines sharing one resident arena.
  std::unique_ptr<nvinfer1::IPluginV3> engine1(
      creator->createPlugin("moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> engine2(
      creator->createPlugin("moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(engine1, nullptr);
  ASSERT_NE(engine2, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> ctx1 = Attach(engine1.get());
  std::unique_ptr<nvinfer1::IPluginV3> ctx2 = Attach(engine2.get());
  ASSERT_NE(ctx1, nullptr);
  ASSERT_NE(ctx2, nullptr);

  size_t dev1 = 0;
  size_t host1 = 0;
  MoeArenaBytes(&dev1, &host1);
  EXPECT_GT(dev1 + host1, dev0 + host0);

  // Destroy the first engine and its context: the shared arena stays alive for
  // the second engine.
  ctx1.reset();
  engine1.reset();
  size_t dev2 = 0;
  size_t host2 = 0;
  MoeArenaBytes(&dev2, &host2);
  EXPECT_EQ(dev2, dev1);
  EXPECT_EQ(host2, host1);

  // Destroy the last engine and its context: the arena is freed automatically
  // with zero lingering bytes in the non-owning registry.
  ctx2.reset();
  engine2.reset();
  size_t dev3 = 0;
  size_t host3 = 0;
  MoeArenaBytes(&dev3, &host3);
  EXPECT_EQ(dev3, dev0);
  EXPECT_EQ(host3, host0);

  size_t free1 = 0;
  size_t total1 = 0;
  ASSERT_EQ(cudaMemGetInfo(&free1, &total1), cudaSuccess);
  const size_t diff = free0 > free1 ? (free0 - free1) : (free1 - free0);
  EXPECT_LE(diff, size_t{32} << 20);
  std::remove(path.c_str());
}

}  // namespace
}  // namespace litert::nvidia
