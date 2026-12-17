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

#include "tensor/models/gemma4/gemma4_tflite.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#ifdef LITERT_GEMMA4_TEST_GPU
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#endif
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/models/gemma4/gemma4_weights.h"
#include "tensor/tensor.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tensor::models::gemma4 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Pointwise;
using ::testing::SizeIs;

Config SyntheticE2bTfliteConfig() {
  Config c;
  c.vocab_size = 32;
  c.hidden_size = 16;
  c.intermediate_size = 16;
  c.num_hidden_layers = 4;
  c.rms_norm_eps = 1e-6f;
  c.tie_word_embeddings = true;
  c.final_logit_softcapping = 30.0f;
  c.num_attention_heads = 2;
  c.num_key_value_heads = 1;
  c.num_global_key_value_heads = 1;
  c.head_dim = 8;
  c.global_head_dim = 16;
  c.sliding_window = 512;
  c.attention_bias = false;
  c.attention_k_eq_v = false;
  c.num_kv_shared_layers = 2;
  c.local_rope_theta = 10000.0f;
  c.global_rope_theta = 1000000.0f;
  c.global_partial_rotary_factor = 0.25f;
  c.vocab_size_per_layer_input = 32;
  c.hidden_size_per_layer_input = 8;
  c.use_double_wide_mlp = true;
  c.enable_moe_block = false;
  c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                   LayerType::kLocalAttention, LayerType::kFullAttention};
  return c;
}

std::vector<uint8_t> PackSignedInt2(absl::Span<const int> vals) {
  std::vector<uint8_t> out((vals.size() + 3) / 4, 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    out[i / 4] |= static_cast<uint8_t>((vals[i] & 0x3) << ((i % 4) * 2));
  }
  return out;
}

std::vector<uint8_t> PackSignedInt4(absl::Span<const int> vals) {
  std::vector<uint8_t> out((vals.size() + 1) / 2, 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    out[i / 2] |= static_cast<uint8_t>((vals[i] & 0xF) << ((i % 2) * 4));
  }
  return out;
}

std::vector<uint8_t> FloatVectorToBytes(absl::Span<const float> vals) {
  std::vector<uint8_t> out(vals.size() * sizeof(float));
  if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

std::vector<int> DeterministicInts(int count, uint32_t seed, int min_v,
                                   int max_v) {
  std::vector<int> vals(count);
  uint32_t s = seed;
  const int span = max_v - min_v + 1;
  for (int i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    vals[i] = min_v + static_cast<int>((s >> 16) % span);
  }
  return vals;
}

std::vector<float> DeterministicScales(int count, uint32_t seed, float base) {
  std::vector<float> vals(count);
  uint32_t s = seed;
  for (int i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = 0.5f + static_cast<float>((s >> 16) & 0xFF) / 255.0f;
    vals[i] = base * u;
  }
  return vals;
}

std::vector<float> DequantizeMatrix(absl::Span<const int> qvals,
                                    absl::Span<const float> scales, int rows,
                                    int cols) {
  std::vector<float> out(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      out[static_cast<size_t>(r) * cols + c] =
          static_cast<float>(qvals[static_cast<size_t>(r) * cols + c]) *
          scales[r];
    }
  }
  return out;
}

struct SyntheticGemma4TfliteBundle {
  std::string prefill_decode;
  std::string embedder;
  std::string per_layer_embedder;
  absl::flat_hash_map<std::string, TensorHandle> reference_fp32_weights;
};

struct BundleOptions {
  bool include_extra_unmapped_float = false;
  bool non_unit_value_norm = false;
  bool mismatch_embedder = false;
  bool share_query_norm_across_local_layers = false;
  bool non_mask_not_equal = false;
  float static_act_scale = 0.0f;
  bool mismatch_qkv_act_range = false;
  bool empty_rope_div = false;
};

SyntheticGemma4TfliteBundle BuildSyntheticGemma4Bundle(
    const Config& cfg, const BundleOptions& opts = {}) {
  SyntheticGemma4TfliteBundle bundle;
  absl::flat_hash_map<std::string, std::vector<float>> ple_table_fp32;
  std::vector<std::vector<int>> ple_table_ints;
  std::vector<std::vector<float>> ple_table_scales;

  // Deterministic INT2 token embedding shared between embedder & decode.
  const std::vector<int> embed_i2 =
      DeterministicInts(cfg.vocab_size * cfg.hidden_size, 11u, -2, 1);
  const std::vector<float> embed_scales =
      DeterministicScales(cfg.vocab_size, 12u, 0.03f);
  bundle.reference_fp32_weights[weights::kEmbedTokens] =
      TensorHandle(TensorInit{
          .name = std::string(weights::kEmbedTokens),
          .type = Type::kFP32,
          .shape = {cfg.vocab_size, cfg.hidden_size},
          .buffer = DequantizeMatrix(embed_i2, embed_scales, cfg.vocab_size,
                                     cfg.hidden_size),
      });

  // 1. Build `tf_lite_embedder`.
  {
    flatbuffers::FlatBufferBuilder fbb;
    std::vector<int> embed_i2_copy = embed_i2;
    if (opts.mismatch_embedder) {
      embed_i2_copy[0] = (embed_i2_copy[0] == 1) ? -1 : 1;
    }
    const std::vector<uint8_t> i2_bytes = PackSignedInt2(embed_i2_copy);
    const std::vector<uint8_t> scale_bytes =
        FloatVectorToBytes({std::sqrt(static_cast<float>(cfg.hidden_size))});
    std::vector<flatbuffers::Offset<tflite::Buffer>> bufs = {
        tflite::CreateBuffer(fbb),
        tflite::CreateBuffer(fbb, fbb.CreateVector(i2_bytes)),
        tflite::CreateBuffer(fbb, fbb.CreateVector(scale_bytes)),
    };
    const auto q = tflite::CreateQuantizationParameters(
        fbb, 0, 0, fbb.CreateVector(embed_scales),
        fbb.CreateVector(std::vector<int64_t>(cfg.vocab_size, 0)),
        tflite::QuantizationDetails_NONE, 0, 0);
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        tflite::CreateTensor(fbb, fbb.CreateVector(std::vector<int32_t>{1}),
                             tflite::TensorType_INT32, 0,
                             fbb.CreateString("token_ids")),
        tflite::CreateTensor(
            fbb,
            fbb.CreateVector(
                std::vector<int32_t>{cfg.vocab_size, cfg.hidden_size}),
            tflite::TensorType_INT2, 1,
            fbb.CreateString("embedder.lookup_embedding_table/composite"), q),
        tflite::CreateTensor(
            fbb, fbb.CreateVector(std::vector<int32_t>{1, cfg.hidden_size}),
            tflite::TensorType_FLOAT32, 0, fbb.CreateString("emb_out")),
        tflite::CreateTensor(
            fbb, fbb.CreateVector(std::vector<int32_t>{}),
            tflite::TensorType_FLOAT32, 2,
            fbb.CreateString("embedder.lookup_embedding_table/mul")),
        tflite::CreateTensor(
            fbb, fbb.CreateVector(std::vector<int32_t>{1, cfg.hidden_size}),
            tflite::TensorType_FLOAT32, 0, fbb.CreateString("scaled_out")),
    };
    std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {
        tflite::CreateOperatorCode(fbb, 0, 0, 1,
                                   tflite::BuiltinOperator_EMBEDDING_LOOKUP),
        tflite::CreateOperatorCode(fbb, 0, 0, 1, tflite::BuiltinOperator_MUL),
    };
    std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
        tflite::CreateOperator(fbb, 0,
                               fbb.CreateVector(std::vector<int32_t>{0, 1}),
                               fbb.CreateVector(std::vector<int32_t>{2})),
        tflite::CreateOperator(fbb, 1,
                               fbb.CreateVector(std::vector<int32_t>{2, 3}),
                               fbb.CreateVector(std::vector<int32_t>{4})),
    };
    const auto sg = tflite::CreateSubGraph(
        fbb, fbb.CreateVector(tensors),
        fbb.CreateVector(std::vector<int32_t>{0}),
        fbb.CreateVector(std::vector<int32_t>{4}), fbb.CreateVector(ops));
    const auto sig =
        tflite::CreateSignatureDef(fbb, 0, 0, fbb.CreateString("embedder"), 0);
    const auto model = tflite::CreateModel(
        fbb, 3, fbb.CreateVector(op_codes),
        fbb.CreateVector(
            std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
        fbb.CreateString("embedder"), fbb.CreateVector(bufs), 0, 0,
        fbb.CreateVector(
            std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
    tflite::FinishModelBuffer(fbb, model);
    bundle.embedder.assign(
        reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
  }

  // 2. Build `tf_lite_per_layer_embedder` (L INT4 tables).
  {
    flatbuffers::FlatBufferBuilder fbb;
    std::vector<flatbuffers::Offset<tflite::Buffer>> bufs = {
        tflite::CreateBuffer(fbb),
    };
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        tflite::CreateTensor(fbb, fbb.CreateVector(std::vector<int32_t>{1}),
                             tflite::TensorType_INT32, 0,
                             fbb.CreateString("token_ids")),
    };
    std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {
        tflite::CreateOperatorCode(fbb, 0, 0, 1,
                                   tflite::BuiltinOperator_EMBEDDING_LOOKUP),
    };
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    const int vocab = cfg.vocab_size_per_layer_input;
    const int ple_dim = cfg.hidden_size_per_layer_input;
    std::vector<float> ref_ple(static_cast<size_t>(vocab) *
                               cfg.num_hidden_layers * ple_dim);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
      const std::vector<int> qvals =
          DeterministicInts(vocab * ple_dim, 100u + l, -8, 7);
      std::vector<float> scales = DeterministicScales(vocab, 200u + l, 0.02f);
      // Include a subnormal-FP16 (< 2^-14) normal-FP32 scale to ensure exact
      // preservation without 2^-14 distortion.
      scales[0] = 1.8e-5f;
      const std::vector<uint8_t> packed = PackSignedInt4(qvals);
      const int buf_idx = static_cast<int>(bufs.size());
      bufs.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(packed)));
      const auto q = tflite::CreateQuantizationParameters(
          fbb, 0, 0, fbb.CreateVector(scales),
          fbb.CreateVector(std::vector<int64_t>(vocab, 0)),
          tflite::QuantizationDetails_NONE, 0, 0);
      const int table_t = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          fbb, fbb.CreateVector(std::vector<int32_t>{vocab, ple_dim}),
          tflite::TensorType_INT4, buf_idx,
          fbb.CreateString(absl::StrCat("ple_table_", l)), q));
      const int out_t = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          fbb, fbb.CreateVector(std::vector<int32_t>{1, ple_dim}),
          tflite::TensorType_FLOAT32, 0,
          fbb.CreateString(absl::StrCat("ple_out_", l))));
      ops.push_back(tflite::CreateOperator(
          fbb, 0, fbb.CreateVector(std::vector<int32_t>{0, table_t}),
          fbb.CreateVector(std::vector<int32_t>{out_t})));
      for (int r = 0; r < vocab; ++r) {
        for (int c = 0; c < ple_dim; ++c) {
          ref_ple[static_cast<size_t>(r) * cfg.num_hidden_layers * ple_dim +
                  l * ple_dim + c] =
              static_cast<float>(qvals[static_cast<size_t>(r) * ple_dim + c]) *
              scales[r];
        }
      }
    }
    bundle.reference_fp32_weights[weights::kEmbedTokensPerLayer] =
        TensorHandle(TensorInit{
            .name = std::string(weights::kEmbedTokensPerLayer),
            .type = Type::kFP32,
            .shape = {vocab, cfg.num_hidden_layers * ple_dim},
            .buffer = std::move(ref_ple),
        });
    const auto sg = tflite::CreateSubGraph(
        fbb, fbb.CreateVector(tensors),
        fbb.CreateVector(std::vector<int32_t>{0}),
        fbb.CreateVector(std::vector<int32_t>{2}), fbb.CreateVector(ops));
    const auto sig = tflite::CreateSignatureDef(
        fbb, 0, 0, fbb.CreateString("per_layer_embedder"), 0);
    const auto model = tflite::CreateModel(
        fbb, 3, fbb.CreateVector(op_codes),
        fbb.CreateVector(
            std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
        fbb.CreateString("ple"), fbb.CreateVector(bufs), 0, 0,
        fbb.CreateVector(
            std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
    tflite::FinishModelBuffer(fbb, model);
    bundle.per_layer_embedder.assign(
        reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
  }

  // 3. Build `tf_lite_prefill_decode`.
  {
    flatbuffers::FlatBufferBuilder fbb;
    std::vector<flatbuffers::Offset<tflite::Buffer>> bufs = {
        tflite::CreateBuffer(fbb),  // 0: activation
    };
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
        tflite::CreateTensor(
            fbb, fbb.CreateVector(std::vector<int32_t>{1, 1, cfg.hidden_size}),
            tflite::TensorType_FLOAT32, 0,
            fbb.CreateString("decode_embeddings:0")),  // 0: activation
    };
    std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {
        tflite::CreateOperatorCode(
            fbb, 0, 0, 1,
            tflite::BuiltinOperator_FULLY_CONNECTED),  // 0
        tflite::CreateOperatorCode(
            fbb, 127, 0, 1,
            tflite::BuiltinOperator_STABLEHLO_COMPOSITE),  // 1
        tflite::CreateOperatorCode(fbb, 0, 0, 1,
                                   tflite::BuiltinOperator_MUL),  // 2
        tflite::CreateOperatorCode(fbb, 127, 0, 1,
                                   tflite::BuiltinOperator_SELECT_V2),  // 3
        tflite::CreateOperatorCode(fbb, 72, 0, 1,
                                   tflite::BuiltinOperator_NOT_EQUAL),  // 4
    };
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    const auto rms_opts = tflite::CreateStableHLOCompositeOptions(
        fbb, fbb.CreateString("odml.rms_norm"), 0, 0,
        tflite::CustomOptionsFormat_FLEXBUFFERS, 1);

    auto add_dummy_act = [&](const std::string& name,
                             const std::vector<int32_t>& shape) -> int {
      const int idx = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(fbb, fbb.CreateVector(shape),
                                             tflite::TensorType_FLOAT32, 0,
                                             fbb.CreateString(name)));
      return idx;
    };

    auto add_fp32_const = [&](const std::string& tname,
                              const std::vector<int32_t>& shape,
                              const std::vector<float>& vals) -> int {
      const std::vector<uint8_t> bytes = FloatVectorToBytes(vals);
      const int bidx = static_cast<int>(bufs.size());
      bufs.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(bytes)));
      const int idx = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(fbb, fbb.CreateVector(shape),
                                             tflite::TensorType_FLOAT32, bidx,
                                             fbb.CreateString(tname)));
      return idx;
    };

    auto add_quant_fc = [&](const std::string& tfl_name,
                            const std::string& graph_name, Type qtype, int rows,
                            int cols, uint32_t seed) {
      const int min_v =
          qtype == Type::kI2 ? -2 : (qtype == Type::kI4 ? -8 : -127);
      const int max_v = qtype == Type::kI2 ? 1 : (qtype == Type::kI4 ? 7 : 127);
      const float scale_base =
          qtype == Type::kI2 ? 0.04f : (qtype == Type::kI4 ? 0.015f : 0.002f);
      const std::vector<int> qvals =
          DeterministicInts(rows * cols, seed, min_v, max_v);
      std::vector<float> scales =
          DeterministicScales(rows, seed + 1, scale_base);
      if (qtype == Type::kI8) {
        scales[0] = 1.8e-5f;  // FP16 subnormal preserved in FP32.
      }
      bundle.reference_fp32_weights[graph_name] = TensorHandle(TensorInit{
          .name = graph_name,
          .type = Type::kFP32,
          .shape = {rows, cols},
          .buffer = DequantizeMatrix(qvals, scales, rows, cols),
      });

      std::vector<uint8_t> bytes;
      tflite::TensorType tt = tflite::TensorType_INT8;
      if (qtype == Type::kI2) {
        tt = tflite::TensorType_INT2;
        bytes = PackSignedInt2(qvals);
      } else if (qtype == Type::kI4) {
        tt = tflite::TensorType_INT4;
        bytes = PackSignedInt4(qvals);
      } else {
        bytes.resize(qvals.size());
        for (size_t i = 0; i < qvals.size(); ++i) {
          bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(qvals[i]));
        }
      }
      const int bidx = static_cast<int>(bufs.size());
      bufs.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(bytes)));
      const auto q = tflite::CreateQuantizationParameters(
          fbb, 0, 0, fbb.CreateVector(scales),
          fbb.CreateVector(std::vector<int64_t>(rows, 0)),
          tflite::QuantizationDetails_NONE, 0, 0);
      const int w_t = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          fbb, fbb.CreateVector(std::vector<int32_t>{rows, cols}), tt, bidx,
          fbb.CreateString(tfl_name), q));
      int in_t = 0;
      if (opts.static_act_scale > 0.0f &&
          !absl::StrContains(tfl_name, "embedder.decode")) {
        float act_scale = opts.static_act_scale;
        if (absl::StrContains(tfl_name, "/attn_vec_einsum/")) {
          act_scale *= 0.8f;
        } else if (absl::StrContains(tfl_name, "/mlp/gating_einsum")) {
          act_scale *= 1.1f;
        } else if (absl::StrContains(tfl_name, "/mlp/linear/")) {
          act_scale *= 0.6f;
        } else if (absl::StrContains(tfl_name, "/per_layer_embedding_gate/")) {
          act_scale *= 0.9f;
        } else if (absl::StrContains(tfl_name,
                                     "/per_layer_embedding_projection/")) {
          act_scale *= 0.7f;
        } else if (absl::StrContains(tfl_name, "per_layer_model_projection")) {
          act_scale *= 1.2f;
        } else if (opts.mismatch_qkv_act_range &&
                   absl::StrContains(tfl_name, "/k_einsum/")) {
          act_scale *= 2.5f;
        }
        const auto act_q = tflite::CreateQuantizationParameters(
            fbb, 0, 0, fbb.CreateVector(std::vector<float>{act_scale}),
            fbb.CreateVector(std::vector<int64_t>{0}),
            tflite::QuantizationDetails_NONE, 0, 0);
        in_t = static_cast<int>(tensors.size());
        tensors.push_back(tflite::CreateTensor(
            fbb, fbb.CreateVector(std::vector<int32_t>{1, cols}),
            tflite::TensorType_INT8, 0,
            fbb.CreateString(absl::StrCat(tfl_name, "_act")), act_q));
      }
      const int out_t = add_dummy_act(absl::StrCat(tfl_name, "1"), {1, rows});
      ops.push_back(tflite::CreateOperator(
          fbb, 0, fbb.CreateVector(std::vector<int32_t>{in_t, w_t}),
          fbb.CreateVector(std::vector<int32_t>{out_t})));
    };

    auto add_norm_with_tensor = [&](const std::string& out_name,
                                    const std::string& graph_name, int dim,
                                    int w_t, const std::vector<float>& vals,
                                    bool store_ref = true) {
      if (store_ref) {
        bundle.reference_fp32_weights[graph_name] = TensorHandle(TensorInit{
            .name = graph_name,
            .type = Type::kFP32,
            .shape = {dim},
            .buffer = vals,
        });
      }
      const int out_t = add_dummy_act(out_name, {1, dim});
      ops.push_back(tflite::CreateOperator(
          fbb, 1, fbb.CreateVector(std::vector<int32_t>{0, w_t}),
          fbb.CreateVector(std::vector<int32_t>{out_t}),
          tflite::BuiltinOptions_NONE, 0, 0,
          tflite::CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
          tflite::BuiltinOptions2_StableHLOCompositeOptions, rms_opts.Union()));
    };

    auto add_norm = [&](const std::string& out_name,
                        const std::string& graph_name, int dim, uint32_t seed,
                        bool store_ref = true, bool force_unit = false) {
      std::vector<float> vals = force_unit
                                    ? std::vector<float>(dim, 1.0f)
                                    : DeterministicScales(dim, seed, 0.5f);
      const int w_t = add_fp32_const(
          absl::StrCat("jax2tf_arg_", seed, "/ReadVariableOp"), {dim}, vals);
      add_norm_with_tensor(out_name, graph_name, dim, w_t, vals, store_ref);
    };

    auto add_scalar_mul = [&](const std::string& tfl_name,
                              const std::vector<int32_t>& shape,
                              const std::vector<float>& vals) {
      const int c_t = add_fp32_const(tfl_name, shape, vals);
      const int out_t = add_dummy_act(absl::StrCat(tfl_name, "1"), shape);
      ops.push_back(tflite::CreateOperator(
          fbb, 2, fbb.CreateVector(std::vector<int32_t>{0, c_t}),
          fbb.CreateVector(std::vector<int32_t>{out_t})));
    };

    // PLE root params & structural constants.
    add_scalar_mul(
        "per_layer_embedder.encode/mul", {},
        {std::sqrt(static_cast<float>(cfg.hidden_size_per_layer_input))});
    add_quant_fc(
        "per_layer_embedder.projected_per_layer_inputs/"
        "per_layer_model_projection/btm,mH->btH/dot_general1",
        std::string(weights::kPerLayerModelProjection), Type::kI8,
        cfg.num_hidden_layers * cfg.hidden_size_per_layer_input,
        cfg.hidden_size, 300u);
    // Real Gemma 4 TFLite exports fold `1 / sqrt(hidden_size)` into
    // `per_layer_model_projection`; keep the un-folded weight in the direct
    // FP32 reference so `TflitePerLayerModelProjectionHooks` parity is tested.
    {
      auto it =
          bundle.reference_fp32_weights.find(weights::kPerLayerModelProjection);
      const float mult = std::sqrt(static_cast<float>(cfg.hidden_size));
      const LockedBufferSpan<const float> src =
          it->second.GetBufferPtr()->Lock().As<const float>();
      const float* src_ptr = src.data();
      std::vector<float> unscaled(src.size());
      for (size_t i = 0; i < src.size(); ++i) {
        unscaled[i] = src_ptr[i] * mult;
      }
      it->second = TensorHandle(TensorInit{
          .name = std::string(weights::kPerLayerModelProjection),
          .type = Type::kFP32,
          .shape = it->second.GetShape(),
          .buffer = std::move(unscaled),
      });
    }
    add_norm(
        "per_layer_embedder.projected_per_layer_inputs/"
        "per_layer_embedding_projection_norm/composite",
        std::string(weights::kPerLayerProjectionNorm),
        cfg.hidden_size_per_layer_input, 301u);
    add_scalar_mul("maybe_preprocess_per_layer_embeddings/mul", {},
                   {1.0f / std::sqrt(2.0f)});

    std::optional<int> shared_local_q_norm_t;
    std::vector<float> shared_local_q_norm_vals;
    uint32_t seed = 1000u;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
      const std::string lp = absl::StrCat("layer_", l);
      const bool is_global = cfg.GetLayerType(l) == LayerType::kFullAttention;
      const int hdim = cfg.LayerHeadDim(l);
      const int q_dim = cfg.num_attention_heads * hdim;
      const int kv_dim = cfg.LayerNumKvHeads(l) * hdim;
      const int ffn_dim = cfg.LayerIntermediateSize(l);
      const Type ffn_type = cfg.IsKvSharedLayer(l) ? Type::kI2 : Type::kI4;

      add_norm(absl::StrCat(lp, "/pre_attention_norm/composite"),
               weights::InputLayerNorm(l), cfg.hidden_size, seed++);
      add_quant_fc(absl::StrCat(lp, "/q_einsum/dot_general"),
                   weights::AttnQProj(l), Type::kI4, q_dim, cfg.hidden_size,
                   seed += 3);
      if (opts.share_query_norm_across_local_layers && !is_global) {
        if (!shared_local_q_norm_t.has_value()) {
          shared_local_q_norm_vals = std::vector<float>(hdim, 0.991f);
          shared_local_q_norm_t = add_fp32_const("arith.constant5", {hdim},
                                                 shared_local_q_norm_vals);
        }
        add_norm_with_tensor(absl::StrCat(lp, "/query_norm/composite"),
                             weights::AttnQNorm(l), hdim,
                             *shared_local_q_norm_t, shared_local_q_norm_vals);
        ++seed;
      } else {
        add_norm(absl::StrCat(lp, "/query_norm/composite"),
                 weights::AttnQNorm(l), hdim, seed++);
      }
      if (!cfg.IsKvSharedLayer(l)) {
        add_quant_fc(absl::StrCat(lp, "/k_einsum/dot_general"),
                     weights::AttnKProj(l), Type::kI4, kv_dim, cfg.hidden_size,
                     seed += 3);
        add_norm(absl::StrCat(lp, "/key_norm/composite"), weights::AttnKNorm(l),
                 hdim, seed++);
        add_quant_fc(absl::StrCat(lp, "/v_einsum/dot_general"),
                     weights::AttnVProj(l), Type::kI4, kv_dim, cfg.hidden_size,
                     seed += 3);
        add_norm(absl::StrCat(lp, "/value_norm/composite"), "", hdim, seed++,
                 /*store_ref=*/false,
                 /*force_unit=*/!opts.non_unit_value_norm);
      }
      // RoPE inv_freq constants at layers 0 (local) and 1 (global).
      if (l == 0) {
        if (opts.empty_rope_div) {
          // 0-element shape with a 1-float buffer so `meta.has_data` stays
          // true and `ReadTensorAsFloatVector` returns an empty vector.
          add_scalar_mul(absl::StrCat(lp, "/maybe_rope/div;"), {1, 1, 0},
                         {0.0f});
        } else {
          std::vector<float> inv_freq(hdim / 2);
          for (int i = 0; i < hdim / 2; ++i) {
            inv_freq[i] = std::pow(cfg.local_rope_theta,
                                   -2.0f * i / static_cast<float>(hdim));
          }
          add_scalar_mul(absl::StrCat(lp, "/maybe_rope/div;"), {1, 1, hdim / 2},
                         inv_freq);
        }
      } else if (l == 1) {
        std::vector<float> inv_freq(hdim / 2, 0.0f);
        const int active = static_cast<int>(
            std::round((hdim / 2) * cfg.global_partial_rotary_factor));
        for (int i = 0; i < active; ++i) {
          inv_freq[i] = std::pow(cfg.global_rope_theta,
                                 -2.0f * i / static_cast<float>(hdim));
        }
        add_scalar_mul(absl::StrCat(lp, "/maybe_rope/div;"), {1, 1, hdim / 2},
                       inv_freq);
      }
      add_quant_fc(absl::StrCat(lp, "/attn_vec_einsum/dot_general"),
                   weights::AttnOProj(l), Type::kI4, cfg.hidden_size, q_dim,
                   seed += 3);
      add_norm(absl::StrCat(lp, "/post_attention_norm/composite"),
               weights::PostAttentionLayerNorm(l), cfg.hidden_size, seed++);
      add_norm(absl::StrCat(lp, "/pre_ffw_norm/composite"),
               weights::PreFeedforwardLayerNorm(l), cfg.hidden_size, seed++);
      add_quant_fc(absl::StrCat(lp, "/mlp/gating_einsum1/dot_general"),
                   weights::MlpGateProj(l), ffn_type, ffn_dim, cfg.hidden_size,
                   seed += 3);
      add_quant_fc(absl::StrCat(lp, "/mlp/gating_einsum2/dot_general"),
                   weights::MlpUpProj(l), ffn_type, ffn_dim, cfg.hidden_size,
                   seed += 3);
      add_quant_fc(absl::StrCat(lp, "/mlp/linear/dot_general"),
                   weights::MlpDownProj(l), ffn_type, cfg.hidden_size, ffn_dim,
                   seed += 3);
      add_norm(absl::StrCat(lp, "/post_ffw_norm/composite"),
               weights::PostFeedforwardLayerNorm(l), cfg.hidden_size, seed++);
      add_quant_fc(absl::StrCat(lp, "/per_layer_embedding_gate/dot_general"),
                   weights::PerLayerInputGate(l), Type::kI8,
                   cfg.hidden_size_per_layer_input, cfg.hidden_size, seed += 3);
      add_quant_fc(
          absl::StrCat(lp, "/per_layer_embedding_projection/dot_general"),
          weights::PerLayerProjection(l), Type::kI8, cfg.hidden_size,
          cfg.hidden_size_per_layer_input, seed += 3);
      add_norm(absl::StrCat(lp, "/post_per_layer_input_norm/composite"),
               weights::PostPerLayerInputNorm(l), cfg.hidden_size, seed++);

      const std::vector<float> skip = DeterministicScales(1, seed++, 0.6f);
      bundle.reference_fp32_weights[weights::LayerScalar(l)] =
          TensorHandle(TensorInit{.name = weights::LayerScalar(l),
                                  .type = Type::kFP32,
                                  .shape = {1},
                                  .buffer = skip});
      add_scalar_mul(
          absl::StrCat(lp, ".", lp, "._maybe_apply_skip_scale/bcast"),
          {1, 1, 1}, skip);
    }

    // Structural mask fill constants (`0.0f` & `-1e30f`) should be allowed
    // cleanly, including `NOT_EQUAL` zero masks in attention.
    const int mask_neg = add_fp32_const("arith.constant_mask", {}, {-1e30f});
    const int mask_out = add_dummy_act("select_n", {});
    ops.push_back(tflite::CreateOperator(
        fbb, 3, fbb.CreateVector(std::vector<int32_t>{0, 0, mask_neg}),
        fbb.CreateVector(std::vector<int32_t>{mask_out})));
    const int mask_zero = add_fp32_const(
        "arith.constant_ne_zero", {}, {opts.non_mask_not_equal ? 1.0f : 0.0f});
    const int ne_out = add_dummy_act("dot_attn/convert_element_type1", {});
    ops.push_back(tflite::CreateOperator(
        fbb, 4, fbb.CreateVector(std::vector<int32_t>{0, mask_zero}),
        fbb.CreateVector(std::vector<int32_t>{ne_out})));

    if (opts.include_extra_unmapped_float) {
      add_scalar_mul("unexpected_unmapped_const", {}, {1.234f});
    }

    // Final norm & tied INT2 lm_head & softcap.
    add_norm("StatefulPartitionedCall:0", std::string(weights::kFinalNorm),
             cfg.hidden_size, 9999u);
    {
      const std::vector<uint8_t> i2_bytes = PackSignedInt2(embed_i2);
      const int bidx = static_cast<int>(bufs.size());
      bufs.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(i2_bytes)));
      const auto q = tflite::CreateQuantizationParameters(
          fbb, 0, 0, fbb.CreateVector(embed_scales),
          fbb.CreateVector(std::vector<int64_t>(cfg.vocab_size, 0)),
          tflite::QuantizationDetails_NONE, 0, 0);
      const int w_t = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          fbb,
          fbb.CreateVector(
              std::vector<int32_t>{cfg.vocab_size, cfg.hidden_size}),
          tflite::TensorType_INT2, bidx,
          fbb.CreateString("embedder.decode/composite"), q));
      const int out_t = add_dummy_act("logits", {1, cfg.vocab_size});
      ops.push_back(tflite::CreateOperator(
          fbb, 0, fbb.CreateVector(std::vector<int32_t>{0, w_t}),
          fbb.CreateVector(std::vector<int32_t>{out_t})));
    }
    add_scalar_mul("transformer._post_process_decoding/div", {},
                   {1.0f / cfg.final_logit_softcapping});
    add_scalar_mul("transformer._post_process_decoding/div1", {},
                   {cfg.final_logit_softcapping});

    const auto sg = tflite::CreateSubGraph(
        fbb, fbb.CreateVector(tensors),
        fbb.CreateVector(std::vector<int32_t>{0}),
        fbb.CreateVector(std::vector<int32_t>{0}), fbb.CreateVector(ops));
    const auto sig =
        tflite::CreateSignatureDef(fbb, 0, 0, fbb.CreateString("decode"), 0);
    const auto model = tflite::CreateModel(
        fbb, 3, fbb.CreateVector(op_codes),
        fbb.CreateVector(
            std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
        fbb.CreateString("decode"), fbb.CreateVector(bufs), 0, 0,
        fbb.CreateVector(
            std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
    tflite::FinishModelBuffer(fbb, model);
    bundle.prefill_decode.assign(
        reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
  }
  return bundle;
}

TEST(Gemma4TfliteTest, InfersConfigAndFailsLoudlyOnInvalidGraphs) {
  const Config expected = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle bundle =
      BuildSyntheticGemma4Bundle(expected);

  ASSERT_OK_AND_ASSIGN(const auto source,
                       common::TfliteWeightSource::Open({
                           .prefill_decode = bundle.prefill_decode,
                           .embedder = bundle.embedder,
                           .per_layer_embedder = bundle.per_layer_embedder,
                       }));
  ASSERT_OK_AND_ASSIGN(const Config inferred,
                       InferGemma4ConfigFromTflite(*source));
  EXPECT_EQ(inferred.vocab_size, expected.vocab_size);
  EXPECT_EQ(inferred.hidden_size, expected.hidden_size);
  EXPECT_EQ(inferred.intermediate_size, expected.intermediate_size);
  EXPECT_EQ(inferred.num_hidden_layers, expected.num_hidden_layers);
  EXPECT_FLOAT_EQ(inferred.final_logit_softcapping,
                  expected.final_logit_softcapping);
  EXPECT_EQ(inferred.num_attention_heads, expected.num_attention_heads);
  EXPECT_EQ(inferred.num_key_value_heads, expected.num_key_value_heads);
  EXPECT_EQ(inferred.num_global_key_value_heads,
            expected.num_global_key_value_heads);
  EXPECT_EQ(inferred.head_dim, expected.head_dim);
  EXPECT_EQ(inferred.global_head_dim, expected.global_head_dim);
  EXPECT_EQ(inferred.num_kv_shared_layers, expected.num_kv_shared_layers);
  EXPECT_TRUE(inferred.use_double_wide_mlp);
  EXPECT_FLOAT_EQ(inferred.local_rope_theta, expected.local_rope_theta);
  EXPECT_FLOAT_EQ(inferred.global_rope_theta, expected.global_rope_theta);
  EXPECT_FLOAT_EQ(inferred.global_partial_rotary_factor,
                  expected.global_partial_rotary_factor);
  EXPECT_EQ(inferred.vocab_size_per_layer_input,
            expected.vocab_size_per_layer_input);
  EXPECT_EQ(inferred.hidden_size_per_layer_input,
            expected.hidden_size_per_layer_input);
  EXPECT_EQ(inferred.layer_types, expected.layer_types);

  ASSERT_OK_AND_ASSIGN(const common::TfliteWeightMapping mapping,
                       MapGemma4TfliteWeights(inferred, *source));
  const common::WeightMap declared = weights::DeclareWeights(inferred);
  std::vector<std::string> mapped_names;
  for (const auto& [name, unused_spec] : mapping.graph_to_tflite) {
    mapped_names.push_back(name);
  }
  EXPECT_THAT(declared.Missing(mapped_names), ::testing::IsEmpty());

  // Unmapped constant tensor must fail loudly.
  {
    const SyntheticGemma4TfliteBundle bad = BuildSyntheticGemma4Bundle(
        expected, {.include_extra_unmapped_float = true});
    ASSERT_OK_AND_ASSIGN(const auto bad_src,
                         common::TfliteWeightSource::Open({
                             .prefill_decode = bad.prefill_decode,
                             .embedder = bad.embedder,
                             .per_layer_embedder = bad.per_layer_embedder,
                         }));
    EXPECT_THAT(MapGemma4TfliteWeights(expected, *bad_src),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Non-unit value_norm weight must fail loudly rather than dropping silently.
  {
    const SyntheticGemma4TfliteBundle bad =
        BuildSyntheticGemma4Bundle(expected, {.non_unit_value_norm = true});
    ASSERT_OK_AND_ASSIGN(const auto bad_src,
                         common::TfliteWeightSource::Open({
                             .prefill_decode = bad.prefill_decode,
                             .embedder = bad.embedder,
                             .per_layer_embedder = bad.per_layer_embedder,
                         }));
    EXPECT_THAT(MapGemma4TfliteWeights(expected, *bad_src),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Mismatched embedder vs decode head must fail loudly.
  {
    const SyntheticGemma4TfliteBundle bad =
        BuildSyntheticGemma4Bundle(expected, {.mismatch_embedder = true});
    ASSERT_OK_AND_ASSIGN(const auto bad_src,
                         common::TfliteWeightSource::Open({
                             .prefill_decode = bad.prefill_decode,
                             .embedder = bad.embedder,
                             .per_layer_embedder = bad.per_layer_embedder,
                         }));
    EXPECT_THAT(MapGemma4TfliteWeights(expected, *bad_src),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }
  // Empty RoPE constant tensor must fail loudly rather than inferring
  // head_dim=0.
  {
    const SyntheticGemma4TfliteBundle bad =
        BuildSyntheticGemma4Bundle(expected, {.empty_rope_div = true});
    ASSERT_OK_AND_ASSIGN(const auto bad_src,
                         common::TfliteWeightSource::Open({
                             .prefill_decode = bad.prefill_decode,
                             .embedder = bad.embedder,
                             .per_layer_embedder = bad.per_layer_embedder,
                         }));
    EXPECT_THAT(InferGemma4ConfigFromTflite(*bad_src),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Empty RoPE constant")));
  }
}

TEST(Gemma4TfliteTest, RuntimeAndDecoderMatchDequantizedReferenceAcrossCpu) {
  const Config expected = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle bundle =
      BuildSyntheticGemma4Bundle(expected);

  absl::flat_hash_map<std::string, std::string> ref_map;
  for (const auto& [name, unused_t] : bundle.reference_fp32_weights) {
    ref_map.emplace(name, name);
  }
  ::litert::tensor::examples::LazyTensorMapping ref_weights(
      ref_map, [&](absl::string_view name) -> absl::StatusOr<TensorHandle> {
        auto it = bundle.reference_fp32_weights.find(name);
        if (it == bundle.reference_fp32_weights.end()) {
          return absl::NotFoundError(name);
        }
        return it->second;
      });
  // Direct FP32 reference runtime (without NormOffsetHooks!).
  ASSERT_OK_AND_ASSIGN(
      auto ref_rt,
      Gemma4Runtime::CreateFromWeights(
          expected, std::move(ref_weights), {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));

  common::TfliteModelBuffers tflite_models{
      .prefill_decode = bundle.prefill_decode,
      .embedder = bundle.embedder,
      .per_layer_embedder = bundle.per_layer_embedder,
  };
  ASSERT_OK_AND_ASSIGN(
      auto xnn_rt,
      Gemma4Runtime::Create(
          {.tflite_models = tflite_models,
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));

  const std::vector<int> prompt = {1, 5, 9, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       ref_rt->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_logits,
                       xnn_rt->Prefill(prompt));
  ASSERT_THAT(xnn_logits, SizeIs(ref_logits.size()));
  // XNNPACK `qd8` activation quantization introduces ~1e-3..1e-2 noise vs
  // unquantized FP32 reference, while matching YNNPACK to ~1e-5.
  EXPECT_THAT(xnn_logits, Pointwise(FloatNear(1.5e-2f), ref_logits));

  // Verify decode step parity as well as subnormal FP16 scale preservation.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_step, ref_rt->Decode(7));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_step, xnn_rt->Decode(7));
  EXPECT_THAT(xnn_step, Pointwise(FloatNear(1.5e-2f), ref_step));

  // Verify YNNPACK backend and TensorApiDecoder registration agree to 1e-4.
  ASSERT_OK_AND_ASSIGN(
      auto ynn_rt,
      Gemma4Runtime::Create(
          {.tflite_models = tflite_models,
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<common::YnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::YnnpackBackendOptions{.num_threads = 1})));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ynn_logits,
                       ynn_rt->Prefill(prompt));
  EXPECT_THAT(ynn_logits, Pointwise(FloatNear(1e-4f), xnn_logits));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           "gemma4", {.tflite_models = tflite_models,
                                      .hardware = common::DecoderHardware::kCpu,
                                      .max_seq_len = 16,
                                      .prefill_buckets = {2},
                                      .load_tokenizer = false,
                                      .num_threads = 1}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> dec_logits,
                       decoder->Append(prompt));
  EXPECT_THAT(dec_logits,
              Pointwise(FloatNear(1e-4f),
                        absl::MakeConstSpan(xnn_logits)
                            .last(static_cast<size_t>(expected.vocab_size))));
}

TEST(Gemma4TfliteTest, MapsDeduplicatedQueryNormAndRejectsNonMaskNotEqual) {
  const Config expected = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle dedup_bundle = BuildSyntheticGemma4Bundle(
      expected, {.share_query_norm_across_local_layers = true});
  common::TfliteModelBuffers dedup_models{
      .prefill_decode = dedup_bundle.prefill_decode,
      .embedder = dedup_bundle.embedder,
      .per_layer_embedder = dedup_bundle.per_layer_embedder,
  };
  ASSERT_OK_AND_ASSIGN(
      auto xnn_rt,
      Gemma4Runtime::Create(
          {.tflite_models = dedup_models,
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));
  absl::flat_hash_map<std::string, std::string> ref_map;
  for (const auto& [name, unused_t] : dedup_bundle.reference_fp32_weights) {
    ref_map.emplace(name, name);
  }
  ::litert::tensor::examples::LazyTensorMapping ref_weights(
      ref_map, [&](absl::string_view name) -> absl::StatusOr<TensorHandle> {
        auto it = dedup_bundle.reference_fp32_weights.find(name);
        if (it == dedup_bundle.reference_fp32_weights.end()) {
          return absl::NotFoundError(name);
        }
        return it->second;
      });
  ASSERT_OK_AND_ASSIGN(
      auto fp32_rt,
      Gemma4Runtime::CreateFromWeights(
          expected, std::move(ref_weights), {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> qat_logits,
                       xnn_rt->Prefill({1, 5}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       fp32_rt->Prefill({1, 5}));
  EXPECT_THAT(qat_logits, Pointwise(FloatNear(1.5e-2f), ref_logits));

  const SyntheticGemma4TfliteBundle bad_ne =
      BuildSyntheticGemma4Bundle(expected, {.non_mask_not_equal = true});
  ASSERT_OK_AND_ASSIGN(auto bad_src,
                       common::TfliteWeightSource::Open(
                           {.prefill_decode = bad_ne.prefill_decode}));
  EXPECT_THAT(MapGemma4TfliteWeights(expected, *bad_src),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Gemma4TfliteTest, WarmWeightCachePreservesTiedInt2HostEmbeddings) {
  const Config expected = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle bundle =
      BuildSyntheticGemma4Bundle(expected);
  common::TfliteModelBuffers tflite_models{
      .prefill_decode = bundle.prefill_decode,
      .embedder = bundle.embedder,
      .per_layer_embedder = bundle.per_layer_embedder,
  };
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/gemma4_tflite_warm.qat.xnwc");
  const common::DecoderOptions opts{
      .tflite_models = tflite_models,
      .hardware = common::DecoderHardware::kCpu,
      .max_seq_len = 16,
      .prefill_buckets = {2},
      .load_tokenizer = false,
      .num_threads = 1,
      .weight_cache_path = cache_path,
      .weight_cache_model_token = "synthetic-e2b-qat",
  };
  const std::vector<int> prompt = {1, 5, 9, 2};
  ASSERT_OK_AND_ASSIGN(
      auto cold_decoder,
      common::DecoderRegistry::Instance().Create("gemma4", opts));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cold_logits,
                       cold_decoder->Append(prompt));
  cold_decoder.reset();

  ASSERT_OK_AND_ASSIGN(
      auto warm_decoder,
      common::DecoderRegistry::Instance().Create("gemma4", opts));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> warm_logits,
                       warm_decoder->Append(prompt));
  EXPECT_THAT(warm_logits, Pointwise(FloatNear(1e-5f), cold_logits));
}

#ifdef LITERT_GEMMA4_TEST_GPU
TEST(Gemma4TfliteGpuTest,
     MlDriftMatchesCpuAcrossI2I4I8PleAndSubnormalFp16Scales) {
  using MlDriftBackend = common::MlDriftRuntimeBackend<Gemma4ModelTraits>;
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config expected = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle bundle =
      BuildSyntheticGemma4Bundle(expected);
  common::TfliteModelBuffers tflite_models{
      .prefill_decode = bundle.prefill_decode,
      .embedder = bundle.embedder,
      .per_layer_embedder = bundle.per_layer_embedder,
  };
  ASSERT_OK_AND_ASSIGN(
      auto cpu_rt,
      Gemma4Runtime::Create(
          {.tflite_models = tflite_models,
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));
  ASSERT_OK_AND_ASSIGN(
      auto gpu_rt, Gemma4Runtime::Create(
                       {.tflite_models = tflite_models,
                        .max_seq_len = 16,
                        .load_tokenizer = false},
                       std::make_unique<MlDriftBackend>(
                           common::MlDriftBackendOptions{.use_fp16 = true})));

  const std::vector<int> prompt = {1, 5, 9, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu_rt->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu_rt->Prefill(prompt));
  EXPECT_THAT(gpu_logits, Pointwise(FloatNear(2e-2f), cpu_logits));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_step, cpu_rt->Decode(7));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_step, gpu_rt->Decode(7));
  EXPECT_THAT(gpu_step, Pointwise(FloatNear(2e-2f), cpu_step));
}

// Cold warmup compiles a decode pass and an uncached 256-token prefill pass in
// one `CompileBatch`. The prefill pass uploads a weight that the decode pass
// does not (the standalone `layer_scalar` multiply of the last KV-owner layer
// before the early-sliced KV-shared layers), which used to trigger a
// `PersistentWeightCache::Append` rewriting the whole cache file after the
// prefill pass; the cache is now written once at the end of the batch.
TEST(Gemma4TfliteGpuTest, ColdWarmupWritesWeightCacheOnceAcrossPasses) {
  // Only used in this `LITERT_GEMMA4_TEST_GPU` test.
  using ::testing::_;
  using MlDriftBackend = common::MlDriftRuntimeBackend<Gemma4ModelTraits>;
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config expected = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle bundle =
      BuildSyntheticGemma4Bundle(expected);
  common::TfliteModelBuffers tflite_models{
      .prefill_decode = bundle.prefill_decode,
      .embedder = bundle.embedder,
      .per_layer_embedder = bundle.per_layer_embedder,
  };
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/gemma4_tflite_cold_once.qat.mdwc");
  const common::DecoderOptions opts{
      .tflite_models = tflite_models,
      .hardware = common::DecoderHardware::kGpu,
      .max_seq_len = 512,
      .prefill_buckets = {256},
      .load_tokenizer = false,
      .weight_cache_path = cache_path,
      .weight_cache_model_token = "synthetic-e2b-qat-gpu",
      .use_fp16 = true,
      .convert_weights_on_gpu = true,
  };
  const std::vector<int> prompt = {1, 5, 9, 2};

  std::vector<float> cold_logits;
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(_, _, HasSubstr("LRT_WEIGHT_CACHE wrote "))).Times(1);
    EXPECT_CALL(log, Log(_, _, HasSubstr("LRT_WEIGHT_CACHE appended ")))
        .Times(0);
    log.StartCapturingLogs();
    ASSERT_OK_AND_ASSIGN(
        auto cold_decoder,
        common::DecoderRegistry::Instance().Create("gemma4", opts));
    ASSERT_OK(cold_decoder->Warmup());
    ASSERT_OK_AND_ASSIGN(cold_logits, cold_decoder->Append(prompt));
  }

  // The warm run loads every weight of both passes from the cache.
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(_, _, HasSubstr("LRT_WEIGHT_CACHE loaded "))).Times(1);
  EXPECT_CALL(log, Log(_, _, HasSubstr("LRT_WEIGHT_CACHE wrote "))).Times(0);
  EXPECT_CALL(log, Log(_, _, HasSubstr("LRT_WEIGHT_CACHE appended "))).Times(0);
  log.StartCapturingLogs();
  ASSERT_OK_AND_ASSIGN(
      auto warm_decoder,
      common::DecoderRegistry::Instance().Create("gemma4", opts));
  ASSERT_OK(warm_decoder->Warmup());
  ASSERT_OK_AND_ASSIGN(const std::vector<float> warm_logits,
                       warm_decoder->Append(prompt));
  EXPECT_THAT(warm_logits, Pointwise(FloatNear(1e-5f), cold_logits));
}
#endif

TEST(Gemma4TfliteTest, ExtractsAndAppliesStaticActivationClamps) {
  const Config expected = SyntheticE2bTfliteConfig();
  constexpr float kBaseScale = 0.001f;
  const SyntheticGemma4TfliteBundle bundle = BuildSyntheticGemma4Bundle(
      expected, BundleOptions{.static_act_scale = kBaseScale});
  common::TfliteModelBuffers tflite_models{
      .prefill_decode = bundle.prefill_decode,
      .embedder = bundle.embedder,
      .per_layer_embedder = bundle.per_layer_embedder,
  };
  ASSERT_OK_AND_ASSIGN(auto src,
                       common::TfliteWeightSource::Open(tflite_models));
  ASSERT_OK_AND_ASSIGN(const Config inferred,
                       InferGemma4ConfigFromTflite(*src));
  EXPECT_OK(inferred.Validate());
  ASSERT_TRUE(inferred.per_layer_model_projection_input_clamp.has_value());
  EXPECT_FLOAT_EQ(inferred.per_layer_model_projection_input_clamp->min,
                  -128.0f * (kBaseScale * 1.2f));
  EXPECT_FLOAT_EQ(inferred.per_layer_model_projection_input_clamp->max,
                  127.0f * (kBaseScale * 1.2f));
  ASSERT_EQ(inferred.layer_activation_clamps.size(),
            static_cast<size_t>(expected.num_hidden_layers));
  ASSERT_TRUE(inferred.layer_activation_clamps[0].qkv_input.has_value());
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].qkv_input->min,
                  -128.0f * kBaseScale);
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].qkv_input->max,
                  127.0f * kBaseScale);
  ASSERT_TRUE(inferred.layer_activation_clamps[0].o_input.has_value());
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].o_input->max,
                  127.0f * (kBaseScale * 0.8f));
  ASSERT_TRUE(
      inferred.layer_activation_clamps[0].mlp_gate_up_input.has_value());
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].mlp_gate_up_input->max,
                  127.0f * (kBaseScale * 1.1f));
  ASSERT_TRUE(inferred.layer_activation_clamps[0].mlp_down_input.has_value());
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].mlp_down_input->max,
                  127.0f * (kBaseScale * 0.6f));
  ASSERT_TRUE(inferred.layer_activation_clamps[0].ple_gate_input.has_value());
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].ple_gate_input->max,
                  127.0f * (kBaseScale * 0.9f));
  ASSERT_TRUE(inferred.layer_activation_clamps[0].ple_proj_input.has_value());
  EXPECT_FLOAT_EQ(inferred.layer_activation_clamps[0].ple_proj_input->max,
                  127.0f * (kBaseScale * 0.7f));

  ASSERT_OK_AND_ASSIGN(
      auto xnn_rt,
      Gemma4Runtime::Create(
          {.tflite_models = tflite_models,
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));
  ASSERT_OK_AND_ASSIGN(
      auto ynn_rt,
      Gemma4Runtime::Create(
          {.tflite_models = tflite_models,
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<
              common::YnnpackRuntimeBackend<Gemma4ModelTraits>>()));

  // Unclamped reference bundle (identical weights, FP32 activation inputs)
  // must measurably diverge from the tightly clamped bundle.
  const SyntheticGemma4TfliteBundle unclamped_bundle =
      BuildSyntheticGemma4Bundle(expected);
  ASSERT_OK_AND_ASSIGN(
      auto unclamped_rt,
      Gemma4Runtime::Create(
          {.tflite_models = {.prefill_decode = unclamped_bundle.prefill_decode,
                             .embedder = unclamped_bundle.embedder,
                             .per_layer_embedder =
                                 unclamped_bundle.per_layer_embedder},
           .max_seq_len = 16,
           .load_tokenizer = false},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));

  const std::vector<int> prompt = {1, 5, 9, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_logits,
                       xnn_rt->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ynn_logits,
                       ynn_rt->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> unclamped_logits,
                       unclamped_rt->Prefill(prompt));
  EXPECT_THAT(ynn_logits, Pointwise(FloatNear(1e-3f), xnn_logits));
  float max_diff = 0.0f;
  for (size_t i = 0; i < xnn_logits.size(); ++i) {
    max_diff =
        std::max(max_diff, std::abs(xnn_logits[i] - unclamped_logits[i]));
  }
  EXPECT_GT(max_diff, 1e-2f);

#if defined(LITERT_GEMMA4_TEST_GPU)
  using MlDriftBackend = common::MlDriftRuntimeBackend<Gemma4ModelTraits>;
  if (absl::Status s = MlDriftBackend::CheckAvailable(); s.ok()) {
    ASSERT_OK_AND_ASSIGN(
        auto gpu_rt, Gemma4Runtime::Create(
                         {.tflite_models = tflite_models,
                          .max_seq_len = 16,
                          .load_tokenizer = false},
                         std::make_unique<MlDriftBackend>(
                             common::MlDriftBackendOptions{.use_fp16 = true})));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                         gpu_rt->Prefill(prompt));
    EXPECT_THAT(gpu_logits, Pointwise(FloatNear(2e-2f), xnn_logits));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_step, xnn_rt->Decode(7));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_step, gpu_rt->Decode(7));
    EXPECT_THAT(gpu_step, Pointwise(FloatNear(2e-2f), xnn_step));
  }
#endif

  // Mismatched shared Q/K/V activation range fails fast.
  const SyntheticGemma4TfliteBundle bad_bundle = BuildSyntheticGemma4Bundle(
      expected, BundleOptions{.static_act_scale = kBaseScale,
                              .mismatch_qkv_act_range = true});
  ASSERT_OK_AND_ASSIGN(
      auto bad_src, common::TfliteWeightSource::Open(
                        {.prefill_decode = bad_bundle.prefill_decode,
                         .embedder = bad_bundle.embedder,
                         .per_layer_embedder = bad_bundle.per_layer_embedder}));
  EXPECT_THAT(InferGemma4ConfigFromTflite(*bad_src),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Gemma4TfliteTest,
     InferConfigAndMapWeightsMatchesTwoStepAndCacheBlobRoundTrips) {
  const Config base_cfg = SyntheticE2bTfliteConfig();
  for (const float static_act_scale : {0.0f, 0.05f}) {
    const SyntheticGemma4TfliteBundle bundle = BuildSyntheticGemma4Bundle(
        base_cfg, BundleOptions{.static_act_scale = static_act_scale});
    ASSERT_OK_AND_ASSIGN(
        auto src, common::TfliteWeightSource::Open(
                      {.prefill_decode = bundle.prefill_decode,
                       .embedder = bundle.embedder,
                       .per_layer_embedder = bundle.per_layer_embedder}));

    ASSERT_OK_AND_ASSIGN(const Config two_cfg,
                         InferGemma4ConfigFromTflite(*src));
    ASSERT_OK_AND_ASSIGN(const common::TfliteWeightMapping two_map,
                         MapGemma4TfliteWeights(two_cfg, *src));

    ASSERT_OK_AND_ASSIGN(auto single_res, InferGemma4ConfigAndMapWeights(*src));
    const Config& single_cfg = single_res.first;
    const common::TfliteWeightMapping& single_map = single_res.second;

    const std::string two_blob = EncodeGemma4ConfigForCache(two_cfg);
    const std::string single_blob = EncodeGemma4ConfigForCache(single_cfg);
    EXPECT_EQ(single_blob, two_blob);
    EXPECT_EQ(single_cfg.vocab_size, two_cfg.vocab_size);
    EXPECT_EQ(single_cfg.hidden_size, two_cfg.hidden_size);
    EXPECT_EQ(single_cfg.num_hidden_layers, two_cfg.num_hidden_layers);
    EXPECT_EQ(single_cfg.layer_activation_clamps.size(),
              two_cfg.layer_activation_clamps.size());

    ASSERT_EQ(single_map.graph_to_tflite.size(),
              two_map.graph_to_tflite.size());
    for (const auto& [name, spec] : two_map.graph_to_tflite) {
      auto it = single_map.graph_to_tflite.find(name);
      ASSERT_NE(it, single_map.graph_to_tflite.end()) << name;
      EXPECT_EQ(it->second.single, spec.single) << name;
      EXPECT_EQ(it->second.multi_table_rows, spec.multi_table_rows) << name;
      EXPECT_EQ(it->second.reshape, spec.reshape) << name;
    }

    ASSERT_OK_AND_ASSIGN(const Config decoded,
                         DecodeGemma4ConfigFromCache(single_blob));
    EXPECT_EQ(EncodeGemma4ConfigForCache(decoded), single_blob);
    if (static_act_scale > 0.0f) {
      ASSERT_TRUE(decoded.per_layer_model_projection_input_clamp.has_value());
      EXPECT_TRUE(decoded.layer_activation_clamps[0].qkv_input.has_value());
    } else {
      EXPECT_FALSE(decoded.per_layer_model_projection_input_clamp.has_value());
      EXPECT_TRUE(decoded.layer_activation_clamps.empty());
    }

    EXPECT_THAT(DecodeGemma4ConfigFromCache(""),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(DecodeGemma4ConfigFromCache("bad-magic"),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(
        DecodeGemma4ConfigFromCache(
            absl::string_view(single_blob).substr(0, single_blob.size() - 1)),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(Gemma4TfliteTest,
     WarmMetadataCacheReusesConfigAndInvalidatesOnModelChange) {
  const Config base_cfg = SyntheticE2bTfliteConfig();
  const SyntheticGemma4TfliteBundle bundle_a = BuildSyntheticGemma4Bundle(
      base_cfg, BundleOptions{.static_act_scale = 0.05f});
  const SyntheticGemma4TfliteBundle bundle_a_bad_embed =
      BuildSyntheticGemma4Bundle(
          base_cfg,
          BundleOptions{.mismatch_embedder = true, .static_act_scale = 0.05f});
  const SyntheticGemma4TfliteBundle bundle_b = BuildSyntheticGemma4Bundle(
      base_cfg, BundleOptions{.static_act_scale = 0.25f});
  const SyntheticGemma4TfliteBundle bundle_b_bad_embed =
      BuildSyntheticGemma4Bundle(
          base_cfg,
          BundleOptions{.mismatch_embedder = true, .static_act_scale = 0.25f});

  auto to_models = [](const SyntheticGemma4TfliteBundle& b) {
    return common::TfliteModelBuffers{
        .prefill_decode = b.prefill_decode,
        .embedder = b.embedder,
        .per_layer_embedder = b.per_layer_embedder,
    };
  };

  ASSERT_OK_AND_ASSIGN(auto src_a,
                       common::TfliteWeightSource::Open(to_models(bundle_a)));
  ASSERT_OK_AND_ASSIGN(auto res_a, InferGemma4ConfigAndMapWeights(*src_a));
  ASSERT_OK_AND_ASSIGN(auto src_b,
                       common::TfliteWeightSource::Open(to_models(bundle_b)));
  ASSERT_OK_AND_ASSIGN(auto res_b, InferGemma4ConfigAndMapWeights(*src_b));
  ASSERT_TRUE(res_a.first.per_layer_model_projection_input_clamp.has_value());
  ASSERT_TRUE(res_b.first.per_layer_model_projection_input_clamp.has_value());
  ASSERT_NE(res_a.first.per_layer_model_projection_input_clamp->max,
            res_b.first.per_layer_model_projection_input_clamp->max);

  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/gemma4_warm_meta_cache.xnn");
  const std::string meta_cache_path = absl::StrCat(cache_path, ".tflmeta");
  constexpr absl::string_view kModelToken = "synthetic-e2b-meta-v1";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<common::TensorApiDecoder> cold_decoder,
      common::DecoderRegistry::Instance().Create(
          "gemma4", {.tflite_models = to_models(bundle_a),
                     .hardware = common::DecoderHardware::kCpu,
                     .max_seq_len = 16,
                     .prefill_buckets = {2},
                     .load_tokenizer = false,
                     .num_threads = 1,
                     .weight_cache_path = cache_path,
                     .weight_cache_model_token = std::string(kModelToken)}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cold_logits,
                       cold_decoder->Append({1, 5}));
  cold_decoder.reset();

  const std::optional<common::TfliteMetadataCacheEntry> cached =
      common::LoadTfliteMetadataCache(
          meta_cache_path, Gemma4RuntimeTraits::kName, kModelToken, *src_a);
  ASSERT_TRUE(cached.has_value());
  ASSERT_OK_AND_ASSIGN(const Config cached_cfg_a,
                       DecodeGemma4ConfigFromCache(cached->config_blob));
  ASSERT_TRUE(cached_cfg_a.per_layer_model_projection_input_clamp.has_value());
  EXPECT_FLOAT_EQ(cached_cfg_a.per_layer_model_projection_input_clamp->max,
                  res_a.first.per_layer_model_projection_input_clamp->max);

  // Warm `.tflmeta` hit skips `BuffersHaveIdenticalContent` and config
  // inference when metadata fingerprint + token match.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<common::TensorApiDecoder> warm_decoder,
      common::DecoderRegistry::Instance().Create(
          "gemma4", {.tflite_models = to_models(bundle_a_bad_embed),
                     .hardware = common::DecoderHardware::kCpu,
                     .max_seq_len = 16,
                     .prefill_buckets = {2},
                     .load_tokenizer = false,
                     .num_threads = 1,
                     .weight_cache_path = cache_path,
                     .weight_cache_model_token = std::string(kModelToken)}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> warm_logits,
                       warm_decoder->Append({1, 5}));
  EXPECT_THAT(warm_logits, Pointwise(FloatNear(1e-4f), cold_logits));
  warm_decoder.reset();

  // Changing tensor quantization range with the same cache path and token
  // invalidates `.tflmeta` via `MetadataFingerprint()`, re-running full cold
  // inspection + embedder equivalence verification.
  EXPECT_FALSE(
      common::DecoderRegistry::Instance()
          .Create("gemma4",
                  {.tflite_models = to_models(bundle_b_bad_embed),
                   .hardware = common::DecoderHardware::kCpu,
                   .max_seq_len = 16,
                   .prefill_buckets = {2},
                   .load_tokenizer = false,
                   .num_threads = 1,
                   .weight_cache_path = cache_path,
                   .weight_cache_model_token = std::string(kModelToken)})
          .ok());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<common::TensorApiDecoder> updated_decoder,
      common::DecoderRegistry::Instance().Create(
          "gemma4", {.tflite_models = to_models(bundle_b),
                     .hardware = common::DecoderHardware::kCpu,
                     .max_seq_len = 16,
                     .prefill_buckets = {2},
                     .load_tokenizer = false,
                     .num_threads = 1,
                     .weight_cache_path = cache_path,
                     .weight_cache_model_token = std::string(kModelToken)}));
  updated_decoder.reset();

  const std::optional<common::TfliteMetadataCacheEntry> updated =
      common::LoadTfliteMetadataCache(
          meta_cache_path, Gemma4RuntimeTraits::kName, kModelToken, *src_b);
  ASSERT_TRUE(updated.has_value());
  ASSERT_OK_AND_ASSIGN(const Config cached_cfg_b,
                       DecodeGemma4ConfigFromCache(updated->config_blob));
  ASSERT_TRUE(cached_cfg_b.per_layer_model_projection_input_clamp.has_value());
  EXPECT_FLOAT_EQ(cached_cfg_b.per_layer_model_projection_input_clamp->max,
                  res_b.first.per_layer_model_projection_input_clamp->max);
}

}  // namespace
}  // namespace litert::tensor::models::gemma4
