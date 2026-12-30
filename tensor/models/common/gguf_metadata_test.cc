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

#include "tensor/models/common/gguf_metadata.h"

#include <sys/stat.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "ggml.h"  // from @llama_cpp
#include "gguf.h"  // from @llama_cpp
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#include "sentencepiece_processor.h"  // from @sentencepiece
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
#include "include/tokenizers_cpp.h"  // from @tokenizers_cpp
#endif

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

constexpr absl::string_view kQwen3_5HfConfigPath =
    "qwen3_5/testdata/qwen3_5_0_8b_config.json";
constexpr absl::string_view kLfm2HfConfigPath =
    "lfm2/testdata/lfm2_5_1_2b_config.json";

std::string ReadRunfile(absl::string_view rel_path) {
  absl::StatusOr<std::string> contents =
      testing::ReadFileContents(testing::TestSrcPath(rel_path));
  ABSL_CHECK_OK(contents.status());
  return *contents;
}

void AddFakeTensor(gguf_context* gguf, ggml_context* ggml,
                   absl::string_view name, absl::Span<const int64_t> ne) {
  ggml_tensor* t = nullptr;
  if (ne.size() == 1) {
    t = ggml_new_tensor_1d(ggml, GGML_TYPE_F32, ne[0]);
  } else if (ne.size() == 2) {
    t = ggml_new_tensor_2d(ggml, GGML_TYPE_F32, ne[0], ne[1]);
  } else if (ne.size() == 3) {
    t = ggml_new_tensor_3d(ggml, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
  }
  const std::string name_str(name);
  ggml_set_name(t, name_str.c_str());
  gguf_add_tensor(gguf, t);
}

std::string WriteQwen3_5HeaderGguf(absl::string_view filename,
                                   uint32_t eos_token_id = 5) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  gguf_set_val_str(gguf, "general.architecture", "qwen35");
  gguf_set_val_u32(gguf, "qwen35.block_count", 24);
  gguf_set_val_u32(gguf, "qwen35.context_length", 262144);
  gguf_set_val_u32(gguf, "qwen35.embedding_length", 1024);
  gguf_set_val_u32(gguf, "qwen35.feed_forward_length", 3584);
  gguf_set_val_u32(gguf, "qwen35.attention.head_count", 8);
  gguf_set_val_u32(gguf, "qwen35.attention.head_count_kv", 2);
  gguf_set_val_u32(gguf, "qwen35.attention.key_length", 256);
  gguf_set_val_f32(gguf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
  gguf_set_val_f32(gguf, "qwen35.rope.freq_base", 10000000.0f);
  gguf_set_val_u32(gguf, "qwen35.rope.dimension_count", 64);
  gguf_set_val_u32(gguf, "qwen35.ssm.conv_kernel", 4);
  gguf_set_val_u32(gguf, "qwen35.ssm.state_size", 128);
  gguf_set_val_u32(gguf, "qwen35.ssm.group_count", 16);
  gguf_set_val_u32(gguf, "qwen35.ssm.time_step_rank", 16);
  gguf_set_val_u32(gguf, "qwen35.ssm.inner_size", 2048);
  gguf_set_val_u32(gguf, "qwen35.full_attention_interval", 4);

  const char* tokens[] = {
      "h", "i", "hi", "<|endoftext|>", "<|im_start|>", "<|im_end|>"};
  const int32_t token_types[] = {1, 1, 1, 3, 3, 3};
  const char* merges[] = {"h i"};
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
  gguf_set_val_str(gguf, "tokenizer.ggml.pre", "qwen35");
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 6);
  gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                    token_types, 6);
  gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges, 1);
  gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", eos_token_id);
  gguf_set_val_bool(gguf, "tokenizer.ggml.add_bos_token", false);
  gguf_set_val_str(gguf, "tokenizer.chat_template", "{{ messages }}");

  AddFakeTensor(gguf, ggml, "token_embd.weight", {1024, 248320});
  const std::string path = absl::StrCat(::testing::TempDir(), "/", filename);
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
  return path;
}

std::string WriteHeaderMinimalLfm2Gguf(absl::string_view filename,
                                       bool include_optional_kvs = false) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 256 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  gguf_set_val_str(gguf, "general.architecture", "lfm2");
  if (include_optional_kvs) {
    gguf_set_val_u32(gguf, "lfm2.context_length", 128000);
    gguf_set_val_f32(gguf, "lfm2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gguf, "lfm2.rope.freq_base", 1000000.0f);
    gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 7);
  }
  AddFakeTensor(gguf, ggml, "token_embd.weight", {2048, 65536});
  AddFakeTensor(gguf, ggml, "token_embd_norm.weight", {2048});
  AddFakeTensor(gguf, ggml, "blk.0.ffn_gate.weight", {2048, 8192});
  for (int l = 0; l < 16; ++l) {
    const bool is_attn =
        (l == 2 || l == 5 || l == 8 || l == 10 || l == 12 || l == 14);
    if (is_attn) {
      AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".attn_q_norm.weight"),
                    {64});
      AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".attn_q.weight"),
                    {2048, 2048});
      AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".attn_k.weight"),
                    {2048, 512});
      AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".attn_output.weight"),
                    {2048, 2048});
    } else {
      AddFakeTensor(gguf, ggml,
                    absl::StrCat("blk.", l, ".shortconv.conv.weight"),
                    {3, 2048});
    }
  }

  const std::string path = absl::StrCat(::testing::TempDir(), "/", filename);
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
  return path;
}

TEST(GgufMetadataTest,
     ComparesSynthesizedQwen3_5ConfigAgainstHuggingFaceConfigJson) {
  const std::string hf_raw = ReadRunfile(kQwen3_5HfConfigPath);
  const nlohmann::json hf_root = nlohmann::json::parse(hf_raw);
  const nlohmann::json& hf_text = hf_root.at("text_config");

  const std::string path = WriteQwen3_5HeaderGguf("qwen35_0_8b_hf_parity.gguf",
                                                  /*eos_token_id=*/248044);
  EXPECT_TRUE(IsGgufFile(path));
  EXPECT_EQ(ResolveGgufFile(path), path);
  EXPECT_THAT(ReadModelType(path), IsOkAndHolds("qwen3_5"));

  ASSERT_OK_AND_ASSIGN(const std::string synth_raw,
                       SynthesizeHfConfigJsonFromGguf(path));
  const nlohmann::json synth_json = nlohmann::json::parse(synth_raw);

  EXPECT_EQ(synth_json.at("model_type"), hf_root.at("model_type"));
  for (const char* key :
       {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "attn_output_gate", "full_attention_interval", "linear_conv_kernel_dim",
        "linear_key_head_dim", "linear_num_key_heads", "linear_num_value_heads",
        "linear_value_head_dim", "max_position_embeddings",
        "tie_word_embeddings", "eos_token_id", "layer_types"}) {
    EXPECT_EQ(synth_json.at(key), hf_text.at(key)) << key;
  }
  EXPECT_FLOAT_EQ(synth_json.at("rms_norm_eps").get<float>(),
                  hf_text.at("rms_norm_eps").get<float>());
  EXPECT_FLOAT_EQ(synth_json.at("rope_theta").get<float>(),
                  hf_text.at("rope_parameters").at("rope_theta").get<float>());
  EXPECT_DOUBLE_EQ(
      synth_json.at("partial_rotary_factor").get<double>(),
      hf_text.at("rope_parameters").at("partial_rotary_factor").get<double>());

  ASSERT_OK_AND_ASSIGN(const qwen3_5::Config from_gguf,
                       qwen3_5::Config::FromHfConfigJson(synth_raw));
  ASSERT_OK_AND_ASSIGN(const qwen3_5::Config from_hf,
                       qwen3_5::Config::FromHfConfigJson(hf_raw));
  EXPECT_EQ(from_gguf.vocab_size, from_hf.vocab_size);
  EXPECT_EQ(from_gguf.hidden_size, from_hf.hidden_size);
  EXPECT_EQ(from_gguf.intermediate_size, from_hf.intermediate_size);
  EXPECT_EQ(from_gguf.num_hidden_layers, from_hf.num_hidden_layers);
  EXPECT_FLOAT_EQ(from_gguf.rms_norm_eps, from_hf.rms_norm_eps);
  EXPECT_EQ(from_gguf.tie_word_embeddings, from_hf.tie_word_embeddings);
  EXPECT_EQ(from_gguf.num_attention_heads, from_hf.num_attention_heads);
  EXPECT_EQ(from_gguf.num_key_value_heads, from_hf.num_key_value_heads);
  EXPECT_EQ(from_gguf.head_dim, from_hf.head_dim);
  EXPECT_EQ(from_gguf.attn_output_gate, from_hf.attn_output_gate);
  EXPECT_FLOAT_EQ(from_gguf.rope_theta, from_hf.rope_theta);
  EXPECT_FLOAT_EQ(from_gguf.partial_rotary_factor,
                  from_hf.partial_rotary_factor);
  EXPECT_EQ(from_gguf.linear_num_key_heads, from_hf.linear_num_key_heads);
  EXPECT_EQ(from_gguf.linear_num_value_heads, from_hf.linear_num_value_heads);
  EXPECT_EQ(from_gguf.linear_key_head_dim, from_hf.linear_key_head_dim);
  EXPECT_EQ(from_gguf.linear_value_head_dim, from_hf.linear_value_head_dim);
  EXPECT_EQ(from_gguf.linear_conv_kernel_dim, from_hf.linear_conv_kernel_dim);
  EXPECT_EQ(from_gguf.layer_types, from_hf.layer_types);
}

TEST(GgufMetadataTest,
     ComparesSynthesizedLfm2ConfigAgainstHuggingFaceConfigJson) {
  const std::string hf_raw = ReadRunfile(kLfm2HfConfigPath);
  const nlohmann::json hf_json = nlohmann::json::parse(hf_raw);

  const std::string path = WriteHeaderMinimalLfm2Gguf(
      "lfm2_1_2b_hf_parity.gguf", /*include_optional_kvs=*/true);
  EXPECT_THAT(ReadModelType(path), IsOkAndHolds("lfm2"));

  ASSERT_OK_AND_ASSIGN(const std::string synth_raw,
                       SynthesizeHfConfigJsonFromGguf(path));
  const nlohmann::json synth_json = nlohmann::json::parse(synth_raw);

  for (const char* key :
       {"model_type", "vocab_size", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
        "bos_token_id", "eos_token_id", "conv_L_cache", "conv_bias",
        "tie_embedding", "layer_types"}) {
    EXPECT_EQ(synth_json.at(key), hf_json.at(key)) << key;
  }
  EXPECT_FALSE(synth_json.at("block_auto_adjust_ff_dim").get<bool>());
  EXPECT_FLOAT_EQ(synth_json.at("norm_eps").get<float>(),
                  hf_json.at("norm_eps").get<float>());
  EXPECT_FLOAT_EQ(synth_json.at("rope_theta").get<float>(),
                  hf_json.at("rope_theta").get<float>());

  ASSERT_OK_AND_ASSIGN(const lfm2::Config from_gguf,
                       lfm2::Config::FromHfConfigJson(synth_raw));
  ASSERT_OK_AND_ASSIGN(const lfm2::Config from_hf,
                       lfm2::Config::FromHfConfigJson(hf_raw));
  EXPECT_EQ(from_gguf.vocab_size, from_hf.vocab_size);
  EXPECT_EQ(from_gguf.hidden_size, from_hf.hidden_size);
  EXPECT_EQ(from_gguf.FfnDim(), from_hf.FfnDim());
  EXPECT_EQ(from_gguf.num_hidden_layers, from_hf.num_hidden_layers);
  EXPECT_FLOAT_EQ(from_gguf.norm_eps, from_hf.norm_eps);
  EXPECT_EQ(from_gguf.tie_word_embeddings, from_hf.tie_word_embeddings);
  EXPECT_EQ(from_gguf.num_attention_heads, from_hf.num_attention_heads);
  EXPECT_EQ(from_gguf.num_key_value_heads, from_hf.num_key_value_heads);
  EXPECT_EQ(from_gguf.HeadDim(), from_hf.HeadDim());
  EXPECT_FLOAT_EQ(from_gguf.rope_theta, from_hf.rope_theta);
  EXPECT_EQ(from_gguf.conv_L_cache, from_hf.conv_L_cache);
  EXPECT_EQ(from_gguf.conv_bias, from_hf.conv_bias);
  EXPECT_EQ(from_gguf.layer_types, from_hf.layer_types);
}

TEST(GgufMetadataTest, SynthesizesQwen3_5_27BConfigFromGgufMetadata) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  gguf_set_val_str(gguf, "general.architecture", "qwen35");
  gguf_set_val_u32(gguf, "qwen35.block_count", 64);
  gguf_set_val_u32(gguf, "qwen35.context_length", 262144);
  gguf_set_val_u32(gguf, "qwen35.embedding_length", 5120);
  gguf_set_val_u32(gguf, "qwen35.feed_forward_length", 17408);
  gguf_set_val_u32(gguf, "qwen35.attention.head_count", 24);
  gguf_set_val_u32(gguf, "qwen35.attention.head_count_kv", 4);
  gguf_set_val_u32(gguf, "qwen35.attention.key_length", 256);
  gguf_set_val_f32(gguf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
  gguf_set_val_f32(gguf, "qwen35.rope.freq_base", 10000000.0f);
  gguf_set_val_u32(gguf, "qwen35.rope.dimension_count", 64);
  gguf_set_val_u32(gguf, "qwen35.ssm.conv_kernel", 4);
  gguf_set_val_u32(gguf, "qwen35.ssm.state_size", 128);
  gguf_set_val_u32(gguf, "qwen35.ssm.group_count", 16);
  gguf_set_val_u32(gguf, "qwen35.ssm.time_step_rank", 48);
  gguf_set_val_u32(gguf, "qwen35.ssm.inner_size", 6144);
  gguf_set_val_u32(gguf, "qwen35.full_attention_interval", 4);

  AddFakeTensor(gguf, ggml, "token_embd.weight", {5120, 248320});
  AddFakeTensor(gguf, ggml, "output.weight", {5120, 248320});
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/qwen35_27b_meta.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  ASSERT_OK_AND_ASSIGN(const std::string json,
                       SynthesizeHfConfigJsonFromGguf(path));
  ASSERT_OK_AND_ASSIGN(const qwen3_5::Config parsed,
                       qwen3_5::Config::FromHfConfigJson(json));
  const qwen3_5::Config expected = qwen3_5::Config::Qwen3_5_27B();
  EXPECT_EQ(parsed.vocab_size, expected.vocab_size);
  EXPECT_EQ(parsed.hidden_size, expected.hidden_size);
  EXPECT_EQ(parsed.intermediate_size, expected.intermediate_size);
  EXPECT_EQ(parsed.num_hidden_layers, expected.num_hidden_layers);
  EXPECT_FALSE(parsed.tie_word_embeddings);
  EXPECT_EQ(parsed.tie_word_embeddings, expected.tie_word_embeddings);
  EXPECT_EQ(parsed.num_attention_heads, expected.num_attention_heads);
  EXPECT_EQ(parsed.num_key_value_heads, expected.num_key_value_heads);
  EXPECT_EQ(parsed.head_dim, expected.head_dim);
  EXPECT_EQ(parsed.linear_num_key_heads, expected.linear_num_key_heads);
  EXPECT_EQ(parsed.linear_num_value_heads, expected.linear_num_value_heads);
  EXPECT_EQ(parsed.linear_key_head_dim, expected.linear_key_head_dim);
  EXPECT_EQ(parsed.linear_value_head_dim, expected.linear_value_head_dim);
  EXPECT_EQ(parsed.layer_types, expected.layer_types);
}

TEST(GgufMetadataTest, SynthesizesLfm2ConfigFromHeaderMinimalGgufTensors) {
  const std::string path = WriteHeaderMinimalLfm2Gguf("lfm2_minimal.gguf");
  ASSERT_OK_AND_ASSIGN(const std::string json,
                       SynthesizeHfConfigJsonFromGguf(path));
  ASSERT_OK_AND_ASSIGN(const lfm2::Config parsed,
                       lfm2::Config::FromHfConfigJson(json));
  const lfm2::Config expected = lfm2::Config::Lfm2_5_1_2B();
  EXPECT_EQ(parsed.vocab_size, expected.vocab_size);
  EXPECT_EQ(parsed.hidden_size, expected.hidden_size);
  EXPECT_EQ(parsed.FfnDim(), expected.FfnDim());
  EXPECT_EQ(parsed.num_hidden_layers, expected.num_hidden_layers);
  EXPECT_EQ(parsed.tie_word_embeddings, expected.tie_word_embeddings);
  EXPECT_EQ(parsed.num_attention_heads, expected.num_attention_heads);
  EXPECT_EQ(parsed.num_key_value_heads, expected.num_key_value_heads);
  EXPECT_EQ(parsed.conv_L_cache, expected.conv_L_cache);
  EXPECT_EQ(parsed.conv_bias, expected.conv_bias);
  EXPECT_EQ(parsed.layer_types, expected.layer_types);
}

TEST(GgufMetadataTest, RejectsUnsupportedGgufArchitectures) {
  struct UnsupportedCase {
    absl::string_view gguf_arch;
    absl::string_view expected_model_type;
  };
  const UnsupportedCase cases[] = {
      {"llama", "llama"},         {"gemma3", "gemma3"},
      {"mamba", "mamba"},         {"qwen35moe", "qwen3_5_moe"},
      {"deepseek2", "deepseek2"},
  };
  for (const UnsupportedCase& tc : cases) {
    gguf_context* gguf = gguf_init_empty();
    ggml_init_params params = {
        .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
    ggml_context* ggml = ggml_init(params);
    const absl::Cleanup cleanup = [gguf, ggml] {
      ggml_free(ggml);
      gguf_free(gguf);
    };

    const std::string arch_str(tc.gguf_arch);
    gguf_set_val_str(gguf, "general.architecture", arch_str.c_str());
    gguf_set_val_u32(gguf, absl::StrCat(tc.gguf_arch, ".block_count").c_str(),
                     4);
    gguf_set_val_u32(
        gguf, absl::StrCat(tc.gguf_arch, ".embedding_length").c_str(), 1024);
    gguf_set_val_u32(
        gguf, absl::StrCat(tc.gguf_arch, ".feed_forward_length").c_str(), 4096);
    gguf_set_val_u32(
        gguf, absl::StrCat(tc.gguf_arch, ".attention.head_count").c_str(), 8);
    gguf_set_val_u32(
        gguf, absl::StrCat(tc.gguf_arch, ".attention.head_count_kv").c_str(),
        2);
    AddFakeTensor(gguf, ggml, "token_embd.weight", {1024, 32000});

    const std::string path = absl::StrCat(::testing::TempDir(), "/unsupported_",
                                          tc.gguf_arch, ".gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

    EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(path),
                StatusIs(absl::StatusCode::kUnimplemented))
        << tc.gguf_arch;
    ASSERT_OK_AND_ASSIGN(const GgufChatMetadata meta,
                         ReadGgufChatMetadata(path));
    EXPECT_EQ(meta.model_type, tc.expected_model_type);
  }
}

TEST(GgufMetadataTest, RejectsIncompleteGgufArchitectureMetadata) {
  // 1. `qwen35` missing SSM dimensions and tensors must fail with
  // `InvalidArgumentError` rather than falling back to hardcoded 0.8B defaults.
  {
    gguf_context* gguf = gguf_init_empty();
    ggml_init_params params = {
        .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
    ggml_context* ggml = ggml_init(params);
    const absl::Cleanup cleanup = [gguf, ggml] {
      ggml_free(ggml);
      gguf_free(gguf);
    };
    gguf_set_val_str(gguf, "general.architecture", "qwen35");
    gguf_set_val_u32(gguf, "qwen35.block_count", 4);
    gguf_set_val_u32(gguf, "qwen35.embedding_length", 1024);
    gguf_set_val_u32(gguf, "qwen35.feed_forward_length", 3584);
    gguf_set_val_u32(gguf, "qwen35.attention.head_count", 8);
    gguf_set_val_u32(gguf, "qwen35.attention.head_count_kv", 2);
    gguf_set_val_u32(gguf, "qwen35.attention.key_length", 256);
    gguf_set_val_u32(gguf, "qwen35.full_attention_interval", 4);
    AddFakeTensor(gguf, ggml, "token_embd.weight", {1024, 32000});

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/qwen35_missing_ssm.gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
    EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(path),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 2. `lfm2` missing both per-layer operator tensors and `full_attn_idxs` must
  // fail rather than guessing a layer schedule.
  {
    gguf_context* gguf = gguf_init_empty();
    ggml_init_params params = {
        .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
    ggml_context* ggml = ggml_init(params);
    const absl::Cleanup cleanup = [gguf, ggml] {
      ggml_free(ggml);
      gguf_free(gguf);
    };
    gguf_set_val_str(gguf, "general.architecture", "lfm2");
    gguf_set_val_u32(gguf, "lfm2.block_count", 4);
    gguf_set_val_u32(gguf, "lfm2.embedding_length", 2048);
    gguf_set_val_u32(gguf, "lfm2.feed_forward_length", 8192);
    gguf_set_val_u32(gguf, "lfm2.attention.head_count", 32);
    gguf_set_val_u32(gguf, "lfm2.attention.head_count_kv", 8);
    AddFakeTensor(gguf, ggml, "token_embd.weight", {2048, 65536});

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/lfm2_missing_schedule.gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
    EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(path),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 3. `qwen3` missing `attention.head_count_kv` (and `attn_k.weight`) must
  // fail rather than defaulting `num_key_value_heads` to `num_attention_heads`.
  {
    gguf_context* gguf = gguf_init_empty();
    ggml_init_params params = {
        .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
    ggml_context* ggml = ggml_init(params);
    const absl::Cleanup cleanup = [gguf, ggml] {
      ggml_free(ggml);
      gguf_free(gguf);
    };
    gguf_set_val_str(gguf, "general.architecture", "qwen3");
    gguf_set_val_u32(gguf, "qwen3.block_count", 2);
    gguf_set_val_u32(gguf, "qwen3.embedding_length", 1024);
    gguf_set_val_u32(gguf, "qwen3.feed_forward_length", 3072);
    gguf_set_val_u32(gguf, "qwen3.attention.head_count", 16);
    AddFakeTensor(gguf, ggml, "token_embd.weight", {1024, 151936});

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/qwen3_missing_kv_heads.gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
    EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(path),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(GgufMetadataTest, SynthesizesTokenizerAndChatMetadataFromGguf) {
  const std::string qwen_path = WriteQwen3_5HeaderGguf("qwen35_tok.gguf");
  ASSERT_OK_AND_ASSIGN(const std::string tok_json,
                       SynthesizeHfTokenizerJsonFromGguf(qwen_path));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  std::unique_ptr<tokenizers::Tokenizer> tok =
      tokenizers::Tokenizer::FromBlobJSON(tok_json);
  ASSERT_NE(tok, nullptr);
  EXPECT_EQ(tok->GetVocabSize(), 6);
  EXPECT_THAT(tok->Encode("<|im_start|>hi<|im_end|>"), ElementsAre(4, 2, 5));
  EXPECT_EQ(tok->Decode({4, 2, 5}), "<|im_start|>hi<|im_end|>");
#endif

  ASSERT_OK_AND_ASSIGN(const GgufChatMetadata meta,
                       ReadGgufChatMetadata(qwen_path));
  EXPECT_EQ(meta.model_type, "qwen3_5");
  EXPECT_EQ(meta.max_position_embeddings, 262144);
  EXPECT_FALSE(meta.add_bos_token);
  EXPECT_THAT(meta.eos_token_ids, ElementsAre(5, 3));
  EXPECT_EQ(meta.eos_token_str, "<|im_end|>");
  EXPECT_EQ(meta.chat_template, "{{ messages }}");

  // GGUF omitting `tokenizer.ggml.tokens` returns `NotFoundError` even if a
  // `tokenizer.json` exists in the parent directory (standalone GGUF files
  // never silently read parent-directory sidecars).
  const std::string sidecar_dir =
      absl::StrCat(::testing::TempDir(), "/lfm2_parent_sidecar_ignored");
  mkdir(sidecar_dir.c_str(), 0755);
  {
    std::ofstream out(absl::StrCat(sidecar_dir, "/tokenizer.json"),
                      std::ios::binary);
    out << tok_json;
  }
  const std::string lfm_path =
      WriteHeaderMinimalLfm2Gguf("lfm2_parent_sidecar_ignored/model.gguf");
  EXPECT_THAT(SynthesizeHfTokenizerJsonFromGguf(lfm_path),
              StatusIs(absl::StatusCode::kNotFound));

  // Without `tokenizer.ggml.*` metadata, `ReadGgufChatMetadata` leaves BOS/EOS
  // unset rather than guessing architecture-specific token IDs.
  ASSERT_OK_AND_ASSIGN(const GgufChatMetadata lfm_meta,
                       ReadGgufChatMetadata(lfm_path));
  EXPECT_EQ(lfm_meta.model_type, "lfm2");
  EXPECT_EQ(lfm_meta.bos_token_id, -1);
  EXPECT_FALSE(lfm_meta.add_bos_token);
  EXPECT_THAT(lfm_meta.eos_token_ids, IsEmpty());
}

TEST(GgufMetadataTest, InfersHeadDimFromAttnOutputBeforeHiddenSize) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  // `num_attention_heads * head_dim = 8 * 256 = 2048 != hidden_size (1024)`,
  // with both `attention.key_length` and `attn_q_norm.weight` omitted so
  // `head_dim` must be inferred from `attn_output.weight` (`ne[0] = 2048`).
  gguf_set_val_str(gguf, "general.architecture", "qwen35");
  gguf_set_val_u32(gguf, "qwen35.block_count", 4);
  gguf_set_val_u32(gguf, "qwen35.embedding_length", 1024);
  gguf_set_val_u32(gguf, "qwen35.feed_forward_length", 3584);
  gguf_set_val_u32(gguf, "qwen35.attention.head_count", 8);
  gguf_set_val_u32(gguf, "qwen35.ssm.state_size", 128);
  AddFakeTensor(gguf, ggml, "token_embd.weight", {1024, 248320});
  for (int l = 0; l < 3; ++l) {
    AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".ssm_conv1d.weight"),
                  {4, 6144});
    AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".ssm_a"), {16});
    AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".ssm_out.weight"),
                  {2048, 1024});
  }
  AddFakeTensor(gguf, ggml, "blk.3.attn_q.weight", {1024, 4096});
  AddFakeTensor(gguf, ggml, "blk.3.attn_k.weight", {1024, 512});
  AddFakeTensor(gguf, ggml, "blk.3.attn_output.weight", {2048, 1024});

  const std::string path =
      absl::StrCat(::testing::TempDir(), "/qwen35_head_dim_from_out.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  ASSERT_OK_AND_ASSIGN(const std::string json,
                       SynthesizeHfConfigJsonFromGguf(path));
  ASSERT_OK_AND_ASSIGN(const qwen3_5::Config parsed,
                       qwen3_5::Config::FromHfConfigJson(json));
  EXPECT_EQ(parsed.head_dim, 256);
  EXPECT_EQ(parsed.num_key_value_heads, 2);
  EXPECT_TRUE(parsed.attn_output_gate);
}

TEST(GgufMetadataTest, PreservesUnusedTokensAndRejectsDuplicateNormalTokens) {
  {
    gguf_context* gguf = gguf_init_empty();
    const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };

    gguf_set_val_str(gguf, "general.architecture", "qwen35");
    // Interleave leading CONTROL (3), NORMAL (1), duplicate UNUSED (5),
    // USER_DEFINED (4), turn CONTROL (3), and trailing empty UNUSED (5)
    // padding tokens.
    const char* tokens[] = {"<|startoftext|>",
                            "h",
                            "i",
                            "hi",
                            "<unused>",
                            "<unused>",
                            "<tool_call>",
                            "<|im_start|>",
                            "<|im_end|>",
                            "",
                            ""};
    const int32_t token_types[] = {3, 1, 1, 1, 5, 5, 4, 3, 3, 5, 5};
    const char* merges[] = {"h i"};
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 11);
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                      token_types, 11);
    gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges, 1);

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/unused_tokens.gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

    ASSERT_OK_AND_ASSIGN(const std::string tok_json,
                         SynthesizeHfTokenizerJsonFromGguf(path));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
    std::unique_ptr<tokenizers::Tokenizer> tok =
        tokenizers::Tokenizer::FromBlobJSON(tok_json);
    ASSERT_NE(tok, nullptr);
    EXPECT_EQ(tok->GetVocabSize(), 11);
    EXPECT_EQ(tok->TokenToId("<|startoftext|>"), 0);
    EXPECT_EQ(tok->TokenToId("hi"), 3);
    EXPECT_EQ(tok->TokenToId("<unused>"), 4);
    EXPECT_EQ(tok->TokenToId("<tool_call>"), 6);
    EXPECT_EQ(tok->TokenToId("<|im_start|>"), 7);
    EXPECT_EQ(tok->TokenToId("<|im_end|>"), 8);
    EXPECT_THAT(tok->Encode("<|im_start|>hi<tool_call><|im_end|>"),
                ElementsAre(7, 3, 6, 8));
    EXPECT_EQ(tok->Decode({7, 3, 6, 8}), "<|im_start|>hi<tool_call><|im_end|>");
#else
    EXPECT_FALSE(tok_json.empty());
#endif
  }

  // Duplicate non-unused (`NORMAL`) tokens are rejected as malformed metadata.
  {
    gguf_context* gguf = gguf_init_empty();
    const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };

    gguf_set_val_str(gguf, "general.architecture", "qwen35");
    const char* tokens[] = {"a", "b", "a"};
    const int32_t token_types[] = {1, 1, 1};
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 3);
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                      token_types, 3);

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/dup_normal_tokens.gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
    EXPECT_THAT(SynthesizeHfTokenizerJsonFromGguf(path),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

// Writes a header-only Gemma 4 GGUF with the given vocab and merges and
// returns its path.
std::string WriteGemma4TokenizerGguf(absl::string_view name,
                                     absl::Span<const char* const> tokens,
                                     absl::Span<const char* const> merges) {
  gguf_context* gguf = gguf_init_empty();
  const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };
  gguf_set_val_str(gguf, "general.architecture", "gemma4");
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "gemma4");
  std::vector<int32_t> token_types(tokens.size(), 1);
  token_types[0] = 3;
  std::vector<const char*> token_ptrs(tokens.begin(), tokens.end());
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", token_ptrs.data(),
                   token_ptrs.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                    token_types.data(), token_types.size());
  std::vector<const char*> merge_ptrs(merges.begin(), merges.end());
  gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merge_ptrs.data(),
                   merge_ptrs.size());
  const std::string path = absl::StrCat(::testing::TempDir(), "/", name);
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
  return path;
}

TEST(GgufMetadataTest, EscapesTokenizerVocabAndMergesAndRejectsInvalidUtf8) {
  const char* const tokens[] = {
      "<pad>", "\"", "\\",      "\n",           "\t\b\f\r", "\x01\x1f",
      "\x7f",  "/",  "a\"b\\c", "\xe2\x96\x81", "\xc3\xa9", "\xf0\x9f\x98\x80",
      "<unk>"};
  const char* const merges[] = {"\" \\", "\xe2\x96\x81 \xc3\xa9", "a\"b \\c"};
  const std::string path =
      WriteGemma4TokenizerGguf("escaped_tokens.gguf", tokens, merges);
  ASSERT_OK_AND_ASSIGN(const std::string tok_json,
                       SynthesizeHfTokenizerJsonFromGguf(path));
  EXPECT_THAT(tok_json, HasSubstr(R"("\u0001\u001f":5)"));
  EXPECT_THAT(tok_json, HasSubstr(R"("\t\b\f\r":4)"));
  const nlohmann::json parsed = nlohmann::json::parse(tok_json);
  const nlohmann::json& vocab = parsed.at("model").at("vocab");
  ASSERT_EQ(vocab.size(), std::size(tokens));
  for (size_t i = 0; i < std::size(tokens); ++i) {
    EXPECT_EQ(vocab.at(tokens[i]), i) << "token " << i;
  }
  EXPECT_EQ(parsed.at("model").at("merges"),
            nlohmann::json(std::vector<std::string>(std::begin(merges),
                                                    std::end(merges))));
  EXPECT_EQ(parsed.at("model").at("unk_token"), "<unk>");
  EXPECT_EQ(parsed.at("added_tokens").size(), 1u);

  const char* const bad_tokens[] = {"<pad>", "ok", "\xc0\xaf"};
  EXPECT_THAT(SynthesizeHfTokenizerJsonFromGguf(WriteGemma4TokenizerGguf(
                  "overlong_token.gguf", bad_tokens, merges)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  const char* const bad_merges[] = {"o k\xff"};
  EXPECT_THAT(SynthesizeHfTokenizerJsonFromGguf(WriteGemma4TokenizerGguf(
                  "invalid_merge.gguf", tokens, bad_merges)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GgufMetadataTest,
     StandaloneGgufIgnoresParentSidecarsUnlessModelDirIsExplicit) {
  const std::string dir =
      absl::StrCat(::testing::TempDir(), "/gguf_sidecar_isolation");
  mkdir(dir.c_str(), 0755);
  const std::string gguf_path =
      WriteQwen3_5HeaderGguf("gguf_sidecar_isolation/model.gguf");

  // `ResolveGgufFile` accepts only direct `.gguf` file paths and never scans
  // directories.
  EXPECT_EQ(ResolveGgufFile(dir), "");
  EXPECT_EQ(ResolveGgufFile(gguf_path), gguf_path);
  EXPECT_EQ(ResolveGgufFile("", gguf_path), gguf_path);

  // Place `config.json` and `tokenizer.json` in the parent directory of
  // `model.gguf`.
  const std::string sidecar_config = R"({"model_type":"custom_sidecar"})";
  {
    std::ofstream out(absl::StrCat(dir, "/config.json"), std::ios::binary);
    out << sidecar_config;
  }
  ASSERT_OK_AND_ASSIGN(const std::string base_tok_json,
                       SynthesizeHfTokenizerJsonFromGguf(gguf_path));
  nlohmann::json sidecar_tok = nlohmann::json::parse(base_tok_json);
  sidecar_tok["added_tokens"].push_back({
      {"id", 6},
      {"content", "<|sidecar_only|>"},
      {"single_word", false},
      {"lstrip", false},
      {"rstrip", false},
      {"normalized", false},
      {"special", true},
  });
  {
    std::ofstream out(absl::StrCat(dir, "/tokenizer.json"), std::ios::binary);
    out << sidecar_tok.dump();
  }

  // Standalone `.gguf` options (`gguf_path` alone or `model_dir = .../x.gguf`)
  // synthesize strictly from the GGUF header and ignore parent-dir sidecars.
  RuntimeOptions by_gguf_path{.gguf_path = gguf_path};
  RuntimeOptions by_model_dir_file{.model_dir = gguf_path};
  ASSERT_OK_AND_ASSIGN(const std::string synth_from_gguf_opt,
                       runtime_internal::ReadConfigJson(by_gguf_path));
  ASSERT_OK_AND_ASSIGN(const qwen3_5::Config parsed_gguf_opt,
                       qwen3_5::Config::FromHfConfigJson(synth_from_gguf_opt));
  EXPECT_EQ(parsed_gguf_opt.hidden_size, 1024);

  ASSERT_OK_AND_ASSIGN(const std::string synth_from_file_opt,
                       runtime_internal::ReadConfigJson(by_model_dir_file));
  ASSERT_OK_AND_ASSIGN(const qwen3_5::Config parsed_file_opt,
                       qwen3_5::Config::FromHfConfigJson(synth_from_file_opt));
  EXPECT_EQ(parsed_file_opt.hidden_size, 1024);

#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  ASSERT_OK_AND_ASSIGN(
      runtime_internal::LoadedTokenizer tok_from_gguf_opt_loaded,
      runtime_internal::LoadTokenizer(by_gguf_path,
                                      /*prefer_sentencepiece=*/false));
  const std::unique_ptr<tokenizers::Tokenizer> tok_from_gguf_opt =
      std::move(tok_from_gguf_opt_loaded.tokenizer);
  EXPECT_EQ(tok_from_gguf_opt->GetVocabSize(), 6);
  EXPECT_EQ(tok_from_gguf_opt->TokenToId("<|sidecar_only|>"), -1);

  ASSERT_OK_AND_ASSIGN(
      runtime_internal::LoadedTokenizer tok_from_file_opt_loaded,
      runtime_internal::LoadTokenizer(by_model_dir_file,
                                      /*prefer_sentencepiece=*/false));
  const std::unique_ptr<tokenizers::Tokenizer> tok_from_file_opt =
      std::move(tok_from_file_opt_loaded.tokenizer);
  EXPECT_EQ(tok_from_file_opt->GetVocabSize(), 6);
  EXPECT_EQ(tok_from_file_opt->TokenToId("<|sidecar_only|>"), -1);
#endif

  // When an explicit directory `model_dir` is passed alongside `gguf_path`,
  // `model_dir` sidecars are used.
  RuntimeOptions explicit_dir_and_gguf{.model_dir = dir,
                                       .gguf_path = gguf_path};
  EXPECT_THAT(runtime_internal::ReadConfigJson(explicit_dir_and_gguf),
              IsOkAndHolds(sidecar_config));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  ASSERT_OK_AND_ASSIGN(
      runtime_internal::LoadedTokenizer tok_explicit_dir_loaded,
      runtime_internal::LoadTokenizer(explicit_dir_and_gguf,
                                      /*prefer_sentencepiece=*/false));
  const std::unique_ptr<tokenizers::Tokenizer> tok_explicit_dir =
      std::move(tok_explicit_dir_loaded.tokenizer);
  EXPECT_EQ(tok_explicit_dir->TokenToId("<|sidecar_only|>"), 6);
#endif

  // Directory without `config.json` / `tokenizer.json` returns `NotFoundError`
  // even if a `.gguf` file is inside that directory, and empty options return
  // `InvalidArgumentError`.
  const std::string gguf_only_dir =
      absl::StrCat(::testing::TempDir(), "/dir_with_only_gguf");
  mkdir(gguf_only_dir.c_str(), 0755);
  WriteQwen3_5HeaderGguf("dir_with_only_gguf/model.gguf");
  RuntimeOptions dir_only_opts{.model_dir = gguf_only_dir};
  EXPECT_THAT(runtime_internal::ReadConfigJson(dir_only_opts),
              StatusIs(absl::StatusCode::kNotFound));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  EXPECT_THAT(runtime_internal::LoadTokenizer(dir_only_opts,
                                              /*prefer_sentencepiece=*/false),
              StatusIs(absl::StatusCode::kNotFound));
#endif
  EXPECT_THAT(runtime_internal::ReadConfigJson(RuntimeOptions{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  EXPECT_THAT(runtime_internal::LoadTokenizer(RuntimeOptions{},
                                              /*prefer_sentencepiece=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));
#endif
}

TEST(GgufMetadataTest, RejectsUnsupportedGgufTokenizerModel) {
  gguf_context* gguf = gguf_init_empty();
  const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };
  gguf_set_val_str(gguf, "general.architecture", "llama");
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
  const char* tokens[] = {"<unk>", "<s>", "</s>", "hello"};
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 4);
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/spm_llama_tok.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  EXPECT_THAT(SynthesizeHfTokenizerJsonFromGguf(path),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(GgufMetadataTest, RejectsGgufMissingGeneralArchitecture) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  // Even when architecture-suggestive tensor names exist, omitting
  // `general.architecture` must fail closed rather than guessing the model
  // family from tensor names.
  AddFakeTensor(gguf, ggml, "token_embd.weight", {1024, 32000});
  AddFakeTensor(gguf, ggml, "blk.0.ssm_a", {16});
  AddFakeTensor(gguf, ggml, "blk.0.shortconv.conv.weight", {3, 1024});
  AddFakeTensor(gguf, ggml, "blk.0.attn_q.weight", {1024, 1024});
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/missing_general_arch.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ReadModelType(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ReadGgufChatMetadata(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Passing a directory path to header readers also returns
  // `InvalidArgumentError` via the `!S_ISREG` check.
  EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(::testing::TempDir()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GgufMetadataTest, SynthesizesLfm2MoeConfigFromGgufHeader) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 256 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  gguf_set_val_str(gguf, "general.architecture", "lfm2moe");
  gguf_set_val_u32(gguf, "lfm2moe.block_count", 24);
  gguf_set_val_u32(gguf, "lfm2moe.embedding_length", 2048);
  gguf_set_val_u32(gguf, "lfm2moe.feed_forward_length", 7168);
  gguf_set_val_u32(gguf, "lfm2moe.attention.head_count", 32);
  gguf_set_val_u32(gguf, "lfm2moe.attention.head_count_kv", 8);
  gguf_set_val_f32(gguf, "lfm2moe.attention.layer_norm_rms_epsilon", 1e-5f);
  gguf_set_val_f32(gguf, "lfm2moe.rope.freq_base", 1000000.0f);
  gguf_set_val_u32(gguf, "lfm2moe.ssm.conv_kernel", 3);
  gguf_set_val_u32(gguf, "lfm2moe.leading_dense_block_count", 2);
  gguf_set_val_u32(gguf, "lfm2moe.expert_feed_forward_length", 1792);
  gguf_set_val_u32(gguf, "lfm2moe.expert_count", 32);
  gguf_set_val_u32(gguf, "lfm2moe.expert_used_count", 4);
  gguf_set_val_f32(gguf, "lfm2moe.expert_weights_scale", 1.0f);

  AddFakeTensor(gguf, ggml, "token_embd.weight", {2048, 65536});
  for (int l = 0; l < 24; ++l) {
    const bool is_attn =
        (l == 2 || l == 6 || l == 10 || l == 14 || l == 18 || l == 21);
    if (is_attn) {
      AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".attn_q.weight"),
                    {2048, 2048});
    } else {
      AddFakeTensor(gguf, ggml,
                    absl::StrCat("blk.", l, ".shortconv.conv.weight"),
                    {3, 2048});
    }
    if (l >= 2) {
      AddFakeTensor(gguf, ggml,
                    absl::StrCat("blk.", l, ".ffn_gate_exps.weight"),
                    {2048, 1792, 32});
      AddFakeTensor(gguf, ggml, absl::StrCat("blk.", l, ".exp_probs_b.bias"),
                    {32});
    }
  }
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/lfm2_moe_meta.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  EXPECT_THAT(ReadModelType(path), IsOkAndHolds("lfm2_moe"));
  ASSERT_OK_AND_ASSIGN(const std::string json,
                       SynthesizeHfConfigJsonFromGguf(path));
  ASSERT_OK_AND_ASSIGN(const lfm2::Config parsed,
                       lfm2::Config::FromHfConfigJson(json));
  const lfm2::Config expected = lfm2::Config::Lfm2_8B_A1B();
  EXPECT_TRUE(parsed.IsMoe());
  EXPECT_EQ(parsed.vocab_size, expected.vocab_size);
  EXPECT_EQ(parsed.hidden_size, expected.hidden_size);
  EXPECT_EQ(parsed.FfnDim(), expected.FfnDim());
  EXPECT_EQ(parsed.num_hidden_layers, expected.num_hidden_layers);
  EXPECT_EQ(parsed.num_dense_layers, expected.num_dense_layers);
  EXPECT_EQ(parsed.moe_intermediate_size, expected.moe_intermediate_size);
  EXPECT_EQ(parsed.num_experts, expected.num_experts);
  EXPECT_EQ(parsed.num_experts_per_tok, expected.num_experts_per_tok);
  EXPECT_EQ(parsed.use_expert_bias, expected.use_expert_bias);
  EXPECT_EQ(parsed.norm_topk_prob, expected.norm_topk_prob);
  EXPECT_FLOAT_EQ(parsed.routed_scaling_factor, expected.routed_scaling_factor);
  EXPECT_EQ(parsed.layer_types, expected.layer_types);
}

TEST(GgufMetadataTest,
     SynthesizesGemma4ConfigAndSentencePieceBpeTokenizerFromGgufHeader) {
  gguf_context* gguf = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 256 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml = ggml_init(params);
  const absl::Cleanup cleanup = [gguf, ggml] {
    ggml_free(ggml);
    gguf_free(gguf);
  };

  gguf_set_val_str(gguf, "general.architecture", "gemma4");
  gguf_set_val_u32(gguf, "gemma4.block_count", 4);
  gguf_set_val_u32(gguf, "gemma4.context_length", 131072);
  gguf_set_val_u32(gguf, "gemma4.embedding_length", 1536);
  gguf_set_val_u32(gguf, "gemma4.feed_forward_length", 6144);
  gguf_set_val_u32(gguf, "gemma4.attention.head_count", 8);
  const uint32_t head_count_kv[] = {2, 1, 2, 1};
  gguf_set_arr_data(gguf, "gemma4.attention.head_count_kv", GGUF_TYPE_UINT32,
                    head_count_kv, 4);
  gguf_set_val_u32(gguf, "gemma4.attention.key_length", 512);
  gguf_set_val_u32(gguf, "gemma4.attention.key_length_swa", 256);
  gguf_set_val_u32(gguf, "gemma4.attention.sliding_window", 512);
  gguf_set_val_u32(gguf, "gemma4.attention.shared_kv_layers", 2);
  gguf_set_val_u32(gguf, "gemma4.embedding_length_per_layer_input", 256);
  gguf_set_val_f32(gguf, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
  gguf_set_val_f32(gguf, "gemma4.final_logit_softcapping", 30.0f);
  gguf_set_val_f32(gguf, "gemma4.rope.freq_base", 1000000.0f);
  gguf_set_val_f32(gguf, "gemma4.rope.freq_base_swa", 10000.0f);
  gguf_set_val_u32(gguf, "gemma4.rope.dimension_count", 512);
  const bool swa_pattern[] = {true, false, true, false};
  gguf_set_arr_data(gguf, "gemma4.attention.sliding_window_pattern",
                    GGUF_TYPE_BOOL, swa_pattern, 4);

  const char* tokens[] = {"<pad>",          "<eos>",   "<bos>",  "<unk>",
                          "\xe2\x96\x81",   "h",       "i",      "hi",
                          "\xe2\x96\x81hi", "<|turn>", "<turn|>"};
  const int32_t token_types[] = {3, 3, 3, 2, 1, 1, 1, 1, 1, 3, 3};
  const char* merges[] = {"h i", "\xe2\x96\x81 hi"};
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "gemma4");
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 11);
  gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                    token_types, 11);
  gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges, 2);
  gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 2);
  gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 1);

  AddFakeTensor(gguf, ggml, "token_embd.weight", {1536, 262144});
  AddFakeTensor(gguf, ggml, "per_layer_token_embd.weight", {1024, 262144});
  AddFakeTensor(gguf, ggml, "blk.0.attn_q.weight", {1536, 2048});
  AddFakeTensor(gguf, ggml, "blk.0.attn_k.weight", {1536, 512});
  AddFakeTensor(gguf, ggml, "blk.0.attn_v.weight", {1536, 512});
  AddFakeTensor(gguf, ggml, "blk.0.ffn_gate.weight", {1536, 6144});
  // Layer 1: full attention with `attention_k_eq_v = true` (no `attn_v`).
  AddFakeTensor(gguf, ggml, "blk.1.attn_q.weight", {1536, 4096});
  AddFakeTensor(gguf, ggml, "blk.1.attn_k.weight", {1536, 512});
  AddFakeTensor(gguf, ggml, "blk.1.ffn_gate.weight", {1536, 6144});
  // Layers 2 and 3: KV-shared (`no attn_k`) with double-wide MLP (`12288`).
  AddFakeTensor(gguf, ggml, "blk.2.attn_q.weight", {1536, 2048});
  AddFakeTensor(gguf, ggml, "blk.2.ffn_gate.weight", {1536, 12288});
  AddFakeTensor(gguf, ggml, "blk.3.attn_q.weight", {1536, 4096});
  AddFakeTensor(gguf, ggml, "blk.3.ffn_gate.weight", {1536, 12288});

  const std::string path =
      absl::StrCat(::testing::TempDir(), "/gemma4_meta.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  EXPECT_THAT(ReadModelType(path), IsOkAndHolds("gemma4"));
  ASSERT_OK_AND_ASSIGN(const std::string cfg_raw,
                       SynthesizeHfConfigJsonFromGguf(path));
  const nlohmann::json cfg = nlohmann::json::parse(cfg_raw);
  EXPECT_EQ(cfg.at("model_type"), "gemma4");
  EXPECT_EQ(cfg.at("num_hidden_layers"), 4);
  EXPECT_EQ(cfg.at("hidden_size"), 1536);
  EXPECT_EQ(cfg.at("intermediate_size"), 6144);
  EXPECT_EQ(cfg.at("head_dim"), 256);
  EXPECT_EQ(cfg.at("global_head_dim"), 512);
  EXPECT_EQ(cfg.at("num_attention_heads"), 8);
  EXPECT_EQ(cfg.at("num_key_value_heads"), 2);
  EXPECT_EQ(cfg.at("num_global_key_value_heads"), 1);
  EXPECT_EQ(cfg.at("attention_k_eq_v"), true);
  EXPECT_EQ(cfg.at("num_kv_shared_layers"), 2);
  EXPECT_EQ(cfg.at("use_double_wide_mlp"), true);
  EXPECT_EQ(cfg.at("hidden_size_per_layer_input"), 256);
  EXPECT_EQ(cfg.at("vocab_size_per_layer_input"), 262144);
  EXPECT_EQ(cfg.at("enable_moe_block"), false);
  EXPECT_THAT(cfg.at("eos_token_id").get<std::vector<int>>(),
              ElementsAre(1, 10));
  EXPECT_DOUBLE_EQ(cfg.at("rope_parameters")
                       .at("full_attention")
                       .at("partial_rotary_factor")
                       .get<double>(),
                   0.25);

  ASSERT_OK_AND_ASSIGN(const std::string tok_raw,
                       SynthesizeHfTokenizerJsonFromGguf(path));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  std::unique_ptr<tokenizers::Tokenizer> tok =
      tokenizers::Tokenizer::FromBlobJSON(tok_raw);
  ASSERT_NE(tok, nullptr);
  EXPECT_THAT(tok->Encode("<|turn> hi<turn|>"), ElementsAre(9, 8, 10));
  EXPECT_EQ(tok->Decode({9, 8, 10}), "<|turn> hi<turn|>");
#else
  EXPECT_FALSE(tok_raw.empty());
#endif

  ASSERT_OK_AND_ASSIGN(const GgufChatMetadata chat_meta,
                       ReadGgufChatMetadata(path));
  EXPECT_EQ(chat_meta.model_type, "gemma4");
  EXPECT_EQ(chat_meta.bos_token_id, 2);
  EXPECT_THAT(chat_meta.eos_token_ids, ElementsAre(1, 10));
}

struct SyntheticGemma4Vocab {
  std::vector<std::string> tokens;
  std::vector<int32_t> types;
  std::vector<std::string> merges;
};

SyntheticGemma4Vocab MakeValidSyntheticGemma4Vocab() {
  SyntheticGemma4Vocab v;
  auto add = [&](std::string tok, int32_t ttype) {
    v.tokens.push_back(std::move(tok));
    v.types.push_back(ttype);
  };
  add("<pad>", 3);
  add("<eos>", 3);
  add("<bos>", 3);
  add("<unk>", 2);
  add("<|turn>", 3);
  add("<turn|>", 3);
  add("<|think|>", 4);
  for (int b = 0; b < 256; ++b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    add(buf, 6);
  }
  // Single-character normal pieces.
  for (const char* ch : {"\xe2\x96\x81", "\n", "\t", "h", "i", "t", "e", "a",
                         "b", "!", "\xc3\xa9", "<", ">", "u", "0"}) {
    add(ch, 1);
  }
  // Homogeneous repeat runs `\xe2\x96\x81`^2..4 and `\n`^2..3 with interleaved
  // non-contiguous ranks matching Gemma 4's layout (strictly decreasing
  // `first_rank` in repeat length, preceding all non-repeat merges).
  const std::string sp = "\xe2\x96\x81";
  add(sp + sp, 1);
  add(sp + sp + sp, 1);
  add(sp + sp + sp + sp, 1);
  add("\n\n", 1);
  add("\n\n\n", 1);
  // Regular multi-char merged normal pieces.
  add("hi", 1);
  add(sp + "hi", 1);
  add("the", 1);
  add("th", 1);
  add("he", 1);
  add(sp + "the", 1);
  add(sp + "th", 1);
  add(sp + "t", 1);
  add("a\xc3\xa9", 1);
  // Unmergeable multi-char normal token with zero valid 2-piece splits.
  add("<u0>", 1);
  // Unused token (type 5) with no valid normal split.
  add("", 5);

  // Repeat merges: longer repeats have earlier `first_rank`, interleaved.
  v.merges.push_back(sp + sp + " " + sp + sp);  // sp^4 (first=0)
  v.merges.push_back(sp + " " + sp + sp + sp);  // sp^4
  v.merges.push_back(sp + sp + " " + sp);       // sp^3 (first=2)
  v.merges.push_back(sp + sp + sp + " " + sp);  // sp^4 (last=3)
  v.merges.push_back(sp + " " + sp + sp);       // sp^3 (last=4)
  v.merges.push_back(sp + " " + sp);            // sp^2 (first=5)
  v.merges.push_back("\n\n \n");                // \n^3 (first=6)
  v.merges.push_back("\n \n\n");                // \n^3 (last=7)
  v.merges.push_back("\n \n");                  // \n^2 (first=8)
  // Non-repeat merges (contiguous rank intervals after repeat max_last=8).
  v.merges.push_back("h i");
  v.merges.push_back(sp + " hi");
  v.merges.push_back("t h");
  v.merges.push_back("h e");
  v.merges.push_back("th e");
  v.merges.push_back("t he");
  v.merges.push_back(sp + " t");
  v.merges.push_back(sp + " th");
  v.merges.push_back(sp + "t h");
  v.merges.push_back(sp + " the");
  v.merges.push_back(sp + "th e");
  v.merges.push_back(sp + "t he");
  v.merges.push_back("a \xc3\xa9");
  return v;
}

std::string WriteSyntheticGemma4Gguf(absl::string_view filename,
                                     const SyntheticGemma4Vocab& vocab,
                                     absl::string_view tok_model = "gemma4",
                                     bool add_space_prefix = false,
                                     absl::string_view embedded_hf_json = "") {
  gguf_context* gguf = gguf_init_empty();
  const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };
  gguf_set_val_str(gguf, "general.architecture", "gemma4");
  if (!tok_model.empty()) {
    const std::string m(tok_model);
    gguf_set_val_str(gguf, "tokenizer.ggml.model", m.c_str());
  }
  gguf_set_val_bool(gguf, "tokenizer.ggml.add_space_prefix", add_space_prefix);
  if (!embedded_hf_json.empty()) {
    const std::string j(embedded_hf_json);
    gguf_set_val_str(gguf, "tokenizer.huggingface.json", j.c_str());
  }
  if (!vocab.tokens.empty()) {
    std::vector<const char*> tok_ptrs;
    tok_ptrs.reserve(vocab.tokens.size());
    for (const std::string& s : vocab.tokens) tok_ptrs.push_back(s.c_str());
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tok_ptrs.data(),
                     tok_ptrs.size());
  }
  if (!vocab.types.empty()) {
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                      vocab.types.data(), vocab.types.size());
  }
  if (!vocab.merges.empty()) {
    std::vector<const char*> merge_ptrs;
    merge_ptrs.reserve(vocab.merges.size());
    for (const std::string& s : vocab.merges) merge_ptrs.push_back(s.c_str());
    gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merge_ptrs.data(),
                     merge_ptrs.size());
  }
  gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 2);
  gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 1);
  gguf_set_val_u32(gguf, "tokenizer.ggml.padding_token_id", 0);
  const std::string path = absl::StrCat(::testing::TempDir(), "/", filename);
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);
  return path;
}

TEST(GgufMetadataTest,
     SynthesizesSentencePieceModelFromGemma4GgufWithExactHfParity) {
  const SyntheticGemma4Vocab vocab = MakeValidSyntheticGemma4Vocab();
  const std::string path =
      WriteSyntheticGemma4Gguf("gemma4_spm_parity.gguf", vocab);

  ASSERT_OK_AND_ASSIGN(const std::string spm_proto,
                       SynthesizeSentencePieceModelFromGguf(path));
  ASSERT_OK_AND_ASSIGN(const std::string hf_json,
                       SynthesizeHfTokenizerJsonFromGguf(path));

  sentencepiece::SentencePieceProcessor spm;
  ASSERT_TRUE(spm.LoadFromSerializedProto(spm_proto).ok());
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  std::unique_ptr<tokenizers::Tokenizer> hf =
      tokenizers::Tokenizer::FromBlobJSON(hf_json);
  ASSERT_NE(hf, nullptr);
  ASSERT_EQ(spm.GetPieceSize(), static_cast<int>(hf->GetVocabSize()));
#else
  EXPECT_FALSE(hf_json.empty());
#endif

  const std::vector<std::string> samples = {
      "",
      " ",
      "  ",
      "   ",
      "    ",
      "     ",
      "      the",
      "       hi",
      "hi the a\xc3\xa9!",
      "<bos><|turn> hi the<turn|>\n<|think|>\n\n\n\n<eos>",
      "hello \xf0\x9f\x9a\x80 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e!",
      "\x01\x02\x07\x1b\x7f",
      "literal \xe2\x96\x81 and <0x41> and <u0>",
  };
  for (const std::string& text : samples) {
    std::vector<int> spm_ids;
    ASSERT_TRUE(spm.Encode(text, &spm_ids).ok());
    std::string spm_dec;
    ASSERT_TRUE(spm.Decode(spm_ids, &spm_dec).ok());
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
    const std::vector<int32_t> hf_raw = hf->Encode(text);
    const std::vector<int> hf_ids(hf_raw.begin(), hf_raw.end());
    EXPECT_EQ(spm_ids, hf_ids) << "Encode mismatch for: " << text;

    if (hf_raw.empty()) {
      EXPECT_TRUE(spm_dec.empty()) << "Decode mismatch for: " << text;
    } else {
      EXPECT_EQ(spm_dec, hf->Decode(hf_raw)) << "Decode mismatch for: " << text;
    }
#endif
  }

  for (int id = 0; id < spm.GetPieceSize(); ++id) {
    std::string spm_dec;
    ASSERT_TRUE(spm.Decode(std::vector<int>{id}, &spm_dec).ok());
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
    const std::string hf_dec = hf->Decode({id});
    EXPECT_EQ(spm_dec, hf_dec) << "Single-token decode mismatch for id " << id;
#endif
  }
}

TEST(GgufMetadataTest,
     SynthesizeSentencePieceModelRejectsUnsupportedAndNonExactGgufs) {
  const SyntheticGemma4Vocab base = MakeValidSyntheticGemma4Vocab();

  // 1. Non-gemma4 tokenizer model (`gpt2`).
  EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                  "spm_reject_gpt2.gguf", base, /*tok_model=*/"gpt2")),
              StatusIs(absl::StatusCode::kUnimplemented));

  // 2. Embedded `tokenizer.huggingface.json`.
  EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                  "spm_reject_hf_json.gguf", base, "gemma4", false, "{}")),
              StatusIs(absl::StatusCode::kUnimplemented));

  // 3. `add_space_prefix = true`.
  EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                  "spm_reject_space_prefix.gguf", base, "gemma4", true)),
              StatusIs(absl::StatusCode::kUnimplemented));

  // 4. Missing `tokenizer.ggml.tokens`.
  EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                  "spm_reject_no_tokens.gguf", SyntheticGemma4Vocab{})),
              StatusIs(absl::StatusCode::kNotFound));

  // 5. Missing/partial byte-fallback table.
  {
    SyntheticGemma4Vocab no_bytes;
    no_bytes.tokens = {"<pad>", "<unk>", "h", "i", "hi"};
    no_bytes.types = {3, 2, 1, 1, 1};
    no_bytes.merges = {"h i"};
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_no_bytes.gguf", no_bytes)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 6. Missing `<unk>`.
  {
    SyntheticGemma4Vocab no_unk = base;
    no_unk.tokens[3] = "<not_unk>";
    no_unk.types[3] = 3;
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(
                    WriteSyntheticGemma4Gguf("spm_reject_no_unk.gguf", no_unk)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 7. Added token containing ASCII space or U+2581.
  {
    SyntheticGemma4Vocab bad_added = base;
    bad_added.tokens.push_back("<bad space>");
    bad_added.types.push_back(3);
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_added_space.gguf", bad_added)),
                StatusIs(absl::StatusCode::kUnimplemented));

    SyntheticGemma4Vocab bad_sp = base;
    bad_sp.tokens.push_back("\xe2\x96\x81special");
    bad_sp.types.push_back(3);
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_added_u2581.gguf", bad_sp)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 8. Unmergeable multi-char normal token with a reachable split (`h` + `a`)
  //    is demoted to `UNUSED` when safe, and rejected when a reachable NORMAL
  //    parent token has an unblocked split involving it.
  {
    SyntheticGemma4Vocab reachable_unmergeable = base;
    reachable_unmergeable.tokens.push_back("ha");
    reachable_unmergeable.types.push_back(1);
    ASSERT_OK_AND_ASSIGN(
        const std::string proto_bytes,
        SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
            "spm_accept_demoted_unmergeable.gguf", reachable_unmergeable)));
    ::sentencepiece::SentencePieceProcessor sp;
    ASSERT_TRUE(sp.LoadFromSerializedProto(proto_bytes).ok());
    const int ha_id = static_cast<int>(reachable_unmergeable.tokens.size()) - 1;
    EXPECT_TRUE(sp.IsUnused(ha_id));
    std::vector<int> sp_ids;
    ASSERT_TRUE(sp.Encode("ha", &sp_ids).ok());
    ASSERT_EQ(sp_ids.size(), 2u);
    EXPECT_EQ(sp_ids[0], sp.PieceToId("h"));
    EXPECT_EQ(sp_ids[1], sp.PieceToId("a"));

    // Adding a reachable NORMAL token `"thia"` (`"th"+"ia"`) alongside an
    // unmergeable `"hia"` (`"hi"+"a"` and `"h"+"ia"`) has an unblocked split
    // `("t", "hia")` because `("t", "hi")` is not an active merge; must fail
    // closed.
    SyntheticGemma4Vocab unsafe_parent = base;
    unsafe_parent.tokens.push_back("ia");
    unsafe_parent.types.push_back(1);
    unsafe_parent.tokens.push_back("hia");
    unsafe_parent.types.push_back(1);
    unsafe_parent.tokens.push_back("thia");
    unsafe_parent.types.push_back(1);
    unsafe_parent.merges.push_back("i a");
    unsafe_parent.merges.push_back("th ia");
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_unsafe_unused_parent.gguf", unsafe_parent)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 9. Mergeable token missing one of its valid splits (`"t he"` removed).
  {
    SyntheticGemma4Vocab missing_split = base;
    missing_split.merges.erase(std::remove(missing_split.merges.begin(),
                                           missing_split.merges.end(), "t he"),
                               missing_split.merges.end());
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_missing_split.gguf", missing_split)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 10. Non-contiguous rank interval for a non-repeat token (`"th e"` moved).
  {
    SyntheticGemma4Vocab non_contig = base;
    auto it =
        std::find(non_contig.merges.begin(), non_contig.merges.end(), "t he");
    ASSERT_NE(it, non_contig.merges.end());
    std::string moved = *it;
    non_contig.merges.erase(it);
    non_contig.merges.push_back(std::move(moved));
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_non_contig.gguf", non_contig)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 11. Duplicate merge rule.
  {
    SyntheticGemma4Vocab dup_merge = base;
    dup_merge.merges.push_back("h i");
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_dup_merge.gguf", dup_merge)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 12. Non-repeat merge overlapping homogeneous repeat rank range.
  {
    SyntheticGemma4Vocab overlap = base;
    // Move `sp + " hi"` before `sp + " " + sp` (rank 5) so it overlaps `sp^k`.
    const std::string sp_hi = "\xe2\x96\x81 hi";
    auto it = std::find(overlap.merges.begin(), overlap.merges.end(), sp_hi);
    ASSERT_NE(it, overlap.merges.end());
    overlap.merges.erase(it);
    overlap.merges.insert(overlap.merges.begin() + 4, sp_hi);
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_repeat_overlap.gguf", overlap)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 13. `UNUSED` token with a reachable `(NORMAL, NORMAL)` split (`a` + `b`).
  {
    SyntheticGemma4Vocab unused_split = base;
    unused_split.tokens.push_back("ab");
    unused_split.types.push_back(5);
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_unused_split.gguf", unused_split)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 14. Non-contiguous homogeneous repeat where `last_rank(c^4) >=
  // first_rank(c^2)`.
  {
    SyntheticGemma4Vocab late_repeat = base;
    const std::string sp3_sp =
        "\xe2\x96\x81\xe2\x96\x81\xe2\x96\x81 \xe2\x96\x81";
    const std::string sp_sp = "\xe2\x96\x81 \xe2\x96\x81";
    auto it =
        std::find(late_repeat.merges.begin(), late_repeat.merges.end(), sp3_sp);
    ASSERT_NE(it, late_repeat.merges.end());
    late_repeat.merges.erase(it);
    auto base_it =
        std::find(late_repeat.merges.begin(), late_repeat.merges.end(), sp_sp);
    ASSERT_NE(base_it, late_repeat.merges.end());
    late_repeat.merges.insert(base_it + 1, sp3_sp);
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_repeat_late_last.gguf", late_repeat)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 15. Non-contiguous homogeneous repeat with a gap in repeat lengths
  // (`{c^2, c^3, c^5}`, missing `c^4`).
  {
    SyntheticGemma4Vocab gap_repeat = base;
    const std::string sp = "\xe2\x96\x81";
    const std::string sp2 = sp + sp;
    const std::string sp3 = sp2 + sp;
    const std::string sp4 = sp3 + sp;
    const std::string sp5 = sp4 + sp;
    // Remove `sp4` and its merges, then add `sp5` with non-contiguous merges
    // `sp2+sp3` (rank 0) and `sp3+sp2` (rank 3) around `sp3` (ranks 1, 2).
    for (size_t i = 0; i < gap_repeat.tokens.size(); ++i) {
      if (gap_repeat.tokens[i] == sp4) {
        gap_repeat.tokens[i] = sp5;
      }
    }
    std::vector<std::string> filtered;
    for (const std::string& m : gap_repeat.merges) {
      if (m != sp2 + " " + sp2 && m != sp + " " + sp3 && m != sp3 + " " + sp &&
          m != sp + " " + sp2 && m != sp2 + " " + sp && m != sp + " " + sp) {
        filtered.push_back(m);
      }
    }
    std::vector<std::string> merges = {
        sp2 + " " + sp3, sp2 + " " + sp, sp + " " + sp2,
        sp3 + " " + sp2, sp + " " + sp,
    };
    merges.insert(merges.end(), filtered.begin(), filtered.end());
    gap_repeat.merges = std::move(merges);
    EXPECT_THAT(SynthesizeSentencePieceModelFromGguf(WriteSyntheticGemma4Gguf(
                    "spm_reject_repeat_gap.gguf", gap_repeat)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

// `gguf_get_arr_data` aborts on string arrays, so integer-valued keys stored
// as string arrays must be ignored rather than read.
TEST(GgufMetadataTest, SynthesizeSentencePieceModelIgnoresStringArrayIntKeys) {
  const SyntheticGemma4Vocab vocab = MakeValidSyntheticGemma4Vocab();
  gguf_context* gguf = gguf_init_empty();
  const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };
  gguf_set_val_str(gguf, "general.architecture", "gemma4");
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "gemma4");
  std::vector<const char*> tok_ptrs;
  for (const std::string& s : vocab.tokens) tok_ptrs.push_back(s.c_str());
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tok_ptrs.data(),
                   tok_ptrs.size());
  std::vector<const char*> merge_ptrs;
  for (const std::string& s : vocab.merges) merge_ptrs.push_back(s.c_str());
  gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merge_ptrs.data(),
                   merge_ptrs.size());
  std::vector<const char*> type_strs(tok_ptrs.size(), "1");
  gguf_set_arr_str(gguf, "tokenizer.ggml.token_type", type_strs.data(),
                   type_strs.size());
  const char* add_space_prefix[] = {"1"};
  gguf_set_arr_str(gguf, "tokenizer.ggml.add_space_prefix", add_space_prefix,
                   1);
  const char* token_id[] = {"2"};
  gguf_set_arr_str(gguf, "tokenizer.ggml.unknown_token_id", token_id, 1);
  gguf_set_arr_str(gguf, "tokenizer.ggml.bos_token_id", token_id, 1);
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/spm_string_array_ints.gguf");
  gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

  // Returns (with any status) instead of aborting the process.
  SynthesizeSentencePieceModelFromGguf(path).status().IgnoreError();
}

TEST(GgufMetadataTest, SupportsRegisteredCustomArchAndTwoShardHeader) {
  auto make_handler = [](std::vector<std::string> aliases) {
    return GgufArchHandler{
        .hf_model_type = "custom_test_arch",
        .arch_aliases = std::move(aliases),
        .allow_missing_feed_forward_length_for_moe = true,
        .default_attn_output_gate = true,
        .require_explicit_head_dim = true,
        .use_nfc_tokenizer_normalizer = true,
        .synthesize_config_json =
            [](const GgufMetadataReader& reader,
               const GgufCommonConfig& common) -> absl::StatusOr<std::string> {
          nlohmann::json cfg = nlohmann::json::parse(common.base_config_json);
          cfg["head_dim"] = common.head_dim;
          cfg["attn_output_gate"] = common.attn_output_gate;
          cfg["custom_param"] =
              static_cast<int>(reader.GetArchInt("custom_param").value_or(0));
          if (const auto arr = reader.GetArchIntArray("custom_arr");
              arr.has_value()) {
            cfg["custom_arr"] = *arr;
          }
          if (const auto flags = reader.GetArchBoolArray("custom_flags");
              flags.has_value()) {
            cfg["custom_flags"] = *flags;
          }
          // Empty arrays of the wrong element type are rejected; an empty
          // integer array is a valid empty result.
          cfg["empty_f32_as_int"] =
              reader.GetArchIntArray("empty_f32").has_value();
          cfg["empty_str_as_bool"] =
              reader.GetArchBoolArray("empty_str").has_value();
          if (const auto empty = reader.GetArchIntArray("empty_i32");
              empty.has_value()) {
            cfg["empty_i32_size"] = empty->size();
          }
          if (const int64_t* ne =
                  reader.FindTensorNe("per_layer_token_embd.weight");
              ne != nullptr) {
            cfg["shard2_dim0"] = ne[0];
          }
          return cfg.dump();
        },
    };
  };
  // Register with a stale alias first, then re-register with final aliases to
  // verify stale aliases are cleaned up on re-registration.
  GgufArchRegistry::Instance().Register(make_handler({"stale_alias"}));
  GgufArchRegistry::Instance().Register(
      make_handler({"customtest", "custom_test_text"}));
  const absl::Cleanup unregister = [] {
    GgufArchRegistry::Instance().Unregister("custom_test_arch");
  };

  gguf_context* gguf1 = gguf_init_empty();
  gguf_context* gguf2 = gguf_init_empty();
  ggml_init_params params = {
      .mem_size = 64 * 1024, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ggml1 = ggml_init(params);
  ggml_context* ggml2 = ggml_init(params);
  const absl::Cleanup cleanup = [gguf1, gguf2, ggml1, ggml2] {
    ggml_free(ggml1);
    ggml_free(ggml2);
    gguf_free(gguf1);
    gguf_free(gguf2);
  };

  gguf_set_val_str(gguf1, "general.architecture", "customtest");
  gguf_set_val_u32(gguf1, "split.no", 0);
  gguf_set_val_u32(gguf1, "split.count", 2);
  gguf_set_val_u32(gguf1, "customtest.block_count", 4);
  gguf_set_val_u32(gguf1, "customtest.embedding_length", 128);
  gguf_set_val_u32(gguf1, "customtest.vocab_size", 256);
  gguf_set_val_u32(gguf1, "customtest.attention.head_count", 4);
  gguf_set_val_u32(gguf1, "customtest.attention.head_count_kv", 2);
  gguf_set_val_u32(gguf1, "customtest.attention.key_length", 32);
  gguf_set_val_u32(gguf1, "customtest.expert_count", 8);
  gguf_set_val_u32(gguf1, "customtest.custom_param", 42);
  const uint32_t custom_arr[] = {7, 9};
  gguf_set_arr_data(gguf1, "customtest.custom_arr", GGUF_TYPE_UINT32,
                    custom_arr, 2);
  const uint8_t custom_flags[] = {1, 0};
  gguf_set_arr_data(gguf1, "customtest.custom_flags", GGUF_TYPE_BOOL,
                    custom_flags, 2);
  gguf_set_arr_data(gguf1, "customtest.empty_f32", GGUF_TYPE_FLOAT32,
                    custom_arr, 0);
  gguf_set_arr_str(gguf1, "customtest.empty_str", /*data=*/nullptr, 0);
  gguf_set_arr_data(gguf1, "customtest.empty_i32", GGUF_TYPE_INT32, custom_arr,
                    0);
  gguf_set_val_str(gguf1, "tokenizer.ggml.model", "gpt2");
  gguf_set_val_str(gguf1, "tokenizer.ggml.pre", "customtest");
  const char* toks[] = {"<eos>", "a"};
  gguf_set_arr_str(gguf1, "tokenizer.ggml.tokens", toks, 2);
  AddFakeTensor(gguf1, ggml1, "token_embd.weight", {128, 256});

  // Put `output.weight` and `per_layer_token_embd.weight` in shard 2 to verify
  // cross-shard tensor lookup and untied embedding detection.
  gguf_set_val_u32(gguf2, "split.no", 1);
  gguf_set_val_u32(gguf2, "split.count", 2);
  AddFakeTensor(gguf2, ggml2, "output.weight", {128, 256});
  AddFakeTensor(gguf2, ggml2, "per_layer_token_embd.weight", {64, 256});

  const std::string shard1 = absl::StrCat(
      ::testing::TempDir(), "/customtest_meta-00001-of-00002.gguf");
  const std::string shard2 = absl::StrCat(
      ::testing::TempDir(), "/customtest_meta-00002-of-00002.gguf");
  gguf_write_to_file(gguf1, shard1.c_str(), /*only_meta=*/true);
  gguf_write_to_file(gguf2, shard2.c_str(), /*only_meta=*/true);

  EXPECT_THAT(ReadModelType(shard1), IsOkAndHolds("custom_test_arch"));
  EXPECT_THAT(ReadModelType(shard2), IsOkAndHolds("custom_test_arch"));

  ASSERT_OK_AND_ASSIGN(const std::string json1,
                       SynthesizeHfConfigJsonFromGguf(shard1));
  ASSERT_OK_AND_ASSIGN(const std::string json2,
                       SynthesizeHfConfigJsonFromGguf(shard2));
  EXPECT_EQ(json1, json2);

  const nlohmann::json cfg = nlohmann::json::parse(json1);
  EXPECT_EQ(cfg.at("model_type"), "custom_test_arch");
  EXPECT_EQ(cfg.at("num_hidden_layers"), 4);
  EXPECT_EQ(cfg.at("hidden_size"), 128);
  EXPECT_EQ(cfg.at("head_dim"), 32);
  EXPECT_EQ(cfg.at("attn_output_gate"), true);
  EXPECT_EQ(cfg.at("tie_word_embeddings"), false);
  EXPECT_EQ(cfg.at("custom_param"), 42);
  EXPECT_EQ(cfg.at("custom_arr"), nlohmann::json::array({7, 9}));
  EXPECT_EQ(cfg.at("custom_flags"), nlohmann::json::array({true, false}));
  EXPECT_EQ(cfg.at("shard2_dim0"), 64);
  EXPECT_EQ(cfg.at("empty_f32_as_int"), false);
  EXPECT_EQ(cfg.at("empty_str_as_bool"), false);
  EXPECT_EQ(cfg.at("empty_i32_size"), 0);

  // `use_nfc_tokenizer_normalizer = true` enables NFC for `pre == customtest`.
  ASSERT_OK_AND_ASSIGN(const std::string tok_json,
                       SynthesizeHfTokenizerJsonFromGguf(shard1));
  const nlohmann::json tok = nlohmann::json::parse(tok_json);
  EXPECT_EQ(tok.at("normalizer").at("type"), "NFC");

  // Stale alias from the replaced registration must no longer resolve.
  {
    gguf_context* stale = gguf_init_empty();
    const absl::Cleanup stale_cleanup = [stale] { gguf_free(stale); };
    gguf_set_val_str(stale, "general.architecture", "stale_alias");
    const std::string stale_path =
        absl::StrCat(::testing::TempDir(), "/customtest_stale.gguf");
    gguf_write_to_file(stale, stale_path.c_str(), /*only_meta=*/true);
    EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(stale_path),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Chat metadata only reads the primary shard, but a shard required by
  // `split.count = 2` that is missing fails config synthesis loudly instead of
  // producing partial metadata.
  std::remove(shard2.c_str());
  ASSERT_OK_AND_ASSIGN(const GgufChatMetadata chat,
                       ReadGgufChatMetadata(shard1));
  EXPECT_EQ(chat.model_type, "custom_test_arch");
  EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(shard1),
              StatusIs(absl::StatusCode::kNotFound));
  // A missing non-primary shard path is NotFound, not the primary's metadata.
  EXPECT_THAT(ReadGgufChatMetadata(shard2),
              StatusIs(absl::StatusCode::kNotFound));
  gguf_write_to_file(gguf2, shard2.c_str(), /*only_meta=*/true);

  GgufArchRegistry::Instance().Unregister("custom_test_arch");
  EXPECT_THAT(SynthesizeHfConfigJsonFromGguf(shard1),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(GgufMetadataTest, SynthesizesO200kBasePreTokenizerForInkling2AndLlama4) {
  for (absl::string_view pre : {"inkling2", "llama4", "gpt-4o", "o200k_base"}) {
    SCOPED_TRACE(pre);
    gguf_context* gguf = gguf_init_empty();
    const absl::Cleanup cleanup = [gguf] { gguf_free(gguf); };

    gguf_set_val_str(gguf, "general.architecture", "muse-glimmer");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    const std::string pre_str(pre);
    gguf_set_val_str(gguf, "tokenizer.ggml.pre", pre_str.c_str());
    const char* tokens[] = {"2",    "0",     "6",         "20",    "202", "H",
                            "e",    "l",     "o",         "W",     "r",   "d",
                            "He",   "Hel",   "Hell",      "Hello", "Wo",  "Wor",
                            "Worl", "World", "HelloWorld"};
    const int32_t token_types[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                   1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const char* merges[] = {"2 0",   "20 2",   "H e",        "He l",
                            "Hel l", "Hell o", "W o",        "Wo r",
                            "Wor l", "Worl d", "Hello World"};
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 21);
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                      token_types, 21);
    gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges, 11);

    const std::string path =
        absl::StrCat(::testing::TempDir(), "/o200k_", pre, ".gguf");
    gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true);

    ASSERT_OK_AND_ASSIGN(const std::string tok_json,
                         SynthesizeHfTokenizerJsonFromGguf(path));
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
    std::unique_ptr<tokenizers::Tokenizer> tok =
        tokenizers::Tokenizer::FromBlobJSON(tok_json);
    ASSERT_NE(tok, nullptr);
    // o200k_base groups up to 3 digits (`"2026"` -> `"202"`, `"6"`) and splits
    // CamelCase (`"HelloWorld"` -> `"Hello"`, `"World"`), unlike Qwen/Llama-3.
    EXPECT_THAT(tok->Encode("2026"), ElementsAre(4, 2));
    EXPECT_THAT(tok->Encode("HelloWorld"), ElementsAre(15, 19));
#else
    EXPECT_FALSE(tok_json.empty());
    EXPECT_NE(tok_json.find(R"(\\p{N}{1,3})"), std::string::npos);
#endif
  }
}

}  // namespace
}  // namespace litert::tensor::models::common
