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

#include <string>

#include "absl/flags/flag.h"  // from @com_google_absl

ABSL_FLAG(std::string, model_dir, "",
          "Directory of the bf16 Qwen3.5-0.8B checkpoint (config.json, "
          "tokenizer.json, safetensors). When empty, the fp32 text tests look "
          "for the staged runfiles copy and skip if there is none.");
ABSL_FLAG(std::string, w8a8_model_dir, "",
          "Directory of the compressed-tensors INT8 checkpoint "
          "(casperhansen/Qwen3.5-0.8B-INT-W8A8). When empty, the W8A8 text "
          "tests look for the staged runfiles copy and skip if there is none.");
ABSL_FLAG(std::string, gguf_q4_0_path, "",
          "Path to the GGUF Q4_0 checkpoint (Qwen3.5-0.8B-Q4_0.gguf). When "
          "empty, the GgufQ4_0 text tests look for the staged runfiles copy "
          "and skip if there is none.");
ABSL_FLAG(std::string, gguf_q4_k_m_path, "",
          "Path to the GGUF Q4_K_M checkpoint (Qwen3.5-0.8B-Q4_K_M.gguf). When "
          "empty, the GgufQ4_K_M text tests look for the staged runfiles copy "
          "and skip if there is none.");
