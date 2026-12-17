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

// Text-in / text-out tests of the Qwen3.5 runtime on ML Drift (OpenCL GPU),
// for the bf16 checkpoint (fp32 compute) and the compressed-tensors INT8 one.
// Needs a GPU; the checkpoints come from the staged runfiles (see BUILD) or
// --test_arg=--model_dir=... --test_arg=--w8a8_model_dir=...

#include <memory>
#include <string>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/qwen3_5/qwen3_5_text_test_suite.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"

namespace litert::tensor::models::qwen3_5 {
namespace text_test_internal {
namespace {

using MlDriftRuntimeBackend = common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>;

struct MlDriftFp32 {
  static constexpr char kName[] = "Fp32";
  static std::unique_ptr<RuntimeBackend> MakeBackend() {
    return std::make_unique<MlDriftRuntimeBackend>();
  }
  static std::string ModelDir() {
    return ResolveModelDir(absl::GetFlag(FLAGS_model_dir), kStagedFp32Dir);
  }
  static std::string GgufPath() { return ""; }
  static constexpr bool kRequiresGguf = false;
  static constexpr absl::string_view kGoldens = kFp32Goldens;
  static constexpr weights::WeightQuantization kWeightQuantization =
      weights::WeightQuantization::kNone;
  static constexpr bool kQuantizeTiedHead = false;
  static constexpr Tolerances kTolerances = kFp32Tolerances;
};

struct MlDriftW8A8 {
  static constexpr char kName[] = "W8A8";
  static std::unique_ptr<RuntimeBackend> MakeBackend() {
    return std::make_unique<MlDriftRuntimeBackend>();
  }
  static std::string ModelDir() {
    return ResolveModelDir(absl::GetFlag(FLAGS_w8a8_model_dir), kStagedW8A8Dir);
  }
  static std::string GgufPath() { return ""; }
  static constexpr bool kRequiresGguf = false;
  static constexpr absl::string_view kGoldens = kW8A8Int8HeadGoldens;
  static constexpr weights::WeightQuantization kWeightQuantization =
      weights::WeightQuantization::kNone;
  static constexpr bool kQuantizeTiedHead = true;
  static constexpr Tolerances kTolerances = kW8A8MlDriftTolerances;
};

struct MlDriftInt8Channel {
  static constexpr char kName[] = "Int8Channel";
  static std::unique_ptr<RuntimeBackend> MakeBackend() {
    return std::make_unique<MlDriftRuntimeBackend>();
  }
  static std::string ModelDir() {
    return ResolveModelDir(absl::GetFlag(FLAGS_model_dir), kStagedFp32Dir);
  }
  static std::string GgufPath() { return ""; }
  static constexpr bool kRequiresGguf = false;
  static constexpr absl::string_view kGoldens = kInt8ChannelGoldens;
  static constexpr weights::WeightQuantization kWeightQuantization =
      weights::WeightQuantization::kInt8Channel;
  static constexpr bool kQuantizeTiedHead = true;
  static constexpr Tolerances kTolerances = kInt8ChannelMlDriftTolerances;
};

struct MlDriftQ4_0 {
  static constexpr char kName[] = "Q4_0";
  static std::unique_ptr<RuntimeBackend> MakeBackend() {
    return std::make_unique<MlDriftRuntimeBackend>();
  }
  static std::string ModelDir() {
    return ResolveModelDir(absl::GetFlag(FLAGS_model_dir), kStagedFp32Dir);
  }
  static std::string GgufPath() { return ""; }
  static constexpr bool kRequiresGguf = false;
  static constexpr absl::string_view kGoldens = kQ4_0Goldens;
  static constexpr weights::WeightQuantization kWeightQuantization =
      weights::WeightQuantization::kQ4_0;
  static constexpr bool kQuantizeTiedHead = true;
  static constexpr Tolerances kTolerances = kQ4_0MlDriftTolerances;
};

struct MlDriftGgufQ4_0 {
  static constexpr char kName[] = "GgufQ4_0";
  static std::unique_ptr<RuntimeBackend> MakeBackend() {
    return std::make_unique<MlDriftRuntimeBackend>();
  }
  static std::string ModelDir() {
    return ResolveModelDir(absl::GetFlag(FLAGS_model_dir), kStagedFp32Dir);
  }
  static std::string GgufPath() {
    return ResolveGgufPath(absl::GetFlag(FLAGS_gguf_q4_0_path),
                           kStagedGgufQ4_0File);
  }
  static constexpr bool kRequiresGguf = true;
  static constexpr absl::string_view kGoldens = kGgufQ4_0Goldens;
  static constexpr weights::WeightQuantization kWeightQuantization =
      weights::WeightQuantization::kNone;
  static constexpr bool kQuantizeTiedHead = false;
  static constexpr Tolerances kTolerances = kGgufMlDriftTolerances;
};

struct MlDriftGgufQ4_K_M {
  static constexpr char kName[] = "GgufQ4_K_M";
  static std::unique_ptr<RuntimeBackend> MakeBackend() {
    return std::make_unique<MlDriftRuntimeBackend>();
  }
  static std::string ModelDir() {
    return ResolveModelDir(absl::GetFlag(FLAGS_model_dir), kStagedFp32Dir);
  }
  static std::string GgufPath() {
    return ResolveGgufPath(absl::GetFlag(FLAGS_gguf_q4_k_m_path),
                           kStagedGgufQ4_K_MFile);
  }
  static constexpr bool kRequiresGguf = true;
  static constexpr absl::string_view kGoldens = kGgufQ4_K_MGoldens;
  static constexpr weights::WeightQuantization kWeightQuantization =
      weights::WeightQuantization::kNone;
  static constexpr bool kQuantizeTiedHead = false;
  static constexpr Tolerances kTolerances = kGgufMlDriftTolerances;
};

// The macro cannot take a comma inside the type list.
using MlDriftVariants =
    ::testing::Types<MlDriftFp32, MlDriftW8A8, MlDriftInt8Channel, MlDriftQ4_0,
                     MlDriftGgufQ4_0, MlDriftGgufQ4_K_M>;
INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, Qwen3_5TextTest, MlDriftVariants,
                               VariantNames);

}  // namespace
}  // namespace text_test_internal
}  // namespace litert::tensor::models::qwen3_5
