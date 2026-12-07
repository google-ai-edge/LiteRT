// Copyright 2024 Google LLC.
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

#include "litert/vendors/google_tensor/adapter.h"

#include <sys/types.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model_serialize.h"
#include "litert/test/common.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
// copybara:uncomment_begin(google-only)
// #ifdef BUILD_FOR_3P
// #include "litert/vendors/google_tensor/compiler/google_tensor_options_3p.pb.h"
// #else
// copybara:uncomment_end
#include "litert/vendors/google_tensor/compiler/google_tensor_options.pb.h"
// copybara:uncomment_begin(google-only)
// #endif  // BUILD_FOR_3P
// copybara:uncomment_end

namespace litert {
namespace google_tensor {

using ::testing::ElementsAre;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    DeviceType;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    GoogleTensorOptions;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    GoogleTensorOptionsTruncationType;

TEST(AdapterTest, CreateSuccess) {
  auto adapter_result = Adapter::Create(/*shared_library_dir=*/
                                        std::nullopt);
  if (!adapter_result.HasValue()) {
    LITERT_LOG(LITERT_ERROR, "Failed to create Adapter: %s",
               adapter_result.Error().Message().c_str());
  }
  ASSERT_TRUE(adapter_result.HasValue());
}

TEST(AdapterTest, CreateFailure) {
  auto kLibDarwinnCompilerNoLib = "liblitert_plugin_compiler_no_lib.so";
  auto adapter_result = Adapter::Create(kLibDarwinnCompilerNoLib);
  ASSERT_FALSE(adapter_result.HasValue());
}

TEST(AdapterTest, CompileSuccess) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto adapter,
                              Adapter::Create(/*shared_library_dir=*/
                                              std::nullopt));

  auto model = litert::testing::LoadTestFileModel("mul_simple.tflite");
  ASSERT_NE(model.Get(), nullptr);
  LiteRtModel litert_model = model.Get();

  LITERT_LOG(LITERT_INFO, "%s", "Serializing model");
  litert::OwningBufferRef buf;

  // Using weak pointer to link the data to the buffer.
  auto [data, size, offset] = buf.GetWeak();

  const auto opts = litert::SerializationOptions::Defaults();
  auto serialize_status =
      LiteRtSerializeModel(litert_model, &data, &size, &offset, false, opts);
  ASSERT_EQ(serialize_status, kLiteRtStatusOk);
  ASSERT_GT(buf.Size(), 0);

  GoogleTensorOptions google_tensor_options;
  google_tensor_options.set_float_truncation_type(
      GoogleTensorOptionsTruncationType::FLOAT_TRUNCATION_TYPE_HALF);
  google_tensor_options.set_int64_to_int32_truncation(true);
  google_tensor_options.set_dump_op_timings(true);
  google_tensor_options.mutable_compiler_config()->set_device(
      DeviceType::DEVICE_TYPE_TENSOR_G5);

  std::string options_str = google_tensor_options.SerializeAsString();

  ASSERT_GT(buf.Size(), 0);
  LITERT_LOG(LITERT_INFO, "buffer_str size: %d", buf.Size());
  LITERT_LOG(LITERT_INFO, "Compling model...");

  char** compiled_code_data = nullptr;
  size_t* compiled_code_sizes = nullptr;
  size_t num_bytecodes = 0;

  absl::string_view model_buffer_view(buf.StrView());
  // Ensure memory allocated by the C API is freed.
  absl::Cleanup code_cleanup = [&] {
    if (compiled_code_data) {
      adapter->FreeCompiledCode(compiled_code_data, compiled_code_sizes,
                                num_bytecodes);
    }
  };
  LITERT_ASSERT_OK(adapter->Compile(
      model_buffer_view.data(), model_buffer_view.size(), options_str.data(),
      options_str.size(), &compiled_code_data, &compiled_code_sizes,
      &num_bytecodes));
  ASSERT_NE(compiled_code_data, nullptr);
  ASSERT_GT(num_bytecodes, 0);
  for (int i = 0; i < num_bytecodes; ++i) {
    ASSERT_GT(compiled_code_sizes[i], 0);
  }
}

TEST(AdapterTest, AreCompositesSupported) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      Adapter::Ptr adapter,
      Adapter::Create(/*shared_library_dir=*/std::nullopt));

  // Multiple supported composites
  const std::vector<std::string> supported_ops = {
      "odml.rms_norm", "odml.group_norm", "odml.scaled_dot_product_attention"};
  LITERT_ASSERT_OK_AND_ASSIGN(const std::vector<bool> all_supported_results,
                              adapter->AreCompositesSupported(supported_ops));
  EXPECT_THAT(all_supported_results, ElementsAre(true, true, true));

  // Mixed supported and unsupported composites
  const std::vector<std::string> mixed_ops = {
      "odml.rms_norm", "odml.unsupported_composite", "odml.group_norm",
      "odml.softmax"};
  LITERT_ASSERT_OK_AND_ASSIGN(const std::vector<bool> mixed_results,
                              adapter->AreCompositesSupported(mixed_ops));
  EXPECT_THAT(mixed_results, ElementsAre(true, false, true, false));

  // Empty list
  LITERT_ASSERT_OK_AND_ASSIGN(
      const std::vector<bool> empty_results,
      adapter->AreCompositesSupported(absl::Span<const std::string>{}));
  EXPECT_TRUE(empty_results.empty());

  // Composite op descriptors with operand and result data types
  const std::vector<CompositeOpDescriptor> typed_ops = {
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeFloat32,
                            kLiteRtElementTypeFloat32},
          .result_types = {kLiteRtElementTypeFloat32},
      },
      CompositeOpDescriptor{
          .name = "odml.group_norm",
          .operand_types = {kLiteRtElementTypeFloat32,
                            kLiteRtElementTypeFloat32,
                            kLiteRtElementTypeFloat32},
          .result_types = {kLiteRtElementTypeFloat32},
      },
      CompositeOpDescriptor{
          .name = "odml.group_norm",
          .operand_types = {kLiteRtElementTypeInt32, kLiteRtElementTypeFloat32,
                            kLiteRtElementTypeFloat32},
          .result_types = {kLiteRtElementTypeInt32},
      },
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeFloat16,
                            kLiteRtElementTypeFloat16},
          .result_types = {kLiteRtElementTypeFloat32},
      },
      // Unquantized UInt8 (`ui8`) is rejected on `odml.rms_norm`, whereas
      // quantized UInt8 (`qui8`) is supported.
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeUInt8},
      },
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeUInt8},
          .operand_quantization_types = {kLiteRtQuantizationPerTensor,
                                         kLiteRtQuantizationPerTensor},
          .result_quantization_types = {kLiteRtQuantizationPerTensor},
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(const std::vector<bool> typed_results,
                              adapter->AreCompositesSupported(typed_ops));
  EXPECT_THAT(typed_results,
              ElementsAre(true, true, false, false, false, true));

  // Partial (shorter, padded with `kLiteRtQuantizationNone`), one-sided
  // (operand-only or result-only), and overlong (clamped via `std::min`)
  // quantization-type vectors.
  const std::vector<CompositeOpDescriptor> partial_qtype_ops = {
      // Shorter operand_quantization_types pads operand 1 with None (`ui8`),
      // while result_quantization_types is empty (`f32`): `[qui8, ui8] ->
      // [f32]` is rejected because `f32` output on `odml.rms_norm` is only
      // supported for `[qi8, qi8]`.
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeFloat32},
          .operand_quantization_types = {kLiteRtQuantizationPerTensor},
      },
      // Shorter operand_quantization_types pads operand 1 with None (`ui8`),
      // while result_quantization_types is empty (`i8`): `[i8, ui8] -> [i8]`
      // is supported (whereas quantized `qui8` scale would be rejected).
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeInt8},
          .operand_quantization_types = {kLiteRtQuantizationNone},
      },
      // Shorter operand_quantization_types pads Int4 scale with None (`i4`),
      // which is rejected whereas quantized `qi4` scale would be supported.
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeFloat32, kLiteRtElementTypeInt4},
          .result_types = {kLiteRtElementTypeFloat32},
          .operand_quantization_types = {kLiteRtQuantizationNone},
      },
      // One-sided operand quantization only: output remains unquantized `ui8`,
      // which fails `SAME_AS_OPERAND_0` against quantized `qui8` input.
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeUInt8},
          .operand_quantization_types = {kLiteRtQuantizationPerTensor,
                                         kLiteRtQuantizationPerTensor},
      },
      // One-sided result quantization only: operands remain unquantized `ui8`,
      // which is rejected on `odml.rms_norm`.
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeUInt8},
          .result_quantization_types = {kLiteRtQuantizationPerTensor},
      },
      // Overlong quantization-type vectors are clamped to operand/result
      // counts (ignoring trailing unsupported `kLiteRtQuantizationBlockWise`).
      CompositeOpDescriptor{
          .name = "odml.rms_norm",
          .operand_types = {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
          .result_types = {kLiteRtElementTypeUInt8},
          .operand_quantization_types = {kLiteRtQuantizationPerTensor,
                                         kLiteRtQuantizationPerTensor,
                                         kLiteRtQuantizationBlockWise},
          .result_quantization_types = {kLiteRtQuantizationPerTensor,
                                        kLiteRtQuantizationBlockWise},
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      const std::vector<bool> partial_qtype_results,
      adapter->AreCompositesSupported(partial_qtype_ops));
  EXPECT_THAT(partial_qtype_results,
              ElementsAre(false, true, false, false, false, true));
}

TEST(AdapterTest, GetUnsupportedOpsSuccess) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto adapter,
                              Adapter::Create(/*shared_library_dir=*/
                                              std::nullopt));

  auto model = litert::testing::LoadTestFileModel("mul_simple.tflite");
  ASSERT_NE(model.Get(), nullptr);
  LiteRtModel litert_model = model.Get();

  litert::OwningBufferRef buf;
  auto [data, size, offset] = buf.GetWeak();
  const auto opts = litert::SerializationOptions::Defaults();
  ASSERT_EQ(
      LiteRtSerializeModel(litert_model, &data, &size, &offset, false, opts),
      kLiteRtStatusOk);
  ASSERT_GT(buf.Size(), 0);
  absl::string_view model_buffer_view(buf.StrView());

  GoogleTensorOptions google_tensor_options;
  google_tensor_options.set_float_truncation_type(
      GoogleTensorOptionsTruncationType::FLOAT_TRUNCATION_TYPE_HALF);
  google_tensor_options.mutable_compiler_config()->set_device(
      DeviceType::DEVICE_TYPE_TENSOR_G5);

  std::string options_str = google_tensor_options.SerializeAsString();

  Expected<std::vector<UnsupportedOp>> unsupported_ops =
      adapter->GetUnsupportedOps(model_buffer_view.data(),
                                 model_buffer_view.size(), options_str.data(),
                                 options_str.size());
  LITERT_ASSERT_OK(unsupported_ops);
  EXPECT_TRUE(unsupported_ops->empty());
}

}  // namespace google_tensor
}  // namespace litert
