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

#include "litert/core/options.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/cc/internal/scoped_weight_source.h"

namespace {

using ::testing::ElementsAre;

// TODO: b/591652771 - Remove these layout tests once the inline C++ accessors
// that depend on the LiteRtOptionsT layout are removed from the client
// sources, new SDKs with that change have been published, and telemetry shows
// a negligible number of binaries still built with older SDKs.

// Exact field prefix shipped in play-services-litert:17.0.0. Inline accessors
// compiled into older client SDK headers dereference these members directly, so
// new fields must only be appended after this prefix.
struct LiteRtOptions1700Prefix {
  LiteRtApiVersion version = {.major = 1, .minor = 0, .patch = 0};
  LiteRtHwAcceleratorSet hardware_accelerators = kLiteRtHwAcceleratorNone;
  LiteRtOpaqueOptions options = nullptr;
  std::vector<LiteRtOptionsT::CustomOpOption> custom_op_options;
  std::vector<const TfLiteRegistration*> custom_tflite_op_registrations;
  std::vector<const TfLiteOperator*> custom_tflite_op_operators;
  std::vector<LiteRtExternalTensorBinding> external_tensor_bindings;
  weight_loader::WeightLoader* weight_loader = nullptr;
  std::unique_ptr<litert::ScopedWeightSource> scoped_weight_source;
  const void* weight_in_memory_map = nullptr;
  std::vector<std::string> selected_signature_keys;
};

// Computes a member's byte offset from its enclosing object without invoking
// offsetof(), which is invalid on non-standard-layout structs.
template <typename Base, typename Member>
std::ptrdiff_t ByteOffset(const Base& base, const Member& member) {
  return reinterpret_cast<const char*>(&member) -
         reinterpret_cast<const char*>(&base);
}

// Checks, on every ABI, that the current struct still starts with the exact
// field sequence shipped in 17.0.0, so no field was inserted or reordered
// inside that prefix.
TEST(LiteRtOptionsLayoutTest, MatchesShipped1700FieldPrefixOffsets) {
  const LiteRtOptionsT current;
  const LiteRtOptions1700Prefix shipped;

  const std::vector<std::ptrdiff_t> current_offsets = {
      ByteOffset(current, current.version),
      ByteOffset(current, current.hardware_accelerators),
      ByteOffset(current, current.options),
      ByteOffset(current, current.custom_op_options),
      ByteOffset(current, current.custom_tflite_op_registrations),
      ByteOffset(current, current.custom_tflite_op_operators),
      ByteOffset(current, current.external_tensor_bindings),
      ByteOffset(current, current.weight_loader),
      ByteOffset(current, current.scoped_weight_source),
      ByteOffset(current, current.weight_in_memory_map),
      ByteOffset(current, current.selected_signature_keys),
  };
  const std::vector<std::ptrdiff_t> shipped_offsets = {
      ByteOffset(shipped, shipped.version),
      ByteOffset(shipped, shipped.hardware_accelerators),
      ByteOffset(shipped, shipped.options),
      ByteOffset(shipped, shipped.custom_op_options),
      ByteOffset(shipped, shipped.custom_tflite_op_registrations),
      ByteOffset(shipped, shipped.custom_tflite_op_operators),
      ByteOffset(shipped, shipped.external_tensor_bindings),
      ByteOffset(shipped, shipped.weight_loader),
      ByteOffset(shipped, shipped.scoped_weight_source),
      ByteOffset(shipped, shipped.weight_in_memory_map),
      ByteOffset(shipped, shipped.selected_signature_keys),
  };

  EXPECT_EQ(current_offsets, shipped_offsets);
}

// Pins the exact byte offset of every field, plus the total struct size, on
// 64-bit libc++ builds (the layout used by the 64-bit Android ABIs that ship
// the client SDK). Unlike the mirror-struct check above, this also catches
// layout changes that would move both structs together, such as a different
// size for std::vector, std::unique_ptr, std::shared_ptr, std::optional,
// LiteRtApiVersion or litert::ScopedWeightSource after a compiler or standard
// library upgrade. It also pins the fields appended after the 17.0.0 prefix
// (web_weight_uploader, op_resolver and op_resolver_callbacks), whose
// positions are now compiled into newer client SDKs.
TEST(LiteRtOptionsLayoutTest, MatchesExpected64BitLibcxxFieldOffsets) {
#if !defined(__LP64__) || !defined(_LIBCPP_VERSION)
  GTEST_SKIP() << "Expected offsets are only defined for 64-bit libc++ builds.";
#endif
  const LiteRtOptionsT options;

  const std::vector<std::ptrdiff_t> offsets = {
      ByteOffset(options, options.version),
      ByteOffset(options, options.hardware_accelerators),
      ByteOffset(options, options.options),
      ByteOffset(options, options.custom_op_options),
      ByteOffset(options, options.custom_tflite_op_registrations),
      ByteOffset(options, options.custom_tflite_op_operators),
      ByteOffset(options, options.external_tensor_bindings),
      ByteOffset(options, options.weight_loader),
      ByteOffset(options, options.scoped_weight_source),
      ByteOffset(options, options.weight_in_memory_map),
      ByteOffset(options, options.selected_signature_keys),
      ByteOffset(options, options.web_weight_uploader),
      ByteOffset(options, options.op_resolver),
      ByteOffset(options, options.op_resolver_callbacks),
  };
  const size_t struct_size = sizeof(LiteRtOptionsT);

  EXPECT_THAT(offsets, ElementsAre(/*version=*/0,
                                   /*hardware_accelerators=*/12,
                                   /*options=*/16,
                                   /*custom_op_options=*/24,
                                   /*custom_tflite_op_registrations=*/48,
                                   /*custom_tflite_op_operators=*/72,
                                   /*external_tensor_bindings=*/96,
                                   /*weight_loader=*/120,
                                   /*scoped_weight_source=*/128,
                                   /*weight_in_memory_map=*/136,
                                   /*selected_signature_keys=*/144,
                                   /*web_weight_uploader=*/168,
                                   /*op_resolver=*/184,
                                   /*op_resolver_callbacks=*/192));
  EXPECT_EQ(struct_size, size_t{224});
}

}  // namespace
