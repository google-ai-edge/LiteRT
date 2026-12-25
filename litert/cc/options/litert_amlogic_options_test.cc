// Copyright 2026 Amlogic, Inc.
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

#include "litert/cc/options/litert_amlogic_options.h"

#include <utility>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_amlogic_options.h"

namespace litert::amlogic {
namespace {

void SerializeAndParse(const AmlogicOptions& options,
                       LrtAmlogicOptions* parsed) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(options.GetOpaqueOptionsData(&identifier, &payload, &payload_deleter),
            kLiteRtStatusOk);
  ASSERT_STREQ(identifier, AmlogicOptions::Discriminator());
  ASSERT_EQ(LrtCreateAmlogicOptionsFromToml(static_cast<const char*>(payload),
                                            parsed),
            kLiteRtStatusOk);
  payload_deleter(payload);
}

TEST(AmlogicOptionsTest, RoundTripPathNameAndLogLevel) {
  auto created = AmlogicOptions::Create();
  ASSERT_TRUE(created);
  AmlogicOptions options(std::move(created.Value()));
  ASSERT_TRUE(options.SetModelPath("/data/vendor/nn"));
  ASSERT_TRUE(options.SetModelName("mobilenet"));
  ASSERT_TRUE(options.SetLogLevel(kLrtAmlogicLogLevelDebug));

  LrtAmlogicOptions parsed = nullptr;
  SerializeAndParse(options, &parsed);

  const char* model_path = nullptr;
  const char* model_name = nullptr;
  LrtAmlogicOptionsLogLevel log_level = kLrtAmlogicLogLevelOff;
  ASSERT_EQ(LrtAmlogicOptionsGetModelPath(parsed, &model_path), kLiteRtStatusOk);
  ASSERT_EQ(LrtAmlogicOptionsGetModelName(parsed, &model_name), kLiteRtStatusOk);
  ASSERT_EQ(LrtAmlogicOptionsGetLogLevel(parsed, &log_level), kLiteRtStatusOk);
  EXPECT_STREQ(model_path, "/data/vendor/nn");
  EXPECT_STREQ(model_name, "mobilenet");
  EXPECT_EQ(log_level, kLrtAmlogicLogLevelDebug);

  LrtDestroyAmlogicOptions(parsed);
}

}  // namespace
}  // namespace litert::amlogic
