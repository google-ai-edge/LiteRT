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

// CLI converting a v1 expert bank ("odml.expert_records.v1") to a v2 bank
// ("odml.expert_records.v2") and printing (and optionally writing) its JSON
// manifest.

#include <cstdio>
#include <string>

#include "weight_loader/streaming/expert_bank_converter.h"

int main(int argc, char** argv) {
  std::string out;
  std::string err;
  const int code = weight_loader::streaming::RunConvertExpertBankV1ToV2Cli(
      argc, argv, &out, &err);
  if (!err.empty()) {
    std::fwrite(err.data(), 1, err.size(), stderr);
  }
  if (!out.empty()) {
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  return code;
}
