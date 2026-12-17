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

#include <iostream>
#include <string>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/flags/usage.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "tensor/examples/gguf/gguf_parser.h"

ABSL_FLAG(std::string, gguf_file, "", "Path to the GGUF file to dump.");

namespace litert {
namespace tensor {
namespace {

void DumpGgufFile(const std::string& file_path) {
  GgufParser parser;
  if (auto status = parser.Load(file_path); !status.ok()) {
    std::cerr << "Failed to load GGUF file: " << status << std::endl;
    return;
  }

  std::cout << "GGUF File: " << parser.GetFilePath() << std::endl;
  std::cout << "Tensor Data Offset: " << parser.GetTensorDataOffset()
    << std::endl;
  std::cout << "Metadata:" << std::endl;
  const auto& metadata = parser.GetMetadata();
  for (const auto& md : metadata) {
    std::cout << "  Key: " << md.key << std::endl;
    std::cout << "    Value: " << md.value << std::endl;
  }
  std::cout << std::endl;

  std::cout << "Tensors:" << std::endl;

  const auto& tensor_infos = parser.GetTensorInfos();
  for (const auto& info : tensor_infos) {
    std::cout << "  Name: " << info.name << std::endl;
    std::cout << "    Type: " << info.type << std::endl;
    std::cout << "    Dimensions: [" << absl::StrJoin(info.dimensions, ", ")
      << "]" << std::endl;
    std::cout << "    Offset: " << info.offset << std::endl;
    std::cout << "    Size (bytes): " << info.size_bytes << std::endl;
    std::cout << std::endl;
  }
}

}  // namespace
}  // namespace tensor
}  // namespace litert

int main(int argc, char** argv) {
  absl::SetProgramUsageMessage("Dumps the content of a GGUF file.");
  absl::ParseCommandLine(argc, argv);

  std::string gguf_file = absl::GetFlag(FLAGS_gguf_file);
  if (gguf_file.empty()) {
    std::cerr << "Error: --gguf_file is required." << std::endl;
    return 1;
  }

  litert::tensor::DumpGgufFile(gguf_file);
  return 0;
}
