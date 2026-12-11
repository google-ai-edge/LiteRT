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

#define INCLUDE_QUALCOMM_COMPILE_FLAGS
#define INCLUDE_MEDIATEK_COMPILE_FLAGS
#define INCLUDE_INTEL_OPENVINO_COMPILE_FLAGS
#define INCLUDE_GOOGLE_TENSOR_COMPILE_FLAGS
#define INCLUDE_SAMSUNG_COMPILE_FLAGS

#include <chrono>  // NOLINT
#include <filesystem>  // NOLINT
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"  // NOLINT
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_google_tensor_options.h"
#include "litert/cc/options/litert_intel_openvino_options.h"
#include "litert/cc/options/litert_mediatek_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/cc/options/litert_samsung_options.h"
#include "litert/tools/apply_plugin.h"
#include "litert/tools/convert_quant_to_float.h"
#include "litert/tools/flags/apply_plugin_flags.h"
#include "litert/tools/flags/common_flags.h"
#include "litert/tools/flags/flag_types.h"
#include "litert/tools/flags/vendors/google_tensor_flags.h"  // IWYU pragma: keep
#include "litert/tools/flags/vendors/intel_openvino_flags.h"  // IWYU pragma: keep
#include "litert/tools/flags/vendors/mediatek_flags.h"  // IWYU pragma: keep
#include "litert/tools/flags/vendors/qualcomm_flags.h"  // IWYU pragma: keep
#include "litert/tools/flags/vendors/samsung_flags.h"  // IWYU pragma: keep
#include "litert/tools/outstream.h"

namespace {

using ::litert::tools::ApplyPlugin;
using ::litert::tools::ApplyPluginRun;
using ::litert::tools::UserStream;

ApplyPluginRun::Ptr ParseFlags() {
  auto res = std::make_unique<ApplyPluginRun>();

  const auto model = absl::GetFlag(FLAGS_model);
  if (!model.empty()) {
    res->model = model;
  }

  const auto soc_manufacturer_absl = absl::GetFlag(FLAGS_soc_manufacturer);
  res->soc_manufacturer = soc_manufacturer_absl;
  const auto soc_model_absl = absl::GetFlag(FLAGS_soc_model);
  res->soc_models.push_back(soc_model_absl);

  const auto libs = absl::GetFlag(FLAGS_libs);
  res->lib_search_paths.assign(libs.begin(), libs.end());

  const auto cmd = absl::GetFlag(FLAGS_cmd);
  if (cmd == "apply") {
    res->cmd = ApplyPluginRun::Cmd::APPLY;
  } else if (cmd == "partition") {
    res->cmd = ApplyPluginRun::Cmd::PARTITION;
  } else if (cmd == "compile") {
    res->cmd = ApplyPluginRun::Cmd::COMPILE;
  } else if (cmd == "info") {
    res->cmd = ApplyPluginRun::Cmd::INFO;
  } else if (cmd == "noop") {
    res->cmd = ApplyPluginRun::Cmd::NOOP;
  } else {
    return nullptr;
  }

  const auto subgraphs = absl::GetFlag(FLAGS_subgraphs);
  for (auto subgraph_idx : subgraphs.elements) {
    res->subgraphs.insert(subgraph_idx);
  }

  return res;
}

template <typename OptionsGetter, typename OptionsUpdater>
bool ParseOptionsFlags(litert::tools::UserStream& dump_out,
                       const char* option_name, OptionsGetter getter,
                       OptionsUpdater updater,
                       absl::string_view failure_message) {
  if (auto opts = getter(); !opts) {
    dump_out.Get().get() << "Failed to create " << option_name
                         << " options: " << opts.Error().Message() << "\n";
    return false;
  } else if (auto status = updater(*opts); !status) {
    dump_out.Get().get() << failure_message << status.Error().Message() << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  absl::ParseCommandLine(argc, argv);

  auto run = ParseFlags();
  if (run == nullptr) {
    return 1;
  }

  run->outs.clear();
  std::vector<std::unique_ptr<litert::tools::UserStream>> oss;
  const auto outs = absl::GetFlag(FLAGS_o);
  for (const auto& out : outs) {
    oss.push_back(std::make_unique<litert::tools::UserStream>(
        UserStream::MakeFromFlag(out)));
    run->outs.push_back(oss.back()->Get());
  }

  run->dump_out = UserStream::MakeFromFlag(absl::GetFlag(FLAGS_err));

  run->dump_out.Get() << absl::StreamFormat(
      "CMD: %s\nMODEL: %s\nSOC_MANUFACTURER: %s\nSOC_MODEL: %s\n",
      absl::GetFlag(FLAGS_cmd), absl::GetFlag(FLAGS_model),
      absl::GetFlag(FLAGS_soc_manufacturer), absl::GetFlag(FLAGS_soc_model));

  auto opts = litert::Options::Create();
  if (!opts) {
    run->dump_out.Get().get() << "Failed to create Litert options\n";
    return 1;
  }

  if (!ParseOptionsFlags(
          run->dump_out, "Compiler", [&] { return opts->GetCompilerOptions(); },
          litert::UpdateCompilerOptionsFromFlags,
          "Failed to add Compiler options to list: ")) {
    return 1;
  }

  ParseOptionsFlags(
      run->dump_out, "Google Tensor",
      [&] {
        return opts->GetOptions<litert::google_tensor::GoogleTensorOptions>();
      },
      litert::google_tensor::UpdateGoogleTensorOptionsFromFlags,
      "Failed to parse Google Tensor flags, Error: ");

  ParseOptionsFlags(
      run->dump_out, "Qualcomm",
      [&] { return opts->GetOptions<litert::qualcomm::QualcommOptions>(); },
      litert::qualcomm::UpdateQualcommOptionsFromFlags,
      "Failed to parse Qualcomm flags, Error: ");

  ParseOptionsFlags(
      run->dump_out, "Mediatek",
      [&] { return opts->GetOptions<litert::mediatek::MediatekOptions>(); },
      litert::mediatek::UpdateMediatekOptionsFromFlags,
      "Failed to parse Mediatek flags, Error: ");

  ParseOptionsFlags(
      run->dump_out, "Samsung",
      [&] { return opts->GetOptions<litert::samsung::SamsungOptions>(); },
      litert::samsung::UpdateSamsungOptionsFromFlags,
      "Failed to parse Samsung flags, Error: ");

  ParseOptionsFlags(
      run->dump_out, "Intel OpenVINO",
      [&] {
        return opts->GetOptions<litert::intel_openvino::IntelOpenVinoOptions>();
      },
      litert::intel_openvino::UpdateIntelOpenVinoOptionsFromFlags,
      "Failed to parse Intel OpenVINO flags, Error: ");

  run->options = std::move(*opts);

  if (!absl::GetFlag(FLAGS_strip_quant)) {
    return ApplyPlugin(std::move(run));
  }
  std::error_code ec;
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto float_model = std::filesystem::temp_directory_path(ec) /
                           absl::StrFormat("strip_quant_%d.tflite", now);
  auto stats = litert::tools::ConvertQuantToFloatFile(
      absl::GetFlag(FLAGS_model), float_model.string());
  int status = 1;
  if (stats) {
    run->dump_out.Get().get() << absl::StreamFormat(
        "strip_quant: %d tensors -> FLOAT32, %d constants dequantized, %d "
        "Q/DQ ops -> Cast\n",
        stats->tensors_dequantized, stats->constants_dequantized,
        stats->qdq_ops_replaced);
    run->model = float_model.string();
    status = ApplyPlugin(std::move(run));
  } else {
    run->dump_out.Get().get()
        << "--strip_quant failed: " << stats.Error().Message() << "\n";
  }
  std::filesystem::remove(float_model, ec);
  return status;
}
