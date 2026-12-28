// Copyright 2025 Google LLC.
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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <numeric>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#if defined(__ANDROID__)
#include <dirent.h>
#include <sys/stat.h>

#include <fstream>
#include <unordered_map>

#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#endif

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/flags/usage_config.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/random/random.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_cpu_options.h"
#include "litert/cc/internal/scoped_file.h"
#include "litert/cc/internal/scoped_weight_source.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_model.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "litert/tools/flags/input_shape_flags.h"
#include "litert/tools/flags/options_parser_registry.h"
#include "litert/tools/tensor_utils.h"
#include "tflite/profiling/time.h"

ABSL_FLAG(std::string, graph, "", "Model filename to use for testing.");
ABSL_FLAG(std::string, dispatch_library_dir, "/data/local/tmp/run_model_test",
          "Path to the dispatch library.");
ABSL_FLAG(std::string, compiler_plugin_library_dir, "",
          "Path to the compiler plugin library. Only for JIT compilation.");
ABSL_FLAG(std::string, compiler_cache_dir, "",
          "Path to the compiler cache directory. Only for JIT compilation.");
ABSL_FLAG(std::string, accelerator, "cpu",
          "Which backend to use. Comma delimited string of accelerators (e.g. "
          "cpu,gpu,npu). Will delegate to NPU, GPU, then CPU. CPU is always "
          "included as a fallback.");
ABSL_FLAG(std::string, gpu_precision, "auto",
          "GPU precision option [auto|fp16|fp32].");
ABSL_FLAG(bool, gpu_delegation_check_only, false,
          "Report whether the model is fully delegated to the GPU instead of "
          "running it. With the WebGPU backend the check needs no GPU, so it "
          "also works on hosts without one. Requires --accelerator=gpu.");
ABSL_FLAG(size_t, signature_index, 0, "Index of the signature to run.");
ABSL_FLAG(bool, load_selected_signature_only, false,
          "Only load the signature selected by --signature_index. When false, "
          "all signatures are loaded, but only the selected signature is run.");
ABSL_FLAG(bool, print_tensors, false, "Print tensor values after execution.");
ABSL_FLAG(bool, compare_numerical, false,
          "Decide if random value should be filled into tensor buffer to "
          "perform numerical check.");
ABSL_FLAG(size_t, sample_size, 5,
          "Number of sample elements to print from beginning, middle, and end "
          "of tensor.");
ABSL_FLAG(size_t, iterations, 1,
          "The number of iterations the graph will execute.");
ABSL_FLAG(bool, language_model, false,
          "Whether the model is a language model,"
          " so that the input tensors will be reasonable.");

ABSL_FLAG(std::string, cpu_kernel_mode, "delegate",
          "Selects which CPU kernel mode LiteRT should use. Options: "
          "delegate, builtin, reference (xnnpack is a legacy alias)");
ABSL_FLAG(bool, enable_ynnpack, false,
          "Delegate supported CPU ops to YNNPACK before XNNPACK. Requires a "
          "build with --define litert_enable_ynnpack=true.");

ABSL_FLAG(std::string, input_dir, "",
          "An input folder containing .raw files with model input signatures "
          "as their file names.");
ABSL_FLAG(std::string, input_list, "",
          "Path to an input_list.txt manifest: one line per inference, each "
          "a whitespace-separated list of input file paths. An entry may "
          "optionally use name:=path notation. Runs all lines in a single "
          "process invocation. Mutually exclusive with --input_dir; ignores "
          "--iterations.");
ABSL_FLAG(bool, quantize_inputs, false,
          "Automatically quantize unquantized (FP32) input data when model "
          "inputs are quantized.");

ABSL_FLAG(std::string, output_dir, "",
          "An output folder to write .raw files with model output signatures "
          "as their file names.");

ABSL_FLAG(std::string, scoped_weight_file, "",
          "Optional path to a scoped external weight file.");
ABSL_FLAG(std::string, scoped_weight_group, "",
          "External buffer group name mapped to --scoped_weight_file.");
ABSL_FLAG(uint64_t, scoped_weight_offset, 0,
          "Byte offset in --scoped_weight_file where --scoped_weight_group "
          "starts.");
ABSL_FLAG(int64_t, scoped_weight_length, -1,
          "Byte length for --scoped_weight_group in --scoped_weight_file. "
          "-1 means until EOF.");
ABSL_FLAG(int32_t, kernel_batch_size, -1, "Kernel batch size for the model.");
ABSL_FLAG(bool, report_peak_memory_footprint, true,
          "Report peak system RAM and DMA-BUF memory footprint.");

namespace litert {
namespace {

#if defined(__ANDROID__)
struct DmaBufSummary {
  uint64_t total_bytes = 0;
  struct Entry {
    uint64_t inode = 0;
    uint64_t size_bytes = 0;
    std::string name;
    std::string exp_name;
  };
  std::vector<Entry> entries;
};

DmaBufSummary GetProcessDmaBufUsage() {
  DmaBufSummary summary;
  DIR* dir = opendir("/proc/self/fdinfo");
  if (dir == nullptr) {
    return summary;
  }

  struct dirent* de = nullptr;
  struct DmaBufItem {
    uint64_t size = 0;
    std::string name;
    std::string exp_name;
  };
  std::unordered_map<uint64_t, DmaBufItem> buffers;

  while ((de = readdir(dir)) != nullptr) {
    if (de->d_name[0] == '.') {
      continue;
    }
    std::string fd_path = absl::StrCat("/proc/self/fdinfo/", de->d_name);
    std::ifstream file(fd_path);
    if (!file.is_open()) {
      continue;
    }

    uint64_t cur_ino = 0;
    uint64_t cur_size = 0;
    std::string cur_name;
    std::string cur_exp;
    std::string line;

    while (std::getline(file, line)) {
      if (absl::StartsWith(line, "size:\t") ||
          absl::StartsWith(line, "size: ")) {
        (void)absl::SimpleAtoi(line.substr(line.find_first_of(" \t") + 1),
                               &cur_size);
      } else if (absl::StartsWith(line, "ino:\t") ||
                 absl::StartsWith(line, "ino: ")) {
        (void)absl::SimpleAtoi(line.substr(line.find_first_of(" \t") + 1),
                               &cur_ino);
      } else if (absl::StartsWith(line, "exp_name:\t") ||
                 absl::StartsWith(line, "exp_name: ")) {
        cur_exp = std::string(absl::StripTrailingAsciiWhitespace(
            line.substr(line.find_first_of(" \t") + 1)));
      } else if (absl::StartsWith(line, "name:\t") ||
                 absl::StartsWith(line, "name: ")) {
        cur_name = std::string(absl::StripTrailingAsciiWhitespace(
            line.substr(line.find_first_of(" \t") + 1)));
      }
    }

    if (cur_size != 0 && !cur_exp.empty()) {
      if (cur_ino == 0) {
        struct stat st;
        if (stat(absl::StrCat("/proc/self/fd/", de->d_name).c_str(), &st) ==
            0) {
          cur_ino = st.st_ino;
        } else {
          (void)absl::SimpleAtoi(de->d_name, &cur_ino);
        }
      }
      buffers[cur_ino] = DmaBufItem{
          .size = cur_size,
          .name = cur_name.empty() ? cur_exp : cur_name,
          .exp_name = cur_exp,
      };
    }
  }
  closedir(dir);

  summary.entries.reserve(buffers.size());
  for (const auto& [ino, item] : buffers) {
    summary.total_bytes += item.size;
    summary.entries.push_back({
        .inode = ino,
        .size_bytes = item.size,
        .name = item.name,
        .exp_name = item.exp_name,
    });
  }

  std::sort(
      summary.entries.begin(), summary.entries.end(),
      [](const auto& a, const auto& b) { return a.size_bytes > b.size_bytes; });
  return summary;
}

void ReportMemoryUsage() {
  std::ifstream status_file("/proc/self/status");
  if (status_file.is_open()) {
    std::string line;
    while (std::getline(status_file, line)) {
      if (absl::StartsWith(line, "VmHWM:") ||
          absl::StartsWith(line, "VmRSS:")) {
        ABSL_LOG(INFO) << line;
      }
    }
  }

  DmaBufSummary dmabuf = GetProcessDmaBufUsage();
  if (dmabuf.total_bytes > 0) {
    const double total_mb =
        static_cast<double>(dmabuf.total_bytes) / (1024.0 * 1024.0);
    ABSL_LOG(INFO) << "========================================";
    ABSL_LOG(INFO) << absl::StrFormat(
        "DMA-BUF hardware usage: %.2f MB (%zu unique buffers)", total_mb,
        dmabuf.entries.size());
    for (const auto& entry : dmabuf.entries) {
      double sz_mb = static_cast<double>(entry.size_bytes) / (1024.0 * 1024.0);
      if (sz_mb >= 0.1) {
        ABSL_LOG(INFO) << absl::StrFormat(
            "  - %-28s: %6.2f MB (Inode %llu, %s)", entry.name, sz_mb,
            static_cast<uint64_t>(entry.inode), entry.exp_name);
      }
    }
    ABSL_LOG(INFO) << "========================================";
  } else {
    ABSL_LOG(INFO) << "DMA-BUF usage: 0 bytes (no dmabuf fds found).";
  }
}
#endif  // defined(__ANDROID__)

void MaybeReportPeakMemoryFootprint() {
#if defined(__ANDROID__)
  if (absl::GetFlag(FLAGS_report_peak_memory_footprint)) {
    ReportMemoryUsage();
  }
#endif
}

litert::HwAcceleratorSet GetAccelerator() {
  const std::string accelerator_str = absl::GetFlag(FLAGS_accelerator);
  litert::HwAcceleratorSet accelerators(
      static_cast<int>(litert::HwAccelerators::kCpu));
  for (absl::string_view accelerator : absl::StrSplit(accelerator_str, ',')) {
    if (accelerator == "gpu") {
      accelerators |= litert::HwAccelerators::kGpu;
    } else if (accelerator == "npu") {
      accelerators |= litert::HwAccelerators::kNpu;
    } else if (accelerator == "cpu") {
      accelerators |= litert::HwAccelerators::kCpu;
    }
  }
  return accelerators;
}

Expected<Environment> GetEnvironment() {
  std::vector<litert::EnvironmentOptions::Option> environment_options = {};

  environment_options.push_back(litert::EnvironmentOptions::Option{
      litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
      static_cast<int64_t>(GetAccelerator().value)});

  const auto dispatch_library_dir = absl::GetFlag(FLAGS_dispatch_library_dir);
  if (!dispatch_library_dir.empty()) {
    environment_options.push_back(litert::EnvironmentOptions::Option{
        litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
        absl::string_view(dispatch_library_dir)});
  }

  const auto compiler_plugin_library_dir =
      absl::GetFlag(FLAGS_compiler_plugin_library_dir);
  if (!compiler_plugin_library_dir.empty()) {
    environment_options.push_back(litert::EnvironmentOptions::Option{
        litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
        absl::string_view(compiler_plugin_library_dir)});
    const auto compiler_cache_dir = absl::GetFlag(FLAGS_compiler_cache_dir);
    if (!compiler_cache_dir.empty()) {
      environment_options.push_back(litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerCacheDir,
          absl::string_view(compiler_cache_dir)});
    }
  }

  return Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(environment_options)));
}
Expected<void> ConfigureScopedWeightSource(Options& options) {
  const std::string scoped_weight_file =
      absl::GetFlag(FLAGS_scoped_weight_file);
  const std::string scoped_weight_group =
      absl::GetFlag(FLAGS_scoped_weight_group);
  const uint64_t scoped_weight_offset =
      absl::GetFlag(FLAGS_scoped_weight_offset);
  const int64_t scoped_weight_length =
      absl::GetFlag(FLAGS_scoped_weight_length);

  const bool any_scoped_weight_flag =
      !scoped_weight_file.empty() || !scoped_weight_group.empty() ||
      scoped_weight_offset != 0 || scoped_weight_length != -1;
  if (!any_scoped_weight_flag) {
    return {};
  }

  if (scoped_weight_file.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--scoped_weight_file must be set when scoped weights are "
                 "configured.");
  }
  if (scoped_weight_group.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--scoped_weight_group must be set when scoped weights are "
                 "configured.");
  }
  if (scoped_weight_length < -1) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--scoped_weight_length must be -1 or a positive value.");
  }
  if (scoped_weight_length == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--scoped_weight_length must not be zero.");
  }

  LITERT_ASSIGN_OR_RETURN(auto scoped_file,
                          ScopedFile::Open(scoped_weight_file));
  LITERT_ASSIGN_OR_RETURN(const size_t scoped_file_size_bytes,
                          scoped_file.GetSize());
  const uint64_t scoped_file_size =
      static_cast<uint64_t>(scoped_file_size_bytes);
  if (scoped_weight_offset > scoped_file_size) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--scoped_weight_offset exceeds scoped file size.");
  }

  const uint64_t remaining_bytes = scoped_file_size - scoped_weight_offset;
  const uint64_t resolved_length =
      scoped_weight_length == -1 ? remaining_bytes
                                 : static_cast<uint64_t>(scoped_weight_length);
  if (resolved_length == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Resolved scoped section length must be positive.");
  }
  if (resolved_length > remaining_bytes) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Resolved scoped section exceeds scoped file size.");
  }

  Options::ScopedWeightSectionMap sections;
  sections.emplace(scoped_weight_group, ScopedWeightSection{
                                            .offset = scoped_weight_offset,
                                            .length = resolved_length,
                                        });

  LITERT_RETURN_IF_ERROR(
      options.SetExternalWeightScopedFile(scoped_file, std::move(sections)));
  ABSL_LOG(INFO) << "Using scoped external weight source with group "
                 << scoped_weight_group << ", offset " << scoped_weight_offset
                 << ", length " << resolved_length << " from file "
                 << scoped_weight_file;
  return {};
}

Expected<Options> GetOptions(
    const std::optional<std::string>& selected_signature) {
  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  auto accelerators = GetAccelerator();
  options.SetHardwareAccelerators(accelerators);

  if (selected_signature.has_value()) {
    LITERT_ASSIGN_OR_RETURN(auto& runtime_options, options.GetRuntimeOptions());
    const std::array<StringView, 1>  // NOLINT(misc-include-cleaner)
        selected_signatures = {*selected_signature};
    LITERT_RETURN_IF_ERROR(
        runtime_options.SetSelectedSignatures(selected_signatures));
  }

  if (accelerators & litert::HwAccelerators::kGpu) {
    LITERT_ASSIGN_OR_RETURN(auto& gpu_opts, options.GetGpuOptions());
    // Wait for the GPU to finish each run, so that the reported run times
    // cover the whole inference instead of only enqueuing the GPU work.
    LITERT_RETURN_IF_ERROR(gpu_opts.EnableBenchmarkMode(/*enabled=*/true));
    int kernel_batch_size = absl::GetFlag(FLAGS_kernel_batch_size);
    if (kernel_batch_size > 0) {
      LITERT_RETURN_IF_ERROR(gpu_opts.SetKernelBatchSize(kernel_batch_size));
    }
    std::string gpu_precision = absl::GetFlag(FLAGS_gpu_precision);
    if (gpu_precision == "fp32") {
      LITERT_RETURN_IF_ERROR(
          gpu_opts.SetPrecision(GpuOptions::Precision::kFp32));
    } else if (gpu_precision == "fp16") {
      LITERT_RETURN_IF_ERROR(
          gpu_opts.SetPrecision(GpuOptions::Precision::kFp16));
    } else if (gpu_precision == "auto") {
      LITERT_RETURN_IF_ERROR(
          gpu_opts.SetPrecision(GpuOptions::Precision::kDefault));
    } else {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid gpu_precision flag value.");
    }
    if (absl::GetFlag(FLAGS_gpu_delegation_check_only)) {
      LITERT_RETURN_IF_ERROR(gpu_opts.SetPartitionOnly(true));
    }
  } else if (absl::GetFlag(FLAGS_gpu_delegation_check_only)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--gpu_delegation_check_only requires --accelerator=gpu.");
  }

  const std::string kernel_mode_str = absl::GetFlag(FLAGS_cpu_kernel_mode);
  if (!kernel_mode_str.empty()) {
    LITERT_ASSIGN_OR_RETURN(auto& cpu_opts, options.GetCpuOptions());
    if (kernel_mode_str == "delegate" || kernel_mode_str == "xnnpack") {
      LITERT_RETURN_IF_ERROR(
          cpu_opts.SetKernelMode(kLiteRtCpuKernelModeDelegate));
    } else if (kernel_mode_str == "builtin") {
      LITERT_RETURN_IF_ERROR(
          cpu_opts.SetKernelMode(kLiteRtCpuKernelModeBuiltin));
    } else if (kernel_mode_str == "reference") {
      LITERT_RETURN_IF_ERROR(
          cpu_opts.SetKernelMode(kLiteRtCpuKernelModeReference));
    } else {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid cpu_kernel_mode flag value.");
    }
  }

  if (absl::GetFlag(FLAGS_enable_ynnpack)) {
    LITERT_ASSIGN_OR_RETURN(auto& cpu_opts, options.GetCpuOptions());
    LITERT_RETURN_IF_ERROR(cpu_opts.SetEnableYNNPack(true));
  }

  LITERT_RETURN_IF_ERROR(
      tools::OptionsParserRegistry::GetInstance().RunAllParsers(options));
  LITERT_RETURN_IF_ERROR(ConfigureScopedWeightSource(options));

  LITERT_ASSIGN_OR_RETURN(auto input_shapes, GetInputShapeOverridesFromFlags());
  if (!input_shapes.empty()) {
    const int num_modes = !input_shapes.positional.empty() +
                          !input_shapes.by_tensor.empty() +
                          !input_shapes.by_signature.empty();
    if (num_modes > 1) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Only one of --input_shape, --input_shape_by_tensor "
                        "and --input_shape_by_sig can be set.");
    }
    if (!input_shapes.by_tensor.empty() &&
        !(accelerators & litert::HwAccelerators::kNpu)) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "--input_shape_by_tensor requires --accelerator=npu.");
    }
    LITERT_ASSIGN_OR_RETURN(auto& compiler_opts, options.GetCompilerOptions());
    LITERT_RETURN_IF_ERROR(AddInputShapeOverrides(input_shapes, compiler_opts));
  }
  return options;
}

Expected<void> ResizeInputsFromFlags(CompiledModel& compiled_model,
                                     size_t signature_index) {
  LITERT_ASSIGN_OR_RETURN(auto input_shapes, GetInputShapeOverridesFromFlags());
  if (input_shapes.empty()) {
    return {};
  }
  if (!input_shapes.signature_key.empty()) {
    LITERT_ASSIGN_OR_RETURN(
        size_t target_signature_index,
        compiled_model.GetSignatureIndex(input_shapes.signature_key));
    if (target_signature_index != signature_index) {
      return Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrFormat("--input_shape_sig_key=%s is signature %d, but "
                          "--signature_index is %d.",
                          input_shapes.signature_key, target_signature_index,
                          signature_index));
    }
  } else if (signature_index != 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "--input_shape_sig_key must be set to resize the inputs "
                      "of a signature other than the first one.");
  }

  LITERT_ASSIGN_OR_RETURN(
      auto input_names, compiled_model.GetSignatureInputNames(signature_index));
  if (!input_shapes.positional.empty() &&
      input_shapes.positional.size() != input_names.size()) {
    return Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat("--input_shape has %d shapes, but the signature has "
                        "%d inputs.",
                        input_shapes.positional.size(), input_names.size()));
  }

  auto is_static = [](absl::Span<const int32_t> dims) {
    return std::all_of(dims.begin(), dims.end(),
                       [](int32_t dim) { return dim > 0; });
  };
  for (size_t i = 0; i < input_shapes.positional.size(); ++i) {
    const auto& dims = input_shapes.positional[i];
    if (is_static(dims)) {
      LITERT_RETURN_IF_ERROR(compiled_model.ResizeInputTensorNonStrict(
          signature_index, i, absl::MakeConstSpan(dims)));
    }
  }
  for (const auto& [input_name, dims] : input_shapes.by_signature) {
    if (is_static(dims)) {
      LITERT_RETURN_IF_ERROR(compiled_model.ResizeInputTensorNonStrict(
          signature_index, input_name, absl::MakeConstSpan(dims)));
    }
  }

  for (size_t i = 0; i < input_names.size(); ++i) {
    LITERT_ASSIGN_OR_RETURN(
        auto layout, compiled_model.GetInputTensorLayout(signature_index, i));
    ABSL_LOG(INFO) << "Input " << input_names[i] << " shape: ["
                   << absl::StrJoin(layout.Dimensions(), ",") << "]";
  }
  return {};
}

// Helper function to get the total number of elements in a tensor.
Expected<size_t> GetTotalElements(const TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(auto type, buffer.TensorType());
  const auto& layout = type.Layout();
  size_t total_elements = 1;
  for (size_t d = 0; d < layout.Rank(); ++d) {
    total_elements *= layout.Dimensions()[d];
  }
  return total_elements;
}

// Fills input buffers for a language model with sample data.
Expected<void> FillLanguageModelInputBuffers(
    absl::Span<TensorBuffer> input_buffers) {
  if (input_buffers.size() < 3) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Language model requires at least 3 input tensors.");
  }

  // 1. First tensor: Randomized token IDs with padding.
  auto& token_buffer = input_buffers[0];
  LITERT_ASSIGN_OR_RETURN(const size_t max_length,
                          GetTotalElements(token_buffer));

  // Generate a random sequence length between 1 and max_length.
  absl::BitGen gen;
  // Ensure sequence_length is at least 1.
  size_t sequence_length =
      absl::uniform_int_distribution<size_t>(1, max_length)(gen);

  // Distribution for token IDs in the range [0, 30521].
  absl::uniform_int_distribution<int32_t> token_dist(0, 30521);

  // Initialize with 0s for padding.
  std::vector<int32_t> token_data(max_length, 0);
  for (size_t i = 0; i < sequence_length; ++i) {
    token_data[i] = token_dist(gen);
  }
  LITERT_RETURN_IF_ERROR(
      token_buffer.Write<int32_t>(absl::MakeConstSpan(token_data)));

  // 2. Second tensor: Attention mask (1s for tokens, 0s for padding).
  auto& mask_buffer = input_buffers[1];
  LITERT_ASSIGN_OR_RETURN(const size_t mask_length,
                          GetTotalElements(mask_buffer));
  if (mask_length != max_length) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Token ID and mask tensors must have the same length.");
  }
  std::vector<int32_t> mask_data(max_length, 0);
  // Set 1s for the valid tokens.
  std::fill(mask_data.begin(), mask_data.begin() + sequence_length, 1);
  LITERT_RETURN_IF_ERROR(
      mask_buffer.Write<int32_t>(absl::MakeConstSpan(mask_data)));

  // 3. Third tensor: All zeros.
  auto& third_buffer = input_buffers[2];
  LITERT_ASSIGN_OR_RETURN(const size_t third_length,
                          GetTotalElements(third_buffer));
  std::vector<int32_t> third_data(third_length, 0);
  LITERT_RETURN_IF_ERROR(
      third_buffer.Write<int32_t>(absl::MakeConstSpan(third_data)));

  return {};
}

// Function to print tensor buffer information and data
Expected<void> PrintTensorBuffer(TensorBuffer& buffer,
                                 const std::string& buffer_type, size_t index) {
  LITERT_ASSIGN_OR_RETURN(size_t size, buffer.Size());
  LITERT_ASSIGN_OR_RETURN(auto type, buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(auto buffer_type_enum, buffer.BufferType());

  ABSL_LOG(INFO) << buffer_type << " buffer " << index << ":";
  ABSL_LOG(INFO) << "  Size: " << size << " bytes";
  ABSL_LOG(INFO) << "  ElementType: " << static_cast<int>(type.ElementType());
  ABSL_LOG(INFO) << "  BufferType: " << static_cast<int>(buffer_type_enum);

  // Calculate the total number of elements from dimensions
  const auto& layout = type.Layout();
  size_t total_elements = 1;

  ABSL_LOG(INFO) << "  Dimensions: [";
  for (size_t d = 0; d < layout.Rank(); ++d) {
    ABSL_LOG(INFO) << "    " << layout.Dimensions()[d];
    total_elements *= layout.Dimensions()[d];
  }
  ABSL_LOG(INFO) << "  ]";
  ABSL_LOG(INFO) << "  Total logical elements: " << total_elements;

  if (!absl::GetFlag(FLAGS_compare_numerical)) {
    return {};
  }

  size_t sample_size = absl::GetFlag(FLAGS_sample_size);

  // Handle different data types using the tensor_utils library
  if (type.ElementType() == ElementType::Float32) {
    std::vector<float> data(total_elements);
    LITERT_RETURN_IF_ERROR(buffer.Read<float>(absl::MakeSpan(data)));

    auto stats = tensor_utils::CalculateTensorStats(data, total_elements);
    tensor_utils::PrintTensorStats(stats);

    tensor_utils::PrintTensorSamples(data, total_elements, sample_size);
  } else if (type.ElementType() == ElementType::Int32) {
    std::vector<int32_t> data(total_elements);
    LITERT_RETURN_IF_ERROR(buffer.Read<int32_t>(absl::MakeSpan(data)));

    auto stats = tensor_utils::CalculateTensorStats(data, total_elements);
    tensor_utils::PrintTensorStats(stats);

    tensor_utils::PrintTensorSamples(data, total_elements, sample_size);
  } else {
    // Default to uint8_t for other types
    std::vector<uint8_t> data(total_elements);
    LITERT_RETURN_IF_ERROR(buffer.Read<uint8_t>(absl::MakeSpan(data)));

    auto stats = tensor_utils::CalculateTensorStats(data, total_elements);
    tensor_utils::PrintTensorStats(stats);

    tensor_utils::PrintTensorSamples(data, total_elements, sample_size);
  }

  return {};
}

void LogTimingStats(absl::Span<const uint64_t> timers) {
  ABSL_LOG(INFO) << "First run took " << timers[0] << " microseconds";
  ABSL_LOG(INFO) << "Slowest run took "
                 << *std::max_element(timers.begin(), timers.end())
                 << " microseconds";
  ABSL_LOG(INFO) << "Fastest run took "
                 << *std::min_element(timers.begin(), timers.end())
                 << " microseconds";
  ABSL_LOG(INFO) << "All runs took average "
                 << std::accumulate(timers.begin(), timers.end(), uint64_t{0}) /
                        timers.size()
                 << " microseconds";
}

Expected<uint64_t> RunOnceAndMaybeWriteOutputs(
    CompiledModel& compiled_model, size_t signature_index,
    std::vector<TensorBuffer>& input_buffers,
    std::vector<TensorBuffer>& output_buffers,
    const std::string& result_output_dir) {
  uint64_t start = tflite::profiling::time::NowMicros();
  LITERT_RETURN_IF_ERROR(
      compiled_model.Run(signature_index, input_buffers, output_buffers));
  uint64_t end = tflite::profiling::time::NowMicros();

  if (absl::GetFlag(FLAGS_print_tensors)) {
    for (size_t i = 0; i < output_buffers.size(); ++i) {
      LITERT_RETURN_IF_ERROR(
          PrintTensorBuffer(output_buffers[i], "Output", i));
    }
  }
  if (!result_output_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(result_output_dir, ec);
    if (ec) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   absl::StrFormat("Failed to create output directory %s: %s",
                                   result_output_dir, ec.message()));
    }
    LITERT_RETURN_IF_ERROR(tensor_utils::WriteOutputBuffersToFiles(
        compiled_model, signature_index, output_buffers, result_output_dir));
  }
  return end - start;
}

Expected<void> RunModelWithInputList(
    CompiledModel& compiled_model, size_t signature_index,
    std::vector<TensorBuffer>& input_buffers,
    std::vector<TensorBuffer>& output_buffers,
    const std::string& input_list_path) {
  if (absl::GetFlag(FLAGS_iterations) != 1) {
    ABSL_LOG(WARNING) << "--iterations is ignored when --input_list is set; "
                          "the number of inferences is taken from the "
                          "number of lines in the input list.";
  }
  LITERT_ASSIGN_OR_RETURN(auto sample_file_lists,
                          tensor_utils::ParseInputListFile(input_list_path));

  const std::string output_dir = absl::GetFlag(FLAGS_output_dir);
  std::vector<uint64_t> timers;
  timers.reserve(sample_file_lists.size());
  for (size_t sample_index = 0; sample_index < sample_file_lists.size();
       ++sample_index) {
    LITERT_RETURN_IF_ERROR(tensor_utils::FillInputBuffersFromFileList(
        compiled_model, signature_index, input_buffers,
        absl::MakeConstSpan(sample_file_lists[sample_index]),
        absl::GetFlag(FLAGS_quantize_inputs)));

    if (absl::GetFlag(FLAGS_print_tensors)) {
      for (size_t i = 0; i < input_buffers.size(); ++i) {
        LITERT_RETURN_IF_ERROR(
            PrintTensorBuffer(input_buffers[i], "Input", i));
      }
    }

    const std::string result_output_dir =
        output_dir.empty() ? ""
                           : (std::filesystem::path(output_dir) /
                              absl::StrFormat("Result_%d", sample_index))
                                 .string();
    LITERT_ASSIGN_OR_RETURN(
        uint64_t elapsed,
        RunOnceAndMaybeWriteOutputs(compiled_model, signature_index,
                                    input_buffers, output_buffers,
                                    result_output_dir));
    timers.push_back(elapsed);
  }

  ABSL_LOG(INFO) << "Ran " << timers.size() << " samples from "
                 << input_list_path;
  LogTimingStats(absl::MakeConstSpan(timers));
  return {};
}

Expected<void> RunModel() {
  if (absl::GetFlag(FLAGS_graph).empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Model filename is empty. Use --graph to provide it.");
  }
  const std::string input_dir = absl::GetFlag(FLAGS_input_dir);
  const std::string input_list = absl::GetFlag(FLAGS_input_list);
  if (!input_dir.empty() && !input_list.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--input_dir and --input_list are mutually exclusive.");
  }

  LITERT_ASSIGN_OR_RETURN(auto env, GetEnvironment());
  const std::string model_path = absl::GetFlag(FLAGS_graph);
  ABSL_LOG(INFO) << "Model: " << model_path;

  const size_t requested_signature_index = absl::GetFlag(FLAGS_signature_index);
  std::optional<std::string> selected_signature_key;
  if (absl::GetFlag(FLAGS_load_selected_signature_only)) {
    LITERT_ASSIGN_OR_RETURN(auto model, Model::CreateFromFile(env, model_path));
    if (requested_signature_index >= model.GetNumSignatures()) {
      return Error(
          kLiteRtStatusErrorIndexOOB,
          absl::StrFormat("Signature index %zu is out of range for %zu "
                          "signatures.",
                          requested_signature_index, model.GetNumSignatures()));
    }
    LITERT_ASSIGN_OR_RETURN(auto signature,
                            model.GetSignature(requested_signature_index));
    selected_signature_key = std::string(signature.Key());
    ABSL_LOG(INFO) << "Selected signature: " << *selected_signature_key
                   << " (index " << requested_signature_index << ")";
  }

  LITERT_ASSIGN_OR_RETURN(auto options, GetOptions(selected_signature_key));
  LITERT_ASSIGN_OR_RETURN(auto compiled_model,
                          CompiledModel::Create(env, model_path, options));

  if (absl::GetFlag(FLAGS_gpu_delegation_check_only)) {
    // The model can't be run: only report how it was partitioned.
    //
    // The CPU is always a fallback, so without a GPU accelerator the model is
    // compiled for the CPU alone, which is not what was asked to be checked.
    LITERT_ASSIGN_OR_RETURN(const auto metrics,
                            compiled_model.GetDelegationMetrics());
    const auto gpu = std::find_if(
        metrics.accelerators.begin(), metrics.accelerators.end(),
        [](const CompiledModel::AcceleratorDelegationMetrics& accelerator) {
          return accelerator.hardware_type & kLiteRtHwAcceleratorGpu;
        });
    if (gpu == metrics.accelerators.end()) {
      return Error(kLiteRtStatusErrorNotFound,
                   "No GPU accelerator was applied to the model, so the GPU "
                   "delegation can't be checked.");
    }
    ABSL_LOG(INFO) << gpu->accelerator_name << ": " << gpu->delegated_node_count
                   << " of " << metrics.total_node_count << " ops delegated in "
                   << gpu->partition_count << " partition(s).";
    LITERT_ASSIGN_OR_RETURN(const bool fully_delegated,
                            compiled_model.IsNonCpuFullyAccelerated());
    ABSL_LOG(INFO) << (fully_delegated
                           ? "The model is fully delegated."
                           : "The model is not fully delegated: some ops are "
                             "left to the CPU.");
    return {};
  }

  size_t signature_index = requested_signature_index;
  if (selected_signature_key.has_value()) {
    LITERT_ASSIGN_OR_RETURN(
        signature_index,
        compiled_model.GetSignatureIndex(*selected_signature_key));
  }

  LITERT_RETURN_IF_ERROR(
      ResizeInputsFromFlags(compiled_model, signature_index));

  ABSL_LOG(INFO) << "Prepare input buffers";

  LITERT_ASSIGN_OR_RETURN(auto input_buffers,
                          compiled_model.CreateInputBuffers(signature_index));

  ABSL_LOG(INFO) << "Prepare output buffers";

  LITERT_ASSIGN_OR_RETURN(auto output_buffers,
                          compiled_model.CreateOutputBuffers(signature_index));

  if (!input_list.empty()) {
    LITERT_RETURN_IF_ERROR(RunModelWithInputList(
        compiled_model, signature_index, input_buffers, output_buffers,
        input_list));
    MaybeReportPeakMemoryFootprint();
    ABSL_LOG(INFO) << "Model run completed";
    return {};
  }

  if (!input_dir.empty()) {
    // Use the inputs given by the user.
    LITERT_RETURN_IF_ERROR(tensor_utils::FillInputBuffersWithCustomData(
        compiled_model, signature_index, input_buffers, input_dir,
        absl::GetFlag(FLAGS_quantize_inputs)));
  } else {
    if (absl::GetFlag(FLAGS_quantize_inputs)) {
      ABSL_LOG(WARNING)
          << "--quantize_inputs was specified without --input_dir; ignoring.";
    }
    if (absl::GetFlag(FLAGS_language_model)) {
      // Language model, hard assumption on tensor order here TODO: generalize
      // when we find other examples.
      LITERT_RETURN_IF_ERROR(
          FillLanguageModelInputBuffers(absl::MakeSpan(input_buffers)));
    } else {
      // Non-language model, Fill input buffers with sample data.
      for (size_t i = 0; i < input_buffers.size(); ++i) {
        auto& buffer = input_buffers[i];
        LITERT_RETURN_IF_ERROR(tensor_utils::FillBufferWithRandomData(buffer));
      }
    }
  }

  if (absl::GetFlag(FLAGS_print_tensors)) {
    for (size_t i = 0; i < input_buffers.size(); ++i) {
      LITERT_RETURN_IF_ERROR(PrintTensorBuffer(input_buffers[i], "Input", i));
    }
  }

  const size_t iterations = absl::GetFlag(FLAGS_iterations);
  if (iterations <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "iterations should be large than zero.");
  }

  ABSL_LOG(INFO) << "Run model for " << iterations << " times";
  litert::Expected<void> status;
  std::vector<uint64_t> timers(iterations, 0);
  for (auto& timer : timers) {
    uint64_t start = tflite::profiling::time::NowMicros();
    status = compiled_model.Run(signature_index, input_buffers, output_buffers);
    uint64_t end = tflite::profiling::time::NowMicros();
    timer = end - start;
  }
  LogTimingStats(absl::MakeConstSpan(timers));

  // Print output tensor information and values if requested
  if (absl::GetFlag(FLAGS_print_tensors)) {
    for (size_t i = 0; i < output_buffers.size(); ++i) {
      auto& buffer = output_buffers[i];
      LITERT_RETURN_IF_ERROR(PrintTensorBuffer(buffer, "Output", i));
    }
  }

  // Write output tensors to files if requested.
  std::string output_dir = absl::GetFlag(FLAGS_output_dir);
  if (!output_dir.empty()) {
    LITERT_RETURN_IF_ERROR(tensor_utils::WriteOutputBuffersToFiles(
        compiled_model, signature_index, output_buffers, output_dir));
  }

  MaybeReportPeakMemoryFootprint();

  ABSL_LOG(INFO) << "Model run completed";

  return status;
}

}  // namespace
}  // namespace litert

int main(int argc, char** argv) {
  absl::FlagsUsageConfig usage_config;
  usage_config.contains_help_flags = [](absl::string_view filename) {
    return absl::StrContains(filename, "litert/tools/run_model.cc") ||
           absl::StrContains(filename,
                             "litert/tools/flags/input_shape_flags.cc") ||
           absl::StrContains(filename, "litert/tools/flags/vendors/");
  };
  absl::SetFlagsUsageConfig(usage_config);

  absl::ParseCommandLine(argc, argv);

  auto res = litert::RunModel();
  if (!res) {
    ABSL_LOG(ERROR) << res.Error().Message();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
