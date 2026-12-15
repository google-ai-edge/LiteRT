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

// Python bindings of the StableHLO to TFLite (Converter V2) entry point, and of
// the translations between TFLite flatbuffers and MLIR.

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"  // IWYU pragma: keep
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "litert_compiler/converter_v2_options.h"
#include "litert_compiler/python/flatbuffer_to_mlir.h"
#include "litert_compiler/python/mlir_bytecode_to_tflite.h"

namespace nb = nanobind;

namespace mlir::litert_compiler {
namespace {

// Converts the slim model in `model_dir` (see `LoadSlimModel`) to a TFLite
// flatbuffer written to `output_file_path`.
void Convert(const std::string& model_dir, const std::string& output_file_path,
             bool unfold_batchmatmul,
             bool fold_fp16_casts_into_fully_connected, bool enable_x64,
             bool enable_debug, const std::string& debug_dir,
             const std::string& ir_dump_dir,
             const std::string& ir_dump_pass_regex,
             const std::string& ir_dump_func_regex, bool enable_timing,
             const std::string& print_ir_before,
             const std::string& print_ir_after, bool print_ir_module_scope,
             std::optional<int64_t> elide_elementsattrs_if_larger,
             bool log_rss, std::optional<nb::dict> metadata,
             bool inline_buffers, bool tf_tensor_names,
             bool enable_int8_input_float_output) {
  if (model_dir.empty()) throw nb::value_error("model_dir is empty.");
  if (output_file_path.empty()) {
    throw nb::value_error("output_file_path is empty.");
  }
  ::litert_compiler::ConverterV2Options parsed;
  parsed.unfold_batchmatmul = unfold_batchmatmul;
  parsed.fold_fp16_casts_into_fully_connected =
      fold_fp16_casts_into_fully_connected;
  parsed.enable_x64 = enable_x64;
  parsed.enable_debug = enable_debug;
  parsed.debug_dir = debug_dir;
  parsed.debug_options.ir_dump_dir = ir_dump_dir;
  parsed.debug_options.ir_dump_pass_regex = ir_dump_pass_regex;
  parsed.debug_options.ir_dump_func_regex = ir_dump_func_regex;
  parsed.debug_options.enable_timing = enable_timing;
  parsed.debug_options.print_ir_before = print_ir_before;
  parsed.debug_options.print_ir_after = print_ir_after;
  parsed.debug_options.print_ir_module_scope = print_ir_module_scope;
  parsed.debug_options.elide_elementsattrs_if_larger =
      elide_elementsattrs_if_larger;
  parsed.debug_options.log_rss = log_rss;
  if (metadata.has_value()) {
    for (auto [key, value] : *metadata) {
      if (!nb::isinstance<nb::str>(key)) {
        throw nb::type_error("metadata keys must be str.");
      }
      std::string name = nb::cast<std::string>(key);
      if (nb::isinstance<nb::bytes>(value)) {
        auto b = nb::borrow<nb::bytes>(value);
        parsed.metadata.emplace(
            std::move(name),
            std::string(static_cast<const char*>(b.data()), b.size()));
      } else if (nb::isinstance<nb::str>(value)) {
        parsed.metadata.emplace(std::move(name), nb::cast<std::string>(value));
      } else {
        throw nb::type_error("metadata values must be bytes or str.");
      }
    }
  }
  parsed.inline_buffers = inline_buffers;
  parsed.tf_tensor_names = tf_tensor_names;
  parsed.enable_int8_input_float_output = enable_int8_input_float_output;
  absl::Status status;
  {
    // Other Python threads may run during the conversion, but conversions
    // are serialized.
    nb::gil_scoped_release release;
    static absl::NoDestructor<absl::Mutex> mu;
    absl::MutexLock lock(mu.get());
    status = ConvertMlirBytecodeToTFLite(parsed, model_dir, output_file_path);
  }
  if (!status.ok()) throw std::runtime_error(status.ToString());
}

// Translates the TFLite model `flatbuffer` to MLIR. Returns bytecode (bytes) if
// `bytecode` is true, and textual IR (str) otherwise.
nb::object FlatbufferToMlirPy(
    nb::bytes flatbuffer, bool bytecode,
    std::optional<int64_t> elide_elements_attrs_if_larger,
    bool enable_debug_info, bool pretty_debug_info, bool print_generic_op_form,
    bool use_local_scope) {
  MlirPrintOptions print_options;
  print_options.elide_elements_attrs_if_larger = elide_elements_attrs_if_larger;
  print_options.enable_debug_info = enable_debug_info;
  print_options.pretty_debug_info = pretty_debug_info;
  print_options.print_generic_op_form = print_generic_op_form;
  print_options.use_local_scope = use_local_scope;
  absl::StatusOr<std::string> mlir;
  {
    nb::gil_scoped_release release;
    mlir = FlatbufferToMlir(
        absl::string_view(static_cast<const char*>(flatbuffer.data()),
                          flatbuffer.size()),
        bytecode, print_options);
  }
  if (!mlir.ok()) throw std::runtime_error(mlir.status().ToString());
  if (bytecode) return nb::bytes(mlir->data(), mlir->size());
  return nb::str(mlir->data(), mlir->size());
}

// Translates `mlir`, an MLIR module as textual IR (str) or bytecode (bytes), to
// a TFLite model.
nb::bytes MlirToFlatbufferPy(nb::handle mlir) {
  absl::string_view input;
  if (nb::isinstance<nb::bytes>(mlir)) {
    auto bytes = nb::borrow<nb::bytes>(mlir);
    input =
        absl::string_view(static_cast<const char*>(bytes.data()), bytes.size());
  } else if (nb::isinstance<nb::str>(mlir)) {
    Py_ssize_t size;
    const char* data = PyUnicode_AsUTF8AndSize(mlir.ptr(), &size);
    if (data == nullptr) throw nb::python_error();
    input = absl::string_view(data, size);
  } else {
    throw nb::type_error("mlir must be str (textual IR) or bytes (bytecode).");
  }
  absl::StatusOr<std::string> flatbuffer;
  {
    // `input` points into `mlir`, which the caller keeps alive.
    nb::gil_scoped_release release;
    flatbuffer = MlirToFlatbuffer(input);
  }
  if (!flatbuffer.ok()) {
    throw std::runtime_error(flatbuffer.status().ToString());
  }
  return nb::bytes(flatbuffer->data(), flatbuffer->size());
}

}  // namespace

NB_MODULE(_litert_compiler, m) {
  m.doc() = "LiteRT compiler: StableHLO to TFLite conversion.";
  const ::litert_compiler::ConverterV2Options defaults;
  m.def(
      "convert", &Convert, nb::arg("model_dir"), nb::arg("output_file_path"),
      nb::kw_only(),
      nb::arg("unfold_batchmatmul") = defaults.unfold_batchmatmul,
      nb::arg("fold_fp16_casts_into_fully_connected") =
          defaults.fold_fp16_casts_into_fully_connected,
      nb::arg("enable_x64") = defaults.enable_x64,
      nb::arg("enable_debug") = defaults.enable_debug,
      nb::arg("debug_dir") = defaults.debug_dir,
      nb::arg("ir_dump_dir") = defaults.debug_options.ir_dump_dir,
      nb::arg("ir_dump_pass_regex") = defaults.debug_options.ir_dump_pass_regex,
      nb::arg("ir_dump_func_regex") = defaults.debug_options.ir_dump_func_regex,
      nb::arg("enable_timing") = defaults.debug_options.enable_timing,
      nb::arg("print_ir_before") = defaults.debug_options.print_ir_before,
      nb::arg("print_ir_after") = defaults.debug_options.print_ir_after,
      nb::arg("print_ir_module_scope") =
          defaults.debug_options.print_ir_module_scope,
      nb::arg("elide_elementsattrs_if_larger") =
          defaults.debug_options.elide_elementsattrs_if_larger,
      nb::arg("log_rss") = defaults.debug_options.log_rss,
      nb::arg("metadata") = nb::none(),
      nb::arg("inline_buffers") = defaults.inline_buffers,
      nb::arg("tf_tensor_names") = defaults.tf_tensor_names,
      nb::arg("enable_int8_input_float_output") =
          defaults.enable_int8_input_float_output,
      "Converts the slim model in `model_dir` to a TFLite flatbuffer at "
      "`output_file_path`.");
  m.def("flatbuffer_to_mlir", &FlatbufferToMlirPy, nb::arg("flatbuffer"),
        nb::arg("bytecode") = false,
        nb::arg("elide_elements_attrs_if_larger") = nb::none(),
        nb::arg("enable_debug_info") = false,
        nb::arg("pretty_debug_info") = false,
        nb::arg("print_generic_op_form") = false,
        nb::arg("use_local_scope") = false,
        "Translates the TFLite model `flatbuffer` (bytes) to MLIR: bytecode "
        "(bytes) if `bytecode` is true, and textual IR (str) otherwise.");
  m.def("mlir_to_flatbuffer", &MlirToFlatbufferPy, nb::arg("mlir"),
        "Translates an MLIR module, as textual IR (str) or bytecode (bytes), "
        "to a TFLite model (bytes).");
}

}  // namespace mlir::litert_compiler
