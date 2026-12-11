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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>  // NOLINT
#include <unordered_set>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/frontend/tensorflow_lite/frontend.hpp"
#include "openvino/frontend/tensorflow_lite/graph_iterator.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/openvino.hpp"  // NOLINT
#include "openvino/pass/manager.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/options/litert_intel_openvino_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_opaque_options_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_intel_openvino_options.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/intel_openvino/bytecode_header.h"
#include "litert/vendors/intel_openvino/compiler/alias_shared_constants.h"
#include "litert/vendors/intel_openvino/compiler/encoded_weights_store.h"
#include "litert/vendors/intel_openvino/compiler/global_graph.h"
#include "litert/vendors/intel_openvino/compiler/graph_iterator.h"
#include "litert/vendors/intel_openvino/compiler/npudsl_compiler.h"
#include "litert/vendors/intel_openvino/compiler/openvino_compile_context.h"
#include "litert/vendors/intel_openvino/compiler/openvino_soc_config.h"
#include "litert/vendors/intel_openvino/compiler/weight_bank.h"
#include "litert/vendors/intel_openvino/compiler/weights_to_parameters.h"
#include "litert/vendors/intel_openvino/openvino_version_info.h"

namespace {

constexpr char kPluginManufacturer[] = "IntelOpenVINO";

constexpr LiteRtOpCode kSupportedOps[] = {
    kLiteRtOpCodeTflConv2d,
    kLiteRtOpCodeTflDepthwiseConv2d,
    kLiteRtOpCodeTflSplit,
    kLiteRtOpCodeTflFullyConnected,
    kLiteRtOpCodeTflAdd,
    kLiteRtOpCodeTflReshape,
    kLiteRtOpCodeTflMean,
    kLiteRtOpCodeTflResizeBilinear,
    kLiteRtOpCodeTflResizeNearestNeighbor,
    kLiteRtOpCodeTflConcatenation,
    kLiteRtOpCodeTflMaxPool2d,
    kLiteRtOpCodeTflAveragePool2d,
    kLiteRtOpCodeTflMul,
    kLiteRtOpCodeTflTransposeConv,
    kLiteRtOpCodeTflSoftmax,
    kLiteRtOpCodeTflMirrorPad,
    kLiteRtOpCodeTflStridedSlice,
    kLiteRtOpCodeTflDepthToSpace,
    kLiteRtOpCodeTflGather,
    kLiteRtOpCodeTflBatchMatmul,
    kLiteRtOpCodeTflLeakyRelu,
    kLiteRtOpCodeTflPack,
    kLiteRtOpCodeTflCast,
    kLiteRtOpCodeTflDiv,
    kLiteRtOpCodeTflCumsum,
    kLiteRtOpCodeTflSub,
    kLiteRtOpCodeTflGelu,
    kLiteRtOpCodeTflGatherNd,
    kLiteRtOpCodeTflSum,
    kLiteRtOpCodeTflReduceMax,
    kLiteRtOpCodeTflEmbeddingLookup,
    kLiteRtOpCodeTflConv3d,
    kLiteRtOpCodeTflArgMax,
    kLiteRtOpCodeTflOneHot,
    kLiteRtOpCodeTflUnpack,
    kLiteRtOpCodeTflReduceAll,
    kLiteRtOpCodeTflReduceAny,
    kLiteRtOpCodeShloComposite,
    // These ops donot call get_attribute
    kLiteRtOpCodeTflDequantize,
    kLiteRtOpCodeTflLogistic,
    kLiteRtOpCodeTflRelu,
    kLiteRtOpCodeTflTanh,
    kLiteRtOpCodeTflPad,
    kLiteRtOpCodeTflTranspose,
    kLiteRtOpCodeTflSlice,
    kLiteRtOpCodeTflQuantize,
    kLiteRtOpCodeTflRange,
    kLiteRtOpCodeTflBroadcastTo,
    kLiteRtOpCodeTflPadv2,
    kLiteRtOpCodeTflEqual,
    kLiteRtOpCodeTflNotEqual,
    kLiteRtOpCodeTflExp,
    kLiteRtOpCodeTflReverseV2,
    kLiteRtOpCodeTflMaximum,
    kLiteRtOpCodeTflLogicalOr,
    kLiteRtOpCodeTflExpandDims,
    kLiteRtOpCodeTflLog,
    kLiteRtOpCodeTflSin,
    kLiteRtOpCodeTflPow,
    kLiteRtOpCodeTflFloorDiv,
    kLiteRtOpCodeTflCos,
    kLiteRtOpCodeTflMinimum,
    kLiteRtOpCodeTflSquaredDifference,
    kLiteRtOpCodeTflRsqrt,
    kLiteRtOpCodeTflAbs,
    kLiteRtOpCodeTflLess,
    kLiteRtOpCodeTflSelect,
    kLiteRtOpCodeTflSelectV2,
    kLiteRtOpCodeTflHardSwish,
    kLiteRtOpCodeTflPrelu,
    kLiteRtOpCodeTflSqrt,
    kLiteRtOpCodeTflGreaterEqual,
    kLiteRtOpCodeTflLessEqual,
    kLiteRtOpCodeTflLogicalAnd,
    kLiteRtOpCodeTflLogicalNot,
    kLiteRtOpCodeTflL2Normalization,
    kLiteRtOpCodeTflGreater,
    kLiteRtOpCodeTflRelu0To1,
    kLiteRtOpCodeTflSquare,
    kLiteRtOpCodeTflFloorMod,
    kLiteRtOpCodeTflSign,
    kLiteRtOpCodeTflTile,
    // TOPK_V2 only calls get_attribute for index_type/sorted, both defaulted.
    // Support is gated on a constant K (see IsOpSupported).
    kLiteRtOpCodeTflTopkV2,
};
// clang format on

// When exporting a model via the OpenVINO, standard string streams might
// encounter a 32-bit std::streamsize limitation on specific platforms, which
// restricts model export capacity. This custom output stream buffer bypasses
// that limitation, enabling support for larger models.
class CustomOStreamBuf : public std::streambuf {
 public:
  CustomOStreamBuf() : pos_(0) {}
  std::string drain_str() { return std::move(target_); }

 protected:
  std::streamsize xsputn(const char* s, std::streamsize n) override {
    if (n <= 0) {
      return 0;
    }
    const size_t write_size = static_cast<size_t>(n);
    if (write_size > target_.size() - pos_) {
      target_.resize(pos_ + write_size);
    }
    std::memcpy(&target_[pos_], s, write_size);
    pos_ += write_size;
    return n;
  }
  int_type overflow(int_type ch) override {
    if (ch != traits_type::eof()) {
      char c = static_cast<char>(ch);
      if (pos_ >= target_.size()) {
        target_.push_back(c);
      } else {
        target_[pos_] = c;
      }
      ++pos_;
      return ch;
    }
    return traits_type::eof();
  }

  pos_type seekoff(off_type off, std::ios_base::seekdir dir,
                   std::ios_base::openmode which) override {
    // This buffer is output-only; reject seeks for other directions.
    if (!(which & std::ios_base::out)) {
      return pos_type(off_type(-1));
    }

    if (target_.size() >
        static_cast<size_t>(std::numeric_limits<off_type>::max())) {
      return pos_type(off_type(-1));
    }

    off_type base_pos = 0;
    switch (dir) {
      case std::ios_base::beg:
        base_pos = 0;
        break;
      case std::ios_base::cur:
        if (pos_ > static_cast<size_t>(std::numeric_limits<off_type>::max())) {
          return pos_type(off_type(-1));
        }
        base_pos = static_cast<off_type>(pos_);
        break;
      case std::ios_base::end:
        base_pos = static_cast<off_type>(target_.size());
        break;
      default:
        return pos_type(off_type(-1));
    }

    // Guard against signed overflow when computing base_pos + off.
    if ((off > 0 && base_pos > std::numeric_limits<off_type>::max() - off) ||
        (off < 0 && base_pos < std::numeric_limits<off_type>::min() - off)) {
      return pos_type(off_type(-1));
    }

    const off_type new_pos = base_pos + off;
    // Keep position within [0, target_.size()] for valid write seeks.
    if (new_pos < 0 || static_cast<size_t>(new_pos) > target_.size()) {
      return pos_type(off_type(-1));
    }

    pos_ = static_cast<size_t>(new_pos);
    return pos_type(pos_);
  }

  pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
    return seekoff(off_type(pos), std::ios_base::beg, which);
  }

 private:
  std::string target_;
  size_t pos_;
};

// Role label for dump file names (e.g. "prefill_1024", "decode", "vision"),
// guessed from the signature-style prefix of the partition's tensor names.
// The plugin is not given the signature or model name; empty if none matches.
std::string PartitionRoleLabel(const litert::compiler::Subgraph& subgraph) {
  static constexpr std::pair<absl::string_view, absl::string_view> kRoles[] = {
      {"prefill", "prefill"},  {"decode", "decode"}, {"vision", "vision"},
      {"image", "vision"},     {"pixel", "vision"},  {"audio", "audio"},
      {"spectrogram", "audio"}};
  std::vector<litert::compiler::Tensor> tensors = subgraph.Inputs();
  for (auto& output : subgraph.Outputs()) tensors.push_back(output);
  for (const auto& tensor : tensors) {
    const std::string name = absl::AsciiStrToLower(tensor.Name());
    for (const auto& [prefix, label] : kRoles) {
      if (!absl::StartsWith(name, prefix)) continue;
      std::string role(label);
      // Keep a trailing size such as the "1024" in "prefill_1024_input_pos".
      absl::string_view rest = absl::string_view(name).substr(prefix.size());
      if (absl::ConsumePrefix(&rest, "_")) {
        size_t digits = 0;
        while (digits < rest.size() && absl::ascii_isdigit(rest[digits])) {
          ++digits;
        }
        if (digits > 0 && (digits == rest.size() || rest[digits] == '_')) {
          absl::StrAppend(&role, "_", rest.substr(0, digits));
        }
      }
      return role;
    }
  }
  return "";
}

// Debug dump of |model| as |dir|/|name|.xml/.bin. Never throws; returns false
// (after logging the cause) if the dump could not be written.
bool DumpOvIr(const std::shared_ptr<ov::Model>& model, const std::string& dir,
              const std::string& name, int partition_idx) {
  // Plain strings and caller-owned streams keep std::filesystem::path from
  // crossing the plugin/OpenVINO shared-library boundary.
  const std::string xml_path = absl::StrCat(dir, "/", name, ".xml");
  const std::string bin_path = absl::StrCat(dir, "/", name, ".bin");
  try {
    std::ofstream xml_file(xml_path);
    std::ofstream bin_file(bin_path, std::ios::binary);
    if (!xml_file || !bin_file) {
      LITERT_LOG(LITERT_ERROR,
                 "Failed to open OV IR dump files '%s' / '%s' for partition "
                 "%d",
                 xml_path.c_str(), bin_path.c_str(), partition_idx);
      return false;
    }
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::Serialize>(xml_file, bin_file);
    manager.run_passes(model);
    xml_file.close();
    bin_file.close();
    if (xml_file.fail() || bin_file.fail()) {
      LITERT_LOG(LITERT_ERROR,
                 "Failed to write OV IR dump for partition %d to %s",
                 partition_idx, xml_path.c_str());
      return false;
    }
    LITERT_LOG(LITERT_INFO, "Dumped OV IR for partition %d to %s",
               partition_idx, xml_path.c_str());
    return true;
  } catch (const std::exception& e) {
    LITERT_LOG(LITERT_ERROR, "Failed to dump OV IR for partition %d: %s",
               partition_idx, e.what());
  } catch (...) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to dump OV IR for partition %d: unknown exception",
               partition_idx);
  }
  return false;
}

}  // namespace

LiteRtStatus LiteRtGetCompilerPluginVersion(LiteRtApiVersion* api_version) {
  if (api_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  api_version->major = LITERT_API_VERSION_MAJOR;
  api_version->minor = LITERT_API_VERSION_MINOR;
  api_version->patch = LITERT_API_VERSION_PATCH;
  return kLiteRtStatusOk;
}

const char* LiteRtGetCompilerPluginSocManufacturer() {
  return kPluginManufacturer;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtHwAccelerators* supported_hardware) {
  if (!compiler_plugin || !supported_hardware) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *supported_hardware = kLiteRtHwAcceleratorNpu;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtParamIndex* num_supported_soc_models) {
  if (compiler_plugin == nullptr || num_supported_soc_models == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_supported_soc_models = litert::openvino::GetNumSocModels();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (compiler_plugin == nullptr ||
      soc_model_idx >= litert::openvino::GetNumSocModels() ||
      soc_model_name == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *soc_model_name = litert::openvino::GetSocModelName(soc_model_idx);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (compiler_plugin == nullptr || sdk_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  static const auto* const openvino_version_str =
      new std::string(litert::openvino::GetOpenVINOVersionString());
  *sdk_version = openvino_version_str->c_str();
  return kLiteRtStatusOk;
}

// Compiled Result Definition
/// \brief Define storage of compiled result object for OV compiler plugin
struct LiteRtCompiledResultT {
  std::vector<std::string> byte_code;
  std::vector<std::string> graph_names;
};

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  const char* raw_data_ptr = compiled_result->byte_code[byte_code_idx].data();
  *byte_code = static_cast<void*>(const_cast<char*>(raw_data_ptr));
  *byte_code_size = compiled_result->byte_code[byte_code_idx].length();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultCallInfo(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex call_idx,
    const void** call_info, size_t* call_info_size,
    LiteRtParamIndex* byte_code_idx) {
  if (call_idx >= compiled_result->graph_names.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }

  auto& graph_name = compiled_result->graph_names[call_idx];
  *call_info = graph_name.data();
  *call_info_size = graph_name.size();
  // Weight-sharing (GlobalGraph) aggregates all partitions into a single
  // container stored once in byte_code[0]; every call reads that same blob and
  // selects its own subgraph inside the dispatcher (by graph_name). Non-shared
  // builds keep one bytecode module per partition (idx == call_idx).
  *byte_code_idx = (compiled_result->byte_code.size() == 1 &&
                    compiled_result->graph_names.size() > 1)
                       ? 0
                       : call_idx;

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompiledResultCalls(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_calls) {
  *num_calls = compiled_result->graph_names.size();
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompiledResult(LiteRtCompiledResult compiled_result) {
  delete compiled_result;
}

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (!compiled_result || !num_byte_code) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_byte_code = compiled_result->byte_code.size();
  return kLiteRtStatusOk;
}

// Plugin Definition
/// \brief Define Compiler plugin APIs
class LiteRtCompilerPluginT {
 public:
  using IntelOpenVinoOptions = ::litert::intel_openvino::IntelOpenVinoOptions;

  LiteRtCompilerPluginT(const LiteRtCompilerContext* ctx,
                        LiteRtEnvironmentOptions env, LiteRtOptions options)
      : ctx_(ctx) {
    if (options == nullptr) return;
    compiler_opts_ = litert::internal::OptionsWrapper(
        litert::internal::ContextWrapper(ctx), options, litert::OwnHandle::kNo);
    auto opaques_status = compiler_opts_->GetOpaqueOptions();
    if (!opaques_status) return;

    auto target_opq_status = opaques_status->FindOpaqueOptions(
        LrtGetIntelOpenVinoOptionsIdentifier());
    if (target_opq_status) {
      const char* payload = static_cast<const char*>(target_opq_status.Value());
      LrtIntelOpenVinoOptions raw_options = nullptr;
      if (LrtCreateIntelOpenVinoOptionsFromToml(payload, &raw_options) ==
          kLiteRtStatusOk) {
        intel_openvino_opts_ =
            IntelOpenVinoOptions::CreateFromOwnedHandle(raw_options);
      }
    }
  }

  const ::litert::Expected<IntelOpenVinoOptions>& GetIntelOpenVinoOptions()
      const {
    return intel_openvino_opts_;
  }

  const ::litert::Expected<litert::internal::OpaqueOptionsWrapper>&
  GetOpaqueOptions() const {
    return opq_;
  }

 public:
  const LiteRtCompilerContext* ctx() const { return ctx_; }

 private:
  const LiteRtCompilerContext* ctx_;
  litert::Expected<litert::internal::OptionsWrapper> compiler_opts_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null options");
  litert::Expected<litert::internal::OpaqueOptionsWrapper> opq_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null opaque options");
  litert::Expected<IntelOpenVinoOptions> intel_openvino_opts_ = litert::Error(
      kLiteRtStatusErrorInvalidArgument, "Null Intel OpenVINO options");
};

LiteRtStatus LiteRtCreateCompilerPlugin(
    const LiteRtCompilerContext* compiler_context,
    LiteRtCompilerPlugin* compiler_plugin, LiteRtEnvironmentOptions env,
    LiteRtOptions options) {
  LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(), LITERT_INFO);
  LiteRtPropagateMinLoggerSeverityWithCompilerContext(compiler_context, env);
  auto* plugin = new LiteRtCompilerPluginT(compiler_context, env, options);
  *compiler_plugin = plugin;
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin compiler_plugin) {
  delete compiler_plugin;
}

bool IsOpSupported(const litert::compiler::Op& op) {
  // TOPK_V2 is only NPU-safe when K (input 1) is a compile-time constant.
  // A runtime K leaves the sorted-axis dimension dynamic (OpenVINO TopK shape
  // inference yields [0, dim]), which NPU compilation rejects.  Fall back to
  // CPU in that case by reporting the op as unsupported.
  if (op.Code() == kLiteRtOpCodeTflTopkV2) {
    const auto inputs = op.Inputs();
    if (inputs.size() < 2 || !inputs[1].HasWeights()) {
      LITERT_LOG(LITERT_INFO,
                 "TOPK_V2 with non-constant K is not supported on NPU; "
                 "leaving op on CPU.");
      return false;
    }
    return true;
  }
  for (const auto& supportedOp : kSupportedOps) {
    if (op.Code() == supportedOp) return true;
  }
  return false;
}

bool IsCompositeOpSupported(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeShloComposite) {
    return true;
  }

  const char* composite_op_name = nullptr;
  if (op.ctx() == nullptr || op.ctx()->get_shlo_composite_op_name == nullptr) {
    return false;
  }
  if (op.ctx()->get_shlo_composite_op_name(op.Get(), &composite_op_name) !=
          kLiteRtStatusOk ||
      composite_op_name == nullptr) {
    return false;
  }

  return std::string_view(composite_op_name) ==
         std::string_view(litert::compiler::CompositeOptions::kRmsNorm.data(),
                          litert::compiler::CompositeOptions::kRmsNorm.size());
}

LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin compiler_plugin,
                                           const char* soc_model,
                                           LiteRtSubgraph subgraph,
                                           LiteRtOpList selected_ops) {
  litert::compiler::Subgraph graph(compiler_plugin->ctx(), subgraph);

  // When NPUDSL_MODELS is set and this is an LLM prefill/decode subgraph,
  // outline the entire subgraph as one DISPATCH_OP for the NPU DSL runtime.
  LiteRtStatus npudsl_status = kLiteRtStatusOk;
  if (litert::openvino::npudsl::TryPartition(graph, selected_ops,
                                             &npudsl_status)) {
    return npudsl_status;
  }

  // Check if any subgraph input has dims.size() >= 6.
  auto subgraph_inputs = graph.Inputs();
  for (size_t i = 0; i < subgraph_inputs.size(); ++i) {
    auto ranked_type = subgraph_inputs[i].RankedTensorType();
    if (ranked_type.HasValue()) {
      auto dims = ranked_type.Value().Layout().Dimensions();
      if (dims.size() >= 6) {
        LITERT_LOG(LITERT_WARNING,
                   "Model not supported: subgraph input %zu has %zu dimensions "
                   "(>= 6), skipping partitioning.",
                   i, dims.size());
        return kLiteRtStatusErrorUnsupported;
      }
    }
  }

  // TODO(rjasuja): Enhance implementation for Partition() call
  for (const auto& op : graph.Ops()) {
    if (!IsOpSupported(op) || !IsCompositeOpSupported(op)) {
      LITERT_LOG(LITERT_INFO, "op type %d is not supported", op.Code());
      continue;
    }
    LITERT_RETURN_IF_ERROR(op.ctx()->push_op(selected_ops, op.Get(), 0));
  }

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  try {
    litert::compiler::Model model(compiler_plugin->ctx(), partitions);
    const auto num_partitions = model.NumSubgraphs();

    auto result = std::make_unique<LiteRtCompiledResultT>();
    LiteRtStatus npudsl_status = kLiteRtStatusOk;
    if (litert::openvino::npudsl::TryCompile(model, &result->byte_code,
                                             &result->graph_names,
                                             &npudsl_status)) {
      if (npudsl_status != kLiteRtStatusOk) return npudsl_status;
      *compiled_result = result.release();
      return kLiteRtStatusOk;
    }

    result->byte_code.resize(num_partitions);
    result->graph_names.resize(num_partitions);
    auto tflite_fe =
        std::make_shared<ov::frontend::tensorflow_lite::FrontEnd>();

    bool enable_weight_sharing = true;
    std::string dump_ovir_dir;
    if (const auto& options = compiler_plugin->GetIntelOpenVinoOptions();
        options.HasValue()) {
      enable_weight_sharing = options.Value().GetEnableWeightSharing();
      dump_ovir_dir = options.Value().GetDumpOvirDir();
    }
    if (!dump_ovir_dir.empty()) {
      LITERT_LOG(LITERT_WARNING,
                 "OV IR dump enabled: full model weights will be written "
                 "unencrypted to '%s'",
                 dump_ovir_dir.c_str());
      std::error_code ec;
      std::filesystem::create_directories(dump_ovir_dir, ec);
      if (ec) {
        LITERT_LOG(LITERT_ERROR,
                   "Aborting compilation: failed to create OV IR dump dir "
                   "'%s': %s",
                   dump_ovir_dir.c_str(), ec.message().c_str());
        return kLiteRtStatusErrorCompilation;
      }
    }

    // Cross-partition weight sharing: all partitions' distinct weights are
    // deduplicated by LiteRt BufferId into one OpenVinoGlobalGraph container
    // (shared buffer pool + per-subgraph {payload, const_map, device}). The
    // same serialized blob is returned for every partition; the dispatcher
    // selects its subgraph and resolves the subgraph's weights against the
    // shared pool.
    //
    // Enabled only when EVERY partition targets the SAME shareable backend (all
    // GPU or all NPU); mixed devices or a non-shareable backend (CPU) fall back
    // to standalone baked-weights bytecode. Decided up front so the container
    // is all-or-nothing. |share_device| records the common target. Requires > 1
    // partition, since this deduplicates weights ACROSS partitions.
    bool share_weights = num_partitions > 1 && enable_weight_sharing;
    std::string share_device;
    for (int p = 0; p < num_partitions && share_weights; ++p) {
      LITERT_ASSIGN_OR_RETURN(
          litert::openvino::OpenVinoCompileContext probe,
          litert::openvino::OpenVinoCompileContext::Create(
              compiler_plugin->GetIntelOpenVinoOptions(), p));
      const std::string& dev = probe.Device();
      if (dev != "GPU" && dev != "NPU") {
        share_weights = false;  // only GPU and NPU support shared dispatch
      } else if (share_device.empty()) {
        share_device = dev;  // first partition sets the required common device
      } else if (dev != share_device) {
        share_weights = false;  // heterogeneous devices: don't half-share
      }
    }
    const bool share_npu = share_weights && share_device == "NPU";

    litert::openvino::EncodedWeightStore encoded_weights;
    litert::openvino::WeightBank weight_bank(share_npu ? &encoded_weights
                                                       : nullptr);
    litert::openvino::OpenVinoGlobalGraph global_graph;
    // Authoritative BufferId -> byte offset in the contiguous pool, built in
    // the SAME ascending-id order Serialize() lays out, so a Constant's WLCA
    // bin_offset equals its position in the temp file staged at dispatch.
    std::map<int32_t, size_t> pool_offset_of;
    // Content-derived NPUW weights-bank name for the NPU shared path (stays
    // empty for the GPU path / non-shared compiles).
    // ConfigureForNpuWeightSharing bakes this into the blob; it MUST be unique
    // per distinct weight pool or NPUW's global, name-keyed BankManager
    // collides across models at import.
    std::string npu_weights_bank_name;

    // Phase 1: build the shared pool. On the NPU path every partition is also
    // converted and optimized once to learn which constants survive
    // optimization; those graphs are then dropped, keeping only their
    // deduplicated bytes and live names.
    if (share_weights) {
      std::unordered_set<std::string> live_names;
      for (int p = 0; p < num_partitions; ++p) {
        auto subgraph = model.Subgraph(p);
        if (!subgraph.HasValue()) {
          LITERT_LOG(LITERT_ERROR, "Failed to retrieve Subgraph");
          return kLiteRtStatusErrorCompilation;
        }
        // NPU stores int2 weights in the pool as the same u2 bytes the frontend
        // feeds OpenVINO, so they stay byte-identical to the compiled constants
        // and remain shareable.
        LITERT_RETURN_IF_ERROR(weight_bank.AddSubgraph(subgraph.Value()));

        // Only the NPU path needs the optimized graph here, to harvest the
        // Constants MoE lowering synthesizes (they don't exist before
        // OptimizeModel) and to learn which ones they superseded. The GPU
        // path resolves every weight by name out of AddSubgraph alone and
        // never prunes, so building the graph twice would be pure cost.
        if (!share_npu) continue;

        LITERT_ASSIGN_OR_RETURN(
            litert::openvino::OpenVinoCompileContext context,
            litert::openvino::OpenVinoCompileContext::Create(
                compiler_plugin->GetIntelOpenVinoOptions(), p));
        LITERT_RETURN_IF_ERROR(context.ConfigureForSoc(soc_model));

        std::shared_ptr<ov::frontend::tensorflow_lite::GraphIterator>
            graph_delegate =
                std::make_shared<litert::openvino::GraphIteratorDelegate>(
                    compiler_plugin->ctx(), &subgraph.Value(),
                    context.Device(), share_npu ? &encoded_weights : nullptr);
        auto input_model = tflite_fe->load(graph_delegate);
        auto ov_model = tflite_fe->convert(input_model);
        context.OptimizeModel(ov_model);
        litert::openvino::HarvestSharedConstants(ov_model, weight_bank,
                                                 live_names);
      }

      LITERT_LOG(LITERT_INFO, "Weight sharing (%s): building shared pool",
                 share_device.c_str());

      // Assembles the final pool: ascending BufferId order (the layout
      // Serialize() requires), pruning buffers no partition references
      // anymore on the NPU path (see BuildPool).
      const litert::openvino::PoolLayout layout = litert::openvino::BuildPool(
          live_names, weight_bank, /*prune_dead=*/share_npu);
      pool_offset_of = layout.OffsetMap();
      global_graph.buffers.reserve(layout.buffers.size());
      for (const auto& entry : layout.buffers) {
        global_graph.buffers.push_back({static_cast<uint32_t>(entry.buffer_id),
                                        entry.pool_offset, entry.bytes});
      }
      npu_weights_bank_name = layout.WeightsBankName();
    }

    // Phase 2: rebuild each partition, alias its weights against the now-final
    // pool, then compile and export it. Rebuilding costs a second
    // load+convert+optimize, but keeping Phase 1's graphs alive would make peak
    // memory scale with the partition count. Both phases must therefore produce
    // the same graph, and so the same BufferIds.
    ov::Core core;
    for (int partition_idx = 0; partition_idx < num_partitions;
         ++partition_idx) {
      // Build a per-partition compile context.  This honours any per-graph
      // backend / configs overrides specified on the options.
      LITERT_ASSIGN_OR_RETURN(
          litert::openvino::OpenVinoCompileContext context,
          litert::openvino::OpenVinoCompileContext::Create(
              compiler_plugin->GetIntelOpenVinoOptions(), partition_idx));
      LITERT_RETURN_IF_ERROR(context.ConfigureForSoc(soc_model));

      auto graph_name = absl::StrCat("Partition_", partition_idx);
      litert::Expected<litert::compiler::Subgraph> expected_subgraph =
          model.Subgraph(partition_idx);
      if (expected_subgraph.HasValue()) {
        std::shared_ptr<ov::frontend::tensorflow_lite::GraphIterator>
            graph_delegate =
                std::make_shared<litert::openvino::GraphIteratorDelegate>(
                    compiler_plugin->ctx(), &expected_subgraph.Value(),
                    context.Device(), share_npu ? &encoded_weights : nullptr);
        auto input_model = tflite_fe->load(graph_delegate);
        LITERT_LOG(LITERT_INFO, "Model loaded");
        auto ov_model = tflite_fe->convert(input_model);
        input_model.reset();  // frontend model + its tflite weights unused
                              // after convert

        // Run NPU-specific optimization passes.
        const auto optimize_result = context.OptimizeModel(ov_model);

        // Dump before weight-sharing rewrites so the IR is self-contained.
        if (!dump_ovir_dir.empty()) {
          // Only the dump file name carries the role; graph_name keys the
          // GlobalGraph and the dispatch call info and must stay unchanged.
          std::string dump_name = graph_name;
          if (const std::string role =
                  PartitionRoleLabel(expected_subgraph.Value());
              !role.empty()) {
            absl::StrAppend(&dump_name, "_", role);
          }
          if (!DumpOvIr(ov_model, dump_ovir_dir, dump_name, partition_idx)) {
            LITERT_LOG(LITERT_ERROR,
                       "Aborting compilation: the requested OV IR dump of "
                       "partition %d to '%s' failed",
                       partition_idx, dump_ovir_dir.c_str());
            return kLiteRtStatusErrorCompilation;
          }
        }

        std::map<std::string, uint32_t> const_map;
        bool npuw_configured = false;
        if (share_weights) {
          if (share_npu) {
            // NPU: alias+tag weights first, and enable NPUW weightless sharing
            // only when this partition actually references shared pool weights.
            const size_t aliased = litert::openvino::AliasAndTagSharedConstants(
                ov_model, weight_bank, pool_offset_of, partition_idx);
            if (aliased > 0) {
              // Must run after OptimizeModel: it configures NPUW from what the
              // passes classified, which is knowable only once they have run.
              LITERT_RETURN_IF_ERROR(context.ConfigureForNpuWeightSharing(
                  npu_weights_bank_name, optimize_result));
              npuw_configured = true;
            }
          } else {
            // GPU: convert weights to Parameters bound to the shared bank at
            // dispatch; const_map records friendly_name -> BufferId.
            const size_t converted =
                litert::openvino::ConvertWeightsToParameters(
                    ov_model, weight_bank, &const_map);
            LITERT_LOG(LITERT_INFO,
                       "Weight sharing (GPU): converted %zu weights to "
                       "parameters in partition %d",
                       converted, partition_idx);
          }
        }
        if (!npuw_configured &&
            optimize_result.num_sdpa_decomposed_for_hfa > 0) {
          LITERT_LOG(LITERT_WARNING,
                     "enable_hfa: NPUW_ATTN=HFA is set only on NPU partitions "
                     "that share pool weights; partition %d gets its attention "
                     "decomposed but no HFA unless NPUW_ATTN=HFA is passed "
                     "explicitly",
                     partition_idx);
        }
        ov::AnyMap configs = context.ConfigsMap();

        // KV tier: the largest static extent over this partition's
        // "kv_cache" inputs, i.e. the context length it was compiled for.
        // Recorded in the GlobalGraph so the dispatch can tell a multi-context
        // model's tiers apart without guessing from port shapes.
        auto pname = [](const std::shared_ptr<ov::op::v0::Parameter>& p) {
          const auto& names = p->get_output_tensor(0).get_names();
          return names.empty() ? p->get_friendly_name() : *names.begin();
        };
        auto extent = [](const std::shared_ptr<ov::op::v0::Parameter>& p) {
          int64_t m = 0;
          const auto& ps = p->get_partial_shape();
          if (ps.rank().is_dynamic()) return m;
          for (const auto& d : ps) {
            if (d.is_static()) m = std::max<int64_t>(m, d.get_length());
          }
          return m;
        };
        int64_t kv_tier = 0;
        for (const auto& p : ov_model->get_parameters()) {
          if (!absl::StrContains(pname(p), "kv_cache")) continue;
          kv_tier = std::max(kv_tier, extent(p));
        }

        // Compile using the per-partition device and properties.
        litert::openvino::LogOpenVINOVersionInfoOnce(
            "OpenVINO Compiler", context.Device().c_str(), configs);
        LITERT_LOG(LITERT_INFO, "Compiling partition %d for device %s",
                   partition_idx, context.Device().c_str());
        auto compiled_model =
            core.compile_model(ov_model, context.Device(), configs);
        ov_model.reset();  // graph unused after compile; free before export +
                           // aggregation

        CustomOStreamBuf obuf;
        std::ostream oss(&obuf);
        compiled_model.export_model(oss);
        LITERT_LOG(LITERT_INFO, "Model export done");

        // Resolve the graph type enum corresponding to context.Device() so
        // the dispatcher can import on the same device.  We translate the
        // string back to the enum to avoid duplicating the resolution logic.
        LiteRtIntelOpenVinoGraphBackend graph_backend_enum =
            kLiteRtIntelOpenVinoGraphBackendNPU;
        const std::string& dev = context.Device();
        if (dev == "CPU")
          graph_backend_enum = kLiteRtIntelOpenVinoGraphBackendCPU;
        else if (dev == "GPU")
          graph_backend_enum = kLiteRtIntelOpenVinoGraphBackendGPU;

        if (share_weights) {
          // Aggregate this partition into the GlobalGraph container instead of
          // emitting standalone per-partition bytecode. The device-headered
          // payload becomes this subgraph's payload; the whole container is
          // serialized once after the loop and returned for every partition
          // index.
          // Park the export payload in the graph's owning store so the
          // subgraph's payload span stays valid until Serialize(). A deque, so
          // this emplace never invalidates earlier partitions' payload spans.
          global_graph.payload_store.push_back(
              litert::openvino::MakeBytecodeHeader(graph_backend_enum) +
              obuf.drain_str());
          const std::string& held = global_graph.payload_store.back();
          litert::openvino::OpenVinoGlobalGraph::Subgraph subgraph;
          subgraph.name = graph_name;
          subgraph.device = static_cast<uint8_t>(graph_backend_enum);
          subgraph.kv_tier = kv_tier;
          subgraph.const_map = std::move(const_map);
          subgraph.payload = absl::MakeConstSpan(
              reinterpret_cast<const uint8_t*>(held.data()), held.size());
          global_graph.subgraphs.emplace(graph_name, std::move(subgraph));
        } else {
          // Non-shared path: standalone per-partition bytecode (device header +
          // baked-weights payload).
          result->byte_code[partition_idx] =
              litert::openvino::MakeBytecodeHeader(graph_backend_enum) +
              obuf.drain_str();
        }

        result->graph_names[partition_idx] = graph_name;
      } else {
        LITERT_LOG(LITERT_INFO, "Failed to retrieve Subgraph");
        return kLiteRtStatusErrorCompilation;
      }
    }
    if (share_weights) {
      // Serialize the whole GlobalGraph ONCE into byte_code[0] and point every
      // partition's call at byte_code_idx 0 (see
      // LiteRtGetCompiledResultCallInfo). This matches the upstream reference
      // (one shared blob) and, critically, stores the ~multi-GB buffer pool
      // exactly once in the .tflite -- copying it into N per-partition slots
      // would N-x the file and defeat sharing.
      result->byte_code.assign(1, global_graph.Serialize());
      LITERT_LOG(LITERT_INFO,
                 "Weight sharing: GlobalGraph container %zu bytes "
                 "(%zu buffers, %zu subgraphs)",
                 result->byte_code[0].size(), global_graph.buffers.size(),
                 global_graph.subgraphs.size());
    }
    *compiled_result = result.release();
    // TODO: Add support for caching
    return kLiteRtStatusOk;
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR, "Exception in compilation: %s", e.what());
    return kLiteRtStatusErrorCompilation;
  }
}

LiteRtStatus LiteRtCompilerPluginRegisterAllTransformations(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtTransformation** transformations, LiteRtParamIndex* num_patterns) {
  *num_patterns = 0;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(
    LiteRtApiVersion api_version, LiteRtCompilerPlugin compiler_plugin,
    LiteRtEnvironmentOptions env, LiteRtOptions options,
    const char* soc_model_name) {
  return kLiteRtStatusOk;
}

namespace {

static const LiteRtCompilerPluginInterface_V1 OpenvinoCompilerPluginInterface =
    {
        .abi_header =
            {
                .struct_size = sizeof(LiteRtCompilerPluginInterface_V1),
                .major_version = 1,
                .minor_version = 0,
                .reserved = 0,
            },
        .get_compiler_plugin_version = LiteRtGetCompilerPluginVersion,
        .get_compiler_plugin_soc_manufacturer =
            LiteRtGetCompilerPluginSocManufacturer,
        .create_compiler_plugin = LiteRtCreateCompilerPlugin,
        .destroy_compiler_plugin = LiteRtDestroyCompilerPlugin,
        .get_compiler_plugin_supported_hardware =
            LiteRtGetCompilerPluginSupportedHardware,
        .get_num_compiler_plugin_supported_models =
            LiteRtGetNumCompilerPluginSupportedSocModels,
        .get_compiler_plugin_supported_soc_model =
            LiteRtGetCompilerPluginSupportedSocModel,
        .compiler_plugin_partition = LiteRtCompilerPluginPartition,
        .compiler_plugin_compile = LiteRtCompilerPluginCompile,
        .destroy_compiled_result = LiteRtDestroyCompiledResult,
        .get_compiled_result_byte_code = LiteRtGetCompiledResultByteCode,
        .get_compiled_result_num_byte_code =
            LiteRtCompiledResultNumByteCodeModules,
        .get_compiled_result_call_info = LiteRtGetCompiledResultCallInfo,
        .get_num_compiled_result_calls = LiteRtGetNumCompiledResultCalls,
        .register_all_transformations =
            LiteRtCompilerPluginRegisterAllTransformations,
        .get_compiler_plugin_sdk_version = LiteRtGetCompilerPluginSDKVersion,
        .get_compiled_result_handle = nullptr,
        .check_compiler_compatibility =
            LiteRtCompilerPluginCheckCompilerCompatibility,
    };

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtCompilerPluginQueryInterface(
    LiteRtCompilerPluginInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtCompilerPluginInterfaceBasic) {
      *out_interface = &OpenvinoCompilerPluginInterface;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
