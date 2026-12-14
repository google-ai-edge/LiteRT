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
#include <cstdio>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/cc/options/litert_runtime_options.h"
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_litert_custom_op.h"
#include "litert/vendors/nvidia/tools/signature_check.h"
#include "litert/vendors/nvidia/tools/signature_check_index.h"
#include "litert/vendors/nvidia/tools/signature_check_model.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"

namespace litert::nvidia::signature_check {
namespace {

const char* TypeName(ElementType type) {
  switch (type) {
    case ElementType::Float32:
      return "float32";
    case ElementType::Float16:
      return "float16";
    case ElementType::Int32:
      return "int32";
    case ElementType::Int64:
      return "int64";
    case ElementType::Int16:
      return "int16";
    case ElementType::Int8:
      return "int8";
    case ElementType::UInt8:
      return "uint8";
    case ElementType::Bool:
      return "bool";
    default:
      return "other";
  }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

uint32_t Mix(uint32_t a, uint32_t b) {
  uint32_t h = (a ^ 0x9E3779B9u) * 0x85EBCA6Bu + b;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  return h ^ (h >> 16);
}

// About a standard normal value of (seed, stream, token, column): eight
// uniform 16-bit draws, centered and scaled. Integer arithmetic and one
// division: the same bits on every platform.
float Draw(uint32_t seed, uint32_t stream, uint32_t token, uint32_t column) {
  const uint32_t key = Mix(Mix(Mix(seed, stream), token), column);
  int32_t sum = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t bits = Mix(key, i);
    sum +=
        static_cast<int32_t>(bits & 0xffff) + static_cast<int32_t>(bits >> 16);
  }
  return static_cast<float>(sum - 262140) / 53510.0f;
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

Expected<std::string> Bytes(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(const size_t size, buffer.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto lock,
                          TensorBufferScopedLock::Create<const uint8_t>(
                              buffer, TensorBuffer::LockMode::kRead));
  return std::string(reinterpret_cast<const char*>(lock.second), size);
}

Expected<void> Write(TensorBuffer& buffer, const void* data, size_t size) {
  LITERT_ASSIGN_OR_RETURN(const size_t packed, buffer.PackedSize());
  if (packed != size) {
    return Invalid(
        absl::StrCat("the buffer holds ", packed, " bytes, not ", size));
  }
  LITERT_ASSIGN_OR_RETURN(auto lock,
                          TensorBufferScopedLock::Create<uint8_t>(
                              buffer, TensorBuffer::LockMode::kWrite));
  std::memcpy(lock.second, data, size);
  return {};
}

class Session {
 public:
  explicit Session(const RunOptions& options) : options_(options) {}

  // Maps the model's file; of a container with no section named, the first
  // model that has `signature`.
  Expected<void> Open(const std::string& signature) {
    index_.open(options_.out_dir + "/index.jsonl");
    if (!index_) {
      return Error(kLiteRtStatusErrorFileIO,
                   "Cannot write " + options_.out_dir + "/index.jsonl");
    }
    LITERT_ASSIGN_OR_RETURN(
        file_, ModelFile::Open(options_.model, options_.section, signature));
    return {};
  }

  // Compiles the model's `signatures`, the ones the run calls: LiteRT would
  // compile them all, the plugin an engine for each, and one that does not
  // compile would hide the others.
  Expected<void> Compile(const std::vector<std::string>& signatures) {
    std::vector<EnvironmentOptions::Option> env_options;
    if (options_.npu) {
      env_options.push_back({EnvironmentOptions::Tag::kDispatchLibraryDir,
                             options_.runtime_libs.c_str()});
      env_options.push_back({EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
                             options_.runtime_libs.c_str()});
    }
    LITERT_ASSIGN_OR_RETURN(
        auto env, Environment::Create(EnvironmentOptions(env_options)));
    env_.emplace(std::move(env));
    LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
    LITERT_RETURN_IF_ERROR(options.SetHardwareAccelerators(
        options_.npu ? HwAccelerators::kNpu | HwAccelerators::kCpu
                     : HwAcceleratorSet(HwAccelerators::kCpu)));
    if (!options_.npu) {
      // LiteRT-LM's CPU settings (as cpu_replay.cc): they decide which ops
      // XNNPACK takes, and so the arithmetic.
      LITERT_ASSIGN_OR_RETURN(auto& cpu, options.GetCpuOptions());
      LITERT_RETURN_IF_ERROR(cpu.SetNumThreads(options_.cpu_threads));
      LITERT_RETURN_IF_ERROR(cpu.SetXNNPackFlags(
          TfLiteXNNPackDelegateOptionsDefault().flags |
          TFLITE_XNNPACK_DELEGATE_FLAG_DYNAMIC_FULLY_CONNECTED |
          TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS));
      LITERT_RETURN_IF_ERROR(cpu.SetEnableYNNPack(false));
      LITERT_ASSIGN_OR_RETURN(auto& runtime, options.GetRuntimeOptions());
      LITERT_RETURN_IF_ERROR(runtime.SetCompressQuantizationZeroPoints(true));
    }
    {
      const std::vector<absl::string_view> selected(signatures.begin(),
                                                    signatures.end());
      LITERT_ASSIGN_OR_RETURN(auto& runtime, options.GetRuntimeOptions());
      LITERT_RETURN_IF_ERROR(runtime.SetSelectedSignatures(selected));
    }
    LITERT_RETURN_IF_ERROR(
        gated_delta_net::RegisterGatedDeltaNetCustomOps(options));
    LITERT_RETURN_IF_ERROR(file_->SetExternalWeights(options));
    LITERT_ASSIGN_OR_RETURN(
        auto model, CompiledModel::Create(*env_, file_->model(), options));
    model_.emplace(std::move(model));
    vocab_ = options_.vocab;
    if (vocab_ == 0) {
      vocab_ = 256;
      if (auto logits = model_->GetOutputTensorType("decode", "logits")) {
        const auto dims = logits->Layout().Dimensions();
        if (!dims.empty()) vocab_ = static_cast<int>(dims[dims.size() - 1]);
      }
    }
    return {};
  }

  // The signature whose key starts with `prefix` and that has `rows` rows.
  Expected<std::string> SignatureOfRows(absl::string_view prefix, int rows) {
    for (const std::string& key : file_->Signatures()) {
      if (key.substr(0, prefix.size()) == prefix && file_->Rows(key) == rows) {
        return key;
      }
    }
    return Invalid(
        absl::StrCat("No signature ", prefix, "* of ", rows, " rows"));
  }

  // One call of `signature` over its rows from `position`. Its failure is a
  // line of the index.
  void Call(const std::string& signature, int position) {
    if (auto done = TryCall(signature, position); !done) {
      Failed(signature, absl::StrCat(done.Error()));
    }
    ++call_;
  }

  // What a host does when it keeps `kept` rows of the last call of
  // `signature`: each state takes its copy after row kept - 1.
  void Rollback(const std::string& signature, int kept) {
    if (auto done = TryRollback(signature, kept); !done) {
      Failed("rollback of " + signature, absl::StrCat(done.Error()));
    }
  }

  // A line of the index for what failed.
  void Failed(const std::string& signature, const std::string& message) {
    Record record;
    record.call = call_;
    record.signature = signature;
    record.error = message;
    index_ << ToJson(record) << "\n" << std::flush;
    ABSL_LOG(ERROR) << "call " << call_ << " " << signature << ": "
                    << record.error;
    ++failures_;
  }

  Expected<void> Finish() {
    index_.close();
    if (failures_ > 0) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   absl::StrCat(failures_, " calls failed, see ",
                                options_.out_dir, "/index.jsonl"));
    }
    return {};
  }

 private:
  // A signature's names and its own buffers; the states' are bound per call.
  struct Io {
    size_t index = 0;
    std::vector<std::string> input_names, output_names;
    std::vector<TensorBuffer> inputs, outputs;
    int rows = 1;
  };
  // A state's buffers: one, or two that calls alternate between.
  struct State {
    std::vector<TensorBuffer> banks;
    size_t current = 0;
    size_t Next() const { return banks.size() == 1 ? 0 : 1 - current; }
  };

  static bool Has(const std::vector<std::string>& names,
                  const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  }

  Expected<Io*> IoOf(const std::string& key) {
    if (const auto it = ios_.find(key); it != ios_.end()) return &it->second;
    Io io;
    LITERT_ASSIGN_OR_RETURN(io.index, model_->GetSignatureIndex(key));
    LITERT_ASSIGN_OR_RETURN(const auto inputs,
                            model_->GetSignatureInputNames(io.index));
    LITERT_ASSIGN_OR_RETURN(const auto outputs,
                            model_->GetSignatureOutputNames(io.index));
    for (const auto name : inputs) io.input_names.emplace_back(name);
    for (const auto name : outputs) io.output_names.emplace_back(name);
    io.inputs.resize(io.input_names.size());
    io.outputs.resize(io.output_names.size());
    for (size_t i = 0; i < io.input_names.size(); ++i) {
      const std::string& name = io.input_names[i];
      if (states_.count(name) != 0) continue;
      if (Has(io.output_names, name)) {
        // Zeros, in one buffer or two.
        State state;
        const int banks = options_.npu && !options_.ping_pong ? 1 : 2;
        for (int b = 0; b < banks; ++b) {
          LITERT_ASSIGN_OR_RETURN(auto buffer,
                                  model_->CreateInputBuffer(key, name));
          LITERT_ASSIGN_OR_RETURN(const size_t size, buffer.PackedSize());
          {
            LITERT_ASSIGN_OR_RETURN(
                auto lock, TensorBufferScopedLock::Create<uint8_t>(
                               buffer, TensorBuffer::LockMode::kWrite));
            std::memset(lock.second, 0, size);
          }
          state.banks.push_back(std::move(buffer));
        }
        states_.emplace(name, std::move(state));
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(io.inputs[i],
                              model_->CreateInputBuffer(key, name));
    }
    io.rows = std::max(file_->Rows(key), 1);
    for (size_t i = 0; i < io.output_names.size(); ++i) {
      if (Has(io.input_names, io.output_names[i])) continue;
      LITERT_ASSIGN_OR_RETURN(
          io.outputs[i], model_->CreateOutputBuffer(key, io.output_names[i]));
    }
    return &ios_.emplace(key, std::move(io)).first->second;
  }

  int Token(int position) const {
    const uint32_t draw =
        Mix(Mix(options_.seed, 0x746F6B65u), static_cast<uint32_t>(position));
    return vocab_ > 2 ? 2 + static_cast<int>(draw % (vocab_ - 2)) : 0;
  }

  // The input `name` of a call of `rows` rows from `position`.
  Expected<void> Fill(const std::string& name, TensorBuffer& buffer,
                      int position, int rows) {
    LITERT_ASSIGN_OR_RETURN(const auto type, buffer.TensorType());
    const auto dims = type.Layout().Dimensions();
    const ElementType element = type.ElementType();
    size_t count = 1;
    for (const auto dim : dims) count *= static_cast<size_t>(dim);
    const Error unexpected = Invalid(absl::StrCat(
        "input ", name, " has a type or shape there is no rule for (",
        TypeName(element), ", ", count, " elements, ", rows, " rows)"));
    if (name == "embeddings" || name == "per_layer_embeddings") {
      if (element != ElementType::Float32 || dims.size() < 3 || dims[0] != 1 ||
          dims[1] != rows) {
        return unexpected;
      }
      const size_t per_row = count / rows;
      const bool limbs = name != "embeddings" && dims[dims.size() - 1] == 4;
      std::vector<float> values(count);
      for (size_t i = 0; i < count; ++i) {
        const int token = Token(position + static_cast<int>(i / per_row));
        const uint32_t column = static_cast<uint32_t>(i % per_row);
        if (!limbs) {
          values[i] =
              Draw(options_.seed, name == "embeddings" ? 1 : 2, token, column);
          continue;
        }
        // Base-2048 limbs (the third takes the rest) less the
        // end-of-sequence token's, then a zero.
        const int lane = column % 4;
        const int shift = lane == 0 ? 1 : lane == 1 ? 2048 : 2048 * 2048;
        const auto part = [&](int id) {
          return lane == 2 ? id / shift : id / shift % 2048;
        };
        values[i] =
            lane == 3
                ? 0.0f
                : static_cast<float>(part(token) - part(options_.eos_token));
      }
      return Write(buffer, values.data(), count * sizeof(float));
    }
    const bool tokens =
        name == "tokens" || name == "token_ids" || name == "input_tokens";
    if (tokens || name == "input_pos" || name == "positions") {
      if (element != ElementType::Int32 || count != static_cast<size_t>(rows)) {
        return unexpected;
      }
      std::vector<int32_t> values(count);
      for (int r = 0; r < rows; ++r) {
        values[r] = tokens ? Token(position + r) : position + r;
      }
      return Write(buffer, values.data(), count * sizeof(int32_t));
    }
    if (name == "mask" || name == "attn_mask") {
      if (dims.size() != 4 || dims[2] != rows ||
          count != static_cast<size_t>(rows) * dims[3]) {
        return unexpected;
      }
      // Row r attends the positions up to its own.
      const size_t context = static_cast<size_t>(dims[3]);
      const auto attends = [&](size_t i) {
        return i % context <= static_cast<size_t>(position) + i / context;
      };
      if (element == ElementType::Bool) {
        std::vector<uint8_t> values(count);
        for (size_t i = 0; i < count; ++i) values[i] = attends(i) ? 1 : 0;
        return Write(buffer, values.data(), count);
      }
      if (element != ElementType::Float32) return unexpected;
      std::vector<float> values(count);
      for (size_t i = 0; i < count; ++i) {
        values[i] = attends(i) ? 0.0f : options_.masked_value;
      }
      return Write(buffer, values.data(), count * sizeof(float));
    }
    if (name == "param_tensor") {
      if (element != ElementType::Int32 || count < 3) return unexpected;
      std::vector<int32_t> values(count, 0);
      values[0] = position;
      values[1] = values[2] = position + rows;
      return Write(buffer, values.data(), count * sizeof(int32_t));
    }
    return Invalid("there is no rule to fill input " + name);
  }

  Expected<void> TryCall(const std::string& signature, int position) {
    LITERT_ASSIGN_OR_RETURN(Io * io, IoOf(signature));
    for (size_t i = 0; i < io->input_names.size(); ++i) {
      const std::string& name = io->input_names[i];
      if (const auto state = states_.find(name); state != states_.end()) {
        const State& s = state->second;
        LITERT_ASSIGN_OR_RETURN(io->inputs[i], s.banks[s.current].Duplicate());
        continue;
      }
      LITERT_RETURN_IF_ERROR(Fill(name, io->inputs[i], position, io->rows));
    }
    std::vector<State*> written(io->output_names.size(), nullptr);
    for (size_t i = 0; i < io->output_names.size(); ++i) {
      if (!Has(io->input_names, io->output_names[i])) continue;
      written[i] = &states_.at(io->output_names[i]);
      LITERT_ASSIGN_OR_RETURN(
          io->outputs[i], written[i]->banks[written[i]->Next()].Duplicate());
    }
    LITERT_RETURN_IF_ERROR(model_->Run(io->index, io->inputs, io->outputs));
    for (State* state : written) {
      if (state != nullptr) state->current = state->Next();
    }
    for (size_t i = 0; i < io->output_names.size(); ++i) {
      Record record;
      record.call = call_;
      record.signature = signature;
      record.tensor = io->output_names[i];
      record.pos = position;
      record.rows = record.width = io->rows;
      record.next_pos = position + io->rows;
      int row = 0;
      if (written[i] != nullptr) {
        record.kind = "state";
        record.state = record.tensor;
        record.stale = rolled_back_ && restored_.count(record.tensor) == 0;
      } else if (IsStepState(record.tensor, &row, &record.state)) {
        record.kind = "state";
        record.next_pos = position + row + 1;
      } else {
        record.kind = "output";
      }
      LITERT_ASSIGN_OR_RETURN(const auto type, io->outputs[i].TensorType());
      record.dtype = TypeName(type.ElementType());
      for (const auto dim : type.Layout().Dimensions()) {
        record.shape.push_back(static_cast<int>(dim));
      }
      LITERT_ASSIGN_OR_RETURN(const size_t size, io->outputs[i].PackedSize());
      if (size > static_cast<size_t>(options_.max_dump_mb) << 20) {
        ABSL_LOG(INFO) << Label(record) << ": " << size
                       << " bytes, not written";
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(const std::string bytes, Bytes(io->outputs[i]));
      std::string name = record.tensor;
      for (char& c : name) {
        if (!absl::ascii_isalnum(static_cast<unsigned char>(c)) && c != '_') {
          c = '-';
        }
      }
      char prefix[16];
      std::snprintf(prefix, sizeof(prefix), "c%03d.", call_);
      record.file = absl::StrCat(prefix, name, ".raw");
      LITERT_RETURN_IF_ERROR(
          WriteFile(options_.out_dir + "/" + record.file, bytes));
      index_ << ToJson(record) << "\n" << std::flush;
    }
    ABSL_LOG(INFO) << "call " << call_ << " " << signature << " from "
                   << position << ", " << io->rows << " rows";
    return {};
  }

  Expected<void> TryRollback(const std::string& signature, int kept) {
    LITERT_ASSIGN_OR_RETURN(Io * io, IoOf(signature));
    if (kept >= io->rows) return {};
    for (size_t i = 0; i < io->output_names.size(); ++i) {
      int row = 0;
      std::string name;
      if (!IsStepState(io->output_names[i], &row, &name) || row != kept - 1) {
        continue;
      }
      const auto state = states_.find(name);
      if (state == states_.end()) {
        return Invalid(io->output_names[i] + " has no state " + name);
      }
      LITERT_ASSIGN_OR_RETURN(const std::string bytes, Bytes(io->outputs[i]));
      State& s = state->second;
      LITERT_RETURN_IF_ERROR(
          Write(s.banks[s.current], bytes.data(), bytes.size()));
      restored_.insert(name);
    }
    if (restored_.empty()) {
      return Invalid(
          absl::StrCat(signature, " has no per-row states of row ", kept - 1));
    }
    rolled_back_ = true;
    return {};
  }

  const RunOptions options_;
  std::optional<Environment> env_;
  std::unique_ptr<ModelFile> file_;
  std::optional<CompiledModel> model_;
  std::map<std::string, State> states_;
  std::map<std::string, Io> ios_;
  std::set<std::string> restored_;
  bool rolled_back_ = false;
  std::ofstream index_;
  int vocab_ = 0;
  int call_ = 0;
  int failures_ = 0;
};

}  // namespace

Expected<void> Run(const RunOptions& options) {
  if (options.start < 0 || options.steps < 1 || options.max_dump_mb < 1) {
    return Invalid(
        "The start is 0 or more, the steps and the megabytes of a "
        "written tensor 1 or more");
  }
  std::error_code error;
  std::filesystem::create_directories(options.out_dir, error);
  Session session(options);
  // The model's own failures are a line of the index, as a call's.
  const auto failed = [&](const Error& error) {
    session.Failed("the model", absl::StrCat(error));
    return error;
  };
  if (auto opened = session.Open("decode"); !opened) {
    return failed(opened.Error());
  }
  const std::vector<std::string> parts =
      absl::StrSplit(options.trajectory, ':');
  int width = 0, kept = 0;
  if (options.trajectory == "decode") {
    if (auto compiled = session.Compile({"decode"}); !compiled) {
      return failed(compiled.Error());
    }
    for (int i = 0; i < options.steps; ++i) {
      session.Call("decode", options.start + i);
    }
  } else if (parts.size() == 3 && parts[0] == "verify" &&
             absl::SimpleAtoi(parts[1], &width) &&
             absl::SimpleAtoi(parts[2], &kept) && width >= 2 && kept >= 1 &&
             kept <= width) {
    const auto verify_key = session.SignatureOfRows("verify", width);
    if (!verify_key) return failed(verify_key.Error());
    const std::string verify = *verify_key;
    if (auto compiled = session.Compile({"decode", verify}); !compiled) {
      return failed(compiled.Error());
    }
    session.Call("decode", options.start);
    session.Call(verify, options.start + 1);
    session.Rollback(verify, kept);
    session.Call("decode", options.start + 1 + kept);
    session.Call("decode", options.start + 2 + kept);
  } else {
    return Invalid("Unknown trajectory " + options.trajectory);
  }
  return session.Finish();
}

Expected<std::string> Describe(const std::string& model,
                               const std::string& section) {
  return ModelFile::Describe(model, section);
}

}  // namespace litert::nvidia::signature_check
