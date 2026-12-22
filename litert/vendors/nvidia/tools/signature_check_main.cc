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

// signature_check (signature_check.h): the signatures of a language model on
// LiteRT's CPU and through the NVIDIA plugin, one scripted trajectory per
// run, and the comparison of two runs.
//
// USAGE
//   signature_check --model=FILE [--section=MODEL_TYPE] --describe
//   signature_check --model=FILE [--section=MODEL_TYPE] --accelerator=cpu|npu
//                   [--runtime_libs=DIR] --out_dir=DIR
//                   --trajectory=decode|verify:W:K|mtp:prime|mtp:steps
//                   [--steps=N] [--start=P] [--seed=S] [--hidden_from=DIR]
//                   [--state_binding=inplace|pingpong] [--max_num_tokens=N]
//                   [--expect_npu_ops=any|none|some]
//   signature_check --model=FILE [--section=MODEL_TYPE] --accelerator=cpu|npu
//                   [--runtime_libs=DIR] --out_dir=DIR --signature=NAME
//                   --recorded_inputs=DIR [--carry=PATTERN,...]
//                   [--max_num_tokens=N] [--shared_read_only_caches]
//                   [--expect_npu_ops=any|none|some]
//   signature_check --compare --ref_dir=DIR --test_dir=DIR [--tolerance=T]
//                   [--json=FILE] [--top1_outputs=NAME,...]
//   signature_check --consistency --dir=DECODE_DIR --with=DIR [--tolerance=T]
//                   [--top1_outputs=NAME,...]
// --compare is two backends' runs of one trajectory; --consistency is one
// backend's run of a trajectory against its `decode` run from the same start
// (a row of a wide call is the one-row call at its position, a per-row state
// is the state after as many one-row calls, and a rollback leaves what the
// one-row calls leave). Both print a line per comparison and exit with 1 if
// one fails. Through the plugin, LD_LIBRARY_PATH must reach the TensorRT-RTX
// and CUDA libraries.
//
// RECORDED INPUTS
// A signature on the inputs of a real run (a prompt through LiteRT-LM's
// CLI), for which no trajectory stands in:
//  1. Run the CLI through the plugin with
//     LITERT_NVIDIA_DISPATCH_DUMP_IO=dir:DUMP_DIR and keep its log: the
//     dispatch library writes every step's inputs under
//     DUMP_DIR/FUNCTION/stepN/input_I.raw, and the log has a line
//     "NVIDIA dispatch io in FUNCTION=input_I_tensor_T" per input.
//  2. tools/teacher_forced.py replay-manifest --model FILE.tflite
//     --signature NAME --function FUNCTION [--steps N,...] DUMP_DIR LOG DIR
//     writes DIR/manifest.txt, a line per step with a file for every input
//     of the signature (the caches and the mask, which the run sized by its
//     context, padded to the model's length).
//  3. signature_check --model=FILE --signature=NAME --recorded_inputs=DIR
//     --accelerator=cpu --out_dir=A, the same with --accelerator=npu into B,
//     then --compare --ref_dir=A --test_dir=B. Every step reads the recorded
//     states: the comparison is of the steps, each on its own.
// With --carry=PATTERN,... a line may leave out the states the patterns name
// (kv_cache_*): the call reads what the call before wrote, and the steps
// chain as they did in the run.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "litert/vendors/nvidia/tools/signature_check.h"

ABSL_FLAG(std::string, model, "",
          "A .tflite file or a LiteRT-LM container (.litertlm).");
ABSL_FLAG(std::string, section, "",
          "The model type of the container's section to run or describe "
          "(default: the first model with the trajectory's signature).");
ABSL_FLAG(bool, describe, false,
          "Print the file's sections and its models' signatures as JSON.");
ABSL_FLAG(std::string, accelerator, "cpu", "cpu or npu.");
ABSL_FLAG(std::string, runtime_libs, "",
          "Directory of the dispatch library and the compiler plugin.");
ABSL_FLAG(std::string, out_dir, "", "Where a run writes.");
ABSL_FLAG(std::string, trajectory, "decode",
          "decode, verify:W:K, mtp:prime[:N[:R]] or mtp:steps[:N[:R]].");
ABSL_FLAG(std::string, hidden_from, "",
          "For mtp trajectories: the decode run of the target model whose "
          "mtp_hidden rows the drafter reads.");
ABSL_FLAG(int, steps, 8, "Calls of a decode trajectory.");
ABSL_FLAG(int, start, 0, "The first position.");
ABSL_FLAG(int, seed, 1, "Seed of the tokens and the embeddings.");
ABSL_FLAG(int, vocab, 0, "Token ids are below this (0: the logits' width).");
ABSL_FLAG(int, eos_token, 0, "The token that limb embeddings are relative to.");
ABSL_FLAG(double, masked_value, -45824.0, "A float mask's masked value.");
ABSL_FLAG(std::string, signature, "", "With --recorded_inputs: the signature.");
ABSL_FLAG(std::string, recorded_inputs, "",
          "A directory whose manifest.txt has one call per line: a prefix, "
          "then NAME=FILE for the inputs.");
ABSL_FLAG(std::vector<std::string>, carry, {},
          "With --recorded_inputs: patterns (* is any run of characters) of "
          "the states a line may leave out, to read what the call before "
          "wrote.");
ABSL_FLAG(std::string, state_binding, "inplace",
          "Through the plugin, a state's output buffer: its input's "
          "(inplace) or the other of two (pingpong).");
ABSL_FLAG(int, max_dump_mb, 64, "Larger tensors are not written.");
ABSL_FLAG(int, threads, 4, "CPU threads.");
ABSL_FLAG(int, max_num_tokens, 0,
          "Target context length for models whose cache/mask shapes use LiteRT "
          "magic numbers (0: do not specialize).");
ABSL_FLAG(bool, shared_read_only_caches, false,
          "Through the plugin: attach LiteRtNvidiaSharedCacheInputs and "
          "LiteRtNvidiaReadOnlyValueCacheOptions for the selected signatures' "
          "read-only kv_cache_* inputs (not outputs), by underlying tensor "
          "name.");
ABSL_FLAG(std::string, expect_npu_ops, "any",
          "Through the plugin: any (plugin loaded), none (0 delegated ops; "
          "cannot distinguish a plugin that declined every op from one that "
          "did not load), or some (>0 delegated ops).");
ABSL_FLAG(bool, compare, false, "Compare --ref_dir and --test_dir.");
ABSL_FLAG(std::string, ref_dir, "", "The reference run.");
ABSL_FLAG(std::string, test_dir, "", "The run under test.");
ABSL_FLAG(std::string, json, "", "With --compare: a record per tensor.");
ABSL_FLAG(bool, consistency, false, "Check --with against --dir.");
ABSL_FLAG(std::string, dir, "", "The decode run.");
ABSL_FLAG(std::string, with, "", "The run checked against it.");
ABSL_FLAG(double, tolerance, 1e-3,
          "Largest error over the reference's largest magnitude.");
ABSL_FLAG(std::vector<std::string>, top1_outputs, {},
          "With --compare or --consistency: additional float32 output names "
          "to report top-1 agreement and margin for (default empty: logits "
          "only).");

int main(int argc, char** argv) {
  namespace check = litert::nvidia::signature_check;
  absl::ParseCommandLine(argc, argv);
  const bool compare = absl::GetFlag(FLAGS_compare);
  if (compare || absl::GetFlag(FLAGS_consistency)) {
    const double tolerance = absl::GetFlag(FLAGS_tolerance);
    const std::vector<std::string> top1_outputs =
        absl::GetFlag(FLAGS_top1_outputs);
    auto verdict =
        compare ? check::Compare(absl::GetFlag(FLAGS_ref_dir),
                                 absl::GetFlag(FLAGS_test_dir), tolerance,
                                 absl::GetFlag(FLAGS_json), top1_outputs)
                : check::Consistency(absl::GetFlag(FLAGS_dir),
                                     absl::GetFlag(FLAGS_with), tolerance,
                                     top1_outputs);
    if (!verdict) {
      ABSL_LOG(ERROR) << verdict.Error();
      return EXIT_FAILURE;
    }
    std::printf("%s%s: %d compared\n", verdict->report.c_str(),
                verdict->ok ? "MATCH" : "MISMATCH", verdict->compared);
    return verdict->ok ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  if (absl::GetFlag(FLAGS_describe)) {
    auto json = check::Describe(absl::GetFlag(FLAGS_model),
                                absl::GetFlag(FLAGS_section));
    if (!json) {
      ABSL_LOG(ERROR) << json.Error();
      return EXIT_FAILURE;
    }
    std::printf("%s", json->c_str());
    return EXIT_SUCCESS;
  }
  const std::string accelerator = absl::GetFlag(FLAGS_accelerator);
  const std::string binding = absl::GetFlag(FLAGS_state_binding);
  if ((accelerator != "cpu" && accelerator != "npu") ||
      (binding != "inplace" && binding != "pingpong")) {
    ABSL_LOG(ERROR) << "--accelerator is cpu or npu, --state_binding inplace "
                       "or pingpong";
    return EXIT_FAILURE;
  }
  const auto expect_npu_ops =
      check::ParseExpectNpuOps(absl::GetFlag(FLAGS_expect_npu_ops));
  if (!expect_npu_ops) {
    ABSL_LOG(ERROR) << expect_npu_ops.Error();
    return EXIT_FAILURE;
  }
  check::RunOptions options;
  options.model = absl::GetFlag(FLAGS_model);
  options.section = absl::GetFlag(FLAGS_section);
  options.npu = accelerator == "npu";
  options.runtime_libs = absl::GetFlag(FLAGS_runtime_libs);
  options.out_dir = absl::GetFlag(FLAGS_out_dir);
  options.trajectory = absl::GetFlag(FLAGS_trajectory);
  options.steps = absl::GetFlag(FLAGS_steps);
  options.start = absl::GetFlag(FLAGS_start);
  options.seed = static_cast<uint32_t>(absl::GetFlag(FLAGS_seed));
  options.vocab = absl::GetFlag(FLAGS_vocab);
  options.hidden_from = absl::GetFlag(FLAGS_hidden_from);
  options.signature = absl::GetFlag(FLAGS_signature);
  options.recorded_inputs = absl::GetFlag(FLAGS_recorded_inputs);
  options.carry = absl::GetFlag(FLAGS_carry);
  options.eos_token = absl::GetFlag(FLAGS_eos_token);
  options.masked_value = static_cast<float>(absl::GetFlag(FLAGS_masked_value));
  options.ping_pong = binding == "pingpong";
  options.max_dump_mb = absl::GetFlag(FLAGS_max_dump_mb);
  options.cpu_threads = absl::GetFlag(FLAGS_threads);
  options.max_num_tokens = absl::GetFlag(FLAGS_max_num_tokens);
  options.shared_read_only_caches =
      absl::GetFlag(FLAGS_shared_read_only_caches);
  options.expect_npu_ops = *expect_npu_ops;
  if (auto result = check::Run(options); !result) {
    ABSL_LOG(ERROR) << result.Error();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
