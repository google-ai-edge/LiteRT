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
//                   [--state_binding=inplace|pingpong]
//   signature_check --compare --ref_dir=DIR --test_dir=DIR [--tolerance=T]
//                   [--json=FILE]
//   signature_check --consistency --dir=DECODE_DIR --with=DIR [--tolerance=T]
// --compare is two backends' runs of one trajectory; --consistency is one
// backend's run of a trajectory against its `decode` run from the same start
// (a row of a wide call is the one-row call at its position, a per-row state
// is the state after as many one-row calls, and a rollback leaves what the
// one-row calls leave). Both print a line per comparison and exit with 1 if
// one fails. Through the plugin, LD_LIBRARY_PATH must reach the TensorRT-RTX
// and CUDA libraries.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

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
ABSL_FLAG(std::string, state_binding, "inplace",
          "Through the plugin, a state's output buffer: its input's "
          "(inplace) or the other of two (pingpong).");
ABSL_FLAG(int, max_dump_mb, 64, "Larger tensors are not written.");
ABSL_FLAG(int, threads, 4, "CPU threads.");
ABSL_FLAG(bool, compare, false, "Compare --ref_dir and --test_dir.");
ABSL_FLAG(std::string, ref_dir, "", "The reference run.");
ABSL_FLAG(std::string, test_dir, "", "The run under test.");
ABSL_FLAG(std::string, json, "", "With --compare: a record per tensor.");
ABSL_FLAG(bool, consistency, false, "Check --with against --dir.");
ABSL_FLAG(std::string, dir, "", "The decode run.");
ABSL_FLAG(std::string, with, "", "The run checked against it.");
ABSL_FLAG(double, tolerance, 1e-3,
          "Largest error over the reference's largest magnitude.");

int main(int argc, char** argv) {
  namespace check = litert::nvidia::signature_check;
  absl::ParseCommandLine(argc, argv);
  const bool compare = absl::GetFlag(FLAGS_compare);
  if (compare || absl::GetFlag(FLAGS_consistency)) {
    const double tolerance = absl::GetFlag(FLAGS_tolerance);
    auto verdict =
        compare ? check::Compare(absl::GetFlag(FLAGS_ref_dir),
                                 absl::GetFlag(FLAGS_test_dir), tolerance,
                                 absl::GetFlag(FLAGS_json))
                : check::Consistency(absl::GetFlag(FLAGS_dir),
                                     absl::GetFlag(FLAGS_with), tolerance);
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
  options.eos_token = absl::GetFlag(FLAGS_eos_token);
  options.masked_value = static_cast<float>(absl::GetFlag(FLAGS_masked_value));
  options.ping_pong = binding == "pingpong";
  options.max_dump_mb = absl::GetFlag(FLAGS_max_dump_mb);
  options.cpu_threads = absl::GetFlag(FLAGS_threads);
  if (auto result = check::Run(options); !result) {
    ABSL_LOG(ERROR) << result.Error();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
