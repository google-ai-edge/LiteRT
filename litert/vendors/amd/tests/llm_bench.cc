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

// LLM prefill/decode benchmark through the real LiteRT runtime (libLiteRt.so, C
// API).
//
// For a model with ai-edge-torch style signatures (prefill_N and decode, int32
// tokens and input_pos, kv_cache_k_*/ kv_cache_v_* in and out, logits out) it
// runs one prefill, then greedy decode, and prints the timings as JSON.
// --accelerator=cpu uses LiteRT's CPU path; --accelerator=amd requests NPU|CPU
// so the AMD plugin and dispatch libraries in --lib_dir take the partitions
// they support and the CPU keeps the rest.
// --device_kv=1 (the default when the dispatch offers AMD HIP device buffers)
// keeps the KV caches in GPU memory;
// --device_kv=0 uses host buffers, which the dispatch copies to and from the
// GPU on every step.

#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/vendors/amd/amd_buffer_type.h"

#ifdef AMD_BENCH_GDN_CPU_OPS
extern "C" LiteRtStatus AmdBenchRegisterGdnCpuOps(LiteRtOptions options);
#endif

namespace {

#define REQUIRE_OK(expr)                                                   \
  do {                                                                     \
    const LiteRtStatus s_ = (expr);                                        \
    if (s_ != kLiteRtStatusOk) {                                           \
      std::fprintf(stderr, "%s:%d: %s -> status %d\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(s_));                           \
      std::exit(2);                                                        \
    }                                                                      \
  } while (0)

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Config {
  std::string model, accelerator = "cpu", lib_dir, migraphx_lib, json;
  std::string prefill_key, decode_key = "decode";
  std::vector<int32_t> ids;
  int prompt_len = 64, decode_tokens = 32, runs = 1;
  int pp = 0, tg = 0, depth = 0;  // llama-bench style mode when pp or tg is set
  bool state_inplace = false;     // same for the GDN states kv_cache_r_*
                                  // (LITERT_AMD_GDN=1 programs)
  bool kv_inplace = false;  // one buffer per attention K/V cache, bound as
                            // input and output (models compiled with
                            // LITERT_AMD_KV_INPLACE=1)
  int device_kv = -1;       // -1: when the dispatch offers HIP device buffers
  // Right padding of the single prefill chunk (--ids mode). Defaults keep the
  // old behaviour (token 0, padding rows repeat the last prompt position). A
  // model whose linear-attention state is gated by `tokens != pad_token_id`
  // needs --pad_id=<pad token> and, as the exporter's reference driver does,
  // --pad_pos=zero (padding rows get position 0).
  int pad_id = 0;
  bool pad_pos_zero = false;
  std::string cache_dir;  // LiteRT compiled model cache; empty: no cache
};

std::string ExeDir() {
  char buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return ".";
  std::string path(buf, static_cast<size_t>(n));
  return path.substr(0, path.find_last_of('/'));
}

Config ParseArgs(int argc, char** argv) {
  Config c;
  c.lib_dir = ExeDir();
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char* flag) -> const char* {
      const size_t n = std::strlen(flag);
      return a.compare(0, n, flag) == 0 ? a.c_str() + n : nullptr;
    };
    if (const char* v = value("--model="))
      c.model = v;
    else if (const char* v = value("--accelerator="))
      c.accelerator = v;
    else if (const char* v = value("--lib_dir="))
      c.lib_dir = v;
    else if (const char* v = value("--migraphx_lib="))
      c.migraphx_lib = v;
    else if (const char* v = value("--json="))
      c.json = v;
    else if (const char* v = value("--prefill_key="))
      c.prefill_key = v;
    else if (const char* v = value("--decode_key="))
      c.decode_key = v;
    else if (const char* v = value("--prompt_len="))
      c.prompt_len = std::atoi(v);
    else if (const char* v = value("--decode_tokens="))
      c.decode_tokens = std::atoi(v);
    else if (const char* v = value("--runs="))
      c.runs = std::max(1, std::atoi(v));
    else if (const char* v = value("--pp="))
      c.pp = std::atoi(v);
    else if (const char* v = value("--tg="))
      c.tg = std::atoi(v);
    else if (const char* v = value("--depth="))
      c.depth = std::atoi(v);
    else if (const char* v = value("--state_inplace="))
      c.state_inplace = std::atoi(v) != 0;
    else if (const char* v = value("--kv_inplace="))
      c.kv_inplace = std::atoi(v) != 0;
    else if (const char* v = value("--device_kv="))
      c.device_kv = std::atoi(v);
    else if (const char* v = value("--cache_dir="))
      c.cache_dir = v;
    else if (const char* v = value("--pad_id="))
      c.pad_id = std::atoi(v);
    else if (const char* v = value("--pad_pos="))
      c.pad_pos_zero = std::string(v) == "zero";
    else if (const char* v = value("--ids=")) {
      std::stringstream ss(v);
      std::string tok;
      while (std::getline(ss, tok, ','))
        c.ids.push_back(std::atoi(tok.c_str()));
    } else {
      std::fprintf(
          stderr,
          "unknown flag %s\nflags: --model= --accelerator=cpu|amd "
          "--lib_dir= --migraphx_lib=<path>|system "
          "--ids=1,2,3 --prompt_len= --decode_tokens= --prefill_key= "
          "--decode_key= --runs= --json= --pad_id= --pad_pos=last|zero\n"
          "--device_kv=0|1 (KV caches in GPU memory; default 1 when "
          "the dispatch supports it)\n"
          "--cache_dir=<dir> (LiteRT compiled model cache: the first "
          "run compiles and saves, later runs load)\n"
          "llama-bench style: --pp=<tokens> --tg=<tokens> "
          "--depth=<cached tokens> (multiples of the prefill chunk)\n",
          a.c_str());
      std::exit(2);
    }
  }
  if (c.model.empty()) {
    std::fprintf(stderr, "--model= is required\n");
    std::exit(2);
  }
  if (!c.migraphx_lib.empty() && c.migraphx_lib != "system") {
    setenv("LITERT_AMD_MIGRAPHX_LIB", c.migraphx_lib.c_str(), 1);
  }
  if (c.ids.empty()) {  // synthetic prompt of ordinary token ids
    for (int i = 0; i < c.prompt_len; ++i)
      c.ids.push_back(1000 + (i * 37) % 20000);
  }
  return c;
}

long ProcKb(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind(key, 0) == 0)
      return std::atol(line.c_str() + std::strlen(key) + 1);
  }
  return -1;
}

size_t Elements(const LiteRtRankedTensorType& t) {
  size_t n = 1;
  for (unsigned i = 0; i < t.layout.rank; ++i)
    n *= static_cast<size_t>(t.layout.dimensions[i]);
  return n;
}

struct Port {
  std::string name;
  LiteRtRankedTensorType type;
};
struct Sig {
  std::string key;
  int index = -1;
  std::vector<Port> in, out;
};

std::vector<Sig> ReadSignatures(LiteRtModel model) {
  LiteRtParamIndex n = 0;
  REQUIRE_OK(LiteRtGetNumModelSignatures(model, &n));
  std::vector<Sig> sigs;
  for (LiteRtParamIndex s = 0; s < n; ++s) {
    LiteRtSignature sig = nullptr;
    REQUIRE_OK(LiteRtGetModelSignature(model, s, &sig));
    Sig out;
    out.index = static_cast<int>(s);
    const char* key = "";
    REQUIRE_OK(LiteRtGetSignatureKey(sig, &key));
    out.key = key;
    LiteRtParamIndex ni = 0, no = 0;
    REQUIRE_OK(LiteRtGetNumSignatureInputs(sig, &ni));
    REQUIRE_OK(LiteRtGetNumSignatureOutputs(sig, &no));
    for (LiteRtParamIndex i = 0; i < ni; ++i) {
      const char* name = "";
      LiteRtTensor t = nullptr;
      Port p;
      REQUIRE_OK(LiteRtGetSignatureInputName(sig, i, &name));
      REQUIRE_OK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
      REQUIRE_OK(LiteRtGetRankedTensorType(t, &p.type));
      p.name = name;
      out.in.push_back(p);
    }
    for (LiteRtParamIndex i = 0; i < no; ++i) {
      const char* name = "";
      LiteRtTensor t = nullptr;
      Port p;
      REQUIRE_OK(LiteRtGetSignatureOutputName(sig, i, &name));
      REQUIRE_OK(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t));
      REQUIRE_OK(LiteRtGetRankedTensorType(t, &p.type));
      p.name = name;
      out.out.push_back(p);
    }
    sigs.push_back(std::move(out));
  }
  return sigs;
}

void Fill(LiteRtTensorBuffer b, const void* data, size_t bytes) {
  void* addr = nullptr;
  REQUIRE_OK(
      LiteRtLockTensorBuffer(b, &addr, kLiteRtTensorBufferLockModeWrite));
  if (data)
    std::memcpy(addr, data, bytes);
  else
    std::memset(addr, 0, bytes);
  REQUIRE_OK(LiteRtUnlockTensorBuffer(b));
}

}  // namespace

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);
  const bool amd = cfg.accelerator == "amd";

  LiteRtEnvOption env_options[3];
  int num_env_options = 0;
  env_options[num_env_options++] = {
      kLiteRtEnvOptionTagCompilerPluginLibraryDir,
      {kLiteRtAnyTypeString, {.str_value = cfg.lib_dir.c_str()}}};
  env_options[num_env_options++] = {
      kLiteRtEnvOptionTagDispatchLibraryDir,
      {kLiteRtAnyTypeString, {.str_value = cfg.lib_dir.c_str()}}};
  if (!cfg.cache_dir.empty()) {
    env_options[num_env_options++] = {
        kLiteRtEnvOptionTagCompilerCacheDir,
        {kLiteRtAnyTypeString, {.str_value = cfg.cache_dir.c_str()}}};
    std::fprintf(stderr, "compiled model cache dir: %s\n",
                 cfg.cache_dir.c_str());
  }
  LiteRtEnvironment env = nullptr;
  REQUIRE_OK(LiteRtCreateEnvironment(amd ? num_env_options : 0,
                                     amd ? env_options : nullptr, &env));

  LiteRtModel model = nullptr;
  REQUIRE_OK(LiteRtCreateModelFromFile(env, cfg.model.c_str(), &model));
  std::vector<Sig> sigs = ReadSignatures(model);
  const Sig* prefill = nullptr;
  const Sig* decode = nullptr;
  for (const Sig& s : sigs) {
    if (s.key == cfg.decode_key) decode = &s;
    if ((cfg.prefill_key.empty() && s.key.rfind("prefill", 0) == 0) ||
        s.key == cfg.prefill_key)
      prefill = &s;
  }
  if (!prefill || !decode) {
    std::fprintf(stderr, "need a prefill* and a '%s' signature\n",
                 cfg.decode_key.c_str());
    return 2;
  }
  int chunk = 0;
  for (const Port& p : prefill->in)
    if (p.name == "tokens") chunk = static_cast<int>(Elements(p.type));
  const int n_prompt = static_cast<int>(cfg.ids.size());
  if (n_prompt < 2 || n_prompt - 1 > chunk) {
    std::fprintf(stderr,
                 "prompt has %d tokens, prefill '%s' takes %d (the last prompt "
                 "token goes to decode)\n",
                 n_prompt, prefill->key.c_str(), chunk);
    return 2;
  }
  std::fprintf(stderr, "model %s: prefill '%s' chunk %d, decode '%s'\n",
               cfg.model.c_str(), prefill->key.c_str(), chunk,
               decode->key.c_str());

  LiteRtOptions options = nullptr;
  REQUIRE_OK(LiteRtCreateOptions(&options));
  REQUIRE_OK(LiteRtSetOptionsHardwareAccelerators(
      options, static_cast<LiteRtHwAcceleratorSet>(
                   amd ? (kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorCpu)
                       : kLiteRtHwAcceleratorCpu)));
#ifdef AMD_BENCH_GDN_CPU_OPS
  // CPU reference kernels for gated_delta_update / gdn_tril_inv (see
  // gdn_cpu_ops.cc).
  REQUIRE_OK(AmdBenchRegisterGdnCpuOps(options));
#endif
  const auto t_compile = Clock::now();
  LiteRtCompiledModel cm = nullptr;
  REQUIRE_OK(LiteRtCreateCompiledModel(env, model, options, &cm));
  const double compile_ms = Ms(t_compile, Clock::now());
  const long rss_after_compile = ProcKb("VmRSS:");

  int total_nodes = 0, npu_nodes = 0, npu_parts = 0;
  LiteRtDelegationMetricsConst metrics = nullptr;
  if (LiteRtCompiledModelGetDelegationMetrics(cm, &metrics) ==
      kLiteRtStatusOk) {
    LiteRtParamIndex na = 0;
    REQUIRE_OK(LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total_nodes));
    REQUIRE_OK(LiteRtGetNumDelegationMetricsAccelerators(metrics, &na));
    for (LiteRtParamIndex i = 0; i < na; ++i) {
      LiteRtAcceleratorDelegationMetricsConst a = nullptr;
      LiteRtHwAcceleratorSet type = 0;
      int nodes = 0, parts = 0;
      REQUIRE_OK(LiteRtGetDelegationMetricsAccelerator(metrics, i, &a));
      REQUIRE_OK(LiteRtGetAcceleratorDelegationMetricsHardwareType(a, &type));
      REQUIRE_OK(
          LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(a, &nodes));
      REQUIRE_OK(
          LiteRtGetAcceleratorDelegationMetricsPartitionCount(a, &parts));
      if (!(type & kLiteRtHwAcceleratorCpu)) {
        npu_nodes += nodes;
        npu_parts += parts;
      }
    }
  }
  std::fprintf(stderr,
               "compiled in %.0f ms; non-CPU accelerator: %d nodes in %d "
               "partition(s) of %d total\n",
               compile_ms, npu_nodes, npu_parts, total_nodes);

  auto requirements = [&](const Sig& s, bool input, size_t idx) {
    LiteRtTensorBufferRequirements req = nullptr;
    if (input)
      REQUIRE_OK(LiteRtGetCompiledModelInputBufferRequirements(cm, s.index, idx,
                                                               &req));
    else
      REQUIRE_OK(LiteRtGetCompiledModelOutputBufferRequirements(cm, s.index,
                                                                idx, &req));
    return req;
  };
  auto make = [&](const Sig& s, bool input, size_t idx,
                  LiteRtTensorBufferType type) {
    const Port& p = input ? s.in[idx] : s.out[idx];
    size_t bytes = 0;
    REQUIRE_OK(LiteRtGetTensorBufferRequirementsBufferSize(
        requirements(s, input, idx), &bytes));
    LiteRtTensorBuffer b = nullptr;
    REQUIRE_OK(LiteRtCreateManagedTensorBuffer(env, type, &p.type, bytes, &b));
    return b;
  };

  // The kv caches are shared by prefill and decode. In host memory there is one
  // buffer per tensor, used in place as input and output. As HIP device buffers
  // they stay in GPU memory, in two sets that swap roles after every run (the
  // inputs read one set, the outputs write the other), so no program reads and
  // writes the same buffer.
  bool device_kv = false;
  for (size_t i = 0; i < decode->in.size() && cfg.device_kv != 0; ++i) {
    if (decode->in[i].name.rfind("kv_cache", 0) != 0) continue;
    LiteRtTensorBufferRequirements req = requirements(*decode, true, i);
    int n = 0;
    REQUIRE_OK(
        LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(req, &n));
    for (int t = 0; t < n; ++t) {
      LiteRtTensorBufferType type = kLiteRtTensorBufferTypeUnknown;
      REQUIRE_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
          req, t, &type));
      device_kv = device_kv || type == amd::kHipTensorBufferType;
    }
    break;
  }
  if (cfg.device_kv == 1 && !device_kv) {
    std::fprintf(stderr,
                 "--device_kv=1: the kv cache inputs do not accept AMD HIP "
                 "device buffers\n");
    return 2;
  }
  std::fprintf(stderr, "kv cache: %s\n",
               device_kv ? "HIP device buffers, two sets swapped every run"
                         : "host memory, in place");
  const LiteRtTensorBufferType kv_type =
      device_kv ? amd::kHipTensorBufferType : kLiteRtTensorBufferTypeHostMemory;
  std::map<std::string, LiteRtTensorBuffer> kv[2];
  auto kv_buffer = [&](int set, const Sig& s, bool input, size_t idx) {
    const Port& p = input ? s.in[idx] : s.out[idx];
    // The attention caches of an in-place program are one buffer; the other
    // states still swap (GDN too, unless --state_inplace=1).
    const bool shared =
        (cfg.kv_inplace && (p.name.rfind("kv_cache_k_", 0) == 0 ||
                            p.name.rfind("kv_cache_v_", 0) == 0)) ||
        (cfg.state_inplace && p.name.rfind("kv_cache_r_", 0) == 0);
    auto& m = kv[device_kv && !shared ? set : 0];
    auto it = m.find(p.name);
    if (it != m.end()) return it->second;
    LiteRtTensorBuffer buf = make(s, input, idx, kv_type);
    size_t bytes = 0;
    REQUIRE_OK(LiteRtGetTensorBufferPackedSize(buf, &bytes));
    Fill(buf, nullptr, bytes);
    m[p.name] = buf;
    return buf;
  };

  // Buffers of one signature for the run with kv set `cur` as input (in[cur],
  // out[cur]).
  struct Bound {
    std::vector<LiteRtTensorBuffer> in[2], out[2];
    LiteRtTensorBuffer tokens = nullptr, pos = nullptr, logits = nullptr;
    size_t logits_n = 0;
    // An attention mask input ([.., rows, cols], bool: true where a query row
    // attends a cache slot).
    LiteRtTensorBuffer mask = nullptr;
    int mask_rows = 0, mask_cols = 0;
  };
  auto bind = [&](const Sig& s) {
    Bound b;
    std::vector<LiteRtTensorBuffer> other_in(s.in.size()),
        other_out(s.out.size());
    for (size_t i = 0; i < s.in.size(); ++i) {
      if (s.in[i].name.rfind("kv_cache", 0) == 0) continue;
      other_in[i] = make(s, true, i, kLiteRtTensorBufferTypeHostMemory);
      size_t bytes = 0;
      REQUIRE_OK(LiteRtGetTensorBufferPackedSize(other_in[i], &bytes));
      Fill(other_in[i], nullptr, bytes);  // inputs the benchmark does not set
                                          // (such as param_tensor) stay zero
      if (s.in[i].name == "tokens") b.tokens = other_in[i];
      if (s.in[i].name == "input_pos") b.pos = other_in[i];
      if (s.in[i].name == "mask") {
        const auto& t = s.in[i].type;
        if (t.element_type != kLiteRtElementTypeBool || t.layout.rank < 2 ||
            bytes != Elements(t)) {
          std::fprintf(
              stderr,
              "the 'mask' input must be a bool tensor [.., rows, cols]\n");
          std::exit(2);
        }
        b.mask = other_in[i];
        b.mask_rows = static_cast<int>(t.layout.dimensions[t.layout.rank - 2]);
        b.mask_cols = static_cast<int>(t.layout.dimensions[t.layout.rank - 1]);
      }
    }
    for (size_t j = 0; j < s.out.size(); ++j) {
      if (s.out[j].name.rfind("kv_cache", 0) == 0) continue;
      other_out[j] = make(s, false, j, kLiteRtTensorBufferTypeHostMemory);
      if (s.out[j].name == "logits") {
        b.logits = other_out[j];
        b.logits_n = Elements(s.out[j].type);
      }
    }
    for (int cur = 0; cur < 2; ++cur) {
      for (size_t i = 0; i < s.in.size(); ++i)
        b.in[cur].push_back(other_in[i] ? other_in[i]
                                        : kv_buffer(cur, s, true, i));
      for (size_t j = 0; j < s.out.size(); ++j) {
        b.out[cur].push_back(other_out[j] ? other_out[j]
                                          : kv_buffer(1 - cur, s, false, j));
      }
    }
    return b;
  };
  Bound pf = bind(*prefill);
  Bound dc = bind(*decode);
  int cur = 0;  // the kv set the next run reads
  auto invoke = [&](const Sig& s, Bound& b) {
    REQUIRE_OK(LiteRtRunCompiledModel(
        cm, static_cast<LiteRtParamIndex>(s.index), b.in[cur].size(),
        b.in[cur].data(), b.out[cur].size(), b.out[cur].data()));
    if (device_kv) cur ^= 1;
  };
  auto reset_kv = [&] {
    for (auto& set : kv) {
      for (auto& e : set) {
        size_t bytes = 0;
        REQUIRE_OK(LiteRtGetTensorBufferPackedSize(e.second, &bytes));
        Fill(e.second, nullptr, bytes);
      }
    }
    cur = 0;
  };
  // Causal mask for a model with a 'mask' input: query row r attends cache
  // slots 0..row_pos[r].
  auto set_mask = [&](const Bound& b, const std::vector<int>& row_pos) {
    if (!b.mask) return;
    std::vector<uint8_t> m(
        static_cast<size_t>(b.mask_rows) * static_cast<size_t>(b.mask_cols), 0);
    for (int r = 0; r < b.mask_rows; ++r) {
      const int last =
          std::min(row_pos[static_cast<size_t>(r)], b.mask_cols - 1);
      std::fill_n(m.begin() + static_cast<long>(r) * b.mask_cols, last + 1,
                  static_cast<uint8_t>(1));
    }
    Fill(b.mask, m.data(), m.size());
  };
  if (!dc.logits) {
    std::fprintf(stderr, "the decode signature has no 'logits' output\n");
    return 2;
  }

  if (cfg.pp > 0 || cfg.tg > 0) {
    // pp<N> / tg<M> at a given depth, matching the ORT / Qwen3.8 benchmarks:
    // the KV cache is zeroed and the positions start at `depth` (the mask lets
    // each row see slots 0..its position), so N tokens are prefilled in chunks,
    // or M tokens are decoded, against a zeroed context of `depth` slots. No
    // tokens are computed for the depth. The first run is a warm-up.
    int capacity = 0;
    for (const Port& p : decode->in) {
      if (p.name.rfind("kv_cache", 0) == 0)
        capacity = static_cast<int>(p.type.layout.dimensions[1]);
    }
    if (dc.mask)
      capacity = dc.mask_cols;  // the mask has one column per cache slot
    if (cfg.depth % chunk != 0 || cfg.pp % chunk != 0 ||
        cfg.depth + std::max(cfg.pp, cfg.tg) > capacity) {
      std::fprintf(stderr,
                   "--depth and --pp must be multiples of the %d token chunk "
                   "and fit the %d token cache\n",
                   chunk, capacity);
      return 2;
    }
    auto token_at = [](int position) {
      return static_cast<int32_t>(1000 + (position * 37) % 20000);
    };
    auto prefill_chunk = [&](int start) {
      std::vector<int32_t> tokens(static_cast<size_t>(chunk)),
          pos(static_cast<size_t>(chunk));
      for (int i = 0; i < chunk; ++i) {
        pos[static_cast<size_t>(i)] = start + i;
        tokens[static_cast<size_t>(i)] = token_at(start + i);
      }
      Fill(pf.tokens, tokens.data(), tokens.size() * sizeof(int32_t));
      Fill(pf.pos, pos.data(), pos.size() * sizeof(int32_t));
      set_mask(pf, std::vector<int>(pos.begin(), pos.end()));
      invoke(*prefill, pf);
    };
    auto decode_step = [&](int32_t token, int position) {
      Fill(dc.tokens, &token, sizeof(token));
      Fill(dc.pos, &position, sizeof(position));
      set_mask(dc,
               std::vector<int>(static_cast<size_t>(dc.mask_rows), position));
      invoke(*decode, dc);
      void* addr = nullptr;
      REQUIRE_OK(LiteRtLockTensorBuffer(dc.logits, &addr,
                                        kLiteRtTensorBufferLockModeRead));
      const float* l = static_cast<const float*>(addr);
      const int32_t next =
          static_cast<int32_t>(std::max_element(l, l + dc.logits_n) - l);
      REQUIRE_OK(LiteRtUnlockTensorBuffer(dc.logits));
      return next;
    };
    std::vector<double> pp_runs, tg_runs;
    for (int run = 0; run <= cfg.runs; ++run) {
      if (cfg.pp > 0) {
        reset_kv();
        const auto t0 = Clock::now();
        for (int s = 0; s < cfg.pp; s += chunk) prefill_chunk(cfg.depth + s);
        const double ms = Ms(t0, Clock::now());
        if (run > 0) pp_runs.push_back(cfg.pp * 1000.0 / ms);
        std::fprintf(stderr, "pp%d run %d%s: %.1f tok/s (%.1f ms)\n", cfg.pp,
                     run, run == 0 ? " (warmup)" : "", cfg.pp * 1000.0 / ms,
                     ms);
      }
      if (cfg.tg > 0) {
        reset_kv();
        int32_t next = token_at(cfg.depth);
        const auto t0 = Clock::now();
        for (int i = 0; i < cfg.tg; ++i)
          next = decode_step(next, cfg.depth + i);
        const double ms = Ms(t0, Clock::now());
        if (run > 0) tg_runs.push_back(cfg.tg * 1000.0 / ms);
        std::fprintf(stderr, "tg%d run %d%s: %.2f tok/s (%.2f ms/token)\n",
                     cfg.tg, run, run == 0 ? " (warmup)" : "",
                     cfg.tg * 1000.0 / ms, ms / cfg.tg);
      }
    }
    auto stats = [](const std::vector<double>& v, double* mean, double* sd) {
      *mean = *sd = 0;
      if (v.empty()) return;
      for (double x : v) *mean += x;
      *mean /= static_cast<double>(v.size());
      for (double x : v) *sd += (x - *mean) * (x - *mean);
      *sd = std::sqrt(*sd / static_cast<double>(v.size()));
    };
    double pm, ps, tm, ts;
    stats(pp_runs, &pm, &ps);
    stats(tg_runs, &tm, &ts);
    std::ostringstream js;
    js << "{\n \"model\": \"" << cfg.model << "\",\n \"accelerator\": \""
       << cfg.accelerator << "\",\n"
       << " \"compile_ms\": " << compile_ms
       << ",\n \"offloaded_partitions\": " << npu_parts
       << ",\n \"depth\": " << cfg.depth << ",\n \"pp\": " << cfg.pp
       << ",\n \"pp_tok_s_mean\": " << pm << ",\n \"pp_tok_s_std\": " << ps
       << ",\n \"tg\": " << cfg.tg << ",\n \"tg_tok_s_mean\": " << tm
       << ",\n \"tg_tok_s_std\": " << ts
       << ",\n \"vmhwm_kb\": " << ProcKb("VmHWM:") << "\n}\n";
    std::fputs(js.str().c_str(), stdout);
    if (!cfg.json.empty()) std::ofstream(cfg.json) << js.str();
    std::fprintf(stderr,
                 "RESULT %s: pp%d@d%d %.1f +- %.1f tok/s | tg%d@d%d %.2f +- "
                 "%.2f tok/s\n",
                 cfg.accelerator.c_str(), cfg.pp, cfg.depth, pm, ps, cfg.tg,
                 cfg.depth, tm, ts);
    return 0;
  }

  std::vector<double> prefill_ms_runs, decode_ms_runs;
  std::vector<std::vector<double>> step_ms_runs;
  std::vector<int32_t> generated;
  for (int run = 0; run < cfg.runs; ++run) {
    // Reset the caches so each run starts from an empty context.
    reset_kv();
    std::vector<int32_t> tokens(static_cast<size_t>(chunk), cfg.pad_id),
        pos(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = i;
    // A model with a mask marks padding by a position that does not increase
    // (its linear-attention state skips those tokens), so the padding repeats
    // the last prompt position.
    if (pf.mask) {
      for (int i = n_prompt - 1; i < chunk; ++i)
        pos[static_cast<size_t>(i)] = cfg.pad_pos_zero ? 0 : n_prompt - 2;
    }
    for (int i = 0; i < n_prompt - 1; ++i)
      tokens[static_cast<size_t>(i)] = cfg.ids[static_cast<size_t>(i)];
    Fill(pf.tokens, tokens.data(), tokens.size() * sizeof(int32_t));
    Fill(pf.pos, pos.data(), pos.size() * sizeof(int32_t));
    set_mask(pf, std::vector<int>(pos.begin(), pos.end()));

    const auto t0 = Clock::now();
    invoke(*prefill, pf);
    const double prefill_ms = Ms(t0, Clock::now());

    generated.clear();
    std::vector<double> steps;
    int32_t next = cfg.ids[static_cast<size_t>(n_prompt - 1)];
    int position = n_prompt - 1;
    const auto t1 = Clock::now();
    for (int step = 0; step < cfg.decode_tokens; ++step) {
      const auto s0 = Clock::now();
      Fill(dc.tokens, &next, sizeof(next));
      Fill(dc.pos, &position, sizeof(position));
      set_mask(dc,
               std::vector<int>(static_cast<size_t>(dc.mask_rows), position));
      invoke(*decode, dc);
      void* addr = nullptr;
      REQUIRE_OK(LiteRtLockTensorBuffer(dc.logits, &addr,
                                        kLiteRtTensorBufferLockModeRead));
      const float* l = static_cast<const float*>(addr);
      next = static_cast<int32_t>(std::max_element(l, l + dc.logits_n) - l);
      if (std::getenv("LLM_BENCH_TOP2")) {
        // Diagnostic: top-2 logits per step (greedy margin).
        int32_t second = next == 0 ? 1 : 0;
        for (size_t j = 0; j < dc.logits_n; ++j)
          if (static_cast<int32_t>(j) != next && l[j] > l[second])
            second = static_cast<int32_t>(j);
        std::fprintf(stderr,
                     "TOP2 step %d: %d (%.4f) vs %d (%.4f) margin %.4f\n", step,
                     next, l[next], second, l[second], l[next] - l[second]);
      }
      REQUIRE_OK(LiteRtUnlockTensorBuffer(dc.logits));
      steps.push_back(Ms(s0, Clock::now()));
      generated.push_back(next);
      ++position;
    }
    const double decode_ms = Ms(t1, Clock::now());
    prefill_ms_runs.push_back(prefill_ms);
    decode_ms_runs.push_back(decode_ms);
    step_ms_runs.push_back(steps);
    std::fprintf(
        stderr,
        "run %d: prefill %.1f ms (%d tokens), decode %d tokens %.1f ms\n", run,
        prefill_ms, n_prompt - 1, cfg.decode_tokens, decode_ms);
  }

  const size_t best = static_cast<size_t>(
      std::min_element(prefill_ms_runs.begin(), prefill_ms_runs.end()) -
      prefill_ms_runs.begin());
  const size_t bestd = static_cast<size_t>(
      std::min_element(decode_ms_runs.begin(), decode_ms_runs.end()) -
      decode_ms_runs.begin());
  std::vector<double> steps = step_ms_runs[bestd];
  std::sort(steps.begin(), steps.end());
  auto pct = [&](double q) {
    return steps.empty()
               ? 0.0
               : steps[std::min(steps.size() - 1,
                                static_cast<size_t>(q * steps.size()))];
  };
  std::ostringstream js;
  js << "{\n \"model\": \"" << cfg.model << "\",\n \"accelerator\": \""
     << cfg.accelerator << "\",\n"
     << " \"compile_ms\": " << compile_ms
     << ",\n \"total_nodes\": " << total_nodes
     << ",\n \"offloaded_nodes\": " << npu_nodes
     << ",\n \"offloaded_partitions\": " << npu_parts
     << ",\n \"prompt_tokens\": " << n_prompt
     << ",\n \"prefill_tokens\": " << n_prompt - 1
     << ",\n \"prefill_chunk\": " << chunk
     << ",\n \"prefill_ms\": " << prefill_ms_runs[best]
     << ",\n \"prefill_tok_s\": "
     << (n_prompt - 1) * 1000.0 / prefill_ms_runs[best]
     << ",\n \"prefill_tok_s_full_chunk\": "
     << chunk * 1000.0 / prefill_ms_runs[best]
     << ",\n \"decode_tokens\": " << cfg.decode_tokens
     << ",\n \"decode_ms\": " << decode_ms_runs[bestd]
     << ",\n \"decode_tok_s\": "
     << cfg.decode_tokens * 1000.0 / decode_ms_runs[bestd]
     << ",\n \"decode_step_ms_p50\": " << pct(0.5)
     << ",\n \"decode_step_ms_p90\": " << pct(0.9) << ",\n \"ttft_ms\": "
     << prefill_ms_runs[best] +
            (step_ms_runs[bestd].empty() ? 0.0 : step_ms_runs[bestd][0])
     << ",\n \"vmrss_after_compile_kb\": " << rss_after_compile
     << ",\n \"vmhwm_kb\": " << ProcKb("VmHWM:") << ",\n \"generated_ids\": [";
  for (size_t i = 0; i < generated.size(); ++i)
    js << (i ? ", " : "") << generated[i];
  js << "]\n}\n";
  std::fputs(js.str().c_str(), stdout);
  if (!cfg.json.empty()) std::ofstream(cfg.json) << js.str();
  return 0;
}
