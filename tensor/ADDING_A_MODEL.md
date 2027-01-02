# Adding a model

This guide shows how to add a text model from Hugging Face to the Tensor API and
check that it is correct. You write the model in C++ once. The CPU and GPU
backends then run it.

If the LiteRT converter already handles your model, use the converter. Use this
guide when it does not, or when you want to write and tune the model in C++.

The steps use [`models/qwen3`](models/qwen3) as the template. It is a complete
model built only from shared blocks. All commands run from the root of the
LiteRT repository.

## Before you start

*   **Bazel or CMake:** the commands below use Bazel, which has every backend
    and the tests. CMake can build the models for the CPU only; see
    [Using CMake](#using-cmake).
*   **Disk:** the first build downloads a compiler toolchain. Allow about 9 GB
    for it, plus space for build output and your checkpoint.
*   **Python:** you need `torch` and `transformers` to check your results.
*   **Tokens, not text:** the default build has no tokenizer. Turn your prompt
    into token IDs in Python and pass them with `--token_ids`.

## 1. Run an existing model

Download [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), then:

```bash
bazel build -c opt //tensor/models/qwen3:qwen3_main

bazel-bin/tensor/models/qwen3/qwen3_main \
    --model_dir=/path/to/Qwen3-0.6B \
    --token_ids=785,6722,315,9625,374 --max_new_tokens=32
```

The `Generated` line lists the output token IDs.

To try it without a checkpoint, use a small model with made-up weights. Its
vocabulary has 64 tokens, so use smaller IDs:

```bash
bazel-bin/tensor/models/qwen3/qwen3_main --synthetic=tiny --token_ids=1,3,5,2
```

## 2. Write the model

Copy the `models/qwen3` layout into `models/<name>/` and change each part:

| File | What it holds |
|---|---|
| `<name>_config` | The fields read from `config.json`. Reject settings you do not support, so that a wrong model fails instead of giving wrong output. |
| `<name>_weights` | The name, shape and load-time conversion of every weight. |
| `<name>_graph.h` | The model itself. |
| `<name>_forward_pass` | The layout of the key/value cache in each layer. |
| `<name>_runtime` | The end-of-text tokens and the chat format. |
| `<name>_main.cc` | The command line program. |
| `<name>_decoder` | Optional. Registers the model so that LiteRT-LM can run it. |
| `BUILD`, `testdata/` | The build targets, and the small files your tests need. |

Build the graph from the shared blocks in
[`models/common/transformer_blocks.h`](models/common/transformer_blocks.h), such
as `GqaAttention` and `GatedMlp`. The backends have faster kernels for these
blocks, so a model that uses them gets those kernels too.

For a first version, register only `XnnpackRuntimeBackend` in `<name>_main.cc`,
and remove `ml_drift_runtime_backend` from its `BUILD` dependencies. The model
then runs on the CPU, and you do not need to build the GPU code.

Look closely at anything that differs from Qwen3. These are easy to miss, and
the output often still looks reasonable:

*   extra scale factors on the embeddings, attention scores, residuals or logits
*   the position of each normalization, and its epsilon
*   the rotary embedding base and how many dimensions are rotated
*   whether the output layer shares its weights with the embedding
*   projections stored together in one weight

## 3. Compare with the original model

Generate reference tokens with Hugging Face, in FP32 on the CPU:

```python
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path, prompt, steps = sys.argv[1], sys.argv[2], 32
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()

prompt_ids = tokenizer(prompt).input_ids
ids = list(prompt_ids)
gaps = []
with torch.no_grad():
    for _ in range(steps):
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
        best, second = torch.topk(logits, 2).values.tolist()
        gaps.append(best - second)
        ids.append(int(logits.argmax()))

print("--token_ids=" + ",".join(map(str, prompt_ids)))
print("expected:", *ids[len(prompt_ids):])
print("gap between the top two tokens:", *(f"{gap:.4f}" for gap in gaps))
```

Run your program on the same token IDs. Add `--ignore_eos`, because the script
does not stop at the end-of-text token:

```bash
bazel-bin/tensor/models/<name>/<name>_main --model_dir=/path/to/model \
    --token_ids=<ids from the script> --max_new_tokens=32 --ignore_eos
```

Raise `--max_seq_len` (default 256) for longer prompts.

All 32 tokens should match. Try several prompts, including one token, a few
hundred tokens and some code.

If the outputs differ, find the first token that differs and look at the gap for
that step. Ignore the tokens after it, because they follow a different text. A
gap near zero is a tie that rounding can flip. Anything larger is a bug in the
model. Do not loosen the check to make it pass.

Get FP32 right before you try quantized weights (`--weights=q4_0` or
`--weights=int8`). Quantized output is expected to differ a little.

## 4. Add tests

Keep real checkpoints out of the repository. `models/qwen3` shows the two tests
every model should have:

*   `qwen3_config_test` parses a real `config.json` and checks that unsupported
    settings are rejected.
*   `qwen3_runtime_test` compares a tiny model with logits saved from Hugging
    Face, and runs the shared test suite. The suite also checks that decoding
    from saved state gives the same result as running the whole sequence.

To get reference logits for your model, save a tiny version of it with random
weights. The files are small enough to check in under `testdata/`:

```python
import json, sys, torch
from transformers import AutoConfig, AutoModelForCausalLM

config = AutoConfig.from_pretrained(sys.argv[1])
# Shrink the model. Use the size fields that your config.json has.
config.update(dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                   num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=8))
if getattr(config, "layer_types", None):
    config.layer_types = config.layer_types[:2]
# The default random weights are so small that they hide mistakes.
config.initializer_range = 0.3
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32).eval()
model.save_pretrained("testdata/tiny")

token_ids = [1, 3, 5, 2, 7, 11]
with torch.no_grad():
    logits = model(torch.tensor([token_ids]), use_cache=False).logits[0]
with open("testdata/tiny/expected.json", "w") as f:
    json.dump({"token_ids": token_ids, "logits": logits.tolist()}, f)
```

List these files in the `data` of the test's `BUILD` target. In the test, find
the directory through one of the files:

```cpp
#include "tensor/models/common/testing/test_file_util.h"

const std::filesystem::path config =
    common::testing::TestSrcPath("<name>/testdata/tiny/config.json");
options.model_dir = config.parent_path().string();
options.load_tokenizer = false;
```

Then compare the output of `Prefill` with the saved logits. `models/qwen3`
allows a difference of about `1e-4` on the CPU. If your model mixes layer types,
keep at least one layer of each type.

```bash
bazel test -c opt //tensor/models/<name>:<name>_config_test \
    //tensor/models/<name>:<name>_runtime_test
```

Check that the tests can fail. Skip one normalization in the graph, and make
sure that the comparison test reports it.

## 5. Add a GPU

Register `MlDriftRuntimeBackend` the way `qwen3_main.cc` does, then run with
`--backend=ml_drift`. Repeat step 3. `--fp16=false` rules out rounding when you
are looking for a difference.

## Using CMake

CMake builds the models with the XNNPACK backend, so they run on the CPU only.
The tests need Bazel.

```bash
cmake -S litert -B cmake_build -DCMAKE_BUILD_TYPE=Release \
    -DLITERT_TENSOR_BUILD_MODELS=ON
cmake --build cmake_build --target qwen3_main --parallel

cmake_build/tensor/models/qwen3_main --synthetic=tiny --token_ids=1,3,5,2
```

The build needs about 14 GB of disk. To add your model, put
`litert_tensor_add_model(<name>)` at the end of
[`models/CMakeLists.txt`](models/CMakeLists.txt). It expects the file names from
step 2, and `<name>_main.cc` must leave the other backends out when
`LITERT_TENSOR_XNNPACK_ONLY` is defined, as `qwen3_main.cc` does.

## Contributing your model

See
[CONTRIBUTING.md](https://github.com/google-ai-edge/LiteRT/blob/main/CONTRIBUTING.md).
Please include the model revision you tested, the prompts, how many tokens
matched and the devices you used.
