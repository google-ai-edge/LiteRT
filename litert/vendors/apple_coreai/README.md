<!-- Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

# Apple Core AI Support for LiteRT

LiteRT integrates with Apple Core AI to run models on the Apple Neural Engine on
Apple silicon. Models are compiled ahead of time (on Linux or macOS) into the
device-independent (portable) Core AI format (`.aimodel`) and carried inside the
`.tflite` file as an LCAI container in the model's `DISPATCH_OP`s. At run time,
LiteRT's Core AI dispatch library (`libLiteRtDispatch_AppleCoreAI`) runs them
through Core AI, which specializes the model for the device on first load and
caches it. Running on device requires Apple silicon with macOS 27.0 or iOS 27.0
or newer.

The portable Core AI format is the recommended default and the most widely
tested path. LiteRT also has early support for pre-specializing a model ahead of
time for one Apple SoC, which skips the specialization on first load; see
[device specialization](DEVICE_SPECIALIZATION.md).

To run LLMs such as Gemma on the Neural Engine without building anything, see
[LiteRT-LM on NPU: Apple](https://developers.google.com/edge/litert/next/litert_lm_npu#apple).

## How it works

*   **Portable AOT compilation (default):** Lowers a `.tflite` model to a
    portable `.aimodel` bundle on Linux or macOS; Core AI specializes it on
    first load.
*   **Optional SoC pre-specialization:** On macOS, Apple's
    `coreai-build compile` can pre-specialize a model for one Apple SoC
    (`.aimodelc`). Support is early—a pre-specialized model only loads on that
    SoC and may fail to load on a different macOS minor version (seen with 27.0
    vs. 27.2)—so prefer the portable model by default; see
    [device specialization](DEVICE_SPECIALIZATION.md).
*   **Dispatch runtime & options:** `libLiteRtDispatch_AppleCoreAI` targets the
    Neural Engine (`NeuralEngine`, or `Auto` / other compute units if needed)
    and exposes model cache options (see
    [`litert_apple_coreai_options.h`](../../c/options/litert_apple_coreai_options.h))
    to keep extracted bundles and Core AI's specialization cache across runs.

## Install

Install LiteRT and the Apple Core AI vendor SDK (Python 3.11+). On macOS arm64
the SDK ships `libLiteRtDispatch_AppleCoreAI.dylib` and installs Apple's
`coreai-core` Python SDK; on Linux x86_64 it installs `coreai-core` for AOT
compilation:

```shell
pip install ai-edge-litert-nightly ai-edge-litert-sdk-apple-coreai-nightly
```

Locate the installed dispatch library directory in Python:

```python
import ai_edge_litert_sdk_apple_coreai

dispatch_dir = ai_edge_litert_sdk_apple_coreai.get_dispatch_lib_dir()
```

## Quick start

Compile a `.tflite` model to a portable Core AI model (on Linux or macOS):

```python
from ai_edge_litert.aot import aot_compile
from ai_edge_litert.aot.vendors.apple_coreai import apple_coreai_backend  # registers the backend
from ai_edge_litert.aot.vendors.apple_coreai import target as apple_coreai_target

result = aot_compile.aot_compile(
    "/path/to/model.tflite",
    output_dir="/path/to/out",
    target=apple_coreai_target.Target(),
)
backend, compiled_model = result.models_with_backend[0]
```

Or from the command line:

```shell
bazel run //litert/python/aot:aot_compile_main -- \
  --input_model=/path/to/model.tflite \
  --output_model=/path/to/model_apple_coreai.tflite \
  --backend=apple_coreai \
  --soc_model=APPLE_SILICON
```

Run the compiled model on the Neural Engine on macOS through
`libLiteRtDispatch_AppleCoreAI`:

```python
import ai_edge_litert_sdk_apple_coreai
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.environment import Environment
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import AppleCoreAiComputeUnit, AppleCoreAiOptions, Options

environment = Environment.create(
    dispatch_library_path=str(
        ai_edge_litert_sdk_apple_coreai.get_dispatch_lib_dir()
    )
)
options = Options(
    hardware_accelerators=HardwareAccelerator.NPU,
    apple_coreai_options=AppleCoreAiOptions(
        compute_unit=AppleCoreAiComputeUnit.NEURAL_ENGINE,
    ),
)
with CompiledModel.from_file(
    str(compiled_model.path), environment=environment, options=options
) as model:
  assert model.is_fully_accelerated()
```

To target the GPU or let Core AI decide instead, set `compute_unit` to
`AppleCoreAiComputeUnit.GPU` or `AppleCoreAiComputeUnit.AUTO`. For full
input/output buffer usage, model cache persistence, and C++ tools (`run_model` /
`benchmark_model`), see the
[Python AOT user guide](../../python/aot/vendors/apple_coreai/README.md),
[dispatch runtime design](dispatch/DESIGN.md), and
[LCAI tools](tools/README.md).

## Documentation

*   [Vendor design](DESIGN.md) — architecture, data flow, and directory layout.
*   [Device specialization](DEVICE_SPECIALIZATION.md) — optional per-SoC
    compilation with `coreai-build`.
*   [Dispatch runtime design](dispatch/DESIGN.md) — C++ dispatch layer, Swift
    wrapper, and runtime options.
*   [LCAI tools](tools/README.md) — standalone `.aimodel` conversion and
    `run_model` / `benchmark_model`.
*   [LCAI container format](schema/README.md) — FlatBuffer manifest schema and
    byte layout.
*   [Python AOT user guide](../../python/aot/vendors/apple_coreai/README.md) —
    compiling, running on macOS, and model cache usage.
*   [Python AOT design](../../python/aot/vendors/apple_coreai/DESIGN.md) —
    backend registration, options, and compiler plugin.
