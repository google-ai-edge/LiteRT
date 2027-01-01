# Apple CoreAI LCAI tools

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

Turn **any** compiled CoreAI model (an `.aimodel` bundle directory) into a
LiteRT model that runs on Apple silicon through the Apple CoreAI dispatch
library, without the LiteRT CoreAI compiler:

```text
model.aimodel ──aimodel_to_lcai──▶ model.lcai ──lcai_to_tflite──▶ model.tflite
   (CoreAI SDK)      (Python)       (LCAI container)   (C++)      (DISPATCH_OP model)
```

*   [`aimodel_to_lcai`](aimodel_to_lcai.py) reads the bundle's functions and
    ports with the public CoreAI SDK API and packs the bundle into an
    [LCAI container](../schema/README.md).
*   [`lcai_to_tflite`](lcai_to_tflite.cc) wraps the container in a `.tflite`
    model with exactly the layout `ApplyPlugin` gives models compiled by a
    LiteRT compiler plugin, so the dispatch runtime sees the same contract it
    will see for compiler output.

Both steps can run on Linux; only running the resulting model needs a Mac.

[`aimodel_device_compiler`](aimodel_device_compiler.py) compiles a bundle for
one Apple SoC on a Mac; see [device specialization](../DEVICE_SPECIALIZATION.md).

Design notes for this directory are in [DESIGN.md](DESIGN.md).

## Step 1: `.aimodel` → `.lcai`

```shell
bazel build //litert/vendors/apple_coreai/tools:aimodel_to_lcai
TOOLS=bazel-bin/litert/vendors/apple_coreai/tools

$TOOLS/aimodel_to_lcai \
  --aimodel=/path/to/model.aimodel \
  --output=/path/to/model.lcai \
  [--functions=main,decode]
```

*   `--functions` selects functions and fixes their order (the order of the
    signatures in the final model). By default every function of the bundle is
    used, in bundle order.
*   On success the port contract is printed, for example
    `main(x: Float32[2,2]) -> (y: Float32[2,2])`. On failure the reason is
    printed to stderr, the exit status is 1 and `--output` is not touched.

## Step 2: `.lcai` → `.tflite`

```shell
bazel build //litert/vendors/apple_coreai/tools:lcai_to_tflite

$TOOLS/lcai_to_tflite --lcai=/path/to/model.lcai --output=/path/to/model.tflite
```

`lcai_to_tflite` is a thin CLI over
[`BuildDispatchModelFromLcai`](lcai_dispatch_model.h). For each function of the
container, in manifest order, the model has:

| Element      | Content                                                         |
| ------------ | --------------------------------------------------------------- |
| Subgraph     | Named after the function. Inputs and outputs are tensors named, typed and shaped after the function's ports, in port order. |
| Operator     | One `CUSTOM` op with custom code `DISPATCH_OP` that consumes every input and produces every output. Its custom options (flexbuffer) are `{name = <function>, bytecode_offset, bytecode_size}`. |
| Signature    | Key = function name; input/output names = port names.           |

The container bytes are appended **once** after the flatbuffer, at an 8-byte
aligned offset, and every dispatch op points at them. The metadata entry
`LiteRtStamp` records the build stamp `Apple` / `APPLE_SILICON`.

## Step 3: run on an Apple-silicon Mac

Requirements: an Apple-silicon Mac on **macOS 27 or later** (the dispatch
library links the CoreAI framework; its minimum OS version is 27.0).

1.  Build the dispatch library and a runner:

    ```shell
    bazel build -c opt --config=macos_arm64 \
      //litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib \
      //litert/tools:run_model \
      //litert/tools:benchmark_model
    ```

2.  Put the dispatch library in a directory of its own. LiteRT searches
    `--dispatch_library_dir` recursively for `libLiteRtDispatch*` shared
    libraries (`.so` or, on Apple platforms, `.dylib`):

    ```shell
    mkdir -p /tmp/coreai_dispatch
    cp bazel-bin/litert/vendors/apple_coreai/dispatch/libLiteRtDispatch_AppleCoreAI.dylib \
      /tmp/coreai_dispatch/
    ```

3.  Run one signature (index = position of the function in the manifest):

    ```shell
    bazel-bin/litert/tools/run_model \
      --graph=/path/to/model.tflite \
      --accelerator=npu \
      --dispatch_library_dir=/tmp/coreai_dispatch \
      --signature_index=0 \
      --print_tensors \
      --apple_coreai_compute_unit=neural_engine
    ```

    `--input_dir` / `--output_dir` read and write `.raw` tensors named after
    the signature's inputs and outputs; without `--input_dir`, inputs are
    filled with random data. `--print_tensors` prints tensor shapes; add
    `--compare_numerical` to also print value statistics and samples.

4.  Benchmark:

    ```shell
    bazel-bin/litert/tools/benchmark_model \
      --graph=/path/to/model.tflite \
      --use_npu=true --use_cpu=false --require_full_delegation=true \
      --dispatch_library_path=/tmp/coreai_dispatch \
      --apple_coreai_compute_unit=neural_engine
    ```

Apple CoreAI runtime options (both runners; on iOS, pass
`--//litert/build_common:enable_ios_commandline_flags=true` when building so
`commandline_flag_copts()` preserves flag names):

| Flag                                    | Meaning                                  |
| --------------------------------------- | ---------------------------------------- |
| `--apple_coreai_compute_unit`           | `auto` (default), `cpu`, `gpu` or `neural_engine`. |
| `--apple_coreai_model_cache_directory`  | Where the bundle is extracted; default: the system temporary directory. |
| `--apple_coreai_keep_model_cache`       | Keep the extracted `.aimodel` and specialized CoreAI cache entry across runs. |

Debugging switches of the dispatch library, set through `AppleCoreAiOptions`:
`SetUseRuntimeOwnedBuffers(true)` offers runtime-owned (IOSurface-backed)
tensor buffers, `SetUseBorrowedIo(false)` copies inputs and outputs instead of
binding them zero-copy.

## Port contract

[`aimodel_manifest.manifest_from_asset`](aimodel_manifest.py) is the single
source of truth for the ports recorded in a container; the CoreAI compiler uses
the same function on the asset it compiles. It only uses
`coreai.authoring.AIModelAsset.load(path).summary(include_statistics=False)`
and the summary's `function_names`, `function_inputs(name)` and
`function_outputs(name)`.

Port types are reported as strings; for tensors (`coreai` 1.0.0):

```text
NDArray (<element type>)                        scalar, e.g. NDArray (Float32)
NDArray (<element type>, <d0> × <d1> × ...)     e.g. NDArray (Int8, 2 × 3)
```

The separator is `×` (U+00D7) and a dynamic dimension is `?`.

The manifest accepts exactly the element types the Apple CoreAI dispatch
runtime can bind to tensors. They are listed in
[`dispatch_element_types.txt`](dispatch_element_types.txt), and tests pin both
`aimodel_manifest.ELEMENT_TYPES` and the runtime's `MapElementType` to that
file:

CoreAI element type | LCAI / TFLite type
------------------- | ------------------
`Float32`           | `FLOAT32`
`Float16`           | `FLOAT16`
`Int32`             | `INT32`
`UInt8`             | `UINT8`
`Int64`             | `INT64`
`Int16`             | `INT16`
`Int8`              | `INT8`
`UInt64`            | `UINT64`
`UInt32`            | `UINT32`
`UInt16`            | `UINT16`
`Bool`              | `BOOL`

The tools reject, with an error naming the function and port:

*   dynamic dimensions (`?`): specialize the function to static shapes first;
*   element types the runtime cannot bind (`Int4`, `Int2`) and element types
    without an LCAI counterpart (`BFloat16`, `Float64`, `UInt4`, `UInt2`,
    `ComplexFloat32`, `Float8*`, `Float4*`);
*   non-tensor ports such as images (`Image (6 × 4, 32BGRA)`);
*   stateful functions (state handles are not listed among a function's inputs
    and outputs; they are detected through the summary's `function_states`,
    see `aimodel_manifest.function_state_names`);
*   unknown, duplicate or empty `--functions` selections;
*   in `lcai_to_tflite`: functions without outputs, ranks above 8 and
    dimensions above `INT32_MAX`, which TFLite tensors cannot represent.
    (`BuildDispatchModelFromLcai` itself accepts every LCAI element type.)

## Using the libraries

```python
from litert.vendors.apple_coreai.tools import aimodel_manifest
from litert.vendors.apple_coreai.tools import lcai_writer

functions = aimodel_manifest.manifest_from_asset(aimodel_path)
container = lcai_writer.write_lcai_container(aimodel_path, functions)  # bytes
lcai_writer.write_lcai_file(aimodel_path, lcai_path, functions)        # file
```

```c++
#include "litert/vendors/apple_coreai/tools/lcai_dispatch_model.h"

LITERT_ASSIGN_OR_RETURN(litert::OwningBufferRef<uint8_t> tflite,
                        litert::apple_coreai::BuildDispatchModelFromLcai(lcai));
```

## Tests

```shell
bazel test //litert/vendors/apple_coreai/tools/...
```

| Target                         | Covers                                     |
| ------------------------------ | ------------------------------------------ |
| `lcai_writer_test`             | Container layout, determinism, every writer and reader rejection. |
| `aimodel_manifest_test`        | Manifests of bundles compiled with the CoreAI SDK (all supported element types, ranks 0–8, multiple functions), every rejection, and the element-type table. |
| `lcai_dispatch_model_test`     | Model layout: subgraphs, signatures, dispatch options, aligned single asset, build stamp, errors. |
| `lcai_dispatch_model_e2e_test` | Built models run through `LiteRtCompiledModel` and the static Apple CoreAI dispatch API on the fake CoreAI runtime (`dispatch/testing`); the element-type table matches the runtime. |
| `aimodel_to_tflite_test`       | Both binaries end to end, checked with the TFLite schema. |

All tests run on Linux; nothing here exercises the real CoreAI framework, so
validate on a Mac with Step 3.
