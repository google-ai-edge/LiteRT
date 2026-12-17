# Apple CoreAI AOT backend

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This package plugs Apple CoreAI into the LiteRT Python AOT flow
(`aot_compile`). It lowers a `.tflite` model to a CoreAI `.aimodel` bundle and
packs it into the model's `DISPATCH_OP`s (as an
[LCAI container](../../../../vendors/apple_coreai/schema/README.md)).

## Design

See [DESIGN.md](DESIGN.md) for how the backend, the in-process compiler plugin
and the compiler fit together, and for the design of each subdirectory.

## Default: portable model

```python
from litert.python.aot import aot_compile as aot_compile_lib
from litert.python.aot.vendors.apple_coreai import apple_coreai_backend  # registers the backend
from litert.python.aot.vendors.apple_coreai import target as apple_coreai_target

result = aot_compile_lib.aot_compile(
    "/path/to/model.tflite",
    output_dir="/path/to/out",
    target=apple_coreai_target.Target(),
)
backend, compiled_model = result.models_with_backend[0]
```

This works on Linux and macOS. The model carries the portable `.aimodel`
bundle; CoreAI compiles it for the device when the model is first loaded, and
caches the result.

### Compile from the command line (`aot_compile_main`)

To compile a `.tflite` model without writing a Python script, run the unified
LiteRT Python AOT CLI (`//litert/python/aot:aot_compile_main`) on Linux or
macOS:

```shell
bazel run //litert/python/aot:aot_compile_main -- \
  --input_model=/path/to/model.tflite \
  --output_model=/path/to/model_apple_coreai.tflite \
  --backend=apple_coreai \
  --soc_model=APPLE_SILICON \
  --backend_option=precision=fp16
```

`--model`, `--o`, `--soc_manufacturer`, and `--subgraphs` are also accepted as
aliases matching `//litert/tools:apply_plugin_main`.

## Device-specialized model

On a Mac, `Target(soc_model="h18p")` compiles for one Apple SoC ahead of time;
see [device specialization](../../../../vendors/apple_coreai/DEVICE_SPECIALIZATION.md).
`//litert/python/aot/vendors/apple_coreai:specialize_tflite` does the same, on a
Mac, for a model already compiled as a portable model.

## Compile and run on a Mac (Python)

On a Mac you can compile a model and run it with the LiteRT Python
`CompiledModel` API on the CoreAI dispatch runtime
(`libLiteRtDispatch_AppleCoreAI.dylib`), in the same program.

### Compile

```python
import numpy as np

from litert.python.aot import aot_compile as aot_compile_lib
# Importing the backend registers it with `aot_compile`. Without this import,
# `aot_compile` fails with "Unsupported backend id: apple_coreai".
from litert.python.aot.vendors.apple_coreai import apple_coreai_backend  # registers the backend
from litert.python.aot.vendors.apple_coreai import target as apple_coreai_target
from litert.python.litert_wrapper.compiled_model_wrapper import compiled_model as compiled_model_lib
from litert.python.litert_wrapper.compiled_model_wrapper import options as options_lib
from litert.python.litert_wrapper.environment_wrapper import environment as environment_lib

result = aot_compile_lib.aot_compile(
    "/path/to/model.tflite",
    output_dir="/path/to/out",
    target=apple_coreai_target.Target(
        soc_model=apple_coreai_target.SocModel.APPLE_SILICON
    ),
)
backend, compiled = result.models_with_backend[0]
# compiled.path is /path/to/out/model_Apple_APPLE_SILICON_apply_plugin.tflite
```

The output file is `<output_dir>/<input name>_<target>_apply_plugin.tflite`,
where `<target>` is `Apple_APPLE_SILICON`. Check `result.failed_backends` for
targets that did not compile.

### Run

```python
environment = environment_lib.Environment.create(
    dispatch_library_path="/path/to/dir/with/dispatch/dylib"
)
options = options_lib.Options(
    hardware_accelerators=options_lib.HardwareAccelerator.NPU,
    apple_coreai_options=options_lib.AppleCoreAiOptions(
        compute_unit=options_lib.AppleCoreAiComputeUnit.NEURAL_ENGINE,
        model_cache_directory="/path/to/persistent/cache",
        keep_model_cache=True,
    ),
)
with compiled_model_lib.CompiledModel.from_file(
    str(compiled.path), environment=environment, options=options
) as model:
  input_buffers = model.create_input_buffers(0)
  output_buffers = model.create_output_buffers(0)
  input_buffers[0].write(input_array)  # A float32 NumPy array.
  model.run_by_index(0, input_buffers, output_buffers)
  output = output_buffers[0].read(num_output_elements, np.float32)
  assert model.is_fully_accelerated()
```

`dispatch_library_path` is the directory that contains
`libLiteRtDispatch_AppleCoreAI.dylib`, not the file itself. If you leave it
empty, `Environment.create` looks for a `libLiteRtDispatch_*` library (`.so`,
or `.dylib` on macOS) under `vendors/<vendor>/dispatch/` of an installed
`ai_edge_litert` package.

| `AppleCoreAiOptions` field | Default         | Meaning |
| -------------------------- | --------------- | ------- |
| `compute_unit`             | `AUTO`          | `AppleCoreAiComputeUnit.AUTO`, `CPU`, `GPU` or `NEURAL_ENGINE`: the compute unit CoreAI should prefer. |
| `model_cache_directory`    | system temp dir | Where the runtime extracts the `.aimodel` and caches compiled models. |
| `keep_model_cache`         | `False`         | Keep the extracted `.aimodel` and the specialized `.aimodelx` when the model is destroyed. |

### Keep the model cache

When the model is loaded, CoreAI specializes the portable `.aimodel` for this
Mac. With the defaults, that result is deleted when the model is destroyed, so
every new process specializes the model again. To reuse it across runs, set
`keep_model_cache=True` and point `model_cache_directory` at a directory that
persists (not a per-run temporary directory). Delete that directory to force a
fresh specialization.

### Build with Bazel

Python programs on a Mac must use the macros in
`litert/vendors/apple_coreai/build_defs/macos_py.bzl`
(`coreai_py_binary`, `coreai_pytype_strict_binary`, `coreai_py_test`,
`coreai_pytype_strict_contrib_test`) instead of `py_binary` and friends. Add the
dispatch library as `data`:

```build
load(
    "//litert/vendors/apple_coreai/build_defs:macos_py.bzl",
    "coreai_py_binary",
)

coreai_py_binary(
    name = "my_program",
    srcs = ["my_program.py"],
    data = [
        "//litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib",
    ],
    deps = [
        "//litert/python/aot:aot_compile",
        "//litert/python/aot/vendors/apple_coreai:apple_coreai_backend",
        "//litert/python/aot/vendors/apple_coreai:target",
        "//litert/python/litert_wrapper/compiled_model_wrapper:compiled_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:options",
        "//litert/python/litert_wrapper/environment_wrapper:environment",
        "//third_party/py/numpy",
    ],
)
```

The dispatch library target is macOS-only and tagged `manual`. Build on the
Mac with:

```shell
bazel build --config=darwin_arm64 --config=apple_cross_compile \
  --xcode_version=27.0.0 --build_runfile_links \
  //path/to:my_program
```

At run time, get the dispatch directory from the runfiles, for example with
the AOT helper that resolves paths relative to the LiteRT root:

```python
import pathlib

from litert.python.aot.core import common

dispatch_dir = common.get_resource(
    pathlib.Path(
        "vendors/apple_coreai/dispatch/libLiteRtDispatch_AppleCoreAI.dylib"
    )
).parent
```

## Tests

```shell
bazel test //litert/python/aot/vendors/apple_coreai/...
```

*   `apple_coreai_backend_test`: the `aot_compile` flow, including running
    the compiled model on a fake CoreAI dispatch runtime.
*   `apple_coreai_opt_in_test`: the backend is registered only once
    `apple_coreai_backend` is imported.
*   `target_test`: `Target` fields, validation, and serialization.
*   `apple_coreai_mac_e2e_test`: the Mac Python flow above on real models
    (`add_simple.tflite`, `mobilenet_v2_1.0_224.tflite`): `aot_compile`, then
    `CompiledModel` on the NPU through the real
    `libLiteRtDispatch_AppleCoreAI.dylib`, compared with the CPU. It needs a
    Mac with macOS 27+, so it is `manual` and not run by `...`. Run it on a Mac
    with the build flags above, then from the repository root:
    `TEST_TMPDIR=/tmp/litert_test_tmp ./bazel-bin/litert/python/aot/vendors/apple_coreai/apple_coreai_mac_e2e_test`.
