# Apple CoreAI device specialization

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

By default the Apple CoreAI backend produces a **portable** model: its LCAI
container holds the `.aimodel` bundle from the CoreAI SDK, and each device
specializes that bundle when it first loads the model. On a Mac, the backend
can instead run Apple's `coreai-build compile` ahead of time for **one Apple
SoC** and pack the `.aimodelc` bundle it writes, unchanged. Such a model loads
faster but only on that SoC, so ship one model per SoC plus the portable one,
and let the app pick the file whose SoC equals `AIModel.deviceArchitectureName`.
This is Apple's documented workflow; only public tools and APIs are used.

## Supported SoCs

The supported SoCs are the keys of `SOC_PLATFORMS` in
[`tools/aimodel_device_compiler.py`](tools/aimodel_device_compiler.py), the
only list. `target.SocModel` has one member per key (`target_test` checks
this). A SoC name is the `coreai-build --architecture` value, which is also
`AIModel.deviceArchitectureName` on the device.

## Toolchain

| Xcode | `coreai-build` | Status |
|---|---|---|
| 27.0 (27A266a) | 3600.83.1 | Verified for every supported SoC. |
| 27.2 (27B52) | 3605.6.3 | Not verified: fails or degrades iPhone SoC bundles and attention models. |

Install Apple's Metal Toolchain (`xcodebuild -downloadComponent
MetalToolchain`) and select the Xcode with `DEVELOPER_DIR` or `xcode-select`.
LiteRT finds the tool with `xcrun -f coreai-build` and logs a warning for an
unverified version.

## Compile for a SoC

```python
from litert.python.aot import aot_compile as aot_compile_lib
from litert.python.aot.vendors.apple_coreai import apple_coreai_backend  # registers the backend
from litert.python.aot.vendors.apple_coreai import target as apple_coreai_target

result = aot_compile_lib.aot_compile(
    "/path/to/model.tflite",
    output_dir="/path/to/out",
    target=[
        apple_coreai_target.Target(),                  # portable, any host
        apple_coreai_target.Target(soc_model="h18p"),  # macOS host only
    ],
    apple_coreai_precision="fp16",
)
```

From the command line, once per SoC:

```shell
bazel run //litert/python/aot:aot_compile_main -- \
  --input_model=/path/to/model.tflite \
  --output_model=/path/to/model_h18p.tflite \
  --backend=apple_coreai --soc_model=h18p \
  --backend_option=precision=fp16
```

*   The compiler lowers the model as for a portable target, runs
    `coreai-build compile` on the portable bundle, checks its output and packs
    the `.aimodelc`. The model is stamped `("Apple", "<soc>")`
    (`build_stamp()`); `aot_compile` names the file
    `<input stem>_Apple_<soc>_apply_plugin.tflite`.
*   `Target()` (`ALL`) means the portable model only; name each SoC.
*   Without `coreai-build` (Linux, or a Mac without the toolchain), a SoC
    target fails before lowering with a `ValueError`. With `keep_going=True`,
    the other targets still compile.

### `compute_unit`

The `compute_unit` compiler option (`auto` by default, `neural_engine` or
`gpu`; `apple_coreai_compute_unit=...` in Python,
`--backend_option=compute_unit=...` on the CLI) selects the compute unit
`coreai-build` should prefer (`--preferred-compute`) for a SoC target:

*   `neural_engine` fails the build unless Neural Engine code is produced.
*   `gpu` accepts a bundle whose Neural Engine compilation failed.
*   `auto` lets `coreai-build` decide and only warns when it produces no
    Neural Engine code, which is normal for float32 graphs; use
    `precision=fp16` for the Neural Engine.

## Specialize a portable model later

To specialize a portable model (built on any host, or with the
[tools](tools/README.md) from a raw `.aimodel`) without lowering it again, run
`specialize_tflite` on a Mac:

```shell
bazel run //litert/python/aot/vendors/apple_coreai:specialize_tflite -- \
  --input=/path/to/model.tflite --output=/path/to/model_h17c.tflite \
  --soc_model=h17c [--compute_unit=auto|neural_engine|gpu]
```

It compiles every Apple CoreAI LCAI container of the model for the SoC,
replaces it, and stamps the model `("Apple", "<soc>")`. A model without an
Apple CoreAI dispatch op, or already compiled for a SoC, is rejected: the
tool prints the reason, exits with status 1 and leaves `--output` untouched.
From Python, call `compiler.specialize_dispatch_model`.

## Run a specialized model

The dispatch runtime extracts a compiled bundle as `main.aimodelc` (see
[bundle directory name](schema/README.md#bundle-directory-name)) and loads it
with `AIModel(contentsOf:options:)`, as it loads a portable one. On a device
with another SoC the load fails with `CoreAI load error:` and CoreAI's own
text, such as `incompatibleCompiledAssetArchitecture(device: "h17c", ...)`.

## Known limitations

*   One platform per SoC: each SoC compiles for macOS or iOS only, with
    deployment target 27.0.
*   CoreAI's `cpu` compute unit cannot run a specialized model; use
    `neural_engine`, `gpu` or the portable model.
