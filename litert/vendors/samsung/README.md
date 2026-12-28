<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

# Samsung Exynos NPU support for LiteRT

This directory contains the LiteRT vendor integration for the NPU on Samsung
Exynos SoCs. Models are compiled with the Exynos AI LiteCore SDK and executed on
device through the Exynos NN runtime.

See the [LiteRT Samsung dev page](https://ai.google.dev/edge/litert/next/samsung)
for details.

## AI LiteCore SDK

The compiler plugin depends on Exynos AI LiteCore (Ubuntu 24.04, x86_64).
To build against a local copy of the SDK, set `EXYNOS_AI_LITECORE_ROOT` to the
absolute path of the extracted SDK (see
`third_party/exynos_ai_litecore/workspace.bzl`).

```sh
export EXYNOS_AI_LITECORE_ROOT=/path/to/exynos-ai-litecore-vX.X.X
```

At runtime the compiler plugin looks for `libgraph_wrapper.so` and
`libgraphgen_api.so` under `${EXYNOS_AI_LITECORE_ROOT}/lib/x86_64-linux`, so
keep the variable set when running the plugin outside of Bazel. If the variable
is not set, the plugin loads the two libraries by name, so they must be on
`LD_LIBRARY_PATH`. The Python flow below works this way.

The SDK is only released for Linux x86_64, so models have to be compiled ahead
of time (AOT) on a host. The device only needs the dispatch library, because
the Exynos NN runtime (`libenn_public_api_cpp.so`) is already installed as a
system library on Exynos devices.

## Build

### Bazel

Compiler plugin (Linux x86_64 host):

```sh
bazel build //litert/vendors/samsung/compiler:compiler_plugin_so
```

Dispatch library (Android arm64):

```sh
bazel build --config=android_arm64 //litert/vendors/samsung/dispatch:dispatch_api_so
```

Both libraries have symbol tests that check the exported plugin and dispatch
entry points:

```sh
bazel test //litert/vendors/samsung/compiler:samsung_compiler_plugin_so_symbol_test
bazel test --config=android_arm64 //litert/vendors/samsung/dispatch:samsung_dispatch_so_symbol_test
```

### CMake

See [CMAKE_BUILD_INSTRUCTIONS.md](../../../docs/instructions/CMAKE_BUILD_INSTRUCTIONS.md)
for the general CMake setup. The presets live in `litert/CMakePresets.json`, so
run the commands below from the `litert/` directory.

The Samsung vendor is controlled by `LITERT_ENABLE_SAMSUNG`, which defaults to
`LITERT_ENABLE_ALL_VENDORS` (`ON`). It is only added to the build when
`LITECORE_HEADERS_DIR` resolves to a directory containing
`graph_wrapper_api.h`. If you leave `LITECORE_HEADERS_DIR` unset, configure
downloads AI LiteCore v1.2.0 from the Samsung developer site. If that download
fails, CMake prints a warning and skips the Samsung targets. To use a local
copy of the SDK instead, point `LITECORE_HEADERS_DIR` at its `include/`
directory.

Compiler plugin and `apply_plugin_main` (Linux x86_64 host):

```sh
cd litert
cmake --preset default \
    -DLITECORE_HEADERS_DIR=${EXYNOS_AI_LITECORE_ROOT}/include
cmake --build cmake_build \
    --target samsung_compiler_plugin apply_plugin_main -j
```

Dispatch library (Android arm64):

```sh
cd litert
export ANDROID_NDK_HOME=/path/to/android-ndk
cmake --preset android-arm64 \
    -DLITECORE_HEADERS_DIR=${EXYNOS_AI_LITECORE_ROOT}/include
cmake --build cmake_build_android_arm64 --target dispatch_api_samsung_so -j
```

| Target | Output |
| --- | --- |
| `samsung_compiler_plugin` | `cmake_build/vendors/samsung/compiler/libLiteRtCompilerPlugin_Samsung.so` |
| `apply_plugin_main` | `cmake_build/tools/apply_plugin_main` |
| `dispatch_api_samsung_so` | `cmake_build_android_arm64/vendors/samsung/dispatch/libLiteRtDispatch_Samsung.so` |
| `byte_code_print` | `<build dir>/vendors/samsung/schema/byte_code_print` |

To skip the SDK downloads for the other vendors, build only the Samsung vendor:

```sh
cmake --preset default \
    -DLITERT_ENABLE_ALL_VENDORS=OFF -DLITERT_ENABLE_SAMSUNG=ON \
    -DLITECORE_HEADERS_DIR=${EXYNOS_AI_LITECORE_ROOT}/include
```

## Compiling a model (AOT)

```sh
bazel build //litert/tools:apply_plugin_main

bazel-bin/litert/tools/apply_plugin_main --cmd apply \
    --libs bazel-bin/litert/vendors/samsung/compiler \
    --soc_manufacturer Samsung --soc_model E9965 \
    --model model.tflite -o model_npu.tflite
```

With a CMake build, run the same command from `litert/cmake_build`:

```sh
cd litert/cmake_build
tools/apply_plugin_main --cmd apply \
    --libs vendors/samsung/compiler \
    --soc_manufacturer Samsung --soc_model E9965 \
    --model model.tflite -o model_npu.tflite
```

### Python

The same flow is available from Python. It only supports Linux x86_64.

```sh
pip install ai-edge-litert ai-edge-litert-sdk-samsung
```

`ai-edge-litert` ships `apply_plugin_main`, the Samsung compiler plugin and the
`ai_edge_litert.aot` API. `ai-edge-litert-sdk-samsung` downloads AI LiteCore
latest version at install time and provides the host libraries the plugin loads.

```python
from ai_edge_litert.aot import aot_compile as aot
from ai_edge_litert.aot.vendors.samsung import target as samsung

result = aot.aot_compile(
    "model.tflite",
    output_dir="compiled_models",
    target=samsung.Target(soc_model=samsung.SocModel.E9965),
)
print(result)
```

The compiled model is written to
`compiled_models/<name>_Samsung_E9965_apply_plugin.tflite`. The Python target
currently exposes only `E9965`,`E9955` (and `ALL`, which compiles for every SoC
it lists).

### Options

| Flag | TOML key | Default | Description |
| --- | --- | --- | --- |
| `--samsung_soc_model` | `samsung_soc_model` | `E9965` | Target SoC. If no SoC model is given in the options, the plugin falls back to the `soc_model` passed by the caller, then to the first entry in `soc_model.cc`. |
| `--samsung_large_model_support` | `enable_large_model_support` | `false` | Enables large model support. |
| `--samsung_performance_mode` | `performance_mode` | `performance` | NPU performance level, applied on the device when the model is opened. See [README_runtime_performance_control.md](README_runtime_performance_control.md). |

These are compile options, and the flags are accepted by `apply_plugin_main`
(and the benchmark tools). To set the same options from C++, use
`SamsungOptions` from
[`litert/cc/options/litert_samsung_options.h`](../../cc/options/litert_samsung_options.h)
(the C API is in
[`litert/c/options/litert_samsung_options.h`](../../c/options/litert_samsung_options.h)):

```cpp
#include "litert/cc/options/litert_samsung_options.h"

LITERT_ASSIGN_OR_RETURN(auto samsung_options,
                        litert::samsung::SamsungOptions::Create());
samsung_options.SetSocModel("E9965");
samsung_options.SetEnableLargeModelSupport(true);
```

## Troubleshooting

- CMake prints `Skipping Samsung dispatch: LITERT_ENABLE_SAMSUNG is OFF or
  LITECORE_HEADERS_DIR not set`: the SDK headers were not found. Check that
  `LITECORE_HEADERS_DIR` points at the directory containing
  `graph_wrapper_api.h`, or that the SDK download succeeded.
- The compiler plugin fails with `Fail to load graph wrapper library`: set
  `EXYNOS_AI_LITECORE_ROOT` or add `${EXYNOS_AI_LITECORE_ROOT}/lib/x86_64-linux`
  to `LD_LIBRARY_PATH`.
- The dispatch library fails with `Fail to load enn runtime.`: the device does
  not provide `libenn_public_api_cpp.so`, which usually means it is not an
  Exynos device.

## Compiler plugin support

Ops are selected during partitioning only if the plugin has a builder for them.
Anything else stays on the LiteRT CPU path, so a model with a few unsupported
ops still gets the rest of its graph delegated to the NPU.

For more detailed information, please visit the [Exynos Developer Society](https://soc-developer.semiconductor.samsung.com/global/development/ai-litecore/document/documentation/litert).
