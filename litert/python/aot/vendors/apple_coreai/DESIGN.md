# Apple CoreAI AOT backend: design

This package plugs the Apple CoreAI compiler into the LiteRT Python
ahead-of-time (AOT) flow: it defines the Apple compilation target, the
`apple_coreai` backend, and an in-process Python compiler plugin, so that
`aot_compile` turns a `.tflite` model into a LiteRT dispatch model that runs on
Apple silicon through the CoreAI dispatch runtime.

## Where it fits

The AOT framework (`litert/python/aot/`) resolves a backend from the target,
specializes it into concrete targets, and runs a component pipeline per target.
This package supplies the backend and the plugin; the compiler itself lives in
[`core/`](core/DESIGN.md), and the runtime that executes the result lives in the
vendor tree (`litert/vendors/apple_coreai/DESIGN.md`).

```mermaid
flowchart TD
  user["aot_compile(model, target=Target(...), apple_coreai_*=...)"]
  resolve["prepare_for_npu.resolve_backend / import_vendor"]
  backend["AppleCoreAiBackend.create + specialize (ALL to APPLE_SILICON)"]
  mlir["MlirTransforms component (empty pass list)"]
  apply["ApplyPlugin component: finds Python plugin for 'Apple'"]
  plugin["apple_coreai_python_plugin"]
  compiler["core/compiler.py: compile_model"]
  ir["litert_model: load + infer_shapes"]
  passes["core/transforms: composite, pattern, precision, layout"]
  lower["core/lowering.py + core/ops registry"]
  asset[".aimodel bundle (coreai_adapter.compile_to_asset)"]
  lcai["LCAI container (lcai_writer)"]
  dispatch["DISPATCH_OP per compiled subgraph + build stamp"]
  out["compiled .tflite"]
  rt["LiteRT CompiledModel + libLiteRtDispatch_AppleCoreAI"]
  run["extract LCAI, load .aimodel with CoreAI, run"]
  user --> resolve --> backend --> mlir --> apply --> plugin --> compiler
  compiler --> ir --> passes --> lower --> asset --> lcai --> dispatch --> out
  out --> rt --> run
```

## Layout

| File | Role |
|---|---|
| `target.py` | `Target`, `SocManufacturer` (`Apple`), `SocModel` (`ALL`, `APPLE_SILICON`, one member per Apple SoC); backend id `apple_coreai`. Tested by `target_test.py`. |
| `apple_coreai_backend.py` | `AppleCoreAiBackend` (registered with `import_vendor.register_backend`), option parsing, and `apple_coreai_python_plugin` (registered with `apply_plugin.register_python_plugin`). Tested by `apple_coreai_backend_test.py`. |
| `apple_coreai_opt_in_test.py` | Pins that the backend and plugin are registered only after `apple_coreai_backend` is imported. |
| `apple_coreai_mac_e2e_test.py` | The Mac Python flow on the real runtime: `aot_compile`, then `CompiledModel` on the NPU through `libLiteRtDispatch_AppleCoreAI.dylib`, compared with the CPU. macOS only. |
| `README.md` | User guide: compile, run on a Mac, keep the model cache, build with Bazel. |
| `core/` | The compiler: options, lowering, operator registry, IR passes, test harness. See [core design](core/DESIGN.md). |

## Key concepts and data flow

**Target.** `Target` is a dataclass with `soc_model` (default `ALL`) and
`soc_manufacturer` (always `Apple`). `__setattr__` coerces strings to the enums
on construction and on assignment, so `Target(soc_model="APPLE_SILICON")` works
and an invalid value fails immediately with `soc_model must be one of [...]`.
`repr(Target)` is `Apple_<soc_model>`, and `flatten()` produces the backend
config (`backend_id`, `soc_manufacturer`, `soc_model`).

**Backend.** `AppleCoreAiBackend` is created from the flattened config:

- `create` rejects any `backend_id` other than `apple_coreai`.
- `__init__` parses `soc_model` (default `ALL`) and validates the compiler
  options with `extract_compiler_options`, so an unknown option fails when the
  backend is created, before any component runs.
- `specialize` expands `ALL` into `APPLE_SILICON` only (never into a device
  SoC); a concrete backend yields itself.
- `target_id` is `repr(target)`. The AOT framework appends it to output file
  names: `<input stem>_Apple_APPLE_SILICON_<component>.tflite`.
- `call_component` dispatches on the component type
  (`functools.singledispatch`):
  `ApplyPluginT` is called with `(input, output, "Apple", soc_model,
  **apple_coreai_kwargs)`; `MlirTransformsT` is called with an empty pass list;
  any other component raises `NotImplementedError`.

**Options.** The AOT framework merges `CompilationConfig.to_dict()` with the
keyword arguments of `aot_compile`, so
`aot_compile(..., apple_coreai_precision="fp16")`
lands at the top level of the backend config. The backend reads:

- `apple_coreai_<field>` entries, one per `CompilerOptions` field;
- `apple_coreai_options`, a `CompilerOptions` or a mapping of base values.

Both are read from the config and from its `compilation_config`. Explicit
`apple_coreai_<field>` entries override `apple_coreai_options` (so the default
fields of a full `CompilerOptions` never mask an explicit flag), and at each of
the two levels `compilation_config` wins over the top level. Keys without the
`apple_coreai_` prefix (framework keys, other vendors' flags) are ignored.
`extract_plugin_kwargs` re-emits the merged values as `apple_coreai_<field>`
keyword arguments for the plugin, which parses them again with
`CompilerOptions.from_mapping`.

**Plugin.** `ApplyPlugin` looks up a Python plugin for the SoC manufacturer
before falling back to the native `apply_plugin_main` binary. For `Apple` it
calls `apple_coreai_python_plugin` in the calling process. The plugin:

1. validates `soc_model` and parses the options;
2. imports `core.compiler` lazily, so importing the backend does not load the
   CoreAI SDK until a compilation runs;
3. calls `compiler.compile_model` on the input bytes (in-memory model) or path,
   with a temporary `work_dir` (`litert_apple_coreai_*`) and
   `subgraph_indices=subgraphs_to_compile`;
4. writes `CompileResult.model_bytes` to the output model (in memory or on
   disk) and returns `CompileReport.partition_stats()`.

**Compiler output.** `compile_model` offloads whole subgraphs: each compiled
subgraph becomes one `DISPATCH_OP` whose asset name is the CoreAI function
name, and all dispatch ops share one LCAI container holding the `.aimodel`
bundle. The model is stamped `("Apple", soc_model)` and serialized with
8-byte aligned bytecode. Under `precision=fp16` with the default
`fp32_outputs=host_cast`, a float32 output port computed in float16 is returned
as float16 by CoreAI and converted by a `CAST` after the dispatch op, which
LiteRT runs on the CPU (the Neural Engine cannot write float32). Partition
stats report one partition per compiled subgraph, with `num_total_ops`
counting those host `CAST`s and `num_ops_offloaded` everything else.

**Running on a Mac.** On macOS 27 or later, one Python program can compile a
model and run it with LiteRT's `CompiledModel` on the real CoreAI dispatch
library, `libLiteRtDispatch_AppleCoreAI.dylib`
(`//litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib`,
macOS-only and tagged `manual`). The program passes the directory that holds
the library as `Environment.create(dispatch_library_path=...)` and requests
`HardwareAccelerator.NPU` with `AppleCoreAiOptions`. Python programs that run on
a Mac use the `coreai_py_binary` and `coreai_*_test` macros from
`litert/vendors/apple_coreai/build_defs/macos_py.bzl` instead of the plain
Python rules.

**Dispatch library lookup.** When `dispatch_library_path` is empty,
`Environment.create`
(`litert/python/litert_wrapper/environment_wrapper/environment.py`)
searches `<ai_edge_litert>/vendors/<vendor>/dispatch/` of an installed
`ai_edge_litert` package for a dispatch library, and
`<ai_edge_litert>/vendors/<vendor>/compiler/` for a compiler plugin, preferring
the plugin of the vendor whose dispatch library was found. On macOS the search
matches `libLiteRtDispatch_*.dylib` and `libLiteRtCompilerPlugin_*.dylib` as
well as the `.so` names, as the C++ loader does; Linux matches only `.so` and
Windows only `.dll`.

**Model cache.** The runtime extracts the `.aimodel` under
`model_cache_directory` and CoreAI specializes it for the device on load. With
the default `keep_model_cache=False` both are removed when the model is
destroyed, so every process specializes again; a persistent
`model_cache_directory` with `keep_model_cache=True` reuses the result across
runs.

## Design decisions and invariants

- **Opt-in registration.** The backend registers itself only when
  `apple_coreai_backend` is imported; `aot/vendors` does not import it, so
  other AOT users never pull in the CoreAI SDK and its native libraries.
  Without the import, `aot_compile` with an Apple target fails with
  `Unsupported backend id: apple_coreai`, and compiling for all registered
  targets (`AllRegisteredBackend`) skips Apple. `apple_coreai_opt_in_test`
  checks both states.
- **In-process Python plugin.** The compiler is Python code on the LiteRT IR
  (`litert_model`), so it runs through `apply_plugin.register_python_plugin`
  instead of a native compiler plugin library. Consequences, from the
  `PythonPlugin` protocol: in-memory inputs are compiled without a temporary
  file, and there is no crash isolation, so a crash in the SDK takes down the
  caller.
- **Error classification.** `aot_compile(keep_going=True)` records only
  `ValueError`s per backend. The plugin converts the "model not supported"
  errors to `ValueError` (keeping the original as `__cause__`):
  `ir.ShapeInferenceError`, `lowering.UnsupportedOpError`,
  `lowering.UnsupportedConfigurationError` (including its subclass
  `QuantizedOperandError`), `quantization.UnsupportedQuantizationError`,
  `fused_activation.UnsupportedActivationError` and `DeviceCompilationError`
  (`compiler.UnsupportedPortError` already is one). Internal errors, such as
  `compiler.ManifestMismatchError` (a `RuntimeError`) and SDK failures,
  propagate unchanged so they are never silently skipped.
- **Validation up front.** Options are validated in
  `AppleCoreAiBackend.__init__`;
  `compile_model` checks every compile unit (registered operators, static and
  bindable ports, valid names) before lowering anything, so a compilation
  either offloads every selected subgraph or fails before compiling.
- **No MLIR passes.** The framework's `MlirTransforms` component runs with an
  empty pass list; all graph rewriting happens in `core/transforms/`, where it
  can consult the CoreAI operator registry.
- **Hermetic interpreters.** When `sys.executable` is `None`, tqdm (used by the
  AOT progress bars) cannot create its multiprocessing lock; the backend
  presets `TqdmDefaultWriteLock.mp_lock = None` so tqdm uses its thread lock.

## Extending

- **New compiler option:** add a field to `CompilerOptions` in
  `core/options.py` (with its enum in `_FIELD_ENUMS` if enum-valued). It is
  accepted as `apple_coreai_<field>` and inside `apple_coreai_options` with no
  change here. Add a plumbing case to `apple_coreai_backend_test.py`.
- **New SoC model:** add it to both `SOC_PLATFORMS` and `target.SocModel`.
- **New AOT component:** register an overload of `_call_component` in
  `apple_coreai_backend.py`; unregistered components raise
  `NotImplementedError`.
- **New "unsupported model" error:** add it to the `except` tuple in
  `apple_coreai_python_plugin` and to
  `test_plugin_reports_unsupported_models_as_value_errors`.

## Testing

| Target | Covers |
|---|---|
| `//litert/python/aot/vendors/apple_coreai:target_test` | Defaults, enum coercion, validation, `flatten`, equality and hashing. |
| `//litert/python/aot/vendors/apple_coreai:apple_coreai_backend_test` | Registration, specialization, option plumbing and precedence, error classification, `aot_compile` end to end, and running the compiled model through `CompiledModel` on the fake dispatch library `libLiteRtDispatch_AppleCoreAI_Test.so`. |
| `//litert/python/aot/vendors/apple_coreai:apple_coreai_opt_in_test` | Registries before and after importing the backend. |
| `//litert/python/aot/vendors/apple_coreai:apple_coreai_mac_e2e_test` | `add_simple.tflite` and `mobilenet_v2_1.0_224.tflite`: `aot_compile`, then `CompiledModel` on the NPU (`NEURAL_ENGINE`) through the real dylib; checks the output file name, `is_fully_accelerated()`, and closeness to the CPU run (`rtol=atol=1e-2`, cosine similarity above 0.999, because the Neural Engine may compute in float16). |
| `//litert/python/litert_wrapper/environment_wrapper:environment_test` | Dispatch library and compiler plugin discovery per platform, including `.dylib` on macOS. |

The first three tests run the real compiler on the CoreAI CPU runtime on Linux
and are marked incompatible with Windows.

```shell
bazel test //litert/python/aot/vendors/apple_coreai/...
```

`apple_coreai_mac_e2e_test` needs a Mac with macOS 27 or later. It is
compatible only with macOS and tagged `manual`, so `...` skips it; build and
run it on a Mac:

```shell
bazel test --config=darwin_arm64 \
  //litert/python/aot/vendors/apple_coreai:apple_coreai_mac_e2e_test
```

## Related

- [User guide](README.md)
- [Compiler core](core/DESIGN.md)
- [Operator lowerings](core/ops/DESIGN.md)
- [IR transforms](core/transforms/DESIGN.md)
- [Test support](core/testing/DESIGN.md)
- Container format, tools and dispatch runtime:
  `litert/vendors/apple_coreai/DESIGN.md`
- Agent skills: `_agents/skills/`
