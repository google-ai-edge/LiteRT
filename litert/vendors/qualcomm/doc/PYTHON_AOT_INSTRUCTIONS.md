# Python AOT Compilation (pip)

Compile a `.tflite` model for the Qualcomm HTP (NPU) with **pip-installed
packages only**, then run it on a device.

## Flows at a glance

| Flow | What it does | Runs on | Output | Source build |
| ---- | ------------ | ------- | ------ | ------------ |
| [1. Compile with Python API](#flow-1-compile-with-the-python-api) | `aot_compile()` | x86 Linux host | compiled `.tflite` | No |
| [2. Compile with CLI](#flow-2-compile-with-the-cli) | `apply_plugin_main` | x86 Linux host | compiled `.tflite` | No |
| [3. Dump QNN DLC](#flow-3-dump-the-qnn-graph-as-dlc) | `apply_plugin_main --qualcomm_dlc_dir` | x86 Linux host | `qnn_partition_N.dlc` | No |
| [4. Verify on host CPU](#flow-4-verify-on-the-host-cpu) | Run the **original** model on CPU | x86 Linux host | reference output | No |
| [5A. Run on Android NPU (prebuilts)](#flow-5a-run-on-android-npu-with-prebuilts) | `run_model` from the LiteRT prebuilt archive | Android device | NPU output / latency | **No** |
| [5B. Run on Android NPU (source build)](#flow-5b-run-on-android-npu-with-a-source-build) | `run_model` built with Bazel / CMake | Android device | NPU output / latency | **Yes** |
| [6. Compile and run on Linux aarch64](#flow-6-compile-and-run-on-linux-aarch64) | `CompiledModel` on the device | Qualcomm Linux aarch64 device | NPU output | No |

```mermaid
flowchart LR
  M[model.tflite] --> F1[1. Python API]
  M --> F2[2. CLI]
  F2 -.->|"--qualcomm_dlc_dir"| F3[3. .dlc]
  M --> F4[4. Host CPU reference]
  F1 --> C[model_compiled.tflite]
  F2 --> C
  C --> F5A[5A. Android NPU<br/>prebuilts]
  C --> F5B[5B. Android NPU<br/>source build]
  M --> F6[6. Linux aarch64<br/>compile + run on device]
```

--------------------------------------------------------------------------------

## Setup

### Prerequisites

| Requirement | Details |
| ----------- | ------- |
| Host | x86-64 Linux (Ubuntu 22.04 / 24.04) for host AOT in Flows 1–4. The SDK package also supports Linux aarch64 (Flow 6) and Windows ARM64; other platforms raise `NotImplementedError`. |
| System libraries | `sudo apt-get install -y libc++1 libatomic1` (needed by the QNN host libraries) |
| Python | 3.11+ in a fresh virtual environment |
| Disk | ~30 GB free during install: ~7.5 GB for the SDK package, plus ~23 GB of temporary build files under `TMPDIR` (`/tmp` by default) |
| Network | Access to PyPI; installing the SDK package takes several minutes |

### Install

```bash
python -m venv litert-env
source litert-env/bin/activate

pip install ai-edge-litert ai-edge-litert-sdk-qualcomm
# Nightly: pip install --pre ai-edge-litert-nightly ai-edge-litert-sdk-qualcomm-nightly
```

Keep both packages on the same release (or the same nightly date).

### What each package provides

```mermaid
flowchart TB
  subgraph A["ai-edge-litert (wheel)"]
    A1[tools/apply_plugin_main]
    A2[aot/ Python AOT API]
    A3[compiled_model / interpreter]
  end
  subgraph B["ai-edge-litert-sdk-qualcomm (sdist)"]
    B1[vendors/qualcomm/compiler/<br/>libLiteRtCompilerPlugin_Qualcomm.so]
    B2[vendors/qualcomm/dispatch/<br/>Linux aarch64 only]
    B3[data/lib/<br/>QAIRT / QNN libraries]
  end
  A1 -->|"--libs"| B1
  A2 -->|"auto-discovered"| B1
  B1 -->|"dlopen"| B3
```

| Artifact | Path under `site-packages/` |
| -------- | --------------------------- |
| Compile CLI | `ai_edge_litert/tools/apply_plugin_main` |
| Python AOT API | `ai_edge_litert/aot/aot_compile.py` |
| Compiler plugin | `ai_edge_litert_sdk_qualcomm/vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so` |
| QNN host libraries (compile) | `ai_edge_litert_sdk_qualcomm/data/lib/x86_64-linux-clang/` |
| QNN device libraries (run) | `ai_edge_litert_sdk_qualcomm/data/lib/{aarch64-android, hexagon-v*, …}/` |

> The Qualcomm plugin is **not** in the `ai-edge-litert` wheel, so
> `ai_edge_litert/vendors/` has no `qualcomm/` directory. This is expected.

### Variables

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
| Variable | Example |
| -------- | ------- |
| `${SOURCE_MODEL_PATH}` | `model.tflite` |
| `${COMPILED_MODEL_PATH}` | `model_compiled.tflite` |
| `${SOC_MODEL}` | `SM8850`. See [supported_soc.csv](../supported_soc.csv). |
<!-- enableFinding(LINK_RELATIVE_G3DOC) -->

--------------------------------------------------------------------------------

## Flow 1: Compile with the Python API

```mermaid
flowchart LR
  M[model.tflite] --> P["aot_compile()<br/>Target(SocModel)"] --> C["compiled_models/<br/>model_Qualcomm_SM8850_apply_plugin.tflite"]
```

```python
from ai_edge_litert.aot import aot_compile as aot
from ai_edge_litert.aot.vendors.qualcomm import target as qualcomm

result = aot.aot_compile(
    "model.tflite",
    output_dir="compiled_models",
    target=qualcomm.Target(soc_model=qualcomm.SocModel.SM8850),
)
print(result)
```

| Item | Notes |
| ---- | ----- |
| Import | `aot_compile` is not re-exported from `ai_edge_litert.aot`; import the submodule as shown |
| Plugin / QNN libraries | Located automatically; no `LD_LIBRARY_PATH` needed |
| Output | `<output_dir>/<name>_Qualcomm_<SOC>_apply_plugin.tflite` |
| `SocModel` values | `QCS8275`, `QCS8300`, `SA8255`, `SA8295`, `SM8350`, `SM8450`, `SM8475`, `SM8550`, `SM8650`, `SM8750`, `SM8845`, `SM8850`, `ALL` |

--------------------------------------------------------------------------------

## Flow 2: Compile with the CLI

```mermaid
flowchart LR
  M[model.tflite] --> T[apply_plugin_main]
  P[SDK package<br/>compiler plugin] -->|"--libs"| T
  L[SDK package<br/>x86_64-linux-clang] -->|"LD_LIBRARY_PATH"| T
  T --> C[model_compiled.tflite]
```

```bash
LITERT_DIR=$(python -c "import ai_edge_litert, os; print(os.path.dirname(ai_edge_litert.__file__))")
QC_SDK_DIR=$(python -c "import ai_edge_litert_sdk_qualcomm, os; print(os.path.dirname(ai_edge_litert_sdk_qualcomm.__file__))")
SDK_LIBS=$(python -c "import ai_edge_litert_sdk_qualcomm as q; print(q.path_to_sdk_libs())")

LD_LIBRARY_PATH="${SDK_LIBS}" \
"${LITERT_DIR}/tools/apply_plugin_main" \
    --cmd apply \
    --libs "${QC_SDK_DIR}/vendors/qualcomm/compiler/" \
    --soc_model ${SOC_MODEL} \
    --soc_manufacturer Qualcomm \
    --model ${SOURCE_MODEL_PATH} \
    -o ${COMPILED_MODEL_PATH}
```

| Variable | Points to |
| -------- | --------- |
| `LITERT_DIR` | `ai_edge_litert/` (for `apply_plugin_main`) |
| `QC_SDK_DIR` | `ai_edge_litert_sdk_qualcomm/` (for the compiler plugin) |
| `SDK_LIBS` | QNN host libraries the plugin loads at runtime |

Add any `--qualcomm_*` compile option from
[OPTIONS_REFERENCE.md](./OPTIONS_REFERENCE.md).

--------------------------------------------------------------------------------

## Flow 3: Dump the QNN graph as DLC

Run [Flow 2](#flow-2-compile-with-the-cli) with `--qualcomm_dlc_dir` and a
separate `-o` path:

```bash
LD_LIBRARY_PATH="${SDK_LIBS}" \
"${LITERT_DIR}/tools/apply_plugin_main" \
    --cmd apply \
    --libs "${QC_SDK_DIR}/vendors/qualcomm/compiler/" \
    --soc_model ${SOC_MODEL} \
    --soc_manufacturer Qualcomm \
    --model ${SOURCE_MODEL_PATH} \
    -o ir_backend_out.tflite \
    --qualcomm_dlc_dir .
```

> Setting `--qualcomm_dlc_dir` overrides the backend to the QNN IR backend, so
> the `-o` `.tflite` output is not an HTP-compiled model. Use a separate `-o`
> path to avoid overwriting `${COMPILED_MODEL_PATH}` before Flow 5A or 5B.

| Output | Use |
| ------ | --- |
| `qnn_partition_0.dlc`, `qnn_partition_1.dlc`, … (one per partition) | Inspect / run with the QAIRT native tools, see [LITERT_QNN_NATIVE_RUN.md](./LITERT_QNN_NATIVE_RUN.md) |

--------------------------------------------------------------------------------

## Flow 4: Verify on the host CPU

Run the **original** `.tflite` on CPU to get a reference output. The compiled
`.tflite` cannot run on x86: it needs the Qualcomm dispatch library and NPU
hardware.

```python
import numpy as np
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.hardware_accelerator import HardwareAccelerator

model = CompiledModel.from_file("model.tflite", hardware_accel=HardwareAccelerator.CPU)
inputs = model.create_input_buffers(0)
outputs = model.create_output_buffers(0)

inputs[0].write(np.array([[1, 2], [3, 4]], dtype=np.float32))
model.run_by_index(0, inputs, outputs)
print(outputs[0].read(4, np.float32))
```

<details>
<summary>Same check with the classic <code>Interpreter</code> API</summary>

```python
import numpy as np
from ai_edge_litert.interpreter import Interpreter

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]
interpreter.set_tensor(inp["index"], np.array([[1, 2], [3, 4]], dtype=np.float32))
interpreter.invoke()
print(interpreter.get_tensor(out["index"]))
```

</details>

--------------------------------------------------------------------------------

## Run the compiled model on an Android device

| File on device | Flow 5A (prebuilts) | Flow 5B (source build) |
| -------------- | ------------------- | ---------------------- |
| `run_model`, `libLiteRt.so`, `libLiteRtDispatch_Qualcomm.so` | LiteRT prebuilt archive, `android_arm64/` | Bazel / CMake build output |
| `libQnnSystem.so`, `libQnnHtp.so`, `libQnnHtp<ARCH>Stub.so` | SDK package `data/lib/aarch64-android/` | same |
| `libQnnHtp<ARCH>Skel.so` | SDK package `data/lib/hexagon-<arch>/unsigned/` | same |
| `${COMPILED_MODEL_PATH}` | Flow 1 or 2 | same |

### Flow 5A: Run on Android NPU with prebuilts

**1. Download the prebuilt archive matching your `ai-edge-litert` version.**

| Installed version | Archive URL | Example |
| ----------------- | ----------- | ------- |
| Release `X.Y.Z` | `https://storage.googleapis.com/litert/binaries/X.Y.Z/litert_prebuilts.zip` | `2.4.1` → `https://storage.googleapis.com/litert/binaries/2.4.1/litert_prebuilts.zip` |
| Nightly `X.Y.Z.devYYYYMMDD` | `https://storage.googleapis.com/litert/binaries/nightly/archive/litert_prebuilts_YYYYMMDD.zip` | `2.6.0.dev20261220` → `https://storage.googleapis.com/litert/binaries/nightly/archive/litert_prebuilts_20261220.zip` |

```bash
curl -L -o litert_prebuilts.zip "<archive URL>"
unzip -o litert_prebuilts.zip \
    android_arm64/run_model \
    android_arm64/libLiteRt.so \
    android_arm64/libLiteRtDispatch_Qualcomm.so
```

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
**2. Push and run.** Set `HTP_ARCH` / `HEXAGON_ARCH` for your SoC (e.g. `SM8850`
→ `V81` / `v81`, see [supported_soc.csv](../supported_soc.csv)).
<!-- enableFinding(LINK_RELATIVE_G3DOC) -->

```bash
QNN_LIBS=$(python -c "import ai_edge_litert_sdk_qualcomm as q; print(q.get_sdk_path() / 'lib')")
HTP_ARCH=V81
HEXAGON_ARCH=v81
TEST_FOLDER=/data/local/tmp/litert_test

adb shell mkdir -p ${TEST_FOLDER}
adb push ${QNN_LIBS}/aarch64-android/libQnnSystem.so ${TEST_FOLDER}
adb push ${QNN_LIBS}/aarch64-android/libQnnHtp.so ${TEST_FOLDER}
adb push ${QNN_LIBS}/aarch64-android/libQnnHtp${HTP_ARCH}Stub.so ${TEST_FOLDER}
adb push ${QNN_LIBS}/hexagon-${HEXAGON_ARCH}/unsigned/libQnnHtp${HTP_ARCH}Skel.so ${TEST_FOLDER}
adb push android_arm64/run_model ${TEST_FOLDER}
adb push android_arm64/libLiteRt.so ${TEST_FOLDER}
adb push android_arm64/libLiteRtDispatch_Qualcomm.so ${TEST_FOLDER}
adb push ${COMPILED_MODEL_PATH} ${TEST_FOLDER}

adb shell "export LD_LIBRARY_PATH=${TEST_FOLDER} && export ADSP_LIBRARY_PATH=${TEST_FOLDER} && cd ${TEST_FOLDER} && chmod +x run_model && ./run_model --graph=${TEST_FOLDER}/$(basename ${COMPILED_MODEL_PATH}) --accelerator npu --dispatch_library_dir=${TEST_FOLDER}"
```

| Expected log | Meaning |
| ------------ | ------- |
| `Replacing 1 out of 1 node(s) with delegate (DispatchDelegate) node` | The compiled graph runs on the NPU |
| `All runs took average ... microseconds` | Latency |

### Flow 5B: Run on Android NPU with a source build

| Step | Details |
| ---- | ------- |
| 1. Build | `run_model`, `libLiteRt.so`, `libLiteRtDispatch_Qualcomm.so` for Android arm64:<br/>• Bazel: [HTP_INSTRUCTIONS.md → Build with Bazel → Run on device (Android)](./HTP_INSTRUCTIONS.md#run-on-device-android)<br/>• CMake: [HTP_INSTRUCTIONS.md → Build with CMake → Run on device (Android)](./HTP_INSTRUCTIONS.md#run-on-device-android-1) |
| 2. Push and run | Same commands as [Flow 5A step 2](#flow-5a-run-on-android-npu-with-prebuilts), using your build outputs instead of `android_arm64/` |

--------------------------------------------------------------------------------

## Flow 6: Compile and run on Linux aarch64

On Qualcomm **Linux aarch64** devices (e.g. QCS8275 on Ubuntu 24.04), the same
two packages compile **and** run the model on the device. On this platform the
SDK package also installs `vendors/qualcomm/dispatch/libLiteRtDispatch_Qualcomm.so`.

```mermaid
flowchart LR
  M[model.tflite] --> CM["CompiledModel.from_file()<br/>NPU | CPU"] --> N[HTP / NPU]
  S[ai-edge-litert-sdk-qualcomm<br/>plugin + dispatch + QNN libs] -.->|"defaults"| CM
```

**1. Prepare the device** (already done on devices set up as in
[IOT_DEVICE_SETUP.md](./IOT_DEVICE_SETUP.md#configure-device)):

```bash
sudo apt-get install -y libatomic1 qcom-fastrpc-dev
pip install ai-edge-litert ai-edge-litert-sdk-qualcomm
```

**2. Run:**

```python
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.environment import Environment
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import Options, QualcommOptions

model = CompiledModel.from_file(
    "model.tflite",
    # Optional: persist the on-device compiled model across runs.
    environment=Environment.create(compiler_cache_dir="/tmp/litert_cache"),
    options=Options(
        hardware_accelerators=HardwareAccelerator.NPU | HardwareAccelerator.CPU,
        qualcomm_options=QualcommOptions(
            htp_performance_mode=QualcommOptions.HTP_PERFORMANCE_MODE.BURST,
        ),
    ),
)
```

| Option | Default / behavior |
| ------ | ------------------ |
| `QualcommOptions.qnn_lib_dir` | From the SDK package: `lib/aarch64-oe-linux-gcc11.2` for glibc 2.34+; older glibc falls back to `lib/aarch64-ubuntu-gcc9.4` (HTP v68 only) |
| `QualcommOptions.dsp_skel_dir` | From the SDK package: every `lib/hexagon-<arch>/unsigned` directory |
| `QualcommOptions(enable_just_in_time=True)` | Compile in memory without a context binary (compiler cache not used) |
| Pre-compile on device | `aot_compile` with `qualcomm.Target(soc_model=qualcomm.SocModel.QCS8275)`, then load the output the same way |

Explicit `qnn_lib_dir` / `dsp_skel_dir` values take precedence over the
defaults.
