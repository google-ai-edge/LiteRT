# Samsung (Exynos) Runtime Performance Control

How to control the Exynos NPU performance level at runtime with LiteRT.

## Files

```
litert/
├── c/options/litert_samsung_options.h        # C API (performance mode)
├── cc/options/litert_samsung_options.h       # C++ wrapper (SamsungOptions)
├── tools/flags/vendors/samsung_flags.cc      # --samsung_performance_mode flag
└── vendors/samsung/dispatch/enn_manager.h    # Per-SoC performance table
```

## Performance Levels

| Level | C | C++ | TOML (`performance_mode`) | CLI (`--samsung_performance_mode`) |
|---|---|---|---|---|
| Low power | `kLiteRtSamsungPerformanceModeLowPower` | `PerformanceMode::kLowPower` | `0` | `low_power` |
| Balanced | `kLiteRtSamsungPerformanceModeBalanced` | `PerformanceMode::kBalanced` | `1` | `balanced` |
| Performance (default) | `kLiteRtSamsungPerformanceModePerformance` | `PerformanceMode::kPerformance` | `2` | `performance` |

## When It Is Applied

The performance level is **applied only when the model is opened**. Set it on
the options passed to `CompiledModel::Create()`.

Per-run options (`CompiledModel::Run(..., &run_options)`) do not change the
performance level on any current Exynos SoC: the ENN runtime applies the perf
preference when the model is opened. A per-run value is accepted and ignored.
To use a different level, create another `CompiledModel` with different
options.

## Usage

### C++

```cpp
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_samsung_options.h"

LITERT_ASSIGN_OR_RETURN(auto options, litert::Options::Create());
options.SetHardwareAccelerators(litert::HwAccelerators::kNpu);

LITERT_ASSIGN_OR_RETURN(auto& samsung,
                        options.GetOptions<litert::samsung::SamsungOptions>());
LITERT_RETURN_IF_ERROR(samsung.SetPerformanceMode(
    litert::samsung::SamsungOptions::PerformanceMode::kBalanced));

// The performance level is applied when the model is opened here.
LITERT_ASSIGN_OR_RETURN(auto compiled_model,
                        litert::CompiledModel::Create(env, model, options));
```

### C

```c
LrtSamsungOptions samsung_options;
LrtCreateSamsungOptions(&samsung_options);
LrtSamsungOptionsSetPerformanceMode(samsung_options,
                                    kLiteRtSamsungPerformanceModeBalanced);
```

`LrtSamsungOptionsGetPerformanceMode()` returns `kLiteRtStatusErrorNotFound`
when the level is not set.

### CLI tools

```sh
benchmark_model --graph=model.tflite --use_npu=true \
    --samsung_performance_mode=balanced
```
