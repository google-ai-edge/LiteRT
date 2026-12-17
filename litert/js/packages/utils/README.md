# @litertjs/utils

Shared Wasm and WebGPU utilities for `@litertjs/core` (LiteRT.js) and
`@litert-lm/core` (LiteRT-LM.js). It is not intended to be used directly.

- `createWasmLib` and `WasmModule` load and type Emscripten Wasm modules.
- `createDefaultWebGpuDevice(options)` requests a high-performance WebGPU
  adapter and device with the limits and features LiteRT/LiteRT-LM use, and
  calls `fixDeviceInfoWithWebGl`.
- `fixDeviceInfoWithWebGl(device)` fills in `device.adapterInfo.device` and
  `description` with the GPU's name when the browser only reports a bucketed GPU
  (for example every Apple Silicon GPU in Chrome). The Wasm runtimes read the
  GPU from `device.adapterInfo` to tune their kernels.
