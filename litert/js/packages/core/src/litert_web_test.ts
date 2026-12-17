/**
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {abs, add, argMax, author, AuthoredModel, avgPool2d, batchMatMul, cast, ceil, CompiledModel, concat, conv2d, cos, cumsum, depthToSpace, depthwiseConv2d, div, elu, embeddingLookup, Environment, equal, exp, expandDims, floor, floorDiv, floorMod, fromPixels, fullyConnected, gather, gatherNd, gelu, greater, greaterEqual, hardSwish, identity, imageToTensor, initFromWasmModule, leakyRelu, less, lessEqual, LiteRt, loadAndCompile, loadLiteRt, type LoadLiteRtOptions, loadModelAndWeights, log, logicalAnd, logicalNot, logicalOr, logistic, logSoftmax, maximum, maxPool2d, mean, minimum, mul, neg, nonMaxSuppression, notEqual, oneHot, pack, pad, pow, readAll, reduceMax, relu, relu6, renderTensorToCanvas, reshape, resizeBilinear, resizeNearestNeighbor, reverse, round, rsqrt, select, sin, slice, softmax, spaceToDepth, split, sqrt, squeeze, sub, sum, supportsFeature, tanh, Tensor, TensorBufferType, tile, topK, transpose, transposeConv2d, type TypedArray, unloadLiteRt, unpack} from '@litertjs/core';
// Placeholder for internal dependency on trusted resource url
import {type BigIntTypedArray, type NumberTypedArray} from './datatypes';
import {alignTo4} from './image_utils';
import {unwrapWasmResult} from './wasm_binding_types';

declare global {
  interface ArrayConstructor {
    from(iterable: NumberTypedArray): number[];
    from(iterable: BigIntTypedArray): bigint[];
    from(iterable: TypedArray): Array<number | bigint>;
  }
}

describe('LiteRt', () => {
  let liteRt: LiteRt;

  async function resetLiteRt(
      loadFromDirectory = false, options: LoadLiteRtOptions = {}) {
    unloadLiteRt();
    if (loadFromDirectory) {
      liteRt = await loadLiteRt('/wasm', options);
    } else {
      // clang-format off
      liteRt = await loadLiteRt('/wasm/litert_wasm_internal.js', options);
      // clang-format on
    }
  }

  beforeAll(async () => {
    jasmine.DEFAULT_TIMEOUT_INTERVAL = 600_000;
  });

  it('loads the WASM module from its js file', async () => {
    await resetLiteRt();
    expect(liteRt).toBeDefined();
  });

  it('loads the WASM module from a directory', async () => {
    await resetLiteRt(/* loadFromDirectory= */ true);
    expect(liteRt).toBeDefined();
  });

  it('reloads the WASM module', async () => {
    await resetLiteRt();
    expect(liteRt).toBeDefined();
  });

  describe('initFromWasmModule and CPU-only environment', () => {
    it('initializes from an existing WasmModule with cpuOnly option', async () => {
      await resetLiteRt();
      const wasmModule = liteRt.liteRtWasm;
      unloadLiteRt();

      const cpuLiteRt = await initFromWasmModule(wasmModule, {cpuOnly: true});
      try {
        expect(cpuLiteRt).toBeDefined();
        const env = cpuLiteRt.getDefaultEnvironment();
        expect(env.webGpuDevice).toBeNull();
        expect(env.cpuOnly).toBeTrue();
      } finally {
        unloadLiteRt();
        await resetLiteRt();
      }
    });

    it('creates a CPU-only environment without WebGPU device', async () => {
      await resetLiteRt();
      const env = await Environment.createCpuOnly(liteRt);
      expect(env.webGpuDevice).toBeNull();
      expect(env.cpuOnly).toBeTrue();
      env.delete();
    });

    it('loads and runs a model on CPU with cpuOnly environment', async () => {
      await resetLiteRt();
      const wasmModule = liteRt.liteRtWasm;
      unloadLiteRt();

      const cpuLiteRt = await initFromWasmModule(wasmModule, {cpuOnly: true});
      try {
        const model = await cpuLiteRt.loadAndCompile('/testdata/add_10x10.tflite');
        expect(model).toBeDefined();

        const onesData = new Float32Array(100).fill(1.0);
        const a = new Tensor(onesData, [10, 10]);

        const rangeData = new Float32Array(100);
        for (let i = 0; i < 100; i++) {
          rangeData[i] = i;
        }
        const b = new Tensor(rangeData, [10, 10]);

        const outputs = await model.run({'a': a, 'b': b});
        const outputData = await outputs['Identity'].data();

        const expectedData = new Float32Array(100);
        for (let i = 0; i < 100; i++) {
          expectedData[i] = onesData[i] + rangeData[i];
        }
        expect(outputData).toEqual(expectedData);

        a.delete();
        b.delete();
        outputs['Identity'].delete();
        model.delete();
      } finally {
        unloadLiteRt();
        await resetLiteRt();
      }
    });

    it('throws if LiteRT is already loading or loaded', async () => {
      await resetLiteRt();
      const wasmModule = liteRt.liteRtWasm;
      expect(() => initFromWasmModule(wasmModule))
          .toThrowError(/LiteRT is already loading \/ loaded/);
    });

    it('runs inference against litert_wasm_cpu_only without WebGPU', async () => {
      unloadLiteRt();
      // Load the CPU-only WASM binary directly.
      const cpuLiteRt = await loadLiteRt(
          trustedResourceUrl`/wasm/litert_wasm_cpu_only_internal.js`);
      try {
        expect(cpuLiteRt).toBeDefined();
        expect(cpuLiteRt.liteRtWasm.hasWebGpuSupport?.()).toBeFalse();
        const env = cpuLiteRt.getDefaultEnvironment();
        expect(env.webGpuDevice).toBeNull();
        expect(env.cpuOnly).toBeTrue();

        // Model compiles and runs on CPU without WebGPU device.
        const model = await cpuLiteRt.loadAndCompile('/testdata/add_10x10.tflite');
        expect(model).toBeDefined();

        const a = new Tensor(new Float32Array(100).fill(1.0), [10, 10]);
        const b = new Tensor(new Float32Array(100).fill(2.0), [10, 10]);
        const outputs = await model.run({'a': a, 'b': b});
        const outputData = await outputs['Identity'].data();

        expect(outputData).toEqual(new Float32Array(100).fill(3.0));

        a.delete();
        b.delete();
        outputs['Identity'].delete();
        model.delete();
      } finally {
        unloadLiteRt();
        await resetLiteRt();
      }
    });
  });

  describe('threaded wasm', () => {
    it('loads the threaded WASM module', async () => {
      try {
        await resetLiteRt(/* loadFromDirectory= */ true, {threads: true});
        expect(liteRt).toBeDefined();
      } finally {
        await resetLiteRt();
      }
    });

    it('uses `navigator.hardwareConcurrency` threads by default', async () => {
      await resetLiteRt(/* loadFromDirectory= */ true, {threads: true});
      const model = await loadAndCompile('/testdata/add_10x10.tflite');
      expect(model).toBeDefined();
      expect(model.options.cpuOptions.numThreads)
          .toBe(navigator.hardwareConcurrency);
      model.delete();
    });

    it('can set the number of threads', async () => {
      await resetLiteRt(/* loadFromDirectory= */ true, {threads: true});
      const model = await loadAndCompile('/testdata/add_10x10.tflite', {
        cpuOptions: {numThreads: 3},
      });
      expect(model).toBeDefined();
      expect(model.options.cpuOptions.numThreads).toBe(3);
      model.delete();
    });
  });

  describe('jspi wasm', () => {
    it('loads the JSPI Wasm module', async () => {
      if (await supportsFeature('jspi')) {
        try {
          await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
          expect(liteRt).toBeDefined();
        } finally {
          await resetLiteRt();
        }
      } else {
        pending('This browser does not support JSPI');
      }
    });

    it('loads, compiles, and runs a model on the webnn accelerator',
       async () => {
         if (await supportsFeature('webnn')) {
           await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
           const model = await loadAndCompile(
               '/testdata/add_10x10.tflite', {accelerator: 'webnn'});

           const identityData = new Float32Array(100).fill(1);
           const a = new Tensor(identityData, [10, 10]);

           const rangeData = new Float32Array(100);
           for (let i = 0; i < 100; i++) {
             rangeData[i] = i;
           }
           const b = new Tensor(rangeData, [10, 10]);

           const outputs = await model.run({'a': a, 'b': b});
           const outputData = await outputs['Identity'].data();

           const expectedData = new Float32Array(100);
           for (let i = 0; i < 100; i++) {
             expectedData[i] = identityData[i] + rangeData[i];
           }
           expect(outputData).toEqual(expectedData);
           expect(model.isFullyAccelerated).toBeTrue();

           a.delete();
           b.delete();
           outputs['Identity'].delete();
           model.delete();
           await resetLiteRt();
         } else {
           pending('This browser does not support WebNN');
         }
       });

    it('delegates fully to webnn if possible',
       async () => {
         if (await supportsFeature('webnn')) {
           await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
           const model = await loadAndCompile('/testdata/add_10x10.tflite', {
             accelerator: 'webnn',
             webNNOptions: {devicePreference: 'npu'}
           });
           expect(model.options.accelerator).toEqual('webnn');
           expect(model.isFullyAccelerated).toBeTrue();
           model.delete();
           await resetLiteRt();
         } else {
           pending('This browser does not support WebNN');
         }
       });

    it('throws an error if JSPI is not supported', async () => {
      if (await supportsFeature('jspi')) {
        pending('JSPI is supported in this browser');
      } else {
        await expectAsync(resetLiteRt(/* loadFromDirectory= */ true, {
          jspi: true
        })).toBeRejectedWithError('JSPI is not supported');
      }
    });

    it('compileModel returns a Promise with JSPI', async () => {
      if (await supportsFeature('jspi')) {
        await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
        const modelData = await fetch('/testdata/add_10x10.tflite')
                              .then(response => response.arrayBuffer())
                              .then(buffer => new Uint8Array(buffer));

        const wasmModule = liteRt.liteRtWasm;
        const ptr = wasmModule._malloc(modelData.byteLength) >>> 0;
        wasmModule.HEAPU8.set(modelData, ptr);

        const environment = liteRt.getDefaultEnvironment();
        const wasmModel = unwrapWasmResult(wasmModule.loadModel(
            environment.liteRtEnvironment, ptr, modelData.byteLength));

        const compileOptions = {};
        const result = wasmModule.compileModel(
            environment.liteRtEnvironment, wasmModel, compileOptions);

        expect(result).toBeInstanceOf(Promise);
        const compiledModel = unwrapWasmResult(await result);
        expect(compiledModel).toBeDefined();

        compiledModel.delete();
        wasmModel.delete();
        wasmModule._free(ptr);
      } else {
        pending('This browser does not support JSPI');
      }
    });

    it('compileModel returns a non-Promise without JSPI', async () => {
      if (await supportsFeature('jspi')) {
        pending('This test is for non-JSPI environments');
        return;
      }
      await resetLiteRt();
      const modelData = await fetch('/testdata/add_10x10.tflite')
                            .then(response => response.arrayBuffer())
                            .then(buffer => new Uint8Array(buffer));

      const wasmModule = liteRt.liteRtWasm;
      const ptr = wasmModule._malloc(modelData.byteLength) >>> 0;
      wasmModule.HEAPU8.set(modelData, ptr);

      const environment = liteRt.getDefaultEnvironment();
      const wasmModel = unwrapWasmResult(wasmModule.loadModel(
          environment.liteRtEnvironment, ptr, modelData.byteLength));

      const compileOptions = {};
      const result = wasmModule.compileModel(
          environment.liteRtEnvironment, wasmModel, compileOptions);

      expect(result).not.toBeInstanceOf(Promise);
      expect(result).toBeDefined();

      if (result instanceof CompiledModel) {
        result.delete();
      }
      wasmModel.delete();
      wasmModule._free(ptr);
    });

    describe('fallback model', () => {
      let model: CompiledModel;

      beforeAll(async () => {
        if (!(await supportsFeature('jspi'))) {
          pending('This browser does not support JSPI');
          return;
        }
        await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
        model = await loadAndCompile(
            '/testdata/fallback_model.tflite', {accelerator: 'webgpu'});
      });

      afterAll(async () => {
        if (model) {
          model.delete();
        }
        await resetLiteRt();
      });

      it('loads the model', () => {
        expect(model).toBeDefined();
      });

      it('is not fully accelerated (falls back to CPU)', () => {
        expect(model.isFullyAccelerated).toBeFalse();
      });

      it('logs a warning about partial delegation', async () => {
        const warnSpy = spyOn(console, 'warn');
        const tempModel = await loadAndCompile(
            '/testdata/fallback_model.tflite', {accelerator: 'webgpu'});
        expect(warnSpy).toHaveBeenCalledWith(
            '%c[LiteRT]%c Model not fully compiled for webgpu. Partially delegating to WASM execution.',
            'background: #FFA000; color: black; font-weight: bold; padding: 2px 5px; border-radius: 3px;',
            'font-weight: bold;'
        );
        tempModel.delete();
      });

      it('runs successfully with fallback', async () => {
        const inputData = new Float32Array([1, 2, 3, 4]);
        const input = new Tensor(inputData, [1, 4]);
        const outputs = await model.run([input]);
        expect(outputs).toBeDefined();
        expect(outputs.length).toBe(1);

        const outputTensor = outputs[0];
        expect(outputTensor).toBeDefined();

        const outputData = await outputTensor.data();
        const expectedOutput = new Float32Array([0, 0, 0, 0, 2, 3, 4, 5]);
        expect(outputData).toEqual(expectedOutput);

        input.delete();
        outputTensor.delete();
      });
    });

    describe('complex models with external weights', () => {
      beforeEach(async () => {
        if (!(await supportsFeature('jspi'))) {
          pending('This browser does not support JSPI');
          return;
        }
        await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
      });

      afterEach(async () => {
        await resetLiteRt();
      });

      // TODO(b/535068067) re-enable once external weights support is re-added.
      it('loads and runs a complex model with external weights (per-channel quantized)',
         async () => {
           pending(
               'TODO: b/535068067 - re-enable once external weights support is re-added.');
           const adapter = await navigator.gpu.requestAdapter();
           if (!adapter) throw new Error('No GPU adapter found.');
           const device = await adapter.requestDevice();
           liteRt.setWebGpuDevice(device);

           const writeBufferSpy =
               spyOn(device.queue, 'writeBuffer').and.callThrough();

           const modelResponse = await fetch(
               '/testdata/complexExtWeight/per_channel/model.tflite');
           const modelData = new Uint8Array(await modelResponse.arrayBuffer());

           const weightsResponse = await fetch(
               '/testdata/complexExtWeight/per_channel/weights.bin');
           const weightsStream = weightsResponse.body!;

           const model = await loadModelAndWeights(modelData, weightsStream, {
             environment: new Environment({webGpuDevice: device}),
             accelerator: 'webgpu'
           });

           expect(writeBufferSpy).toHaveBeenCalled();

           const inputDetails = model.getInputDetails();
           const outputDetails = model.getOutputDetails();

           expect(inputDetails.length).toBe(2);
           expect(outputDetails.length).toBe(1);

           const input0Data = new Float32Array(32).fill(0.5);
           const input0 =
               await (new Tensor(input0Data, Array.from(inputDetails[0].shape)))
                   .moveTo('webgpu');

           const input1Data = new Float32Array(32).fill(0.5);
           const input1 =
               await (new Tensor(input1Data, Array.from(inputDetails[1].shape)))
                   .moveTo('webgpu');

           const inputs: {[key: string]: Tensor} = {};
           inputs[inputDetails[0].name] = input0;
           inputs[inputDetails[1].name] = input1;

           console.log('[Test2] Input Details:', JSON.stringify(inputDetails));
           console.log(
               '[Test2] Output Details:', JSON.stringify(outputDetails));
           console.log('[Test2] Starting inference...');

           const result = await model.run(inputs);
           const output0 = await result[outputDetails[0].name].data();
           console.log(
               'complex model per-channel output0 values: ',
               Array.from(output0));
           expect(output0.length).toBe(64);

           let allZeros = true;
           for (let i = 0; i < output0.length; i++) {
             if (output0[i] !== 0) {
               allZeros = false;
               break;
             }
           }
           expect(allZeros).toBe(false);

           model.delete();
           input0.delete();
           input1.delete();
           for (const name of Object.keys(result)) {
             result[name].delete();
           }
         });
    });

    describe('complex models with external weights', () => {
      beforeEach(async () => {
        if (!(await supportsFeature('jspi'))) {
          pending('This browser does not support JSPI');
          return;
        }
        await resetLiteRt(/* loadFromDirectory= */ true, {jspi: true});
      });

      afterEach(async () => {
        await resetLiteRt();
      });

      // TODO(b/535068067) re-enable once external weights support is re-added.
      it('loads and runs a complex model with external weights', async () => {
        pending(
            'TODO: b/535068067 - re-enable once external weights support is re-added.');
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('No GPU adapter found.');
        const device = await adapter.requestDevice();
        liteRt.setWebGpuDevice(device);

        const writeBufferSpy =
            spyOn(device.queue, 'writeBuffer').and.callThrough();

        const modelResponse =
            await fetch('/testdata/complexExtWeight/model.tflite');
        const modelData = new Uint8Array(await modelResponse.arrayBuffer());

        const weightsResponse =
            await fetch('/testdata/complexExtWeight/weights.bin');
        const weightsStream = weightsResponse.body!;

        const model = await loadModelAndWeights(modelData, weightsStream, {
          environment: new Environment({webGpuDevice: device}),
          accelerator: 'webgpu'
        });

        expect(writeBufferSpy).toHaveBeenCalled();

        const inputDetails = model.getInputDetails();
        const outputDetails = model.getOutputDetails();

        expect(inputDetails.length).toBe(2);
        expect(outputDetails.length).toBe(1);

        const input0Data = new Float32Array(32).fill(0.5);
        const input0 =
            await (new Tensor(input0Data, Array.from(inputDetails[0].shape)))
                .moveTo('webgpu');

        const input1Data = new Float32Array(32).fill(0.5);
        const input1 =
            await (new Tensor(input1Data, Array.from(inputDetails[1].shape)))
                .moveTo('webgpu');

        const inputs: {[key: string]: Tensor} = {};
        inputs[inputDetails[0].name] = input0;
        inputs[inputDetails[1].name] = input1;

        const result = await model.run(inputs);
        const output0 = await result[outputDetails[0].name].data();
        console.log('complex model output0 values: ', Array.from(output0));
        expect(output0.length).toBe(64);

        let allZeros = true;
        for (let i = 0; i < output0.length; i++) {
          if (output0[i] !== 0) {
            allZeros = false;
            break;
          }
        }
        expect(allZeros).toBe(true);

        model.delete();
        input0.delete();
        input1.delete();
        for (const name of Object.keys(result)) {
          result[name].delete();
        }
      });

      // TODO(b/535068067) re-enable once external weights support is re-added.
      it('loads and runs a complex model with external weights (per-channel quantized)',
         async () => {
           pending(
               'TODO: b/535068067 - re-enable once external weights support is re-added.');
           const adapter = await navigator.gpu.requestAdapter();
           if (!adapter) throw new Error('No GPU adapter found.');
           const device = await adapter.requestDevice();
           liteRt.setWebGpuDevice(device);

           const writeBufferSpy =
               spyOn(device.queue, 'writeBuffer').and.callThrough();

           const modelResponse = await fetch(
               '/testdata/complexExtWeight/per_channel/model.tflite');
           const modelData = new Uint8Array(await modelResponse.arrayBuffer());

           const weightsResponse = await fetch(
               '/testdata/complexExtWeight/per_channel/weights.bin');
           const weightsStream = weightsResponse.body!;

           const model = await loadModelAndWeights(modelData, weightsStream, {
             environment: new Environment({webGpuDevice: device}),
             accelerator: 'webgpu'
           });

           expect(writeBufferSpy).toHaveBeenCalled();

           const inputDetails = model.getInputDetails();
           const outputDetails = model.getOutputDetails();

           expect(inputDetails.length).toBe(2);
           expect(outputDetails.length).toBe(1);

           const input0Data = new Float32Array(32).fill(0.5);
           const input0 =
               await (new Tensor(input0Data, Array.from(inputDetails[0].shape)))
                   .moveTo('webgpu');

           const input1Data = new Float32Array(32).fill(0.5);
           const input1 =
               await (new Tensor(input1Data, Array.from(inputDetails[1].shape)))
                   .moveTo('webgpu');

           const inputs: {[key: string]: Tensor} = {};
           inputs[inputDetails[0].name] = input0;
           inputs[inputDetails[1].name] = input1;

           console.log('[Test2] Input Details:', JSON.stringify(inputDetails));
           console.log(
               '[Test2] Output Details:', JSON.stringify(outputDetails));
           console.log('[Test2] Starting inference...');

           const result = await model.run(inputs);
           const output0 = await result[outputDetails[0].name].data();
           console.log(
               'complex model per-channel output0 values: ',
               Array.from(output0));
           expect(output0.length).toBe(64);

           let allZeros = true;
           for (let i = 0; i < output0.length; i++) {
             if (output0[i] !== 0) {
               allZeros = false;
               break;
             }
           }
           expect(allZeros).toBe(false);

           model.delete();
           input0.delete();
           input1.delete();
           for (const name of Object.keys(result)) {
             result[name].delete();
           }
         });
    });
  });

  it('setDefaultEnvironment() sets the default environment', async () => {
    await resetLiteRt();
    const environment = new Environment({webGpuDevice: null});
    liteRt.setDefaultEnvironment(environment);
    expect(liteRt.getDefaultEnvironment()).toBe(environment);
  });

  it('setWebGpuDevice() sets the WebGPU device', async () => {
    await resetLiteRt();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error('No GPU adapter found.');
    }
    const device = await adapter.requestDevice();
    liteRt.setWebGpuDevice(device);
    expect(liteRt.getWebGpuDevice()).toBe(device);
  });

  describe('loadAndCompile', () => {
    // Some of these tests that intentionally cause C++ exceptions leave
    // LiteRT's wasm in a bad state. Reset it after each test to prevent
    // cascading failures.
    beforeEach(resetLiteRt);
    const modelPath = '/testdata/add_10x10.tflite';  // A small test model.
    const model2Path = '/testdata/multi_signature_model.tflite';

    it('loads from a Uint8Array', async () => {
      const modelData = await fetch(modelPath);
      const model =
          await loadAndCompile(new Uint8Array(await modelData.arrayBuffer()));
      expect(model).toBeDefined();
      model.delete();
    });

    it('loads from a string URL', async () => {
      const model = await loadAndCompile(modelPath);
      expect(model).toBeDefined();
      model.delete();
    });

    it('loads from a URL object', async () => {
      const modelUrl = new URL(`${location.origin}${modelPath}`);
      const model = await loadAndCompile(modelUrl);
      expect(model).toBeDefined();
      model.delete();
    });

    it('loads from a ReadableStreamDefaultReader', async () => {
      const modelData = await fetch(modelPath);
      const modelReader = modelData.body!.getReader();
      const model = await loadAndCompile(modelReader);
      expect(model).toBeDefined();
      model.delete();
    });

    it('throws when loading a huge model from a ReadableStreamDefaultReader',
       async () => {
         // TODO(msoulanille): Remove this test when we support loading large
         // models.
         const fakeModel = new ReadableStream<Uint8Array>({
           start(controller) {
             controller.enqueue(new Uint8Array(1.5e9));
             controller.enqueue(new Uint8Array(1.5e9));
             controller.close();
           }
         });

         await expectAsync(loadAndCompile(fakeModel.getReader()))
             .toBeRejectedWithError(/Model is too large/);
       });

    it('throws an error when given a bad model', async () => {
      const badModel =
          new TextEncoder().encode('****BADM and some extra data here.');

      await expectAsync(loadAndCompile(badModel))
          .toBeRejectedWithError(/Failed to load model from buffer/);
    });

    it('fails many times without corrupting the Wasm module', async () => {
      // Errors from C++ bindings used to be thrown as JS exceptions from inside
      // Wasm. That skipped C++ destructors and never restored the Wasm stack
      // pointer, so each error leaked Wasm stack until it overflowed.
      const badModel =
          new TextEncoder().encode('****BADM and some extra data here.');
      let unexpected: unknown = undefined;
      for (let i = 0; i < 5000 && unexpected === undefined; ++i) {
        try {
          const model = await loadAndCompile(badModel);
          model.delete();
          unexpected = `Iteration ${i}: loadAndCompile did not throw.`;
        } catch (e) {
          if (!(e instanceof Error) ||
              !/Failed to load model from buffer/.test(e.message)) {
            unexpected = e;
          }
        }
      }
      expect(unexpected).toBeUndefined();

      const model = await loadAndCompile(modelPath);
      expect(model).toBeDefined();
      model.delete();
    });

    it('loads two models', async () => {
      const [model1, model2] = await Promise.all([
        loadAndCompile(modelPath),
        loadAndCompile(model2Path),
      ]);
      expect(model1).toBeDefined();
      expect(model2).toBeDefined();
      model1.delete();
      model2.delete();
    });

    it('loads with compileOptions with undefined accelerator', async () => {
      const model = await loadAndCompile(modelPath, {accelerator: undefined});
      expect(model).toBeDefined();
      model.delete();
    });

    it('loads with compileOptions with wasm accelerator', async () => {
      const model = await loadAndCompile(modelPath, {accelerator: 'wasm'});
      expect(model).toBeDefined();
      model.delete();
    });

    it('defaults to webgpu if unspecified and a WebGPU device is available',
       async () => {
         const adapter = await navigator.gpu.requestAdapter();
         if (!adapter) {
           throw new Error('No GPU adapter found.');
         }
         const device = await adapter.requestDevice();
         liteRt.setWebGpuDevice(device);
         const model = await loadAndCompile(modelPath, {
           environment: new Environment({webGpuDevice: device}),
         });
         expect(model.options.accelerator).toBe('webgpu');
         model.delete();
       });

    it('defaults to wasm if unspecified and no WebGPU device is available',
       async () => {
         const model = await loadAndCompile(modelPath, {
           environment: new Environment({webGpuDevice: null}),
         });
         expect(model.options.accelerator).toBe('wasm');
         model.delete();
       });

    it('throws an error if WebGPU is requested but no device is available',
       async () => {
         await expectAsync(loadAndCompile(modelPath, {
           environment: new Environment({webGpuDevice: null}),
           accelerator: 'webgpu',
         })).toBeRejectedWithError(/no WebGPU device is set/);
       });

    it('throws an error with compileOptions with unsupported accelerator type',
       async () => {
         await expectAsync(loadAndCompile(modelPath, {
           // this test is designed to throw an error, using any to
           // contruct a mock CompileOptions object.
           // tslint:disable-next-line:no-any
           accelerator: 'unsupported' as any
         })).toBeRejectedWithError(/Invalid accelerator: unsupported/);
       });

    it('loads with compileOptions with webgpu accelerator and fp16 precision',
       async () => {
         const adapter = await navigator.gpu.requestAdapter();
         if (!adapter) {
           throw new Error('No GPU adapter found.');
         }
         const device = await adapter.requestDevice();
         liteRt.setWebGpuDevice(device);
         const model = await loadAndCompile(modelPath, {
           environment: new Environment({webGpuDevice: device}),
           accelerator: 'webgpu',
           gpuOptions: {precision: 'fp16'},
         });
         expect(model).toBeDefined();
         expect(model.options.accelerator).toBe('webgpu');
         expect(model.options.gpuOptions).toBeDefined();
         expect(model.options.gpuOptions!.precision).toBe('fp16');
         model.delete();
       });

    it('loads with compileOptions with webgpu accelerator and fp32 precision',
       async () => {
         const adapter = await navigator.gpu.requestAdapter();
         if (!adapter) {
           throw new Error('No GPU adapter found.');
         }
         const device = await adapter.requestDevice();
         liteRt.setWebGpuDevice(device);
         const model = await loadAndCompile(modelPath, {
           environment: new Environment({webGpuDevice: device}),
           accelerator: 'webgpu',
           gpuOptions: {precision: 'fp32'},
         });
         expect(model).toBeDefined();
         expect(model.options.accelerator).toBe('webgpu');
         expect(model.options.gpuOptions).toBeDefined();
         expect(model.options.gpuOptions!.precision).toBe('fp32');
         model.delete();
       });

    it('throws with invalid webgpu precision', async () => {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) {
        throw new Error('No GPU adapter found.');
      }
      const device = await adapter.requestDevice();
      liteRt.setWebGpuDevice(device);
      await expectAsync(loadAndCompile(modelPath, {
        environment: new Environment({webGpuDevice: device}),
        accelerator: 'webgpu',
        // tslint:disable-next-line:no-any
        gpuOptions: {precision: 'invalid' as any},
      })).toBeRejectedWithError(/Invalid WebGPU precision: invalid/);
    });

    it('loads with compileOptions with webnn accelerator', async () => {
      // TODO: markoristic - migrate this test to jspi section once webnn
      // execution is supported. (i.e. run is async)
      try {
        const model = await loadAndCompile(modelPath, {accelerator: 'webnn'});
        expect(model).toBeDefined();
        model.delete();
      } catch (e) {
        const errorMessage = (e as Error).message;
        expect(errorMessage).not.toContain('Invalid accelerator');
      }
    });

    it('throws an error if WebGPU is requested but no WebGPU device is available',
       async () => {
         await expectAsync(loadAndCompile(modelPath, {
           environment: new Environment({webGpuDevice: null}),
           accelerator: 'webgpu',
         })).toBeRejectedWithError(/no WebGPU device is set/);
       });

    describe('fallback on non-JSPI', () => {
      beforeEach(resetLiteRt);

      it('falls back to WASM if model is not fully delegated to WebGPU on non-JSPI',
         async () => {
           const device = liteRt.getWebGpuDevice();
           if (!device) {
             pending('No WebGPU device found in default environment.');
             return;
           }
           // tslint:disable-next-line:no-any
           const originalSuspending = (globalThis.WebAssembly as any).Suspending;
           const needToMock = 'Suspending' in globalThis.WebAssembly;
           let jspiMocked = false;

           if (needToMock) {
             try {
               // In strict mode, delete will throw if the property is non-configurable.
               // tslint:disable-next-line:no-any
               jspiMocked = delete (globalThis.WebAssembly as any).Suspending;
               if (!jspiMocked) {
                 pending('Cannot mock JSPI (delete returned false).');
                 return;
               }
             } catch (e) {
               pending(`Cannot mock JSPI (delete threw error: ${e}).`);
               return;
             }
           }

           try {
             const model = await loadAndCompile('/testdata/fallback_model.tflite', {
               environment: new Environment({webGpuDevice: device}),
               accelerator: 'webgpu',
             });

             expect(model).toBeDefined();
             // Assert that it fell back to WASM
             expect(model.options.accelerator).toBe('wasm');

             // Run the model to make sure it works
             const inputData = new Float32Array([1, 2, 3, 4]);
             const input = new Tensor(inputData, [1, 4]);
             const outputs = await model.run([input]);
             expect(outputs).toBeDefined();
             expect(outputs.length).toBe(1);

             const outputTensor = outputs[0];
             expect(outputTensor).toBeDefined();

             const outputData = await outputTensor.data();
             const expectedOutput = new Float32Array([0, 0, 0, 0, 2, 3, 4, 5]);
             expect(outputData).toEqual(expectedOutput);

             input.delete();
             outputTensor.delete();
             model.delete();
           } finally {
             // Restore JSPI support status if we mocked it
             if (needToMock && jspiMocked && originalSuspending) {
               // tslint:disable-next-line:no-any
               (globalThis.WebAssembly as any).Suspending = originalSuspending;
             }
           }
         });
    });
  });

  describe('input / output details', () => {
    let multiSignatureModel: CompiledModel;

    beforeAll(async () => {
      await resetLiteRt(true, {threads: false});
      multiSignatureModel =
          await loadAndCompile('/testdata/multi_signature_model.tflite');
    });

    afterAll(() => {
      multiSignatureModel.delete();
    });

    it('gets input details about the default signature', async () => {
      const inputDetails = multiSignatureModel.getInputDetails();
      expect(inputDetails).toEqual([
        {
          name: 'b',
          index: 0,
          dtype: 'float32',
          shape: new Int32Array([10, 10]),
          supportedBufferTypes:
              new Set([TensorBufferType.WEB_GPU_BUFFER_PACKED]),
        },
        {
          name: 'a',
          index: 1,
          dtype: 'float32',
          shape: new Int32Array([10, 10]),
          supportedBufferTypes:
              new Set([TensorBufferType.WEB_GPU_BUFFER_PACKED]),
        },
      ]);
    });

    it('gets output details about the default signature', async () => {
      const outputDetails = multiSignatureModel.getOutputDetails();
      expect(outputDetails).toEqual([
        {
          name: 'output',
          index: 0,
          dtype: 'float32',
          shape: new Int32Array([10, 10]),
          supportedBufferTypes:
              new Set([TensorBufferType.WEB_GPU_BUFFER_PACKED]),
        },
      ]);
    });

    it('gets input details about a specific signature', async () => {
      const inputDetails =
          multiSignatureModel.signatures['mul'].getInputDetails();
      expect(inputDetails).toEqual([
        {
          name: 'b',
          index: 0,
          dtype: 'float32',
          shape: new Int32Array([10, 10]),
          supportedBufferTypes:
              new Set([TensorBufferType.WEB_GPU_BUFFER_PACKED]),
        },
        {
          name: 'a',
          index: 1,
          dtype: 'float32',
          shape: new Int32Array([10, 10]),
          supportedBufferTypes:
              new Set([TensorBufferType.WEB_GPU_BUFFER_PACKED]),
        },
      ]);
    });

    it('gets output details about a specific signature', async () => {
      const outputDetails =
          multiSignatureModel.signatures['mul'].getOutputDetails();
      expect(outputDetails).toEqual([
        {
          name: 'output',
          index: 0,
          dtype: 'float32',
          shape: new Int32Array([10, 10]),
          supportedBufferTypes:
              new Set([TensorBufferType.WEB_GPU_BUFFER_PACKED]),
        },
      ]);
    });
  });

  describe('tensors', () => {
    it('creates a tensor from a Float32Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('float32');
      expect(tensor.type.layout.dimensions).toEqual([3]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Int32Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Int32Array([1, 2, 3, 4, 5]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('int32');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Uint8Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Uint8Array([1, 2, 3, 4, 5]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('uint8');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Int8Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Int8Array([-1, 2, -3, 4, -5]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('int8');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a bool tensor from a Uint8Array with bool dtype', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Uint8Array([1, 0, 1, 0, 1]);
      const tensor = new Tensor(data, [5], 'bool');
      expect(tensor.type.dtype).toEqual('bool');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Int16Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Int16Array([1, 2, 3, 4, 5]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('int16');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Uint16Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Uint16Array([1, 2, 3, 4, 5]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('uint16');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Float16Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float16Array([1.0, 2.0, 3.0]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('float16');
      expect(tensor.type.layout.dimensions).toEqual([3]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a BigInt64Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new BigInt64Array([1n, 2n, 3n, 4n, 5n]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('int64');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a BigUint64Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new BigUint64Array([1n, 2n, 3n, 4n, 5n]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('uint64');
      expect(tensor.type.layout.dimensions).toEqual([5]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a Float64Array', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float64Array([1.234, 2.345, 3.456]);
      const tensor = new Tensor(data);
      expect(tensor.type.dtype).toEqual('float64');
      expect(tensor.type.layout.dimensions).toEqual([3]);
      expect(await tensor.data()).toEqual(data);
    });

    it('creates a tensor from a GPUBuffer', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);

      const device = liteRt.getWebGpuDevice()!;

      const gpuBuffer = device.createBuffer({
        size: data.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
      });
      new Float32Array(gpuBuffer.getMappedRange()).set(data);
      gpuBuffer.unmap();

      const tensor =
          new Tensor(gpuBuffer, [3], 'float32', liteRt.getDefaultEnvironment());
      expect(tensor.type.dtype).toEqual('float32');
      expect(tensor.type.layout.dimensions).toEqual([3]);
      expect(await tensor.data()).toEqual(data);
      expect(tensor.bufferType).toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
      expect(tensor.accelerator).toEqual('webgpu');
      tensor.delete();
      gpuBuffer.destroy();
    });

    it('calls the onDelete callback when deleted', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const onDelete = jasmine.createSpy('onDelete');
      const tensor = new Tensor(data, undefined, undefined, onDelete);
      tensor.delete();
      expect(onDelete).toHaveBeenCalled();
    });

    it('fails when passing a float16 tensor to a float32 model', async () => {
      await resetLiteRt(true, {threads: false});
      const model = await loadAndCompile(
          '/testdata/add_10x10.tflite', {accelerator: 'webgpu'});

      const data = new Float16Array(100).fill(1.0);
      const device = liteRt.getWebGpuDevice()!;

      const gpuBuffer = device.createBuffer({
        size: data.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
      });
      new Uint16Array(gpuBuffer.getMappedRange()).set(data);
      gpuBuffer.unmap();

      const tensor = new Tensor(
          gpuBuffer, [10, 10], 'float16', liteRt.getDefaultEnvironment());

      const bData = new Float32Array(100);
      const bTensor = new Tensor(bData, [10, 10]);

      // Expect failure because the model expects float32
      await expectAsync(model.run({'a': tensor, 'b': bTensor}))
          .toBeRejectedWithError(
              /TensorBuffer ranked tensor type float16.*does not match expected ranked tensor type float32/);

      bTensor.delete();
      tensor.delete();
      model.delete();
      gpuBuffer.destroy();
    });

    it('environment is the default when not provided', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const tensor = new Tensor(data);
      expect(tensor.environment).toBe(liteRt.getDefaultEnvironment());
    });

    it('environment is the provided one when provided', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const environment = new Environment({webGpuDevice: null});
      const tensor = new Tensor(data, undefined, environment);
      expect(tensor.environment).toBe(environment);
    });

    it('copies a CPU tensor to a float32 WebGPU tensor and back', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const cpuTensor = new Tensor(data);
      expect(cpuTensor.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
      expect(cpuTensor.accelerator).toEqual('wasm');
      const gpuTensor = await cpuTensor.copyTo('webgpu');
      expect(gpuTensor.bufferType)
          .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
      expect(gpuTensor.accelerator).toEqual('webgpu');

      // Copy back to CPU.
      const cpuTensor2 = await gpuTensor.copyTo('wasm');
      expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
      expect(cpuTensor2.accelerator).toEqual('wasm');
      // Copy back again to verify that gpuTensor is still valid after one copy.
      const cpuTensor3 = await gpuTensor.copyTo('wasm');
      expect(cpuTensor3.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
      expect(cpuTensor3.accelerator).toEqual('wasm');

      // Source tensor is still valid after copy.
      expect(await cpuTensor.data()).toEqual(data);
      // Copy actually copies the data.
      expect(await cpuTensor2.data()).toEqual(data);
      expect(await cpuTensor3.data()).toEqual(data);
      cpuTensor.delete();
      gpuTensor.delete();
      cpuTensor2.delete();
      cpuTensor3.delete();
    });

    it('creates symbolic tensor arithmetic graph nodes using member methods and free functions on CPU',
       async () => {
         await resetLiteRt(true, {threads: false});
         const dataA = new Float32Array([1.0, 2.0, 3.0]);
         const dataB = new Float32Array([4.0, 5.0, 6.0]);
         const tensorA = new Tensor(dataA);
         const tensorB = new Tensor(dataB);

         // Test member method syntax
         const addedMember = tensorA.add(tensorB);
         expect(addedMember).toBeDefined();
         expect(addedMember.type.dtype).toEqual('float32');
         expect(addedMember.type.layout.dimensions).toEqual([3]);

         // Test free function syntax
         const addedFree = add(tensorA, tensorB);
         expect(addedFree).toBeDefined();
         expect(addedFree.type.dtype).toEqual('float32');
         expect(addedFree.type.layout.dimensions).toEqual([3]);

         const mulFree = mul(tensorA, tensorB);
         expect(mulFree).toBeDefined();
         expect(mulFree.type.dtype).toEqual('float32');

         const subFree = sub(tensorA, tensorB);
         expect(subFree).toBeDefined();
         expect(subFree.type.dtype).toEqual('float32');

         const divFree = div(tensorA, tensorB);
         expect(divFree).toBeDefined();
         expect(divFree.type.dtype).toEqual('float32');

         const reluFree = relu(tensorA);
         expect(reluFree).toBeDefined();
         expect(reluFree.type.dtype).toEqual('float32');

         tensorA.delete();
         tensorB.delete();
         addedMember.delete();
         addedFree.delete();
         mulFree.delete();
         subFree.delete();
         divFree.delete();
         reluFree.delete();
       });

    it('throws when performing arithmetic operations on tensors from different environments',
       async () => {
         await resetLiteRt(true, {threads: false});
         const data = new Float32Array([1.0, 2.0, 3.0]);
         const tensorA = new Tensor(data);
         const env2 = new Environment({webGpuDevice: null});
         const tensorB = new Tensor(data, undefined, env2);

         expect(() => add(tensorA, tensorB))
             .toThrowError(
                 'Cannot perform arithmetic operations on tensors from different environments.');
         expect(() => tensorA.add(tensorB))
             .toThrowError(
                 'Cannot perform arithmetic operations on tensors from different environments.');

         tensorA.delete();
         tensorB.delete();
       });

    it('throws when performing arithmetic operations on deleted tensors',
       async () => {
         await resetLiteRt(true, {threads: false});
         const data = new Float32Array([1.0, 2.0, 3.0]);
         const tensorA = new Tensor(data);
         const tensorB = new Tensor(data);
         tensorA.delete();

         expect(() => add(tensorA, tensorB))
             .toThrowError('Tensor is deleted and cannot be used.');
         expect(() => tensorA.add(tensorB))
             .toThrowError('Tensor is deleted and cannot be used.');
         expect(() => add(tensorB, tensorA))
             .toThrowError('Tensor is deleted and cannot be used.');
         expect(() => relu(tensorA))
             .toThrowError('Tensor is deleted and cannot be used.');
         expect(() => cast(tensorA, 'int32'))
             .toThrowError('Tensor is deleted and cannot be used.');
         expect(() => tensorA.cast('int32'))
             .toThrowError('Tensor is deleted and cannot be used.');

         tensorB.delete();
       });

    it('authors and executes tensor graph with author(fn)', async () => {
      await resetLiteRt(true, {threads: false});
      const dataA = new Float32Array([1.0, 2.0, 3.0]);
      const dataB = new Float32Array([4.0, 5.0, 6.0]);
      const tensorA = new Tensor(dataA);
      const tensorB = new Tensor(dataB);

      // 1. Author tensor function
      function myGraph(a: Tensor, b: Tensor): Tensor {
        return a.add(b).mul(
            a);  // (a + b) * a = [5, 7, 9] * [1, 2, 3] = [5, 14, 27]
      }

      // 2. Author with author(fn)
      const authoredModel = author(myGraph, {accelerator: 'wasm'});

      // 3. Execute (amortizes compilation on first run)
      const result = await authoredModel.run(tensorA, tensorB);
      expect(result).toBeDefined();
      expect(Array.from(await result.data())).toEqual([5, 14, 27]);

      // 4. Subsequent run should reuse cached compiled model
      const result2 = await authoredModel.run(tensorA, tensorB);
      expect(Array.from(await result2.data())).toEqual([5, 14, 27]);

      tensorA.delete();
      tensorB.delete();
      result.delete();
      result2.delete();
      authoredModel.delete();
    });

    it('compiles authored model ahead of time using PlaceholderSpec without executing inference',
       async () => {
         await resetLiteRt(true, {threads: false});
         const authoredModel =
             new AuthoredModel((x: Tensor) => x.mul(x), {accelerator: 'wasm'});

         const spec = {shape: [3], dataType: 'float32' as const};
         expect(authoredModel.hasCompiledSignature(spec)).toBeFalse();

         // Compile ahead of time without running inference
         await authoredModel.compile(spec);
         expect(authoredModel.hasCompiledSignature(spec)).toBeTrue();

         // First run should use the compiled signature
         const inputTensor = new Tensor(new Float32Array([2.0, 3.0, 4.0]));
         const result = await authoredModel.run(inputTensor);
         expect(Array.from(await result.data())).toEqual([4, 9, 16]);

         inputTensor.delete();
         result.delete();
         authoredModel.delete();
       });

    it('compiles multi-input authored model with dictionary specs',
       async () => {
         await resetLiteRt(true, {threads: false});
         const authoredModel = new AuthoredModel(
             (inputs: Record<string, Tensor>) => inputs['a'].add(inputs['b']),
             {accelerator: 'wasm'});

         const dictSpec = {
           a: {shape: [2], dataType: 'float32' as const},
           b: {shape: [2], dataType: 'float32' as const},
         };
         expect(authoredModel.hasCompiledSignature(dictSpec)).toBeFalse();

         await authoredModel.compile(dictSpec);
         expect(authoredModel.hasCompiledSignature(dictSpec)).toBeTrue();

         const tensorA = new Tensor(new Float32Array([10.0, 20.0]));
         const tensorB = new Tensor(new Float32Array([1.0, 2.0]));
         const result = await authoredModel.run({a: tensorA, b: tensorB});
         expect(Array.from(await result.data())).toEqual([11, 22]);

         tensorA.delete();
         tensorB.delete();
         result.delete();
         authoredModel.delete();
       });

    it('compiles with concrete dummy tensor and reuses for subsequent run',
       async () => {
         await resetLiteRt(true, {threads: false});
         const authoredModel =
             new AuthoredModel((x: Tensor) => x.add(x), {accelerator: 'wasm'});

         const dummy = new Tensor(new Float32Array([0.0, 0.0]));
         expect(authoredModel.hasCompiledSignature(dummy)).toBeFalse();

         await authoredModel.compile(dummy);
         expect(authoredModel.hasCompiledSignature(dummy)).toBeTrue();
         dummy.delete();

         const live = new Tensor(new Float32Array([5.0, 15.0]));
         const result = await authoredModel.run(live);
         expect(Array.from(await result.data())).toEqual([10, 30]);

         live.delete();
         result.delete();
         authoredModel.delete();
       });

    it('throws error when compile is called on a deleted model', async () => {
      await resetLiteRt(true, {threads: false});
      const authoredModel =
          new AuthoredModel((x: Tensor) => x, {accelerator: 'wasm'});
      authoredModel.delete();

      await expectAsync(
          authoredModel.compile({shape: [1], dataType: 'float32'}),
          )
          .toBeRejectedWithError(/AuthoredModel is deleted and cannot be used/);
    });

    it('compiles multi-signature authored model with shared weights into a single CompiledModel',
       async () => {
         await resetLiteRt(true, {threads: false});
         const weight = new Tensor(new Float32Array([2.0, 3.0, 5.0]));
         const authoredModel = new AuthoredModel(
             (x: Tensor) => x.mul(weight),
             {accelerator: 'wasm'},
         );

         // Compile two signatures upfront: shape [1, 3] and shape [2, 3]
         const spec1 = {shape: [1, 3], dataType: 'float32' as const};
         const spec2 = {shape: [2, 3], dataType: 'float32' as const};
         await authoredModel.compile([[spec1], [spec2]]);

         expect(authoredModel.hasCompiledSignature(spec1)).toBeTrue();
         expect(authoredModel.hasCompiledSignature(spec2)).toBeTrue();
         expect(authoredModel.compiledModel).toBeDefined();

         // Verify exactly ONE CompiledModel with 2 signatures was created
         const signatures = authoredModel.compiledModel!.signatures;
         expect(Object.keys(signatures).length).toBe(2);

         // Run shape 1: [1, 3]
         const input1 =
             new Tensor(new Float32Array([10.0, 20.0, 30.0]), [1, 3]);
         const out1 = await authoredModel.run(input1);
         expect(Array.from(await out1.data())).toEqual([20.0, 60.0, 150.0]);

         // Run shape 2: [2, 3]
         const input2 = new Tensor(
             new Float32Array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
             [2, 3],
         );
         const out2 = await authoredModel.run(input2);
         expect(Array.from(await out2.data())).toEqual([
           2.0,
           6.0,
           15.0,
           8.0,
           15.0,
           30.0,
         ]);

         // Verify calling compile() a second time succeeds and creates a new
         // CompiledModel
         const spec3 = {shape: [3, 3], dataType: 'float32' as const};
         await authoredModel.compile([[spec3]]);
         expect(authoredModel.hasCompiledSignature(spec3)).toBeTrue();

         const input3 = new Tensor(
             new Float32Array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
             [3, 3],
         );
         const out3 = await authoredModel.run(input3);
         expect(Array.from(await out3.data())).toEqual([
           2.0,
           6.0,
           15.0,
           8.0,
           15.0,
           30.0,
           14.0,
           24.0,
           45.0,
         ]);

         weight.delete();
         input1.delete();
         input2.delete();
         input3.delete();
         out1.delete();
         out2.delete();
         out3.delete();
         authoredModel.delete();
       });

    it('compiles named multi-signature authored model', async () => {
      await resetLiteRt(true, {threads: false});
      const authoredModel = new AuthoredModel(
          (x: Tensor) => x.add(x),
          {accelerator: 'wasm'},
      );

      const specLow = {shape: [2], dataType: 'float32' as const};
      const specHigh = {shape: [4], dataType: 'float32' as const};
      await authoredModel.compile({
        low: [specLow],
        high: [specHigh],
      });

      expect(authoredModel.hasCompiledSignature(specLow)).toBeTrue();
      expect(authoredModel.hasCompiledSignature(specHigh)).toBeTrue();

      const signatures = authoredModel.compiledModel!.signatures;
      expect('low' in signatures).toBeTrue();
      expect('high' in signatures).toBeTrue();

      const inputLow = new Tensor(new Float32Array([3.0, 7.0]), [2]);
      const outLow = await authoredModel.run(inputLow);
      expect(Array.from(await outLow.data())).toEqual([6.0, 14.0]);

      const inputHigh = new Tensor(new Float32Array([1.0, 2.0, 3.0, 4.0]), [4]);
      const outHigh = await authoredModel.run(inputHigh);
      expect(Array.from(await outHigh.data())).toEqual([2.0, 4.0, 6.0, 8.0]);

      inputLow.delete();
      inputHigh.delete();
      outLow.delete();
      outHigh.delete();
      authoredModel.delete();
    });

    it('lazily and silently compiles unseen shapes on run() with console log',
       async () => {
         await resetLiteRt(true, {threads: false});
         const authoredModel = new AuthoredModel(
             (x: Tensor) => x.add(x),
             {accelerator: 'wasm'},
         );

         const consoleSpy = spyOn(console, 'log').and.callThrough();

         const inputA = new Tensor(new Float32Array([1.0, 2.0]), [2]);
         const outA = await authoredModel.run(inputA);
         expect(Array.from(await outA.data())).toEqual([2.0, 4.0]);
         expect(consoleSpy)
             .toHaveBeenCalledWith(
                 jasmine.stringMatching(
                     /JIT compiling model for input shape\/type 'float32\[2\]' under the hood/),
             );

         consoleSpy.calls.reset();

         // Running same shape executes without triggering new JIT compile log
         const inputA2 = new Tensor(new Float32Array([3.0, 4.0]), [2]);
         const outA2 = await authoredModel.run(inputA2);
         expect(Array.from(await outA2.data())).toEqual([6.0, 8.0]);
         expect(consoleSpy).not.toHaveBeenCalled();

         // Running unseen shape silently compiles and logs to console
         const inputB = new Tensor(new Float32Array([1.0, 2.0, 3.0]), [3]);
         const outB = await authoredModel.run(inputB);
         expect(Array.from(await outB.data())).toEqual([2.0, 4.0, 6.0]);
         expect(consoleSpy)
             .toHaveBeenCalledWith(
                 jasmine.stringMatching(
                     /JIT compiling model for input shape\/type 'float32\[3\]' under the hood/),
             );

         // Calling compile after lazy run also succeeds
         const spec4 = {shape: [4], dataType: 'float32' as const};
         await authoredModel.compile({shape: [4]});
         expect(authoredModel.hasCompiledSignature(spec4)).toBeTrue();

         inputA.delete();
         inputA2.delete();
         inputB.delete();
         outA.delete();
         outA2.delete();
         outB.delete();
         authoredModel.delete();
       });

    it('compiles and executes authored tensor graphs returning multiple tensors / records',
       async () => {
         await resetLiteRt(true, {threads: false});
         const dataA = new Float32Array([10.0, 20.0]);
         const dataB = new Float32Array([2.0, 5.0]);
         const tensorA = new Tensor(dataA);
         const tensorB = new Tensor(dataB);

         function multiOutputGraph(a: Tensor, b: Tensor) {
           return {
             sum: a.add(b),
             diff: a.sub(b),
           };
         }

         const authoredModel = author(multiOutputGraph, {accelerator: 'wasm'});
         const {sum, diff} = await authoredModel.run(tensorA, tensorB);

         expect(Array.from(await sum.data())).toEqual([12, 25]);
         expect(Array.from(await diff.data())).toEqual([8, 15]);

         tensorA.delete();
         tensorB.delete();
         sum.delete();
         diff.delete();
         authoredModel.delete();
       });

    it('compiles and executes authored tensor graphs with dictionary inputs and permuted key ordering',
       async () => {
         await resetLiteRt(true, {threads: false});
         const dataX = new Float32Array([10.0, 20.0]);
         const dataY = new Float32Array([2.0, 5.0]);
         const tensorX = new Tensor(dataX);
         const tensorY = new Tensor(dataY);

         function dictGraph(inputs: Record<string, Tensor>):
             Record<string, Tensor> {
           return {
             diff: inputs['x'].sub(inputs['y']),
           };
         }

         const authoredModel = author(dictGraph, {accelerator: 'wasm'});

         // Run 1: with keys ordered {x, y}
         const out1 = await authoredModel.run({x: tensorX, y: tensorY});
         expect(Array.from(await out1['diff'].data())).toEqual([8, 15]);
         out1['diff'].delete();

         // Run 2: with keys permuted {y, x} -> must not mix up inputs
         const out2 = await authoredModel.run({y: tensorY, x: tensorX});
         expect(Array.from(await out2['diff'].data())).toEqual([8, 15]);
         out2['diff'].delete();

         tensorX.delete();
         tensorY.delete();
         authoredModel.delete();
       });

    it('compiles and executes authored tensor graphs with single tensor input',
       async () => {
         await resetLiteRt(true, {threads: false});
         const data = new Float32Array([-2.0, 0.0, 3.5]);
         const tensor = new Tensor(data);

         function reluGraph(x: Tensor): Tensor {
           return x.relu();
         }

         const authoredModel = author(reluGraph, {accelerator: 'wasm'});
         const result = await authoredModel.run(tensor);

         expect(Array.from(await result.data())).toEqual([0, 0, 3.5]);

         tensor.delete();
         result.delete();
         authoredModel.delete();
       });

    it('compiles and executes authored tensor graphs with array input',
       async () => {
         await resetLiteRt(true, {threads: false});
         const dataA = new Float32Array([1.0, 2.0]);
         const dataB = new Float32Array([3.0, 4.0]);
         const tensorA = new Tensor(dataA);
         const tensorB = new Tensor(dataB);

         function arrayGraph(inputs: Tensor[]): Tensor[] {
           return [inputs[0].add(inputs[1]), inputs[0].mul(inputs[1])];
         }

         const authoredModel = author(arrayGraph, {accelerator: 'wasm'});
         const [sum, prod] = await authoredModel.run([tensorA, tensorB]);

         expect(Array.from(await sum.data())).toEqual([4, 6]);
         expect(Array.from(await prod.data())).toEqual([3, 8]);

         tensorA.delete();
         tensorB.delete();
         sum.delete();
         prod.delete();
         authoredModel.delete();
       });

    it('handles delete on AuthoredModel and prevents subsequent execution',
       async () => {
         await resetLiteRt(true, {threads: false});
         const data = new Float32Array([1.0, 2.0]);
         const tensor = new Tensor(data);

         const authoredModel = new AuthoredModel((x: Tensor) => x.add(x), {
           accelerator: 'wasm',
         });
         expect(authoredModel.deleted).toBeFalse();

         const result = await authoredModel.run(tensor);
         expect(Array.from(await result.data())).toEqual([2, 4]);
         result.delete();

         authoredModel.delete();
         expect(authoredModel.deleted).toBeTrue();

         await expectAsync(authoredModel.run(tensor))
             .toBeRejectedWithError(
                 'AuthoredModel is deleted and cannot be used.');

         tensor.delete();
       });

    it('compiles and caches multiple signatures for different input shapes',
       async () => {
         await resetLiteRt(true, {threads: false});
         const authoredModel =
             new AuthoredModel((x: Tensor) => x.add(x), {accelerator: 'wasm'});

         const spec2 = {shape: [2], dataType: 'float32' as const};
         const spec4 = {shape: [4], dataType: 'float32' as const};
         await authoredModel.compile([[spec2], [spec4]]);

         const tensorShape2 =
             Tensor.fromTypedArray(new Float32Array([1.0, 2.0]), [2]);
         const outShape2 = await authoredModel.run(tensorShape2);
         expect(Array.from(await outShape2.data())).toEqual([2, 4]);

         const tensorShape4 =
             Tensor.fromTypedArray(new Float32Array([1.0, 2.0, 3.0, 4.0]), [4]);
         const outShape4 = await authoredModel.run(tensorShape4);
         expect(Array.from(await outShape4.data())).toEqual([2, 4, 6, 8]);

         // Verify running with shape [2] again correctly uses the cached
         // signature
         const outShape2Cached = await authoredModel.run(tensorShape2);
         expect(Array.from(await outShape2Cached.data())).toEqual([2, 4]);

         tensorShape2.delete();
         tensorShape4.delete();
         outShape2.delete();
         outShape4.delete();
         outShape2Cached.delete();
         authoredModel.delete();
       });

    it('handles concurrent run invocations with matching shapes without redundant compilation',
       async () => {
         await resetLiteRt(true, {threads: false});
         const authoredModel =
             new AuthoredModel((x: Tensor) => x.add(x), {accelerator: 'wasm'});

         const tensor1 = new Tensor(new Float32Array([2.0, 3.0]));
         const tensor2 = new Tensor(new Float32Array([10.0, 20.0]));

         const [res1, res2] = await Promise.all([
           authoredModel.run(tensor1),
           authoredModel.run(tensor2),
         ]);

         expect(Array.from(await res1.data())).toEqual([4, 6]);
         expect(Array.from(await res2.data())).toEqual([20, 40]);

         tensor1.delete();
         tensor2.delete();
         res1.delete();
         res2.delete();
         authoredModel.delete();
       });

    it('compiles and executes authored batchMatMul graph', async () => {
      await resetLiteRt(true, {threads: false});
      const dataA = new Float32Array([1, 2, 3, 4, 5, 6]);
      const dataB = new Float32Array([7, 8, 9, 1, 2, 3]);
      const tensorA = Tensor.fromTypedArray(dataA, [2, 3]);
      const tensorB = Tensor.fromTypedArray(dataB, [3, 2]);

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        const model = author(
            (a: Tensor, b: Tensor) => batchMatMul(a, b).add(a.batchMatMul(b)),
            {accelerator});
        const out = await model.run(tensorA, tensorB);

        expect(Array.from(await out.data())).toEqual([62, 38, 170, 110]);

        out.delete();
        model.delete();
      }

      tensorA.delete();
      tensorB.delete();
    });

    it('compiles and executes authored fullyConnected graph with and without bias',
       async () => {
         await resetLiteRt(true, {threads: false});
         const inputData = new Float32Array([1, 2, 3]);
         const weightData = new Float32Array([1, 2, 3, 4, 5, 6]);
         const biasData = new Float32Array([10, 20]);

         const inputTensor = Tensor.fromTypedArray(inputData, [1, 3]);
         const weightTensor = Tensor.fromTypedArray(weightData, [2, 3]);
         const biasTensor = Tensor.fromTypedArray(biasData, [2]);

         for (const accelerator of ['wasm', 'webgpu'] as const) {
           // Without bias: 1*1+2*2+3*3=14, 1*4+2*5+3*6=32
           const modelNoBias = author(
               (x: Tensor, w: Tensor) => fullyConnected(x, w),
               {accelerator});
           const outNoBias = await modelNoBias.run(inputTensor, weightTensor);
           expect(Array.from(await outNoBias.data())).toEqual([14, 32]);

           // With bias: [14+10, 32+20] = [24, 52]
           const modelWithBias = author(
               (x: Tensor, w: Tensor, b: Tensor) => x.fullyConnected(w, b),
               {accelerator});
           const outWithBias =
               await modelWithBias.run(inputTensor, weightTensor, biasTensor);
           expect(Array.from(await outWithBias.data())).toEqual([24, 52]);

           outNoBias.delete();
           outWithBias.delete();
           modelNoBias.delete();
           modelWithBias.delete();
         }

         inputTensor.delete();
         weightTensor.delete();
         biasTensor.delete();
       });

    describe('authored activation graphs', () => {
      let tensorLogits: Tensor;
      let tensorZero: Tensor;
      let tensorGeluInput: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        tensorLogits =
            Tensor.fromTypedArray(new Float32Array([0.0, 0.0]), [1, 2]);
        tensorZero = new Tensor(new Float32Array([0.0]));
        tensorGeluInput =
            Tensor.fromTypedArray(new Float32Array([0.0, 1.0]), [2]);
      });

      afterAll(() => {
        tensorLogits.delete();
        tensorZero.delete();
        tensorGeluInput.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes softmax on ${accelerator}`, async () => {
          const softmaxModel = author(
              (x: Tensor) => softmax(x).add(x.softmax()), {accelerator});
          const softmaxOut = await softmaxModel.run(tensorLogits);
          const softmaxData = Array.from(await softmaxOut.data());
          expect(softmaxData[0]).toBeCloseTo(1.0, 3);
          expect(softmaxData[1]).toBeCloseTo(1.0, 3);
          softmaxOut.delete();
          softmaxModel.delete();
        });

        it(`compiles and executes logistic on ${accelerator}`, async () => {
          const logisticModel = author(
              (x: Tensor) => logistic(x).add(x.logistic()), {accelerator});
          const logisticOut = await logisticModel.run(tensorZero);
          const logisticData = Array.from(await logisticOut.data());
          expect(logisticData[0]).toBeCloseTo(1.0, 3);
          logisticOut.delete();
          logisticModel.delete();
        });

        it(`compiles and executes tanh on ${accelerator}`, async () => {
          const tanhModel = author(
              (x: Tensor) => tanh(x).add(x.tanh()), {accelerator});
          const tanhOut = await tanhModel.run(tensorGeluInput);
          const tanhData = Array.from(await tanhOut.data());
          expect(tanhData[0]).toBeCloseTo(0.0, 3);
          expect(tanhData[1]).toBeCloseTo(2 * Math.tanh(1.0), 3);
          tanhOut.delete();
          tanhModel.delete();
        });

        it(`compiles and executes gelu on ${accelerator}`, async () => {
          const geluModel = author(
              (x: Tensor) => gelu(x).add(x.gelu()), {accelerator});
          const geluOut = await geluModel.run(tensorGeluInput);
          const geluData = Array.from(await geluOut.data());
          expect(geluData[0]).toBeCloseTo(0.0, 3);
          expect(geluData[1]).toBeCloseTo(2 * 0.8413, 2);
          geluOut.delete();
          geluModel.delete();
        });
      }
    });

    describe('authored conv2d and depthwiseConv2d graphs', () => {
      let inputTensor: Tensor;
      let filterTensor: Tensor;
      let biasTensor: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        const inputData = new Float32Array([1, 2, 3, 4]);
        const filterData = new Float32Array([1, 1, 1, 1]);
        const biasData = new Float32Array([5]);
        inputTensor = Tensor.fromTypedArray(inputData, [1, 2, 2, 1]);
        filterTensor = Tensor.fromTypedArray(filterData, [1, 2, 2, 1]);
        biasTensor = Tensor.fromTypedArray(biasData, [1]);
      });

      afterAll(() => {
        inputTensor.delete();
        filterTensor.delete();
        biasTensor.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes conv2d on ${accelerator}`, async () => {
          const convModel = author(
              (x: Tensor, f: Tensor, b: Tensor) =>
                  x.conv2d(f, {padding: 'VALID', bias: b}),
              {accelerator});
          const convOut =
              await convModel.run(inputTensor, filterTensor, biasTensor);
          expect(Array.from(await convOut.data())).toEqual([15]);

          const convStandaloneModel = author(
              (x: Tensor, f: Tensor, b: Tensor) =>
                  conv2d(x, f, {padding: 'VALID', bias: b}),
              {accelerator});
          const convStandaloneOut = await convStandaloneModel.run(
              inputTensor, filterTensor, biasTensor);
          expect(Array.from(await convStandaloneOut.data())).toEqual([15]);

          convOut.delete();
          convStandaloneOut.delete();
          convModel.delete();
          convStandaloneModel.delete();
        });

        it(`compiles and executes depthwiseConv2d on ${accelerator}`,
           async () => {
             const dwConvModel = author(
                 (x: Tensor, f: Tensor) =>
                     x.depthwiseConv2d(f, {padding: 'VALID'}),
                 {accelerator});
             const dwConvOut =
                 await dwConvModel.run(inputTensor, filterTensor);
             expect(Array.from(await dwConvOut.data())).toEqual([10]);

             const dwConvStandaloneModel = author(
                 (x: Tensor, f: Tensor) =>
                     depthwiseConv2d(x, f, {padding: 'VALID'}),
                 {accelerator});
             const dwConvStandaloneOut =
                 await dwConvStandaloneModel.run(inputTensor, filterTensor);
             expect(Array.from(await dwConvStandaloneOut.data())).toEqual([10]);

             dwConvOut.delete();
             dwConvStandaloneOut.delete();
             dwConvModel.delete();
             dwConvStandaloneModel.delete();
           });
      }
    });

    describe('authored shaping and slicing graphs', () => {
      let tensorA: Tensor;
      let tensorC1: Tensor;
      let tensorC2: Tensor;
      let padTensor: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        tensorA = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]);
        tensorC1 = Tensor.fromTypedArray(new Float32Array([1, 2]), [1, 2]);
        tensorC2 = Tensor.fromTypedArray(new Float32Array([3, 4]), [1, 2]);
        padTensor = Tensor.fromTypedArray(
            new Int32Array([0, 0, 1, 1]), [2, 2]);
      });

      afterAll(() => {
        tensorA.delete();
        tensorC1.delete();
        tensorC2.delete();
        padTensor.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes reshape on ${accelerator}`, async () => {
          const reshapeModel =
              author((x: Tensor) => reshape(x, [3, 2]), {accelerator});
          const reshapeOut = await reshapeModel.run(tensorA);
          expect(reshapeOut.shape).toEqual([3, 2]);
          expect(Array.from(await reshapeOut.data()))
              .toEqual([1, 2, 3, 4, 5, 6]);
          reshapeOut.delete();
          reshapeModel.delete();

          const reshapeMethodModel =
              author((x: Tensor) => x.reshape([3, 2]), {accelerator});
          const reshapeMethodOut = await reshapeMethodModel.run(tensorA);
          expect(reshapeMethodOut.shape).toEqual([3, 2]);
          expect(Array.from(await reshapeMethodOut.data()))
              .toEqual([1, 2, 3, 4, 5, 6]);
          reshapeMethodOut.delete();
          reshapeMethodModel.delete();
        });

        it(`compiles and executes transpose on ${accelerator}`, async () => {
          const transposeModel =
              author((x: Tensor) => transpose(x, [1, 0]), {accelerator});
          const transposeOut = await transposeModel.run(tensorA);
          expect(transposeOut.shape).toEqual([3, 2]);
          expect(Array.from(await transposeOut.data()))
              .toEqual([1, 4, 2, 5, 3, 6]);
          transposeOut.delete();
          transposeModel.delete();

          const transposeMethodModel =
              author((x: Tensor) => x.transpose([1, 0]), {accelerator});
          const transposeMethodOut =
              await transposeMethodModel.run(tensorA);
          expect(transposeMethodOut.shape).toEqual([3, 2]);
          expect(Array.from(await transposeMethodOut.data()))
              .toEqual([1, 4, 2, 5, 3, 6]);
          transposeMethodOut.delete();
          transposeMethodModel.delete();
        });

        it(`compiles and executes concat on ${accelerator}`, async () => {
          const concatModel = author(
              (x: Tensor, y: Tensor) => concat([x, y], 0), {accelerator});
          const concatOut = await concatModel.run(tensorC1, tensorC2);
          expect(concatOut.shape).toEqual([2, 2]);
          expect(Array.from(await concatOut.data())).toEqual([1, 2, 3, 4]);
          concatOut.delete();
          concatModel.delete();

          const concatNegAxisModel = author(
              (x: Tensor, y: Tensor) => x.concat(y, -1), {accelerator});
          const concatNegAxisOut =
              await concatNegAxisModel.run(tensorC1, tensorC2);
          expect(concatNegAxisOut.shape).toEqual([1, 4]);
          expect(Array.from(await concatNegAxisOut.data()))
              .toEqual([1, 2, 3, 4]);
          concatNegAxisOut.delete();
          concatNegAxisModel.delete();
        });

        it(`compiles and executes slice on ${accelerator}`, async () => {
          const sliceModel = author(
              (x: Tensor) => slice(x, [1, 1], [1, 2]), {accelerator});
          const sliceOut = await sliceModel.run(tensorA);
          expect(sliceOut.shape).toEqual([1, 2]);
          expect(Array.from(await sliceOut.data())).toEqual([5, 6]);
          sliceOut.delete();
          sliceModel.delete();

          const sliceMethodModel = author(
              (x: Tensor) => x.slice([1, 1], [1, 2]), {accelerator});
          const sliceMethodOut = await sliceMethodModel.run(tensorA);
          expect(sliceMethodOut.shape).toEqual([1, 2]);
          expect(Array.from(await sliceMethodOut.data())).toEqual([5, 6]);
          sliceMethodOut.delete();
          sliceMethodModel.delete();
        });

        it(`compiles and executes pad on ${accelerator}`, async () => {
          const padModel = author(
              (x: Tensor) => pad(x, padTensor), {accelerator});
          const padOut = await padModel.run(tensorC1);
          expect(padOut.shape).toEqual([1, 4]);
          expect(Array.from(await padOut.data())).toEqual([0, 1, 2, 0]);
          padOut.delete();
          padModel.delete();

          const padArrayModel = author(
              (x: Tensor) => x.pad([[0, 0], [1, 1]]), {accelerator});
          const padArrayOut = await padArrayModel.run(tensorC1);
          expect(padArrayOut.shape).toEqual([1, 4]);
          expect(Array.from(await padArrayOut.data())).toEqual([0, 1, 2, 0]);
          padArrayOut.delete();
          padArrayModel.delete();
        });
      }

      it('throws error for invalid pad tensor dtype', () => {
        const invalidFloatPad = Tensor.fromTypedArray(
            new Float32Array([0, 0, 1, 1]), [2, 2]);
        expect(() => tensorC1.pad(invalidFloatPad))
            .toThrowError(/dtype 'int32'/);
        invalidFloatPad.delete();
      });
    });

    describe('authored reduction graphs', () => {
      let tensorA: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        tensorA = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]);
      });

      afterAll(() => {
        tensorA.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes sum on ${accelerator}`, async () => {
          const sumModel = author(
              (x: Tensor) => x.sum(1), {accelerator});
          const sumOut = await sumModel.run(tensorA);
          expect(Array.from(await sumOut.data())).toEqual([6, 15]);

          const sumStandaloneModel = author(
              (x: Tensor) => sum(x, 1), {accelerator});
          const sumStandaloneOut = await sumStandaloneModel.run(tensorA);
          expect(Array.from(await sumStandaloneOut.data())).toEqual([6, 15]);

          sumOut.delete();
          sumStandaloneOut.delete();
          sumModel.delete();
          sumStandaloneModel.delete();
        });

        it(`compiles and executes mean on ${accelerator}`, async () => {
          const meanModel = author(
              (x: Tensor) => x.mean(0), {accelerator});
          const meanOut = await meanModel.run(tensorA);
          expect(Array.from(await meanOut.data())).toEqual([2.5, 3.5, 4.5]);

          const meanStandaloneModel = author(
              (x: Tensor) => mean(x, 0), {accelerator});
          const meanStandaloneOut = await meanStandaloneModel.run(tensorA);
          expect(Array.from(await meanStandaloneOut.data()))
              .toEqual([2.5, 3.5, 4.5]);

          meanOut.delete();
          meanStandaloneOut.delete();
          meanModel.delete();
          meanStandaloneModel.delete();
        });
      }
    });

    describe('authored elementary math graphs', () => {
      let input: Tensor;
      let posInput: Tensor;
      let expInput: Tensor;
      let logInput: Tensor;
      let trigInput: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        input = Tensor.fromTypedArray(
            new Float32Array([-1.5, 0.0, 1.5, 4.0]), [4]);
        posInput = Tensor.fromTypedArray(
            new Float32Array([1.0, 4.0, 9.0, 16.0]), [4]);
        expInput =
            Tensor.fromTypedArray(new Float32Array([0.0, 1.0, 2.0]), [3]);
        logInput = Tensor.fromTypedArray(
            new Float32Array([1.0, Math.E, Math.exp(2)]), [3]);
        trigInput = Tensor.fromTypedArray(
            new Float32Array([0.0, Math.PI / 2, Math.PI]), [3]);
      });

      afterAll(() => {
        expInput.delete();
        logInput.delete();
        input.delete();
        posInput.delete();
        trigInput.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes abs on ${accelerator}`, async () => {
          const absModel = author((x: Tensor) => abs(x), {accelerator});
          const absOut = await absModel.run(input);
          expect(Array.from(await absOut.data())).toEqual([1.5, 0.0, 1.5, 4.0]);
          absOut.delete();
          absModel.delete();
        });

        it(`compiles and executes neg on ${accelerator}`, async () => {
          const negModel = author((x: Tensor) => neg(x), {accelerator});
          const negOut = await negModel.run(input);
          expect(Array.from(await negOut.data()))
              .toEqual([1.5, -0, -1.5, -4.0]);
          negOut.delete();
          negModel.delete();
        });

        it(`compiles and executes ceil on ${accelerator}`, async () => {
          const ceilModel = author((x: Tensor) => ceil(x), {accelerator});
          const ceilOut = await ceilModel.run(input);
          expect(Array.from(await ceilOut.data())).toEqual([-1, 0, 2, 4]);
          ceilOut.delete();
          ceilModel.delete();
        });

        it(`compiles and executes floor on ${accelerator}`, async () => {
          const floorModel =
              author((x: Tensor) => floor(x), {accelerator});
          const floorOut = await floorModel.run(input);
          expect(Array.from(await floorOut.data())).toEqual([-2, 0, 1, 4]);
          floorOut.delete();
          floorModel.delete();
        });

        it(`compiles and executes round on ${accelerator}`, async () => {
          const roundModel =
              author((x: Tensor) => round(x), {accelerator});
          const roundOut = await roundModel.run(input);
          expect(Array.from(await roundOut.data())).toEqual([-2, 0, 2, 4]);
          roundOut.delete();
          roundModel.delete();
        });

        it(`compiles and executes sqrt on ${accelerator}`, async () => {
          const sqrtModel = author((x: Tensor) => sqrt(x), {accelerator});
          const sqrtOut = await sqrtModel.run(posInput);
          expect(Array.from(await sqrtOut.data()))
              .toEqual([1.0, 2.0, 3.0, 4.0]);
          sqrtOut.delete();
          sqrtModel.delete();
        });

        it(`compiles and executes rsqrt on ${accelerator}`, async () => {
          const rsqrtModel =
              author((x: Tensor) => rsqrt(x), {accelerator});
          const rsqrtOut = await rsqrtModel.run(posInput);
          const rsqrtData = Array.from(await rsqrtOut.data() as Float32Array);
          expect(rsqrtData[0]).toBeCloseTo(1.0, 4);
          expect(rsqrtData[1]).toBeCloseTo(0.5, 4);
          expect(rsqrtData[2]).toBeCloseTo(1 / 3, 4);
          expect(rsqrtData[3]).toBeCloseTo(0.25, 4);
          rsqrtOut.delete();
          rsqrtModel.delete();
        });

        it(`compiles and executes exp on ${accelerator}`, async () => {
          const expModel = author((x: Tensor) => exp(x), {accelerator});
          const expOut = await expModel.run(expInput);
          const expData = Array.from(await expOut.data() as Float32Array);
          expect(expData[0]).toBeCloseTo(1.0, 4);
          expect(expData[1]).toBeCloseTo(Math.E, 4);
          expect(expData[2]).toBeCloseTo(Math.exp(2), 4);
          expOut.delete();
          expModel.delete();
        });

        it(`compiles and executes log on ${accelerator}`, async () => {
          const logModel = author((x: Tensor) => log(x), {accelerator});
          const logOut = await logModel.run(logInput);
          const logData = Array.from(await logOut.data() as Float32Array);
          expect(logData[0]).toBeCloseTo(0.0, 4);
          expect(logData[1]).toBeCloseTo(1.0, 4);
          expect(logData[2]).toBeCloseTo(2.0, 4);
          logOut.delete();
          logModel.delete();
        });

        it(`compiles and executes sin on ${accelerator}`, async () => {
          const sinModel = author((x: Tensor) => sin(x), {accelerator});
          const sinOut = await sinModel.run(trigInput);
          const sinData = Array.from(await sinOut.data() as Float32Array);
          expect(sinData[0]).toBeCloseTo(0.0, 4);
          expect(sinData[1]).toBeCloseTo(1.0, 4);
          expect(sinData[2]).toBeCloseTo(0.0, 4);
          sinOut.delete();
          sinModel.delete();
        });

        it(`compiles and executes cos on ${accelerator}`, async () => {
          const cosModel = author((x: Tensor) => cos(x), {accelerator});
          const cosOut = await cosModel.run(trigInput);
          const cosData = Array.from(await cosOut.data() as Float32Array);
          expect(cosData[0]).toBeCloseTo(1.0, 4);
          expect(cosData[1]).toBeCloseTo(0.0, 4);
          expect(cosData[2]).toBeCloseTo(-1.0, 4);
          cosOut.delete();
          cosModel.delete();
        });
      }
    });

    describe('authored binary math graphs', () => {
      let a: Tensor;
      let b: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        a = Tensor.fromTypedArray(
            new Float32Array([2.0, 3.0, 7.0, -7.0]), [4]);
        b = Tensor.fromTypedArray(
            new Float32Array([3.0, 2.0, 3.0, 3.0]), [4]);
      });

      afterAll(() => {
        a.delete();
        b.delete();
      });

      it('compiles and executes pow on wasm', async () => {
        const powModel = author(
            (x: Tensor, y: Tensor) => pow(x, y), {accelerator: 'wasm'});
        const powOut = await powModel.run(a, b);
        expect(Array.from(await powOut.data())).toEqual([8, 9, 343, -343]);
        powOut.delete();
        powModel.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes minimum on ${accelerator}`, async () => {
          const minModel = author(
              (x: Tensor, y: Tensor) => minimum(x, y), {accelerator});
          const minOut = await minModel.run(a, b);
          expect(Array.from(await minOut.data())).toEqual([2, 2, 3, -7]);
          minOut.delete();
          minModel.delete();
        });

        it(`compiles and executes maximum on ${accelerator}`, async () => {
          const maxModel = author(
              (x: Tensor, y: Tensor) => maximum(x, y), {accelerator});
          const maxOut = await maxModel.run(a, b);
          expect(Array.from(await maxOut.data())).toEqual([3, 3, 7, 3]);
          maxOut.delete();
          maxModel.delete();
        });

        it(`compiles and executes floorDiv on ${accelerator}`, async () => {
          const floorDivModel = author(
              (x: Tensor, y: Tensor) => floorDiv(x, y), {accelerator});
          const floorDivOut = await floorDivModel.run(a, b);
          expect(Array.from(await floorDivOut.data())).toEqual([0, 1, 2, -3]);
          floorDivOut.delete();
          floorDivModel.delete();
        });

        it(`compiles and executes floorMod on ${accelerator}`, async () => {
          const floorModModel = author(
              (x: Tensor, y: Tensor) => floorMod(x, y), {accelerator});
          const floorModOut = await floorModModel.run(a, b);
          expect(Array.from(await floorModOut.data())).toEqual([2, 1, 1, 2]);
          floorModOut.delete();
          floorModModel.delete();
        });
      }
    });

    describe('authored comparison and logic graphs', () => {
      let a: Tensor;
      let b: Tensor;
      let trueVal: Tensor;
      let falseVal: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        a = Tensor.fromTypedArray(
            new Float32Array([1.0, 2.0, 5.0, 4.0]), [4]);
        b = Tensor.fromTypedArray(
            new Float32Array([1.0, 3.0, 2.0, 4.0]), [4]);
        trueVal =
            Tensor.fromTypedArray(new Float32Array([10, 20, 30, 40]), [4]);
        falseVal =
            Tensor.fromTypedArray(new Float32Array([-1, -2, -3, -4]), [4]);
      });

      afterAll(() => {
        trueVal.delete();
        falseVal.delete();
        a.delete();
        b.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes equal on ${accelerator}`, async () => {
          const eqModel = author(
              (x: Tensor, y: Tensor) => equal(x, y), {accelerator});
          const eqOut = await eqModel.run(a, b);
          expect(Array.from(await eqOut.data()).map(Number))
              .toEqual([1, 0, 0, 1]);
          eqOut.delete();
          eqModel.delete();
        });

        it(`compiles and executes notEqual on ${accelerator}`, async () => {
          const neqModel = author(
              (x: Tensor, y: Tensor) => notEqual(x, y), {accelerator});
          const neqOut = await neqModel.run(a, b);
          expect(Array.from(await neqOut.data()).map(Number))
              .toEqual([0, 1, 1, 0]);
          neqOut.delete();
          neqModel.delete();
        });

        it(`compiles and executes less on ${accelerator}`, async () => {
          const ltModel = author(
              (x: Tensor, y: Tensor) => less(x, y), {accelerator});
          const ltOut = await ltModel.run(a, b);
          expect(Array.from(await ltOut.data()).map(Number))
              .toEqual([0, 1, 0, 0]);
          ltOut.delete();
          ltModel.delete();
        });

        it(`compiles and executes greater on ${accelerator}`, async () => {
          const gtModel = author(
              (x: Tensor, y: Tensor) => greater(x, y), {accelerator});
          const gtOut = await gtModel.run(a, b);
          expect(Array.from(await gtOut.data()).map(Number))
              .toEqual([0, 0, 1, 0]);
          gtOut.delete();
          gtModel.delete();
        });

        it(`compiles and executes lessEqual on ${accelerator}`, async () => {
          const leModel = author(
              (x: Tensor, y: Tensor) => lessEqual(x, y), {accelerator});
          const leOut = await leModel.run(a, b);
          expect(Array.from(await leOut.data()).map(Number))
              .toEqual([1, 1, 0, 1]);
          leOut.delete();
          leModel.delete();
        });

        it(`compiles and executes greaterEqual on ${accelerator}`, async () => {
          const geModel = author(
              (x: Tensor, y: Tensor) => greaterEqual(x, y), {accelerator});
          const geOut = await geModel.run(a, b);
          expect(Array.from(await geOut.data()).map(Number))
              .toEqual([1, 0, 1, 1]);
          geOut.delete();
          geModel.delete();
        });

        it(`compiles and executes logicalAnd on ${accelerator}`, async () => {
          const andModel = author(
              (x: Tensor, y: Tensor) => logicalAnd(equal(x, y), greater(x, y)),
              {accelerator});
          const andOut = await andModel.run(a, b);
          expect(Array.from(await andOut.data()).map(Number))
              .toEqual([0, 0, 0, 0]);
          andOut.delete();
          andModel.delete();
        });

        it(`compiles and executes logicalOr on ${accelerator}`, async () => {
          const orModel = author(
              (x: Tensor, y: Tensor) => logicalOr(equal(x, y), greater(x, y)),
              {accelerator});
          const orOut = await orModel.run(a, b);
          expect(Array.from(await orOut.data()).map(Number))
              .toEqual([1, 0, 1, 1]);
          orOut.delete();
          orModel.delete();
        });

        it(`compiles and executes logicalNot on ${accelerator}`, async () => {
          const notModel = author(
              (x: Tensor, y: Tensor) => logicalNot(equal(x, y)),
              {accelerator});
          const notOut = await notModel.run(a, b);
          expect(Array.from(await notOut.data()).map(Number))
              .toEqual([0, 1, 1, 0]);
          notOut.delete();
          notModel.delete();
        });

        it(`compiles and executes select on ${accelerator}`, async () => {
          const selModel = author(
              (x: Tensor, y: Tensor, t: Tensor, f: Tensor) =>
                  select(equal(x, y), t, f),
              {accelerator});
          const selOut = await selModel.run(a, b, trueVal, falseVal);
          expect(Array.from(await selOut.data())).toEqual([10, -2, -3, 40]);
          selOut.delete();
          selModel.delete();
        });
      }
    });

    describe('authored extended activation graphs', () => {
      let input: Tensor;
      let lsInput: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        input = Tensor.fromTypedArray(
            new Float32Array([-3.0, -1.0, 0.0, 2.0, 8.0]), [5]);
        lsInput =
            Tensor.fromTypedArray(new Float32Array([1.0, 2.0, 3.0]), [1, 3]);
      });

      afterAll(() => {
        lsInput.delete();
        input.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes relu6 on ${accelerator}`, async () => {
          const relu6Model =
              author((x: Tensor) => relu6(x), {accelerator});
          const relu6Out = await relu6Model.run(input);
          expect(Array.from(await relu6Out.data())).toEqual([0, 0, 0, 2, 6]);
          relu6Out.delete();
          relu6Model.delete();
        });

        it(`compiles and executes leakyRelu on ${accelerator}`, async () => {
          const leakyDefaultModel = author(
              (x: Tensor) => leakyRelu(x), {accelerator});
          const leakyDefaultOut = await leakyDefaultModel.run(input);
          const leakyDefaultData =
              Array.from(await leakyDefaultOut.data() as Float32Array);
          expect(leakyDefaultData[0]).toBeCloseTo(-0.6, 4);
          expect(leakyDefaultData[1]).toBeCloseTo(-0.2, 4);
          expect(leakyDefaultData[2]).toBeCloseTo(0.0, 4);
          expect(leakyDefaultData[3]).toBeCloseTo(2.0, 4);
          expect(leakyDefaultData[4]).toBeCloseTo(8.0, 4);
          leakyDefaultOut.delete();
          leakyDefaultModel.delete();

          const leakyModel = author(
              (x: Tensor) => x.leakyRelu(0.1), {accelerator});
          const leakyOut = await leakyModel.run(input);
          const leakyData = Array.from(await leakyOut.data() as Float32Array);
          expect(leakyData[0]).toBeCloseTo(-0.3, 4);
          expect(leakyData[1]).toBeCloseTo(-0.1, 4);
          expect(leakyData[2]).toBeCloseTo(0.0, 4);
          expect(leakyData[3]).toBeCloseTo(2.0, 4);
          expect(leakyData[4]).toBeCloseTo(8.0, 4);
          leakyOut.delete();
          leakyModel.delete();
        });

        it(`compiles and executes elu on ${accelerator}`, async () => {
          const eluModel = author((x: Tensor) => elu(x), {accelerator});
          const eluOut = await eluModel.run(input);
          const eluData = Array.from(await eluOut.data() as Float32Array);
          expect(eluData[0]).toBeCloseTo(Math.exp(-3) - 1, 4);
          expect(eluData[1]).toBeCloseTo(Math.exp(-1) - 1, 4);
          expect(eluData[2]).toBeCloseTo(0.0, 4);
          expect(eluData[3]).toBeCloseTo(2.0, 4);
          expect(eluData[4]).toBeCloseTo(8.0, 4);
          eluOut.delete();
          eluModel.delete();
        });

        it(`compiles and executes hardSwish on ${accelerator}`, async () => {
          const hsModel =
              author((x: Tensor) => hardSwish(x), {accelerator});
          const hsOut = await hsModel.run(input);
          const hsData = Array.from(await hsOut.data() as Float32Array);
          expect(hsData[0]).toBeCloseTo(0.0, 4);
          expect(hsData[1]).toBeCloseTo(-1 / 3, 4);
          expect(hsData[2]).toBeCloseTo(0.0, 4);
          expect(hsData[3]).toBeCloseTo(5 / 3, 4);
          expect(hsData[4]).toBeCloseTo(8.0, 4);
          hsOut.delete();
          hsModel.delete();
        });

        it(`compiles and executes logSoftmax on ${accelerator}`, async () => {
          const lsModel =
              author((x: Tensor) => logSoftmax(x), {accelerator});
          const lsOut = await lsModel.run(lsInput);
          const lsData = Array.from(await lsOut.data() as Float32Array);
          const sumExp = Math.exp(1) + Math.exp(2) + Math.exp(3);
          expect(lsData[0]).toBeCloseTo(1.0 - Math.log(sumExp), 4);
          expect(lsData[1]).toBeCloseTo(2.0 - Math.log(sumExp), 4);
          expect(lsData[2]).toBeCloseTo(3.0 - Math.log(sumExp), 4);
          lsOut.delete();
          lsModel.delete();
        });
      }
    });

    describe('authored dimension alignment and partitioning graphs', () => {
      let mat: Tensor;
      let sqInput: Tensor;
      let tileInput: Tensor;
      let t1: Tensor;
      let t2: Tensor;
      let splitInput: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        mat = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]);
        sqInput = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4, 5, 6]), [2, 1, 3]);
        tileInput =
            Tensor.fromTypedArray(new Float32Array([1, 2, 3, 4]), [2, 2]);
        t1 = Tensor.fromTypedArray(new Float32Array([1, 2]), [2]);
        t2 = Tensor.fromTypedArray(new Float32Array([3, 4]), [2]);
        splitInput =
            Tensor.fromTypedArray(new Float32Array([10, 20, 30, 40]), [4]);
      });

      afterAll(() => {
        sqInput.delete();
        tileInput.delete();
        splitInput.delete();
        t1.delete();
        t2.delete();
        mat.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes expandDims on ${accelerator}`, async () => {
          const expModel = author(
              (x: Tensor) => expandDims(x, 1), {accelerator});
          const expOut = await expModel.run(mat);
          expect(expOut.shape).toEqual([2, 1, 3]);
          expect(Array.from(await expOut.data())).toEqual([1, 2, 3, 4, 5, 6]);
          if (accelerator === 'webgpu') {
            expect(expModel.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expOut.delete();
          expModel.delete();
        });

        it(`compiles and executes squeeze on ${accelerator}`, async () => {
          const sqModel = author(
              (x: Tensor) => squeeze(x, [1]), {accelerator});
          const sqOut = await sqModel.run(sqInput);
          expect(sqOut.shape).toEqual([2, 3]);
          expect(Array.from(await sqOut.data())).toEqual([1, 2, 3, 4, 5, 6]);
          if (accelerator === 'webgpu') {
            expect(sqModel.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          sqOut.delete();
          sqModel.delete();

          const sqAllModel = author((x: Tensor) => x.squeeze(), {accelerator});
          const sqAllOut = await sqAllModel.run(sqInput);
          expect(sqAllOut.shape).toEqual([2, 3]);
          expect(Array.from(await sqAllOut.data())).toEqual([1, 2, 3, 4, 5, 6]);
          if (accelerator === 'webgpu') {
            expect(sqAllOut.dtype).toEqual('float32');
            expect(sqAllModel.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          sqAllOut.delete();
          sqAllModel.delete();
        });

        it(`compiles and executes tile on ${accelerator}`, async () => {
          const tileModel = author(
              (x: Tensor) => tile(x, [1, 2]), {accelerator});
          const tileOut = await tileModel.run(tileInput);
          expect(tileOut.shape).toEqual([2, 4]);
          expect(Array.from(await tileOut.data()))
              .toEqual([1, 2, 1, 2, 3, 4, 3, 4]);
          tileOut.delete();
          tileModel.delete();
        });

        it(`compiles and executes pack on ${accelerator}`, async () => {
          const packModel = author(
              (a: Tensor, b: Tensor) => pack([a, b], 0), {accelerator});
          const packOut = await packModel.run(t1, t2);
          expect(packOut.shape).toEqual([2, 2]);
          expect(Array.from(await packOut.data())).toEqual([1, 2, 3, 4]);
          packOut.delete();
          packModel.delete();

          const packNegAxisModel = author(
              (a: Tensor, b: Tensor) => pack([a, b], -1), {accelerator});
          const packNegAxisOut = await packNegAxisModel.run(t1, t2);
          expect(packNegAxisOut.shape).toEqual([2, 2]);
          expect(Array.from(await packNegAxisOut.data()))
              .toEqual([1, 3, 2, 4]);
          packNegAxisOut.delete();
          packNegAxisModel.delete();
        });

        it(`compiles and executes unpack on ${accelerator}`, async () => {
          const unpackModel = author(
              (x: Tensor) => unpack(x, 2, 0), {accelerator});
          const unpackOuts = await unpackModel.run(mat);
          expect(Array.isArray(unpackOuts)).toBeTrue();
          expect(unpackOuts.length).toBe(2);
          expect(unpackOuts[0].shape).toEqual([3]);
          expect(Array.from(await unpackOuts[0].data())).toEqual([1, 2, 3]);
          expect(unpackOuts[1].shape).toEqual([3]);
          expect(Array.from(await unpackOuts[1].data())).toEqual([4, 5, 6]);
          unpackOuts[0].delete();
          unpackOuts[1].delete();
          unpackModel.delete();

          const unpackNegAxisModel = author(
              (x: Tensor) => unpack(x, 3, -1), {accelerator});
          const unpackNegAxisOuts = await unpackNegAxisModel.run(mat);
          expect(unpackNegAxisOuts.length).toBe(3);
          expect(unpackNegAxisOuts[0].shape).toEqual([2]);
          expect(Array.from(await unpackNegAxisOuts[0].data()))
              .toEqual([1, 4]);
          expect(Array.from(await unpackNegAxisOuts[1].data()))
              .toEqual([2, 5]);
          expect(Array.from(await unpackNegAxisOuts[2].data()))
              .toEqual([3, 6]);
          unpackNegAxisOuts[0].delete();
          unpackNegAxisOuts[1].delete();
          unpackNegAxisOuts[2].delete();
          unpackNegAxisModel.delete();
        });

        it(`compiles and executes split on ${accelerator}`, async () => {
          const splitModel = author(
              (x: Tensor) => split(x, 2, 0), {accelerator});
          const splitOuts = await splitModel.run(splitInput);
          expect(Array.isArray(splitOuts)).toBeTrue();
          expect(splitOuts.length).toBe(2);
          expect(splitOuts[0].shape).toEqual([2]);
          expect(Array.from(await splitOuts[0].data())).toEqual([10, 20]);
          expect(splitOuts[1].shape).toEqual([2]);
          expect(Array.from(await splitOuts[1].data())).toEqual([30, 40]);
          splitOuts[0].delete();
          splitOuts[1].delete();
          splitModel.delete();
        });
      }
    });

    describe('authored extrema and index reduction graphs', () => {
      let mat: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        mat = Tensor.fromTypedArray(
            new Float32Array([1.0, 5.0, 2.0, 4.0, 3.0, 6.0]), [2, 3]);
      });

      afterAll(() => {
        mat.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes reduceMax on ${accelerator}`, async () => {
          const rmaxModel = author(
              (x: Tensor) => reduceMax(x, 1), {accelerator});
          const rmaxOut = await rmaxModel.run(mat);
          expect(rmaxOut.shape).toEqual([2]);
          expect(Array.from(await rmaxOut.data())).toEqual([5.0, 6.0]);
          rmaxOut.delete();
          rmaxModel.delete();

          const rmaxKdModel = author(
              (x: Tensor) => x.reduceMax(0, true), {accelerator});
          const rmaxKdOut = await rmaxKdModel.run(mat);
          expect(rmaxKdOut.shape).toEqual([1, 3]);
          expect(Array.from(await rmaxKdOut.data())).toEqual([4.0, 5.0, 6.0]);
          rmaxKdOut.delete();
          rmaxKdModel.delete();

          const rmaxAllModel = author(
              (x: Tensor) => reduceMax(x), {accelerator});
          const rmaxAllOut = await rmaxAllModel.run(mat);
          expect(Array.from(await rmaxAllOut.data())).toEqual([6]);
          rmaxAllOut.delete();
          rmaxAllModel.delete();
        });

        it(`compiles and executes argMax on ${accelerator}`, async () => {
          const argmaxModel = author(
              (x: Tensor) => argMax(x, 1), {accelerator});
          const argmaxOut = await argmaxModel.run(mat);
          expect(argmaxOut.shape).toEqual([2]);
          expect(Array.from(await argmaxOut.data()).map(Number))
              .toEqual([1, 2]);
          argmaxOut.delete();
          argmaxModel.delete();

          const argmax0Model = author(
              (x: Tensor) => x.argMax(0), {accelerator});
          const argmax0Out = await argmax0Model.run(mat);
          expect(argmax0Out.shape).toEqual([3]);
          expect(Array.from(await argmax0Out.data()).map(Number))
              .toEqual([1, 0, 1]);
          argmax0Out.delete();
          argmax0Model.delete();
        });
      }

      it('compiles and executes argMax with outputType int64 on wasm',
         async () => {
           const amax64Model = author(
               (x: Tensor) => argMax(x, 1, 'int64'), {accelerator: 'wasm'});
           const amax64Out = await amax64Model.run(mat);
           expect(Array.from(await amax64Out.data() as BigInt64Array))
               .toEqual([1n, 2n]);
           amax64Out.delete();
           amax64Model.delete();
         });
    });

    describe('authored spatial resizing and pooling graphs', () => {
      let img: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        img = Tensor.fromTypedArray(
            new Float32Array([1.0, 2.0, 3.0, 4.0]), [1, 2, 2, 1]);
      });

      afterAll(() => {
        img.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes resizeBilinear on ${accelerator}`,
           async () => {
          const bilModel = author(
              (x: Tensor) => resizeBilinear(x, [4, 4]), {accelerator});
          const bilOut = await bilModel.run(img);
          expect(bilOut.shape).toEqual([1, 4, 4, 1]);
          expect(Array.from(await bilOut.data())).toEqual([
            1, 1.5, 2, 2, 2, 2.5, 3, 3, 3, 3.5, 4, 4, 3, 3.5, 4, 4,
          ]);
          bilOut.delete();
          bilModel.delete();
        });

        it(`compiles and executes resizeNearestNeighbor on ${accelerator}`,
           async () => {
          const nnModel = author(
              (x: Tensor) => resizeNearestNeighbor(x, [4, 4]), {accelerator});
          const nnOut = await nnModel.run(img);
          expect(nnOut.shape).toEqual([1, 4, 4, 1]);
          expect(Array.from(await nnOut.data())).toEqual([
            1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4,
          ]);
          nnOut.delete();
          nnModel.delete();
        });

        it(`compiles and executes maxPool2d on ${accelerator}`, async () => {
          const maxPoolModel = author(
              (x: Tensor) => maxPool2d(
                  x, {filterSize: [2, 2], strides: [2, 2], padding: 'VALID'}),
              {accelerator});
          const maxPoolOut = await maxPoolModel.run(img);
          expect(maxPoolOut.shape).toEqual([1, 1, 1, 1]);
          expect(Array.from(await maxPoolOut.data())).toEqual([4.0]);
          maxPoolOut.delete();
          maxPoolModel.delete();
        });

        it(`compiles and executes avgPool2d on ${accelerator}`, async () => {
          const avgPoolModel = author(
              (x: Tensor) => avgPool2d(
                  x, {filterSize: [2, 2], strides: [2, 2], padding: 'VALID'}),
              {accelerator});
          const avgPoolOut = await avgPoolModel.run(img);
          expect(avgPoolOut.shape).toEqual([1, 1, 1, 1]);
          expect(Array.from(await avgPoolOut.data())).toEqual([2.5]);
          avgPoolOut.delete();
          avgPoolModel.delete();
        });
      }
    });

    describe('authored transposeConv2d graphs', () => {
      let inputTensor: Tensor;
      let filterTensor: Tensor;
      let biasTensor: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        inputTensor =
            Tensor.fromTypedArray(new Float32Array([2.0]), [1, 1, 1, 1]);
        filterTensor = Tensor.fromTypedArray(
            new Float32Array([1.0, 1.0, 1.0, 1.0]), [1, 2, 2, 1]);
        biasTensor = Tensor.fromTypedArray(new Float32Array([1.0]), [1]);
      });

      afterAll(() => {
        inputTensor.delete();
        filterTensor.delete();
        biasTensor.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(
            `compiles and executes transposeConv2d with bias on ${accelerator}`,
            async () => {
              const tconvModel = author(
                  (x: Tensor, f: Tensor, b: Tensor) =>
                      x.transposeConv2d(
                          f, [1, 2, 2, 1],
                          {strides: 2, padding: 'SAME', bias: b}),
                  {accelerator});
              const tconvOut =
                  await tconvModel.run(inputTensor, filterTensor, biasTensor);
              expect(tconvOut.shape).toEqual([1, 2, 2, 1]);
              expect(Array.from(await tconvOut.data()))
                  .toEqual([3.0, 3.0, 3.0, 3.0]);
              tconvOut.delete();
              tconvModel.delete();
            });

        it(
            `compiles and executes transposeConv2d without bias on ` +
                `${accelerator}`,
            async () => {
              const tconvNoBiasModel = author(
                  (x: Tensor, f: Tensor) =>
                      transposeConv2d(
                          x, f, [1, 2, 2, 1], {strides: 2, padding: 'SAME'}),
                  {accelerator});
              const tconvNoBiasOut =
                  await tconvNoBiasModel.run(inputTensor, filterTensor);
              expect(tconvNoBiasOut.shape).toEqual([1, 2, 2, 1]);
              expect(Array.from(await tconvNoBiasOut.data()))
                  .toEqual([2.0, 2.0, 2.0, 2.0]);
              tconvNoBiasOut.delete();
              tconvNoBiasModel.delete();
            });
      }
    });

    describe('authored indexing and gathering graphs', () => {
      let params: Tensor;
      let indices: Tensor;
      let mat: Tensor;
      let ndIndices: Tensor;
      let catIndices: Tensor;
      let weights: Tensor;
      let lookupIds: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        params = Tensor.fromTypedArray(
            new Float32Array([10.0, 20.0, 30.0, 40.0]), [4]);
        indices = Tensor.fromTypedArray(new Int32Array([1, 3]), [2]);
        mat = Tensor.fromTypedArray(
            new Float32Array([1.0, 2.0, 3.0, 4.0]), [2, 2]);
        ndIndices =
            Tensor.fromTypedArray(new Int32Array([0, 1, 1, 0]), [2, 2]);
        catIndices =
            Tensor.fromTypedArray(new Int32Array([0, 1, 2]), [3]);
        weights = Tensor.fromTypedArray(
            new Float32Array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), [3, 2]);
        lookupIds = Tensor.fromTypedArray(new Int32Array([2, 0]), [2]);
      });

      afterAll(() => {
        params.delete();
        indices.delete();
        mat.delete();
        ndIndices.delete();
        catIndices.delete();
        weights.delete();
        lookupIds.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes gather on ${accelerator}`, async () => {
          const gatherModel = author(
              (p: Tensor, idx: Tensor) => gather(p, idx, 0),
              {accelerator});
          const gatherOut = await gatherModel.run(params, indices);
          expect(gatherOut.shape).toEqual([2]);
          expect(Array.from(await gatherOut.data())).toEqual([20.0, 40.0]);
          gatherOut.delete();
          gatherModel.delete();
        });

        it(`compiles and executes gatherNd on ${accelerator}`, async () => {
          const gatherNdModel = author(
              (m: Tensor, idx: Tensor) => gatherNd(m, idx),
              {accelerator});
          const gatherNdOut = await gatherNdModel.run(mat, ndIndices);
          expect(gatherNdOut.shape).toEqual([2]);
          expect(Array.from(await gatherNdOut.data())).toEqual([2.0, 3.0]);
          gatherNdOut.delete();
          gatherNdModel.delete();
        });

        it(`compiles and executes oneHot on ${accelerator}`, async () => {
          const oneHotModel = author(
              (idx: Tensor) => oneHot(idx, 3), {accelerator});
          const oneHotOut = await oneHotModel.run(catIndices);
          expect(oneHotOut.shape).toEqual([3, 3]);
          expect(Array.from(await oneHotOut.data()))
              .toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
          oneHotOut.delete();
          oneHotModel.delete();
        });
      }

      it('compiles and executes embeddingLookup on wasm', async () => {
        const embModel = author(
            (w: Tensor, ids: Tensor) => embeddingLookup(w, ids),
            {accelerator: 'wasm'});
        const embOut = await embModel.run(weights, lookupIds);
        expect(embOut.shape).toEqual([2, 2]);
        expect(Array.from(await embOut.data()))
            .toEqual([5.0, 6.0, 1.0, 2.0]);
        embOut.delete();
        embModel.delete();
      });
    });

    describe('authored ranking and detection post-processing graphs', () => {
      let mat: Tensor;
      let boxes: Tensor;
      let scores: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        mat = Tensor.fromTypedArray(
            new Float32Array([10, 50, 20, 40, 15, 35, 65, 25]), [2, 4]);
        boxes = Tensor.fromTypedArray(
            new Float32Array([0, 0, 1, 1, 0, 0, 1, 1]), [2, 4]);
        scores =
            Tensor.fromTypedArray(new Float32Array([0.9, 0.75]), [2]);
      });

      afterAll(() => {
        mat.delete();
        boxes.delete();
        scores.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes topK on ${accelerator}`, async () => {
          const topkModel = author(
              (x: Tensor) => topK(x, 2), {accelerator});
          const topkOut = await topkModel.run(mat);
          expect(topkOut.values.shape).toEqual([2, 2]);
          expect(topkOut.indices.shape).toEqual([2, 2]);
          expect(Array.from(await topkOut.values.data()))
              .toEqual([50, 40, 65, 35]);
          expect(Array.from(await topkOut.indices.data()).map(Number))
              .toEqual([1, 3, 2, 1]);
          topkOut.values.delete();
          topkOut.indices.delete();
          topkModel.delete();
        });

        it(`compiles and executes nonMaxSuppression on ${accelerator}`,
           async () => {
             const nmsModel = author(
                 (b: Tensor, s: Tensor) =>
                     nonMaxSuppression(b, s, 2, {iouThreshold: 0.5}),
                 {accelerator});
             const nmsOut = await nmsModel.run(boxes, scores);
             expect(Array.from(await nmsOut.validOutputs.data()).map(Number))
                 .toEqual([1]);
             const indicesData =
                 Array.from(await nmsOut.selectedIndices.data()).map(Number);
             expect(indicesData[0]).toBe(0);

             nmsOut.selectedIndices.delete();
             nmsOut.selectedScores.delete();
             nmsOut.validOutputs.delete();
             nmsModel.delete();
           });
      }
    });

    describe('authored cumulative, spatial layout, and sequence ops', () => {
      let vec: Tensor;
      let img: Tensor;
      let actIn: Tensor;
      let alpha: Tensor;
      let update: Tensor;
      let s2dIn: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        vec = Tensor.fromTypedArray(new Float32Array([1, 2, 3, 4]), [4]);
        img = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4]), [1, 2, 2, 1]);
        actIn = Tensor.fromTypedArray(new Float32Array([-2.0, 3.0]), [2]);
        alpha = Tensor.fromTypedArray(new Float32Array([0.5, 0.5]), [2]);
        update = Tensor.fromTypedArray(new Float32Array([9.0, 8.0]), [2]);
        s2dIn = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4]), [1, 1, 1, 4]);
      });

      afterAll(() => {
        img.delete();
        actIn.delete();
        alpha.delete();
        update.delete();
        s2dIn.delete();
        vec.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`compiles and executes cumsum on ${accelerator}`, async () => {
          if (accelerator === 'webgpu') {
            pending('cumsum does not work on WebGPU yet');
            return;
          }
          const csModel = author(
              (x: Tensor) => cumsum(x, 0), {accelerator});
          const csOut = await csModel.run(vec);
          expect(csOut.shape).toEqual([4]);
          expect(Array.from(await csOut.data())).toEqual([1, 3, 6, 10]);
          csOut.delete();
          csModel.delete();
        });

        it(`compiles and executes reverse on ${accelerator}`, async () => {
          const revModel = author(
              (x: Tensor) => reverse(x, 0), {accelerator});
          const revOut = await revModel.run(vec);
          expect(revOut.shape).toEqual([4]);
          expect(Array.from(await revOut.data())).toEqual([4, 3, 2, 1]);
          revOut.delete();
          revModel.delete();
        });

        it(`compiles and executes spaceToDepth on ${accelerator}`, async () => {
          const s2dModel = author(
              (x: Tensor) => spaceToDepth(x, 2), {accelerator});
          const s2dOut = await s2dModel.run(img);
          expect(s2dOut.shape).toEqual([1, 1, 1, 4]);
          s2dOut.delete();
          s2dModel.delete();
        });

        it(`compiles and executes depthToSpace on ${accelerator}`, async () => {
          const d2sModel = author(
              (x: Tensor) => depthToSpace(x, 2), {accelerator});
          const d2sOut = await d2sModel.run(s2dIn);
          expect(d2sOut.shape).toEqual([1, 2, 2, 1]);
          expect(Array.from(await d2sOut.data())).toEqual([1, 2, 3, 4]);
          d2sOut.delete();
          d2sModel.delete();
        });

        it(`compiles and executes pRelu on ${accelerator}`, async () => {
          const preluModel = author(
              (x: Tensor, a: Tensor) => x.pRelu(a), {accelerator});
          const preluOut = await preluModel.run(actIn, alpha);
          expect(Array.from(await preluOut.data())).toEqual([-1.0, 3.0]);
          preluOut.delete();
          preluModel.delete();
        });

        it(`compiles and executes dynamicUpdateSlice on ${accelerator}`,
           async () => {
          const dusModel = author(
              (op: Tensor, up: Tensor) => op.dynamicUpdateSlice(up, [1]),
              {accelerator});
          const dusOut = await dusModel.run(vec, update);
          expect(dusOut.shape).toEqual([4]);
          expect(Array.from(await dusOut.data())).toEqual([1.0, 9.0, 8.0, 4.0]);
          dusOut.delete();
          dusModel.delete();
        });
      }
    });

    describe('authored cast graphs', () => {
      let u8Tensor: Tensor;
      let i32Tensor: Tensor;
      let f32Tensor: Tensor;
      let boolTensor: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        u8Tensor = new Tensor(new Uint8Array([0, 128, 255, 42]), [2, 2]);
        i32Tensor = new Tensor(new Int32Array([-3, 0, 7, 100]), [4]);
        f32Tensor = new Tensor(new Float32Array([-2.7, 0.0, 1.9, 5.0]), [4]);
        boolTensor = new Tensor(new Uint8Array([0, 1, 1, 0]), [4], 'bool');
      });

      afterAll(() => {
        u8Tensor.delete();
        i32Tensor.delete();
        f32Tensor.delete();
        boolTensor.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`casts uint8 to float32 on ${accelerator}`, async () => {
          const m = author(
              (x: Tensor) => x.cast('float32'), {accelerator});
          const out = await m.run(u8Tensor);
          expect(out.dtype).toEqual('float32');
          expect(out.shape).toEqual([2, 2]);
          expect(Array.from(await out.data())).toEqual([0, 128, 255, 42]);
          out.delete();
          m.delete();
        });

        it(`casts int32 <-> float32 on ${accelerator}`, async () => {
          const i2f = author((x: Tensor) => cast(x, 'float32'), {accelerator});
          const fOut = await i2f.run(i32Tensor);
          expect(fOut.dtype).toEqual('float32');
          expect(Array.from(await fOut.data())).toEqual([-3, 0, 7, 100]);
          fOut.delete();
          i2f.delete();

          const f2i = author((x: Tensor) => x.cast('int32'), {accelerator});
          const iOut = await f2i.run(f32Tensor);
          expect(iOut.dtype).toEqual('int32');
          expect(Array.from(await iOut.data())).toEqual([-2, 0, 1, 5]);
          iOut.delete();
          f2i.delete();
        });

        it(`casts bool <-> float32 on ${accelerator}`, async () => {
          const b2f = author((x: Tensor) => cast(x, 'float32'), {accelerator});
          const fOut = await b2f.run(boolTensor);
          expect(fOut.dtype).toEqual('float32');
          expect(Array.from(await fOut.data())).toEqual([0, 1, 1, 0]);
          fOut.delete();
          b2f.delete();

          const f2b = author((x: Tensor) => x.cast('bool'), {accelerator});
          const bOut = await f2b.run(f32Tensor);
          expect(bOut.dtype).toEqual('bool');
          expect(Array.from(await bOut.data())).toEqual([1, 0, 1, 1]);
          bOut.delete();
          f2b.delete();
        });

        it(`supports identity cast on ${accelerator}`, async () => {
          const idModel = author(
              (x: Tensor) => x.cast('float32'), {accelerator});
          const out = await idModel.run(f32Tensor);
          if (accelerator === 'webgpu') {
            expect(idModel.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expect(out.dtype).toEqual('float32');
          const data = Array.from(await out.data());
          expect(data[0]).toBeCloseTo(-2.7, 4);
          expect(data[1]).toBeCloseTo(0.0, 4);
          expect(data[2]).toBeCloseTo(1.9, 4);
          expect(data[3]).toBeCloseTo(5.0, 4);
          out.delete();
          idModel.delete();
        });
      }

      it('casts int32 -> int64 -> int32 on wasm', async () => {
        const toI64 = author(
            (x: Tensor) => cast(x, 'int64'), {accelerator: 'wasm'});
        const out64 = await toI64.run(i32Tensor);
        expect(out64.dtype).toEqual('int64');
        expect(Array.from(await out64.data() as BigInt64Array))
            .toEqual([-3n, 0n, 7n, 100n]);

        const toI32 = author(
            (x: Tensor) => x.cast('int32'), {accelerator: 'wasm'});
        const out32 = await toI32.run(out64);
        expect(out32.dtype).toEqual('int32');
        expect(Array.from(await out32.data())).toEqual([-3, 0, 7, 100]);

        out64.delete();
        out32.delete();
        toI64.delete();
        toI32.delete();
      });
    });

    describe('authored scalar operand ergonomics', () => {
      let f32In: Tensor;
      let i32In: Tensor;

      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
        f32In = new Tensor(new Float32Array([-2.0, 0.0, 1.5, 4.0]), [1, 2, 2, 1]);
        i32In = new Tensor(new Int32Array([-4, 0, 5, 9]), [4]);
      });

      afterAll(() => {
        f32In.delete();
        i32In.delete();
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`supports JS number operands in arithmetic, comparisons, and select on ${accelerator}`,
           async () => {
          const m = author(
              (x: Tensor) => {
                // Both method (Tensor, number) and standalone (number, Tensor).
                const scaled = sub(10.0, x.mul(2.0).add(1.0)).div(2.0);
                const clamped = scaled.maximum(0.0).minimum(6.0);
                const mask = x.greaterEqual(0.0);
                return select(mask, clamped, -1.0);
              },
              {accelerator, gpuOptions: {precision: 'fp32'}});
          const out = await m.run(f32In);
          expect(out.shape).toEqual([1, 2, 2, 1]);
          const vals = Array.from(await out.data());
          // x = [-2, 0, 1.5, 4]
          // scaled = (10 - (2*x + 1)) / 2 = [6.5, 4.5, 3.0, 0.5]
          // clamped = [6.0, 4.5, 3.0, 0.5]
          // mask (x >= 0) = [false, true, true, true] -> [-1.0, 4.5, 3.0, 0.5]
          expect(vals[0]).toBeCloseTo(-1.0, 4);
          expect(vals[1]).toBeCloseTo(4.5, 4);
          expect(vals[2]).toBeCloseTo(3.0, 4);
          expect(vals[3]).toBeCloseTo(0.5, 4);
          if (accelerator === 'webgpu') {
            expect(m.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          out.delete();
          m.delete();
        });

        it(`supports JS number operands on int32 tensors and select(cond, num, num) on ${accelerator}`,
           async () => {
          const m = author(
              (x: Tensor) => {
                const shifted = add(x, 2).maximum(0);
                const gt = shifted.greater(3);
                return select(gt, 100.0, 0.0);
              },
              {accelerator, gpuOptions: {precision: 'fp32'}});
          const out = await m.run(i32In);
          // i32In = [-4, 0, 5, 9] -> shifted = [0, 2, 7, 11] -> gt = [F, F, T, T]
          expect(out.dtype).toEqual('float32');
          expect(Array.from(await out.data())).toEqual([0, 0, 100, 100]);
          out.delete();
          m.delete();
        });
      }

      it('deletes only the scalar tensors it materializes', () => {
        const x = new Tensor(new Float32Array([1, 2]), [2]);
        const deleteSpy = spyOn(Tensor.prototype, 'delete').and.callThrough();
        const out = add(x, 2);
        const deleted = deleteSpy.calls.all().map((call) => call.object);
        deleteSpy.and.callThrough();
        // The materialized scalar `2` is deleted; the caller's operand and the
        // result are not.
        expect(deleted.length).toBeGreaterThan(0);
        expect(deleted).not.toContain(x);
        expect(deleted).not.toContain(out);
        expect(x.deleted).toBeFalse();
        expect(out.deleted).toBeFalse();
        out.delete();
        x.delete();
      });

      it('materializes JS scalar operands as uint8, int8, and bool tensors',
         async () => {
           const u8In = new Tensor(new Uint8Array([1, 5]), [2], 'uint8');
           const i8In = new Tensor(new Int8Array([-3, 2]), [2], 'int8');
           const boolIn = new Tensor(new Uint8Array([1, 0]), [2], 'bool');
           // The scalar is materialized in the tensor operand's dtype, so the
           // graph op accepts it and infers the output type and shape.
           const outputs = [
             u8In.greater(3),
             greater(-1, i8In),
             logicalAnd(boolIn, true),
           ];
           for (const out of outputs) {
             expect(out.dtype).toEqual('bool');
             expect(out.shape).toEqual([2]);
             out.delete();
           }
           u8In.delete();
           i8In.delete();
           boolIn.delete();
         });
    });

    describe('authored constant capture and output ordering', () => {
      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
      });

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`embeds captured host constants and re-traces across shapes on ${accelerator}`,
           async () => {
          const scaleConst = new Tensor(
              new Float32Array([2.0, -1.0, 0.5, 4.0]), [1, 1, 1, 4]);
          const biasConst = new Tensor(
              new Float32Array([1.0, 2.0, 3.0, -4.0]), [1, 1, 1, 4]);

          const m = author(
              (x: Tensor) => x.mul(scaleConst).add(biasConst),
              {accelerator, gpuOptions: {precision: 'fp32'}});

          const x1 = new Tensor(
              new Float32Array([1.0, 2.0, 4.0, 3.0]), [1, 1, 1, 4]);
          const out1 = await m.run(x1);
          if (accelerator === 'webgpu') {
            expect(m.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expect(Array.from(await out1.data())).toEqual([3.0, 0.0, 5.0, 8.0]);

          // Re-trace with a different spatial shape while reusing the same
          // captured constants.
          const x2 = new Tensor(
              new Float32Array([1, 2, 4, 3, -1, 0, 2, 1]), [1, 1, 2, 4]);
          const out2 = await m.run(x2);
          expect(out2.shape).toEqual([1, 1, 2, 4]);
          expect(Array.from(await out2.data()))
              .toEqual([3.0, 0.0, 5.0, 8.0, -1.0, 2.0, 4.0, 0.0]);

          // Captured constants must remain valid and undeleted.
          expect(scaleConst.deleted).toBeFalse();
          expect(biasConst.deleted).toBeFalse();
          expect(Array.from(await scaleConst.data()))
              .toEqual([2.0, -1.0, 0.5, 4.0]);

          x1.delete();
          x2.delete();
          out1.delete();
          out2.delete();
          m.delete();
          expect(scaleConst.deleted).toBeFalse();
          scaleConst.delete();
          biasConst.delete();
        });

        it(`embeds captured WebGPU-resident constants on ${accelerator}`,
           async () => {
          const hostConst = new Tensor(
              new Float32Array([10.0, 20.0, 30.0, 40.0]), [1, 1, 1, 4]);
          const gpuConst = await hostConst.copyTo('webgpu');
          hostConst.delete();
          const gpuConstName = gpuConst.name;

          // Record the temporary GPU wrappers and host copies made while
          // staging the constant, to check that they are released.
          const staged: Tensor[] = [];
          let recording = true;
          const originalCopyTo = Tensor.prototype.copyTo;
          spyOn(Tensor.prototype, 'copyTo')
              .and.callFake(async function(
                  this: Tensor, ...args: Parameters<Tensor['copyTo']>) {
                const result = await originalCopyTo.apply(this, args);
                if (recording && this !== gpuConst && args[0] === 'wasm' &&
                    this.accelerator === 'webgpu') {
                  staged.push(this, result);
                }
                return result;
              });

          const m = author(
              (x: Tensor) => x.add(gpuConst),
              {accelerator, gpuOptions: {precision: 'fp32'}});
          const x = new Tensor(
              new Float32Array([1.0, 2.0, 3.0, 4.0]), [1, 1, 1, 4]);
          const out = await m.run(x);
          recording = false;
          expect(staged.length).toBeGreaterThan(0);
          for (const t of staged) {
            expect(t.deleted).toBeTrue();
          }
          expect(Array.from(await out.data()))
              .toEqual([11.0, 22.0, 33.0, 44.0]);
          expect(gpuConst.deleted).toBeFalse();
          expect(gpuConst.accelerator).toEqual('webgpu');
          expect(gpuConst.name).toEqual(gpuConstName);

          x.delete();
          out.delete();
          m.delete();
          gpuConst.delete();
        });

        it(`preserves dict output key mapping when outputs have topological dependencies on ${accelerator}`,
           async () => {
          const m = author(
              (x: Tensor) => {
                const embedding = x.mul(2.0);
                const probs = softmax(embedding);
                // Return dependent `probs` BEFORE `embedding` so Object.keys
                // order differs from topological graph order.
                return {probs, embedding};
              },
              {accelerator, gpuOptions: {precision: 'fp32'}});

          const x = new Tensor(new Float32Array([0.0, 1.0, 2.0]), [1, 3]);
          const res = await m.run(x) as {probs: Tensor; embedding: Tensor};
          const embVals = Array.from(await res.embedding.data());
          const probVals = Array.from(await res.probs.data());

          expect(embVals[0]).toBeCloseTo(0.0, 4);
          expect(embVals[1]).toBeCloseTo(2.0, 4);
          expect(embVals[2]).toBeCloseTo(4.0, 4);

          // softmax([0, 2, 4]).
          expect(probVals[0]).toBeCloseTo(0.01588, 4);
          expect(probVals[1]).toBeCloseTo(0.11731, 4);
          expect(probVals[2]).toBeCloseTo(0.86681, 4);

          x.delete();
          res.probs.delete();
          res.embedding.delete();
          m.delete();
        });

        it(`preserves array output ordering for dependent, duplicate, direct-input, and constant outputs on ${accelerator}`,
           async () => {
          const captured = new Tensor(new Float32Array([7.0, 8.0]), [1, 2]);
          const capturedName = captured.name;
          const m = author(
              (x: Tensor) => {
                const stage1 = x.add(1.0);
                const stage2 = stage1.mul(3.0);
                // Reverse topological order + duplicate + direct input + constant.
                return [stage2, stage1, stage2, x, captured];
              },
              {accelerator, gpuOptions: {precision: 'fp32'}});

          const x = new Tensor(new Float32Array([2.0, 4.0]), [1, 2]);
          const outs = await m.run(x) as Tensor[];
          if (accelerator === 'webgpu') {
            expect(m.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expect(outs.length).toBe(5);
          expect(Array.from(await outs[0].data())).toEqual([9.0, 15.0]);
          expect(Array.from(await outs[1].data())).toEqual([3.0, 5.0]);
          expect(Array.from(await outs[2].data())).toEqual([9.0, 15.0]);
          expect(Array.from(await outs[3].data())).toEqual([2.0, 4.0]);
          expect(Array.from(await outs[4].data())).toEqual([7.0, 8.0]);
          expect(captured.deleted).toBeFalse();
          // Returned constants are renamed only while serializing the model.
          expect(captured.name).toEqual(capturedName);
          // Each output slot (including the duplicate) is its own named tensor.
          expect(m.compiledModel!.getOutputDetails().map((d) => d.name).sort())
              .toEqual(['output_0', 'output_1', 'output_2', 'output_3',
                        'output_4']);

          for (const t of outs) {
            t.delete();
          }
          x.delete();
          m.delete();
          captured.delete();
        });

        it(`supports identity() and Tensor.prototype.identity() on ${accelerator}`,
           async () => {
          const m = author(
              (x: Tensor) => [identity(x), x.identity()],
              {accelerator, gpuOptions: {precision: 'fp32'}});
          const x = new Tensor(
              new Float32Array([-2.5, 0.0, 1.25, 4.0]), [1, 2, 2, 1]);
          const outs = await m.run(x) as Tensor[];
          if (accelerator === 'webgpu') {
            expect(m.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expect(outs.length).toBe(2);
          for (const out of outs) {
            expect(out.dtype).toEqual('float32');
            expect(out.shape).toEqual([1, 2, 2, 1]);
            expect(Array.from(await out.data())).toEqual([-2.5, 0.0, 1.25, 4.0]);
            out.delete();
          }
          x.delete();
          m.delete();
        });

        it(`materializes duplicate concrete captured constants on ${accelerator}`,
           async () => {
          const captured = new Tensor(new Float32Array([7.0, 8.0]), [1, 2]);
          const capturedName = captured.name;
          const m = author(
              (x: Tensor) => [captured, x.add(1.0), captured],
              {accelerator, gpuOptions: {precision: 'fp32'}});

          const x = new Tensor(new Float32Array([2.0, 4.0]), [1, 2]);
          const outs = await m.run(x) as Tensor[];
          if (accelerator === 'webgpu') {
            expect(m.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expect(outs.length).toBe(3);
          expect(Array.from(await outs[0].data())).toEqual([7.0, 8.0]);
          expect(Array.from(await outs[1].data())).toEqual([3.0, 5.0]);
          expect(Array.from(await outs[2].data())).toEqual([7.0, 8.0]);
          expect(captured.deleted).toBeFalse();
          expect(captured.name).toEqual(capturedName);

          for (const t of outs) {
            t.delete();
          }
          x.delete();
          m.delete();
          captured.delete();
        });

        it(`materializes same-dtype cast pass-throughs without losing output ordering on ${accelerator}`,
           async () => {
          const m = author(
              (x: Tensor) => {
                const shifted = x.add(10.0);
                // x.cast(x.dtype) aliases the input graph::Tensor in a new JS
                // Tensor wrapper. Put it alongside a computed output to verify
                // both materialization and output ordering.
                return [shifted, x.cast(x.dtype)];
              },
              {accelerator, gpuOptions: {precision: 'fp32'}});

          const x = new Tensor(new Float32Array([1.5, -2.5, 4.0]), [1, 3]);
          const outs = await m.run(x) as Tensor[];
          if (accelerator === 'webgpu') {
            expect(m.compiledModel!.isFullyAccelerated).toBeTrue();
          }
          expect(outs.length).toBe(2);
          expect(Array.from(await outs[0].data())).toEqual([11.5, 7.5, 14.0]);
          expect(Array.from(await outs[1].data())).toEqual([1.5, -2.5, 4.0]);

          for (const t of outs) {
            t.delete();
          }
          x.delete();
          m.delete();
        });
      }

      it('keeps dict input names when an input is returned or an output key collides with it',
         async () => {
        const m = author(
            ({a, b}: {a: Tensor; b: Tensor}) => ({a: a.add(b), echo: a}),
            {accelerator: 'wasm'});
        const a = new Tensor(new Float32Array([1.0, 2.0]), [2]);
        const b = new Tensor(new Float32Array([3.0, 4.0]), [2]);
        // `echo` passes input `a` through, and output key `a` collides with
        // input `a`; inputs must still be matched by their original names.
        const res = await m.run({a, b}) as {a: Tensor; echo: Tensor};
        expect(Array.from(await res.a.data())).toEqual([4.0, 6.0]);
        expect(Array.from(await res.echo.data())).toEqual([1.0, 2.0]);
        res.a.delete();
        res.echo.delete();
        a.delete();
        b.delete();
        m.delete();
      });

      it('infers the environment from tensor and tensor-array inputs',
         async () => {
        const env = new Environment({webGpuDevice: null});
        const a = new Tensor(new Float32Array([1.0, 2.0]), [2], 'float32', env);
        const b = new Tensor(new Float32Array([3.0, 4.0]), [2], 'float32', env);

        const single = author((x: Tensor) => x.add(1.0), {accelerator: 'wasm'});
        const singleOut = await single.run(a) as Tensor;
        expect(singleOut.environment).toBe(env);
        expect(Array.from(await singleOut.data())).toEqual([2.0, 3.0]);

        const pair = author(
            ([x, y]: Tensor[]) => x.add(y), {accelerator: 'wasm'});
        const pairOut = await pair.run([a, b]) as Tensor;
        expect(pairOut.environment).toBe(env);
        expect(Array.from(await pairOut.data())).toEqual([4.0, 6.0]);

        singleOut.delete();
        pairOut.delete();
        single.delete();
        pair.delete();
        a.delete();
        b.delete();
      });

      it('keeps output names when signatures return a shared constant in different slots',
         async () => {
        const captured = new Tensor(new Float32Array([7.0, 8.0]), [1, 2]);
        const capturedName = captured.name;
        const m = author(
            (x: Tensor) => x.shape[1] === 2 ? [x.add(1.0), captured] :
                                              [captured, x.add(1.0)],
            {accelerator: 'wasm'});
        await m.compile([
          {name: 'width2', inputs: [{shape: [1, 2]}]},
          {name: 'width3', inputs: [{shape: [1, 3]}]},
        ]);
        // Each signature keeps its own two distinct output names.
        for (const sigName of ['width2', 'width3']) {
          const names = m.compiledModel!.signatures[sigName]
                            .getOutputDetails()
                            .map((d) => d.name)
                            .sort();
          expect(names).toEqual(['output_0', 'output_1']);
        }

        const x2 = new Tensor(new Float32Array([1.0, 2.0]), [1, 2]);
        const outs2 = await m.run(x2) as Tensor[];
        expect(Array.from(await outs2[0].data())).toEqual([2.0, 3.0]);
        expect(Array.from(await outs2[1].data())).toEqual([7.0, 8.0]);

        const x3 = new Tensor(new Float32Array([1.0, 2.0, 3.0]), [1, 3]);
        const outs3 = await m.run(x3) as Tensor[];
        expect(Array.from(await outs3[0].data())).toEqual([7.0, 8.0]);
        expect(Array.from(await outs3[1].data())).toEqual([2.0, 3.0, 4.0]);
        expect(captured.name).toEqual(capturedName);

        for (const t of [...outs2, ...outs3]) {
          t.delete();
        }
        x2.delete();
        x3.delete();
        m.delete();
        captured.delete();
      });

      it('deletes temporary identity copies and aliased output wrappers after tracing',
         async () => {
        const copies: Tensor[] = [];
        spyOn(Tensor.prototype, 'identity').and.callFake(function(this: Tensor) {
          const copy = identity(this);
          copies.push(copy);
          return copy;
        });
        let alias: Tensor|undefined;
        let computed: Tensor|undefined;
        let placeholder: Tensor|undefined;
        const m = author((x: Tensor) => {
          placeholder = x;
          // A same-dtype cast aliases the input, so it is materialized with
          // identity() and both the copy and the alias wrapper are temporary.
          alias = x.cast(x.dtype);
          computed = x.add(1.0);
          return [computed, alias];
        }, {accelerator: 'wasm'});
        const x = new Tensor(new Float32Array([1.0, 2.0]), [2]);
        const outs = await m.run(x) as Tensor[];
        expect(Array.from(await outs[1].data())).toEqual([1.0, 2.0]);
        expect(copies.length).toBeGreaterThan(0);
        for (const copy of copies) {
          expect(copy.deleted).toBeTrue();
        }
        expect(alias!.deleted).toBeTrue();
        // Traced outputs are temporary too; only the run() results survive.
        expect(computed!.deleted).toBeTrue();
        // So is the symbolic input placeholder passed to the traced function.
        expect(placeholder!.deleted).toBeTrue();
        for (const t of outs) {
          t.delete();
        }
        x.delete();
        m.delete();
      });

      it('keeps dict outputs distinct when an empty key falls back to a taken name',
         async () => {
        // The empty key falls back to `output_0`, which the next key also
        // uses, so one of them must be uniquified.
        const m = author(
            (x: Tensor) => ({'': x.add(1.0), 'output_0': x.mul(2.0)}),
            {accelerator: 'wasm'});
        const x = new Tensor(new Float32Array([1.0, 2.0]), [2]);
        const res = await m.run(x) as Record<string, Tensor>;
        expect(Array.from(await res[''].data())).toEqual([2.0, 3.0]);
        expect(Array.from(await res['output_0'].data())).toEqual([2.0, 4.0]);
        res[''].delete();
        res['output_0'].delete();
        x.delete();
        m.delete();
      });

      it('keeps a dict output named like an auto-named unconsumed output',
         async () => {
        // topK's unused `indices` output is auto-named `unnamed_output_0`,
        // so a user key with that name must not be shadowed by it.
        const m = author(
            (x: Tensor) => ({unnamed_output_0: topK(x, 2).values}),
            {accelerator: 'wasm'});
        const x = new Tensor(new Float32Array([10.0, 50.0, 30.0, 20.0]), [1, 4]);
        const res = await m.run(x) as Record<string, Tensor>;
        expect(Object.keys(res)).toEqual(['unnamed_output_0']);
        expect(Array.from(await res['unnamed_output_0'].data()))
            .toEqual([50.0, 30.0]);
        res['unnamed_output_0'].delete();
        x.delete();
        m.delete();
      });

      it('throws when reading or setting the name of a deleted tensor', () => {
        const t = new Tensor(new Float32Array([1.0]), [1]);
        t.delete();
        expect(() => t.name)
            .toThrowError('Tensor is deleted and cannot be used.');
        expect(() => t.setName('renamed'))
            .toThrowError('Tensor is deleted and cannot be used.');
      });

      it('returns the requested branch when a multi-output op leaves another output unused',
         async () => {
        const m = author(
            (x: Tensor) => topK(x, 2).indices,
            {accelerator: 'wasm'});
        const x = new Tensor(new Float32Array([10.0, 50.0, 30.0, 20.0]), [1, 4]);
        const idxOut = await m.run(x);
        expect(idxOut.dtype).toEqual('int32');
        expect(Array.from(await idxOut.data())).toEqual([1, 2]);
        x.delete();
        idxOut.delete();
        m.delete();
      });

      it('deletes the unconsumed sibling output of a multi-output op on run',
         async () => {
        const m = author(
            (x: Tensor) => topK(x, 2).indices,
            {accelerator: 'wasm'});
        const x = new Tensor(new Float32Array([10.0, 50.0, 30.0, 20.0]), [1, 4]);
        await m.compile(x);
        const deletedDtypes: string[] = [];
        const originalDelete = Tensor.prototype.delete;
        const deleteSpy = spyOn(Tensor.prototype, 'delete')
                              .and.callFake(function(this: Tensor) {
                                deletedDtypes.push(this.dtype);
                                originalDelete.call(this);
                              });
        const idxOut = await m.run(x);
        deleteSpy.and.callThrough();
        // Only topK's unused float32 `values` output is released by run().
        expect(deletedDtypes).toEqual(['float32']);
        expect(idxOut.deleted).toBeFalse();
        expect(idxOut.dtype).toEqual('int32');
        expect(Array.from(await idxOut.data())).toEqual([1, 2]);
        x.delete();
        idxOut.delete();
        m.delete();
      });
    });

    it('can copy to a different environment', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const cpuTensor = new Tensor(data);

      // Create a new WebGPU device.
      const newAdapter = await navigator.gpu.requestAdapter();
      if (!newAdapter) {
        throw new Error('No GPU adapter found.');
      }
      const newDevice = await newAdapter.requestDevice();
      const newEnv = new Environment({webGpuDevice: newDevice});

      const gpuTensor = await cpuTensor.copyTo('webgpu', {environment: newEnv});
      expect(gpuTensor.environment).toBe(newEnv);
      expect(gpuTensor.bufferType)
          .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
      expect(gpuTensor.accelerator).toEqual('webgpu');

      const cpuTensor2 = await gpuTensor.copyTo('wasm');
      expect(await cpuTensor2.data()).toEqual(data);
      expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
      expect(cpuTensor2.accelerator).toEqual('wasm');

      gpuTensor.delete();
      cpuTensor.delete();
      cpuTensor2.delete();
    });

    it('copying to WebGPU throws if the environment does not have a WebGPU device',
       async () => {
         await resetLiteRt(true, {threads: false});
         const data = new Float32Array([1.234, 2.345, 3.456]);
         const cpuTensor = new Tensor(data);
         const badEnv = new Environment({webGpuDevice: null});
         await expectAsync(cpuTensor.copyTo('webgpu', {
           environment: badEnv
         })).toBeRejectedWithError(/No WebGPU device is available/);
         cpuTensor.delete();
       });

    it('can specify copy destination by TensorBufferType', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const cpuTensor = new Tensor(data);
      const gpuTensor =
          await cpuTensor.copyTo(TensorBufferType.WEB_GPU_BUFFER_PACKED);
      expect(gpuTensor.bufferType)
          .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
      expect(gpuTensor.accelerator).toEqual('webgpu');
      gpuTensor.delete();
      cpuTensor.delete();
    });

    it('throws an error if copying to an unsupported destination', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const cpuTensor = new Tensor(data);
      await expectAsync(
          cpuTensor.copyTo('unsupported' as unknown as TensorBufferType))
          .toBeRejectedWithError(
              /Unknown destination 'unsupported' for copying or moving/);
      cpuTensor.delete();
    });

    it('moves a CPU tensor to a float32 WebGPU tensor and back', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const cpuTensor = new Tensor(data);
      expect(cpuTensor.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
      expect(cpuTensor.accelerator).toEqual('wasm');
      const gpuTensor = await cpuTensor.moveTo('webgpu');
      expect(gpuTensor.bufferType)
          .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
      expect(gpuTensor.accelerator).toEqual('webgpu');
      const cpuTensor2 = await gpuTensor.moveTo('wasm');
      expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
      expect(cpuTensor2.accelerator).toEqual('wasm');
      // Source tensors are not valid after move.
      expect(cpuTensor.deleted).toBeTrue();
      expect(gpuTensor.deleted).toBeTrue();
      // Move actually moves the data.
      expect(await cpuTensor2.data()).toEqual(data);
      cpuTensor2.delete();
    });

    it('data() rejects if the tensor is deleted', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const tensor = new Tensor(data);
      tensor.delete();
      await expectAsync(tensor.data())
          .toBeRejectedWithError('Tensor is deleted and cannot be used.');
    });

    it('toGpuBuffer() returns the underlying GPUBuffer', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);

      const adapter = await navigator.gpu.requestAdapter();
      const device = await adapter!.requestDevice();
      liteRt.setWebGpuDevice(device);

      const tensor = new Tensor(data);
      const gpuTensor = await tensor.moveTo('webgpu');

      const gpuBuffer = gpuTensor.toGpuBuffer();
      expect(gpuBuffer).toBeInstanceOf(GPUBuffer);
      expect(gpuBuffer.size).toBeGreaterThanOrEqual(data.byteLength);

      const readBuffer = device.createBuffer({
        size: gpuBuffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
      });

      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(gpuBuffer, 0, readBuffer, 0, gpuBuffer.size);
      device.queue.submit([encoder.finish()]);

      await readBuffer.mapAsync(GPUMapMode.READ);
      const resultData =
          new Float32Array(readBuffer.getMappedRange(), 0, data.length);
      expect(resultData).toEqual(data);

      readBuffer.unmap();
      readBuffer.destroy();
      // gpuTensor.delete();
    });

    it('toGpuBuffer() throws if the tensor is not on WebGPU', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const tensor = new Tensor(data);
      expect(() => tensor.toGpuBuffer())
          .toThrowError(
              'Cannot convert a Tensor with non-WebGPU memory to a GPUBuffer.');
      tensor.delete();
    });

    it('deletes the WebGPU buffer when the tensor is deleted', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.234, 2.345, 3.456]);
      const tensor = new Tensor(data);
      const gpuTensor = await tensor.moveTo('webgpu');
      const gpuBuffer = gpuTensor.toGpuBuffer();
      gpuBuffer.label = 'the test buffer';
      expect(gpuBuffer).toBeInstanceOf(GPUBuffer);
      gpuTensor.delete();
      await expectAsync(
          checkBufferIsUsable(tensor.environment.webGpuDevice!, gpuBuffer))
          .toBeRejectedWithError(/the test buffer.*destroyed/);
    });

    it('liteRtWasm.WebGPU.Internals.jsObjects no longer contains the buffer pointer when the tensor is deleted',
       async () => {
         await resetLiteRt(true, {threads: false});
         const data = new Float32Array([1.234, 2.345, 3.456]);
         const tensor = new Tensor(data);
         const gpuTensor = await tensor.moveTo('webgpu');
         const bufferPtr =
             unwrapWasmResult(gpuTensor.liteRtTensorHandle.getWebGpuBuffer());

         // This is a private property of the WebGPU module, but we need to
         // access it to test that the buffer is removed from the map when the
         // tensor is deleted.
         // tslint:disable-next-line:no-any
         const jsObjects =
             (liteRt.liteRtWasm.WebGPU as any).Internals.jsObjects;
         expect(jsObjects[bufferPtr]).toBe(gpuTensor.toGpuBuffer());
         gpuTensor.delete();
         expect(jsObjects[bufferPtr]).toBeUndefined();
       });

    it('logs a warning when accessing deprecated liteRtTensorBuffer getter', async () => {
      await resetLiteRt(true, {threads: false});
      const data = new Float32Array([1.0, 2.0]);
      const tensor = new Tensor(data);
      const warnSpy = spyOn(console, 'warn');
      const handle = tensor.liteRtTensorBuffer;
      expect(handle).toBe(tensor.liteRtTensorHandle);
      expect(warnSpy).toHaveBeenCalledWith(
          'liteRtTensorBuffer is deprecated. Use liteRtTensorHandle instead.',
      );
      tensor.delete();
    });

    for (const dimensionCount of [1, 2, 3, 4] as const) {
      describe(`with ${dimensionCount} dimensions`, () => {
        const batchDims = new Array(dimensionCount - 1).fill(1);
        it('copies a Float32 tensor from CPU to WebGPU and back', async () => {
          await resetLiteRt(true, {threads: false});
          const data = new Float32Array([1.234, 2.345, 3.456]);
          const cpuTensor = new Tensor(data, [...batchDims, 3]);
          expect(cpuTensor.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor.accelerator).toEqual('wasm');
          const gpuTensor = await cpuTensor.copyTo('webgpu');
          expect(gpuTensor.bufferType)
              .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
          expect(gpuTensor.accelerator).toEqual('webgpu');
          const cpuTensor2 = await gpuTensor.copyTo('wasm');
          expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor2.accelerator).toEqual('wasm');
          expect(await cpuTensor2.data()).toEqual(await cpuTensor.data());
          expect(cpuTensor.deleted).toBeFalse();
          expect(gpuTensor.deleted).toBeFalse();
          cpuTensor.delete();
          gpuTensor.delete();
          cpuTensor2.delete();
        });

        it('copies an Int32 tensor from CPU to WebGPU and back', async () => {
          await resetLiteRt(true, {threads: false});
          const data = new Int32Array([1, 2, 3, 2147483647]);
          const cpuTensor = new Tensor(data, [...batchDims, 4]);
          expect(cpuTensor.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor.accelerator).toEqual('wasm');
          const gpuTensor = await cpuTensor.copyTo('webgpu');
          expect(gpuTensor.bufferType)
              .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
          expect(gpuTensor.accelerator).toEqual('webgpu');
          const cpuTensor2 = await gpuTensor.copyTo('wasm');
          expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor2.accelerator).toEqual('wasm');
          expect(await cpuTensor2.data()).toEqual(await cpuTensor.data());
          expect(cpuTensor.deleted).toBeFalse();
          expect(gpuTensor.deleted).toBeFalse();
          cpuTensor.delete();
          gpuTensor.delete();
          cpuTensor2.delete();
        });

        it('moves a Float32 tensor from CPU to WebGPU and back', async () => {
          await resetLiteRt(true, {threads: false});
          const data = new Float32Array([1.234, 2.345, 3.456]);
          const cpuTensor = new Tensor(data, [...batchDims, 3]);
          expect(cpuTensor.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor.accelerator).toEqual('wasm');
          const gpuTensor = await cpuTensor.moveTo('webgpu');
          expect(gpuTensor.bufferType)
              .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
          expect(gpuTensor.accelerator).toEqual('webgpu');
          const cpuTensor2 = await gpuTensor.moveTo('wasm');
          expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor2.accelerator).toEqual('wasm');
          expect(await cpuTensor2.data()).toEqual(data);
          expect(cpuTensor.deleted).toBeTrue();
          expect(gpuTensor.deleted).toBeTrue();
          cpuTensor2.delete();
        });

        it('moves an Int32 tensor from CPU to WebGPU and back', async () => {
          await resetLiteRt(true, {threads: false});
          const data = new Int32Array([1, 2, 3, 2147483647]);
          const cpuTensor = new Tensor(data, [...batchDims, 4]);
          expect(cpuTensor.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor.accelerator).toEqual('wasm');
          const gpuTensor = await cpuTensor.moveTo('webgpu');
          expect(gpuTensor.bufferType)
              .toEqual(TensorBufferType.WEB_GPU_BUFFER_PACKED);
          expect(gpuTensor.accelerator).toEqual('webgpu');
          const cpuTensor2 = await gpuTensor.moveTo('wasm');
          expect(cpuTensor2.bufferType).toEqual(TensorBufferType.HOST_MEMORY);
          expect(cpuTensor2.accelerator).toEqual('wasm');
          expect(await cpuTensor2.data()).toEqual(data);
          expect(cpuTensor.deleted).toBeTrue();
          expect(gpuTensor.deleted).toBeTrue();
          cpuTensor2.delete();
        });
      });
    }
  });

  describe('run', () => {
    let identity: Tensor;
    let range: Tensor;

    beforeAll(async () => {
      await resetLiteRt();
      // 10x10 identity matrix
      const identityArray = new Float32Array(100);
      for (let i = 0; i < 10; i++) {
        identityArray[i * 10 + i] = 1.0;
      }
      identity = new Tensor(identityArray, [10, 10]);

      // Range from 0 to 99
      const rangeArray = new Float32Array(100);
      for (let i = 0; i < 100; i++) {
        rangeArray[i] = i;
      }
      range = new Tensor(rangeArray, [10, 10]);
    });

    afterAll(() => {
      identity.delete();
      range.delete();
    });

    it('copies wasm inputs to webgpu when running a webgpu model', async () => {
      const model = await loadAndCompile(
          '/testdata/multi_signature_model.tflite', {accelerator: 'webgpu'});
      const identityCpu = await identity.copyTo('wasm');
      const rangeCpu = await range.copyTo('wasm');
      const outputs = await model.run([identityCpu, rangeCpu]);
      expect(outputs.length).toBe(1);
      const sum = await addTensors(identity, range);
      expect(await outputs[0].data()).toEqual(sum);
      outputs[0].delete();
      model.delete();
      identityCpu.delete();
      rangeCpu.delete();
    });

    it('copies webgpu inputs to wasm when running a wasm model', async () => {
      const model = await loadAndCompile(
          '/testdata/multi_signature_model.tflite', {accelerator: 'wasm'});
      const identityWebGpu = await identity.copyTo('webgpu');
      const rangeWebGpu = await range.copyTo('webgpu');
      const outputs = await model.run([identityWebGpu, rangeWebGpu]);
      expect(outputs.length).toBe(1);
      const sum = await addTensors(identity, range);
      expect(await outputs[0].data()).toEqual(sum);
      outputs[0].delete();
      model.delete();
      identityWebGpu.delete();
      rangeWebGpu.delete();
    });

    for (const accelerator of ['wasm', 'webgpu'] as const) {
      describe(accelerator, () => {
        let mobilenetModel: CompiledModel;
        let multiSignatureModel: CompiledModel;
        let mixedInputModel: CompiledModel;

        beforeAll(async () => {
          mobilenetModel = await loadAndCompile(
              '/testdata/torchvision_mobilenet_v2.tflite', {accelerator});
          multiSignatureModel = await loadAndCompile(
              '/testdata/multi_signature_model.tflite', {accelerator});
          mixedInputModel = await loadAndCompile(
              '/testdata/mixed_input_model.tflite', {accelerator});
        });

        afterAll(() => {
          mobilenetModel.delete();
          multiSignatureModel.delete();
          mixedInputModel.delete();
        });

        it(`model.options.accelerator is ${accelerator}`, () => {
          expect(mobilenetModel.options.accelerator).toBe(accelerator);
          expect(multiSignatureModel.options.accelerator).toBe(accelerator);
          expect(mixedInputModel.options.accelerator).toBe(accelerator);
        });

        it('runs multiple signatures of a model', async () => {
          // "add" signature
          const sum = await addTensors(identity, range);
          const addOutputs =
              await multiSignatureModel.run('add', {'a': identity, 'b': range});
          expect(Object.keys(addOutputs)).toEqual(['output']);
          const output = addOutputs['output'];
          expect(await output.data()).toEqual(sum);
          output.delete();

          // "sub" signature
          const diff = await subTensors(identity, range);
          const subOutputs =
              await multiSignatureModel.run('sub', {'a': identity, 'b': range});
          expect(Object.keys(subOutputs)).toEqual(['output']);
          const subOutput = subOutputs['output'];
          expect(await subOutput.data()).toEqual(diff);
          subOutput.delete();

          // "mul" signature
          const product = await mulTensors(identity, range);
          const mulOutputs =
              await multiSignatureModel.run('mul', {'a': identity, 'b': range});
          expect(Object.keys(mulOutputs)).toEqual(['output']);
          const mulOutput = mulOutputs['output'];
          expect(await mulOutput.data()).toEqual(product);
          mulOutput.delete();
        });

        it('runs a model multiple times', async () => {
          const fakeInput =
              await (new Tensor(new Float32Array(1 * 3 * 224 * 224), [
                1, 3, 224, 224
              ])).moveTo(accelerator);

          const outputPromises = [];
          for (let i = 0; i < 10; ++i) {
            // The model should not crash when run multiple times.
            outputPromises.push(mobilenetModel.run({'args_0': fakeInput}));
          }
          const outputs = await Promise.all(outputPromises);
          const outputsData = await Promise.all(
              outputs.map(output => output['output_0'].data()));

          // All the outputs should be the same.
          for (let i = 1; i < outputsData.length; ++i) {
            expect(outputsData[i]).toEqual(outputsData[0]);
          }
          fakeInput.delete();
          for (const output of outputs) {
            output['output_0'].delete();
          }
        });

        it('runs a model with mixed input types', async () => {
          const int32InputData = new Int32Array(10);
          for (let i = 0; i < 10; i++) int32InputData[i] = i;
          const int32Input =
              await (new Tensor(int32InputData, [1, 10])).moveTo(accelerator);

          const float32InputData = new Float32Array(10);
          for (let i = 0; i < 10; i++) float32InputData[i] = i / 10;
          const float32Input =
              await (new Tensor(float32InputData, [1, 10])).moveTo(accelerator);

          const outputs = await mixedInputModel.run({
            'int_input': int32Input,
            'float_input': float32Input,
          });

          const outputData = await outputs['Identity'].data();
          const expectedOutputData = new Float32Array(10);
          for (let i = 0; i < 10; i++) {
            expectedOutputData[i] =
                (int32InputData[i] + float32InputData[i]) * 2;
          }
          expect(outputData).toEqual(expectedOutputData);
          int32Input.delete();
          float32Input.delete();
          outputs['Identity'].delete();
        });

        it('`run(Tensor)` returns `Tensor[]`', async () => {
          const fakeInput =
              await (new Tensor(new Float32Array(1 * 3 * 224 * 224), [
                1, 3, 224, 224
              ])).moveTo(accelerator);

          const outputs = await mobilenetModel.run(fakeInput);
          const expectedOutputs =
              await mobilenetModel.run({'args_0': fakeInput});

          expect(outputs.length).toBe(1);
          expect(outputs[0]).toBeInstanceOf(Tensor);
          expect(await outputs[0].data())
              .toEqual(await expectedOutputs['output_0'].data());
          fakeInput.delete();
          outputs[0].delete();
          expectedOutputs['output_0'].delete();
        });

        it('`run([Tensor, ...])` returns `Tensor[]`', async () => {
          const outputs = await multiSignatureModel.run([identity, range]);
          expect(outputs.length).toBe(1);
          const sum = await addTensors(identity, range);
          expect(outputs[0]).toBeInstanceOf(Tensor);
          expect(await outputs[0].data()).toEqual(sum);
          outputs[0].delete();
        });

        it('`run({\'input\': Tensor, ...})` returns `{\'output\': Tensor, ...}`',
           async () => {
             const outputs =
                 await multiSignatureModel.run({'a': identity, 'b': range});
             const sum = await addTensors(identity, range);
             expect(await outputs['output'].data()).toEqual(sum);
             expect(outputs['output']).toBeInstanceOf(Tensor);
             outputs['output'].delete();
           });

        it('`run(\'signature\', Tensor)` returns `Tensor[]`', async () => {
          const fakeInput =
              await (new Tensor(new Float32Array(1 * 3 * 224 * 224), [
                1, 3, 224, 224
              ])).moveTo(accelerator);
          const outputs =
              await mobilenetModel.run('serving_default', fakeInput);
          const expectedOutputs =
              await mobilenetModel.run({'args_0': fakeInput});
          expect(outputs.length).toBe(1);
          expect(await outputs[0].data())
              .toEqual(await expectedOutputs['output_0'].data());
          fakeInput.delete();
          outputs[0].delete();
          expectedOutputs['output_0'].delete();
        });

        it('`run(\'signature\', [Tensor, ...])` returns `Tensor[]`',
           async () => {
             const outputs =
                 await multiSignatureModel.run('add', [identity, range]);
             expect(outputs.length).toBe(1);
             const sum = await addTensors(identity, range);
             expect(outputs[0]).toBeInstanceOf(Tensor);
             expect(await outputs[0].data()).toEqual(sum);
             outputs[0].delete();
           });

        describe('custom environments', () => {
          let customEnv: Environment;
          let modelWithCustomEnv: CompiledModel;
          let identityCustom: Tensor;
          let rangeCustom: Tensor;

          beforeEach(async () => {
            customEnv = new Environment({webGpuDevice: null});
            modelWithCustomEnv = await loadAndCompile(
                '/testdata/multi_signature_model.tflite',
                {environment: customEnv});
            identityCustom =
                new Tensor(await identity.data(), [10, 10], customEnv);
            rangeCustom = new Tensor(await range.data(), [10, 10], customEnv);
          });

          afterEach(() => {
            identityCustom.delete();
            rangeCustom.delete();
            modelWithCustomEnv.delete();
            customEnv.delete();
          });

          it('model.options.environment is the custom environment', () => {
            expect(modelWithCustomEnv.options.environment).toBe(customEnv);
          });

          it('returned tensors share the same environment as the model',
             async () => {
               const outputs =
                   await modelWithCustomEnv.run([identityCustom, rangeCustom]);
               expect(outputs[0].environment).toBe(customEnv);
               expect(outputs[0].environment)
                   .not.toBe(liteRt.getDefaultEnvironment());
               outputs[0].delete();
             });

          it('returned tensors share the same environment as the signature',
             async () => {
               const outputs = await modelWithCustomEnv.signatures['add'].run(
                   [identityCustom, rangeCustom]);
               expect(outputs[0].environment).toBe(customEnv);
               expect(outputs[0].environment)
                   .not.toBe(liteRt.getDefaultEnvironment());
               outputs[0].delete();
             });
        });

        it('`run([Tensor])` throws if the model expects more tensors',
           async () => {
             await expectAsync(multiSignatureModel.run([identity]))
                 .toBeRejectedWithError(/called with 1.*expects 2/);
           });

        it('throws an error if no input is provided', async () => {
          // TS compiler will prevent this, but JS may call it so test it
          // anyway.
          // tslint:disable-next-line:no-any
          await expectAsync((mobilenetModel as any).run('serving_default'))
              .toBeRejectedWithError(
                  /No input provided for signature serving_default/);
        });

        it('throws an error if the tensor is of the wrong type', async () => {
          const fakeInput =
              new Tensor(new Int32Array(1 * 3 * 224 * 224), [1, 3, 224, 224]);
          await expectAsync(mobilenetModel.run({'args_0': fakeInput}))
              .toBeRejectedWithError(
                  'TensorBuffer ranked tensor type int32[1, 3, 224, 224] does not match expected ranked tensor type float32[1, 3, 224, 224]');
          fakeInput.delete();
        });

        it('throws an error if the tensor is of the wrong shape', async () => {
          const fakeInput =
              new Tensor(new Float32Array(1 * 3 * 224 * 225), [1, 3, 224, 225]);
          await expectAsync(mobilenetModel.run({'args_0': fakeInput}))
              .toBeRejectedWithError(
                  'TensorBuffer ranked tensor type float32[1, 3, 224, 225] does not match expected ranked tensor type float32[1, 3, 224, 224]');
          fakeInput.delete();
        });

        it('throws an error if the signature does not exist', async () => {
          await expectAsync(multiSignatureModel.run('bad_signature', [
            identity, range
          ])).toBeRejectedWithError(/No signature named bad_signature/);
        });

        it('throws an error if the signature does not have all the array inputs',
           async () => {
             await expectAsync(multiSignatureModel.run('add', [identity]))
                 .toBeRejectedWithError(/called with 1.*expects 2/);
           });

        it('throws an error if the signature does not have all the object inputs',
           async () => {
             await expectAsync(multiSignatureModel.run('add', {'a': identity}))
                 .toBeRejectedWithError(
                     /called with input record that is missing input b/);
           });

        it('throws an error if the model has been deleted', async () => {
          const deletableModel = await loadAndCompile(
              '/testdata/multi_signature_model.tflite', {accelerator});
          deletableModel.delete();
          await expectAsync(deletableModel.run([identity, range]))
              .toBeRejectedWithError(
                  Error, /CompiledModel is deleted and cannot be used./);
        });

        it('throws an error if a signature\'s model has been deleted', async () => {
          const deletableModel = await loadAndCompile(
              '/testdata/multi_signature_model.tflite', {accelerator});
          const signature = deletableModel.signatures['add'];
          deletableModel.delete();
          await expectAsync(signature.run([identity, range]))
              .toBeRejectedWithError(
                  Error,
                  /CompiledModelSignatureRunner is deleted and cannot be used./);
        });

        it('supports 1D, 2D, 3D, and 4D input tensors', async () => {
          const model = await loadAndCompile(
              '/testdata/add_1d_2d_3d_4d.tflite', {accelerator});
          const x = new Tensor(new Float32Array(4).fill(1.0), [4]);

          const y = new Tensor(new Float32Array(12).fill(1.0), [3, 4]);
          const z = new Tensor(new Float32Array(24).fill(1.0), [2, 3, 4]);
          const w = new Tensor(new Float32Array(24).fill(1.0), [1, 2, 3, 4]);
          const inputs = {'x': x, 'y': y, 'z': z, 'w': w};

          const outputs = await model.run(inputs);
          expect(await outputs['Identity'].data())
              .toEqual(new Float32Array(24).fill(4.0));

          x.delete();
          y.delete();
          z.delete();
          w.delete();
          outputs['Identity'].delete();
          model.delete();
        });

        it('supports 1D tensors with last dim not divisible by 4', async () => {
          const model =
              await loadAndCompile('/testdata/add_c1_c7.tflite', {accelerator});
          const x = new Tensor(new Float32Array([1.0]), [1]);
          const y = new Tensor(new Float32Array(7).fill(1.0), [7]);
          const inputs = {'x': x, 'y': y};

          const outputs = await model.run(inputs);
          expect(await outputs['Identity'].data())
              .toEqual(new Float32Array(7).fill(2.0));
          x.delete();
          y.delete();
          outputs['Identity'].delete();
          model.delete();
        });

        it('supports 2D tensors with last dim not divisible by 4', async () => {
          const model =
              await loadAndCompile('/testdata/add_10x10.tflite', {accelerator});

          const identityData = new Float32Array(100);
          for (let i = 0; i < 10; i++) {
            for (let j = 0; j < 10; j++) {
              identityData[i * 10 + j] = 1.0;
            }
          }
          const a = new Tensor(identityData, [10, 10]);

          const rangeData = new Float32Array(100);
          for (let i = 0; i < 100; i++) {
            rangeData[i] = i;
          }
          const b = new Tensor(rangeData, [10, 10]);

          const outputs = await model.run({'a': a, 'b': b});
          const outputData = await outputs['Identity'].data();

          const expectedData = new Float32Array(100);
          for (let i = 0; i < 100; i++) {
            expectedData[i] = identityData[i] + rangeData[i];
          }
          expect(outputData).toEqual(expectedData);
          a.delete();
          b.delete();
          outputs['Identity'].delete();
          model.delete();
        });
      });
    }
  });

  describe('delegate compatibility', () => {
    let model: CompiledModel;
    let a: Tensor;
    let b: Tensor;
    let expectedOutput: Float32Array;

    beforeAll(async () => {
      await resetLiteRt();
      model = await loadAndCompile(
          '/testdata/delegate_compatibility_test.tflite',
          {accelerator: 'webgpu'});

      const aData = new Float32Array(100).fill(0);
      for (let i = 0; i < 10; ++i) aData[i * 10 + i] = 1;
      a = new Tensor(aData, [10, 10]);

      const bData = new Float32Array(100);
      for (let i = 0; i < 100; ++i) bData[i] = i;
      b = new Tensor(bData, [10, 10]);
      expectedOutput = bData;
    });

    afterAll(() => {
      model.delete();
      a.delete();
      b.delete();
    });

    it('loads the model', async () => {
      expect(model).toBeDefined();
    });

    describe('matmul', () => {
      it('works with 10x10 inputs', async () => {
        const outputs = await model.run('matmul_10x10', {
          'a': a,
          'b': b,
        });
        expect(await outputs['output'].data()).toEqual(expectedOutput);
        outputs['output'].delete();
      });

      it('works with 1x10x10 inputs', async () => {
        const a1x10x10 = new Tensor(await a.data(), [1, 10, 10]);
        const b1x10x10 = new Tensor(await b.data(), [1, 10, 10]);
        const outputs = await model.run('matmul_1x10x10', {
          'a': a1x10x10,
          'b': b1x10x10,
        });
        expect(await outputs['output'].data()).toEqual(expectedOutput);
        a1x10x10.delete();
        b1x10x10.delete();
        outputs['output'].delete();
      });

      it('works with 1x1x10x10 inputs', async () => {
        const a1x1x10x10 = new Tensor(await a.data(), [1, 1, 10, 10]);
        const b1x1x10x10 = new Tensor(await b.data(), [1, 1, 10, 10]);
        const outputs = await model.run('matmul_1x1x10x10', {
          'a': a1x1x10x10,
          'b': b1x1x10x10,
        });
        expect(await outputs['output'].data()).toEqual(expectedOutput);
        a1x1x10x10.delete();
        b1x1x10x10.delete();
        outputs['output'].delete();
      });
    });
  });

  describe('fromPixels / imageToTensor and tensorToImageData', () => {
      beforeAll(async () => {
        await resetLiteRt(true, {threads: false});
      });

      function createTestImageData(width: number, height: number): ImageData {
        const rgba = new Uint8ClampedArray(width * height * 4);
        for (let y = 0; y < height; ++y) {
          for (let x = 0; x < width; ++x) {
            const idx = (y * width + x) * 4;
            rgba[idx] = (x * 53 + y * 19 + 10) & 0xff;
            rgba[idx + 1] = (x * 31 + y * 71 + 40) & 0xff;
            rgba[idx + 2] = (x * 97 + y * 13 + 80) & 0xff;
            rgba[idx + 3] = 255;
          }
        }
        return new ImageData(rgba, width, height);
      }

      function createTestCanvas(
        imageData: ImageData,
      ): HTMLCanvasElement {
        const canvas = document.createElement('canvas');
        canvas.width = imageData.width;
        canvas.height = imageData.height;
        const ctx = canvas.getContext('2d')!;
        ctx.putImageData(imageData, 0, 0);
        return canvas;
      }

      for (const accelerator of ['wasm', 'webgpu'] as const) {
        it(`ingests ImageData, HTMLCanvasElement, OffscreenCanvas, and ImageBitmap into uint8 RGB/RGBA on ${accelerator}`, async () => {
          // Use 3x3 so 3x3x3 = 27 bytes (non-multiple of 4) tests uint8 3-ch packing.
          const imgData = createTestImageData(3, 3);
          const canvas = createTestCanvas(imgData);
          const offscreen = new OffscreenCanvas(3, 3);
          offscreen.getContext('2d')!.putImageData(imgData, 0, 0);
          const bitmap = await createImageBitmap(imgData);

          const expectedRgb: number[] = [];
          const expectedRgba: number[] = [];
          for (let i = 0; i < 9; ++i) {
            expectedRgb.push(
              imgData.data[i * 4],
              imgData.data[i * 4 + 1],
              imgData.data[i * 4 + 2],
            );
            expectedRgba.push(
              imgData.data[i * 4],
              imgData.data[i * 4 + 1],
              imgData.data[i * 4 + 2],
              imgData.data[i * 4 + 3],
            );
          }

          for (const src of [imgData, canvas, offscreen, bitmap]) {
            const rgbTensor = fromPixels(src, {
              accelerator,
              numChannels: 3,
              dtype: 'uint8',
            });
            expect(rgbTensor.accelerator).toBe(accelerator);
            expect(rgbTensor.dtype).toBe('uint8');
            expect(rgbTensor.shape).toEqual([3, 3, 3]);
            expect(Array.from(await rgbTensor.data())).toEqual(expectedRgb);
            rgbTensor.delete();

            const rgbaTensor = Tensor.fromPixels(src, {
              accelerator,
              channels: 'rgba',
              dtype: 'uint8',
            });
            expect(rgbaTensor.accelerator).toBe(accelerator);
            expect(rgbaTensor.dtype).toBe('uint8');
            expect(rgbaTensor.shape).toEqual([3, 3, 4]);
            expect(Array.from(await rgbaTensor.data())).toEqual(expectedRgba);
            rgbaTensor.delete();
          }
          bitmap.close();
        });

        it(`supports float32 (0..255 and normalized 0..1), expandBatch, and flipY on ${accelerator}`, async () => {
          const imgData = createTestImageData(2, 3);
          const canvas = createTestCanvas(imgData);

          const f32Tensor = imageToTensor(canvas, {
            accelerator,
            dtype: 'float32',
            numChannels: 3,
            expandBatch: true,
            flipY: true,
          });
          expect(f32Tensor.accelerator).toBe(accelerator);
          expect(f32Tensor.dtype).toBe('float32');
          expect(f32Tensor.shape).toEqual([1, 3, 2, 3]);

          const expectedFlipped: number[] = [];
          for (let y = 2; y >= 0; --y) {
            for (let x = 0; x < 2; ++x) {
              const base = (y * 2 + x) * 4;
              expectedFlipped.push(
                imgData.data[base],
                imgData.data[base + 1],
                imgData.data[base + 2],
              );
            }
          }
          const actual = Array.from(await f32Tensor.data());
          expect(actual).toEqual(expectedFlipped);
          f32Tensor.delete();

          const normTensor = fromPixels(canvas, {
            accelerator,
            dtype: 'float32',
            normalize: true,
            numChannels: 3,
          });
          const normData = Array.from(await normTensor.data());
          for (let i = 0; i < 6; ++i) {
            for (let c = 0; c < 3; ++c) {
              expect(normData[i * 3 + c]).toBeCloseTo(
                imgData.data[i * 4 + c] / 255.0,
                5,
              );
            }
          }
          normTensor.delete();
        });

        it(`supports resizeTo with nearest and bilinear interpolation on ${accelerator}`, async () => {
          const imgData = createTestImageData(4, 4);
          const canvas = createTestCanvas(imgData);

          const nearestGpuOrWasm = fromPixels(canvas, {
            accelerator,
            dtype: 'float32',
            resizeTo: [2, 2],
            interpolation: 'nearest',
          });
          const nearestRef = fromPixels(imgData, {
            accelerator: 'wasm',
            dtype: 'float32',
            resizeTo: [2, 2],
            interpolation: 'nearest',
          });
          expect(nearestGpuOrWasm.shape).toEqual([2, 2, 3]);
          expect(Array.from(await nearestGpuOrWasm.data())).toEqual(
            Array.from(await nearestRef.data()),
          );
          nearestGpuOrWasm.delete();
          nearestRef.delete();

          const bilinearOut = fromPixels(canvas, {
            accelerator,
            dtype: 'float32',
            resizeTo: {height: 3, width: 3},
            interpolation: 'bilinear',
          });
          const bilinearRef = fromPixels(imgData, {
            accelerator: 'wasm',
            dtype: 'float32',
            resizeTo: {height: 3, width: 3},
            interpolation: 'bilinear',
          });
          expect(bilinearOut.shape).toEqual([3, 3, 3]);
          const actualBilinear = Array.from(await bilinearOut.data()).map(
            Number,
          );
          const expectedBilinear = Array.from(await bilinearRef.data()).map(
            Number,
          );
          for (let i = 0; i < actualBilinear.length; ++i) {
            expect(actualBilinear[i]).toBeCloseTo(expectedBilinear[i], 3);
          }
          bilinearOut.delete();
          bilinearRef.delete();
        });

        it(`feeds ingested Tensor directly into an AuthoredModel and converts back via tensorToImageData / renderTensorToCanvas on ${accelerator}`, async () => {
          const imgData = createTestImageData(4, 4);
          const canvas = createTestCanvas(imgData);

          const gpuOrWasmInput = fromPixels(canvas, {
            accelerator,
            dtype: 'float32',
            numChannels: 3,
            expandBatch: true,
          });
          expect(gpuOrWasmInput.accelerator).toBe(accelerator);

          const identityModel = author(
            (x: Tensor) => x.identity(),
            {accelerator},
          );
          const warped = await identityModel.run(gpuOrWasmInput);
          expect(warped.accelerator).toBe(accelerator);
          expect(warped.shape).toEqual([1, 4, 4, 3]);

          const outImageData = await warped.toImageData({scale255: false});
          expect(outImageData.width).toBe(4);
          expect(outImageData.height).toBe(4);
          expect(Array.from(outImageData.data)).toEqual(
            Array.from(imgData.data),
          );

          const dstCanvas = document.createElement('canvas');
          await renderTensorToCanvas(warped, dstCanvas, {scale255: false});
          expect(dstCanvas.width).toBe(4);
          expect(dstCanvas.height).toBe(4);
          const readBack = dstCanvas
            .getContext('2d')!
            .getImageData(0, 0, 4, 4);
          expect(Array.from(readBack.data)).toEqual(Array.from(imgData.data));

          gpuOrWasmInput.delete();
          warped.delete();
          identityModel.delete();
        });

        it(`supports in-place tensor.updateData and batched readAll on ${accelerator}`, async () => {
          const base = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4]),
            [2, 2],
          );
          const t =
            accelerator === 'webgpu' ? await base.moveTo('webgpu') : base;

          const model = author(
            (x: Tensor) => [x.add(10), x.mul(2), x.cast('int32')],
            {accelerator},
          );

          const [outAdd1, outMul1, outInt1] = await model.run(t);
          const [arrAdd1, arrMul1, arrInt1] = await readAll([
            outAdd1,
            outMul1,
            outInt1,
          ]);
          expect(Array.from(arrAdd1)).toEqual([11, 12, 13, 14]);
          expect(Array.from(arrMul1)).toEqual([2, 4, 6, 8]);
          expect(Array.from(arrInt1)).toEqual([1, 2, 3, 4]);
          outAdd1.delete();
          outMul1.delete();
          outInt1.delete();

          // Update t in-place without reallocating GPUBuffer / LiteRtTensorHandle.
          t.updateData(new Float32Array([5, 6, 7, 8]));
          const [outAdd2, outMul2, outInt2] = await model.run(t);
          const [arrAdd2, arrMul2, arrInt2] = await Tensor.readAll([
            outAdd2,
            outMul2,
            outInt2,
          ]);
          expect(Array.from(arrAdd2)).toEqual([15, 16, 17, 18]);
          expect(Array.from(arrMul2)).toEqual([10, 12, 14, 16]);
          expect(Array.from(arrInt2)).toEqual([5, 6, 7, 8]);
          outAdd2.delete();
          outMul2.delete();
          outInt2.delete();

          if (accelerator === 'webgpu') {
            // If command encoding throws synchronously, readAll must still
            // release the cached staging buffer so subsequent calls reuse it.
            const device = t.environment!.webGpuDevice!;
            const encoderSpy = spyOn(
              device,
              'createCommandEncoder',
            ).and.throwError('simulated encoder error');
            await expectAsync(readAll([t])).toBeRejectedWithError(
              /simulated encoder error/,
            );
            encoderSpy.and.callThrough();

            const createBufferSpy = spyOn(device, 'createBuffer').and.callThrough();
            const [arrRecovered] = await readAll([t]);
            expect(Array.from(arrRecovered)).toEqual([5, 6, 7, 8]);
            expect(createBufferSpy).not.toHaveBeenCalled();
          }

          t.delete();
          model.delete();
        });
        it(`validates dtype compatibility in updateData on ${accelerator}`, async () => {
          const baseF32 = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4]),
            [2, 2],
          );
          const f32 =
            accelerator === 'webgpu' ? await baseF32.moveTo('webgpu') : baseF32;
          expect(() => f32.updateData(new Int32Array([1, 2, 3, 4]))).toThrowError(
            /not compatible with tensor dtype 'float32'/,
          );
          f32.delete();

          const baseU8 = Tensor.fromTypedArray(
            new Uint8Array([1, 2, 3, 4]),
            [2, 2],
          );
          const u8 =
            accelerator === 'webgpu' ? await baseU8.moveTo('webgpu') : baseU8;
          u8.updateData(new Uint8ClampedArray([10, 20, 30, 40]));
          expect(Array.from(await u8.data())).toEqual([10, 20, 30, 40]);
          expect(() => u8.updateData(new Int8Array([1, 2, 3, 4]))).toThrowError(
            /not compatible with tensor dtype 'uint8'/,
          );
          u8.delete();
        });

        it(`validates raw pixel channel count and buffer length in fromPixels on ${accelerator}`, () => {
          expect(() =>
            fromPixels(
              {
                data: new Uint8Array(2 * 2 * 2),
                width: 2,
                height: 2,
                channels: 2 as unknown as 3 | 4,
              },
              {accelerator},
            ),
          ).toThrowError(/raw input channels must be 3 or 4/);

          expect(() =>
            fromPixels(
              {
                data: new Uint8Array(2 * 2 * 4 - 1),
                width: 2,
                height: 2,
                channels: 4,
              },
              {accelerator},
            ),
          ).toThrowError(/smaller than 2x2x4/);

          expect(() =>
            fromPixels(
              {
                data: new Uint8Array(2 * 2 * 3 - 1),
                width: 2,
                height: 2,
                channels: 3,
              },
              {accelerator},
            ),
          ).toThrowError(/smaller than 2x2x3/);
        });

        it(`supports updateData on non-4-byte-aligned and 0-element tensors and readAll on 0-element tensors on ${accelerator}`, async () => {
          // 3x3x3 uint8 = 27 bytes (not a multiple of 4; WebGPU buffer is 28 bytes).
          const imgData = createTestImageData(3, 3);
          const unaligned = fromPixels(imgData, {
            accelerator,
            numChannels: 3,
            dtype: 'uint8',
          });
          const updatedBytes = new Uint8Array(27);
          for (let i = 0; i < 27; ++i) {
            updatedBytes[i] = (i * 7 + 3) & 0xff;
          }
          unaligned.updateData(updatedBytes);
          expect(Array.from(await unaligned.data())).toEqual(
            Array.from(updatedBytes),
          );
          const [batchedUnaligned] = await readAll([unaligned]);
          expect(Array.from(batchedUnaligned)).toEqual(
            Array.from(updatedBytes),
          );
          unaligned.delete();

          // 0-element tensor: updateData and readAll short-circuit cleanly.
          const baseEmpty = Tensor.fromTypedArray(new Float32Array(0), [0]);
          const empty =
            accelerator === 'webgpu'
              ? await baseEmpty.moveTo('webgpu')
              : baseEmpty;
          empty.updateData(new Float32Array(0));
          const [emptyRead] = await readAll([empty]);
          expect(emptyRead instanceof Float32Array).toBeTrue();
          expect(emptyRead.length).toBe(0);
          empty.delete();
        });

        it(`supports Float32Array and 3-channel RawPixelData in fromPixels on ${accelerator}`, async () => {
          const rgbU8 = new Uint8Array([
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
          ]);
          const u8FromRgb3 = fromPixels(
            {data: rgbU8, width: 2, height: 2, channels: 3},
            {accelerator, numChannels: 3, dtype: 'uint8'},
          );
          expect(u8FromRgb3.shape).toEqual([2, 2, 3]);
          expect(Array.from(await u8FromRgb3.data())).toEqual(
            Array.from(rgbU8),
          );
          u8FromRgb3.delete();

          const rgbaFromRgb3 = fromPixels(
            {data: rgbU8, width: 2, height: 2, channels: 3},
            {accelerator, numChannels: 4, dtype: 'uint8'},
          );
          expect(rgbaFromRgb3.shape).toEqual([2, 2, 4]);
          expect(Array.from(await rgbaFromRgb3.data())).toEqual([
            10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120,
            255,
          ]);
          rgbaFromRgb3.delete();

          const rgbF32 = new Float32Array([
            12.5, 25.5, 50.0, 100.25, 150.75, 200.0, 255.0, 0.0, 64.5, 128.0,
            192.5, 240.0,
          ]);
          const f32FromRaw = fromPixels(
            {data: rgbF32, width: 2, height: 2, channels: 3},
            {accelerator, numChannels: 3, dtype: 'float32'},
          );
          expect(f32FromRaw.accelerator).toBe(accelerator);
          expect(f32FromRaw.shape).toEqual([2, 2, 3]);
          expect(Array.from(await f32FromRaw.data())).toEqual(
            Array.from(rgbF32),
          );
          f32FromRaw.delete();

          const u8FromRawF32 = fromPixels(
            {data: rgbF32, width: 2, height: 2, channels: 3},
            {accelerator, numChannels: 3, dtype: 'uint8'},
          );
          expect(u8FromRawF32.accelerator).toBe(accelerator);
          expect(Array.from(await u8FromRawF32.data())).toEqual(
            Array.from(rgbF32).map((v) =>
              Math.min(255, Math.max(0, Math.floor(v + 0.5))),
            ),
          );
          u8FromRawF32.delete();
        });

        it(`supports resizeTo with uint8 and flipY on ${accelerator}`, async () => {
          const imgData = createTestImageData(4, 4);
          const canvas = createTestCanvas(imgData);

          for (const interpolation of ['nearest', 'bilinear'] as const) {
            const out = fromPixels(canvas, {
              accelerator,
              dtype: 'uint8',
              numChannels: 3,
              resizeTo: [3, 3],
              interpolation,
              flipY: true,
            });
            const ref = fromPixels(imgData, {
              accelerator: 'wasm',
              dtype: 'uint8',
              numChannels: 3,
              resizeTo: [3, 3],
              interpolation,
              flipY: true,
            });
            expect(out.shape).toEqual([3, 3, 3]);
            expect(out.dtype).toBe('uint8');
            const actual = Array.from(await out.data()).map(Number);
            const expected = Array.from(await ref.data()).map(Number);
            for (let i = 0; i < actual.length; ++i) {
              if (interpolation === 'nearest') {
                expect(actual[i]).toBe(expected[i]);
              } else {
                expect(Math.abs(actual[i] - expected[i])).toBeLessThanOrEqual(
                  1,
                );
              }
            }
            out.delete();
            ref.delete();
          }
        });

        it(`supports concurrent readAll calls on ${accelerator}`, async () => {
          const baseA = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4]),
            [4],
          );
          const baseB = Tensor.fromTypedArray(
            new Float32Array([10, 20, 30, 40, 50, 60]),
            [6],
          );
          const tA =
            accelerator === 'webgpu' ? await baseA.moveTo('webgpu') : baseA;
          const tB =
            accelerator === 'webgpu' ? await baseB.moveTo('webgpu') : baseB;

          const [[resA], [resB]] = await Promise.all([
            readAll([tA]),
            readAll([tB]),
          ]);
          expect(Array.from(resA)).toEqual([1, 2, 3, 4]);
          expect(Array.from(resB)).toEqual([10, 20, 30, 40, 50, 60]);
          tA.delete();
          tB.delete();
        });

        it(`validates safe-integer dimensions, accelerator, and tensorToImageData shape on ${accelerator}`, async () => {
          expect(() =>
            fromPixels(
              {
                data: new Uint8Array(16),
                width: 1e10,
                height: 1e-10,
                channels: 4,
              },
              {accelerator},
            ),
          ).toThrowError(/positive safe integers/);

          expect(() =>
            fromPixels(
              {
                data: new Uint8Array(16),
                width: 2.5,
                height: 2,
                channels: 4,
              },
              {accelerator},
            ),
          ).toThrowError(/positive safe integers/);

          const imgData = createTestImageData(2, 2);
          expect(() =>
            fromPixels(imgData, {
              accelerator,
              resizeTo: [1.5, 2],
            }),
          ).toThrowError(/positive safe integers/);

          expect(() =>
            fromPixels(imgData, {
              accelerator,
              resizeTo: [1e9, 1e9],
            }),
          ).toThrowError(/exceeds safe integer limits/);

          expect(() =>
            fromPixels(imgData, {
              accelerator: 'webgl' as unknown as 'wasm',
            }),
          ).toThrowError(/accelerator must be 'webgpu' or 'wasm'/);

          // tensorToImageData must validate shape/channels before reading back.
          const baseInvalid = Tensor.fromTypedArray(
            new Float32Array([1, 2, 3, 4]),
            [2, 2],
          );
          const invalid =
            accelerator === 'webgpu'
              ? await baseInvalid.moveTo('webgpu')
              : baseInvalid;
          const dataSpy = spyOn(invalid, 'data').and.callThrough();
          await expectAsync(invalid.toImageData()).toBeRejectedWithError(
            /expected tensor of shape \[H, W, C\] or \[1, H, W, C\]/,
          );
          expect(dataSpy).not.toHaveBeenCalled();
          invalid.delete();
        });

        if (accelerator === 'webgpu') {
          it('re-inserts evicted output buffer pool buckets and resets transfer canvas on upload error', async () => {
            const makeCanvas = (w: number, h: number) => {
              const c = document.createElement('canvas');
              c.width = w;
              c.height = h;
              const ctx = c.getContext('2d')!;
              ctx.fillStyle = 'rgb(12, 34, 56)';
              ctx.fillRect(0, 0, w, h);
              return c;
            };

            const device = liteRt.getDefaultEnvironment().webGpuDevice!;
            const createBufferSpy = spyOn(
              device,
              'createBuffer',
            ).and.callThrough();

            // Fill outputBufferPool to capacity (8) with non-colliding widths
            // (w=101..108) so bucket S1 (w=101) sits in the oldest slot while
            // keeping tA (also size S1) alive without escaping its buffer via
            // toGpuBuffer(). When tA is deleted, S1's old bucket (tB) must be
            // evicted and deleted from the pool map, and tA's buffer must still
            // be re-inserted under S1 and reused.
            const cS1 = makeCanvas(101, 2);
            const tA = fromPixels(cS1, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            const tABuf = createBufferSpy.calls.mostRecent()
              .returnValue as GPUBuffer;
            const tB = fromPixels(cS1, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            const tBBuf = createBufferSpy.calls.mostRecent()
              .returnValue as GPUBuffer;
            const tBDestroySpy = spyOn(tBBuf, 'destroy').and.callThrough();
            tB.delete();
            for (let w = 102; w <= 108; w++) {
              const tmp = fromPixels(makeCanvas(w, 2), {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              });
              tmp.delete();
            }
            expect(tBDestroySpy).not.toHaveBeenCalled();
            tA.delete();
            expect(tBDestroySpy).toHaveBeenCalledTimes(1);

            createBufferSpy.calls.reset();
            const tReused = fromPixels(cS1, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            expect(createBufferSpy).not.toHaveBeenCalled();
            expect(tReused.toGpuBuffer()).toBe(tABuf);
            tReused.delete();

            // Simulate a cross-origin SecurityError during HTMLImageElement
            // transfer canvas upload and verify the next clean image recovers
            // with a brand-new transfer canvas.
            const cImg = makeCanvas(2, 2);
            const badImg = new Image();
            badImg.src = cImg.toDataURL('image/png');
            await badImg.decode();
            const copySpy = spyOn(
              device.queue,
              'copyExternalImageToTexture',
            ).and.throwError('simulated SecurityError');
            expect(() =>
              fromPixels(badImg, {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              }),
            ).toThrowError(/simulated SecurityError/);
            copySpy.and.callThrough();

            const goodImg = new Image();
            goodImg.src = cImg.toDataURL('image/png');
            await goodImg.decode();
            const tRecovered = fromPixels(goodImg, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            expect(copySpy).toHaveBeenCalledTimes(2);
            expect(copySpy.calls.argsFor(1)[0].source).not.toBe(
              copySpy.calls.argsFor(0)[0].source,
            );
            expect(Array.from(await tRecovered.data()).slice(0, 3)).toEqual([
              12, 34, 56,
            ]);
            tRecovered.delete();
          });

          it('reuses size-keyed source textures, evicts the oldest, and draws loaded images through the transfer canvas', async () => {
            const makeCanvas = (w: number, h: number) => {
              const c = document.createElement('canvas');
              c.width = w;
              c.height = h;
              const ctx = c.getContext('2d')!;
              ctx.fillStyle = 'rgb(12, 34, 56)';
              ctx.fillRect(0, 0, w, h);
              return c;
            };
            const device = liteRt.getDefaultEnvironment().webGpuDevice!;
            const opts = {
              numChannels: 3 as const,
              dtype: 'float32' as const,
              accelerator: 'webgpu' as const,
            };

            // Unique source sizes so earlier specs' cached textures can't
            // satisfy these lookups.
            const createTexSpy = spyOn(device, 'createTexture').and.callThrough();
            const first = makeCanvas(37, 29);
            fromPixels(first, opts).delete();
            fromPixels(makeCanvas(37, 29), opts).delete();
            // Same size: the cached source texture is reused.
            expect(createTexSpy).toHaveBeenCalledTimes(1);
            const firstTex = createTexSpy.calls.mostRecent().returnValue;
            const destroySpy = spyOn(firstTex, 'destroy').and.callThrough();

            // Four more distinct sizes push the cache past its 4-entry cap and
            // evict (and destroy) the oldest texture.
            for (let i = 0; i < 4; i++) {
              fromPixels(makeCanvas(38 + i, 29), opts).delete();
            }
            expect(createTexSpy).toHaveBeenCalledTimes(5);
            expect(destroySpy).toHaveBeenCalledTimes(1);
            fromPixels(first, opts).delete();
            expect(createTexSpy).toHaveBeenCalledTimes(6);

            // A loaded HTMLImageElement is drawn through the 2D transfer
            // canvas, so the GPU copy source is a canvas, not the image.
            const img = new Image();
            img.src = makeCanvas(3, 2).toDataURL('image/png');
            await img.decode();
            const copySpy = spyOn(
              device.queue,
              'copyExternalImageToTexture',
            ).and.callThrough();
            const t = fromPixels(img, opts);
            expect(copySpy).toHaveBeenCalledTimes(1);
            const source = copySpy.calls.argsFor(0)[0].source;
            expect(source).not.toBe(img);
            expect(
              source instanceof HTMLCanvasElement ||
                (typeof OffscreenCanvas !== 'undefined' &&
                  source instanceof OffscreenCanvas),
            ).toBeTrue();
            expect(Array.from(await t.data()).slice(0, 3)).toEqual([12, 34, 56]);
            t.delete();
          });

          it('enforces output buffer pool byte caps, LRU order, and destroys escaped buffers', () => {
            const makeCanvas = (w: number, h: number) => {
              const c = document.createElement('canvas');
              c.width = w;
              c.height = h;
              const ctx = c.getContext('2d')!;
              ctx.fillStyle = 'rgb(12, 34, 56)';
              ctx.fillRect(0, 0, w, h);
              return c;
            };

            const device = liteRt.getDefaultEnvironment().webGpuDevice!;
            const createBufferSpy = spyOn(
              device,
              'createBuffer',
            ).and.callThrough();

            // Per-buffer pooling cap (16 MiB): a >16 MiB buffer is destroyed on
            // delete() rather than pooled.
            const tinyCanvas = makeCanvas(2, 2);
            const tOversized = fromPixels(tinyCanvas, {
              resizeTo: [1400, 1000],
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            const oversizedBuf = createBufferSpy.calls.mostRecent()
              .returnValue as GPUBuffer;
            const oversizedDestroySpy = spyOn(
              oversizedBuf,
              'destroy',
            ).and.callThrough();
            tOversized.delete();
            expect(oversizedDestroySpy).toHaveBeenCalledTimes(1);

            // Per-device byte budget (64 MiB): 4 buffers of ~16.4 MiB fit
            // (~65.6 MiB <= 64 MiB = 67,108,864 B), and releasing a 5th (~82 MB
            // total, count 5 < 8) evicts and destroys the oldest buffer.
            let firstLargeDestroySpy: jasmine.Spy | undefined;
            for (let i = 0; i < 4; i++) {
              const tLarge = fromPixels(tinyCanvas, {
                resizeTo: [1024, 1000 + i],
                numChannels: 4,
                dtype: 'float32',
                accelerator: 'webgpu',
              });
              if (i === 0) {
                const firstBuf = createBufferSpy.calls.mostRecent()
                  .returnValue as GPUBuffer;
                firstLargeDestroySpy = spyOn(
                  firstBuf,
                  'destroy',
                ).and.callThrough();
              }
              tLarge.delete();
            }
            expect(firstLargeDestroySpy!).not.toHaveBeenCalled();
            const tFifthLarge = fromPixels(tinyCanvas, {
              resizeTo: [1024, 1004],
              numChannels: 4,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            tFifthLarge.delete();
            expect(firstLargeDestroySpy!).toHaveBeenCalledTimes(1);

            // Flush the large buffers from the pool with 8 tiny unique sizes.
            for (let w = 141; w <= 148; w++) {
              fromPixels(makeCanvas(w, 2), {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              }).delete();
            }

            // LRU refresh on releaseOutputBuffer: releasing a second buffer
            // into the oldest bucket (w=150) moves it to MRU so the next
            // eviction destroys the second-oldest bucket (w=151) instead.
            const c150 = makeCanvas(150, 2);
            const tLruA = fromPixels(c150, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            const buf150A = createBufferSpy.calls.mostRecent()
              .returnValue as GPUBuffer;
            const buf150ADestroySpy = spyOn(
              buf150A,
              'destroy',
            ).and.callThrough();
            const tLruB = fromPixels(c150, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            tLruA.delete();

            const t151 = fromPixels(makeCanvas(151, 2), {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            const buf151 = createBufferSpy.calls.mostRecent()
              .returnValue as GPUBuffer;
            const buf151DestroySpy = spyOn(
              buf151,
              'destroy',
            ).and.callThrough();
            t151.delete();
            for (let w = 152; w <= 157; w++) {
              fromPixels(makeCanvas(w, 2), {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              }).delete();
            }
            // Pool now has [150(bufA), 151, 152, 153, 154, 155, 156, 157].
            // Acquire 157 so count is 7, then release tLruB (150) to refresh
            // bucket 150 to MRU without evicting.
            const t157 = fromPixels(makeCanvas(157, 2), {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            tLruB.delete();
            expect(buf150ADestroySpy).not.toHaveBeenCalled();
            expect(buf151DestroySpy).not.toHaveBeenCalled();
            // Releasing t157 triggers eviction of the LRU bucket (151, not 150).
            t157.delete();
            expect(buf151DestroySpy).toHaveBeenCalledTimes(1);
            expect(buf150ADestroySpy).not.toHaveBeenCalled();

            // Escaped buffers (handed out via toGpuBuffer()) must be destroyed
            // on delete() instead of returning to outputBufferPool.
            const cEsc = makeCanvas(160, 2);
            const tEsc = fromPixels(cEsc, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            const escBuf = tEsc.toGpuBuffer();
            const escDestroySpy = spyOn(escBuf, 'destroy').and.callThrough();
            tEsc.delete();
            expect(escDestroySpy).toHaveBeenCalledTimes(1);

            createBufferSpy.calls.reset();
            const tAfterEsc = fromPixels(cEsc, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            expect(createBufferSpy).toHaveBeenCalledTimes(1);
            expect(tAfterEsc.toGpuBuffer()).not.toBe(escBuf);
            tAfterEsc.delete();
          });

          it('guards unloaded HTMLImageElement and cleans up output buffers on error paths', () => {
            const makeCanvas = (w: number, h: number) => {
              const c = document.createElement('canvas');
              c.width = w;
              c.height = h;
              const ctx = c.getContext('2d')!;
              ctx.fillStyle = 'rgb(12, 34, 56)';
              ctx.fillRect(0, 0, w, h);
              return c;
            };

            const device = liteRt.getDefaultEnvironment().webGpuDevice!;
            const createBufferSpy = spyOn(
              device,
              'createBuffer',
            ).and.callThrough();

            // Pre-pool a unique 163x2 float32 RGB buffer; a failing
            // device.limits check must throw synchronously without consuming
            // the pooled buffer.
            const c163 = makeCanvas(163, 2);
            fromPixels(c163, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            }).delete();
            createBufferSpy.calls.reset();

            const overMaxTex = device.limits.maxTextureDimension2D + 1;
            expect(() =>
              fromPixels(
                {
                  data: new Uint8Array(overMaxTex * 4),
                  width: overMaxTex,
                  height: 1,
                  channels: 4,
                },
                {
                  resizeTo: [2, 163],
                  numChannels: 3,
                  dtype: 'float32',
                  accelerator: 'webgpu',
                },
              ),
            ).toThrowError(/maxTextureDimension2D/);
            const tStillPooled = fromPixels(c163, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            expect(createBufferSpy).not.toHaveBeenCalled();
            tStillPooled.delete();

            // Synchronous WebGPU error after acquireOutputBuffer destroys
            // outBuffer instead of leaking or re-pooling it.
            const destroySpy = spyOn(
              GPUBuffer.prototype,
              'destroy',
            ).and.callThrough();
            const bindGroupSpy = spyOn(device, 'createBindGroup').and.throwError(
              'simulated createBindGroup error',
            );
            const c161 = makeCanvas(161, 2);
            expect(() =>
              fromPixels(c161, {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              }),
            ).toThrowError(/simulated createBindGroup error/);
            expect(destroySpy).toHaveBeenCalledTimes(1);
            bindGroupSpy.and.callThrough();

            createBufferSpy.calls.reset();
            const tAfterBindErr = fromPixels(c161, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            expect(createBufferSpy).toHaveBeenCalledTimes(1);
            tAfterBindErr.delete();

            // new Tensor(...) error path in fromPixels destroys res.gpuBuffer
            // directly instead of returning it to outputBufferPool.
            destroySpy.calls.reset();
            const importSpy = spyOn(
              liteRt.liteRtWasm.WebGPU,
              'importJsBuffer',
            ).and.throwError('simulated importJsBuffer error');
            const c162 = makeCanvas(162, 2);
            expect(() =>
              fromPixels(c162, {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              }),
            ).toThrowError(/simulated importJsBuffer error/);
            expect(destroySpy).toHaveBeenCalledTimes(1);
            importSpy.and.callThrough();

            createBufferSpy.calls.reset();
            const tAfterTensorErr = fromPixels(c162, {
              numChannels: 3,
              dtype: 'float32',
              accelerator: 'webgpu',
            });
            expect(createBufferSpy).toHaveBeenCalledTimes(1);
            tAfterTensorErr.delete();

            // Unloaded HTMLImageElement with explicit width/height must bypass
            // the 2D transfer-canvas fast path and fail via direct
            // copyExternalImageToTexture instead of producing all zeros.
            const unloadedImg = new Image(4, 4);
            expect(() =>
              fromPixels(unloadedImg, {
                numChannels: 3,
                dtype: 'float32',
                accelerator: 'webgpu',
              }),
            ).toThrow();
          });
        }
      }

      it('alignTo4 uses safe integer math above 2 GiB', () => {
        expect(alignTo4(0)).toBe(4);
        expect(alignTo4(1)).toBe(4);
        expect(alignTo4(27)).toBe(28);
        expect(alignTo4(0x80000001)).toBe(0x80000004);
        expect(() => alignTo4(-1)).toThrowError(/non-negative safe integer/);
        expect(() => alignTo4(1.5)).toThrowError(/non-negative safe integer/);
      });

      it('validates WebGPU buffer usage in updateData/readAll, preserves cache on createBuffer error, and checks device.limits before GPU allocation', async () => {
        const env = liteRt.getDefaultEnvironment();
        const device = env.webGpuDevice!;

        // Missing COPY_DST on updateData.
        const noCopyDstBuf = device.createBuffer({
          size: 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        const noCopyDstTensor = new Tensor(
          noCopyDstBuf,
          [4],
          'float32',
          env,
          () => {
            noCopyDstBuf.destroy();
          },
        );
        expect(() =>
          noCopyDstTensor.updateData(new Float32Array([1, 2, 3, 4])),
        ).toThrowError(/COPY_DST/);
        noCopyDstTensor.delete();

        // Missing COPY_SRC on readAll.
        const noCopySrcBuf = device.createBuffer({
          size: 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        const noCopySrcTensor = new Tensor(
          noCopySrcBuf,
          [4],
          'float32',
          env,
          () => {
            noCopySrcBuf.destroy();
          },
        );
        await expectAsync(readAll([noCopySrcTensor])).toBeRejectedWithError(
          /COPY_SRC/,
        );
        noCopySrcTensor.delete();

        // Growing staging buffer failure must not destroy the previously cached buffer.
        const small = await Tensor.fromTypedArray(
          new Float32Array([1, 2, 3, 4]),
          [4],
        ).moveTo('webgpu');
        expect(Array.from((await readAll([small]))[0])).toEqual([1, 2, 3, 4]);

        const big = await Tensor.fromTypedArray(
          new Float32Array(2048),
          [2048],
        ).moveTo('webgpu');
        const createBufSpy = spyOn(device, 'createBuffer').and.throwError(
          'simulated alloc failure',
        );
        await expectAsync(readAll([big])).toBeRejectedWithError(
          /simulated alloc failure/,
        );
        expect(createBufSpy).toHaveBeenCalled();
        createBufSpy.calls.reset();
        createBufSpy.and.callThrough();
        // Subsequent small readAll still reuses the intact cached buffer.
        expect(Array.from((await readAll([small]))[0])).toEqual([1, 2, 3, 4]);
        expect(createBufSpy).not.toHaveBeenCalled();

        // If stagingBuffer.unmap() throws in finally, releaseStaging must still
        // run so subsequent readAll calls reuse the cached staging buffer.
        let throwUnmapOnce = true;
        const origUnmap = GPUBuffer.prototype.unmap;
        spyOn(GPUBuffer.prototype, 'unmap').and.callFake(function (
          this: GPUBuffer,
        ) {
          if (throwUnmapOnce) {
            throwUnmapOnce = false;
            origUnmap.call(this);
            throw new Error('simulated unmap error');
          }
          return origUnmap.call(this);
        });
        await expectAsync(readAll([small])).toBeRejectedWithError(
          /simulated unmap error/,
        );
        createBufSpy.calls.reset();
        expect(Array.from((await readAll([small]))[0])).toEqual([1, 2, 3, 4]);
        expect(createBufSpy).not.toHaveBeenCalled();

        // cpuTensorToGpuTensor destroys the allocated buffer if writeBuffer throws.
        const cpuT = Tensor.fromTypedArray(new Float32Array([1, 2, 3, 4]), [4]);
        const destroySpy = spyOn(GPUBuffer.prototype, 'destroy').and.callThrough();
        const writeBufSpy = spyOn(device.queue, 'writeBuffer').and.throwError(
          'simulated writeBuffer error',
        );
        await expectAsync(cpuT.copyTo('webgpu')).toBeRejectedWithError(
          /simulated writeBuffer error/,
        );
        expect(destroySpy).toHaveBeenCalled();
        writeBufSpy.and.callThrough();
        cpuT.delete();

        small.delete();
        big.delete();

        // device.limits validation before allocating GPU resources.
        const createTexSpy = spyOn(device, 'createTexture').and.callThrough();
        const overMaxTex = device.limits.maxTextureDimension2D + 1;
        expect(() =>
          fromPixels(
            {
              data: new Uint8Array(overMaxTex * 4),
              width: overMaxTex,
              height: 1,
              channels: 4,
            },
            {accelerator: 'webgpu'},
          ),
        ).toThrowError(/maxTextureDimension2D/);
        expect(createTexSpy).not.toHaveBeenCalled();

        const tinyImg = createTestImageData(2, 2);
        const overDim = Math.ceil(
          Math.sqrt(device.limits.maxStorageBufferBindingSize / 12) + 1,
        );
        expect(() =>
          fromPixels(tinyImg, {
            accelerator: 'webgpu',
            dtype: 'float32',
            numChannels: 3,
            resizeTo: [overDim, overDim],
          }),
        ).toThrowError(/maxStorageBufferBindingSize|maxBufferSize|u32/);
        expect(createTexSpy).not.toHaveBeenCalled();
      });

      it('resets cached CPU 2D canvas after a draw/getImageData SecurityError', async () => {
        const imgData = createTestImageData(2, 2);
        const canvas = createTestCanvas(imgData);

        const proto =
          typeof OffscreenCanvasRenderingContext2D !== 'undefined'
            ? OffscreenCanvasRenderingContext2D.prototype
            : CanvasRenderingContext2D.prototype;
        const seenCanvases: Array<OffscreenCanvas | HTMLCanvasElement> = [];
        let callCount = 0;
        const origGetImageData = proto.getImageData;
        spyOn(proto, 'getImageData').and.callFake(function (
          this: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D,
          sx: number,
          sy: number,
          sw: number,
          sh: number,
        ) {
          seenCanvases.push(this.canvas);
          callCount++;
          if (callCount === 2) {
            throw new DOMException(
              'The canvas has been tainted by cross-origin data.',
              'SecurityError',
            );
          }
          return origGetImageData.call(this, sx, sy, sw, sh);
        });

        // Prime cached CPU canvas.
        const initial = fromPixels(canvas, {accelerator: 'wasm'});
        initial.delete();

        expect(() => fromPixels(canvas, {accelerator: 'wasm'})).toThrowError(
          /tainted/,
        );

        // Subsequent call must recover with a brand-new canvas and match pixels.
        const recovered = fromPixels(canvas, {
          accelerator: 'wasm',
          numChannels: 4,
          dtype: 'uint8',
        });
        expect(seenCanvases.length).toBe(3);
        expect(seenCanvases[0]).toBe(seenCanvases[1]);
        expect(seenCanvases[2]).not.toBe(seenCanvases[0]);
        expect(Array.from(await recovered.data())).toEqual(
          Array.from(imgData.data),
        );
        recovered.delete();
      });
    });
});

async function addTensors(a: Tensor, b: Tensor): Promise<Float32Array> {
  const aArray = (await a.data()) as Float32Array;
  const bArray = (await b.data()) as Float32Array;
  const result = new Float32Array(aArray.length);
  for (let i = 0; i < aArray.length; i++) {
    result[i] = aArray[i] + bArray[i];
  }
  return result;
}

async function subTensors(a: Tensor, b: Tensor): Promise<Float32Array> {
  const aArray = (await a.data()) as Float32Array;
  const bArray = (await b.data()) as Float32Array;
  const result = new Float32Array(aArray.length);
  for (let i = 0; i < aArray.length; i++) {
    result[i] = aArray[i] - bArray[i];
  }
  return result;
}

async function mulTensors(a: Tensor, b: Tensor): Promise<Float32Array> {
  const aArray = (await a.data()) as Float32Array;
  const bArray = (await b.data()) as Float32Array;
  const result = new Float32Array(aArray.length);
  for (let i = 0; i < aArray.length; i++) {
    result[i] = aArray[i] * bArray[i];
  }
  return result;
}

async function checkBufferIsUsable(
    device: GPUDevice, buffer: GPUBuffer): Promise<void> {
  device.pushErrorScope('validation');
  const tempBuffer =
      device.createBuffer({size: 4, usage: GPUBufferUsage.COPY_DST});
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, tempBuffer, 0, 0);
  device.queue.submit([encoder.finish()]);
  tempBuffer.destroy();

  const error = await device.popErrorScope();
  if (error) {
    // Wrap in an error message that jasmine can read.
    throw new Error(error.message);
  }
}
