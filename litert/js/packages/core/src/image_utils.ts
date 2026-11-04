/**
 * g3-format-prettier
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

import {Accelerator} from './accelerator_types';
import {DType, TypedArray} from './datatypes';
import {Environment} from './environment';
import {getGlobalLiteRt} from './global_litert';

/**
 * Plain object holding raw pixel data in row-major HWC order.
 */
export interface RawPixelData {
  data: Uint8ClampedArray | Uint8Array | Float32Array;
  width: number;
  height: number;
  channels?: 3 | 4;
}

/**
 * Supported image/video/pixel sources for `fromPixels` / `imageToTensor`.
 */
export type PixelInput =
  | ImageData
  | ImageBitmap
  | HTMLImageElement
  | HTMLVideoElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | VideoFrame
  | RawPixelData;

/**
 * Options for converting a DOM/WebGPU image or video frame into a `Tensor`.
 */
export interface ImageToTensorOptions {
  /**
   * Number of output channels: `3` (RGB) or `4` (RGBA). Defaults to `3`.
   */
  numChannels?: 3 | 4;
  /**
   * Alias for `numChannels`: `'rgb'` / `3` or `'rgba'` / `4`.
   */
  channels?: 'rgb' | 'rgba' | 3 | 4;
  /**
   * Output tensor data type: `'uint8'` (`0..255`) or `'float32'` (`0..255` by
   * default, or `0..1` if `normalize: true`). Defaults to `'uint8'`.
   */
  dtype?: 'uint8' | 'float32';
  /**
   * When `dtype === 'float32'`, if `true`, normalizes pixel values to `[0, 1]`
   * instead of `[0, 255]`. Defaults to `false`.
   */
  normalize?: boolean;
  /**
   * Target accelerator (`'webgpu'` or `'wasm'`). Defaults to `'webgpu'` when
   * `environment.webGpuDevice` is available, otherwise `'wasm'`.
   */
  accelerator?: Accelerator;
  /**
   * Optional target `[height, width]` or `{height, width}` to resize the image
   * to during ingest.
   *
   * Note: on the CPU (`'wasm'`) path, resizing DOM sources larger than
   * 1024x1024 pixels uses 2D canvas `drawImage` (premultiplied-alpha browser
   * resampling), which can diverge slightly from WebGPU's unpremultiplied
   * half-pixel-center sampling.
   */
  resizeTo?: [number, number] | {height: number; width: number};
  /**
   * Interpolation mode when `resizeTo` is specified: `'bilinear'` (default) or
   * `'nearest'`.
   */
  interpolation?: 'bilinear' | 'nearest';
  /**
   * If `true`, prepends a leading batch dimension of `1`, returning shape
   * `[1, H, W, C]` instead of `[H, W, C]`. Defaults to `false`.
   */
  expandBatch?: boolean;
  /**
   * If `true`, flips the image vertically during ingest. Defaults to `false`.
   */
  flipY?: boolean;
  /**
   * Optional LiteRT environment. Defaults to the global default environment.
   */
  environment?: Environment;
}

/**
 * Options for converting a `Tensor` back to `ImageData` or rendering to a
 * canvas.
 */
export interface TensorToImageOptions {
  /**
   * For `'float32'` tensors: if `true`, multiplies values by `255` before
   * clamping to `[0, 255]`. If `false`, treats values as already in `[0, 255]`.
   * If omitted, auto-detects `[0, 1]` vs `[0, 255]`.
   */
  scale255?: boolean;
}

/**
 * Internal result of pixel ingestion used to construct a `Tensor`.
 */
export interface IngestedPixelBuffer {
  typedArray?: Uint8Array | Float32Array;
  gpuBuffer?: GPUBuffer;
  shape: number[];
  dtype: 'uint8' | 'float32';
  environment: Environment;
  onDelete?: () => void;
}

const IMAGE_INGEST_WGSL = /* wgsl */ `
struct Params {
  srcW: u32,
  srcH: u32,
  dstW: u32,
  dstH: u32,
  channels: u32,
  isFloat: u32,
  interpolation: u32,
  flipY: u32,
  strideX: u32,
  normalize: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn loadTexel255(x: u32, y: u32) -> vec4<f32> {
  let c = textureLoad(srcTex, vec2<i32>(i32(x), i32(y)), 0);
  return floor(c * 255.0 + vec4<f32>(0.5));
}

fn samplePixel255(dx: u32, dy: u32) -> vec4<f32> {
  let actualDy = select(dy, params.dstH - 1u - dy, params.flipY != 0u);
  if (params.srcW == params.dstW && params.srcH == params.dstH) {
    return loadTexel255(dx, actualDy);
  }
  if (params.interpolation == 1u) {
    let sx = min(
        params.srcW - 1u,
        u32(max(0.0, floor(((f32(dx) + 0.5) * f32(params.srcW)) / f32(params.dstW)))));
    let sy = min(
        params.srcH - 1u,
        u32(max(0.0, floor(((f32(actualDy) + 0.5) * f32(params.srcH)) / f32(params.dstH)))));
    return loadTexel255(sx, sy);
  }
  let u = ((f32(dx) + 0.5) * f32(params.srcW)) / f32(params.dstW) - 0.5;
  let v = ((f32(actualDy) + 0.5) * f32(params.srcH)) / f32(params.dstH) - 0.5;
  let uClamped = clamp(u, 0.0, f32(params.srcW - 1u));
  let vClamped = clamp(v, 0.0, f32(params.srcH - 1u));
  let x0 = u32(floor(uClamped));
  let y0 = u32(floor(vClamped));
  let x1 = min(x0 + 1u, params.srcW - 1u);
  let y1 = min(y0 + 1u, params.srcH - 1u);
  let fx = uClamped - f32(x0);
  let fy = vClamped - f32(y0);

  let c00 = loadTexel255(x0, y0);
  let c10 = loadTexel255(x1, y0);
  let c01 = loadTexel255(x0, y1);
  let c11 = loadTexel255(x1, y1);
  let top = mix(c00, c10, fx);
  let bot = mix(c01, c11, fx);
  return mix(top, bot, fy);
}

fn toByte(v255: f32) -> u32 {
  return u32(clamp(floor(v255 + 0.5), 0.0, 255.0));
}

fn channelByte(c: vec4<f32>, ch: u32) -> u32 {
  if (ch == 0u) {
    return toByte(c.r);
  } else if (ch == 1u) {
    return toByte(c.g);
  } else if (ch == 2u) {
    return toByte(c.b);
  }
  return toByte(c.a);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * params.strideX + gid.x;
  let numPixels = params.dstW * params.dstH;

  if (params.isFloat != 0u) {
    if (idx >= numPixels) {
      return;
    }
    let dy = idx / params.dstW;
    let dx = idx - dy * params.dstW;
    let c255 = samplePixel255(dx, dy);
    let scale = select(1.0, 1.0 / 255.0, params.normalize != 0u);
    let c = c255 * scale;
    let base = idx * params.channels;
    dst[base] = bitcast<u32>(c.r);
    dst[base + 1u] = bitcast<u32>(c.g);
    dst[base + 2u] = bitcast<u32>(c.b);
    if (params.channels == 4u) {
      dst[base + 3u] = bitcast<u32>(c.a);
    }
    return;
  }

  let totalBytes = numPixels * params.channels;
  let totalWords = (totalBytes + 3u) / 4u;
  if (idx >= totalWords) {
    return;
  }

  if (params.channels == 4u) {
    let dy = idx / params.dstW;
    let dx = idx - dy * params.dstW;
    let c = samplePixel255(dx, dy);
    let r = toByte(c.r);
    let g = toByte(c.g);
    let b = toByte(c.b);
    let a = toByte(c.a);
    dst[idx] = r | (g << 8u) | (b << 16u) | (a << 24u);
    return;
  }

  let byteBase = idx * 4u;
  let pixel0 = byteBase / 3u;
  let dy0 = pixel0 / params.dstW;
  let dx0 = pixel0 - dy0 * params.dstW;
  let c0 = samplePixel255(dx0, dy0);

  let pixel1 = min(pixel0 + 1u, numPixels - 1u);
  var c1 = c0;
  if (pixel1 != pixel0) {
    let dy1 = pixel1 / params.dstW;
    let dx1 = pixel1 - dy1 * params.dstW;
    c1 = samplePixel255(dx1, dy1);
  }

  var packed = 0u;
  for (var k = 0u; k < 4u; k = k + 1u) {
    let bIdx = byteBase + k;
    if (bIdx < totalBytes) {
      let p = bIdx / 3u;
      let ch = bIdx - p * 3u;
      let c = select(c0, c1, p != pixel0);
      let byteVal = channelByte(c, ch);
      packed = packed | (byteVal << (k * 8u));
    }
  }
  dst[idx] = packed;
}
`;

interface CachedTextureEntry {
  texture: GPUTexture;
  view: GPUTextureView;
}

interface GpuImageIngestCache {
  pipeline: GPUComputePipeline;
  bindGroupLayout: GPUBindGroupLayout;
  paramBuffer: GPUBuffer;
  paramScratch: Uint32Array;
  textures: Map<string, CachedTextureEntry>;
  outputBufferPool: Map<number, GPUBuffer[]>;
  totalPooledBuffers: number;
  totalPooledBytes: number;
}

const MAX_CACHED_TEXTURES_PER_DEVICE = 4;
const MAX_U32 = 0xffffffff;
const MAX_POOLED_BUFFERS_PER_SIZE = 4;
const MAX_TOTAL_POOLED_BUFFERS_PER_DEVICE = 8;
const MAX_POOLED_BUFFER_BYTES = 16 * 1024 * 1024;
const MAX_TOTAL_POOLED_BYTES_PER_DEVICE = 64 * 1024 * 1024;
const gpuIngestCacheByDevice = new WeakMap<GPUDevice, GpuImageIngestCache>();
const escapedOutputBuffers = new WeakSet<GPUBuffer>();

/**
 * Marks a `GPUBuffer` as exposed to external callers (e.g., via
 * `Tensor.toGpuBuffer()`), so `fromPixels` destroys it on `delete()` instead of
 * returning it to `outputBufferPool`.
 */
export function markEscapedGpuBuffer(buffer: GPUBuffer): void {
  escapedOutputBuffers.add(buffer);
}

/**
 * Rounds a non-negative byte length up to a multiple of 4 (minimum 4 bytes)
 * using safe floating-point arithmetic rather than 32-bit bitwise operations.
 */
export function alignTo4(byteLength: number): number {
  if (!Number.isSafeInteger(byteLength) || byteLength < 0) {
    throw new Error(
      `Invalid byte length: expected a non-negative safe integer, got ${byteLength}.`,
    );
  }
  const aligned = Math.max(4, Math.ceil(byteLength / 4) * 4);
  if (!Number.isSafeInteger(aligned)) {
    throw new Error(
      `Aligned byte length exceeds safe integer range: ${byteLength}.`,
    );
  }
  return aligned;
}

let cachedGpuTransferCanvas: OffscreenCanvas | HTMLCanvasElement | null = null;
let cachedGpuTransferCtx:
  | OffscreenCanvasRenderingContext2D
  | CanvasRenderingContext2D
  | null = null;

function getGpuTransferCanvas2D(
  width: number,
  height: number,
): {
  canvas: OffscreenCanvas | HTMLCanvasElement;
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
} | null {
  if (!cachedGpuTransferCanvas || !cachedGpuTransferCtx) {
    if (typeof OffscreenCanvas !== 'undefined') {
      cachedGpuTransferCanvas = new OffscreenCanvas(width, height);
      cachedGpuTransferCtx = cachedGpuTransferCanvas.getContext(
        '2d',
      ) as OffscreenCanvasRenderingContext2D | null;
    } else if (typeof document !== 'undefined') {
      cachedGpuTransferCanvas = document.createElement('canvas');
      cachedGpuTransferCtx = cachedGpuTransferCanvas.getContext('2d');
    }
    if (!cachedGpuTransferCanvas || !cachedGpuTransferCtx) {
      return null;
    }
  }
  if (cachedGpuTransferCanvas.width !== width) {
    cachedGpuTransferCanvas.width = width;
  }
  if (cachedGpuTransferCanvas.height !== height) {
    cachedGpuTransferCanvas.height = height;
  }
  return {canvas: cachedGpuTransferCanvas, ctx: cachedGpuTransferCtx};
}
function getOrCreateGpuIngestCache(device: GPUDevice): GpuImageIngestCache {
  let cache = gpuIngestCacheByDevice.get(device);
  if (cache) {
    return cache;
  }
  const shaderModule = device.createShaderModule({
    code: IMAGE_INGEST_WGSL,
  });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: shaderModule,
      entryPoint: 'main',
    },
  });
  const bindGroupLayout = pipeline.getBindGroupLayout(0);
  const paramBuffer = device.createBuffer({
    size: 48,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  cache = {
    pipeline,
    bindGroupLayout,
    paramBuffer,
    paramScratch: new Uint32Array(12),
    textures: new Map<string, CachedTextureEntry>(),
    outputBufferPool: new Map<number, GPUBuffer[]>(),
    totalPooledBuffers: 0,
    totalPooledBytes: 0,
  };
  gpuIngestCacheByDevice.set(device, cache);
  return cache;
}

function getOrCreateSrcTexture(
  device: GPUDevice,
  cache: GpuImageIngestCache,
  width: number,
  height: number,
): CachedTextureEntry {
  const key = `${width}x${height}`;
  const existing = cache.textures.get(key);
  if (existing) {
    cache.textures.delete(key);
    cache.textures.set(key, existing);
    return existing;
  }
  if (cache.textures.size >= MAX_CACHED_TEXTURES_PER_DEVICE) {
    const oldestKey = cache.textures.keys().next().value;
    if (oldestKey !== undefined) {
      const oldestEntry = cache.textures.get(oldestKey);
      oldestEntry?.texture.destroy();
      cache.textures.delete(oldestKey);
    }
  }
  const texture = device.createTexture({
    size: [width, height, 1],
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const entry: CachedTextureEntry = {
    texture,
    view: texture.createView(),
  };
  cache.textures.set(key, entry);
  return entry;
}

function acquireOutputBuffer(
  device: GPUDevice,
  cache: GpuImageIngestCache,
  paddedByteLength: number,
): GPUBuffer {
  const bucket = cache.outputBufferPool.get(paddedByteLength);
  if (bucket && bucket.length > 0) {
    const buffer = bucket.pop()!;
    cache.totalPooledBuffers--;
    cache.totalPooledBytes -= paddedByteLength;
    cache.outputBufferPool.delete(paddedByteLength);
    if (bucket.length > 0) {
      cache.outputBufferPool.set(paddedByteLength, bucket);
    }
    return buffer;
  }
  return device.createBuffer({
    size: paddedByteLength,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
}

function releaseOutputBuffer(
  cache: GpuImageIngestCache,
  paddedByteLength: number,
  buffer: GPUBuffer,
): void {
  if (
    escapedOutputBuffers.has(buffer) ||
    paddedByteLength > MAX_POOLED_BUFFER_BYTES
  ) {
    buffer.destroy();
    return;
  }
  let bucket = cache.outputBufferPool.get(paddedByteLength);
  if (bucket && bucket.length >= MAX_POOLED_BUFFERS_PER_SIZE) {
    buffer.destroy();
    return;
  }
  while (
    cache.totalPooledBuffers >= MAX_TOTAL_POOLED_BUFFERS_PER_DEVICE ||
    cache.totalPooledBytes + paddedByteLength >
      MAX_TOTAL_POOLED_BYTES_PER_DEVICE
  ) {
    let evicted = false;
    for (const [sizeKey, list] of cache.outputBufferPool.entries()) {
      if (list.length > 0) {
        const oldBuf = list.shift()!;
        oldBuf.destroy();
        cache.totalPooledBuffers--;
        cache.totalPooledBytes -= sizeKey;
        if (list.length === 0) {
          cache.outputBufferPool.delete(sizeKey);
        }
        evicted = true;
        break;
      }
    }
    if (!evicted) {
      break;
    }
  }
  bucket = cache.outputBufferPool.get(paddedByteLength);
  if (bucket) {
    // Refresh Map insertion order so recently released sizes are evicted last.
    cache.outputBufferPool.delete(paddedByteLength);
  } else {
    bucket = [];
  }
  bucket.push(buffer);
  cache.outputBufferPool.set(paddedByteLength, bucket);
  cache.totalPooledBuffers++;
  cache.totalPooledBytes += paddedByteLength;
}

function isRawPixelData(source: PixelInput): source is RawPixelData {
  return (
    typeof source === 'object' &&
    source !== null &&
    'data' in source &&
    (source.data instanceof Uint8ClampedArray ||
      source.data instanceof Uint8Array ||
      source.data instanceof Float32Array) &&
    typeof source.width === 'number' &&
    typeof source.height === 'number'
  );
}

function isImageDataInstance(source: PixelInput): source is ImageData {
  return typeof ImageData !== 'undefined' && source instanceof ImageData;
}

function getSourceDimensions(source: PixelInput): {
  width: number;
  height: number;
} {
  if (
    typeof HTMLVideoElement !== 'undefined' &&
    source instanceof HTMLVideoElement
  ) {
    return {
      width: source.videoWidth || source.width,
      height: source.videoHeight || source.height,
    };
  }
  if (
    typeof HTMLImageElement !== 'undefined' &&
    source instanceof HTMLImageElement
  ) {
    return {
      width: source.naturalWidth || source.width,
      height: source.naturalHeight || source.height,
    };
  }
  if (typeof VideoFrame !== 'undefined' && source instanceof VideoFrame) {
    return {
      width: source.displayWidth || source.codedWidth,
      height: source.displayHeight || source.codedHeight,
    };
  }
  return {
    width: (source as {width: number}).width,
    height: (source as {height: number}).height,
  };
}

interface ResolvedIngestOptions {
  numChannels: 3 | 4;
  dtype: 'uint8' | 'float32';
  normalize: boolean;
  accelerator: Accelerator;
  dstHeight: number;
  dstWidth: number;
  interpolation: 'bilinear' | 'nearest';
  expandBatch: boolean;
  flipY: boolean;
  environment: Environment;
}

function resolveOptions(
  srcWidth: number,
  srcHeight: number,
  optionsOrNumChannels?: number | ImageToTensorOptions,
): ResolvedIngestOptions {
  const opts: ImageToTensorOptions =
    typeof optionsOrNumChannels === 'number'
      ? {numChannels: optionsOrNumChannels as 3 | 4}
      : (optionsOrNumChannels ?? {});

  let numChannels: 3 | 4 = 3;
  if (opts.numChannels !== undefined) {
    if (opts.numChannels !== 3 && opts.numChannels !== 4) {
      throw new Error(
        `fromPixels: numChannels must be 3 or 4, got ${opts.numChannels}.`,
      );
    }
    numChannels = opts.numChannels;
  } else if (opts.channels !== undefined) {
    if (opts.channels === 'rgb' || opts.channels === 3) {
      numChannels = 3;
    } else if (opts.channels === 'rgba' || opts.channels === 4) {
      numChannels = 4;
    } else {
      throw new Error(
        `fromPixels: channels must be 'rgb', 'rgba', 3, or 4, got ${String(
          opts.channels,
        )}.`,
      );
    }
  }

  const dtype = opts.dtype ?? 'uint8';
  if (dtype !== 'uint8' && dtype !== 'float32') {
    throw new Error(
      `fromPixels: dtype must be 'uint8' or 'float32', got ${String(dtype)}.`,
    );
  }

  const environment =
    opts.environment ?? getGlobalLiteRt().getDefaultEnvironment();
  const accelerator: Accelerator =
    opts.accelerator ?? (environment.webGpuDevice ? 'webgpu' : 'wasm');
  if (accelerator !== 'webgpu' && accelerator !== 'wasm') {
    throw new Error(
      `fromPixels: accelerator must be 'webgpu' or 'wasm', got ${String(
        accelerator,
      )}.`,
    );
  }

  let dstHeight = srcHeight;
  let dstWidth = srcWidth;
  if (opts.resizeTo !== undefined) {
    let rawHeight: number;
    let rawWidth: number;
    if (Array.isArray(opts.resizeTo)) {
      rawHeight = opts.resizeTo[0];
      rawWidth = opts.resizeTo[1];
    } else {
      rawHeight = opts.resizeTo.height;
      rawWidth = opts.resizeTo.width;
    }
    if (
      !Number.isSafeInteger(rawHeight) ||
      !Number.isSafeInteger(rawWidth) ||
      rawHeight <= 0 ||
      rawWidth <= 0
    ) {
      throw new Error(
        `fromPixels: resizeTo dimensions must be positive safe integers, got [${rawHeight}, ${rawWidth}].`,
      );
    }
    dstHeight = rawHeight;
    dstWidth = rawWidth;
  }

  const bytesPerElement = dtype === 'float32' ? 4 : 1;
  if (
    !Number.isSafeInteger(dstHeight * dstWidth * numChannels * bytesPerElement)
  ) {
    throw new Error(
      `fromPixels: output tensor size for ${dstHeight}x${dstWidth}x${numChannels} (${dtype}) exceeds safe integer limits.`,
    );
  }

  const interpolation = opts.interpolation ?? 'bilinear';
  if (interpolation !== 'bilinear' && interpolation !== 'nearest') {
    throw new Error(
      `fromPixels: interpolation must be 'bilinear' or 'nearest', got ${String(
        interpolation,
      )}.`,
    );
  }

  return {
    numChannels,
    dtype,
    normalize: Boolean(opts.normalize),
    accelerator,
    dstHeight,
    dstWidth,
    interpolation,
    expandBatch: Boolean(opts.expandBatch),
    flipY: Boolean(opts.flipY),
    environment,
  };
}

let cachedCpuCanvas: OffscreenCanvas | HTMLCanvasElement | null = null;
let cachedCpuCtx:
  | OffscreenCanvasRenderingContext2D
  | CanvasRenderingContext2D
  | null = null;

function getCpuCanvas2D(
  width: number,
  height: number,
): {
  canvas: OffscreenCanvas | HTMLCanvasElement;
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
} {
  if (!cachedCpuCanvas || !cachedCpuCtx) {
    if (typeof OffscreenCanvas !== 'undefined') {
      cachedCpuCanvas = new OffscreenCanvas(width, height);
      cachedCpuCtx = cachedCpuCanvas.getContext('2d', {
        willReadFrequently: true,
      }) as OffscreenCanvasRenderingContext2D | null;
    } else if (typeof document !== 'undefined') {
      cachedCpuCanvas = document.createElement('canvas');
      cachedCpuCtx = cachedCpuCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!cachedCpuCanvas || !cachedCpuCtx) {
      throw new Error(
        'fromPixels: 2D canvas context is not available in this environment.',
      );
    }
  }
  if (cachedCpuCanvas.width !== width) {
    cachedCpuCanvas.width = width;
  }
  if (cachedCpuCanvas.height !== height) {
    cachedCpuCanvas.height = height;
  }
  return {canvas: cachedCpuCanvas, ctx: cachedCpuCtx};
}

function resolveAndValidateRawPixelChannels(
  source: RawPixelData,
  srcWidth: number,
  srcHeight: number,
): 3 | 4 {
  const expected4 = srcWidth * srcHeight * 4;
  const expected3 = srcWidth * srcHeight * 3;
  const ch =
    source.channels ??
    (source.data.length === expected3 && source.data.length !== expected4
      ? 3
      : 4);
  if (ch !== 3 && ch !== 4) {
    throw new Error(`fromPixels: raw input channels must be 3 or 4.`);
  }
  if (source.data.length < srcWidth * srcHeight * ch) {
    throw new Error(
      `fromPixels: raw pixel buffer length ${source.data.length} is smaller than ${srcWidth}x${srcHeight}x${ch}.`,
    );
  }
  return ch;
}

function extractSourcePixelsCpu(
  source: PixelInput,
  srcWidth: number,
  srcHeight: number,
): {
  data: Uint8ClampedArray | Uint8Array | Float32Array;
  channels: 3 | 4;
} {
  if (isImageDataInstance(source)) {
    return {data: source.data, channels: 4};
  }
  if (isRawPixelData(source)) {
    const ch = resolveAndValidateRawPixelChannels(source, srcWidth, srcHeight);
    return {data: source.data, channels: ch};
  }
  const {ctx} = getCpuCanvas2D(srcWidth, srcHeight);
  try {
    ctx.clearRect(0, 0, srcWidth, srcHeight);
    ctx.drawImage(source as CanvasImageSource, 0, 0, srcWidth, srcHeight);
    const imageData = ctx.getImageData(0, 0, srcWidth, srcHeight);
    return {data: imageData.data, channels: 4};
  } catch (err) {
    cachedCpuCanvas = null;
    cachedCpuCtx = null;
    throw err;
  }
}

function ingestOnCpu(
  source: PixelInput,
  srcWidth: number,
  srcHeight: number,
  opts: ResolvedIngestOptions,
): IngestedPixelBuffer {
  const {
    numChannels,
    dtype,
    normalize,
    dstHeight,
    dstWidth,
    interpolation,
    expandBatch,
    flipY,
    environment,
  } = opts;
  const shape = expandBatch
    ? [1, dstHeight, dstWidth, numChannels]
    : [dstHeight, dstWidth, numChannels];

  let srcData: Uint8ClampedArray | Uint8Array | Float32Array;
  let srcChannels: 3 | 4;
  let effectiveSrcW = srcWidth;
  let effectiveSrcH = srcHeight;

  const isDomSource = !isImageDataInstance(source) && !isRawPixelData(source);
  if (
    isDomSource &&
    (srcWidth !== dstWidth || srcHeight !== dstHeight) &&
    srcWidth * srcHeight > 1024 * 1024
  ) {
    const {ctx} = getCpuCanvas2D(dstWidth, dstHeight);
    try {
      ctx.imageSmoothingEnabled = interpolation !== 'nearest';
      ctx.imageSmoothingQuality = 'low';
      ctx.clearRect(0, 0, dstWidth, dstHeight);
      ctx.drawImage(source as CanvasImageSource, 0, 0, dstWidth, dstHeight);
      srcData = ctx.getImageData(0, 0, dstWidth, dstHeight).data;
    } catch (err) {
      cachedCpuCanvas = null;
      cachedCpuCtx = null;
      throw err;
    }
    srcChannels = 4;
    effectiveSrcW = dstWidth;
    effectiveSrcH = dstHeight;
  } else {
    const extracted = extractSourcePixelsCpu(source, srcWidth, srcHeight);
    srcData = extracted.data;
    srcChannels = extracted.channels;
  }

  const numPixels = dstHeight * dstWidth;
  const outLength = numPixels * numChannels;
  const out =
    dtype === 'float32'
      ? new Float32Array(outLength)
      : new Uint8Array(outLength);
  const scale = dtype === 'float32' && normalize ? 1.0 / 255.0 : 1.0;

  if (
    effectiveSrcW === dstWidth &&
    effectiveSrcH === dstHeight &&
    !flipY &&
    dtype === 'uint8' &&
    srcChannels === numChannels &&
    !(srcData instanceof Float32Array)
  ) {
    out.set(srcData.subarray(0, outLength));
    return {typedArray: out, shape, dtype: 'uint8', environment};
  }

  const noResize = effectiveSrcW === dstWidth && effectiveSrcH === dstHeight;

  for (let dy = 0; dy < dstHeight; ++dy) {
    const actualDy = flipY ? dstHeight - 1 - dy : dy;
    for (let dx = 0; dx < dstWidth; ++dx) {
      const dstBase = (dy * dstWidth + dx) * numChannels;

      if (noResize) {
        const srcBase = (actualDy * effectiveSrcW + dx) * srcChannels;
        for (let c = 0; c < numChannels; ++c) {
          const val =
            c < srcChannels ? srcData[srcBase + c] : c === 3 ? 255 : 0;
          out[dstBase + c] =
            dtype === 'float32'
              ? val * scale
              : Math.min(255, Math.max(0, Math.floor(val + 0.5)));
        }
      } else if (interpolation === 'nearest') {
        const sx = Math.min(
          effectiveSrcW - 1,
          Math.max(0, Math.floor(((dx + 0.5) * effectiveSrcW) / dstWidth)),
        );
        const sy = Math.min(
          effectiveSrcH - 1,
          Math.max(
            0,
            Math.floor(((actualDy + 0.5) * effectiveSrcH) / dstHeight),
          ),
        );
        const srcBase = (sy * effectiveSrcW + sx) * srcChannels;
        for (let c = 0; c < numChannels; ++c) {
          const val =
            c < srcChannels ? srcData[srcBase + c] : c === 3 ? 255 : 0;
          out[dstBase + c] =
            dtype === 'float32'
              ? val * scale
              : Math.min(255, Math.max(0, Math.floor(val + 0.5)));
        }
      } else {
        const u = ((dx + 0.5) * effectiveSrcW) / dstWidth - 0.5;
        const v = ((actualDy + 0.5) * effectiveSrcH) / dstHeight - 0.5;
        const uClamped = Math.max(0, Math.min(effectiveSrcW - 1, u));
        const vClamped = Math.max(0, Math.min(effectiveSrcH - 1, v));
        const x0 = Math.floor(uClamped);
        const y0 = Math.floor(vClamped);
        const x1 = Math.min(x0 + 1, effectiveSrcW - 1);
        const y1 = Math.min(y0 + 1, effectiveSrcH - 1);
        const fx = uClamped - x0;
        const fy = vClamped - y0;

        const base00 = (y0 * effectiveSrcW + x0) * srcChannels;
        const base10 = (y0 * effectiveSrcW + x1) * srcChannels;
        const base01 = (y1 * effectiveSrcW + x0) * srcChannels;
        const base11 = (y1 * effectiveSrcW + x1) * srcChannels;

        for (let c = 0; c < numChannels; ++c) {
          const v00 = c < srcChannels ? srcData[base00 + c] : 255;
          const v10 = c < srcChannels ? srcData[base10 + c] : 255;
          const v01 = c < srcChannels ? srcData[base01 + c] : 255;
          const v11 = c < srcChannels ? srcData[base11 + c] : 255;
          const top = v00 + (v10 - v00) * fx;
          const bot = v01 + (v11 - v01) * fx;
          const interp = top + (bot - top) * fy;
          out[dstBase + c] =
            dtype === 'float32'
              ? interp * scale
              : Math.min(255, Math.max(0, Math.floor(interp + 0.5)));
        }
      }
    }
  }

  return {typedArray: out, shape, dtype, environment};
}

function uploadSourceToGpuTexture(
  device: GPUDevice,
  srcTex: GPUTexture,
  source: PixelInput,
  srcWidth: number,
  srcHeight: number,
): void {
  if (isImageDataInstance(source)) {
    const view = new Uint8Array(
      source.data.buffer,
      source.data.byteOffset,
      srcWidth * srcHeight * 4,
    );
    device.queue.writeTexture(
      {texture: srcTex},
      view as unknown as BufferSource,
      {bytesPerRow: srcWidth * 4, rowsPerImage: srcHeight},
      [srcWidth, srcHeight, 1],
    );
    return;
  }

  if (isRawPixelData(source)) {
    const ch = resolveAndValidateRawPixelChannels(source, srcWidth, srcHeight);
    const expected4 = srcWidth * srcHeight * 4;
    let rgbaBytes: Uint8Array;
    if (ch === 4) {
      rgbaBytes = new Uint8Array(
        source.data.buffer,
        source.data.byteOffset,
        expected4,
      );
    } else {
      rgbaBytes = new Uint8Array(expected4);
      const numPixels = srcWidth * srcHeight;
      for (let i = 0; i < numPixels; ++i) {
        const sBase = i * 3;
        const dBase = i * 4;
        rgbaBytes[dBase] = source.data[sBase];
        rgbaBytes[dBase + 1] = source.data[sBase + 1];
        rgbaBytes[dBase + 2] = source.data[sBase + 2];
        rgbaBytes[dBase + 3] = 255;
      }
    }
    device.queue.writeTexture(
      {texture: srcTex},
      rgbaBytes as unknown as BufferSource,
      {bytesPerRow: srcWidth * 4, rowsPerImage: srcHeight},
      [srcWidth, srcHeight, 1],
    );
    return;
  }

  // Chromium Blink's GPUQueue::copyExternalImageToTexture({source: HTMLImageElement})
  // bypasses cc::ImageDecodeCache and re-decodes compressed image bytes on the CPU
  // on every call (~21 ms on an 820x1024 JPEG), whereas 2D Canvas drawImage(img)
  // hits cc::ImageDecodeCache (~0.2 ms when already decoded).
  // Note: routing through a 2D canvas premultiplies alpha during drawImage and
  // un-premultiplies on copyExternalImageToTexture(premultipliedAlpha: false),
  // which can cause small rounding differences on semi-transparent pixels;
  // opaque images (e.g., JPEG) are unaffected.
  if (
    typeof HTMLImageElement !== 'undefined' &&
    source instanceof HTMLImageElement &&
    source.complete &&
    source.naturalWidth > 0 &&
    source.naturalHeight > 0
  ) {
    const transfer = getGpuTransferCanvas2D(srcWidth, srcHeight);
    if (transfer) {
      try {
        transfer.ctx.clearRect(0, 0, srcWidth, srcHeight);
        transfer.ctx.drawImage(source, 0, 0, srcWidth, srcHeight);
        device.queue.copyExternalImageToTexture(
          {source: transfer.canvas as GPUCopyExternalImageSource, flipY: false},
          {texture: srcTex, premultipliedAlpha: false},
          [srcWidth, srcHeight],
        );
      } catch (err) {
        cachedGpuTransferCanvas = null;
        cachedGpuTransferCtx = null;
        throw err;
      }
      return;
    }
  }

  device.queue.copyExternalImageToTexture(
    {source: source as GPUCopyExternalImageSource, flipY: false},
    {texture: srcTex, premultipliedAlpha: false},
    [srcWidth, srcHeight],
  );
}

function ingestOnWebGpu(
  device: GPUDevice,
  source: PixelInput,
  srcWidth: number,
  srcHeight: number,
  opts: ResolvedIngestOptions,
): IngestedPixelBuffer {
  const {
    numChannels,
    dtype,
    normalize,
    dstHeight,
    dstWidth,
    interpolation,
    expandBatch,
    flipY,
    environment,
  } = opts;

  const shape = expandBatch
    ? [1, dstHeight, dstWidth, numChannels]
    : [dstHeight, dstWidth, numChannels];

  if (isRawPixelData(source)) {
    resolveAndValidateRawPixelChannels(source, srcWidth, srcHeight);
  }
  const numPixels = dstHeight * dstWidth;
  const numElements = numPixels * numChannels;
  const byteLength = dtype === 'float32' ? numElements * 4 : numElements;
  const paddedByteLength = alignTo4(byteLength);

  const isFloat = dtype === 'float32' ? 1 : 0;
  const totalInvocations = isFloat
    ? numPixels
    : Math.ceil((numPixels * numChannels) / 4);
  const totalWorkgroups = Math.max(1, Math.ceil(totalInvocations / 64));
  const maxWorkgroupsPerDim = device.limits.maxComputeWorkgroupsPerDimension;
  if (maxWorkgroupsPerDim < 1) {
    throw new Error(
      `fromPixels: WebGPU maxComputeWorkgroupsPerDimension (${maxWorkgroupsPerDim}) is invalid.`,
    );
  }
  const workgroupsX = Math.min(totalWorkgroups, maxWorkgroupsPerDim);
  const workgroupsY = Math.ceil(totalWorkgroups / workgroupsX);
  const strideX = workgroupsX * 64;

  if (
    srcWidth > MAX_U32 ||
    srcHeight > MAX_U32 ||
    dstWidth > MAX_U32 ||
    dstHeight > MAX_U32 ||
    numElements > MAX_U32 ||
    paddedByteLength > MAX_U32 ||
    strideX > MAX_U32 ||
    workgroupsY * strideX > MAX_U32
  ) {
    throw new Error(
      `fromPixels: dimensions ${srcWidth}x${srcHeight} -> ${dstWidth}x${dstHeight}x${numChannels} exceed WebGPU u32 shader limits.`,
    );
  }

  const maxTexDim = device.limits.maxTextureDimension2D;
  if (srcWidth > maxTexDim || srcHeight > maxTexDim) {
    throw new Error(
      `fromPixels: source image dimensions ${srcWidth}x${srcHeight} exceed WebGPU maxTextureDimension2D (${maxTexDim}).`,
    );
  }
  if (paddedByteLength > device.limits.maxBufferSize) {
    throw new Error(
      `fromPixels: output buffer size (${paddedByteLength} bytes) exceeds WebGPU maxBufferSize (${device.limits.maxBufferSize}).`,
    );
  }
  if (paddedByteLength > device.limits.maxStorageBufferBindingSize) {
    throw new Error(
      `fromPixels: output buffer size (${paddedByteLength} bytes) exceeds WebGPU maxStorageBufferBindingSize (${device.limits.maxStorageBufferBindingSize}).`,
    );
  }
  if (
    workgroupsX > maxWorkgroupsPerDim ||
    workgroupsY > maxWorkgroupsPerDim
  ) {
    throw new Error(
      `fromPixels: dispatch workgroups (${workgroupsX}x${workgroupsY}) exceed WebGPU maxComputeWorkgroupsPerDimension (${maxWorkgroupsPerDim}).`,
    );
  }

  const cache = getOrCreateGpuIngestCache(device);
  const srcTexEntry = getOrCreateSrcTexture(
    device,
    cache,
    srcWidth,
    srcHeight,
  );
  uploadSourceToGpuTexture(
    device,
    srcTexEntry.texture,
    source,
    srcWidth,
    srcHeight,
  );
  const srcTexView = srcTexEntry.view;

  const outBuffer = acquireOutputBuffer(device, cache, paddedByteLength);

  try {
    const params = cache.paramScratch;
    params[0] = srcWidth;
    params[1] = srcHeight;
    params[2] = dstWidth;
    params[3] = dstHeight;
    params[4] = numChannels;
    params[5] = isFloat;
    params[6] = interpolation === 'nearest' ? 1 : 0;
    params[7] = flipY ? 1 : 0;
    params[8] = strideX;
    params[9] = normalize ? 1 : 0;
    params[10] = 0;
    params[11] = 0;
    device.queue.writeBuffer(
      cache.paramBuffer,
      0,
      params as Uint32Array<ArrayBuffer>,
    );

    const bindGroup = device.createBindGroup({
      layout: cache.bindGroupLayout,
      entries: [
        {binding: 0, resource: srcTexView},
        {binding: 1, resource: {buffer: outBuffer}},
        {binding: 2, resource: {buffer: cache.paramBuffer}},
      ],
    });

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginComputePass();
    passEncoder.setPipeline(cache.pipeline);
    passEncoder.setBindGroup(0, bindGroup);
    passEncoder.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
    passEncoder.end();
    device.queue.submit([commandEncoder.finish()]);
  } catch (err) {
    outBuffer.destroy();
    throw err;
  }

  let released = false;
  return {
    gpuBuffer: outBuffer,
    shape,
    dtype,
    environment,
    onDelete: () => {
      if (!released) {
        released = true;
        releaseOutputBuffer(cache, paddedByteLength, outBuffer);
      }
    },
  };
}

/**
 * Internal helper that ingests a `PixelInput` into either a `GPUBuffer` or a
 * CPU `TypedArray` ready to wrap in a `Tensor`.
 */
export function ingestPixelsRaw(
  source: PixelInput,
  optionsOrNumChannels?: number | ImageToTensorOptions,
): IngestedPixelBuffer {
  const {width: srcWidth, height: srcHeight} = getSourceDimensions(source);
  if (
    !Number.isSafeInteger(srcWidth) ||
    !Number.isSafeInteger(srcHeight) ||
    srcWidth <= 0 ||
    srcHeight <= 0
  ) {
    throw new Error(
      `fromPixels: source image has invalid dimensions ${srcWidth}x${srcHeight} (expected positive safe integers).`,
    );
  }
  if (!Number.isSafeInteger(srcWidth * srcHeight * 4)) {
    throw new Error(
      `fromPixels: source image dimensions ${srcWidth}x${srcHeight} exceed safe integer size limits.`,
    );
  }

  const opts = resolveOptions(srcWidth, srcHeight, optionsOrNumChannels);

  if (opts.accelerator === 'webgpu') {
    const device = opts.environment.webGpuDevice;
    if (!device) {
      throw new Error(
        `fromPixels: accelerator 'webgpu' was requested, but the environment has no WebGPU device.`,
      );
    }
    if (isRawPixelData(source) && source.data instanceof Float32Array) {
      resolveAndValidateRawPixelChannels(source, srcWidth, srcHeight);
      const byteLength =
        opts.dstHeight *
        opts.dstWidth *
        opts.numChannels *
        (opts.dtype === 'float32' ? 4 : 1);
      const paddedByteLength = alignTo4(byteLength);
      if (paddedByteLength > device.limits.maxBufferSize) {
        throw new Error(
          `fromPixels: output buffer size (${paddedByteLength} bytes) exceeds WebGPU maxBufferSize (${device.limits.maxBufferSize}).`,
        );
      }
      const cpuRes = ingestOnCpu(source, srcWidth, srcHeight, {
        ...opts,
        accelerator: 'wasm',
      });
      const arr = cpuRes.typedArray!;
      const gpuBuffer = device.createBuffer({
        size: paddedByteLength,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      });
      try {
        const bytes = new Uint8Array(
          arr.buffer,
          arr.byteOffset,
          arr.byteLength,
        );
        if (bytes.byteLength === paddedByteLength) {
          device.queue.writeBuffer(
            gpuBuffer,
            0,
            bytes as unknown as BufferSource,
          );
        } else {
          const padded = new Uint8Array(paddedByteLength);
          padded.set(bytes);
          device.queue.writeBuffer(
            gpuBuffer,
            0,
            padded as unknown as BufferSource,
          );
        }
      } catch (err) {
        gpuBuffer.destroy();
        throw err;
      }
      return {
        gpuBuffer,
        shape: cpuRes.shape,
        dtype: cpuRes.dtype,
        environment: opts.environment,
        onDelete: () => {
          gpuBuffer.destroy();
        },
      };
    }
    return ingestOnWebGpu(device, source, srcWidth, srcHeight, opts);
  }

  return ingestOnCpu(source, srcWidth, srcHeight, opts);
}

/**
 * Validates and extracts `[height, width, channels]` from a `[H, W, C]` or
 * `[1, H, W, C]` tensor shape.
 */
export function validateImageTensorShape(dims: ArrayLike<number>): {
  height: number;
  width: number;
  channels: 1 | 3 | 4;
} {
  let height: number;
  let width: number;
  let channels: number;
  if (dims.length === 3) {
    height = dims[0];
    width = dims[1];
    channels = dims[2];
  } else if (dims.length === 4 && dims[0] === 1) {
    height = dims[1];
    width = dims[2];
    channels = dims[3];
  } else {
    throw new Error(
      `tensorToImageData: expected tensor of shape [H, W, C] or [1, H, W, C], got [${Array.from(
        dims,
      ).join(', ')}].`,
    );
  }
  if (channels !== 1 && channels !== 3 && channels !== 4) {
    throw new Error(
      `tensorToImageData: expected 1, 3, or 4 channels, got ${channels}.`,
    );
  }
  return {height, width, channels};
}

/**
 * Internal helper that converts a CPU `TypedArray` of shape `[H, W, C]` or
 * `[1, H, W, C]` into an `ImageData` object.
 */
export function rawDataToImageData(
  data: TypedArray,
  dims: ArrayLike<number>,
  dtype: DType,
  options: TensorToImageOptions = {},
): ImageData {
  const {height, width, channels} = validateImageTensorShape(dims);

  const numPixels = height * width;
  const rgba = new Uint8ClampedArray(numPixels * 4);

  let scale = 1.0;
  if (dtype === 'float32') {
    if (options.scale255 !== undefined) {
      scale = options.scale255 ? 255.0 : 1.0;
    } else {
      let minVal = Infinity;
      let maxVal = -Infinity;
      const len = numPixels * channels;
      for (let i = 0; i < len; ++i) {
        const v = Number(data[i]);
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      if (minVal >= -1e-3 && maxVal <= 1.001 && maxVal > 0) {
        scale = 255.0;
      }
    }
  }

  if (channels === 4 && dtype === 'uint8' && data instanceof Uint8Array) {
    rgba.set(data.subarray(0, numPixels * 4));
  } else {
    for (let i = 0; i < numPixels; ++i) {
      const sBase = i * channels;
      const dBase = i * 4;
      if (channels === 1) {
        const v = Math.round(Number(data[sBase]) * scale);
        rgba[dBase] = v;
        rgba[dBase + 1] = v;
        rgba[dBase + 2] = v;
        rgba[dBase + 3] = 255;
      } else if (channels === 3) {
        rgba[dBase] = Math.round(Number(data[sBase]) * scale);
        rgba[dBase + 1] = Math.round(Number(data[sBase + 1]) * scale);
        rgba[dBase + 2] = Math.round(Number(data[sBase + 2]) * scale);
        rgba[dBase + 3] = 255;
      } else {
        rgba[dBase] = Math.round(Number(data[sBase]) * scale);
        rgba[dBase + 1] = Math.round(Number(data[sBase + 1]) * scale);
        rgba[dBase + 2] = Math.round(Number(data[sBase + 2]) * scale);
        rgba[dBase + 3] = Math.round(Number(data[sBase + 3]) * scale);
      }
    }
  }

  if (typeof ImageData !== 'undefined') {
    return new ImageData(rgba, width, height);
  }
  return {data: rgba, width, height} as unknown as ImageData;
}
