/**
 * @license
 * Copyright 2023 Google LLC.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use backend file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * =============================================================================
 */

import {backend_util, KernelConfig, NamedAttrMap, TensorInfo, util} from '@tensorflow/tfjs-core';
import {Draw, DrawAttrs, DrawInputs,} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from '../backend_webgpu';
import {DrawProgram} from '../draw_webgpu';

/** Preserve the legacy truthy fallback, including zero and NaN. */
export function drawAlpha(attrs: Pick<DrawAttrs, 'options'>): number {
  const {options = null} = attrs;
  const {imageOptions = null} = options || {};
  const {alpha = 1} = imageOptions || {};
  return alpha || 1;
}

export function draw(
    args: {inputs: DrawInputs, backend: WebGPUBackend, attrs: DrawAttrs}):
    TensorInfo {
  const {inputs, backend, attrs} = args;
  const {image} = inputs;
  const {canvas} = attrs;
  const height = backend_util.requiredDimension(image.shape, 0);
  const width = backend_util.requiredDimension(image.shape, 1);
  const alpha = drawAlpha(attrs);

  //  'rgba8unorm' should work on macOS according to
  //  https://bugs.chromium.org/p/chromium/issues/detail?id=1298618. But
  //  failed on macOS/M2. So use 'bgra8unorm' first when available.
  const format = backend.device.features.has('bgra8unorm-storage') ?
      'bgra8unorm' :
      'rgba8unorm';
  const outShape = [height, width];
  const program = new DrawProgram(outShape, image.dtype, format);
  canvas.width = width;
  canvas.height = height;
  const backendName = 'webgpu';
  let gpuContext = canvas.getContext(backendName);
  let canvasWebGPU: OffscreenCanvas|null = null;
  if (!gpuContext) {
    canvasWebGPU = new OffscreenCanvas(width, height);
    gpuContext = canvasWebGPU.getContext(backendName);
  }
  const numChannels = image.shape.length === 3 ? backend_util.requiredDimension(image.shape, 2) : 1;
  gpuContext.configure({
    device: backend.device,
    format,
    usage: GPUTextureUsage.STORAGE_BINDING,
    alphaMode: 'premultiplied'
  });

  const outputDtype = 'int32';
  const output = backend.makeTensorInfo(outShape, outputDtype);
  const info = backend.tensorMap.get(output.dataId);
  info.resource = gpuContext.getCurrentTexture();
  info.external = true;

  const uniformData =
      [{type: 'uint32', data: [numChannels]}, {type: 'float32', data: [alpha]}];
  backend.runWebGPUProgram(program, [image], outputDtype, uniformData, output);

  if (canvasWebGPU) {
    copyOffscreenCanvas(canvas, canvasWebGPU);
  }
  backend.disposeData(output.dataId);
  return image;
}

function copyOffscreenCanvas(
    canvas: HTMLCanvasElement, source: OffscreenCanvas): void {
  const context = canvas.getContext('2d');
  if (!context) {
    throw new Error(
        `Please make sure this canvas has only been used for 2d or webgpu context!`);
  }
  context.drawImage(source, 0, 0);
}

/** HTML canvases may originate in another browser realm. */
function isDrawCanvas(value: object|string|number|boolean): value is HTMLCanvasElement {
  return typeof value === 'object' && value !== null &&
      ((typeof HTMLCanvasElement === 'function' &&
        value instanceof HTMLCanvasElement) ||
       (typeof value.toString === 'function' &&
        value.toString() === '[object HTMLCanvasElement]'));
}

/** Named attribute maps are non-array objects, unlike recursive attribute arrays. */
function isDrawOptionMap(value: NamedAttrMap[string]|null): value is NamedAttrMap {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

/** Decode only the options consumed by this kernel at the legacy registry boundary. */
export function registeredDrawAlpha(attributes: NamedAttrMap): number {
  const options = attributes.options ?? null;
  if (!isDrawOptionMap(options)) {
    return 1;
  }
  const imageOptions = options.imageOptions ?? null;
  if (!isDrawOptionMap(imageOptions)) {
    return 1;
  }
  const value = imageOptions.alpha ?? null;
  return typeof value === 'number' ? value || 1 : 1;
}

export const drawConfig: KernelConfig = {
  kernelName: Draw,
  backendName: 'webgpu',
  kernelFunc: ({inputs, backend, attrs = {}}) => {
    if (!(backend instanceof WebGPUBackend)) {
      throw new Error('Draw requires a WebGPU backend.');
    }
    const attributes: NamedAttrMap = attrs ?? {};
    const canvas = util.requiredProperty(
        attributes, 'canvas', () => new Error('Draw requires a canvas.'));
    if (!isDrawCanvas(canvas)) {
      throw new Error('Draw requires an HTML canvas.');
    }
    const alpha = registeredDrawAlpha(attributes);
    const image = util.requiredProperty(
        inputs, 'image', () => new Error('Draw requires an image tensor.'));
    return draw({inputs: {image}, backend,
      attrs: {canvas, options: {imageOptions: {alpha}}}});
  }
};
