/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

import {env, KernelConfig} from '@tensorflow/tfjs-core';
import {FromPixels, FromPixelsAttrs, FromPixelsInputs, util} from '@tensorflow/tfjs-core';
import {backend_util, TensorInfo} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from '../backend_webgpu';
import {FromPixelsProgram} from '../from_pixels_webgpu';
import {copyPixelChannels} from './pixel_channels';

export const fromPixelsConfig: KernelConfig = {
  kernelName: FromPixels,
  backendName: 'webgpu',
  kernelFunc: ({inputs, attrs = {}, backend}) => {
    if (!(backend instanceof WebGPUBackend)) {
      throw new TypeError('FromPixels requires the WebGPUBackend backend.');
    }
    const pixelArgs = backend_util.requireRegisteredPixelArgs(inputs, attrs);
    return fromPixels({...pixelArgs, backend});
  },
};

let fromPixels2DContext: CanvasRenderingContext2D;
let willReadFrequently = env().getBool('CANVAS2D_WILL_READ_FREQUENTLY_FOR_GPU');

export function fromPixels(args: {
  inputs: FromPixelsInputs,
  backend: WebGPUBackend,
  attrs: FromPixelsAttrs
}): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {pixels} = inputs;
  const {numChannels} = attrs;

  if (pixels == null) {
    throw new Error('pixels passed to tf.browser.fromPixels() can not be null');
  }

  const isVideo = typeof (HTMLVideoElement) !== 'undefined' &&
      pixels instanceof HTMLVideoElement;
  const isImage = typeof (HTMLImageElement) !== 'undefined' &&
      pixels instanceof HTMLImageElement;
  const isCanvas = (typeof (HTMLCanvasElement) !== 'undefined' &&
                    pixels instanceof HTMLCanvasElement) ||
      (typeof (OffscreenCanvas) !== 'undefined' &&
       pixels instanceof OffscreenCanvas);
  const isImageBitmap =
      typeof (ImageBitmap) !== 'undefined' && pixels instanceof ImageBitmap;

  const [width, height] = isVideo ?
      [
        (pixels as HTMLVideoElement).videoWidth,
        (pixels as HTMLVideoElement).videoHeight
      ] :
      [pixels.width, pixels.height];
  const outputShape = [height, width, numChannels];

  const importVideo =
      env().getBool('WEBGPU_IMPORT_EXTERNAL_TEXTURE') && isVideo;
  const isVideoOrImage = isVideo || isImage;
  if (isImageBitmap || isCanvas || isVideoOrImage) {
    return fromTexture(backend, {
      pixels, size: [width, height], numChannels, outputShape,
      importVideo, isVideoOrImage
    });
  }

  return fromPixelData(backend, pixels, numChannels, outputShape);
}

/** Upload raw pixel data after selecting the requested channels on the CPU. */
function fromPixelData(backend: WebGPUBackend, pixels: FromPixelsInputs['pixels'],
    numChannels: number, outputShape: number[]): TensorInfo {
  // TODO: Encoding should happen on GPU once we no longer have to download
  // image data to the CPU.
  const imageData = (pixels as ImageData | backend_util.PixelData).data;
  const pixelArray = numChannels != null && numChannels !== 4 ?
      copyPixelChannels(imageData, pixels.width, pixels.height, numChannels) :
      imageData;

  const output =
      backend.makeTensorInfo(outputShape, 'int32', new Int32Array(pixelArray));
  backend.uploadToGPU(output.dataId);
  return output;
}

interface PixelTextureInput {
  pixels: FromPixelsInputs['pixels'];
  size: [number, number];
  numChannels: number;
  outputShape: number[];
  importVideo: boolean;
  isVideoOrImage: boolean;
}

/** Run the texture-backed pixel conversion without changing resource ownership. */
function fromTexture(backend: WebGPUBackend, source: PixelTextureInput): TensorInfo {
  const {pixels, size: [width, height], numChannels, outputShape,
    importVideo, isVideoOrImage} = source;
  const resource = importVideo ? backend.device.importExternalTexture(
      {source: pixels as HTMLVideoElement}) :
      copyPixelsToTexture(backend, pixels, width, height, isVideoOrImage);

  const size = util.sizeFromShape(outputShape);
  const strides = util.computeStrides(outputShape);
  const program =
      new FromPixelsProgram(outputShape, numChannels, importVideo);

  const uniformData = [
    {type: 'uint32', data: [size]}, {type: 'uint32', data: [numChannels]},
    {type: 'uint32', data: [...strides]}
  ];
  const input = backend.makeTensorInfo([height, width], 'int32');
  const info = backend.tensorMap.get(input.dataId);
  info.resource = resource;

  const result =
      backend.runWebGPUProgram(program, [input], 'int32', uniformData);
  backend.disposeData(input.dataId);
  return result;
}

function copyPixelsToTexture(
    backend: WebGPUBackend, pixels: FromPixelsInputs['pixels'],
    width: number, height: number, isVideoOrImage: boolean): GPUTexture {
  const source = isVideoOrImage ? renderPixelsToCanvas(pixels, width, height) :
      pixels as HTMLCanvasElement | ImageBitmap;
  const usage = GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  const format: GPUTextureFormat = 'rgba8unorm';
  const texture = backend.textureManager.acquireTexture(width, height, format, usage);
  backend.queue.copyExternalImageToTexture({source}, {texture}, [width, height]);
  return texture;
}

function renderPixelsToCanvas(
    pixels: FromPixelsInputs['pixels'], width: number, height: number): HTMLCanvasElement {
  const newWillReadFrequently =
      env().getBool('CANVAS2D_WILL_READ_FREQUENTLY_FOR_GPU');
  if (fromPixels2DContext == null ||
      newWillReadFrequently !== willReadFrequently) {
    willReadFrequently = newWillReadFrequently;
    fromPixels2DContext = document.createElement('canvas').getContext(
        '2d', {willReadFrequently});
  }
  fromPixels2DContext.canvas.width = width;
  fromPixels2DContext.canvas.height = height;
  fromPixels2DContext.drawImage(
      pixels as HTMLVideoElement | HTMLImageElement, 0, 0, width, height);
  return fromPixels2DContext.canvas;
}
