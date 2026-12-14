/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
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

import {FromPixelsInputs, FromPixelsAttrs} from '../kernel_names';
import {NamedAttrMap, requireKernelNumber} from '../kernel_registry';
import {requiredDimension, requiredKernelEntry} from './shape_dimension';

/** Inspect the legacy registry's non-tensor pixel input at its dispatch boundary. */
function pixelField(source: object, key: string): {}|null {
  // CG305: Reflect.get reads a dynamic native or structural pixel property; callers check its runtime type.
  //@cg-expect-error
  const value: {}|null = Reflect.get(source, key) ?? null;
  return value;
}

/** Validate supported native image objects and structural pixel/canvas inputs. */
function isPixelSource(value: {}|null): value is FromPixelsInputs['pixels'] {
  if (value == null || typeof value !== 'object') {
    return false;
  }
  if (typeof HTMLVideoElement !== 'undefined' && value instanceof HTMLVideoElement ||
      typeof HTMLImageElement !== 'undefined' && value instanceof HTMLImageElement ||
      typeof HTMLCanvasElement !== 'undefined' && value instanceof HTMLCanvasElement ||
      typeof ImageBitmap !== 'undefined' && value instanceof ImageBitmap ||
      typeof ImageData !== 'undefined' && value instanceof ImageData ||
      typeof OffscreenCanvas !== 'undefined' && value instanceof OffscreenCanvas) {
    return true;
  }
  if (typeof pixelField(value, 'width') !== 'number' ||
      typeof pixelField(value, 'height') !== 'number') {
    return false;
  }
  const data = pixelField(value, 'data');
  return data instanceof Uint8Array || typeof pixelField(value, 'getContext') === 'function';
}

/** Narrow the exceptional non-tensor input and channel attribute before GPU dispatch. */
export function requireRegisteredPixelArgs(inputs: object, attrs: NamedAttrMap):
    {inputs: FromPixelsInputs, attrs: FromPixelsAttrs} {
  const pixels = pixelField(inputs, 'pixels');
  if (!isPixelSource(pixels)) {
    throw new TypeError('FromPixels requires a supported pixel source.');
  }
  return {inputs: {pixels}, attrs: {numChannels: requireKernelNumber(attrs, 'numChannels')}};
}

/** The structural canvas contract also accepts offscreen 2D contexts. */
export interface PixelReadCanvas {
  getContext(contextId: '2d'): {
    getImageData(x: number, y: number, width: number, height: number): {
      data: Uint8ClampedArray
    }
  } | null;
}

/** Read canvas pixels from the requested extent without erasing context types. */
export function readCanvasPixels(
    canvas: PixelReadCanvas, width: number, height: number): Uint8ClampedArray {
  const context = canvas.getContext('2d');
  if (context == null) {
    throw new Error('Unable to obtain a 2D canvas context.');
  }
  return context.getImageData(0, 0, width, height).data;
}

/** Copy RGBA pixels into the requested number of leading channels. */
export function unpackRgbaPixels(
    pixels: Uint8Array|Uint8ClampedArray, numPixels: number,
    numChannels: number): Int32Array {
  if (numChannels === 4) {
    return new Int32Array(pixels);
  }
  const values = new Int32Array(numPixels * numChannels);
  for (let i = 0; i < numPixels; i++) {
    for (let channel = 0; channel < numChannels; ++channel) {
      // Preserve the original integer-array conversion of missing bytes to zero.
      values[i * numChannels + channel] = pixels[i * 4 + channel] ?? 0;
    }
  }
  return values;
}

/** Reads height, width and channel depth for a rank-two or rank-three image. */
export function pixelGeometry(shape: readonly number[]): [number, number, number] {
  return [
    requiredDimension(shape, 0), requiredDimension(shape, 1),
    shape.length === 2 ? 1 : requiredDimension(shape, 2)
  ];
}

/** Convert tensor pixels to RGBA bytes, preserving explicit alpha and rounding. */
export function pixelBytes(
    data: ArrayLike<number>, height: number, width: number, depth: number,
    dtype: string, defaultAlpha: number): Uint8ClampedArray {
  const multiplier = dtype === 'float32' ? 255 : 1;
  const bytes = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < height * width; ++i) {
    const rgba: [number, number, number, number] = [0, 0, 0, defaultAlpha];
    for (let d = 0; d < depth; d++) {
      const value = requiredKernelEntry(data, i * depth + d);
      validatePixelComponent(dtype, value);
      if (depth === 1) {
        rgba[0] = value * multiplier;
        rgba[1] = value * multiplier;
        rgba[2] = value * multiplier;
      } else {
        rgba[d] = value * multiplier;
      }
    }
    const j = i * 4;
    bytes[j] = Math.round(rgba[0]);
    bytes[j + 1] = Math.round(rgba[1]);
    bytes[j + 2] = Math.round(rgba[2]);
    bytes[j + 3] = Math.round(rgba[3]);
  }
  return bytes;
}

/** Validate the native pixel range for the Tensor's element type. */
function validatePixelComponent(dtype: string, value: number): void {
  if (dtype === 'float32' && (value < 0 || value > 1)) {
    throw new Error(
        `Tensor values for a float32 Tensor must be in the ` +
        `range [0 - 1] but encountered ${value}.`);
  }
  if (dtype === 'int32' && (value < 0 || value > 255)) {
    throw new Error(
        `Tensor values for a int32 Tensor must be in the ` +
        `range [0 - 255] but encountered ${value}.`);
  }
}
