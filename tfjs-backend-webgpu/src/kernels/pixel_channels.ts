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

import {util} from '@tensorflow/tfjs-core';

/** Copy the requested leading channels from RGBA pixels. */
export function copyPixelChannels(
    imageData: ArrayLike<number>, width: number, height: number,
    numChannels: number): Uint8Array {
  const pixelArray = new Uint8Array(width * height * numChannels);
  const dataLength = imageData.length;
  let j = 0;
  for (let i = 0; i < dataLength; i++) {
    if (!(i % 4 < numChannels)) {
      continue;
    }
    pixelArray[j++] = util.requiredNumericEntry(imageData, i);
  }
  return pixelArray;
}

/** Combine the RGB and alpha canvas readbacks into the original BGRA bytes. */
export function copyReadbackChannels(
    source: Uint8ClampedArray, destination: Uint8ClampedArray,
    alphaMode: GPUCanvasAlphaMode): void {
  if (source.length !== destination.length || destination.length % 4 !== 0) {
    throw new Error('WebGPU readback requires matching whole-pixel buffers.');
  }
  for (let i = 0; i < destination.length; i += 4) {
    if (alphaMode === 'premultiplied') {
      destination[i + 3] = util.requiredNumericEntry(source, i + 3);
      continue;
    }
    destination[i] = util.requiredNumericEntry(source, i + 2);
    destination[i + 1] = util.requiredNumericEntry(source, i + 1);
    destination[i + 2] = util.requiredNumericEntry(source, i);
  }
}
