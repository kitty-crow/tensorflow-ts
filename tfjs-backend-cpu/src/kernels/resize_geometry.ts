/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

import {backend_util, TensorInfo, TypedArray, util} from '@tensorflow/tfjs-core';

import type {MathBackendCPU} from '../backend_cpu';
import {assertNotComplex, imageDimensions, rankFourStrides} from '../cpu_util';

export const resizeAxisScale = backend_util.resizeAxisScale;

/** Nearest-neighbour index before any half-pixel-specific lower clamping. */
export function nearestSourceIndex(
    sourceFraction: number, inputSize: number, alignCorners: boolean): number {
  return Math.min(inputSize - 1, alignCorners ? Math.round(sourceFraction) :
                                               Math.floor(sourceFraction));
}

/** Read the common NHWC input and storage before allocating output. */
export function resizeInput(
    images: TensorInfo, size: [number, number],
    backend: Pick<MathBackendCPU, 'requireValues'>, operation: string) {
  assertNotComplex(images, operation);
  const strides = rankFourStrides(util.computeStrides(images.shape));
  const [newHeight, newWidth] = size;
  const dimensions = imageDimensions(images.shape);
  const values = backend.requireValues(images.dataId) as TypedArray;
  return {strides, dimensions, values, newHeight, newWidth};
}
