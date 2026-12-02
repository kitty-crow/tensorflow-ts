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

import {TensorInfo, util} from '@tensorflow/tfjs-core';

export function assertNotComplex(
    tensor: TensorInfo|TensorInfo[], opName: string): void {
  if (!Array.isArray(tensor)) {
    tensor = [tensor];
  }
  tensor.forEach(t => {
    if (t != null) {
      util.assert(
          t.dtype !== 'complex64',
          () => `${
              opName} does not support complex64 tensors in the CPU backend.`);
    }
  });
}

/** Read the two trailing dimensions of a matrix or a batch of matrices. */
export function matrixDimensions(shape: readonly number[]): [number, number] {
  const dimensions = shape.slice(-2);
  const missing = () => new Error('Matrix shape must have two trailing dimensions.');
  return [
    util.requiredProperty(dimensions, 0, missing),
    util.requiredProperty(dimensions, 1, missing)
  ];
}

/** Strides for a rank-three matrix batch, excluding its implicit unit stride. */
export function matrixBatchStrides(strides: readonly number[]): [number, number] {
  const missing = () => new Error('Matrix batch must have two explicit strides.');
  return [
    util.requiredProperty(strides, 0, missing),
    util.requiredProperty(strides, 1, missing)
  ];
}

/** Read the three explicit strides of a rank-four tensor. */
export function rankFourStrides(strides: readonly number[]):
    [number, number, number] {
  const missing = () => new Error('Rank-four tensor must have three explicit strides.');
  return [
    util.requiredProperty(strides, 0, missing),
    util.requiredProperty(strides, 1, missing),
    util.requiredProperty(strides, 2, missing)
  ];
}

/** Convert physical strides to batch, row, column and channel order. */
export function spatialStrides2D(
    strides: readonly number[], channelsLast: boolean):
    [number, number, number, number] {
  const [batch, second, third] = rankFourStrides(strides);
  return channelsLast ? [batch, second, third, 1] : [batch, third, 1, second];
}

/** Read the four explicit strides of a rank-five tensor. */
export function rankFiveStrides(strides: readonly number[]):
    [number, number, number, number] {
  const missing = () => new Error('Rank-five tensor must have four explicit strides.');
  return [
    util.requiredProperty(strides, 0, missing),
    util.requiredProperty(strides, 1, missing),
    util.requiredProperty(strides, 2, missing),
    util.requiredProperty(strides, 3, missing)
  ];
}

/** Read the four dimensions of an NHWC image tensor. */
export function imageDimensions(shape: readonly number[]):
    [number, number, number, number] {
  const missing = () => new Error('Image shape must have four dimensions.');
  return [
    util.requiredProperty(shape, 0, missing),
    util.requiredProperty(shape, 1, missing),
    util.requiredProperty(shape, 2, missing),
    util.requiredProperty(shape, 3, missing)
  ];
}

/** Read required row and partition metadata without coercing absent entries. */
export function requiredCpuEntry<T>(values: ArrayLike<T>, index: number): NonNullable<T> {
  const value = values[index] ?? null;
  if (value == null) {
    throw new Error(`Missing CPU metadata entry at index ${index}.`);
  }
  return value;
}

/** Fill a numeric progression using the rounded value stored at each step. */
export function fillNumericProgression<T extends Float32Array|Int32Array|Uint8Array>(
    values: T, start: number, step: number): T {
  values[0] = start;
  for (let i = 1; i < values.length; i++) {
    values[i] = requiredCpuEntry(values, i - 1) + step;
  }
  return values;
}

/** Output coordinates whose input overlaps a particular filter coordinate. */
export function filterOutputRange(inputSize: number, outputSize: number,
    padding: number, stride: number, filterIndex: number): [number, number] {
  return [
    Math.max(0, Math.ceil((padding - filterIndex) / stride)),
    Math.min(outputSize, (inputSize + padding - filterIndex) / stride)
  ];
}
