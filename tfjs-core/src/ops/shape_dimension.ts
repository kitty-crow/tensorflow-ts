/**
 * @license
 * Copyright 2017 Google LLC. All Rights Reserved.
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

import {assert, sizeFromShape} from '../util_base';
import {assertAndGetBroadcastShape} from './broadcast_util';

/** Reads a required numeric shape coordinate without silently using undefined. */
export function requiredDimension(values: readonly number[], index: number): number {
  const dimension = values[index] ?? null;
  if (dimension == null) {
    throw new Error(`Missing dimension at index ${index}.`);
  }
  return dimension;
}

/** Returns the two trailing dimensions of a matrix or batched matrix. */
export function matrixDimensions(shape: readonly number[]): [number, number] {
  return [
    requiredDimension(shape, shape.length - 2),
    requiredDimension(shape, shape.length - 1)
  ];
}

/** Matrix dimensions after applying the requested transpose flags. */
export function matMulDimensions(
    aShape: number[], bShape: number[], transposeA: boolean,
    transposeB: boolean) {
  const [aRows, aCols] = matrixDimensions(aShape);
  const [bRows, bCols] = matrixDimensions(bShape);
  return {
    innerShapeA: transposeA ? aRows : aCols,
    innerShapeB: transposeB ? bCols : bRows,
    outerShapeA: transposeA ? aCols : aRows,
    outerShapeB: transposeB ? bRows : bCols
  };
}

/** Shared GPU batch geometry; broadcast validation precedes contraction validation. */
export function batchMatMulGeometry(
    aShape: number[], bShape: number[], transposeA: boolean,
    transposeB: boolean) {
  const {innerShapeA, innerShapeB, outerShapeA, outerShapeB} =
      matMulDimensions(aShape, bShape, transposeA, transposeB);
  const outerDimsA = aShape.slice(0, -2);
  const outerDimsB = bShape.slice(0, -2);
  const batchDimA = sizeFromShape(outerDimsA);
  const batchDimB = sizeFromShape(outerDimsB);
  const outShapeOuterDims = assertAndGetBroadcastShape(
      aShape.slice(0, -2), bShape.slice(0, -2));
  const outShape = outShapeOuterDims.concat([outerShapeA, outerShapeB]);
  assert(
      innerShapeA === innerShapeB,
      () => `Error in matMul: inner shapes (${innerShapeA}) and (` +
          `${innerShapeB}) of Tensors with shapes ${aShape} and ` +
          `${bShape} and transposeA=${transposeA}` +
          ` and transposeB=${transposeB} must match.`);
  const a3dShape: [number, number, number] = transposeA ?
      [batchDimA, innerShapeA, outerShapeA] :
      [batchDimA, outerShapeA, innerShapeA];
  const b3dShape: [number, number, number] = transposeB ?
      [batchDimB, outerShapeB, innerShapeB] :
      [batchDimB, innerShapeB, outerShapeB];
  return {
    innerShapeA, innerShapeB, outerShapeA, outerShapeB,
    batchDimA, batchDimB, outShape, a3dShape, b3dShape
  };
}

/** Reads the four dimensions of a rank-four image. */
export function imageDimensions(shape: readonly number[]):
    [number, number, number, number] {
  return [
    requiredDimension(shape, 0), requiredDimension(shape, 1),
    requiredDimension(shape, 2), requiredDimension(shape, 3)
  ];
}

/** Computes the spatial expansion and channel reduction in layout order. */
export function depthToSpaceOutputShape(
    shape: readonly number[], blockSize: number, dataFormat: 'NHWC'|'NCHW'):
    [number, number, number, number] {
  const [batch, d1, d2, d3] = imageDimensions(shape);
  const depth = dataFormat === 'NHWC' ? d3 : d1;
  const height = dataFormat === 'NHWC' ? d1 : d2;
  const width = dataFormat === 'NHWC' ? d2 : d3;
  const outputDepth = depth / (blockSize * blockSize);
  return dataFormat === 'NHWC' ?
      [batch, height * blockSize, width * blockSize, outputDepth] :
      [batch, outputDepth, height * blockSize, width * blockSize];
}

/** Required kernel inputs and metadata must not silently become absent. */
export function requiredKernelEntry<T>(values: ArrayLike<T>, index: number): NonNullable<T> {
  const value = values[index] ?? null;
  if (value == null) {
    throw new Error(`Missing kernel entry at index ${index}.`);
  }
  return value;
}

/** Permute a dense shape without losing zero dimensions or accepting missing axes. */
export function permutedShape(shape: readonly number[], permutation: readonly number[]): number[] {
  if (shape.length !== permutation.length) {
    throw new Error('Permutation length must match the shape rank.');
  }
  const result: number[] = [];
  for (let i = 0; i < shape.length; i++) {
    result.push(requiredDimension(shape, requiredDimension(permutation, i)));
  }
  return result;
}

/** Compute the output shape and number of slices for a normalized unpack axis. */
export function unpackShape(shape: readonly number[], axis: number):
    {num: number, outShape: number[]} {
  const num = requiredDimension(shape, axis);
  const outShape: number[] = [];
  for (let i = 0; i < shape.length; i++) {
    if (i !== axis) {
      outShape.push(requiredDimension(shape, i));
    }
  }
  return {num, outShape};
}

/** Read the spatial result of a kernel invoked with an inserted batch axis. */
export function unbatchedShape(shape: readonly number[], rank: 4):
    [number, number, number];
export function unbatchedShape(shape: readonly number[], rank: 5):
    [number, number, number, number];
export function unbatchedShape(shape: readonly number[], rank: 4|5):
    [number, number, number]|[number, number, number, number];
export function unbatchedShape(shape: readonly number[], rank: 4|5):
    [number, number, number]|[number, number, number, number] {
  if (shape.length !== rank) {
    throw new Error(`Expected a rank-${rank} batched kernel result.`);
  }
  // Preserve reshape's fixed-length contract while checking each spatial axis.
  const spatial: [number, number, number] = [
    requiredDimension(shape, 1), requiredDimension(shape, 2),
    requiredDimension(shape, 3)
  ];
  if (rank === 4) {
    return spatial;
  }
  return [...spatial, requiredDimension(shape, 4)];
}

/** Insert a singleton batch axis while checking spatial dimensions. */
export function batchedImageShape(shape: readonly number[], rank: 4):
    [number, number, number, number];
export function batchedImageShape(shape: readonly number[], rank: 5):
    [number, number, number, number, number];
export function batchedImageShape(shape: readonly number[], rank: 4|5):
    [number, number, number, number]|[number, number, number, number, number] {
  if (shape.length !== rank - 1) {
    throw new Error(`Expected a rank-${rank - 1} unbatched image.`);
  }
  const spatial: [number, number, number, number] = [
    1, requiredDimension(shape, 0), requiredDimension(shape, 1),
    requiredDimension(shape, 2)
  ];
  if (rank === 4) {
    return spatial;
  }
  return [...spatial, requiredDimension(shape, 3)];
}

/** Preserve corner alignment only when the output axis has multiple pixels. */
export function resizeAxisScale(
    inputSize: number, outputSize: number, alignCorners: boolean): number {
  if (alignCorners && outputSize > 1) {
    return (inputSize - 1) / (outputSize - 1);
  }
  return inputSize / outputSize;
}

/** Read required shader metadata while preserving zero and empty strings. */
export function shaderEntry<T>(entries: readonly T[], index: number): NonNullable<T> {
  const entry = entries[index] ?? null;
  if (entry == null) {
    throw new Error(`Missing shader entry at index ${index}.`);
  }
  return entry;
}

/** Insert a singleton dimension using the backends' existing axis semantics. */
export function expandedShape(shape: readonly number[], dim: number): number[] {
  const inputRank = shape.length;
  const newShape = shape.slice();
  let axis = dim;
  if (dim < 0) {
    // Negative value is counted from the tail of rank.
    assert(
        -(inputRank + 1) <= dim,
        () => `Axis must be in the interval [${- (inputRank + 1)}, ${inputRank}]`);
    axis = inputRank + dim + 1;
  }
  newShape.splice(axis, 0, 1);
  return newShape;
}
