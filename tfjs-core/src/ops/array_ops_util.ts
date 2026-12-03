/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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

import {requiredProperty} from '../util_base';
import {requiredDimension} from './shape_dimension';

/**
 * Gets the new shape of the input Tensor after it's been reshaped
 * to:
 * [blockShape[0], ..., blockShape[M-1], batch / prod(blockShape),
 * inputShape[1], ..., inputShape[N-1]]
 *
 * See step 1: https://www.tensorflow.org/api_docs/python/tf/batch_to_space_nd
 */
export function getReshaped(
    inputShape: number[], blockShape: number[], prod: number,
    batchToSpace = true): number[] {
  let reshaped: number[] = [];
  if (batchToSpace) {
    reshaped = reshaped.concat(blockShape.slice(0));
    reshaped.push(requiredDimension(inputShape, 0) / prod);
    reshaped = reshaped.concat(inputShape.slice(1));
  } else {
    reshaped = reshaped.concat(requiredDimension(inputShape, 0));
    const spatialLength = blockShape.length;
    for (let i = 0; i < spatialLength; ++i) {
      reshaped =
          reshaped.concat([requiredDimension(inputShape, i + 1) / requiredDimension(blockShape, i), requiredDimension(blockShape, i)]);
    }
    reshaped = reshaped.concat(inputShape.slice(spatialLength + 1));
  }
  return reshaped;
}

/**
 * Gets the permutation that will transpose the dimensions of the
 * reshaped tensor to shape:
 *
 * [batch / prod(block_shape),inputShape[1], blockShape[0], ...,
 * inputShape[M], blockShape[M-1],inputShape[M+1], ..., inputShape[N-1]]
 *
 * see step 2: https://www.tensorflow.org/api_docs/python/tf/batch_to_space_nd
 */
/** Permutation for a batch-to-space reshape. */
function batchToSpacePermutation(
    reshapedRank: number, blockShapeRank: number): number[] {
  const permuted = [blockShapeRank];
  for (let i = blockShapeRank + 1; i < reshapedRank; ++i) {
    permuted.push(i);
    if (i <= 2 * blockShapeRank) {
      permuted.push(i - (blockShapeRank + 1));
    }
  }
  return permuted;
}

/** Permutation for a space-to-batch reshape. */
function spaceToBatchPermutation(
    reshapedRank: number, blockShapeRank: number): number[] {
  const permutedBeforeBatch: number[] = [];
  const permutedAfterBatch: number[] = [];
  for (let i = 1; i < reshapedRank; ++i) {
    if (i >= blockShapeRank * 2 + 1 || i % 2 === 1) {
      permutedAfterBatch.push(i);
    } else {
      permutedBeforeBatch.push(i);
    }
  }
  return [...permutedBeforeBatch, 0, ...permutedAfterBatch];
}

export function getPermuted(
    reshapedRank: number, blockShapeRank: number,
    batchToSpace = true): number[] {
  return batchToSpace ?
      batchToSpacePermutation(reshapedRank, blockShapeRank) :
      spaceToBatchPermutation(reshapedRank, blockShapeRank);
}

/**
 * Gets the shape of the reshaped and permuted input Tensor before any cropping
 * is applied.  The new shape will be:
 *
 * [batch / prod(blockShape),inputShape[1] * blockShape[0], ...,
 * inputShape[M] * blockShape[M-1],inputShape[M+1], ..., inputShape[N-1]]
 *
 * See step 3: https://www.tensorflow.org/api_docs/python/tf/batch_to_space_nd
 */
export function getReshapedPermuted(
    inputShape: number[], blockShape: number[], prod: number,
    batchToSpace = true): number[] {
  const reshapedPermuted: number[] = [];

  if (batchToSpace) {
    reshapedPermuted.push(requiredDimension(inputShape, 0) / prod);
  } else {
    reshapedPermuted.push(requiredDimension(inputShape, 0) * prod);
  }

  for (let i = 1; i < inputShape.length; ++i) {
    const dimension = i > blockShape.length ? requiredDimension(inputShape, i) :
        batchToSpace ? requiredDimension(blockShape, i - 1) * requiredDimension(inputShape, i) :
                       requiredDimension(inputShape, i) / requiredDimension(blockShape, i - 1);
    reshapedPermuted.push(dimension);
  }

  return reshapedPermuted;
}

/**
 * Converts the crops argument into the beginning coordinates of a slice
 * operation.
 */
export function getSliceBeginCoords(
    crops: number[][], blockShape: number): number[] {
  const sliceBeginCoords = [0];
  for (let i = 0; i < blockShape; ++i) {
    const crop = requiredProperty(crops, i,
        () => new Error(`Missing crop at index ${i}.`));
    sliceBeginCoords.push(requiredDimension(crop, 0));
  }
  return sliceBeginCoords;
}

/**
 * Converts the crops argument into the size of a slice operation.  When
 * combined with getSliceBeginCoords this function allows the reshaped and
 * permuted Tensor to be cropped to its final output shape of:
 *
 * inputShape[1] * blockShape[0] - crops[0,0] - crops[0,1], ...,
 * inputShape[M] * blockShape[M-1] -crops[M-1,0] -
 * crops[M-1,1],inputShape[M+1], ..., inputShape[N-1]]
 *
 * See step 4: https://www.tensorflow.org/api_docs/python/tf/batch_to_space_nd
 */
export function getSliceSize(
    uncroppedShape: number[], crops: number[][], blockShape: number): number[] {
  const sliceSize = uncroppedShape.slice(0, 1);
  for (let i = 0; i < blockShape; ++i) {
    const crop = requiredProperty(crops, i,
        () => new Error(`Missing crop at index ${i}.`));
    sliceSize.push(requiredDimension(uncroppedShape, i + 1) - requiredDimension(crop, 0) -
        requiredDimension(crop, 1));
  }

  return sliceSize;
}

/** Whether the requested range is empty under TensorFlow.js range semantics. */
export function isEmptyRange(start: number, stop: number, step: number): boolean {
  return start === stop || (start < stop && step < 0) ||
      (stop < start && step > 1);
}

/** A descending range with the default unit step runs backwards. */
export function effectiveRangeStep(start: number, stop: number, step: number): number {
  return stop < start && step === 1 ? -1 : step;
}

/** Geometry shared by space/batch transformations, independently of storage. */
export function spaceBatchGeometry(
    shape: number[], blockShape: number[], batchToSpace: boolean) {
  const prod = blockShape.reduce((a, b) => a * b);
  const reshaped = getReshaped(shape, blockShape, prod, batchToSpace);
  return {
    reshaped,
    permuted: getPermuted(reshaped.length, blockShape.length, batchToSpace),
    flattened: getReshapedPermuted(shape, blockShape, prod, batchToSpace)
  };
}

/** Complete spatial padding with the unchanged batch and remaining axes. */
export function spatialPaddings(
    rank: number, blockRank: number, paddings: number[][]): Array<[number, number]> {
  const complete: Array<[number, number]> = [[0, 0]];
  complete.push(...paddings as Array<[number, number]>);
  for (let i = 1 + blockRank; i < rank; ++i) {
    complete.push([0, 0]);
  }
  return complete;
}
