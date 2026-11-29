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
import { TensorInfo } from '../tensor_info';
import {Tensor} from '../tensor';
import {assert, parseAxisParam} from '../util';
import {SplitVAttrs} from '../kernel_names';
import {requiredDimension} from './shape_dimension';

/**
 * Prepare the split size array. When the input is a number, the axis is evenly
 * divided among the split size. When the input contains the negative value, the
 * rest of the axis is allocated toward that.
 */
export function prepareSplitSize(
    x: Tensor|TensorInfo, numOrSizeSplits: number[]|number,
    axis = 0): number[] {
  if (typeof numOrSizeSplits === 'number') {
    assert(
        requiredDimension(x.shape, axis) % numOrSizeSplits === 0,
        () => 'Number of splits must evenly divide the axis.');
    return new Array<number>(numOrSizeSplits)
        .fill(requiredDimension(x.shape, axis) / numOrSizeSplits);
  }

  const numOfNegs = numOrSizeSplits.reduce((count, value) => {
    if (value === -1) {
      count += 1;
    }
    return count;
  }, 0);
  assert(
      numOfNegs <= 1,
      () => 'There should be only one negative value in split array.');
  const negIndex = numOrSizeSplits.indexOf(-1);
  // Allow the number of split array to be -1, which indicates the rest
  // of dimension is allocated to that split.
  if (negIndex !== -1) {
    const total = numOrSizeSplits.reduce((a, b) => b > 0 ? a + b : a);
    numOrSizeSplits[negIndex] = requiredDimension(x.shape, axis) - total;
  }
  assert(
      requiredDimension(x.shape, axis) === numOrSizeSplits.reduce((a, b) => a + b),
      () => 'The sum of sizes must match the size of the axis dimension.');
  return numOrSizeSplits;
}

/** Dispatch the same ordered slices for each backend, retaining its own slice implementation. */
export function splitTensorInfo(
    x: TensorInfo, attrs: SplitVAttrs,
    dispatchSlice: (begin: number[], size: number[]) => TensorInfo): TensorInfo[] {
  const {numOrSizeSplits, axis: requestedAxis} = attrs;
  const axis = requiredDimension(parseAxisParam(requestedAxis, x.shape), 0);
  const splitSizes = prepareSplitSize(x, numOrSizeSplits, axis);
  const begin = new Array<number>(x.shape.length).fill(0);
  const size = x.shape.slice();
  let offset = 0;
  return splitSizes.map(s => {
    begin[axis] = offset;
    const sliceSize = [...size];
    sliceSize[axis] = s;
    const result = dispatchSlice(begin, sliceSize);
    offset += s;
    return result;
  });
}
