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

import {buffer, DataType, Rank, TensorBuffer, TypedArray, util} from '@tensorflow/tfjs-core';

export function bincountImpl(
    xVals: TypedArray, weightsVals: TypedArray, weightsDtype: DataType,
    weightsShape: number[], size: number, binaryOutput = false): TypedArray {
  const weightsSize = util.sizeFromShape(weightsShape);
  const outVals = util.makeZerosTypedArray(size, weightsDtype) as TypedArray;

  for (let i = 0; i < xVals.length; i++) {
    const value = util.requiredNumericEntry(xVals, i);
    if (value < 0) {
      throw new Error('Input x must be non-negative!');
    }

    if (value >= size) {
      continue;
    }

    if (binaryOutput) {
      outVals[value] = 1;
      continue;
    }
    const weight = weightsSize > 0 ? util.requiredNumericEntry(weightsVals, i) : 1;
    outVals[value] = util.requiredNumericEntry(outVals, value) + weight;
  }

  return outVals;
}

export function bincountReduceImpl<R extends Rank>(
    xBuf: TensorBuffer<R>, weightsBuf: TensorBuffer<R>, size: number,
    binaryOutput = false): TensorBuffer<R> {
  const numRows = util.requiredNumericEntry(xBuf.shape, 0);
  const numCols = util.requiredNumericEntry(xBuf.shape, 1);

  const outBuf = buffer([numRows, size], weightsBuf.dtype);

  for (let i = 0; i < numRows; i++) {
    for (let j = 0; j < numCols; j++) {
      const value = xBuf.get(i, j);
      if (value < 0) {
        throw new Error('Input x must be non-negative!');
      }

      if (value >= size) {
        continue;
      }

      if (binaryOutput) {
        outBuf.set(1, i, value);
        continue;
      }
      const weight = weightsBuf.size > 0 ? weightsBuf.get(i, j) : 1;
      outBuf.set(outBuf.get(i, value) + weight, i, value);
    }
  }

  return outBuf as TensorBuffer<R>;
}
