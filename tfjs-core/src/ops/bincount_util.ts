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

import {Tensor} from '../tensor';
import {convertToTensor} from '../tensor_util_env';
import {TensorLike} from '../types';
import * as util from '../util';

type BincountOperand = Pick<Tensor, 'dtype'|'rank'|'size'|'shape'>;

/** Convert both operands before validating the shared counting contract. */
export function prepareBincountInputs(
    opName: 'bincount'|'denseBincount', x: Tensor|TensorLike,
    weights: Tensor|TensorLike, size: number): {x: Tensor, weights: Tensor} {
  const input = convertToTensor(x, 'x', opName);
  const inputWeights = convertToTensor(weights, 'weights', opName);
  validateBincountInputs(opName, input, inputWeights, size);
  return {x: input, weights: inputWeights};
}

/** Validate the common counting contract, preserving each operation's rank
 * policy, error text and validation order. */
export function validateBincountInputs(
    opName: 'bincount'|'denseBincount', x: BincountOperand,
    weights: BincountOperand, size: number): void {
  util.assert(
      x.dtype === 'int32',
      () => `Error in ${opName}: input dtype must be int32, but got ${x.dtype}`);
  if (opName === 'denseBincount') {
    util.assert(
        x.rank <= 2,
        () => `Error in denseBincount: input must be at most rank 2, but got rank ${x.rank}.`);
  }
  util.assert(size >= 0, () => `size must be non-negative, but got ${size}.`);
  util.assert(
      weights.size === x.size || weights.size === 0,
      () => opName === 'bincount' ?
          `Error in bincount: weights must have the same size as input or0-length, but got input shape: ${x.shape}, weights shape: ${weights.shape}.` :
          `Error in denseBincount: weights must have the same shape as x or 0-length, but got x shape: ${x.shape}, weights shape: ${weights.shape}.`);
}
