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
import {Tensor1D, Tensor4D} from '../tensor';
import {Rank, TensorLike} from '../types';

import {batchNorm} from './batchnorm';
import {prepareRankedBatchNormInputs} from './batchnorm_util';
import {op} from './operation';

/**
 * Batch normalization, strictly for 4D. For the more relaxed version, see
 * `tf.batchNorm`.
 *
 * @param x The input Tensor.
 * @param mean A mean Tensor.
 * @param variance A variance Tensor.
 * @param offset An offset Tensor.
 * @param scale A scale Tensor.
 * @param varianceEpsilon A small float number to avoid dividing by 0.
 */
function batchNorm4d_(
    x: Tensor4D|TensorLike, mean: Tensor4D|Tensor1D|TensorLike,
    variance: Tensor4D|Tensor1D|TensorLike,
    offset: Tensor4D|Tensor1D|TensorLike|null = null, scale: Tensor4D|Tensor1D|TensorLike|null = null,
    varianceEpsilon: number|null = null): Tensor4D {
  const inputs = prepareRankedBatchNormInputs<Rank.R4>(
      4, x, mean, variance, offset, scale);
  return batchNorm(inputs.x, inputs.mean, inputs.variance, inputs.offset,
      inputs.scale, varianceEpsilon);
}

export const batchNorm4d = /* @__PURE__ */ op({batchNorm4d_});
