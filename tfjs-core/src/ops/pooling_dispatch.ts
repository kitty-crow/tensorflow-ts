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

import {ENGINE} from '../engine';
import {KernelAttributes} from '../kernel_registry';
import {AvgPool, AvgPool3D, AvgPool3DAttrs, AvgPoolAttrs, MaxPool, MaxPool3D} from '../kernel_names';
import {Tensor, Tensor3D, Tensor4D, Tensor5D} from '../tensor';
import {assert} from '../util';

import {batchImage5D} from './batch_image';
import {cast} from './cast';
import {checkPadOnDimRoundingMode, validatePool3DRankAndFormat} from './conv_util';
import {reshape} from './reshape';
import {unbatchedShape} from './shape_dimension';

/** Preserve the average pool cast and restore an inserted image batch axis. */
export function dispatchPool2D<T extends Tensor3D|Tensor4D>(
    kernel: typeof AvgPool|typeof MaxPool, x: Tensor4D,
    attrs: KernelAttributes<AvgPoolAttrs>, unbatched: boolean): T {
  let result = ENGINE.runKernel<T>(kernel, {x}, attrs);
  if (kernel === AvgPool) {
    result = cast(result, x.dtype);
  }
  return unbatched ? reshape(result, unbatchedShape(result.shape, 4)) as T : result;
}

/** Share 3D pooling dispatch while retaining average-only stride validation. */
export function dispatchPool3D<T extends Tensor4D|Tensor5D>(
    kernel: typeof AvgPool3D|typeof MaxPool3D, input: Tensor,
    attrs: KernelAttributes<AvgPool3DAttrs>): T {
  const {tensor: x, reshaped} = batchImage5D(input);
  const operation = kernel === AvgPool3D ? 'avgPool3d' : 'maxPool3d';
  const {strides, pad, dimRoundingMode = null, dataFormat} = attrs;
  validatePool3DRankAndFormat(operation, x.rank, dataFormat);
  if (kernel === AvgPool3D) {
    assert(
        (typeof strides === 'number' && strides > 0) ||
            (Array.isArray(strides) && strides[0] > 0 && strides[1] > 0 &&
             strides[2] > 0),
        () => `Error in avgPool3d: Stride must be > 0, but got '${strides}'`);
  }
  checkPadOnDimRoundingMode(operation, pad, dimRoundingMode);
  let result = ENGINE.runKernel<T>(kernel, {x}, attrs);
  if (kernel === AvgPool3D) {
    result = cast(result, x.dtype);
  }
  return reshaped ? reshape(result, unbatchedShape(result.shape, 5)) as T : result;
}
