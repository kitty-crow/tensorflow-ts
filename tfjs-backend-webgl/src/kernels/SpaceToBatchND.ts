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

import {backend_util, KernelConfig, KernelAttributes, SpaceToBatchND, SpaceToBatchNDAttrs, SpaceToBatchNDInputs, TensorInfo, util} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';

import {padV2} from './PadV2';
import {reshape} from './Reshape';
import {transpose} from './Transpose';

export const spaceToBatchND = (args: {
  inputs: SpaceToBatchNDInputs,
  backend: MathBackendWebGL,
  attrs: KernelAttributes<SpaceToBatchNDAttrs>
}): TensorInfo => {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  const {blockShape, paddings} = attrs;

  util.assert(
      x.shape.length <= 4,
      () => 'spaceToBatchND for rank > 4 with a WebGL backend not ' +
          'implemented yet');

  const completePaddings =
      backend_util.spatialPaddings(x.shape.length, blockShape.length, paddings);

  const toDispose: TensorInfo[] = [];

  const paddedX = padV2({
    inputs: {x},
    backend,
    attrs: {paddings: completePaddings, constantValue: 0}
  });

  const {reshaped: reshapedPaddedShape,
    permuted: permutedReshapedPaddedPermutation, flattened: flattenShape} =
      backend_util.spaceBatchGeometry(paddedX.shape, blockShape, false);

  const reshapedPaddedX = reshape(
      {inputs: {x: paddedX}, backend, attrs: {shape: reshapedPaddedShape}});

  const paddedXT = transpose({
    inputs: {x: reshapedPaddedX},
    backend,
    attrs: {perm: permutedReshapedPaddedPermutation}
  });

  const result =
      reshape({inputs: {x: paddedXT}, backend, attrs: {shape: flattenShape}});

  toDispose.push(paddedX);
  toDispose.push(reshapedPaddedX);
  toDispose.push(paddedXT);

  toDispose.forEach(t => backend.disposeIntermediateTensorInfo(t));

  return result;
};

export const spaceToBatchNDConfig: KernelConfig = {
  kernelName: SpaceToBatchND,
  backendName: 'webgl',
  kernelFunc: spaceToBatchND
};
