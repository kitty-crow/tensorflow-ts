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

import {backend_util, BatchToSpaceND, BatchToSpaceNDAttrs, BatchToSpaceNDInputs, KernelConfig, KernelAttributes, TensorInfo, util} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';

import {reshape} from './Reshape';
import {slice} from './Slice';
import {transpose} from './Transpose';

export const batchToSpaceND = (args: {
  inputs: BatchToSpaceNDInputs,
  backend: MathBackendWebGL,
  attrs: KernelAttributes<BatchToSpaceNDAttrs>
}): TensorInfo => {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  const {blockShape, crops} = attrs;

  util.assert(
      x.shape.length <= 4,
      () => 'batchToSpaceND for rank > 4 with a WebGL backend not ' +
          'implemented yet');
  const {reshaped, permuted, flattened: reshapedPermuted} =
      backend_util.spaceBatchGeometry(x.shape, blockShape, true);
  const sliceBeginCoords =
      backend_util.getSliceBeginCoords(crops, blockShape.length);
  const sliceSize =
      backend_util.getSliceSize(reshapedPermuted, crops, blockShape.length);

  const toDispose: TensorInfo[] = [];

  const reshapedIntermediate =
      reshape({inputs: {x}, backend, attrs: {shape: reshaped}});
  const transposedIntermediate = transpose(
      {inputs: {x: reshapedIntermediate}, backend, attrs: {perm: permuted}});
  const reshapedIntermediate2 = reshape({
    inputs: {x: transposedIntermediate},
    backend,
    attrs: {shape: reshapedPermuted}
  });
  const sliced = slice({
    inputs: {x: reshapedIntermediate2},
    backend,
    attrs: {begin: sliceBeginCoords, size: sliceSize}
  });

  toDispose.push(reshapedIntermediate);
  toDispose.push(transposedIntermediate);
  toDispose.push(reshapedIntermediate2);

  toDispose.forEach(t => backend.disposeIntermediateTensorInfo(t));

  return sliced;
};

export const batchToSpaceNDConfig: KernelConfig = {
  kernelName: BatchToSpaceND,
  backendName: 'webgl',
  kernelFunc: batchToSpaceND
};
