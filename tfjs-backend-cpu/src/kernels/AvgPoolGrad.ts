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
import {AvgPoolGrad, AvgPoolGradAttrs, AvgPoolGradInputs, backend_util, buffer, KernelConfig, KernelAttributes, Rank, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {assertNotComplex} from '../cpu_util';
import {poolGrad2D} from '../utils/pool_utils';

export function avgPoolGrad(args: {
  inputs: AvgPoolGradInputs,
  backend: MathBackendCPU,
  attrs: KernelAttributes<AvgPoolGradAttrs>
}): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {dy, input} = inputs;
  const x = input;
  assertNotComplex([dy, input], 'avgPoolGrad');
  const {filterSize, strides, pad} = attrs;

  const convInfo = backend_util.computePool2DInfo(
      x.shape as [number, number, number, number], filterSize, strides,
      1 /* dilations */, pad);
  const {filterHeight, filterWidth} = convInfo;
  const dx =
      buffer<Rank.R4>(x.shape as [number, number, number, number], 'float32');

  const avgMultiplier = 1 / (filterHeight * filterWidth);

  const dyData = backend.requireValues(dy.dataId) as Float32Array;
  const dyBuf = buffer<Rank.R4>(
      dy.shape as [number, number, number, number], 'float32', dyData);

  poolGrad2D(dx, dyBuf, convInfo, {kind: 'avg', multiplier: avgMultiplier});
  return backend.makeTensorInfo(dx.shape, dx.dtype, dx.values);
}

export const avgPoolGradConfig: KernelConfig = {
  kernelName: AvgPoolGrad,
  backendName: 'cpu',
  kernelFunc: avgPoolGrad
};
