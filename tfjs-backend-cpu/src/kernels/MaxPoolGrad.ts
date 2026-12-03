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
import {backend_util, buffer, KernelConfig, KernelAttributes, MaxPoolGrad, MaxPoolGradAttrs, MaxPoolGradInputs, Rank, TensorInfo, TypedArray} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {assertNotComplex} from '../cpu_util';
import {maxPoolPositions, poolGrad2D} from '../utils/pool_utils';

export function maxPoolGrad(args: {
  inputs: MaxPoolGradInputs,
  backend: MathBackendCPU,
  attrs: KernelAttributes<MaxPoolGradAttrs>
}): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {dy, input, output} = inputs;
  const x = input;
  assertNotComplex([input, output], 'maxPoolGrad');
  const {filterSize, strides, pad, dimRoundingMode = null} = attrs;

  const convInfo = backend_util.computePool2DInfo(
      x.shape as [number, number, number, number], filterSize, strides,
      1 /* dilations */, pad, dimRoundingMode);
  const xValues = backend.requireValues(x.dataId) as TypedArray;
  const maxPosBuf = buffer(
      convInfo.outShape, x.dtype,
      maxPoolPositions(xValues, x.shape, x.dtype, convInfo).values);
  const dx =
      buffer<Rank.R4>(x.shape as [number, number, number, number], 'float32');

  const dyData = backend.requireValues(dy.dataId) as Float32Array;
  const dyBuf = buffer<Rank.R4>(
      dy.shape as [number, number, number, number], 'float32', dyData);

  poolGrad2D(dx, dyBuf, convInfo, {kind: 'max', positions: maxPosBuf});
  return backend.makeTensorInfo(dx.shape, dx.dtype, dx.values);
}

export const maxPoolGradConfig: KernelConfig = {
  kernelName: MaxPoolGrad,
  backendName: 'cpu',
  kernelFunc: maxPoolGrad
};
