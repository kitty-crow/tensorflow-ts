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

import {backend_util, Concat, ConcatAttrs, ConcatInputs, KernelConfig, KernelFunc, NamedTensorInfoMap, KernelAttributes, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {concatImpl} from './Concat_impl';
import {identity} from './Identity';

// Keep the direct-call signature and check the registry's wider contract.
export function concat(args: {inputs: ConcatInputs|NamedTensorInfoMap, attrs: KernelAttributes<ConcatAttrs>, backend: MathBackendWebGL}): TensorInfo;
export function concat(args: Parameters<KernelFunc>[0]): TensorInfo;
export function concat(
    args: Parameters<KernelFunc>[0]|{inputs: ConcatInputs|NamedTensorInfoMap, attrs: KernelAttributes<ConcatAttrs>, backend: MathBackendWebGL}): TensorInfo {
  const {backend, attrs} = args;
  if (!(backend instanceof MathBackendWebGL)) {
    throw new Error('Concat requires a MathBackendWebGL backend.');
  }
  if (attrs == null || typeof attrs.axis !== 'number') {
    throw new Error('Concat requires a number axis attribute.');
  }
  const inputs = backend_util.requireOrderedKernelInputs(args.inputs);
  const axis = attrs.axis;
  return backend_util.concatGpuTensorInfos(inputs, axis,
      (shape, dtype) => backend.makeTensorInfo(shape, dtype, []),
      x => identity({inputs: {x}, backend}),
      (tensors, concatAxis) => concatImpl(tensors, concatAxis, backend));
}

export const concatConfig: KernelConfig = {
  kernelName: Concat,
  backendName: 'webgl',
  kernelFunc: concat
};
