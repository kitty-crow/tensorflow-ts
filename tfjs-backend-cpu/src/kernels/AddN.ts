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

import {AddN, backend_util, AddNInputs, buffer, KernelConfig, KernelFunc, NamedTensorInfoMap, Tensor, TensorInfo, TypedArray} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {assertNotComplex} from '../cpu_util';

// Keep the direct-call signature and check the registry's wider contract.
export function addN(args: {inputs: AddNInputs|NamedTensorInfoMap, backend: MathBackendCPU}): TensorInfo;
export function addN(args: Parameters<KernelFunc>[0]): TensorInfo;
export function addN(
    args: Parameters<KernelFunc>[0]|{inputs: AddNInputs|NamedTensorInfoMap, backend: MathBackendCPU}): TensorInfo {
  const {backend} = args;
  if (!(backend instanceof MathBackendCPU)) {
    throw new Error('AddN requires a MathBackendCPU backend.');
  }
  const inputs = backend_util.requireOrderedKernelInputs(args.inputs);
  const tensors = inputs as Tensor[];

  assertNotComplex(inputs, 'addN');

  const vals =
      tensors.map(t => backend.requireValues(t.dataId) as TypedArray);
  const first = backend_util.requiredKernelEntry(tensors, 0);
  const outBuf = buffer(first.shape, first.dtype as 'float32');
  const outVals = outBuf.values;
  for (const currVals of vals) {
    for (let j = 0; j < outVals.length; j++) {
      outVals[j] = backend_util.requiredKernelEntry(outVals, j) +
          backend_util.requiredKernelEntry(currVals, j);
    }
  }

  return backend.makeTensorInfo(outBuf.shape, outBuf.dtype, outBuf.values);
}

export const addNConfig: KernelConfig = {
  kernelName: AddN,
  backendName: 'cpu',
  kernelFunc: addN
};
