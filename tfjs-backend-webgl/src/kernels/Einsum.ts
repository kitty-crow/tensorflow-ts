/**
 * @license
 * Copyright 2021 Google LLC. All Rights Reserved.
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

import {backend_util, Einsum, EinsumAttrs, EinsumInputs, KernelConfig, KernelFunc, NamedTensorInfoMap, KernelAttributes, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';

import {multiply} from './Multiply';
import {reshape} from './Reshape';
import {sum} from './Sum';
import {transpose} from './Transpose';

// Keep the direct-call signature and check the registry's wider contract.
export function einsum(args: {inputs: EinsumInputs|NamedTensorInfoMap, backend: MathBackendWebGL, attrs: KernelAttributes<EinsumAttrs>}): TensorInfo;
export function einsum(args: Parameters<KernelFunc>[0]): TensorInfo;
export function einsum(
    args: Parameters<KernelFunc>[0]|{inputs: EinsumInputs|NamedTensorInfoMap, backend: MathBackendWebGL, attrs: KernelAttributes<EinsumAttrs>}): TensorInfo {
  const {backend, attrs} = args;
  if (!(backend instanceof MathBackendWebGL)) {
    throw new Error('Einsum requires a MathBackendWebGL backend.');
  }
  if (attrs == null || typeof attrs.equation !== 'string') {
    throw new Error('Einsum requires a string equation attribute.');
  }
  const inputs = backend_util.requireOrderedKernelInputs(args.inputs);
  const equation = attrs.equation;
  return backend_util.einsumTensorInfos(equation, inputs, {
    transpose: (x, perm) => transpose({inputs: {x}, backend, attrs: {perm}}),
    reshape: (x, shape) => reshape({inputs: {x}, backend, attrs: {shape}}),
    multiply: (a, b) => multiply({inputs: {a, b}, backend}) as TensorInfo,
    sum: (x, axis) => sum({inputs: {x}, backend, attrs: {axis, keepDims: false}}),
    dispose: t => backend.disposeIntermediateTensorInfo(t)
  });
}

export const einsumConfig: KernelConfig = {
  kernelName: Einsum,
  backendName: 'webgl',
  kernelFunc: einsum
};
