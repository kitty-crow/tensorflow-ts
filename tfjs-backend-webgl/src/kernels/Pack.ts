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

import {backend_util, KernelConfig, KernelFunc, NamedTensorInfoMap, KernelAttributes, Pack, PackAttrs, PackInputs, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {concat} from './Concat';
import {expandDims} from './ExpandDims';

// Keep the direct-call signature and check the registry's wider contract.
export function pack(args: {inputs: PackInputs|NamedTensorInfoMap, backend: MathBackendWebGL, attrs: KernelAttributes<PackAttrs>}): TensorInfo;
export function pack(args: Parameters<KernelFunc>[0]): TensorInfo;
export function pack(
    args: Parameters<KernelFunc>[0]|{inputs: PackInputs|NamedTensorInfoMap, backend: MathBackendWebGL, attrs: KernelAttributes<PackAttrs>}): TensorInfo {
  const {backend, attrs} = args;
  if (!(backend instanceof MathBackendWebGL)) {
    throw new Error('Pack requires a MathBackendWebGL backend.');
  }
  if (attrs == null || typeof attrs.axis !== 'number') {
    throw new Error('Pack requires a number axis attribute.');
  }
  const inputs = backend_util.requireOrderedKernelInputs(args.inputs);
  const axis = attrs.axis;

  return backend_util.packTensorInfos(inputs, axis,
      (input, dim) => expandDims({inputs: {input}, backend, attrs: {dim}}),
      (tensors, concatAxis) => concat({inputs: tensors, backend, attrs: {axis: concatAxis}}),
      t => backend.disposeIntermediateTensorInfo(t));
}

export const packConfig: KernelConfig = {
  kernelName: Pack,
  backendName: 'webgl',
  kernelFunc: pack
};
