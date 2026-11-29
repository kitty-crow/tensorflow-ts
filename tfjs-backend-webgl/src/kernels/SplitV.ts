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

import {backend_util, KernelConfig, KernelAttributes, SplitV, SplitVAttrs, SplitVInputs, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {slice} from './Slice';

export function splitV(
    args:
        {inputs: SplitVInputs, backend: MathBackendWebGL, attrs: KernelAttributes<SplitVAttrs>}):
    TensorInfo[] {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  return backend_util.splitTensorInfo(
      x, attrs, (begin, size) => slice({inputs: {x}, backend, attrs: {begin, size}}));
}

export const splitVConfig: KernelConfig = {
  kernelName: SplitV,
  backendName: 'webgl',
  kernelFunc: splitV
};
