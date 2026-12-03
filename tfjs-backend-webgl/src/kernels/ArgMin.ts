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

import {ArgMin, ArgMinAttrs, ArgMinInputs, KernelConfig, KernelAttributes, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {runArgKernel} from '../kernel_utils/arg_min_max';

export function argMin(
    args:
        {inputs: ArgMinInputs, backend: MathBackendWebGL, attrs: KernelAttributes<ArgMinAttrs>}):
    TensorInfo {
  return runArgKernel(args, 'min');
}

export const argMinConfig: KernelConfig = {
  kernelName: ArgMin,
  backendName: 'webgl',
  kernelFunc: argMin
};
