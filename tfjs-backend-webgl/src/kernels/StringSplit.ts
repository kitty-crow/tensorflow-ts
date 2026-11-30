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

import {KernelConfig, KernelAttributes, StringSplit, StringSplitAttrs, StringSplitInputs, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {stringSplitFromStorageCPU} from '../kernel_utils/shared';

export function stringSplit(args: {
  inputs: StringSplitInputs,
  backend: MathBackendWebGL,
  attrs: KernelAttributes<StringSplitAttrs>
}): [TensorInfo, TensorInfo, TensorInfo] {
  return stringSplitFromStorageCPU(
      args.inputs, args.attrs, dataId => args.backend.readSync(dataId),
      (shape, dtype, values) => args.backend.makeTensorInfo(shape, dtype, values));
}

export const stringSplitConfig: KernelConfig = {
  kernelName: StringSplit,
  backendName: 'webgl',
  kernelFunc: stringSplit,
};
