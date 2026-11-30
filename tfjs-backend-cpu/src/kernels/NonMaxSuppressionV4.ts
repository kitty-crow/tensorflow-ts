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

import {backend_util, KernelConfig, KernelAttributes, NonMaxSuppressionV4, NonMaxSuppressionV4Attrs, NonMaxSuppressionV4Inputs, TensorInfo} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {readNonMaxSuppressionInputs} from './non_max_suppression_util';

export function nonMaxSuppressionV4(args: {
  inputs: NonMaxSuppressionV4Inputs,
  backend: MathBackendCPU,
  attrs: KernelAttributes<NonMaxSuppressionV4Attrs>
}): [TensorInfo, TensorInfo] {
  const {inputs, backend, attrs} = args;
  const {boxes, scores} = inputs;
  const {maxOutputSize, iouThreshold, scoreThreshold, padToMaxOutputSize} = attrs;
  const values = readNonMaxSuppressionInputs(boxes, scores, backend, 'NonMaxSuppressionPadded');
  return backend_util.runNmsV4Kernel(
      values, {maxOutputSize, iouThreshold, scoreThreshold, padToMaxOutputSize}, backend);
}
export const nonMaxSuppressionV4Config: KernelConfig = {
  kernelName: NonMaxSuppressionV4,
  backendName: 'cpu',
  kernelFunc: nonMaxSuppressionV4
};
