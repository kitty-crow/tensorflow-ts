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

import {backend_util, KernelConfig, Range, requireKernelNumber, scalar, zeros} from '@tensorflow/tfjs';

import {createTensorsTypeOpAttr, NodeJSKernelBackend} from '../nodejs_kernel_backend';

export const rangeConfig: KernelConfig = {
  kernelName: Range,
  backendName: 'tensorflow',
  kernelFunc: (args) => {
    const backend = args.backend as NodeJSKernelBackend;
    const attrs = args.attrs ?? {};
    const start = requireKernelNumber(attrs, 'start');
    const stop = requireKernelNumber(attrs, 'stop');
    const step = requireKernelNumber(attrs, 'step');
    const dtype = attrs.dtype ?? null;
    if (typeof dtype !== 'string' || (dtype !== 'float32' && dtype !== 'int32')) {
      throw new TypeError('Range requires a float32 or int32 dtype.');
    }

    // TensorFlow.js specific allowances
    if (backend_util.isEmptyRange(start, stop, step)) {
      return zeros([0], dtype);
    }

    const effectiveStep = backend_util.effectiveRangeStep(start, stop, step);
    const opAttrs = [createTensorsTypeOpAttr('Tidx', dtype)];
    const startTensor = scalar(start, dtype);
    const stopTensor = scalar(stop, dtype);
    const stepTensor = scalar(effectiveStep, dtype);
    const res = backend.executeSingleOutput(
        Range, opAttrs, [startTensor, stopTensor, stepTensor]);

    startTensor.dispose();
    stopTensor.dispose();
    stepTensor.dispose();

    return res;
  }
};
