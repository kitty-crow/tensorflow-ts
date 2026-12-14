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

import {Fill, KernelConfig, requireKernelNumberArray, scalar, tensor1d} from '@tensorflow/tfjs';

import {NodeJSKernelBackend} from '../nodejs_kernel_backend';

export const fillConfig: KernelConfig = {
  kernelName: Fill,
  backendName: 'tensorflow',
  kernelFunc: (args) => {
    const backend = args.backend as NodeJSKernelBackend;
    const attrs = args.attrs ?? {};
    const shape = requireKernelNumberArray(attrs, 'shape');
    const value = attrs.value ?? null;
    if (typeof value !== 'number' && typeof value !== 'string') {
      throw new TypeError('Fill requires a number or string value.');
    }
    let dtype = attrs.dtype ?? null;

    // TODO(cais, nkreeger): Investigate whether backend can be made into
    // a dtype helper method. The underlying op kernel doesn't accept undefined
    // or null dtype.
    if (dtype == null) {
      dtype = (typeof value === 'number') ? 'float32' : 'string';
    }
    if (typeof dtype !== 'string' || (dtype !== 'float32' && dtype !== 'int32' &&
        dtype !== 'bool' && dtype !== 'complex64' && dtype !== 'string')) {
      throw new TypeError('Fill requires a supported dtype.');
    }
    const shapeTensor = tensor1d(shape, 'int32');
    const valueTensor = scalar(value, dtype);
    const opAttrs = [
      {
        name: 'T',
        type: backend.binding.TF_ATTR_TYPE,
        value: backend.getDTypeInteger(dtype)
      },
      {
        name: 'index_type',
        type: backend.binding.TF_ATTR_TYPE,
        value: backend.binding.TF_INT32
      }
    ];
    const res =
        backend.executeSingleOutput(Fill, opAttrs, [shapeTensor, valueTensor]);
    shapeTensor.dispose();
    valueTensor.dispose();
    return res;
  }
};
