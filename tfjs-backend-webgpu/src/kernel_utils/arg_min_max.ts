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

import {backend_util, TensorInfo} from '@tensorflow/tfjs-core';

import {ArgMinMaxProgram} from '../argminmax_webgpu';
import type {WebGPUBackend} from '../backend_webgpu';
import {transpose} from '../kernels/Transpose';

/** Dispatch argument reductions through the shared axis and ownership policy. */
export function runArgKernel(
    args: {inputs: {x: TensorInfo}, backend: WebGPUBackend,
      attrs: {axis: number}}, mode: 'max'|'min'): TensorInfo {
  const {inputs: {x}, backend, attrs: {axis}} = args;
  return backend_util.runArgReduction(x, axis, mode, {
    transpose: (input, perm) => transpose({inputs: {x: input}, backend, attrs: {perm}}),
    reduce: (input, innerAxis, kind) => {
      const program = new ArgMinMaxProgram(input.shape, innerAxis, kind);
      const initial = kind === 'max' ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
      const uniforms = [{type: 'float32', data: [initial]}];
      return backend.runWebGPUProgram(program, [input], 'int32', uniforms);
    },
    dispose: input => { backend.disposeData(input.dataId); }
  });
}
