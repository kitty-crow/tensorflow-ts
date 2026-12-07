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

import {backend_util, env, TensorInfo, TypedArray} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {requireTextureValues} from '../tex_util';
import {transposeImplCPU} from '../kernel_utils/shared';
import {TransposeProgram} from '../transpose_gpu';
import {TransposePackedProgram} from '../transpose_packed_gpu';

export function transposeImpl(
    x: TensorInfo, perm: number[], backend: MathBackendWebGL): TensorInfo {
  const program = env().getBool('WEBGL_PACK_ARRAY_OPERATIONS') ?
      new TransposePackedProgram(x.shape, perm) :
      new TransposeProgram(x.shape, perm);
  return backend.runWebGLProgram(program, [x], x.dtype);
}

/** Transpose a reduction input on the device selected by its caller. */
export function transposeReductionInput(
    x: TensorInfo, perm: number[], backend: MathBackendWebGL,
    shouldExecuteOnCPU: boolean): TensorInfo {
  if (!shouldExecuteOnCPU) {
    return transposeImpl(x, perm, backend);
  }
  const values = requireTextureValues(backend.texData.get(x.dataId)) as TypedArray;
  const shape = backend_util.permutedShape(x.shape, perm);
  const transposed = transposeImplCPU(values, x.shape, x.dtype, perm, shape);
  const result = backend.makeTensorInfo(shape, x.dtype);
  backend.texData.get(result.dataId).values = transposed;
  return result;
}

export {transposeImplCPU};
