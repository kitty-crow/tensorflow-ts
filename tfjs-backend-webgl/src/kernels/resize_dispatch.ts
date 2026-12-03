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

import {env, ResizeBilinearAttrs, TensorInfo} from '@tensorflow/tfjs-core';
import type {MathBackendWebGL} from '../backend_webgl';
import {ResizeBilinearProgram} from '../resize_bilinear_gpu';
import {ResizeBilinearPackedProgram} from '../resize_bilinear_packed_gpu';
import {ResizeNearestNeighborProgram} from '../resize_nearest_neighbor_gpu';
import {PackedNearestProgram} from '../resize_nearest_packed_gpu';

const programs = {
  bilinear: {packed: ResizeBilinearPackedProgram, unpacked: ResizeBilinearProgram},
  nearest: {packed: PackedNearestProgram, unpacked: ResizeNearestNeighborProgram}
};

/** Select a packed or unpacked program and retain each interpolation's dtype. */
export function dispatchResize(args: {
  inputs: {images: TensorInfo}, backend: Pick<MathBackendWebGL, 'runWebGLProgram'>,
  attrs: ResizeBilinearAttrs
}, mode: keyof typeof programs): TensorInfo {
  const {inputs: {images}, backend,
    attrs: {alignCorners, halfPixelCenters, size: [height, width]}} = args;
  const packed = env().getBool('WEBGL_PACK_IMAGE_OPERATIONS');
  const Program = packed ? programs[mode].packed : programs[mode].unpacked;
  const program = new Program(
      images.shape as [number, number, number, number], height, width,
      alignCorners, halfPixelCenters);
  return backend.runWebGLProgram(program, [images],
      mode === 'bilinear' ? 'float32' : images.dtype);
}
