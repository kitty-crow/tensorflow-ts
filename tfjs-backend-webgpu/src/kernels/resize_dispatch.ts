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

import {ResizeBilinearAttrs, TensorInfo} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from '../backend_webgpu';
import {ResizeBilinearProgram} from '../resize_bilinear_webgpu';
import {ResizeNearestNeighborProgram} from '../resize_nearest_neighbor_webgpu';

/** Uniforms share alignment offsets, but interpolation uses different sampling. */
export function dispatchResize(args: {
  inputs: {images: TensorInfo}, backend: Pick<WebGPUBackend, 'runWebGPUProgram'>,
  attrs: ResizeBilinearAttrs
}, mode: 'bilinear'|'nearest'): TensorInfo {
  const {inputs: {images}, backend,
    attrs: {alignCorners, halfPixelCenters, size: [height, width]}} = args;
  const adjust = [height, width].map(dim => alignCorners && dim > 1 ? 1 : 0);
  const shape = images.shape as [number, number, number, number];
  const program = mode === 'bilinear' ?
      new ResizeBilinearProgram(shape, height, width) :
      new ResizeNearestNeighborProgram(shape, height, width, halfPixelCenters);
  const offsetEnabled = mode === 'bilinear' ? halfPixelCenters : alignCorners;
  const uniformData = [
    {type: 'float32', data: adjust},
    {type: 'float32', data: [offsetEnabled ? 0.5 : 0.0]}
  ];
  return backend.runWebGPUProgram(program, [images],
      mode === 'bilinear' ? 'float32' : images.dtype, uniformData);
}
