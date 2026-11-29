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

import {AvgPoolAttrs, AvgPool3DAttrs, backend_util, KernelAttributes, TensorInfo} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from '../backend_webgpu';
import {Pool3DProgram} from '../pool_webgpu';
import {poolImpl} from './Pool_impl';

type PoolType = 'avg'|'max';

export function dispatchPool2D(args: {
  inputs: {x: TensorInfo}, backend: WebGPUBackend,
  attrs: KernelAttributes<AvgPoolAttrs>
}, poolType: PoolType): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  const {filterSize, strides, pad, dimRoundingMode = null} = attrs;
  const dilations = 1;
  const convInfo = backend_util.computePool2DInfo(
      x.shape as [number, number, number, number], filterSize, strides,
      dilations, pad, dimRoundingMode);

  return poolImpl(x, convInfo, poolType, backend);
}

export function dispatchPool3D(args: {
  inputs: {x: TensorInfo}, backend: WebGPUBackend,
  attrs: KernelAttributes<AvgPool3DAttrs>
}, poolType: PoolType): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  const {filterSize, strides, pad, dataFormat, dimRoundingMode = null} = attrs;
  const dilations: [number, number, number] = [1, 1, 1];

  const convInfo = backend_util.computePool3DInfo(
      x.shape as [number, number, number, number, number], filterSize, strides,
      dilations, pad, dimRoundingMode, dataFormat);
  const program = new Pool3DProgram(convInfo, poolType);
  const dimensions = [
    {
      type: 'int32',
      data: [convInfo.strideDepth, convInfo.strideHeight, convInfo.strideWidth]
    },
    {
      type: 'int32',
      data:
          [convInfo.padInfo.front, convInfo.padInfo.top, convInfo.padInfo.left]
    },
    {
      type: 'int32',
      data: [convInfo.inDepth, convInfo.inHeight, convInfo.inWidth]
    },
    {
      type: 'int32',
      data: [
        convInfo.effectiveFilterDepth, convInfo.effectiveFilterHeight,
        convInfo.effectiveFilterWidth
      ]
    }
  ];
  return backend.runWebGPUProgram(program, [x], x.dtype, dimensions);
}
