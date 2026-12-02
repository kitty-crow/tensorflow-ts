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

import {backend_util, Conv3DBackpropFilterV2, Conv3DBackpropFilterV2Attrs, Conv3DBackpropFilterV2Inputs, KernelConfig, KernelAttributes, TensorBuffer, TensorInfo, TypedArray, util} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {assertNotComplex, filterOutputRange, rankFiveStrides, requiredCpuEntry} from '../cpu_util';

export function conv3DBackpropFilterV2(args: {
  inputs: Conv3DBackpropFilterV2Inputs,
  backend: MathBackendCPU,
  attrs: KernelAttributes<Conv3DBackpropFilterV2Attrs>
}): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {x, dy} = inputs;
  const {strides, pad, filterShape} = attrs;

  assertNotComplex([x, dy], 'conv3dBackpropFilterV2');

  const xStrides = util.computeStrides(x.shape);
  const dyStrides = util.computeStrides(dy.shape);

  const convInfo = backend_util.computeConv3DInfo(
      x.shape as [number, number, number, number, number], filterShape, strides,
      1 /* dilations */, pad);

  const {strideDepth, strideHeight, strideWidth, filterDepth, filterHeight, filterWidth} = convInfo;

  const dw = new TensorBuffer(convInfo.filterShape, 'float32');
  const dwValues = dw.values;
  const [dwS0, dwS1, dwS2, dwS3] = rankFiveStrides(dw.strides);
  const dyValues = backend.requireValues(dy.dataId) as TypedArray;
  const dySteps = rankFiveStrides(dyStrides);
  const xValues = backend.requireValues(x.dataId) as TypedArray;
  const xSteps = rankFiveStrides(xStrides);
  const volume = {xValues, dyValues, xSteps, dySteps, convInfo};

  const frontPad = convInfo.padInfo.front;
  const leftPad = convInfo.padInfo.left;
  const topPad = convInfo.padInfo.top;

  for (let wF = 0; wF < filterDepth; ++wF) {
    const depths = filterOutputRange(convInfo.inDepth, convInfo.outDepth, frontPad, strideDepth, wF);
    const wOffset1 = wF * dwS0;

    for (let wR = 0; wR < filterHeight; ++wR) {
      const rows = filterOutputRange(convInfo.inHeight, convInfo.outHeight, topPad, strideHeight, wR);
      const wOffset2 = wR * dwS1 + wOffset1;

      for (let wC = 0; wC < filterWidth; ++wC) {
        const cols = filterOutputRange(convInfo.inWidth, convInfo.outWidth, leftPad, strideWidth, wC);
        const wOffset3 = wC * dwS2 + wOffset2;

        for (let d1 = 0; d1 < convInfo.inChannels; ++d1) {
          const wOffset4 = d1 * dwS3 + wOffset3;

          for (let d2 = 0; d2 < convInfo.outChannels; ++d2) {
            const dotProd = filterDot3D(volume, [wF, wR, wC],
                [d1, d2], [depths, rows, cols]);
            dwValues[wOffset4 + d2] = dotProd;
          }
        }
      }
    }
  }

  return backend.makeTensorInfo(dw.shape, dw.dtype, dw.values);
}

export const conv3DBackpropFilterV2Config: KernelConfig = {
  kernelName: Conv3DBackpropFilterV2,
  backendName: 'cpu',
  kernelFunc: conv3DBackpropFilterV2
};

type FilterVolume = {
  xValues: TypedArray;
  dyValues: TypedArray;
  xSteps: [number, number, number, number];
  dySteps: [number, number, number, number];
  convInfo: backend_util.Conv3DInfo;
};

function filterDot3D(volume: FilterVolume, filter: [number, number, number],
    channels: [number, number],
    ranges: [[number, number], [number, number], [number, number]]): number {
  const {xValues, dyValues, xSteps, dySteps, convInfo} = volume;
  const [xS0, xS1, xS2, xS3] = xSteps;
  const [dyS0, dyS1, dyS2, dyS3] = dySteps;
  const [wF, wR, wC] = filter;
  const [d1, d2] = channels;
  const [[yFMin, yFMax], [yRMin, yRMax], [yCMin, yCMax]] = ranges;
  const {strideDepth, strideHeight, strideWidth, padInfo, batchSize} = convInfo;
  let dot = 0;
  for (let b = 0; b < batchSize; ++b) {
    const xOffset1 = b * xS0;
    const yOffset1 = b * dyS0;
    for (let yF = yFMin; yF < yFMax; ++yF) {
      const xF = wF + yF * strideDepth - padInfo.front;
      const xOffset2 = xF * xS1 + xOffset1;
      const yOffset2 = yF * dyS1 + yOffset1;
      for (let yR = yRMin; yR < yRMax; ++yR) {
        const xR = wR + yR * strideHeight - padInfo.top;
        const xOffset3 = xR * xS2 + xOffset2;
        const yOffset3 = yR * dyS2 + yOffset2;
        for (let yC = yCMin; yC < yCMax; ++yC) {
          const xC = wC + yC * strideWidth - padInfo.left;
          const xOffset4 = xC * xS3 + xOffset3;
          const yOffset4 = yC * dyS3 + yOffset3;
          dot += requiredCpuEntry(xValues, xOffset4 + d1) *
              requiredCpuEntry(dyValues, yOffset4 + d2);
        }
      }
    }
  }
  return dot;
}
