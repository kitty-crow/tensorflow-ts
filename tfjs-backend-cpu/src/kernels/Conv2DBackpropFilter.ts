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

import {backend_util, Conv2DBackpropFilter, Conv2DBackpropFilterAttrs, Conv2DBackpropFilterInputs, KernelConfig, KernelAttributes, TensorBuffer, TensorInfo, TypedArray, Rank, DataType} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {assertNotComplex, filterOutputRange} from '../cpu_util';

export function conv2DBackpropFilter(args: {
  inputs: Conv2DBackpropFilterInputs,
  backend: MathBackendCPU,
  attrs: KernelAttributes<Conv2DBackpropFilterAttrs>
}): TensorInfo {
  const {inputs, backend, attrs} = args;
  const {x, dy} = inputs;
  const {strides, pad, dataFormat, dimRoundingMode = null, filterShape} = attrs;

  assertNotComplex([x, dy], 'conv2dBackpropFilter');

  const $dataFormat = backend_util.convertConv2DDataFormat(dataFormat);
  const convInfo = backend_util.computeConv2DInfo(
      x.shape as [number, number, number, number], filterShape, strides,
      1 /* dilations */, pad, dimRoundingMode, false /* depthwise */,
      $dataFormat);

  const {strideHeight, strideWidth, filterHeight, filterWidth} = convInfo;
  const dW = new TensorBuffer(convInfo.filterShape, 'float32');

  const leftPad = convInfo.padInfo.left;
  const topPad = convInfo.padInfo.top;
  const xVals = backend.requireValues(x.dataId) as TypedArray;
  const dyVals = backend.requireValues(dy.dataId) as TypedArray;

  const xBuf = new TensorBuffer(x.shape, x.dtype, xVals);
  const dyBuf = new TensorBuffer(dy.shape, dy.dtype, dyVals);

  for (let wR = 0; wR < filterHeight; ++wR) {
    const rows = filterOutputRange(convInfo.inHeight, convInfo.outHeight,
        topPad, strideHeight, wR);

    for (let wC = 0; wC < filterWidth; ++wC) {
      const cols = filterOutputRange(convInfo.inWidth, convInfo.outWidth,
          leftPad, strideWidth, wC);

      for (let d1 = 0; d1 < convInfo.inChannels; ++d1) {
        for (let d2 = 0; d2 < convInfo.outChannels; ++d2) {
          const dotProd = filterDot2D(xBuf, dyBuf, convInfo,
              [wR, wC], [d1, d2], [rows, cols]);
          dW.set(dotProd, wR, wC, d1, d2);
        }
      }
    }
  }

  return backend.makeTensorInfo(dW.shape, dW.dtype, dW.values);
}

export const conv2DBackpropFilterConfig: KernelConfig = {
  kernelName: Conv2DBackpropFilter,
  backendName: 'cpu',
  kernelFunc: conv2DBackpropFilter
};

function filterDot2D(x: TensorBuffer<Rank, DataType>,
    dy: TensorBuffer<Rank, DataType>, info: backend_util.Conv2DInfo,
    filter: [number, number], channels: [number, number],
    ranges: [[number, number], [number, number]]): number {
  const [wR, wC] = filter;
  const [d1, d2] = channels;
  const [[rowStart, rowEnd], [colStart, colEnd]] = ranges;
  const {strideHeight, strideWidth, padInfo, batchSize, dataFormat} = info;
  let dot = 0;
  for (let b = 0; b < batchSize; ++b) {
    for (let yR = rowStart; yR < rowEnd; ++yR) {
      const xR = wR + yR * strideHeight - padInfo.top;
      for (let yC = colStart; yC < colEnd; ++yC) {
        const xC = wC + yC * strideWidth - padInfo.left;
        if (dataFormat === 'channelsLast') {
          dot += (x.get(b, xR, xC, d1) as number) *
              (dy.get(b, yR, yC, d2) as number);
        } else {
          dot += (x.get(b, d1, xR, xC) as number) *
              (dy.get(b, d2, yR, yC) as number);
        }
      }
    }
  }
  return dot;
}
