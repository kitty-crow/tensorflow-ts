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

import {backend_util, buffer, DataType, Rank, TensorBuffer, TypedArray, util} from '@tensorflow/tfjs-core';

import {rankFourStrides, rankFiveStrides} from '../cpu_util';

export function pool(
    xValues: TypedArray, xShape: number[], dtype: DataType, strides: number[],
    convInfo: backend_util.Conv2DInfo,
    poolType: 'max'|'avg'): TensorBuffer<Rank, DataType> {
  const strideHeight = convInfo.strideHeight;
  const strideWidth = convInfo.strideWidth;
  const dilationHeight = convInfo.dilationHeight;
  const dilationWidth = convInfo.dilationWidth;
  const effectiveFilterHeight = convInfo.effectiveFilterHeight;
  const effectiveFilterWidth = convInfo.effectiveFilterWidth;
  const padTop = convInfo.padInfo.top;
  const padLeft = convInfo.padInfo.left;

  const initialValue =
      (poolType === 'max' ? Number.NEGATIVE_INFINITY :
                            Number.POSITIVE_INFINITY);

  const [batchStride, rowStride, colStride] = rankFourStrides(strides);
  const output = buffer(convInfo.outShape, dtype);
  const outputVals = output.values;

  const outputBatchStrides =
      convInfo.outShape[1] * convInfo.outShape[2] * convInfo.outShape[3];
  const outputRowStrides = convInfo.outShape[2] * convInfo.outShape[3];
  const outputColStrides = convInfo.outShape[3];

  for (let b = 0; b < convInfo.batchSize; ++b) {
    const outputBatchOffset = b * outputBatchStrides;
    const inputBatchOffset = b * batchStride;
    for (let d = 0; d < convInfo.inChannels; ++d) {
      for (let yR = 0; yR < convInfo.outHeight; ++yR) {
        const xRCorner = yR * strideHeight - padTop;
        const xRMin = Math.max(0, xRCorner);
        const xRMax =
            Math.min(convInfo.inHeight, effectiveFilterHeight + xRCorner);
        const outputRowOffset = outputBatchOffset + yR * outputRowStrides;
        for (let yC = 0; yC < convInfo.outWidth; ++yC) {
          const xCCorner = yC * strideWidth - padLeft;
          const xCMin = Math.max(0, xCCorner);
          const xCMax =
              Math.min(convInfo.inWidth, effectiveFilterWidth + xCCorner);
          let minMaxValue = initialValue;
          let avgValue = 0;
          let count = 0;
          for (let xR = xRMin; xR < xRMax; xR += dilationHeight) {
            const xROffset = inputBatchOffset + xR * rowStride;
            for (let xC = xCMin; xC < xCMax; xC += dilationWidth) {
              const xCOffset = xROffset + xC * colStride;
              const pixel = util.requiredNumericEntry(xValues, xCOffset + d);
              if ((poolType === 'max' && pixel > minMaxValue)) {
                minMaxValue = pixel;
              }
              if (poolType === 'avg') {
                avgValue += pixel;
                count++;
              }
            }
            if (isNaN(minMaxValue)) {
              break;
            }
          }
          const outputOffset = outputRowOffset + yC * outputColStrides + d;
          outputVals[outputOffset] =
              poolType === 'avg' ? avgValue / count : minMaxValue;
        }
      }
    }
  }
  return output;
}

/** A window keeps its un-clipped origin for filter-relative indexing. */
type PoolWindow = [corner: number, start: number, end: number];

function clippedWindow(index: number, stride: number, pad: number,
    inputSize: number, filterSize: number, dilation: number): PoolWindow {
  const corner = index * stride - pad;
  let start = corner;
  while (start < 0) {
    start += dilation;
  }
  return [corner, start, Math.min(inputSize, filterSize + corner)];
}

type PositionMode = 'window'|'tensor'|'batch';

export function maxPoolPositions(
    xValues: TypedArray, xShape: number[], dtype: DataType,
    convInfo: backend_util.Conv2DInfo, flattenPositions = false,
    includeBatchInIndex = false): TensorBuffer<Rank, 'int32'> {
  const positions = buffer(convInfo.outShape, 'int32');
  const xBuf = buffer(xShape, dtype, xValues);
  const {strideHeight, strideWidth, dilationHeight, dilationWidth,
    effectiveFilterHeight, effectiveFilterWidth, padInfo} = convInfo;
  const mode: PositionMode = !flattenPositions ? 'window' :
      includeBatchInIndex ? 'batch' : 'tensor';

  for (let b = 0; b < convInfo.batchSize; ++b) {
    for (let d = 0; d < convInfo.inChannels; ++d) {
      for (let yR = 0; yR < convInfo.outHeight; ++yR) {
        const row = clippedWindow(yR, strideHeight, padInfo.top,
            convInfo.inHeight, effectiveFilterHeight, dilationHeight);
        for (let yC = 0; yC < convInfo.outWidth; ++yC) {
          const col = clippedWindow(yC, strideWidth, padInfo.left,
              convInfo.inWidth, effectiveFilterWidth, dilationWidth);
          positions.set(maxPosition2D(xBuf, convInfo, [b, d], [row, col], mode),
              b, yR, yC, d);
        }
      }
    }
  }
  return positions;
}

function maxPosition2D(xBuf: TensorBuffer<Rank, DataType>,
    info: backend_util.Conv2DInfo, location: [number, number],
    windows: [PoolWindow, PoolWindow], mode: PositionMode): number {
  const [b, d] = location;
  const [[rowCorner, rowStart, rowEnd], [colCorner, colStart, colEnd]] = windows;
  let maxValue = Number.NEGATIVE_INFINITY;
  let position = -1;
  for (let row = rowStart; row < rowEnd; row += info.dilationHeight) {
    for (let col = colStart; col < colEnd; col += info.dilationWidth) {
      const pixel = xBuf.get(b, row, col, d) as number;
      // Strict comparison retains the first maximum in two dimensions.
      if (!(pixel > maxValue)) {
        continue;
      }
      maxValue = pixel;
      if (mode === 'window') {
        position = (row - rowCorner) * info.effectiveFilterWidth + col - colCorner;
      } else {
        const batchRow = mode === 'batch' ? b * info.inHeight + row : row;
        position = (batchRow * info.inWidth + col) * info.inChannels + d;
      }
    }
  }
  return position;
}

type VolumeWindows = [PoolWindow, PoolWindow, PoolWindow];

export function pool3d(
    xValues: TypedArray, xShape: number[], dtype: DataType, strides: number[],
    convInfo: backend_util.Conv3DInfo,
    poolType: 'max'|'avg'): TensorBuffer<Rank, DataType> {
  const inputStrides = rankFiveStrides(strides);
  const output = buffer(convInfo.outShape, dtype);
  const {outDepth, outHeight, outWidth, inChannels, batchSize,
    strideDepth, strideHeight, strideWidth, padInfo,
    inDepth, inHeight, inWidth, effectiveFilterDepth,
    effectiveFilterHeight, effectiveFilterWidth, dilationDepth,
    dilationHeight, dilationWidth} = convInfo;
  const outputVals = output.values;
  const [, depthSize, rowSize, colSize, channelSize] = convInfo.outShape;
  const outputBatchStride = depthSize * rowSize * colSize * channelSize;
  const outputDepthStride = rowSize * colSize * channelSize;
  const outputRowStride = colSize * channelSize;
  for (let batch = 0; batch < batchSize; ++batch) {
    for (let channel = 0; channel < inChannels; ++channel) {
      for (let depth = 0; depth < outDepth; ++depth) {
        const depthWindow = clippedWindow(depth, strideDepth, padInfo.front,
            inDepth, effectiveFilterDepth, dilationDepth);
        for (let row = 0; row < outHeight; ++row) {
          const rowWindow = clippedWindow(row, strideHeight, padInfo.top,
              inHeight, effectiveFilterHeight, dilationHeight);
          for (let col = 0; col < outWidth; ++col) {
            const colWindow = clippedWindow(col, strideWidth, padInfo.left,
                inWidth, effectiveFilterWidth, dilationWidth);
            const offset = batch * outputBatchStride + depth * outputDepthStride +
                row * outputRowStride + col * channelSize + channel;
            outputVals[offset] = poolVolumeValue(xValues, inputStrides,
                [batch, channel], [depthWindow, rowWindow, colWindow],
                convInfo, poolType);
          }
        }
      }
    }
  }
  return output;
}

function poolVolumeValue(values: TypedArray, strides: [number, number, number, number],
    location: [number, number], windows: VolumeWindows,
    info: backend_util.Conv3DInfo, poolType: 'max'|'avg'): number {
  const [batch, channel] = location;
  const [batchStride, depthStride, rowStride, colStride] = strides;
  const [[, depthStart, depthEnd], [, rowStart, rowEnd], [, colStart, colEnd]] = windows;
  let maximum = poolType === 'max' ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  let total = 0;
  let count = 0;
  for (let depth = depthStart; depth < depthEnd; depth += info.dilationDepth) {
    const depthOffset = batch * batchStride + depth * depthStride;
    for (let row = rowStart; row < rowEnd; row += info.dilationHeight) {
      const rowOffset = depthOffset + row * rowStride;
      for (let col = colStart; col < colEnd; col += info.dilationWidth) {
        const pixel = util.requiredNumericEntry(values, rowOffset + col * colStride + channel);
        if (poolType === 'max' && pixel > maximum) {
          maximum = pixel;
        }
        if (poolType === 'avg') {
          total += pixel;
          count++;
        }
        if (isNaN(maximum)) break;
      }
      if (isNaN(maximum)) break;
    }
    if (isNaN(maximum)) break;
  }
  return poolType === 'avg' ? total / Math.max(count, 1) : maximum;
}

export function maxPool3dPositions(
    xBuf: TensorBuffer<Rank, DataType>,
    convInfo: backend_util.Conv3DInfo): TensorBuffer<Rank, DataType> {
  const positions = buffer(convInfo.outShape, 'int32');
  const {outDepth, outHeight, outWidth, inChannels, batchSize,
    strideDepth, strideHeight, strideWidth, padInfo,
    inDepth, inHeight, inWidth, effectiveFilterDepth,
    effectiveFilterHeight, effectiveFilterWidth, dilationDepth,
    dilationHeight, dilationWidth} = convInfo;

  for (let batch = 0; batch < batchSize; ++batch) {
    for (let channel = 0; channel < inChannels; ++channel) {
      for (let depth = 0; depth < outDepth; ++depth) {
        const depthWindow = clippedWindow(depth, strideDepth, padInfo.front,
            inDepth, effectiveFilterDepth, dilationDepth);
        for (let row = 0; row < outHeight; ++row) {
          const rowWindow = clippedWindow(row, strideHeight, padInfo.top,
              inHeight, effectiveFilterHeight, dilationHeight);
          for (let col = 0; col < outWidth; ++col) {
            const colWindow = clippedWindow(col, strideWidth, padInfo.left,
                inWidth, effectiveFilterWidth, dilationWidth);
            const pos = maxVolumePosition(xBuf, convInfo, [batch, channel],
                [depthWindow, rowWindow, colWindow]);
            positions.set(pos, batch, depth, row, col, channel);
          }
        }
      }
    }
  }
  return positions;
}

function maxVolumePosition(xBuf: TensorBuffer<Rank, DataType>,
    info: backend_util.Conv3DInfo, location: [number, number],
    windows: VolumeWindows): number {
  const [batch, channel] = location;
  const [[depthCorner, depthStart, depthEnd], [rowCorner, rowStart, rowEnd],
    [colCorner, colStart, colEnd]] = windows;
  let maxValue = Number.NEGATIVE_INFINITY;
  let position = -1;
  for (let depth = depthStart; depth < depthEnd; depth += info.dilationDepth) {
    for (let row = rowStart; row < rowEnd; row += info.dilationHeight) {
      for (let col = colStart; col < colEnd; col += info.dilationWidth) {
        const pixel = xBuf.get(batch, depth, row, col, channel) as number;
        // Three-dimensional gradients historically retain the last equal maximum.
        if (pixel >= maxValue) {
          maxValue = pixel;
          position = (depth - depthCorner) * info.effectiveFilterHeight *
              info.effectiveFilterWidth +
              (row - rowCorner) * info.effectiveFilterHeight + col - colCorner;
        }
      }
    }
  }
  return position;
}

/** Select the contribution rule for a two-dimensional pooling gradient. */
type PoolGradMode =
    {kind: 'avg', multiplier: number}|
    {kind: 'max', positions: TensorBuffer<Rank, DataType>};

/**
 * Accumulate gradients for input positions in the same traversal order for
 * average and maximum pooling. The maximum case only reads selected pixels;
 * multiplying an unselected NaN gradient by zero would not be equivalent.
 */
export function poolGrad2D(
    dx: TensorBuffer<Rank.R4, 'float32'>,
    dy: TensorBuffer<Rank.R4, 'float32'>,
    info: backend_util.Conv2DInfo, mode: PoolGradMode): void {
  const {strideHeight, strideWidth, dilationHeight, dilationWidth,
    effectiveFilterHeight, effectiveFilterWidth, padInfo} = info;
  const padLeft = effectiveFilterWidth - 1 - padInfo.left;
  const padTop = effectiveFilterHeight - 1 - padInfo.top;
  const windowSize = effectiveFilterHeight * effectiveFilterWidth;
  for (let b = 0; b < info.batchSize; ++b) {
    for (let d = 0; d < info.inChannels; ++d) {
      for (let row = 0; row < info.inHeight; ++row) {
        for (let col = 0; col < info.inWidth; ++col) {
          const rowCorner = row - padTop;
          const colCorner = col - padLeft;
          let sum = 0;
          for (let wR = 0; wR < effectiveFilterHeight; wR += dilationHeight) {
            const dyR = (rowCorner + wR) / strideHeight;
            if (dyR < 0 || dyR >= info.outHeight ||
                Math.floor(dyR) !== dyR) {
              continue;
            }
            for (let wC = 0; wC < effectiveFilterWidth; wC += dilationWidth) {
              const dyC = (colCorner + wC) / strideWidth;
              if (dyC < 0 || dyC >= info.outWidth ||
                  Math.floor(dyC) !== dyC) {
                continue;
              }
              if (mode.kind === 'max' &&
                  windowSize - 1 - (mode.positions.get(b, dyR, dyC, d) as number) !==
                      wR * effectiveFilterWidth + wC) {
                continue;
              }
              sum += dy.get(b, dyR, dyC, d);
            }
          }
          dx.set(mode.kind === 'avg' ? sum * mode.multiplier : sum,
              b, row, col, d);
        }
      }
    }
  }
}
