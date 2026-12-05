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

import {TensorInfo} from '../tensor_info';
import * as util from '../util';
import {requiredDimension} from './shape_dimension';

type PadType = 'SAME'|'VALID'|'NUMBER'|'EXPLICIT';

// For NHWC should be in the following form:
//  [[0, 0], [pad_top,pad_bottom], [pad_left, pad_right], [0, 0]]
// For NCHW should be in the following form:
//  [[0, 0], [0, 0], [pad_top,pad_bottom], [pad_left, pad_right]]
// Reference: https://www.tensorflow.org/api_docs/python/tf/nn/conv2d
export type ExplicitPadding =
    [[number, number], [number, number], [number, number], [number, number]];

export type PadInfo = {
  top: number,
  left: number,
  right: number,
  bottom: number,
  type: PadType
};

export type PadInfo3D = {
  top: number,
  left: number,
  right: number,
  bottom: number,
  front: number,
  back: number,
  type: PadType
};

/**
 * Information about the forward pass of a convolution/pooling operation.
 * It includes input and output shape, strides, filter size and padding
 * information.
 */
export type Conv2DInfo = {
  batchSize: number,
  inHeight: number,
  inWidth: number,
  inChannels: number,
  outHeight: number,
  outWidth: number,
  outChannels: number,
  dataFormat: 'channelsFirst'|'channelsLast',
  strideHeight: number,
  strideWidth: number,
  dilationHeight: number,
  dilationWidth: number,
  filterHeight: number,
  filterWidth: number,
  effectiveFilterHeight: number,
  effectiveFilterWidth: number,
  padInfo: PadInfo,
  inShape: [number, number, number, number],
  outShape: [number, number, number, number],
  filterShape: [number, number, number, number]
};

/**
 *
 * @param inputShape Input tensor shape is of the following dimensions:
 *     `[batch, height, width, inChannels]`.
 * @param filterShape The filter shape is of the following dimensions:
 *     `[filterHeight, filterWidth, depth]`.
 * @param strides The strides of the sliding window for each dimension of the
 *     input tensor: `[strideHeight, strideWidth]`.
 *     If `strides` is a single number,
 *     then `strideHeight == strideWidth`.
 * @param pad The type of padding algorithm.
 *    - `same` and stride 1: output will be of same size as input,
 *       regardless of filter size.
 *    - `valid`: output will be smaller than input if filter is larger
 *       than 1*1x1.
 *    - For more info, see this guide:
 *     [https://www.tensorflow.org/api_docs/python/tf/nn/convolution](
 *          https://www.tensorflow.org/api_docs/python/tf/nn/convolution)
 * @param dataFormat The data format of the input and output data.
 *     Defaults to 'NHWC'.
 * @param dilations The dilation rates: `[dilationHeight, dilationWidth]`.
 *     Defaults to `[1, 1]`. If `dilations` is a single number, then
 *     `dilationHeight == dilationWidth`.
 */
export function computeDilation2DInfo(
    inputShape: [number, number, number, number],
    filterShape: [number, number, number], strides: number|[number, number],
    pad: 'same'|'valid'|number, dataFormat: 'NHWC' = 'NHWC',
    dilations: number|[number, number]) {
  // `computerConv2DInfo` require filterShape to be in the dimension of:
  // `[filterHeight, filterWidth, depth, outDepth]`, dilation2d doesn't have
  // outDepth, it should have the same depth as the input.
  // Input shape: [batch, height, width, inChannels]
  const inputChannels = inputShape[3];
  const $filterShape =
      [...filterShape, inputChannels] as [number, number, number, number];
  const $dataFormat = convertConv2DDataFormat(dataFormat);

  return computeConv2DInfo(
      inputShape, $filterShape, strides, dilations, pad,
      null /* roundingMode */, null /* depthWise */, $dataFormat);
}

export function computePool2DInfo(
    inShape: [number, number, number, number],
    filterSize: [number, number]|number, strides: number|[number, number],
    dilations: number|[number, number],
    pad: 'same'|'valid'|number|ExplicitPadding,
    // CG305: Omitted rounding uses the original pooling geometry default.
    //@cg-expect-error
    roundingMode?: 'floor'|'round'|'ceil',
    dataFormat: 'channelsFirst'|'channelsLast' = 'channelsLast'): Conv2DInfo {
  const [filterHeight, filterWidth] = parseTupleParam(filterSize);

  let filterShape: [number, number, number, number];
  switch (dataFormat) {
    case 'channelsLast': {
      filterShape = [filterHeight, filterWidth, inShape[3], inShape[3]];
      break;
    }
    case 'channelsFirst': {
      filterShape = [filterHeight, filterWidth, inShape[1], inShape[1]];
      break;
    }
    default: {
      throw new Error(`Unknown dataFormat ${dataFormat}`);
    }
  }

  return computeConv2DInfo(
      inShape, filterShape, strides, dilations, pad, roundingMode, false,
      dataFormat);
}

/**
 * Computes the information for a forward pass of a pooling3D operation.
 */
export function computePool3DInfo(
    inShape: [number, number, number, number, number],
    filterSize: number|[number, number, number],
    strides: number|[number, number, number],
    dilations: number|[number, number, number], pad: 'same'|'valid'|number,
    // CG305: Omitted rounding uses the original three-dimensional pooling default.
    //@cg-expect-error
    roundingMode?: 'floor'|'round'|'ceil',
    dataFormat: 'NDHWC'|'NCDHW' = 'NDHWC'): Conv3DInfo {
  const [filterDepth, filterHeight, filterWidth] = parse3TupleParam(filterSize);

  let filterShape: [number, number, number, number, number];
  let $dataFormat: 'channelsFirst'|'channelsLast';
  switch (dataFormat) {
    case 'NDHWC': {
      $dataFormat = 'channelsLast';
      filterShape =
          [filterDepth, filterHeight, filterWidth, inShape[4], inShape[4]];
      break;
    }
    case 'NCDHW': {
      $dataFormat = 'channelsFirst';
      filterShape =
          [filterDepth, filterHeight, filterWidth, inShape[1], inShape[1]];
      break;
    }
    default: {
      throw new Error(`Unknown dataFormat ${dataFormat}`);
    }
  }

  return computeConv3DInfo(
      inShape, filterShape, strides, dilations, pad, false, $dataFormat,
      roundingMode);
}

/**
 * Computes the information for a forward pass of a convolution/pooling
 * operation.
 */
export function computeConv2DInfo(
    inShape: [number, number, number, number],
    filterShape: [number, number, number, number],
    strides: number|[number, number], dilations: number|[number, number],
    pad: 'same'|'valid'|number|ExplicitPadding,
    // CG305: Convolution geometry accepts an omitted rounding mode.
    //@cg-expect-error
    roundingMode?: 'floor'|'round'|'ceil', depthwise = false,
    dataFormat: 'channelsFirst'|'channelsLast' = 'channelsLast'): Conv2DInfo {
  const [batchSize, inHeight, inWidth, inChannels] =
      spatialInputShape(inShape, dataFormat);

  const [filterHeight, filterWidth, , filterChannels] = filterShape;
  const [strideHeight, strideWidth] = parseTupleParam(strides);
  const [dilationHeight, dilationWidth] = parseTupleParam(dilations);

  const effectiveFilterHeight =
      getEffectiveFilterSize(filterHeight, dilationHeight);
  const effectiveFilterWidth =
      getEffectiveFilterSize(filterWidth, dilationWidth);
  const {padInfo, outHeight, outWidth} = getPadAndOutInfo({
      pad, input: [inHeight, inWidth], stride: [strideHeight, strideWidth],
      // CG305: Forward the caller's optional rounding mode unchanged to padding calculation.
      //@cg-expect-error
      filter: [effectiveFilterHeight, effectiveFilterWidth], roundingMode,
      dataFormat
    });

  const outChannels = depthwise ? filterChannels * inChannels : filterChannels;

  const outShape: [number, number, number, number] =
      dataFormat === 'channelsFirst' ?
          [batchSize, outChannels, outHeight, outWidth] :
          [batchSize, outHeight, outWidth, outChannels];

  return {
    batchSize,
    dataFormat,
    inHeight,
    inWidth,
    inChannels,
    outHeight,
    outWidth,
    outChannels,
    padInfo,
    strideHeight,
    strideWidth,
    filterHeight,
    filterWidth,
    effectiveFilterHeight,
    effectiveFilterWidth,
    dilationHeight,
    dilationWidth,
    inShape,
    outShape,
    filterShape
  };
}

/**
 * Information about the forward pass of a 3D convolution/pooling operation.
 * It includes input and output shape, strides, filter size and padding
 * information.
 */
export type Conv3DInfo = {
  batchSize: number,
  inDepth: number,
  inHeight: number,
  inWidth: number,
  inChannels: number,
  outDepth: number,
  outHeight: number,
  outWidth: number,
  outChannels: number,
  dataFormat: 'channelsFirst'|'channelsLast',
  strideDepth: number,
  strideHeight: number,
  strideWidth: number,
  dilationDepth: number,
  dilationHeight: number,
  dilationWidth: number,
  filterDepth: number,
  filterHeight: number,
  filterWidth: number,
  effectiveFilterDepth: number,
  effectiveFilterHeight: number,
  effectiveFilterWidth: number,
  padInfo: PadInfo3D,
  inShape: [number, number, number, number, number],
  outShape: [number, number, number, number, number],
  filterShape: [number, number, number, number, number]
};

/**
 * Computes the information for a forward pass of a 3D convolution/pooling
 * operation.
 */
/** Normalize the two supported layouts to batch, depth, height, width, channels. */
function spatialShape3D(
    shape: [number, number, number, number, number],
    format: 'channelsFirst'|'channelsLast'):
    [number, number, number, number, number] {
  switch (format) {
    case 'channelsLast':
      return shape;
    case 'channelsFirst': {
      const [batch, channels, depth, height, width] = shape;
      return [batch, depth, height, width, channels];
    }
    default:
      throw new Error(`Unknown dataFormat ${format}`);
  }
}

export function computeConv3DInfo(
    inShape: [number, number, number, number, number],
    filterShape: [number, number, number, number, number],
    strides: number|[number, number, number],
    dilations: number|[number, number, number], pad: 'same'|'valid'|number,
    depthwise = false,
    dataFormat: 'channelsFirst'|'channelsLast' = 'channelsLast',
    // CG305: Three-dimensional convolution geometry accepts omitted rounding.
    //@cg-expect-error
    roundingMode?: 'floor'|'round'|'ceil'): Conv3DInfo {
  const [batchSize, inDepth, inHeight, inWidth, inChannels] =
      spatialShape3D(inShape, dataFormat);

  const [filterDepth, filterHeight, filterWidth, , filterChannels] =
      filterShape;
  const [strideDepth, strideHeight, strideWidth] = parse3TupleParam(strides);
  const [dilationDepth, dilationHeight, dilationWidth] =
      parse3TupleParam(dilations);

  const effectiveFilterDepth =
      getEffectiveFilterSize(filterDepth, dilationDepth);
  const effectiveFilterHeight =
      getEffectiveFilterSize(filterHeight, dilationHeight);
  const effectiveFilterWidth =
      getEffectiveFilterSize(filterWidth, dilationWidth);
  const {padInfo, outDepth, outHeight, outWidth} = get3DPadAndOutInfo({
      pad, input: [inDepth, inHeight, inWidth],
      stride: [strideDepth, strideHeight, strideWidth],
      filter: [effectiveFilterDepth, effectiveFilterHeight, effectiveFilterWidth],
      // CG305: Forward the optional rounding mode unchanged to 3D padding calculation.
      //@cg-expect-error
      roundingMode
    });

  const outChannels = depthwise ? filterChannels * inChannels : filterChannels;

  let outShape: [number, number, number, number, number];
  switch (dataFormat) {
    case 'channelsFirst': {
      outShape = [batchSize, outChannels, outDepth, outHeight, outWidth];
      break;
    }
    case 'channelsLast': {
      outShape = [batchSize, outDepth, outHeight, outWidth, outChannels];
      break;
    }
  }

  return {
    batchSize,
    dataFormat,
    inDepth,
    inHeight,
    inWidth,
    inChannels,
    outDepth,
    outHeight,
    outWidth,
    outChannels,
    padInfo,
    strideDepth,
    strideHeight,
    strideWidth,
    filterDepth,
    filterHeight,
    filterWidth,
    effectiveFilterDepth,
    effectiveFilterHeight,
    effectiveFilterWidth,
    dilationDepth,
    dilationHeight,
    dilationWidth,
    inShape,
    outShape,
    filterShape
  };
}

function computeOutputShape2D(
    inShape: [number, number], fieldSize: number, stride: number,
    // CG305: Omitted zero padding and rounding select the original shape defaults.
    //@cg-expect-error
    zeroPad?: number, roundingMode?: 'floor'|'round'|'ceil'): [number, number] {
  if (zeroPad == null) {
    zeroPad = computeDefaultPad(inShape, fieldSize, stride);
  }
  const inputRows = inShape[0];
  const inputCols = inShape[1];

  const outputRows =
      round((inputRows - fieldSize + 2 * zeroPad) / stride + 1, roundingMode);
  const outputCols =
      round((inputCols - fieldSize + 2 * zeroPad) / stride + 1, roundingMode);

  return [outputRows, outputCols];
}

function computeOutputShape4D(
    inShape: [number, number, number, number],
    filterShape: [number, number, number], outChannels: number,
    // CG305: The caller may omit explicit zero padding.
    //@cg-expect-error
    strides: [number, number, number], zeroPad?: number,
    // CG305: The caller may omit rounding mode.
    //@cg-expect-error
    roundingMode?: 'floor'|'round'|'ceil'): [number, number, number, number] {
  if (zeroPad == null) {
    zeroPad = computeDefaultPad(inShape, filterShape[0], strides[0]);
  }
  const outShape: [number, number, number, number] = [0, 0, 0, outChannels];
  for (let index = 0; index < 3; index++) {
    const input = requiredDimension(inShape, index);
    const filter = requiredDimension(filterShape, index);
    if (input + 2 * zeroPad >= filter) {
      outShape[index] = round(
          (input - filter + 2 * zeroPad) / requiredDimension(strides, index) +
              1,
          roundingMode);
    }
  }
  return outShape;
}

export function computeDefaultPad(
    inputShape: [number, number]|[number, number, number, number],
    fieldSize: number, stride: number, dilation = 1): number {
  const effectiveFieldSize = getEffectiveFilterSize(fieldSize, dilation);
  return Math.floor(
      (inputShape[0] * (stride - 1) - stride + effectiveFieldSize) / 2);
}

function parseTupleParam(param: number|number[]): [number, number, number] {
  if (typeof param === 'number') {
    return [param, param, param];
  }
  if (param.length === 2) {
    util.assertArrayLength(param, 2);
    return [param[0], param[1], 1];
  }
  return param as [number, number, number];
}

function parse3TupleParam(param: number|[number, number, number]):
    [number, number, number] {
  return typeof param === 'number' ? [param, param, param] : param;
}

/* See https://www.tensorflow.org/api_docs/python/tf/nn/atrous_conv2d
 * Atrous convolution is equivalent to standard convolution with upsampled
 * filters with effective_filter_height =
 * filter_height + (filter_height - 1) * (dilation - 1)
 * and effective_filter_width =
 * filter_width + (filter_width - 1) * (dilation - 1),
 * produced by inserting dilation - 1 zeros along consecutive elements across
 * the filters' spatial dimensions.
 * When there is a dilation, this converts a filter dimension to the
 * effective filter dimension, so it can be used in a standard convolution.
 */
function getEffectiveFilterSize(filterSize: number, dilation: number) {
  if (dilation <= 1) {
    return filterSize;
  }

  return filterSize + (filterSize - 1) * (dilation - 1);
}

interface Padding2DGeometry {
  pad: 'same'|'valid'|number|ExplicitPadding;
  input: [number, number];
  stride: [number, number];
  filter: [number, number];
  roundingMode: 'floor'|'round'|'ceil';
  dataFormat: 'channelsFirst'|'channelsLast';
}

function getPadAndOutInfo(geometry: Padding2DGeometry):
    {padInfo: PadInfo, outHeight: number, outWidth: number} {
  const {pad, input: [inHeight, inWidth], stride: [strideHeight, strideWidth],
    filter: [filterHeight, filterWidth], roundingMode, dataFormat} = geometry;
  let padInfo: PadInfo;
  let outHeight: number;
  let outWidth: number;

  if (typeof pad === 'number') {
    const padType = (pad === 0) ? 'VALID' : 'NUMBER';
    padInfo = {top: pad, bottom: pad, left: pad, right: pad, type: padType};
    const outShape = computeOutputShape2D(
        [inHeight, inWidth], filterHeight, strideHeight, pad, roundingMode);
    outHeight = outShape[0];
    outWidth = outShape[1];
    return {padInfo, outHeight, outWidth};
  }
  if (pad === 'same') {
    outHeight = Math.ceil(inHeight / strideHeight);
    outWidth = Math.ceil(inWidth / strideWidth);
    const padAlongHeight =
        Math.max(0, (outHeight - 1) * strideHeight + filterHeight - inHeight);
    const padAlongWidth =
        Math.max(0, (outWidth - 1) * strideWidth + filterWidth - inWidth);
    const top = Math.floor(padAlongHeight / 2);
    const bottom = padAlongHeight - top;
    const left = Math.floor(padAlongWidth / 2);
    const right = padAlongWidth - left;
    padInfo = {top, bottom, left, right, type: 'SAME'};
    return {padInfo, outHeight, outWidth};
  }
  if (pad === 'valid') {
    padInfo = {top: 0, bottom: 0, left: 0, right: 0, type: 'VALID'};
    outHeight = Math.ceil((inHeight - filterHeight + 1) / strideHeight);
    outWidth = Math.ceil((inWidth - filterWidth + 1) / strideWidth);
    return {padInfo, outHeight, outWidth};
  }
  if (typeof pad === 'object') {
    const top = dataFormat === 'channelsLast' ? pad[1][0] : pad[2][0];
    const bottom = dataFormat === 'channelsLast' ? pad[1][1] : pad[2][1];
    const left = dataFormat === 'channelsLast' ? pad[2][0] : pad[3][0];
    const right = dataFormat === 'channelsLast' ? pad[2][1] : pad[3][1];
    const padType = (top === 0 && bottom === 0 && left === 0 && right === 0) ?
        'VALID' :
        'EXPLICIT';
    padInfo = {top, bottom, left, right, type: padType};
    outHeight = round(
        (inHeight - filterHeight + top + bottom) / strideHeight + 1,
        roundingMode);
    outWidth = round(
        (inWidth - filterWidth + left + right) / strideWidth + 1, roundingMode);
    return {padInfo, outHeight, outWidth};
  }
  throw Error(`Unknown padding parameter: ${pad}`);
}

interface Padding3DGeometry {
  pad: 'same'|'valid'|number;
  input: [number, number, number];
  stride: [number, number, number];
  filter: [number, number, number];
  roundingMode: 'floor'|'round'|'ceil';
}

function get3DPadAndOutInfo(geometry: Padding3DGeometry): {
  padInfo: PadInfo3D,
  outDepth: number,
  outHeight: number,
  outWidth: number
} {
  const {input: [inDepth, inHeight, inWidth],
    stride: [strideDepth, strideHeight, strideWidth],
    filter: [filterDepth, filterHeight, filterWidth], roundingMode} = geometry;
  let {pad} = geometry;
  let padInfo: PadInfo3D;
  let outDepth: number;
  let outHeight: number;
  let outWidth: number;

  if (pad === 'valid') {
    pad = 0;
  }

  if (typeof pad === 'number') {
    const padType = (pad === 0) ? 'VALID' : 'NUMBER';
    padInfo = {
      top: pad,
      bottom: pad,
      left: pad,
      right: pad,
      front: pad,
      back: pad,
      type: padType
    };
    const outShape = computeOutputShape4D(
        [inDepth, inHeight, inWidth, 1],
        [filterDepth, filterHeight, filterWidth], 1,
        [strideDepth, strideHeight, strideWidth], pad, roundingMode);
    outDepth = outShape[0];
    outHeight = outShape[1];
    outWidth = outShape[2];
    return {padInfo, outDepth, outHeight, outWidth};
  }
  if (pad === 'same') {
    const depth = samePadAxis(inDepth, strideDepth, filterDepth);
    const height = samePadAxis(inHeight, strideHeight, filterHeight);
    const width = samePadAxis(inWidth, strideWidth, filterWidth);
    outDepth = depth.output;
    outHeight = height.output;
    outWidth = width.output;
    const {before: front, after: back} = depth;
    const {before: top, after: bottom} = height;
    const {before: left, after: right} = width;

    padInfo = {top, bottom, left, right, front, back, type: 'SAME'};
    return {padInfo, outDepth, outHeight, outWidth};
  }
  throw Error(`Unknown padding parameter: ${pad}`);
}

/** Compute SAME padding and its output size for one spatial axis. */
function samePadAxis(input: number, stride: number, filter: number):
    {output: number, before: number, after: number} {
  const output = Math.ceil(input / stride);
  const total = (output - 1) * stride + filter - input;
  const before = Math.floor(total / 2);
  return {output, before, after: total - before};
}

/**
 * Rounds a value depending on the rounding mode
 * @param value
 * @param roundingMode A string from: 'ceil', 'round', 'floor'. If none is
 *     provided, it will default to truncate.
 */
// CG305: The rounding helper deliberately truncates when no rounding mode is supplied.
//@cg-expect-error
function round(value: number, roundingMode?: 'floor'|'round'|'ceil') {
  if (!roundingMode) {
    return Math.trunc(value);
  }
  switch (roundingMode) {
    case 'round':
      // used for Caffe Conv
      return Math.round(value);
    case 'ceil':
      // used for Caffe Pool
      return Math.ceil(value);
    case 'floor':
      return Math.floor(value);
    default:
      throw new Error(`Unknown roundingMode ${roundingMode}`);
  }
}

export function tupleValuesAreOne(param: number|number[]): boolean {
  const [dimA, dimB, dimC] = parseTupleParam(param);
  return dimA === 1 && dimB === 1 && dimC === 1;
}

export function eitherStridesOrDilationsAreOne(
    strides: number|number[], dilations: number|number[]): boolean {
  return tupleValuesAreOne(strides) || tupleValuesAreOne(dilations);
}

export function stridesOrDilationsArePositive(values: number|
                                              number[]): boolean {
  return parseTupleParam(values).every(value => value > 0);
}

/**
 * Convert Conv2D dataFormat from 'NHWC'|'NCHW' to
 *    'channelsLast'|'channelsFirst'
 * @param dataFormat in 'NHWC'|'NCHW' mode
 * @return dataFormat in 'channelsLast'|'channelsFirst' mode
 * @throws unknown dataFormat
 */
export function convertConv2DDataFormat(dataFormat: 'NHWC'|'NCHW'):
    'channelsLast'|'channelsFirst' {
  switch (dataFormat) {
    case 'NHWC': {
      return 'channelsLast';
    }
    case 'NCHW': {
      return 'channelsFirst';
    }
    default: {
      throw new Error(`Unknown dataFormat ${dataFormat}`);
    }
  }
}

/**
 * Check validity of pad when using dimRoundingMode.
 * @param opDesc A string of op description
 * @param pad The type of padding algorithm.
 *   - `same` and stride 1: output will be of same size as input,
 *       regardless of filter size.
 *   - `valid` output will be smaller than input if filter is larger
 *       than 1x1.
 *   - For more info, see this guide:
 *     [https://www.tensorflow.org/api_docs/python/tf/nn/convolution](
 *          https://www.tensorflow.org/api_docs/python/tf/nn/convolution)
 * @param dimRoundingMode A string from: 'ceil', 'round', 'floor'. If none is
 *     provided, it will default to truncate.
 * @throws unknown padding parameter
 */
export function checkPadOnDimRoundingMode(
    opDesc: string, pad: 'valid'|'same'|number|ExplicitPadding,
    // CG305: The validation helper skips rounding checks when the mode is omitted.
    //@cg-expect-error
    dimRoundingMode?: 'floor'|'round'|'ceil') {
  if (!(dimRoundingMode != null)) return;
  {
    if (typeof pad === 'string') {
      throw Error(
          `Error in ${opDesc}: pad must be an integer when using ` +
          `dimRoundingMode ${dimRoundingMode} but got pad ${pad}.`);
    }
    if (typeof pad === 'number') {
      util.assert(
          util.isInt(pad),
          () => `Error in ${opDesc}: pad must be an integer when using ` +
              `dimRoundingMode ${dimRoundingMode} but got pad ${pad}.`);
      return;
    }
    if (typeof pad === 'object') {
      (pad as ExplicitPadding).forEach(p => {
        p.forEach(v => {
          util.assert(
              util.isInt(v),
              () => `Error in ${opDesc}: pad must be an integer when using ` +
                  `dimRoundingMode ${dimRoundingMode} but got pad ${v}.`);
        });
      });
      return;
    }
    throw Error(`Error in ${opDesc}: Unknown padding parameter: ${pad}`);
  }
}

/**
 * Fuses height and width for convolution expressed as batched matrix
 * multiplication. A null result means the existing shape is compatible.
 * Retains broadcast bias and activation-weight shapes for NHWC and NCHW.
 */
export function getShapeForBatchMatMul(
    shape: number[], isChannelsLast: boolean): number[] {
  const length = shape.length;
  if (length >= 3) {
    const first = requiredDimension(shape, length - 3);
    const second = requiredDimension(shape, length - 2);
    const third = requiredDimension(shape, length - 1);
    const batch = shape.slice(0, -3);
    return isChannelsLast ? [ ...batch, first * second, third ] :
        [ ...batch, first, second * third ];
  }
  const channel = shape[0] ?? null;
  if (!isChannelsLast && length === 1 && channel != null && channel > 1) {
    return [channel, 1];
  } else {
    return null;
  }
}

/** Reshape an optional batched matmul operand and track acquired references. */
export function reshapeForBatchMatMul(
    input: TensorInfo, isChannelsLast: boolean,
    reshapeInput: (input: TensorInfo, shape: number[]) => TensorInfo,
    intermediates: TensorInfo[]): TensorInfo {
  if (input == null) {
    return input;
  }
  const shape = getShapeForBatchMatMul(input.shape, isChannelsLast);
  if (shape == null) {
    return input;
  }
  const result = reshapeInput(input, shape);
  intermediates.push(result);
  return result;
}

/** Validate the batched rank before checking the supported pooling layout. */
export function validatePool3DRankAndFormat(
    opName: 'avgPool3d'|'maxPool3d', rank: number,
    dataFormat: 'NDHWC'|'NCDHW'): void {
  util.assert(
      rank === 5,
      () => `Error in ${opName}: x must be rank 5 but got rank ${rank}.`);
  util.assert(
      dataFormat === 'NDHWC',
      () => `Error in ${opName}: Only NDHWC is currently supported, ` +
          `but got dataFormat of ${dataFormat}`);
}

/** Normalise NCHW and NHWC input dimensions without changing tensor layout. */
function spatialInputShape(shape: [number, number, number, number],
    dataFormat: 'channelsFirst'|'channelsLast'): [number, number, number, number] {
  switch (dataFormat) {
    case 'channelsLast':
      return shape;
    case 'channelsFirst':
      return [shape[0], shape[2], shape[3], shape[1]];
    default:
      throw new Error(`Unknown dataFormat ${dataFormat}`);
  }
}
