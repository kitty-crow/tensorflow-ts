/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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

import {assert, assertShapesMatch, decodeString, encodeString, parseAxisParam, requiredNumericEntry, sizeFromShape, isString} from '../util';
import {TensorInfo} from '../tensor_info';
import {requiredKernelEntry} from '../ops/shape_dimension';
import {assertParamsConsistent, computeOutShape} from '../ops/concat_util';
import {BackendValues, DataType, Rank, ShapeMap, TypedArray} from '../types';
import {TensorBuffer} from '../tensor';
import {buffer} from '../ops/buffer';
export {runNmsV3Kernel, runNmsV4Kernel, runNmsV5Kernel} from './non_max_suppression_impl';
export {orderedKernelArgs, requireOrderedKernelInputs} from '../kernel_registry';

// Utilities needed by backend consumers of tf-core.
export * from '../ops/axis_util';
export * from '../ops/broadcast_util';
export * from '../ops/concat_util';
export * from '../ops/conv_util';
export * from '../ops/fused_util';
export * from '../ops/fused_types';
export * from '../ops/ragged_to_dense_util';
export * from '../ops/reduce_util';

import * as slice_util from '../ops/slice_util';
export {slice_util};

export {BackendValues, TypedArray, upcastType, PixelData} from '../types';
export {MemoryInfo, TimingInfo} from '../engine';
export * from '../ops/rotate_util';
export * from '../ops/array_ops_util';
export * from '../ops/gather_nd_util';
export * from '../ops/scatter_nd_util';
export * from '../ops/selu_util';
export * from '../ops/fused_util';
export * from '../ops/erf_util';
export * from '../log';
export * from '../backends/complex_util';
export * from '../backends/einsum_util';
export * from '../ops/split_util';
export * from '../ops/sparse/sparse_fill_empty_rows_util';
export * from '../ops/sparse/sparse_reshape_util';
export * from '../ops/sparse/sparse_segment_reduction_util';

import * as segment_util from '../ops/segment_util';
export {segment_util};

/** A GPU bitonic pass binds the original values and the current index buffer. */
export type TopKBitonicPass =
    {kind: 'swap', shape: number[], uniforms: number[][]}|
    {kind: 'merge', shape: number[], uniforms: number[][]};

/** Schedule the same local sort, merge and rebuild stages for either GPU backend.
 * The first pass uses the original input for its unused index binding.
 * Later passes own their indices; release each only after its replacement exists.
 */
export function runBitonicTopKIndices(
    source: TensorInfo,
    geometry: {batch: number, lastDim: number, lastDimPow2: number, kPow2: number},
    dispatch: (pass: TopKBitonicPass, inputs: TensorInfo[]) => TensorInfo,
    dispose: (tensor: TensorInfo) => void): TensorInfo {
  const {batch, lastDim, lastDimPow2, kPow2} = geometry;
  let indices: TensorInfo = null;
  const run = (kind: TopKBitonicPass['kind'], shape: number[], values: number[][]) => {
    const previous = indices;
    const firstPass = previous === null ? 1 : 0;
    const inputs = previous === null ? [source, source] : [source, previous];
    indices = dispatch({kind, shape, uniforms: [[lastDim], [firstPass], ...values]}, inputs);
    dispose(previous);
  };
  const swap = (dir: number, inc: number, shape: number[]) =>
      run('swap', shape, [[Number.NEGATIVE_INFINITY], [dir], [inc]]);

  for (let len = 1; len < kPow2; len *= 2) {
    for (let inc = len; inc >= 1; inc /= 2) {
      swap(len * 2, inc, [batch, lastDimPow2]);
    }
  }
  for (let size = lastDimPow2; size > kPow2; size /= 2) {
    run('merge', [batch, size / 2], [[kPow2]]);
    for (let inc = kPow2 / 2; inc >= 1; inc /= 2) {
      swap(kPow2, inc, indices.shape);
    }
  }
  return indices;
}

/** Operations for finishing a GPU TopK selection without mixing backend ownership. */
interface TopKFinishOps {
  sliceIndices: (indices: TensorInfo, size: number[]) => TensorInfo;
  gatherValues: (source: TensorInfo, indices: TensorInfo) => TensorInfo;
  reshape: (tensor: TensorInfo, shape: number[]) => TensorInfo;
  dispose: (tensor: TensorInfo) => void;
}

/** Trim the padded indices, gather values and release each replaced tensor.
 * Both GPU backends must retain the same lifetime and output ordering.
 */
export function finishTopK(
    source: TensorInfo, paddedIndices: TensorInfo,
    geometry: {batch: number, k: number, xShape: number[]},
    ops: TopKFinishOps): TensorInfo[] {
  const {batch, k, xShape} = geometry;
  const indices = ops.sliceIndices(paddedIndices, [batch, k]);
  ops.dispose(paddedIndices);
  const values = ops.gatherValues(source, indices);
  ops.dispose(source);

  const shape = xShape.slice(0, -1);
  shape.push(k);
  const finalIndices = ops.reshape(indices, shape);
  ops.dispose(indices);
  const finalValues = ops.reshape(values, shape);
  ops.dispose(values);
  return [finalValues, finalIndices];
}

export function fromUint8ToStringArray(vals: Uint8Array[]) {
  try {
    // Decode the bytes into string.
    return vals.map(val => decodeString(val));
  } catch (err) {
    throw new Error(
        // CG305: The caught decoding error may be any thrown JavaScript value; preserve the error description.
        //@cg-expect-error
        `Failed to decode encoded string bytes into utf-8, error: ${err}`);
  }
}

export function fromStringArrayToUint8(strings: string[]) {
  return strings.map(s => encodeString(s));
}

/** Only nonempty, unencoded string storage needs UTF-8 conversion. */
export function isUnencodedStringStorage(
    // CG305: The predicate accepts missing backend storage and reports it as not unencoded string storage.
    //@cg-expect-error
    dtype: DataType, values: BackendValues|string[]|undefined): values is string[] {
  return dtype === 'string' && values != null && values.length > 0 &&
      isString(values[0] ?? null);
}

/** Validate native numeric storage before reading a required scalar or vector. */
export function numericStorage(values: BackendValues): TypedArray {
  if (Array.isArray(values)) {
    throw new Error('Expected numeric backend storage.');
  }
  return values;
}

/** Validate encoded string storage without decoding or copying it. */
export function encodedStringStorage(values: BackendValues): Uint8Array[] {
  if (!Array.isArray(values) || !values.every(value => value instanceof Uint8Array)) {
    throw new Error('Expected encoded string backend storage.');
  }
  return values;
}

/** Read a numeric scalar without confusing zero, NaN and absent values. */
export function numericStorageScalar(values: BackendValues): number {
  return requiredNumericEntry(numericStorage(values), 0);
}

/** Read an encoded scalar, including an empty string, from native storage. */
export function encodedStringStorageScalar(values: BackendValues): Uint8Array {
  return requiredKernelEntry(encodedStringStorage(values), 0);
}

/** Convert synchronously read backend storage using the shared buffer contract. */
export function bufferFromBackendValues<R extends Rank, D extends DataType>(
    t: TensorInfo, data: BackendValues): TensorBuffer<R, D> {
  if (t.dtype === 'string') {
    try {
      const strings = (data as Uint8Array[]).map(d => decodeString(d));
      return buffer(t.shape as ShapeMap[R], t.dtype, strings) as TensorBuffer<R, D>;
    } catch {
      throw new Error('Failed to decode encoded string bytes into utf-8');
    }
  }
  return buffer(t.shape as ShapeMap[R], t.dtype, data as TypedArray) as
      TensorBuffer<R, D>;
}

export {requiredDimension, matrixDimensions, batchMatMulGeometry, imageDimensions, depthToSpaceOutputShape, requiredKernelEntry, permutedShape, unpackShape, resizeAxisScale, shaderEntry, expandedShape} from '../ops/shape_dimension';

export {pixelBytes, pixelGeometry, requireRegisteredPixelArgs} from '../ops/pixel_util';

/** Decode the native storage expected by a CPU-forwarded binary kernel. */
export function binaryInputValues(
    values: BackendValues, stringInput: boolean, storageError: string):
    TypedArray|string[] {
  if (values == null) {
    throw new Error(storageError);
  }
  if (stringInput && Array.isArray(values)) {
    return fromUint8ToStringArray(values);
  }
  if (!stringInput && !Array.isArray(values)) {
    return values;
  }
  throw new Error(storageError);
}

/** Validate both operands before decoding either, preserving missing-data priority. */
export function binaryInputPair(
    // CG305: The validator receives both possibly missing operands before checking them.
    //@cg-expect-error
    values: [BackendValues|undefined, BackendValues|undefined],
    stringInputs: [boolean, boolean], storageError: string):
    [TypedArray|string[], TypedArray|string[]] {
  const [aValues = null, bValues = null] = values;
  if (aValues == null || bValues == null) {
    throw new Error(storageError);
  }
  return [binaryInputValues(aValues, stringInputs[0], storageError),
          binaryInputValues(bValues, stringInputs[1], storageError)];
}

/** Stack tensor metadata through the destination backend's own operations. */
export function packTensorInfos(
    inputs: TensorInfo[], axis: number,
    expand: (input: TensorInfo, axis: number) => TensorInfo,
    concatenate: (inputs: TensorInfo[], axis: number) => TensorInfo,
    dispose: (input: TensorInfo) => void): TensorInfo {
  const first = requiredKernelEntry(inputs, 0);
  if (inputs.length === 1) {
    return expand(first, axis);
  }
  const shape = first.shape;
  const dtype = first.dtype;
  inputs.forEach(t => {
    assertShapesMatch(shape, t.shape,
        'All tensors passed to stack must have matching shapes');
    assert(dtype === t.dtype,
        () => 'All tensors passed to stack must have matching dtypes');
  });
  const intermediateTensorInfos: TensorInfo[] = [];
  const expandedTensors = inputs.map(t => {
    const expanded = expand(t, axis);
    intermediateTensorInfos.push(expanded);
    return expanded;
  });
  const result = concatenate(expandedTensors, axis);
  intermediateTensorInfos.forEach(t => dispose(t));
  return result;
}

/** The GPU concat kernels share shape validation and empty-input filtering. */
export function concatGpuTensorInfos(
    inputs: TensorInfo[], axis: number,
    makeEmpty: (shape: number[], dtype: TensorInfo['dtype']) => TensorInfo,
    retain: (input: TensorInfo) => TensorInfo,
    concatenate: (inputs: TensorInfo[], axis: number) => TensorInfo): TensorInfo {
  const firstInput = requiredKernelEntry(inputs, 0);
  const normalisedAxis = requiredNumericEntry(parseAxisParam(axis, firstInput.shape), 0);
  const shapes = inputs.map(t => t.shape);
  assertParamsConsistent(shapes, normalisedAxis);
  const outShape = computeOutShape(inputs.map(t => t.shape), normalisedAxis);
  if (sizeFromShape(outShape) === 0) {
    return makeEmpty(outShape, firstInput.dtype);
  }
  const nonEmpty = inputs.filter(t => sizeFromShape(t.shape) > 0);
  if (nonEmpty.length === 1) {
    return retain(requiredKernelEntry(nonEmpty, 0));
  }
  return concatenate(nonEmpty, normalisedAxis);
}

/** Concatenate each component independently, then release intermediates in
 * their original allocation order using the owning backend's disposal API. */
export function concatComplexTensorInfos(
    inputs: TensorInfo[], axis: number,
    operations: {
      real: (input: TensorInfo) => TensorInfo;
      imag: (input: TensorInfo) => TensorInfo;
      concatenate: (inputs: TensorInfo[], axis: number) => TensorInfo;
      combine: (real: TensorInfo, imag: TensorInfo) => TensorInfo;
      dispose: (input: TensorInfo) => void;
    }): TensorInfo {
  const {real, imag, concatenate, combine, dispose} = operations;
  const reals = inputs.map(real);
  const imags = inputs.map(imag);
  const realConcated = concatenate(reals, axis);
  const imagConcated = concatenate(imags, axis);
  const result = combine(realConcated, imagConcated);
  reals.forEach(dispose);
  imags.forEach(dispose);
  dispose(realConcated);
  dispose(imagConcated);
  return result;
}

/** Collapse axes into matrices, preserving each backend's reshape convention. */
export function reshapeConcatInputs2D(
    inputs: TensorInfo[], axis: number,
    reshape: (input: TensorInfo, shape: number[]) => TensorInfo,
    outerSize: 'infer'|'explicit'): TensorInfo[] {
  return inputs.map(input => {
    const outer = outerSize === 'infer' ? -1 :
        sizeFromShape(input.shape.slice(0, axis));
    const inner = sizeFromShape(input.shape.slice(axis));
    return reshape(input, [outer, inner]);
  });
}

/** GPU concat retains its original output shape before preparing matrices. */
export function computeConcatMatrices(
    inputs: TensorInfo[], axis: number,
    reshape: (input: TensorInfo, shape: number[]) => TensorInfo,
    outerSize: 'infer'|'explicit'): {tensors2D: TensorInfo[], outShape: number[]} {
  const outShape = computeOutShape(inputs.map(t => t.shape), axis);
  const tensors2D = reshapeConcatInputs2D(inputs, axis, reshape, outerSize);
  return {tensors2D, outShape};
}
