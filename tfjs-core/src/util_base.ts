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

import {BackendValues, DataType, DataTypeMap, FlatVector, NumericDataType, TensorLike, TypedArray, WebGLData, WebGPUData} from './types';

/**
 * Shuffles the array in-place using Fisher-Yates algorithm.
 *
 * ```js
 * const a = [1, 2, 3, 4, 5];
 * tf.util.shuffle(a);
 * console.log(a);
 * ```
 *
 * @param array The array to shuffle in-place.
 *
 * @doc {heading: 'Util', namespace: 'util'}
 */
export function shuffle<T>(array: {length: number; [index: number]: T}):
    void {
  let counter = array.length;
  let index = 0;
  // While there are elements in the array
  while (counter > 0) {
    // Pick a random index
    index = (Math.random() * counter) | 0;
    // Decrease counter by 1
    counter--;
    // And swap the last element with it
    swap(array, counter, index);
  }
}

/**
 * Shuffles two arrays in-place the same way using Fisher-Yates algorithm.
 *
 * ```js
 * const a = [1,2,3,4,5];
 * const b = [11,22,33,44,55];
 * tf.util.shuffleCombo(a, b);
 * console.log(a, b);
 * ```
 *
 * @param array The first array to shuffle in-place.
 * @param array2 The second array to shuffle in-place with the same permutation
 *     as the first array.
 *
 * @doc {heading: 'Util', namespace: 'util'}
 */
export function shuffleCombo<A, B>(
    array: {length: number; [index: number]: A},
    array2: {length: number; [index: number]: B}): void {
  if (array.length !== array2.length) {
    throw new Error(
        `Array sizes must match to be shuffled together ` +
        `First array length was ${array.length}` +
        `Second array length was ${array2.length}`);
  }
  let counter = array.length;
  let index = 0;
  // While there are elements in the array
  while (counter > 0) {
    // Pick a random index
    index = (Math.random() * counter) | 0;
    // Decrease counter by 1
    counter--;
    // And swap the last element of each array with it
    swap(array, counter, index);
    swap(array2, counter, index);
  }
}

/** Clamps a value to a specified range. */
export function clamp(min: number, x: number, max: number): number {
  return Math.max(min, Math.min(x, max));
}

export function nearestLargerEven(val: number): number {
  return val % 2 === 0 ? val : val + 1;
}

export function swap<T>(
    object: {[index: number]: T}, left: number, right: number) {
  // CG305: Swap preserves missing or sparse indexed entries in its generic dictionary contract.
  //@cg-expect-error
  const temp = object[left];
  // CG305: Swap transfers the original indexed value, including an absent entry.
  //@cg-expect-error
  object[left] = object[right];
  // CG305: Swap preserves the original left value, including undefined for a missing entry.
  //@cg-expect-error
  object[right] = temp;
}

export function sum(arr: number[]): number {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    sum += requiredNumericEntry(arr, i);
  }
  return sum;
}

/**
 * Returns a sample from a uniform [a, b) distribution.
 *
 * @param a The minimum support (inclusive).
 * @param b The maximum support (exclusive).
 * @return A pseudorandom number on the half-open interval [a,b).
 */
export function randUniform(a: number, b: number) {
  const r = Math.random();
  return (b * r) + (1 - r) * a;
}

/** Returns the squared Euclidean distance between two vectors. */
export function distSquared(a: FlatVector, b: FlatVector): number {
  let result = 0;
  for (let i = 0; i < a.length; i++) {
    // CG305: Distance calculation preserves numeric conversion of indexed operands, including NaN for missing entries.
    //@cg-expect-error
    const diff = Number(a[i]) - Number(b[i]);
    result += diff * diff;
  }
  return result;
}

/**
 * Asserts that the expression is true. Otherwise throws an error with the
 * provided message.
 *
 * ```js
 * const x = 2;
 * tf.util.assert(x === 2, () => 'x is not 2');
 * ```
 *
 * @param expr The expression to assert (as a boolean).
 * @param msg A function that returns the message to report when throwing an
 *     error. We use a function for performance reasons.
 *
 * @doc {heading: 'Util', namespace: 'util'}
 */
export function assert(expr: boolean, msg: () => string) {
  if (!expr) {
    throw new Error(typeof msg === 'string' ? msg : msg());
  }
}

export function assertShapesMatch(
    shapeA: number[], shapeB: number[], errorMessagePrefix = ''): void {
  assert(
      arraysEqual(shapeA, shapeB),
      () => errorMessagePrefix + ` Shapes ${shapeA} and ${shapeB} must match`);
}

export function assertNonNull(a: TensorLike): void {
  assert(
      a != null,
      () => `The input to the tensor constructor must be a non-null value.`);
}

/**
 * Returns the size (number of elements) of the tensor given its shape.
 *
 * ```js
 * const shape = [3, 4, 2];
 * const size = tf.util.sizeFromShape(shape);
 * console.log(size);
 * ```
 *
 * @doc {heading: 'Util', namespace: 'util'}
 */
export function sizeFromShape(shape: number[]): number {
  if (shape.length === 0) {
    // Scalar.
    return 1;
  }
  let size = requiredNumericEntry(shape, 0);
  for (let i = 1; i < shape.length; i++) {
    size *= requiredNumericEntry(shape, i);
  }
  return size;
}

export function isScalarShape(shape: number[]): boolean {
  return shape.length === 0;
}

export function arraysEqualWithNull(n1: number[], n2: number[]) {
  if (n1 === n2) {
    return true;
  }

  if (n1 == null || n2 == null) {
    return false;
  }

  if (n1.length !== n2.length) {
    return false;
  }

  for (let i = 0; i < n1.length; i++) {
    // CG305: Shape compatibility preserves null wildcards and existing comparison of sparse positions.
    //@cg-expect-error
    if (n1[i] !== null && n2[i] !== null && n1[i] !== n2[i]) {
      return false;
    }
  }
  return true;
}

export function arraysEqual(n1: FlatVector, n2: FlatVector) {
  if (n1 === n2) {
    return true;
  }
  if (n1 == null || n2 == null) {
    return false;
  }

  if (n1.length !== n2.length) {
    return false;
  }
  for (let i = 0; i < n1.length; i++) {
    // CG305: Array equality compares indexed values without rejecting sparse entries.
    //@cg-expect-error
    if (n1[i] !== n2[i]) {
      return false;
    }
  }
  return true;
}

export function isInt(a: number): boolean {
  return a % 1 === 0;
}

export function tanh(x: number): number {
  // tslint:disable-next-line:no-any
  if (Math.tanh != null) {
    // tslint:disable-next-line:no-any
    return Math.tanh(x);
  }
  if (x === Infinity) {
    return 1;
  }
  if (x === -Infinity) {
    return -1;
  } else {
    const e2x = Math.exp(2 * x);
    return (e2x - 1) / (e2x + 1);
  }
}

export function sizeToSquarishShape(size: number): [number, number] {
  const width = Math.ceil(Math.sqrt(size));
  return [width, Math.ceil(size / width)];
}

/**
 * Creates a new array with randomized indices to a given quantity.
 *
 * ```js
 * const randomTen = tf.util.createShuffledIndices(10);
 * console.log(randomTen);
 * ```
 *
 * @param number Quantity of how many shuffled indices to create.
 *
 * @doc {heading: 'Util', namespace: 'util'}
 */
export function createShuffledIndices(n: number): Uint32Array {
  const shuffledIndices = new Uint32Array(n);
  for (let i = 0; i < n; ++i) {
    shuffledIndices[i] = i;
  }
  shuffle(shuffledIndices);
  return shuffledIndices;
}

export function rightPad(a: string, size: number): string {
  if (size <= a.length) {
    return a;
  }
  return a + ' '.repeat(size - a.length);
}

export function repeatedTry(
    checkFn: () => boolean, delayFn = (counter: number) => 0,
    // CG305: Retry polling may omit its maximum attempt count.
    //@cg-expect-error
    maxCounter?: number,
    // CG305: Retry polling may omit a custom scheduler.
    //@cg-expect-error
    scheduleFn?: (functionRef: Function, delay: number) =>
        void): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let tryCount = 0;

    const tryFn = () => {
      // Timer callbacks run outside the Promise constructor. Route exceptions
      // from later attempts to the same rejection channel as the first attempt.
      try {
        if (checkFn()) {
          resolve();
          return;
        }

        tryCount++;
        const nextBackoff = delayFn(tryCount);

        if (maxCounter != null && tryCount >= maxCounter) {
          reject();
          return;
        }

        if (scheduleFn != null) {
          scheduleFn(tryFn, nextBackoff);
        } else {
          // google3 does not allow assigning another variable to setTimeout.
          setTimeout(tryFn, nextBackoff);
        }
      } catch (error) {
        // CG305: Promise rejection preserves arbitrary thrown values.
        //@cg-expect-error
        reject(error);
      }
    };

    tryFn();
  });
}

/**
 * Given the full size of the array and a shape that may contain -1 as the
 * implicit dimension, returns the inferred shape where -1 is replaced.
 * E.g. For shape=[2, -1, 3] and size=24, it will return [2, 4, 3].
 *
 * @param shape The shape, which may contain -1 in some dimension.
 * @param size The full size (number of elements) of the array.
 * @return The inferred shape where -1 is replaced with the inferred size.
 */
export function inferFromImplicitShape(
    shape: number[], size: number): number[] {
  let shapeProd = 1;
  let implicitIdx = -1;

  for (let i = 0; i < shape.length; ++i) {
    const dimension = requiredNumericEntry(shape, i);
    if (dimension >= 0) {
      shapeProd *= dimension;
      continue;
    }
    if (dimension === -1 && implicitIdx !== -1) {
      throw Error(
          `Shapes can only have 1 implicit size. ` +
          `Found -1 at dim ${implicitIdx} and dim ${i}`);
    }
    if (dimension === -1) {
      implicitIdx = i;
      continue;
    }
    if (dimension < 0) {
      throw Error(`Shapes can not be < 0. Found ${dimension} at dim ${i}`);
    }
  }

  if (implicitIdx === -1 && size > 0 && size !== shapeProd) {
    throw Error(`Size(${size}) must match the product of shape ${shape}`);
  }
  if (implicitIdx === -1) {
    return shape;
  }

  if (shapeProd === 0) {
    throw Error(
        `Cannot infer the missing size in [${shape}] when ` +
        `there are 0 elements`);
  }
  if (size % shapeProd !== 0) {
    throw Error(
        `The implicit shape can't be a fractional number. ` +
        `Got ${size} / ${shapeProd}`);
  }

  const newShape = shape.slice();
  newShape[implicitIdx] = size / shapeProd;
  return newShape;
}

export function parseAxisParam(
    axis: number|number[], shape: number[]): number[] {
  const rank = shape.length;

  // Normalize input
  axis = axis == null ? shape.map((s, i) => i) : [].concat(axis);

  // Check for valid range
  assert(
      axis.every(ax => ax >= -rank && ax < rank),
      () =>
          `All values in axis param must be in range [-${rank}, ${rank}) but ` +
          `got axis ${axis}`);

  // Check for only integers
  assert(
      axis.every(ax => isInt(ax)),
      () => `All values in axis param must be integers but ` +
          `got axis ${axis}`);

  // Handle negative axis.
  return axis.map(a => a < 0 ? rank + a : a);
}

/** Reduces the shape by removing all dimensions of shape 1. */
// CG305: Squeeze without an axis list removes all singleton dimensions.
//@cg-expect-error
export function squeezeShape(shape: number[], axis?: number[]):
    {newShape: number[], keptDims: number[]} {
  const newShape: number[] = [];
  const keptDims: number[] = [];
  const isEmptyArray = axis != null && Array.isArray(axis) && axis.length === 0;
  const axes = (axis == null || isEmptyArray) ?
      null :
      parseAxisParam(axis, shape).sort();
  let j = 0;
  for (let i = 0; i < shape.length; ++i) {
    const selectedAxis = axes === null ? null : axes[j] ?? null;
    const dimension = requiredNumericEntry(shape, i);
    if (selectedAxis === i && dimension !== 1) {
      throw new Error(
          `Can't squeeze axis ${i} since its dim '${dimension}' is not 1`);
    }
    const keepSingleton = axes !== null &&
        (selectedAxis === null || selectedAxis > i);
    if (selectedAxis !== null && selectedAxis <= i) {
      j++;
    }
    if (dimension !== 1 || keepSingleton) {
      newShape.push(dimension);
      keptDims.push(i);
    }
  }
  return {newShape, keptDims};
}

export function getTypedArrayFromDType<D extends NumericDataType>(
    dtype: D, size: number): DataTypeMap[D] {
  return getArrayFromDType<D>(dtype, size);
}

export function getArrayFromDType<D extends DataType>(
    dtype: D, size: number): DataTypeMap[D] {
  let values: DataTypeMap[DataType];
  if (dtype == null || dtype === 'float32') {
    values = new Float32Array(size);
  } else switch (dtype) {
  case 'int32': {
    values = new Int32Array(size);
    break;
  }
  case 'bool': {
    values = new Uint8Array(size);
    break;
  }
  case 'string': {
    values = new Array<string>(size);
    break;
  }
  default: {
    throw new Error(`Unknown data type ${dtype}`);
  }
}
  return values as DataTypeMap[D];
}

export function checkConversionForErrors<D extends DataType>(
    vals: DataTypeMap[D]|number[], dtype: D): void {
  for (const value of vals) {
    const num = Number(value);
    if (!Number.isFinite(num)) {
      throw Error(`A tensor of type ${dtype} being uploaded contains ${value}.`);
    }
  }
}

/** Returns true if the dtype is valid. */
export function isValidDtype(dtype: DataType): boolean {
  return dtype === 'bool' || dtype === 'complex64' || dtype === 'float32' ||
      dtype === 'int32' || dtype === 'string';
}

/**
 * Returns true if the new type can't encode the old type without loss of
 * precision.
 */
export function hasEncodingLoss(oldType: DataType, newType: DataType): boolean {
  if (newType === 'complex64') {
    return false;
  }
  if (newType === 'float32' && oldType !== 'complex64') {
    return false;
  }
  if (newType === 'int32' && oldType !== 'float32' && oldType !== 'complex64') {
    return false;
  }
  if (newType === 'bool' && oldType === 'bool') {
    return false;
  }
  return true;
}

export function bytesPerElement(dtype: DataType): number {
  if (dtype === 'float32' || dtype === 'int32') {
    return 4;
  }
  switch (dtype) {
    case 'complex64': {
      return 8;
    }
    case 'bool': {
      return 1;
    }
    default: {
      throw new Error(`Unknown dtype ${dtype}`);
    }
  }
}

/**
 * Returns the approximate number of bytes allocated in the string array - 2
 * bytes per character. Computing the exact bytes for a native string in JS
 * is not possible since it depends on the encoding of the html page that
 * serves the website.
 */
export function bytesFromStringArray(arr: Uint8Array[]): number {
  if (arr == null) {
    return 0;
  }
  let bytes = 0;
  arr.forEach(x => bytes += x.length);
  return bytes;
}

/** Returns true if the value is a string. */
export function isString(value: {}): value is string {
  return typeof value === 'string' || value instanceof String;
}

export function isBoolean(value: {}): boolean {
  return typeof value === 'boolean';
}

export function isNumber(value: {}): boolean {
  return typeof value === 'number';
}

export function inferDtype(values: TensorLike|WebGLData|WebGPUData): DataType {
  if (Array.isArray(values)) {
    // CG305: Empty arrays have no first element; recursive dtype inference handles that case.
    //@cg-expect-error
    return inferDtype(values[0]);
  }
  if (values instanceof Float32Array) {
    return 'float32';
  }
  if (values instanceof Int32Array || values instanceof Uint8Array ||
      values instanceof Uint8ClampedArray) {
    return 'int32';
  }
  if (isNumber(values)) {
    return 'float32';
  }
  if (isString(values)) {
    return 'string';
  }
  if (isBoolean(values)) {
    return 'bool';
  }
  return 'float32';
}

export function isFunction(f: Function) {
  return !!(f && f.constructor && f.call && f.apply);
}

export function nearestDivisor(size: number, start: number): number {
  for (let i = start; i < size; ++i) {
    if (size % i === 0) {
      return i;
    }
  }
  return size;
}

/** Verify that an input array contains only numeric values and no holes. */
export function isNumericArray(
    // CG305: Numeric-array validation must accept undefined as a rejected input.
    //@cg-expect-error
    value: {}|null|undefined): value is number[] {
  if (!Array.isArray(value)) {
    return false;
  }
  // CG305: Array validation examines arbitrary elements before classifying them as numbers.
  //@cg-expect-error
  for (const element of value) {
    if (typeof element !== 'number') {
      return false;
    }
  }
  return true;
}

/**
 * Validate the length and presence of every element of a fixed-rank array.
 * Null dimensions are valid for symbolic shapes; missing elements are not.
 */
export function assertArrayLength<T>(values: T[], length: 1): asserts values is [T & ({}|null)];
export function assertArrayLength<T>(values: T[], length: 2): asserts values is [T & ({}|null), T & ({}|null)];
export function assertArrayLength<T>(values: T[], length: 3): asserts values is [T & ({}|null), T & ({}|null), T & ({}|null)];
export function assertArrayLength<T>(values: T[], length: 4): asserts values is [T & ({}|null), T & ({}|null), T & ({}|null), T & ({}|null)];
export function assertArrayLength<T>(values: T[], length: 5): asserts values is [T & ({}|null), T & ({}|null), T & ({}|null), T & ({}|null), T & ({}|null)];
export function assertArrayLength<T>(values: T[], length: 6): asserts values is [T & ({}|null), T & ({}|null), T & ({}|null), T & ({}|null), T & ({}|null), T & ({}|null)];
export function assertArrayLength<T>(values: T[], length: number): void;
export function assertArrayLength<T>(values: T[], length: number): void {
  if (values == null || values.length !== length) {
    throw new Error(`Expected an array with exactly ${length} elements.`);
  }
  for (const value of values) {
    if (typeof value === 'undefined') {
      throw new Error('Array contains a missing element.');
    }
  }
}

export function computeStrides(shape: [number]): [];
export function computeStrides(shape: [number, number]): [number];
export function computeStrides(shape: [number, number, number]): [number, number];
export function computeStrides(shape: [number, number, number, number]): [number, number, number];
export function computeStrides(shape: [number, number, number, number, number]): [number, number, number, number];
export function computeStrides(shape: [number, number, number, number, number, number]): [number, number, number, number, number];
export function computeStrides(shape: number[]): number[];
export function computeStrides(shape: number[]): number[] {
  const rank = shape.length;
  if (rank < 2) {
    return [];
  }

  // Last dimension has implicit stride of 1, thus having D-1 (instead of D)
  // strides.
  const strides = new Array<number>(rank - 1);
  let stride = 1;
  for (let axis = rank - 1; axis > 0; --axis) {
    const dimension = requiredProperty(shape, axis,
        () => new Error(`Missing dimension ${axis} in shape [${shape}].`));
    stride *= dimension;
    strides[axis - 1] = stride;
  }
  return strides;
}

/** A tensor converted to nested JavaScript arrays. */
type NestedArray<T> = Array<T|NestedArray<T>>;

/** A numeric tensor converted to nested JavaScript arrays. */
export type NestedNumericArray = NestedArray<number>;

function createNestedArray<T extends number|string>(
    offset: number, shape: number[],
    slice: (start: number, end: number) => T[],
    isComplex: boolean): NestedArray<T> {
  const dimension = requiredProperty(shape, 0,
      () => new Error('A nested tensor array requires a dimension.'));
  if (shape.length === 1) {
    const length = dimension * (isComplex ? 2 : 1);
    return slice(offset, offset + length);
  }
  const ret: NestedArray<T> = [];
  const rest = shape.slice(1);
  const length = rest.reduce((acc, c) => acc * c) * (isComplex ? 2 : 1);
  for (let i = 0; i < dimension; i++) {
    ret.push(createNestedArray(offset + i * length, rest, slice, isComplex));
  }
  return ret;
}

function scalarArrayValue<T extends number|string>(a: ArrayLike<T>): T {
  const value = requiredProperty(a, 0,
      () => new Error('A scalar tensor requires a value.'));
  return value;
}

// Provide nested arrays of decoded string or numeric tensor data.
export function toNestedArray(
    shape: number[], a: string[],
    // CG305: String nested-array conversion allows omitted complex flag.
    //@cg-expect-error
    isComplex?: boolean): string|NestedArray<string>;
export function toNestedArray(
    shape: number[], a: TypedArray,
    // CG305: Numeric nested-array conversion allows omitted complex flag.
    //@cg-expect-error
    isComplex?: boolean): number|NestedNumericArray;
export function toNestedArray(
    shape: number[], a: TypedArray|string[],
    isComplex = false): number|string|NestedNumericArray|NestedArray<string> {
  if (shape.length === 0) {
    return scalarArrayValue<number|string>(a);
  }
  const size = shape.reduce((acc, c) => acc * c) * (isComplex ? 2 : 1);
  if (size === 0) {
    // A tensor with shape zero should be turned into empty list.
    return [];
  }
  if (size !== a.length) {
    throw new Error(`[${shape}] does not match the input size ${a.length}${
        isComplex ? ' for a complex tensor' : ''}.`);
  }

  if (Array.isArray(a)) {
    return createNestedArray(0, shape, (start, end) => a.slice(start, end),
                             isComplex);
  }
  return createNestedArray(
      0, shape, (start, end) => Array.from(a.subarray(start, end)), isComplex);
}

export function convertBackendValuesAndArrayBuffer(
    data: BackendValues|ArrayBuffer, dtype: DataType) {
  // If is type Uint8Array[], return it directly.
  if (Array.isArray(data)) {
    return data;
  }
  if (dtype === 'float32') {
    return data instanceof Float32Array ? data : new Float32Array(data);
  }
  if (dtype === 'int32') {
    return data instanceof Int32Array ? data : new Int32Array(data);
  }
  if (dtype === 'bool' || dtype === 'string') {
    return Uint8Array.from(new Int32Array(data));
  } else {
    throw new Error(`Unknown dtype ${dtype}`);
  }
}

export function makeOnesTypedArray<D extends DataType>(
    size: number, dtype: D): DataTypeMap[D] {
  const array = makeZerosTypedArray(size, dtype);
  for (let i = 0; i < array.length; i++) {
    array[i] = 1;
  }
  return array;
}

export function makeZerosTypedArray<D extends DataType>(
    size: number, dtype: D): DataTypeMap[D] {
  if (dtype == null || dtype === 'float32' || dtype === 'complex64') {
    return new Float32Array(size) as DataTypeMap[D];
  }
  switch (dtype) {
    case 'int32': {
      return new Int32Array(size) as DataTypeMap[D];
    }
    case 'bool': {
      return new Uint8Array(size) as DataTypeMap[D];
    }
    default: {
      throw new Error(`Unknown data type ${dtype}`);
    }
  }
}

/**
 * Make nested `TypedArray` filled with zeros.
 * @param shape The shape information for the nested array.
 * @param dtype dtype of the array element.
 */
export function makeZerosNestedTypedArray<D extends DataType>(
    shape: number[], dtype: D) {
  const size = shape.reduce((prev, curr) => prev * curr, 1);
  if (dtype == null || dtype === 'float32') {
    return toNestedArray(shape, new Float32Array(size));
  }
  switch (dtype) {
    case 'int32': {
      return toNestedArray(shape, new Int32Array(size));
    }
    case 'bool': {
      return toNestedArray(shape, new Uint8Array(size));
    }
    default: {
      throw new Error(`Unknown data type ${dtype}`);
    }
  }
}

export function assertNonNegativeIntegerDimensions(shape: number[]) {
  shape.forEach(dimSize => {
    assert(
        Number.isInteger(dimSize) && dimSize >= 0,
        () =>
            `Tensor must have a shape comprised of positive integers but got ` +
            `shape [${shape}].`);
  });
}

/**
 * Computes flat index for a given location (multidimentionsal index) in a
 * Tensor/multidimensional array.
 *
 * @param locs Location in the tensor.
 * @param rank Rank of the tensor.
 * @param strides Tensor strides.
 */
export function locToIndex(
    locs: number[], rank: number, strides: number[]): number {
  switch (rank) {
    case 0: {
      return 0;
    }
    case 1: {
      return requiredNumericEntry(locs, 0);
    }
  }
  let index = requiredNumericEntry(locs, locs.length - 1);
  for (let i = 0; i < locs.length - 1; ++i) {
    index += requiredNumericEntry(strides, i) * requiredNumericEntry(locs, i);
  }
  return index;
}

/**
 * Computes the location (multidimensional index) in a
 * tensor/multidimentional array for a given flat index.
 *
 * @param index Index in flat array.
 * @param rank Rank of tensor.
 * @param strides Strides of tensor.
 */
export function indexToLoc(
    index: number, rank: number, strides: number[]): number[] {
  switch (rank) {
    case 0: {
      return [];
    }
    case 1: {
      return [index];
    }
  }
  const locs = new Array<number>(rank);
  for (let i = 0; i < locs.length - 1; ++i) {
    const coordinate = Math.floor(index / requiredNumericEntry(strides, i));
    locs[i] = coordinate;
    index -= coordinate * requiredNumericEntry(strides, i);
  }
  locs[locs.length - 1] = index;
  return locs;
}

/**
 * This method asserts whether an object is a Promise instance.
 * @param object
 */
// CG305: Promise detection accepts arbitrary values and cannot constrain the eventual resolved type.
//@cg-expect-error
export function isPromise(object: unknown): object is Promise<unknown> {
  //  We chose to not use 'obj instanceOf Promise' for two reasons:
  //  1. It only reliably works for es6 Promise, not other Promise
  //  implementations.
  //  2. It doesn't work with framework that uses zone.js. zone.js monkey
  //  patch the async calls, so it is possible the obj (patched) is
  //  comparing to a pre-patched Promise.
  return object != null &&
      (typeof object === 'object' || typeof object === 'function') &&
      // CG305: Thenable detection checks an optional property on arbitrary objects.
      //@cg-expect-error
      'then' in object && typeof object.then === 'function';
}

/** Rounds a non-negative size up to the power of two used by bitonic TopK. */
export function roundUpToPow2(num: number): number {
  let pow2 = 1;
  while (pow2 < num) {
    pow2 *= 2;
  }
  return pow2;
}

/** Describe an arbitrary thrown value without assuming it is an Error. */
// CG305: Error description accepts arbitrary thrown JavaScript values.
//@cg-expect-error
export function describeError(error: unknown, preferStack = false): string {
  try {
    if (typeof error !== 'object' || error === null) {
      return String(error);
    }
    // CG305: Thrown objects may omit stack; the formatter validates it before use.
    //@cg-expect-error
    const stack = preferStack && 'stack' in error ? error.stack : null;
    if (typeof stack === 'string' && stack.length > 0) {
      return stack;
    }
    // CG305: Thrown objects may omit message; the formatter validates it before use.
    //@cg-expect-error
    const message = 'message' in error ? error.message : null;
    return typeof message === 'string' ? message : String(error);
  } catch {
    return 'Unknown error';
  }
}

/** Read a required property or index, preserving falsy values and the caller's error contract. */
export function requiredProperty<T, K extends keyof T>(
    source: T, key: K, missing: () => Error): NonNullable<T[K]> {
  const value = source[key] ?? null;
  if (value === null) {
    throw missing();
  }
  return value;
}

/** Reads a required numeric entry, preserving valid zero and NaN values. */
export function requiredNumericEntry(values: ArrayLike<number>, index: number): number {
  const value = values[index] ?? null;
  if (value === null) {
    throw new Error(`Missing numeric entry at index ${index}.`);
  }
  return value;
}

/** Tests own-key membership without reading an accessor or inherited value. */
export function hasOwnEntry(entries: object, key: PropertyKey): boolean {
  // CG305: An absent own property produces no descriptor and must return false.
  //@cg-expect-error
  return Boolean(Object.getOwnPropertyDescriptor(entries, key));
}

/** Store a data-map key without invoking an inherited property setter. */
export function setNamedEntry<T>(
    entries: {[key: string]: T}, key: string, value: T): void {
  if (hasOwnEntry(entries, key)) {
    entries[key] = value;
    return;
  }
  Object.defineProperty(entries, key, {
    value, enumerable: true, configurable: true, writable: true
  });
}

/** Reads a required named entry while preserving falsy values. */
export function requiredNamedEntry<T>(values: {[key: string]: T}, key: string): NonNullable<T> {
  const value = values[key] ?? null;
  if (value === null) {
    throw new Error(`Missing required entry: ${key}.`);
  }
  return value;
}
