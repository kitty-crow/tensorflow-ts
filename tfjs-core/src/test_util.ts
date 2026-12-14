/**
 * @license
 * Copyright 2017 Google LLC. All Rights Reserved.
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

import {ENGINE} from './engine';
import {inferShape} from './tensor_util_env';
import {RecursiveArray, TensorLike, TypedArray} from './types';
import {arraysEqual, encodeString, flatten, isString, isTypedArray} from './util';

/** Name for the isolated backend used by engine and environment fixtures. */
export const TEST_BACKEND_NAME = 'test-backend';

/**
 * Read an element that a test requires to exist. Fail at the missing fixture
 * instead of passing an absent value into a later assertion or operation.
 * Null elements are retained: some fixtures intentionally contain null.
 */
// CG305: The fixture accessor intentionally accepts possibly missing elements so tests can fail at the lookup boundary.
//@cg-expect-error
export function requiredTestElement<A extends ArrayLike<{}|null|undefined|void>>(
    values: A, index: number): A[number] & ({}|null) {
  if (values == null) {
    throw new Error('Expected an array-like test fixture.');
  }
  // CG305: The accessor checks a possibly absent array entry before returning it.
  //@cg-expect-error
  const value = values[index];
  if (typeof value === 'undefined') {
    throw new Error(`Missing required test element at index ${index}.`);
  }
  return value;
}

/** Read a fixture value that must be present, preserving its concrete type. */
// CG305: The accessor accepts and rejects an absent fixture value while retaining null.
//@cg-expect-error
export function requiredTestValue<T>(value: T|undefined, name: string): T & ({}|null) {
  if (typeof value === 'undefined') {
    throw new Error(`Missing required test value: ${name}.`);
  }
  return value;
}

/** Read a required named property of a typed fixture, retaining intentional null. */
export function requiredTestProperty<T, K extends keyof T>(
    fixture: T, key: K): T[K] & ({}|null) {
  const value = fixture[key];
  if (typeof value === 'undefined') {
    throw new Error(`Missing required test value: ${String(key)}.`);
  }
  return value;
}

/** Reads a named test fixture entry; a missing key fails at its origin. */
export function requiredTestEntry<T>(values: {[key: string]: T}, key: string): T & ({}|null) {
  if (values == null) {
    throw new Error('Expected a named test fixture.');
  }
  // CG305: The accessor checks a possibly absent named entry before returning it.
  //@cg-expect-error
  const value = values[key];
  if (typeof value === 'undefined') {
    throw new Error(`Missing required test entry: ${key}.`);
  }
  return value;
}

/** Independent sequential numeric input and filter fixtures for convolution tests. */
export function sequentialConvolutionTestInputs(
    totalSizeTensor: number, totalSizeFilter: number):
    {input: number[], filter: number[]} {
  const input = new Array<number>(totalSizeTensor);
  const filter = new Array<number>(totalSizeFilter);
  for (let i = 0; i < totalSizeTensor; i++) {
    input[i] = i + 1;
  }
  for (let i = 0; i < totalSizeFilter; i++) {
    filter[i] = i + 1;
  }
  return {input, filter};
}

/** Canvas-like fixture shared by core and Node pixel conversion tests. */
class MockContext {
  getImageData(x: number, y: number, width: number, height: number) {
    const data = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < data.length; ++i) {
      data[i] = i + 1;
    }
    return {data};
  }
}

export class MockCanvas {
  constructor(public width: number, public height: number) {}
  getContext(type: '2d'): MockContext {
    return new MockContext();
  }
}

/** Parse a serialized object fixture without exposing the parser's any type. */
export function parseTestJsonObject(json: string): {} {
  // CG305: JSON parser output is dynamically typed and validated as a non-array object before return.
  //@cg-expect-error
  const parsed: {}|null = JSON.parse(json);
  if (parsed == null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Expected a JSON object fixture.');
  }
  return parsed;
}

/** Distinguish missing own fields from explicit undefined/null and concrete values. */
export type TestOwnProperty =
    {kind: 'missing'|'undefined'|'null'}|{kind: 'value', value: {}};

export function inspectTestOwnProperty(source: object, key: PropertyKey): TestOwnProperty {
  if ((Object.getOwnPropertyDescriptor(source, key) ?? null) == null) {
    return {kind: 'missing'};
  }
  // CG305: The test inspects the exact dynamic own-property value, including explicit undefined.
  //@cg-expect-error
  const value: {}|null|undefined = Reflect.get(source, key);
  if (typeof value === 'undefined') {
    return {kind: 'undefined'};
  }
  if (value === null) {
    return {kind: 'null'};
  }
  return {kind: 'value', value};
}

/** Read a required string from a loaded JSON manifest, checking every path segment. */
export function requiredTestManifestString(source: {}|null, ...path: string[]): string {
  let current = source;
  for (const name of path) {
    if (current == null || typeof current !== 'object' || Array.isArray(current)) {
      throw new Error(`Expected an object before manifest field: ${name}`);
    }
    if (!Object.keys(current).includes(name)) {
      throw new Error(`Missing manifest field: ${name}`);
    }
    const field = inspectTestOwnProperty(current, name);
    current = field.kind === 'value' ? field.value : null;
  }
  if (typeof current !== 'string') {
    throw new Error(`Expected a string at manifest field: ${path.join('.')}`);
  }
  return current;
}

const TEST_EPSILON_FLOAT32 = 1e-3;
export const TEST_EPSILON_FLOAT16 = 1e-1;

export function expectArraysClose(
    actual: TypedArray|number|RecursiveArray<number>,
    // CG305: Numeric comparison uses default tolerance when epsilon is omitted.
    //@cg-expect-error
    expected: TypedArray|number|RecursiveArray<number>, epsilon?: number) {
  if (epsilon == null) {
    epsilon = testEpsilon();
  }
  return expectArraysPredicate(
      actual, expected, (a, b) => areClose(a as number, b as number, epsilon));
}

export function testEpsilon() {
  return ENGINE.backend.floatPrecision() === 32 ? TEST_EPSILON_FLOAT32 :
                                                  TEST_EPSILON_FLOAT16;
}

function assertMatchingArrayType(actual: TensorLike, expected: TensorLike): void {
  const aType = actual.constructor.name;
  const bType = expected.constructor.name;
  if (aType !== bType) {
    throw new Error(
        `Arrays are of different type. Actual: ${aType}. ` +
        `Expected: ${bType}`);
  }
}

function assertMatchingArrayShape(actual: TensorLike, expected: TensorLike): void {
  const actualShape = inferShape(actual);
  const expectedShape = inferShape(expected);
  if (!arraysEqual(actualShape, expectedShape)) {
    throw new Error(
        `Arrays have different shapes. ` +
        `Actual: [${actualShape}]. Expected: [${expectedShape}]`);
  }
}

function expectArraysPredicate(
    actual: TensorLike, expected: TensorLike,
    predicate: (a: {}, b: {}) => boolean) {
  let checkClassType = true;
  if (isTypedArray(actual) || isTypedArray(expected)) {
    checkClassType = false;
  }
  if (isTypedArray(actual) && isTypedArray(expected)) {
    checkClassType = true;
  }
  if (checkClassType) {
    assertMatchingArrayType(actual, expected);
  }
  if (Array.isArray(actual) && Array.isArray(expected)) {
    assertMatchingArrayShape(actual, expected);
  }

  const actualFlat =
      isTypedArray(actual) ? actual : flatten(actual as RecursiveArray<number>);
  const expectedFlat = isTypedArray(expected) ?
      expected :
      flatten(expected as RecursiveArray<number>);

  if (actualFlat.length !== expectedFlat.length) {
    throw new Error(
        `Arrays have different lengths actual: ${actualFlat.length} vs ` +
        `expected: ${expectedFlat.length}.\n` +
        `Actual:   ${actualFlat}.\n` +
        `Expected: ${expectedFlat}.`);
  }
  for (let i = 0; i < expectedFlat.length; ++i) {
    const a = requiredTestElement(actualFlat, i);
    const e = requiredTestElement(expectedFlat, i);

    if (!predicate(a, e)) {
      throw new Error(
          `Arrays differ: actual[${i}] = ${a}, expected[${i}] = ${e}.\n` +
          `Actual:   ${actualFlat}.\n` +
          `Expected: ${expectedFlat}.`);
    }
  }
  if (typeof expect !== 'undefined') {
    expect().nothing();
  }
}

export interface DoneFn {
  (): void;
  // CG305: Jasmine failure callbacks support an omitted message.
  //@cg-expect-error
  fail: (message?: Error|string) => void;
}

export function expectPromiseToFail(fn: () => Promise<{}>, done: DoneFn): void {
  fn().then(() => done.fail(), () => done());
  if (typeof expect !== 'undefined') {
    expect().nothing();
  }
}

export function expectArraysEqual(actual: TensorLike, expected: TensorLike) {
  const exp = typeof expected === 'string' || typeof expected === 'number' ||
          typeof expected === 'boolean' ?
      [expected] as number[] :
      expected as number[];
  // CG305: Empty actual arrays have no first element; string detection tolerates that.
  //@cg-expect-error
  if (isString(actual) || isString((actual as string[])[0]) ||
      // CG305: Empty expected arrays have no first element; string detection tolerates that.
      //@cg-expect-error
      isString(expected) || isString((expected as string[])[0])) {
    // tslint:disable-next-line: triple-equals
    return expectArraysPredicate(actual, exp, (a, b) => a == b);
  }
  return expectArraysPredicate(
      actual, expected, (a, b) => areClose(a as number, b as number, 0));
}

// CG305: Numeric comparison accepts omitted epsilon.
//@cg-expect-error
export function expectNumbersClose(a: number, e: number, epsilon?: number) {
  if (epsilon == null) {
    epsilon = testEpsilon();
  }
  if (!areClose(a, e, epsilon)) {
    throw new Error(`Numbers differ: actual === ${a}, expected === ${e}`);
  }
  if (typeof expect !== 'undefined') {
    expect().nothing();
  }
}

function areClose(a: number, e: number, epsilon: number): boolean {
  if (!isFinite(a) && !isFinite(e)) {
    return true;
  }
  if (isNaN(a) || isNaN(e) || Math.abs(a - e) > epsilon) {
    return false;
  }
  return true;
}

export function expectValuesInRange(
    actual: TypedArray|number[], low: number, high: number) {
  for (let i = 0; i < actual.length; i++) {
    const value = requiredTestElement(actual, i);
    if (value < low || value > high) {
      throw new Error(
          `Value out of range:${value} low: ${low}, high: ${high}`);
    }
  }
}

export function expectArrayBuffersEqual(
    actual: ArrayBuffer, expected: ArrayBuffer) {
  // Safari does not like comparing ArrayBuffers directly. Wrapping in
  // a Float32Array solves this issue.
  const actualArray = new Float32Array(actual);
  const expectedArray = new Float32Array(expected);
  if (actualArray.length !== expectedArray.length) {
    throw new Error(
        'Expected ArrayBuffer to be of length ' +
        `${expectedArray.length}, but it was ${actualArray.length}`);
  }

  for (let i = 0; i < expectedArray.length; i++) {
    const actualValue = requiredTestElement(actualArray, i);
    const expectedValue = requiredTestElement(expectedArray, i);
    if (actualValue !== expectedValue) {
      throw new Error(
          `Expected ArrayBuffer value at ${i} to be ` +
          `${expectedValue} but got ${actualValue} instead`);
    }
  }
}

/** Encodes strings into utf-8 bytes. */
export function encodeStrings(a: RecursiveArray<{}>):
    RecursiveArray<Uint8Array> {
  for (let i = 0; i < (a as Array<{}>).length; i++) {
    const val = a[i] ?? null;
    if (!Array.isArray(val) && typeof val !== 'string') {
      throw new TypeError(`Expected a string at index ${i}.`);
    }
    if (typeof val === 'string') {
      a[i] = encodeString(val);
    } else {
      encodeStrings(val);
    }
  }
  return a as RecursiveArray<Uint8Array>;
}

/** Creates an HTMLVideoElement with autoplay-friendly default settings. */
export function createVideoElement(source: HTMLSourceElement):
    Promise<HTMLVideoElement> {
  const video = document.createElement('video');
  if ('playsInline' in video) {
    video.playsInline = true;
  }
  video.muted = true;
  video.loop = true;
  video.style.position = 'fixed';
  video.style.left = '0px';
  video.style.top = '0px';

  video.preload = 'auto';
  video.appendChild(source);
  return new Promise(resolve => {
    video.addEventListener('loadeddata', _ => resolve(video));
    video.load();
  });
}

export async function play(video: HTMLVideoElement) {
  await video.play();
  if ('requestVideoFrameCallback' in video) {
    await new Promise<number>(resolve => {
      video.requestVideoFrameCallback(resolve);
    });
  }
}

/** Requires a real string message when a test expects a rejection. */
// CG305: The error assertion accepts arbitrary rejection values before checking message.
//@cg-expect-error
export function requiredTestErrorMessage(error: unknown): string {
  if (typeof error === 'object' && error !== null && 'message' in error &&
      // CG305: A thrown object can omit its message property; check the runtime type.
      //@cg-expect-error
      typeof error.message === 'string') {
    return error.message;
  }
  throw new Error('Expected a rejection with a string message.');
}

/** Reports rejected promises without assuming that the reason is an Error. */
// CG305: The test failure formatter accepts arbitrary thrown values.
//@cg-expect-error
export function testFailureDescription(error: unknown): string {
  if (typeof error !== 'object' || error === null) {
    return String(error);
  }
  // CG305: A thrown object can omit its stack; use only a string stack.
  //@cg-expect-error
  if ('stack' in error && typeof error.stack === 'string') {
    return error.stack;
  }
  // CG305: A thrown object can omit its message; use only a string message.
  //@cg-expect-error
  if ('message' in error && typeof error.message === 'string') {
    return error.message;
  }
  return String(error);
}

/** Fails if a promise fulfils or rejects without an Error, otherwise returns its message. */
export async function rejectedError<T>(promise: Promise<T>): Promise<Error> {
  try {
    await promise;
  // CG305: JavaScript rejection reasons can be arbitrary values, not just Error instances.
  //@cg-expect-error
  } catch (error: unknown) {
    if (!(error instanceof Error)) {
      throw new Error('Expected an Error rejection.');
    }
    return error;
  }
  throw new Error('Expected promise to reject.');
}

/** Returns the message of a runtime-checked Error rejection. */
export async function rejectedErrorMessage<T>(promise: Promise<T>): Promise<string> {
  return (await rejectedError(promise)).message;
}
