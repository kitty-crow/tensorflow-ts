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
 *
 * =============================================================================
 */

import * as tf from '@tensorflow/tfjs-core';

// tslint:disable:no-any

/**
 * A return value for a mapping function that can be applied via deepMap.
 *
 * If recurse is true, the value should be empty, and iteration will continue
 * into the object or array.
 */
// CG305: The public mapper result defaults to arbitrary user-defined values for callers that omit its type argument.
//@cg-expect-error
export type DeepMapResult<T = any> = {
  value: T,
  recurse: boolean
};

/** The mapped structure contains mapped leaves, copied Blobs and nested containers. */
export type DeepMapTree<T> = T|Blob|null|DeepMapArray<T>|DeepMapObject<T>;
export interface DeepMapArray<T> extends Array<DeepMapTree<T>> {}
export interface DeepMapObject<T> {
  [key: string]: DeepMapTree<T>;
}

interface MappedLeaf<T> {
  value: T;
}

/** Write enumerable properties with the same strict assignment semantics as the input. */
function setMappedProperty<T>(target: object, key: string, value: T): void {
  if (!Reflect.set(target, key, value)) {
    throw new TypeError(`Cannot assign mapped property '${key}'.`);
  }
}

/**
 * Rebuild the enumerable structure in its original enumeration order.
 * Keep sparse array slots, inherited enumerable keys and assignment semantics;
 * the caller decides how the children and the prototype are mapped.
 */
function mapEnumerableChildren<T>(input: object,
    containedIn: Set<object>, mapChild: (key: string) => DeepMapTree<T>):
    DeepMapArray<T>|DeepMapObject<T> {
  const mapped: DeepMapArray<T>|DeepMapObject<T> = Array.isArray(input) ? [] : {};
  containedIn.add(input);
  for (const key in input) {
    setMappedProperty(mapped, key, mapChild(key));
  }
  containedIn.delete(input);
  return mapped;
}

/** Only objects on the active reference path are cycles; shared leaves are valid. */
// CG305: Cycle detection receives arbitrary mapper input, including primitive leaves, and tests object identity only after the object guard.
//@cg-expect-error
function assertAcyclic(input: unknown, path: Set<object>): void {
  if (input != null && typeof input === 'object' && path.has(input)) {
    throw new Error('Circular references are not supported.');
  }
}

/** A replacement and a recursive traversal are mutually exclusive. */
function assertMappingDecision<T>(result: DeepMapResult<T>, operation: 'map'|'zip'): void {
  if (result.recurse && result.value !== null) {
    throw new Error(
        `A deep ${operation} function may not return both a value and recurse=true.`);
  }
}

/** Validate the container only when a mapper elects to recurse. */
// CG305: Recursion accepts arbitrary input and validates the container before traversing it.
//@cg-expect-error
function requireIterable(input: unknown): object {
  if (!isIterable(input)) {
    throw new Error(`Can't recurse into non-iterable type: ${input}`);
  }
  return input;
}

/** The zip contract permits primitive leaves but not property access on null. */
// CG305: Zip peers may be primitives or arbitrary objects; the property value is deliberately unknown until the supplied zip callback inspects it.
//@cg-expect-error
function readZipProperty(value: unknown, key: string): unknown {
  if (value == null) {
    throw new TypeError(`Cannot read zip property '${key}' from ${value}.`);
  }
  // CG305: Reflect.get with the original receiver preserves primitive boxing, getters and inherited peer properties; arbitrary child values are passed to the zip callback.
  //@cg-expect-error
  return Reflect.get(Object(value), key, value);
}

/**
 * Apply a mapping function to a nested structure in a recursive manner.
 *
 * The result of the mapping is an object with the same nested structure (i.e.,
 * of arrays and dicts) as the input, except that some subtrees are replaced,
 * according to the results of the mapping function.
 *
 * Mappings are memoized.  Thus, if the nested structure contains the same
 * object in multiple positions, the output will contain the same mapped object
 * in those positions.  Cycles are not supported, however.
 *
 * @param input: The object to which to apply the mapping function.
 * @param mapFn: A function that expects a single node of the object tree, and
 *   returns a `DeepMapResult`.  The `DeepMapResult` either provides a
 *   replacement value for that node (i.e., replacing the subtree), or indicates
 *   that the node should be processed recursively.
 */
// CG305: deepMap accepts arbitrary JS trees and passes each unclassified leaf to the caller-provided mapper.
//@cg-expect-error
export function deepMap<T>(input: unknown, mapFn: (x: unknown) => DeepMapResult<T>): DeepMapTree<T> {
  return deepMapInternal(input, mapFn);
}

/**
 * @param seen: A Map of known object mappings (i.e., memoized results of
 *   `mapFn()`)
 * @param containedIn: An set containing objects on the reference path currently
 *   being processed (used to detect cycles).
 */
function deepMapInternal<T>(
    // CG305: Recursive mapping must pass arbitrary nested children to the caller's mapper without guessing their types.
    //@cg-expect-error
    input: unknown, mapFn: (x: unknown) => DeepMapResult<T>,
    // CG305: Memoisation uses arbitrary leaf identity as keys, including primitive values and objects; the record retains an undefined mapped value.
    //@cg-expect-error
    seen = new Map<unknown, MappedLeaf<T>>(),
    containedIn = new Set<object>()): DeepMapTree<T> {
  if (input == null) {
    return null;
  }
  if (typeof Blob === 'function' && input instanceof Blob) {
    return input.slice();
  }

  assertAcyclic(input, containedIn);
  // Store leaves in a record so even an explicitly undefined mapping is memoised.
  const previous = seen.get(input) ?? null;
  if (previous != null) {
    return previous.value;
  }
  const result = mapFn(input);

  assertMappingDecision(result, 'map');

  if (!result.recurse) {
    // CG305: Memoisation stores caller-defined leaf identity and its replacement even if the replacement is undefined.
    //@cg-expect-error
    seen.set(input, {value: result.value});
    return result.value;
  }
  {
    const container = requireIterable(input);
    const mappedIterable = mapEnumerableChildren<T>(container, containedIn, key => {
      // CG305: Reflect.get reads arbitrary user-defined child values before recursive mapping.
      //@cg-expect-error
      const child: unknown = Reflect.get(container, key);
      return deepMapInternal(child, mapFn, seen, containedIn);
    });
    // CG305: The prototype is arbitrary user-controlled data and is preserved without coercion.
    //@cg-expect-error
    const proto: unknown = Reflect.get(container, '__proto__');
    if (proto) {
      setMappedProperty(mappedIterable, '__proto__', proto);
    }
    return mappedIterable;
  }
}

// TODO(soergel, kangyizhang) Reconsider naming of deepZip() to avoid confusion
// with zip()

/**
 * Zip nested structures together in a recursive manner.
 *
 * This has the effect of transposing or pivoting data, e.g. converting it from
 * a row-major representation to a column-major representation.
 *
 * For example, `deepZip([{a: 1, b: 2}, {a: 3, b: 4}])` returns
 * `{a: [1, 3], b: [2, 4]}`.
 *
 * The inputs should all have the same nested structure (i.e., of arrays and
 * dicts).  The result is a single object with the same nested structure, where
 * the leaves are arrays collecting the values of the inputs at that location
 * (or, optionally, the result of a custom function applied to those arrays).
 *
 * @param inputs: An array of the objects to zip together.
 * @param zipFn: (optional) A function that expects an array of elements at a
 *   single node of the object tree, and returns a `DeepMapResult`.  The
 *   `DeepMapResult` either provides a result value for that node (i.e.,
 *   representing the subtree), or indicates that the node should be processed
 *   recursively.  The default zipFn recurses as far as possible and places
 *   arrays at the leaves.
 */
// CG305: Default deepZip accepts heterogeneous arbitrary trees and collects their unclassified leaf values in arrays.
//@cg-expect-error
export function deepZip(inputs: unknown[]): DeepMapTree<unknown[]>;
export function deepZip<T>(
    // CG305: Custom zip callbacks receive arbitrary values from each input tree, including missing peer properties.
    //@cg-expect-error
    inputs: unknown[], zipFn: (xs: unknown[]) => DeepMapResult<T>): DeepMapTree<T>;
// CG305: The overload implementation preserves both custom mapped leaves and the default arbitrary leaf arrays.
//@cg-expect-error
export function deepZip<T>(
    // CG305: Zip accepts arbitrary heterogeneous input trees.
    //@cg-expect-error
    inputs: unknown[],
    // CG305: Default zip collects arbitrary peer leaves; custom zip callbacks independently classify the values.
    //@cg-expect-error
    zipFn: (xs: unknown[]) => DeepMapResult<T|unknown[]> = zipToList):
    // CG305: The result includes either arbitrary collected leaves or the custom mapper's replacement.
    //@cg-expect-error
    DeepMapTree<T|unknown[]> {
  // CG305: The recursive zip implementation preserves the overload's arbitrary input and output leaf contract.
  //@cg-expect-error
  return deepZipInternal(inputs, zipFn);
}

/**
 * @param containedIn: An set containing objects on the reference path currently
 *   being processed (used to detect cycles).
 */
function deepZipInternal<T>(
    // CG305: Recursive zip passes arbitrary peer values to the caller's mapping decision.
    //@cg-expect-error
    inputs: unknown[], zipFn: (xs: unknown[]) => DeepMapResult<T>,
    containedIn = new Set<object>()): DeepMapTree<T> {
  // The recursion follows the structure of input 0; it's assumed that all the
  // other inputs have the same structure.
  // CG305: An empty input list is valid; the first entry may be absent and is passed to cycle detection.
  //@cg-expect-error
  const input = inputs[0];
  assertAcyclic(input, containedIn);
  const result = zipFn(inputs);

  assertMappingDecision(result, 'zip');

  if (!result.recurse) {
    return result.value;
  }
  return mapEnumerableChildren<T>(requireIterable(input), containedIn, key =>
      // CG305: Zipping accepts heterogeneous child values from arbitrary user containers.
      //@cg-expect-error
      deepZipInternal(inputs.map(x => readZipProperty(x, key)), zipFn, containedIn));
}

// tslint:disable-next-line:no-any
export function zipToList<T>(x: T[]): DeepMapResult<T[]> {
  if (x === null) {
    return null;
  }
  // TODO(soergel): validate array type?

  // CG305: The empty zip case is valid and must inspect an absent first element without throwing.
  //@cg-expect-error
  if (isIterable(x[0])) {
    return {value: null, recurse: true};
  } else {
    return {value: x, recurse: false};
  }
}

/**
 * A return value for an async map function for use with mapAsyncTree.
 *
 * If recurse is true, the value should be empty, and iteration will continue
 * into the object or array.
 */
// CG305: The async mapper result defaults to arbitrary user-defined values for callers omitting its type argument.
//@cg-expect-error
export type DeepMapAsyncResult<T = any> = {
  value: Promise<T>,
  recurse: boolean
};

/**
 * Apply an async mapping function to a nested structure in a recursive manner.
 *
 * This first creates a nested structure of Promises, and then awaits all of
 * those, resulting in a single Promise for a resolved nested structure.
 *
 * The result of the mapping is an object with the same nested structure (i.e.,
 * of arrays and dicts) as the input, except that some subtrees are replaced,
 * according to the results of the mapping function.
 *
 * Mappings are memoized.  Thus, if the nested structure contains the same
 * object in multiple positions, the output will contain the same mapped object
 * in those positions.  Cycles are not supported, however.
 *
 * @param input: The object to which to apply the mapping function.
 * @param mapFn: A function that expects a single node of the object tree, and
 *   returns a `DeepMapAsyncResult`.  The `DeepMapAsyncResult` either provides
 *   a `Promise` for a replacement value for that node (i.e., replacing the
 *   subtree), or indicates that the node should be processed recursively.  Note
 *   that the decision whether or not to recurse must be made immediately; only
 *   the mapped value may be promised.
 */
export async function mapAsyncTree<T>(
    // CG305: Async mapping receives arbitrary JS trees, just like deepMap; callers classify the leaves.
    //@cg-expect-error
    input: unknown, mapFn: (x: unknown) => DeepMapAsyncResult<T>):
    Promise<DeepMapTree<Awaited<T>|Promise<T>>> {
  // CG305: The first pass caches promises by arbitrary primitive or object identity.
  //@cg-expect-error
  const seen = new Map<unknown, MappedLeaf<Promise<T>>>();

  // First do a normal deepMap, collecting Promises in 'seen' as a side effect.
  deepMapInternal(input, mapFn, seen);

  // Start every resolution concurrently and preserve key-based lookup in the
  // second traversal; resolution order is not observable by the mapper.
  // CG305: The second pass retains the same arbitrary keys and resolved or unawaited leaf values.
  //@cg-expect-error
  const resolved = new Map<unknown, MappedLeaf<Awaited<T>|Promise<T>>>();
  // CG305: The promise-resolution pass preserves arbitrary original keys, including primitive identity.
  //@cg-expect-error
  await Promise.all(Array.from(seen, async ([key, entry]) => {
    const value = entry.value;
    const mappedValue = tf.util.isPromise(value) ? await value : value;
    // CG305: Resolved leaves are stored against their original arbitrary keys before the second traversal.
    //@cg-expect-error
    resolved.set(key, {value: mappedValue});
  }));

  // Normal deepMap again, this time filling in the resolved values.
  // It's unfortunate that we have to do two passes.
  // TODO(soergel): test performance and think harder about a fast solution.
  const result = deepMapInternal<Awaited<T>|Promise<T>>(input, mapFn, resolved);
  return result;
}

/**
 * Determine whether the argument is iterable.
 *
 * @returns true if the argument is an array or any non-Tensor object.
 */
// tslint:disable-next-line:no-any
// CG305: This predicate must accept arbitrary inputs to distinguish traversable containers from primitives and tensors.
//@cg-expect-error
export function isIterable(obj: unknown): obj is object {
  let isTextDecoder = false;
  if (tf.env().get('IS_BROWSER')) {
    isTextDecoder = obj instanceof TextDecoder;
  } else {
    // tslint:disable-next-line:no-require-imports
    // CG305: Node's dynamic require returns an untyped module; the destructured decoder is used only for instanceof validation.
    //@cg-expect-error
    const {StringDecoder}: typeof import('string_decoder') = require('string_decoder');
    isTextDecoder = obj instanceof StringDecoder;
  }
  return obj != null && (!ArrayBuffer.isView(obj)) &&
      (Array.isArray(obj) ||
       (typeof obj === 'object' && !(obj instanceof tf.Tensor) &&
        !(obj instanceof Promise) && !isTextDecoder));
}

/**
 * Determine whether the argument can be converted to Tensor.
 *
 * Tensors, primitives, arrays, and TypedArrays all qualify; anything else does
 * not.
 *
 * @returns true if the argument can be converted to Tensor.
 */
// tslint:disable-next-line:no-any
// CG305: Tensor convertibility is tested on arbitrary input, including null and non-tensor values.
//@cg-expect-error
export function canTensorify(obj: unknown): boolean {
  return obj == null || isPrimitive(obj) || Array.isArray(obj) ||
      (typeof obj === 'object' && (obj instanceof tf.Tensor)) ||
      tf.util.isTypedArray(obj);
}

/**
 * Returns true if the given `value` is a primitive type. Otherwise returns
 * false. This is equivalant to node util.isPrimitive
 */
// CG305: Primitive detection intentionally accepts arbitrary JS input and checks its runtime kind.
//@cg-expect-error
function isPrimitive(value: unknown): boolean {
  return (
      value === null ||
      (typeof value !== 'object' && typeof value !== 'function'));
}
