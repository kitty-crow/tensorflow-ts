/**
 * @license
 * Copyright 2022 Google LLC. All Rights Reserved.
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

// The opposite of Extract<T, U>
type Without<T, U> = T extends U ? never : T;

// Do not spy on CompositeArrayBuffer because it is a class constructor.
type NotSpiedOn = 'CompositeArrayBuffer';

type TypedSpy<T> = T extends (...args: never[]) => void ? jasmine.Spy<T> : jasmine.Spy;

export type RecursiveSpy<T> =
  T extends Function ? TypedSpy<T> :
  {[K in Without<keyof T, NotSpiedOn>]: RecursiveSpy<T[K]>} &
  {[K in Extract<keyof T, NotSpiedOn>]: T[K]};

export function spyOnAllFunctions<T>(obj: T): RecursiveSpy<T> {
  // CG305: This utility enumerates arbitrary module exports, including non-function values, and inspects each entry before dispatch.
  //@cg-expect-error
  return Object.fromEntries(Object.entries(obj).map(([key, val]) => {
    // TODO(mattSoulanille): Do not hard code this
    if (key === 'CompositeArrayBuffer') {
      // CG305: The exempt constructor is retained verbatim rather than wrapped in a spy.
      //@cg-expect-error
      return [key, val];
    }
    if (val instanceof Function) {
      return [key, jasmine.createSpy(`${key} spy`, val).and.callThrough()];
    }
    if (val instanceof Array) {
      // CG305: Arrays are intentionally returned unchanged, including heterogeneous module-export arrays.
      //@cg-expect-error
      return [key, val];
    }
    if (val instanceof Object) {
      return [key, spyOnAllFunctions(val)];
    }
    // CG305: Primitive or null exports are returned unchanged rather than coerced.
    //@cg-expect-error
    return [key, val];
  })) as RecursiveSpy<T>;
}
