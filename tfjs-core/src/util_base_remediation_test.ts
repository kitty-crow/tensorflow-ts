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

// Standalone Jasmine specs need the same platform registration as core.
import {isRunnerConstructor} from './node_test_runner';
import './base_side_effects';

import {flatten, toTypedArray} from './util';
import {TensorBuffer, Variable} from './tensor';
import {getOrCreateOptimizerVariable, OptimizerVariable} from './optimizers/optimizer';
import {Rank} from './types';
import {env} from './environment';
import {getGradient, GradConfig, registerGradient, unregisterGradient} from './kernel_registry';
import {basename, concatenateTypedArrays, decodeWeights} from './io/io_utils';
import {IORouterRegistry} from './io/router_registry';
import {MockCanvas, parseTestJsonObject, requiredTestElement, requiredTestEntry, requiredTestValue} from './test_util';
import {repeatedTry, isPromise, describeError, hasOwnEntry, setNamedEntry, checkConversionForErrors, requiredNamedEntry, requiredNumericEntry, requiredProperty, assertArrayLength, inferFromImplicitShape, indexToLoc, locToIndex, roundUpToPow2, sizeFromShape, squeezeShape, sum, toNestedArray} from './util_base';

describe('shape utility regression coverage', () => {
  it('infers a missing dimension without mutating the input', () => {
    const shape = [2, -1, 3];
    expect(inferFromImplicitShape(shape, 24)).toEqual([2, 4, 3]);
    expect(shape).toEqual([2, -1, 3]);
  });
  it('preserves explicit shape identity and zero-size behaviour', () => {
    const shape = [2, 3];
    expect(inferFromImplicitShape(shape, 6)).toBe(shape);
    expect(inferFromImplicitShape(shape, 0)).toBe(shape);
  });
  it('rejects invalid implicit shapes', () => {
    expect(() => inferFromImplicitShape([-1, -1], 6)).toThrowError();
    expect(() => inferFromImplicitShape([-2], 6)).toThrowError();
    expect(() => inferFromImplicitShape([2, 3], 5)).toThrowError();
    expect(() => inferFromImplicitShape([0, -1], 0)).toThrowError();
    expect(() => inferFromImplicitShape([2, -1], 5)).toThrowError();
  });
  it('keeps unselected singleton dimensions', () => {
    expect(squeezeShape([1, 2, 1, 1], [2])).toEqual({
      newShape: [1, 2, 1], keptDims: [0, 1, 3]
    });
    expect(squeezeShape([1, 2, 1], [])).toEqual({
      newShape: [2], keptDims: [1]
    });
    expect(() => squeezeShape([1, 2], [1])).toThrowError();
  });
  it('preserves scalar zero and rejects missing scalar values', () => {
    expect(toNestedArray([], new Float32Array([0])) === 0).toBe(true);
    expect(() => toNestedArray([], new Float32Array(0))).toThrowError();
  });
});

describe('nested string and numeric tensor conversion', () => {
  it('preserves empty strings, Unicode and scalar values', () => {
    expect(toNestedArray([], ['']) === '').toBe(true);
    expect(toNestedArray([], ['é']) === 'é').toBe(true);
    expect(() => toNestedArray([], [])).toThrowError();
  });

  it('copies string rows without mutating the flat input', () => {
    const values = ['', 'é', 'a', 'b'];
    expect(JSON.stringify(toNestedArray([2, 2], values)))
        .toBe(JSON.stringify([['', 'é'], ['a', 'b']]));
    expect(values).toEqual(['', 'é', 'a', 'b']);
    expect(JSON.stringify(toNestedArray([0], []))).toBe('[]');
    expect(() => toNestedArray([2], ['a'])).toThrowError();
  });

  it('preserves numeric and interleaved complex rows', () => {
    const values = new Float32Array([0, 1, 2, 3]);
    expect(JSON.stringify(toNestedArray([2, 2], values)))
        .toBe('[[0,1],[2,3]]');
    expect(JSON.stringify(toNestedArray([2, 1], values, true)))
        .toBe('[[0,1],[2,3]]');
  });
});

describe('promise recognition', () => {
  it('recognises thenables and returns a boolean for non-promises', () => {
    expect(isPromise(Promise.resolve(0))).toBe(true);
    expect(isPromise({then: () => {}})).toBe(true);
    expect(isPromise({then: 0})).toBe(false);
    expect(isPromise(0)).toBe(false);
    expect(isPromise(null)).toBe(false);
    expect(isPromise('')).toBe(false);
  });
});

describe('saved tensor array contract', () => {
  it('retains null and narrows a checked tuple of optional values', () => {
    // CG305: The fixture exercises narrowing of a tuple whose elements can be undefined while retaining null.
    //@cg-expect-error
    const values: Array<number|null|undefined> = [0, null];
    assertArrayLength(values, 2);
    const [first, second]: [number|null, number|null] = values;
    expect(first).toBe(0);
    expect(second).toBeNull();
  });
  it('retains valid references and order', () => {
    const first = {id: 1};
    const second = {id: 2};
    const saved = [first, second];
    assertArrayLength(saved, 2);
    const [a, b] = saved;
    expect(a).toBe(first);
    expect(b).toBe(second);
  });
  it('rejects too few, too many and sparse entries', () => {
    expect(() => assertArrayLength([1], 2)).toThrowError();
    expect(() => assertArrayLength([1, 2, 3], 2)).toThrowError();
    expect(() => assertArrayLength(new Array<number>(2), 2)).toThrowError();
  });
});

describe('native output and gather geometry contracts', () => {
  it('retains exact one- and three-output result order', () => {
    const one = [0];
    assertArrayLength(one, 1);
    expect(one).toEqual([0]);
    const three = [0, 2, 1];
    assertArrayLength(three, 3);
    expect(three).toEqual([0, 2, 1]);
    expect(() => assertArrayLength([], 1)).toThrowError();
    expect(() => assertArrayLength([0, 1], 3)).toThrowError();
  });
  it('reads a zero-sized gather dimension and rejects a missing axis', () => {
    expect(requiredNumericEntry([2, 0], 1)).toBe(0);
    expect(() => requiredNumericEntry([2, 0], 2)).toThrowError();
  });
});

describe('bitonic TopK size', () => {
  it('retains the shared power-of-two rounding contract', () => {
    expect([0, 1, 2, 3, 8, 9, 1025].map(roundUpToPow2))
        .toEqual([1, 1, 2, 4, 8, 16, 2048]);
  });
});

describe('required named test fixture', () => {
  it('preserves present values including falsy and null values', () => {
    const values: {[key: string]: number|string|boolean|null} = {
      zero: 0, empty: '', flag: false, absent: null
    };
    expect(requiredTestEntry(values, 'zero')).toBe(0);
    expect(requiredTestEntry(values, 'empty')).toBe('');
    expect(requiredTestEntry(values, 'flag')).toBe(false);
    expect(requiredTestEntry(values, 'absent')).toBeNull();
  });
  it('fails at the missing key instead of passing an absent value', () => {
    expect(() => requiredTestEntry({present: 1}, 'missing'))
        .toThrowError('Missing required test entry: missing.');
  });
  it('rejects an explicitly undefined fixture entry', () => {
    // CG305: The fixture must contain an explicitly undefined dictionary value to test rejection.
    //@cg-expect-error
    const values: {[key: string]: number|undefined} = {present: undefined};
    expect(() => requiredTestEntry(values, 'present'))
        .toThrowError('Missing required test entry: present.');
  });
});

describe('checked coordinate conversion', () => {
  it('round trips non-square shapes and scalar coordinates', () => {
    expect(indexToLoc(17, 3, [12, 4])).toEqual([1, 1, 1]);
    expect(locToIndex([1, 1, 1], 3, [12, 4])).toBe(17);
    expect(indexToLoc(0, 0, [])).toEqual([]);
    expect(locToIndex([], 0, [])).toBe(0);
  });
  it('rejects missing stride data rather than producing NaN', () => {
    expect(() => indexToLoc(17, 3, [12])).toThrowError();
    expect(() => locToIndex([1, 1, 1], 3, [12])).toThrowError();
  });
});


describe('own dictionary entries', () => {
  it('distinguishes own descriptors from inherited names without reading getters', () => {
    let reads = 0;
    const entries = {hasOwnProperty: false, zero: 0, empty: '',
      get lazy() { reads++; return 1; }};
    Object.defineProperty(entries, 'hidden', {value: null});
    expect(hasOwnEntry(entries, 'hasOwnProperty')).toBeTrue();
    expect(hasOwnEntry(entries, 'zero')).toBeTrue();
    expect(hasOwnEntry(entries, 'empty')).toBeTrue();
    expect(hasOwnEntry(entries, 'hidden')).toBeTrue();
    expect(hasOwnEntry(entries, 'lazy')).toBeTrue();
    expect(hasOwnEntry(entries, 'constructor')).toBeFalse();
    expect(hasOwnEntry(entries, '__proto__')).toBeFalse();
    expect(reads).toBe(0);
    expect(Reflect.setPrototypeOf(entries, null)).toBeTrue();
    expect(hasOwnEntry(entries, 'hasOwnProperty')).toBeTrue();
    expect(hasOwnEntry(entries, 'missing')).toBeFalse();
  });

  it('retains special data keys and existing own entries on assignment', () => {
    const entries: {[key: string]: number} = {zero: 0};
    setNamedEntry(entries, '__proto__', 7);
    setNamedEntry(entries, 'constructor', 8);
    setNamedEntry(entries, 'zero', 9);
    expect(Object.keys(entries)).toEqual(['zero', '__proto__', 'constructor']);
    expect(requiredNamedEntry(entries, '__proto__')).toBe(7);
    expect(requiredNamedEntry(entries, 'constructor')).toBe(8);
    expect(requiredNamedEntry(entries, 'zero')).toBe(9);
  });
});

describe('required runtime named entry', () => {
  it('preserves zero, false and object identity', () => {
    const object = {value: 1};
    expect(requiredNamedEntry({zero: 0}, 'zero')).toBe(0);
    expect(requiredNamedEntry({flag: false}, 'flag')).toBe(false);
    expect(requiredNamedEntry({object}, 'object')).toBe(object);
  });
  it('rejects absent or null entries', () => {
    expect(() => requiredNamedEntry({}, 'missing')).toThrowError(/Missing required entry/);
    expect(() => requiredNamedEntry({missing: null}, 'missing')).toThrowError(/Missing required entry/);
  });
});


describe('required test values', () => {
  it('retains zero, false and null, but rejects undefined', () => {
    expect(requiredTestValue(0, 'count')).toBe(0);
    expect(requiredTestValue(false, 'flag')).toBe(false);
    expect(requiredTestValue(null, 'nullable')).toBeNull();
    // CG305: The accessor rejection test requires an explicitly undefined input.
    //@cg-expect-error
    expect(() => requiredTestValue(undefined, 'missing')).toThrowError(/missing/);
  });
});


describe('flatten traversal', () => {
  it('preserves destination identity and depth-first ordering', () => {
    const result = [0];
    expect(flatten([1, [2, 3], 4], result)).toBe(result);
    expect(result).toEqual([0, 1, 2, 3, 4]);
    expect(flatten([[], [5]])).toEqual([5]);
  });

  it('flattens typed arrays or retains them when requested', () => {
    const values = new Float32Array([0, 2]);
    expect(flatten<number|Float32Array>([1, values])).toEqual([1, 0, 2]);
    const preserved = flatten<Float32Array>(values, [], true);
    expect(preserved.length).toBe(1);
    expect(requiredTestElement(preserved, 0)).toBe(values);
  });
});

describe('Registered platform typed utility contract', () => {
  it('preserves UTF-8 bytes, empty decoding and typed array detection', () => {
    const platform = env().platform;
    const bytes = platform.encode('é', 'utf-8');
    expect(Array.from(bytes)).toEqual([195, 169]);
    expect(platform.decode(bytes, 'utf-8')).toBe('é');
    expect(platform.decode(new Uint8Array(0), 'utf-8')).toBe('');
    expect(platform.isTypedArray(bytes)).toBe(true);
    expect(platform.isTypedArray([195, 169])).toBe(false);
  });
});

describe('weight byte and metadata validation', () => {
  it('copies exactly the bytes of mixed subviews including empty views', () => {
    const bytes = new Uint8Array([9, 1, 2, 8]);
    const ints = new Int32Array([7, 0x01020304, 9]);
    const floats = new Float32Array([7, -0, 9]);
    const output = concatenateTypedArrays([
      bytes.subarray(1, 3), ints.subarray(1, 2),
      floats.subarray(1, 2), bytes.subarray(0, 0)
    ]);
    const expected = [
      1, 2, ...Array.from(new Uint8Array(ints.buffer, 4, 4)),
      ...Array.from(new Uint8Array(floats.buffer, 4, 4))
    ];
    expect(Array.from(new Uint8Array(output))).toEqual(expected);
    expect(Array.from(bytes)).toEqual([9, 1, 2, 8]);
    expect(concatenateTypedArrays([]).byteLength).toBe(0);
  });

  it('rejects missing or undefined integer quantisation metadata', () => {
    const bytes = new Uint8Array([1, 0]).buffer;
    expect(() => decodeWeights(bytes, [{
      name: 'missingMin', shape: [1], dtype: 'float32',
      quantization: {dtype: 'uint8', scale: 0}
    }])).toThrowError(/min and scale/);
    expect(() => decodeWeights(bytes, [{
      name: 'missingScale', shape: [1], dtype: 'int32',
      // CG305: Quantization validation distinguishes missing scale from zero; preserve explicit undefined.
      //@cg-expect-error
      quantization: {dtype: 'uint16', min: 0, scale: undefined}
    }])).toThrowError(/min and scale/);
  });
});


describe('weight framing and basename regressions', () => {
  it('rejects a missing string length prefix before decoding a tensor', () => {
    expect(() => decodeWeights(new ArrayBuffer(0), [{
      name: 'missingLength', shape: [1], dtype: 'string'
    }])).toThrowError();
  });
  it('retains path trimming, root and trailing separator behavior', () => {
    expect(basename(' /a/b/// ')).toBe('b');
    expect(basename('/')).toBe('');
    expect(basename('')).toBe('');
    expect(basename('plain')).toBe('plain');
  });
});

describe('required numeric reductions', () => {
  it('retains zero, empty products and NaN values', () => {
    expect(sum([0, -2, 2])).toBe(0);
    expect(sum([])).toBe(0);
    expect(sum([NaN])).toBeNaN();
    expect(sizeFromShape([])).toBe(1);
    expect(sizeFromShape([2, 0, 3])).toBe(0);
    expect(sizeFromShape([2, 3, 4])).toBe(24);
  });
  it('rejects missing concrete coordinates', () => {
    expect(() => sum(new Array<number>(1))).toThrowError();
    expect(() => sizeFromShape(new Array<number>(1))).toThrowError();
    expect(() => inferFromImplicitShape(new Array<number>(1), 1))
        .toThrowError();
  });
});

describe('required nested test fixtures', () => {
  it('preserves present elements at every level', () => {
    const rows = [[0, 2], [3, 4]];
    expect(requiredTestElement(requiredTestElement(rows, 0), 0)).toBe(0);
    expect(requiredTestElement(requiredTestElement(rows, 1), 1)).toBe(4);
    const signatures = {default: {inputs: {x: {name: 'x:0'}}}};
    const signature = requiredTestEntry(signatures, 'default');
    expect(requiredTestEntry(signature.inputs, 'x').name).toBe('x:0');
  });
  it('rejects missing nested elements and named entries', () => {
    const rows: number[][] = [[1], []];
    expect(() => requiredTestElement(requiredTestElement(rows, 1), 0))
        .toThrowError();
    expect(() => requiredTestEntry({x: {name: 'x:0'}}, 'missing'))
        .toThrowError();
  });
});

describe('TensorBuffer coordinate contracts', () => {
  it('preserves scalar, zero, NaN and empty string values', () => {
    const scalar = new TensorBuffer<Rank.R0, 'float32'>(
        [], 'float32', new Float32Array([7]));
    expect(scalar.get()).toBe(7);
    expect(scalar.get(0)).toBe(7);
    const matrix = new TensorBuffer<Rank.R2, 'float32'>(
        [2, 2], 'float32', new Float32Array([0, NaN, 2, 3]));
    expect(matrix.get(0, 0)).toBe(0);
    expect(Number.isNaN(matrix.get(0, 1))).toBe(true);
    expect(matrix.locToIndex([1, 1])).toBe(3);
    expect(matrix.get(1, 1)).toBe(3);
    const strings = new TensorBuffer<Rank.R1, 'string'>([1], 'string', ['']);
    expect(strings.get(0)).toBe('');
  });

  it('rejects missing coordinates and inaccessible buffer entries', () => {
    const matrix = new TensorBuffer<Rank.R2, 'float32'>(
        [2, 2], 'float32', new Float32Array(4));
    expect(() => matrix.get(2, 0)).toThrowError();
    expect(() => matrix.get(0, 0, 0)).toThrowError();
    expect(() => matrix.get(0, 0.5)).toThrowError();
    expect(() => matrix.locToIndex([])).toThrowError();
  });
});

describe('gradient registry conditional warning', () => {
  it('consults DEBUG only for an existing gradient and still replaces it', () => {
    const kernelName = 'RemediationGradientDebugCheck';
    const initial: GradConfig = {kernelName, gradFunc: () => ({})};
    const replacement: GradConfig = {kernelName, gradFunc: () => ({})};
    const debug = spyOn(env(), 'getBool').and.returnValue(false);
    registerGradient(initial);
    try {
      expect(debug).not.toHaveBeenCalled();
      registerGradient(replacement);
      expect(debug).toHaveBeenCalledTimes(1);
      expect(debug).toHaveBeenCalledWith('DEBUG');
      expect(getGradient(kernelName)).toBe(replacement);
    } finally {
      unregisterGradient(kernelName);
    }
  });
});


describe('shared canvas and JSON test fixtures', () => {
  it('provides fresh sequential RGBA data including empty images', () => {
    const canvas = new MockCanvas(2, 1);
    expect(canvas.width).toBe(2);
    expect(canvas.height).toBe(1);
    const context = canvas.getContext('2d');
    const first = context.getImageData(0, 0, 2, 1).data;
    expect(Array.from(first)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    first[0] = 0;
    expect(Array.from(context.getImageData(0, 0, 2, 1).data))
        .toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(context.getImageData(0, 0, 0, 1).data.length).toBe(0);
  });
  it('retains valid JSON objects and rejects non-object fixtures', () => {
    expect(parseTestJsonObject('{"zero":0,"flag":false,"value":null}'))
        .toEqual({zero: 0, flag: false, value: null});
    expect(() => parseTestJsonObject('[]')).toThrowError(/JSON object fixture/);
    expect(() => parseTestJsonObject('null')).toThrowError(/JSON object fixture/);
    expect(() => parseTestJsonObject('42')).toThrowError(/JSON object fixture/);
    expect(() => parseTestJsonObject('{')).toThrowError();
  });
});


describe('JSON fixture manifest matching', () => {
  it('requires the exact group count and expected fields without rejecting extra fields', () => {
    const expected = jasmine.objectContaining({
      format: 'layers-model', convertedBy: null,
      weightsManifest: [jasmine.objectContaining({weights: [{name: 'w'}]})]
    });
    expect(parseTestJsonObject('{"format":"layers-model","convertedBy":null,"weightsManifest":[{"weights":[{"name":"w"}],"paths":["w.bin"]}]}')).toEqual(expected);
    expect(parseTestJsonObject('{"format":"layers-model","weightsManifest":[{"weights":[{"name":"w"}]}]}')).not.toEqual(expected);
    expect(parseTestJsonObject('{"format":"layers-model","convertedBy":null,"weightsManifest":[{"weights":[{"name":"w"}]},{"weights":[]}]}')).not.toEqual(expected);
  });
});


describe('isolated IO router registration', () => {
  it('restores the outer registry after nested isolated registrations', () => {
    const restoreOuter = IORouterRegistry.isolateForTest();
    const first = {load: async () => ({})};
    const second = {load: async () => ({})};
    try {
      IORouterRegistry.registerLoadRouter(() => first);
      expect(IORouterRegistry.getLoadHandlers('fixture://model')).toEqual([first]);
      const restoreInner = IORouterRegistry.isolateForTest();
      try {
        expect(IORouterRegistry.getLoadHandlers('fixture://model')).toEqual([]);
        IORouterRegistry.registerLoadRouter(() => second);
        expect(requiredTestElement(IORouterRegistry.getLoadHandlers('fixture://model'), 0))
            .toBe(second);
      } finally {
        restoreInner();
      }
      expect(requiredTestElement(IORouterRegistry.getLoadHandlers('fixture://model'), 0))
          .toBe(first);
    } finally {
      restoreOuter();
    }
  });
});


describe('float32 fused activation scalar conversion', () => {
  it('retains rounding and signed zero through the ordinary typed-array conversion', () => {
    expect(toTypedArray([0.2], 'float32')).toEqual(new Float32Array([0.2]));
    expect(Object.is(requiredNumericEntry(toTypedArray([-0], 'float32'), 0), -0)).toBeTrue();
  });
});


describe('numeric upload conversion validation', () => {
  it('retains coercion of numeric strings and the original invalid-value message', () => {
    expect(() => checkConversionForErrors([0, -1, 3], 'float32')).not.toThrow();
    expect(() => checkConversionForErrors(['0', '3'], 'string')).not.toThrow();
    expect(() => checkConversionForErrors(['x'], 'string'))
        .toThrowError('A tensor of type string being uploaded contains x.');
    expect(() => checkConversionForErrors([Infinity], 'float32'))
        .toThrowError('A tensor of type float32 being uploaded contains Infinity.');
  });
});

/** Exercise the common required-read contract independently of tensor kernels. */
describe('required property lookup', () => {
  it('preserves falsy data and rejects null or missing entries with the caller error', () => {
    const entries: {zero: number, empty: string, flag: boolean, nan: number, absent: null} =
        {zero: 0, empty: '', flag: false, nan: NaN, absent: null};
    const missing = new RangeError('caller-specific failure');
    const fail = () => missing;
    expect(requiredProperty(entries, 'zero', fail)).toBe(0);
    expect(requiredProperty(entries, 'empty', fail)).toBe('');
    expect(requiredProperty(entries, 'flag', fail)).toBe(false);
    expect(requiredProperty(entries, 'nan', fail)).toBeNaN();
    expect(() => requiredProperty(entries, 'absent', fail))
        .toThrow(missing);
    expect(() => requiredProperty(new Array<number>(1), 0, fail))
        .toThrow(missing);
    expect(requiredProperty(new Int32Array([0]), 0, fail)).toBe(0);
  });

  it('reads accessors once and constructs errors only on failure', () => {
    let reads = 0;
    let failures = 0;
    const entries: {readonly value: number, absent: null} = {
      get value() { reads++; return 7; },
      absent: null
    };
    const fail = () => { failures++; return new Error('missing'); };
    expect(requiredProperty(entries, 'value', fail)).toBe(7);
    expect(reads).toBe(1);
    expect(failures).toBe(0);
    expect(() => requiredProperty(entries, 'absent', fail)).toThrowError('missing');
    expect(failures).toBe(1);
  });
});


describe('optimizer slot allocation', () => {
  it('retains slot identity and canonical names without recreating variables', () => {
    const slots: OptimizerVariable[] = [];
    const first = jasmine.createSpyObj<Variable>('first', ['assign']);
    const second = jasmine.createSpyObj<Variable>('second', ['assign']);
    let calls = 0;
    const create = () => { calls++; return first; };
    expect(getOrCreateOptimizerVariable(slots, 2, 'weight/m', create)).toBe(first);
    expect(getOrCreateOptimizerVariable(slots, 2, 'renamed/m', create)).toBe(first);
    expect(calls).toBe(1);
    expect(requiredTestElement(slots, 2).originalName).toBe('weight/m');
    expect(getOrCreateOptimizerVariable(slots, 0, 'other/m', () => second)).toBe(second);
    expect(slots.length).toBe(3);
    expect(1 in slots).toBeFalse();
  });
  it('does not publish a slot when allocation throws', () => {
    const slots: OptimizerVariable[] = [];
    expect(() => getOrCreateOptimizerVariable(slots, 0, 'weight/v', () => {
      throw new Error('allocation failed');
    })).toThrowError('allocation failed');
    expect(slots.length).toBe(0);
  });
});


describe('error description for untrusted rejection reasons', () => {
  it('preserves messages and optionally prefers a nonempty stack', () => {
    const error = new Error('failure');
    error.stack = 'stack trace';
    expect(describeError(error)).toBe('failure');
    expect(describeError(error, true)).toBe('stack trace');
    error.stack = '';
    expect(describeError(error, true)).toBe('failure');
    expect(describeError({message: ''})).toBe('');
  });

  it('reads only the requested error properties and handles throwing getters', () => {
    const accesses: string[] = [];
    const reason = {
      get stack() { accesses.push('stack'); return 'trace'; },
      get message() { accesses.push('message'); return 'details'; }
    };
    expect(describeError(reason)).toBe('details');
    expect(accesses).toEqual(['message']);
    accesses.length = 0;
    expect(describeError(reason, true)).toBe('trace');
    expect(accesses).toEqual(['stack']);
    const broken = {get message(): string { throw new Error('getter failed'); }};
    expect(describeError(broken)).toBe('Unknown error');
  });

  it('reports primitive and unprintable rejection reasons without throwing', () => {
    expect(describeError(null)).toBe('null');
    expect(describeError('failure')).toBe('failure');
    expect(describeError(0)).toBe('0');
    const reason = {};
    expect(Reflect.setPrototypeOf(reason, null)).toBeTrue();
    expect(describeError(reason)).toBe('Unknown error');
  });
});


describe('repeated polling failures', () => {
  it('rejects when a later timer attempt throws', async () => {
    let attempts = 0;
    const failure = new Error('later polling attempt');
    let rejected = false;
    try {
      await repeatedTry(() => {
        attempts++;
        if (attempts === 2) {
          throw failure;
        }
        return false;
      });
    } catch (error) {
      // CG305: The rejection assertion compares the original arbitrary thrown reason by identity.
      //@cg-expect-error
      expect(error === failure).toBeTrue();
      rejected = true;
    }
    expect(rejected).toBeTrue();
    expect(attempts).toBe(2);
  });

  it('still resolves after unsuccessful initial checks', async () => {
    let attempts = 0;
    await repeatedTry(() => ++attempts === 3);
    expect(attempts).toBe(3);
  });
});


describe('Node test runner module contract', () => {
  it('accepts the required runner methods and rejects incomplete exports', () => {
    class Runner {
      loadConfig(config: {spec_files: string[]}) {}
      seed(value: string) {}
      execute() {}
    }
    class IncompleteRunner {
      execute() {}
    }
    expect(isRunnerConstructor(Runner)).toBeTrue();
    expect(isRunnerConstructor(IncompleteRunner)).toBeFalse();
    expect(isRunnerConstructor({})).toBeFalse();
    expect(isRunnerConstructor(null)).toBeFalse();
  });
});
