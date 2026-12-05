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

import {test_util} from '@tensorflow/tfjs-core';

import {array, DatasetContainer, zip} from '../dataset';
import {resolveMicrophoneSampleRate} from '../iterators/microphone_iterator';
import {computeDatasetStatistics} from '../statistics';
import {deepMap, mapAsyncTree, DeepMapAsyncResult, DeepMapResult, deepZip, isIterable} from './deep_map';

describe('recursive mapping contracts without a tensor backend', () => {
  it('preserves object identity for repeated mapped leaves', () => {
    const leaf = {key: 1};
    const replacement = {mapped: true};
    let calls = 0;
    // CG305: The callback accepts arbitrary nodes and identifies the repeated fixture leaf by identity.
    //@cg-expect-error
    const result = deepMap([leaf, leaf], (value): DeepMapResult<typeof replacement> => {
      if (value === leaf) {
        calls++;
        return {value: replacement, recurse: false};
      }
      return {value: null, recurse: true};
    });
    if (!Array.isArray(result)) {
      throw new Error('Expected a mapped array.');
    }
    expect(result.length).toBe(2);
    const first = test_util.requiredTestElement(result, 0);
    const second = test_util.requiredTestElement(result, 1);
    expect(first === replacement).toBe(true);
    expect(first === second).toBe(true);
    expect(calls).toBe(1);
  });

  it('resolves shared promised leaves before rebuilding the structure', async () => {
    const leaf = {key: 1};
    const replacement = {mapped: true};
    let calls = 0;
    // CG305: The asynchronous callback accepts arbitrary nodes and identifies the shared leaf by identity.
    //@cg-expect-error
    const result = await mapAsyncTree([leaf, leaf], (value): DeepMapAsyncResult<typeof replacement> => {
      if (value === leaf) {
        calls++;
        return {value: Promise.resolve(replacement), recurse: false};
      }
      return {value: null, recurse: true};
    });
    if (!Array.isArray(result)) {
      throw new Error('Expected a mapped array.');
    }
    expect(result.length).toBe(2);
    const first = test_util.requiredTestElement(result, 0);
    const second = test_util.requiredTestElement(result, 1);
    expect(first === replacement).toBe(true);
    expect(first === second).toBe(true);
    expect(calls).toBe(1);
  });

  it('rebuilds repeated primitive leaves after out-of-order resolution', async () => {
    const completion: string[] = [];
    const first = Promise.resolve().then(() => Promise.resolve('first')).then(value => {
      completion.push(value);
      return value;
    });
    const second = Promise.resolve('second').then(value => {
      completion.push(value);
      return value;
    });
    // CG305: The callback must classify arbitrary tree nodes before choosing the promised replacement.
    //@cg-expect-error
    const result = await mapAsyncTree<string>([1, 2, 1], value => {
      if (Array.isArray(value)) {
        return {value: null, recurse: true};
      }
      return {value: value === 1 ? first : second, recurse: false};
    });
    expect(completion).toEqual(['second', 'first']);
    expect(result).toEqual(['first', 'second', 'first']);
  });

  it('observes a later rejection before an earlier mapping settles', async () => {
    const first = new Promise<number>(() => {});
    const failure = new Error('second mapping failed');
    let visited = 0;
    // CG305: The mapper classifies arbitrary tree nodes while exercising concurrent rejection.
    //@cg-expect-error
    const result = mapAsyncTree<number>([1, 2], value => {
      if (Array.isArray(value)) {
        return {value: null, recurse: true};
      }
      visited++;
      return {value: value === 1 ? first : Promise.reject(failure), recurse: false};
    });
    // CG305: Jasmine's rejection matcher accepts an arbitrary rejection reason; the fixture asserts the exact Error identity.
    //@cg-expect-error
    await expectAsync(result).toBeRejectedWith(failure);
    expect(visited).toBe(2);
  });

  it('preserves sparse arrays and enumerable inherited keys when mapping', () => {
    const sparse: number[] = [];
    sparse[2] = 3;
    sparse.length = 5;
    // CG305: Sparse-array mapping classifies arbitrary leaves by runtime numeric type.
    //@cg-expect-error
    const result = deepMap(sparse, value =>
        typeof value === 'number' ? {value: value * 2, recurse: false} :
            {value: null, recurse: true});
    if (!Array.isArray(result)) {
      throw new Error('Expected sparse mapped array.');
    }
    expect(result.length).toBe(3);
    expect(0 in result).toBe(false);
    expect(1 in result).toBe(false);
    expect(test_util.requiredTestElement(result, 2)).toBe(6);

    class RecordWithPrototype {
      own = 1;
    }
    Object.defineProperty(RecordWithPrototype.prototype, 'inherited',
        {value: 2, enumerable: true, writable: true});
    const input = new RecordWithPrototype();
    // CG305: The inherited-property mapping callback classifies arbitrary instance values by runtime numeric type.
    //@cg-expect-error
    const mapped = deepMap(input, value =>
        typeof value === 'number' ? {value: value * 2, recurse: false} :
            {value: null, recurse: true});
    expect(mapped instanceof RecordWithPrototype).toBe(true);
    expect(Object.keys(mapped)).toEqual(['own', 'inherited']);
  });

  it('zips properties of primitive peers and rejects null peers', () => {
    // CG305: Default zip reads a primitive peer's property and returns arbitrary leaf arrays; JSON equality checks the exact result.
    //@cg-expect-error
    const zipped = deepZip([{0: 7}, 'a']);
    expect(JSON.stringify(zipped)).toBe('{"0":[7,"a"]}');
    // CG305: The null peer must be rejected by the default zip traversal.
    //@cg-expect-error
    expect(() => deepZip([{0: 7}, null])).toThrowError(TypeError);
  });

  it('keeps array leaves, empty inputs and cycle rejection', () => {
    // CG305: The custom zip callback accepts arbitrary peer leaves and tests their count.
    //@cg-expect-error
    const result = deepZip([1, 2, 3], values => ({
      value: values.length, recurse: false
    }));
    expect(result === 3).toBe(true);
    // CG305: The empty default zip result is checked without assuming a leaf type.
    //@cg-expect-error
    const empty = deepZip([]);
    expect(Array.isArray(empty) && empty.length === 0).toBe(true);
    const cyclic: {child: object} = {child: {}};
    cyclic.child = cyclic;
    // CG305: The callback classifies arbitrary cyclic input with isIterable, allowing cycle rejection to be tested.
    //@cg-expect-error
    expect(() => deepMap(cyclic, value => ({
      value: null, recurse: isIterable(value)
    }))).toThrowError('Circular references are not supported.');
  });
});


describe('dataset size and scalar statistics contracts', () => {
  it('keeps shortest top-level array and object sizes and empty sizes', () => {
    const long = array([1, 2, 3]);
    const short = array([4, 5]);
    expect(zip([long, short]).size).toBe(2);
    expect(zip({long, short}).size).toBe(2);
    expect(zip([long, array<number>([])]).size).toBe(0);
    expect(zip([]).size).toBeNull();
    expect(zip({}).size).toBeNull();
  });

  it('computes nested zip sizes and keeps unknown cardinality conservative', () => {
    const long = array([1, 2, 3]);
    const short = array([4, 5]);
    const unknown = long.filter(value => value > 1);
    expect(zip({a: {long}, b: [short]}).size).toBe(2);
    expect(zip([long.repeat(), {short}]).size).toBe(2);
    expect(zip([unknown, short]).size).toBeNull();
    expect(zip([short, unknown]).size).toBeNull();
    expect(zip({unknown, empty: array<number>([])}).size).toBe(0);
    expect(zip({nested: []}).size).toBeNull();
    const cycle: DatasetContainer = [long];
    cycle.push(cycle);
    expect(zip(cycle).size).toBe(3);
  });

  it('accumulates finite scalars, ignores strings and skips nonfinite values', async () => {
    const stats = await computeDatasetStatistics(array([
      {value: 2, label: 'first'}, {value: NaN, label: 'invalid'},
      {value: 4, label: 'last'}, {value: Infinity, label: 'invalid'}
    ]));
    expect(stats).toEqual({
      value: {min: 2, max: 4, mean: 3, variance: 1, stddev: 1, length: 2}
    });
  });
});

describe('microphone sampling rate contract without a device', () => {
  it('defaults an omitted rate to the available device rate', () => {
    // CG305: An explicit undefined sample rate tests the documented omitted-rate default.
    //@cg-expect-error
    expect(resolveMicrophoneSampleRate(undefined, 44100)).toBe(44100);
    expect(resolveMicrophoneSampleRate(0, 48000)).toBe(48000);
  });

  it('retains a matching rate and reports a mismatch', () => {
    expect(resolveMicrophoneSampleRate(48000, 48000)).toBe(48000);
    expect(() => resolveMicrophoneSampleRate(48000, 44100)).toThrowError(
        'Mismatch in sampling rate: Expected: 48000; Actual: 44100');
  });
});

describe('shared recursive mapping validation', () => {
  it('rejects primitive recursion with the same error in both traversals', () => {
    expect(() => deepMap(7, () => ({value: null, recurse: true})))
        .toThrowError("Can't recurse into non-iterable type: 7");
    expect(() => deepZip([7], () => ({value: null, recurse: true})))
        .toThrowError("Can't recurse into non-iterable type: 7");
  });

  it('rejects conflicting replacement and recursion decisions for both traversals', () => {
    expect(() => deepMap([1], () => ({value: 7, recurse: true})))
        .toThrowError('A deep map function may not return both a value and recurse=true.');
    expect(() => deepZip([[1]], () => ({value: 7, recurse: true})))
        .toThrowError('A deep zip function may not return both a value and recurse=true.');
  });
});
