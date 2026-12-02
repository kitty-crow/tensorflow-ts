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

// tslint:disable-next-line:max-line-length
import {canTensorify, deepMap, deepMapAndAwaitAll, DeepMapAsyncResult, DeepMapResult, deepZip, isIterable} from './deep_map';

const integerNames = [
  'zero', 'one', 'two', 'three', ['an array representing', 'four'],
  {five: 'I am a dict'}
];

type FixtureLeaf = string|string[]|{five: string};

function fixtureIntegerName(index: number): FixtureLeaf {
  const name = integerNames[index];
  if (name == null) {
    throw new Error(`Unknown fixture integer ${index}.`);
  }
  return name;
}

function transform(x: unknown): DeepMapResult<FixtureLeaf> {
  if (x === null) {
    return null;
  }
  if (typeof (x) === 'number') {
    return {value: fixtureIntegerName(x), recurse: false};
  }

  if (isIterable(x)) {
    return {value: null, recurse: true};
  }
  if (typeof x !== 'string') {
    throw new Error('Unexpected non-string leaf in transform fixture.');
  }
  return {value: x, recurse: false};
}

function asyncTransform(x: unknown): DeepMapAsyncResult<FixtureLeaf> {
  const result = transform(x);
  return {
    value: result.value === null ? null : Promise.resolve(result.value),
    recurse: result.recurse
  };
}

// Keep Jasmine's equality check generic rather than instantiating a recursive
// Expected<T> type at every nested tree assertion.
function expectMappedValue<T>(actual: T, expected: T): void {
  expect(actual).toEqual(expected);
}

type CycleFixture = string|number|null|CycleFixture[]|
    {a: string, b: CycleFixture[]}|{ba: number, bb: string};

describe('deepMap', () => {
  it('maps single mappable objects', () => {
    expectMappedValue(deepMap(null, transform), null);
    expectMappedValue(deepMap(1, transform), 'one');
    expectMappedValue(deepMap(3, transform), 'three');
    expectMappedValue(deepMap('hello', transform), 'hello');
  });
  it('maps arrays of mappable objects', () => {
    expectMappedValue(deepMap([null, 1], transform), [null, 'one']);
    expectMappedValue(deepMap([1, 2, 3], transform), ['one', 'two', 'three']);
    expectMappedValue(deepMap([1, 'hello', 3, null], transform), [
      'one', 'hello', 'three', null
    ]);
  });
  it('maps objects containing mappable fields', () => {
    expectMappedValue(deepMap({a: null, b: 1}, transform), {a: null, b: 'one'});
    expectMappedValue(deepMap({a: 1, b: 2, c: 3}, transform), {a: 'one', b: 'two', c: 'three'});
    expectMappedValue(deepMap({a: 1, b: 'hello', c: 3, d: null}, transform), {a: 'one', b: 'hello', c: 'three', d: null});
  });
  it('maps nested structures containing mappable fields', () => {
    const input = {a: 'hello', b: [2, 3, null, {ba: 0, bb: 'world'}]};
    const expected = {
      a: 'hello',
      b: ['two', 'three', null, {ba: 'zero', bb: 'world'}]
    };
    expectMappedValue(deepMap(input, transform), expected);
  });
  it('maps elements that produce arrays or objects', () => {
    const input = {a: 'hello', b: [2, 4, null, {ba: 5, bb: 'world'}]};
    const expected = {
      a: 'hello',
      b: [
        'two', ['an array representing', 'four'], null,
        {ba: {five: 'I am a dict'}, bb: 'world'}
      ]
    };
    expectMappedValue(deepMap(input, transform), expected);
  });
  it('handles repetitions', () => {
    const input = {a1: 4, a2: 4, b1: 5, b2: 5};
    const result = deepMap(input, transform);
    expectMappedValue(result, {
      a1: ['an array representing', 'four'],
      a2: ['an array representing', 'four'],
      b1: {five: 'I am a dict'},
      b2: {five: 'I am a dict'}
    });
    if (result == null || typeof result !== 'object' ||
        !('b1' in result) || !('b2' in result)) {
      throw new Error('Expected a mapped object with both repeated keys.');
    }
    expect(result.b2 === result.b1).toBe(true);
  });
  it('detects and rejects cycles', () => {
    const b: CycleFixture[] = [2, 3, null, {ba: 0, bb: 'world'}];
    const c = {a: 'hello', b};
    b[4] = c;
    const input = [b, c];
    expect(() => deepMap(input, transform)).toThrowError();
  });
  it('retains inherited methods while mapping instance data', () => {
    class Test {
      value: string|number = 1;
      first(): string|number {
        return this.value;
      }
    }
    class ChildTest extends Test {
      second(): boolean {
        return false;
      }
    }
    const b = new ChildTest();
    const transformed = deepMap(b, transform);
    if (!(transformed instanceof ChildTest)) {
      throw new Error('Expected the mapped object to retain its prototype.');
    }
    expect(transformed.first()).toBe('one');
    expect(transformed.second()).toBe(false);
    expect(b.first()).toBe(1);
    expect(transformed === b).toBe(false);
  });
});

describe('asyncDeepMap', () => {
  it('Maps single mappable objects', async () => {
    expectMappedValue(await deepMapAndAwaitAll(null, asyncTransform), null);
    expectMappedValue(await deepMapAndAwaitAll(1, asyncTransform), 'one');
    expectMappedValue(await deepMapAndAwaitAll(3, asyncTransform), 'three');
    expectMappedValue(await deepMapAndAwaitAll('hello', asyncTransform), 'hello');
  });
  it('Maps arrays of mappable objects', async () => {
    expectMappedValue(await deepMapAndAwaitAll([null, 1], asyncTransform), [
      null, 'one'
    ]);
    expectMappedValue(await deepMapAndAwaitAll([1, 2, 3], asyncTransform), [
      'one', 'two', 'three'
    ]);
    expectMappedValue(await deepMapAndAwaitAll([1, 'hello', 3, null], asyncTransform), ['one', 'hello', 'three', null]);
  });
  it('Maps objects containing mappable fields', async () => {
    expectMappedValue(await deepMapAndAwaitAll({a: null, b: 1}, asyncTransform), {a: null, b: 'one'});
    expectMappedValue(await deepMapAndAwaitAll({a: 1, b: 2, c: 3}, asyncTransform), {a: 'one', b: 'two', c: 'three'});
    expectMappedValue(await deepMapAndAwaitAll(
               {a: 1, b: 'hello', c: 3, d: null}, asyncTransform), {a: 'one', b: 'hello', c: 'three', d: null});
  });
  it('Maps nested structures containing mappable fields', async () => {
    const input = {a: 'hello', b: [2, 3, null, {ba: 0, bb: 'world'}]};
    const expected = {
      a: 'hello',
      b: ['two', 'three', null, {ba: 'zero', bb: 'world'}]
    };
    expectMappedValue(await deepMapAndAwaitAll(input, asyncTransform), expected);
  });
  it('maps elements that produce arrays or objects', async () => {
    const input = {a: 'hello', b: [2, 4, null, {ba: 5, bb: 'world'}]};
    const expected = {
      a: 'hello',
      b: [
        'two', ['an array representing', 'four'], null,
        {ba: {five: 'I am a dict'}, bb: 'world'}
      ]
    };
    expectMappedValue(await deepMapAndAwaitAll(input, asyncTransform), expected);
  });
  it('handles repetitions', async () => {
    const input = {a1: 4, a2: 4, b1: 5, b2: 5};
    const result = await deepMapAndAwaitAll(input, asyncTransform);
    expectMappedValue(result, {
      a1: ['an array representing', 'four'],
      a2: ['an array representing', 'four'],
      b1: {five: 'I am a dict'},
      b2: {five: 'I am a dict'}
    });
    if (result == null || typeof result !== 'object' ||
        !('b1' in result) || !('b2' in result)) {
      throw new Error('Expected a mapped object with both repeated keys.');
    }
    expect(result.b2 === result.b1).toBe(true);
  });
  it('detects and rejects cycles', async () => {
    const b: CycleFixture[] = [2, 3, null, {ba: 0, bb: 'world'}];
    const c = {a: 'hello', b};
    b[4] = c;
    const input = [b, c];
    expect(await tf.test_util.rejectedErrorMessage(deepMapAndAwaitAll(input, asyncTransform)))
        .toBe('Circular references are not supported.');
  });
});

describe('deepZip', () => {
  it('zips arrays of primitives', () => {
    expectMappedValue(deepZip([1, 2, 3]), [1, 2, 3]);
    expectMappedValue(deepZip([null, 1]), [null, 1]);
    expectMappedValue(deepZip([1, 'hello', 3, null]), [1, 'hello', 3, null]);
  });
  it('zips objects containing simple fields', () => {
    expectMappedValue(deepZip([
      {a: 1, b: 2}, {a: 3, b: 4}
    ]), {a: [1, 3], b: [2, 4]});
    expectMappedValue(deepZip([
      {a: 1, b: 'hello', c: 4, d: null}, {a: 2, b: 'world', c: 5, d: 7},
      {a: 3, b: '!', c: 6, d: null}
    ]), {
      a: [1, 2, 3],
      b: ['hello', 'world', '!'],
      c: [4, 5, 6],
      d: [null, 7, null]
    });
  });
  it('zips arrays containing simple fields', () => {
    expectMappedValue(deepZip([[1, 2], [3, 4]]), [[1, 3], [2, 4]]);
  });
  it('zips nested structures', () => {
    const input = [
      {a: 'plums', b: [1, 2, null, {ba: 3, bb: 'sweet'}]},
      {a: 'icebox', b: [3, 4, 5, {ba: 6, bb: 'cold'}]}
    ];
    const expected = {
      a: ['plums', 'icebox'],
      b: [[1, 3], [2, 4], [null, 5], {ba: [3, 6], bb: ['sweet', 'cold']}]
    };
    expectMappedValue(deepZip(input), expected);
  });
  it('detects and rejects cycles', () => {
    const b: CycleFixture[] = [2, 3, null, {ba: 0, bb: 'world'}];
    const c = {a: 'hello', b};
    b[4] = c;
    const input = [b, c];
    expect(() => deepZip(input)).toThrowError();
  });

  describe('canTensorify', () => {
    it('returns true for primitives', () => {
      expect(canTensorify('a')).toBeTruthy();
      expect(canTensorify(1)).toBeTruthy();
      expect(canTensorify(true)).toBeTruthy();
    });

    it('returns true for arrays', () => {
      expect(canTensorify(['a', 'b', 'c'])).toBeTruthy();
      expect(canTensorify([1, 2, 3])).toBeTruthy();
      expect(canTensorify([true, false, true])).toBeTruthy();
    });

    it('returns true for TypedArrays', () => {
      expect(canTensorify(new Float32Array([1, 2, 3]))).toBeTruthy();
      expect(canTensorify(new Int32Array([1, 2, 3]))).toBeTruthy();
    });

    it('returns true for Tensors', () => {
      expect(canTensorify(tf.tensor([1, 2, 3]))).toBeTruthy();
    });

    it('returns false for non-Tensor objects', () => {
      expect(canTensorify({a: 1, b: 2, c: 3})).toBeFalsy();
    });
  });
});

describe('typed deep mapping contracts', () => {
  it('memoises a mapped leaf even when its value is undefined', () => {
    let calls = 0;
    const leaf = {};
    const output = deepMap([leaf, leaf], value => {
      if (value === leaf) {
        calls++;
        return {value: undefined, recurse: false};
      }
      return {value: null, recurse: true};
    });
    expectMappedValue(output, [undefined, undefined]);
    expect(calls).toBe(1);
  });
  it('preserves a custom zip function and the empty-input result', () => {
    expectMappedValue(deepZip([], rows => ({value: rows.length, recurse: false})), 0);
    expectMappedValue(deepZip([]), []);
  });
});
