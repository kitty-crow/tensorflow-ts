/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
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

import * as tf from './index';
import {flatten, toTypedArray} from './util';
import {isWebGLData, isWebGPUData} from './types';
import {ALL_ENVS, describeWithFlags} from './jasmine_util';
import {expectArraysClose, expectArraysEqual, requiredTestElement, requiredTestValue, requiredTestProperty} from './test_util';

describeWithFlags('requiredTestElement', ALL_ENVS, () => {
  it('returns present values without replacing zero, false or null', () => {
    expect(requiredTestElement([0, 1], 0)).toBe(0);
    expect(requiredTestElement([false, true], 0)).toBe(false);
    expect(requiredTestElement([null], 0)).toBeNull();
    expect(requiredTestElement(new Float32Array([3, 4]), 1)).toBe(4);
  });

  it('rejects missing elements and sparse array holes', () => {
    expect(() => requiredTestElement([1], 1)).toThrowError(/index 1/);
    expect(() => requiredTestElement([1], -1)).toThrowError(/index -1/);
    expect(() => requiredTestElement(new Array<number>(2), 0))
        .toThrowError(/index 0/);
  });
});

describeWithFlags('requiredTestValue', ALL_ENVS, () => {
  it('preserves present values, including falsy values and null', () => {
    const value = {name: 'weight'};
    expect(requiredTestValue(value, 'weight')).toBe(value);
    expect(requiredTestValue(0, 'bytes')).toBe(0);
    expect(requiredTestValue(false, 'flag')).toBe(false);
    expect(requiredTestValue(null, 'metadata')).toBeNull();
  });

  it('preserves null and falsy named fixture properties', () => {
    const fixture: {nullValue: null, flag: boolean, count: number} =
        {nullValue: null, flag: false, count: 0};
    expect(requiredTestProperty(fixture, 'nullValue')).toBeNull();
    expect(requiredTestProperty(fixture, 'flag')).toBe(false);
    expect(requiredTestProperty(fixture, 'count')).toBe(0);
  });

  it('identifies an absent fixture field', () => {
    // CG305: The fixture deliberately lacks an optional weightData field to exercise the checked accessor.
    //@cg-expect-error
    const fixture: {weightData?: ArrayBuffer} = {};
    expect(() => requiredTestProperty(fixture, 'weightData'))
        .toThrowError(/weightData/);
  });
});

describeWithFlags('expectArraysEqual', ALL_ENVS, () => {
  it('same arrays', () => {
    expectArraysEqual([1, 2, 3], [1, 2, 3]);
  });

  it('throws on different arrays', () => {
    expect(() => expectArraysEqual([1, 2, 3], [3, 2, 1]))
        .toThrowError(/Arrays differ/);
  });

  it('same nested arrays', () => {
    expectArraysEqual([[1, 2], [3, 4]], [[1, 2], [3, 4]]);
  });

  it('throws on different nested arrays', () => {
    expect(() => expectArraysEqual([[1, 2], [3, 4]], [[1, 2], [4, 3]]))
        .toThrowError(/Arrays differ/);
  });

  it('throws on different nested shapes', () => {
    expect(() => expectArraysEqual([[1, 2], [3, 4]], [1, 2, 3, 4]))
        .toThrowError(
            /Arrays have different shapes. Actual: \[2,2\]. Expected: \[4\]/);
  });

  it('float32 with regular array', () => {
    expectArraysEqual(new Float32Array([1, 2, 3]), [1, 2, 3]);
  });

  it('throws on different values of float32 with regular array', () => {
    expect(() => expectArraysEqual(new Float32Array([1, 2, 3]), [1, 2, 4]))
        .toThrowError(/Arrays differ/);
  });

  it('int32 with regular array', () => {
    expectArraysEqual(new Int32Array([1, 2, 3]), [1, 2, 3]);
  });

  it('throws on different values of int32 with regular array', () => {
    expect(() => expectArraysEqual(new Int32Array([1, 2, 3]), [1, 2, 4]))
        .toThrowError(/Arrays differ/);
  });

  it('throws on float32 with int32', () => {
    expect(
        () => expectArraysEqual(
            new Float32Array([1, 2, 3]), new Int32Array([1, 2, 3])))
        .toThrowError(/Arrays are of different type/);
  });

  it('throws on int32 with uint8', () => {
    expect(
        () => expectArraysEqual(
            new Int32Array([1, 2, 3]), new Uint8Array([1, 2, 3])))
        .toThrowError(/Arrays are of different type/);
  });
});

describeWithFlags('expectArraysClose', ALL_ENVS, () => {
  it('same arrays', () => {
    expectArraysClose([1, 2, 3], [1, 2, 3]);
  });

  it('throws on different arrays', () => {
    expect(() => expectArraysClose([1, 2, 3], [3, 2, 1]))
        .toThrowError(/Arrays differ/);
  });

  it('same nested arrays', () => {
    expectArraysClose([[1, 2], [3, 4]], [[1, 2], [3, 4]]);
  });

  it('throws on different nested arrays', () => {
    expect(() => expectArraysClose([[1, 2], [3, 4]], [[1, 2], [4, 3]]))
        .toThrowError(/Arrays differ/);
  });

  it('throws on different nested shapes', () => {
    expect(() => expectArraysClose([[1, 2], [3, 4]], [1, 2, 3, 4]))
        .toThrowError(
            /Arrays have different shapes. Actual: \[2,2\]. Expected: \[4\]/);
  });

  it('float32 with regular array', () => {
    expectArraysClose(new Float32Array([1, 2, 3]), [1, 2, 3]);
  });

  it('throws on different values of float32 with regular array', () => {
    expect(() => expectArraysClose(new Float32Array([1, 2, 3]), [1, 2, 4]))
        .toThrowError(/Arrays differ/);
  });

  it('int32 with regular array', () => {
    expectArraysClose(new Int32Array([1, 2, 3]), [1, 2, 3]);
  });

  it('throws on different values of int32 with regular array', () => {
    expect(() => expectArraysClose(new Int32Array([1, 2, 3]), [1, 2, 4]))
        .toThrowError(/Arrays differ/);
  });

  it('throws on float32 with int32', () => {
    expect(
        () => expectArraysClose(
            new Float32Array([1, 2, 3]), new Int32Array([1, 2, 3])))
        .toThrowError(/Arrays are of different type/);
  });

  it('throws on int32 with uint8', () => {
    expect(
        () => expectArraysClose(
            new Int32Array([1, 2, 3]), new Uint8Array([1, 2, 3])))
        .toThrowError(/Arrays are of different type/);
  });

  it('similar arrays with good epsilon', () => {
    const epsilon = 0.1;
    expectArraysClose(new Float32Array([1, 2, 3.08]), [1, 2, 3], epsilon);
  });

  it('similar arrays with bad epsilon', () => {
    const epsilon = 0.01;
    expect(
        () => expectArraysClose(
            new Float32Array([1, 2, 3.08]), [1, 2, 3], epsilon))
        .toThrowError(/Arrays differ/);
  });
});

describeWithFlags('indexed tensor conversion contracts', ALL_ENVS, () => {
  it('retains sparse slots and ignores an overridden array iterator', () => {
    const sparse = new Array<number>(3);
    sparse[1] = 0;
    sparse[2] = null;
    const expected = Array.from(sparse);
    Object.defineProperty(sparse, Symbol.iterator, {
      value: () => { throw new Error('Unexpected iteration'); }
    });
    const flattened = flatten(sparse);
    expect(flattened).toEqual(expected);
    expect(Object.keys(flattened)).toEqual(['0', '1', '2']);
    const indexed = {2: 7};
    const expectedIndexed = Array.from(new Array<number>(3));
    expectedIndexed[2] = 7;
    expect(flatten(indexed)).toEqual(expectedIndexed);
    expect(Array.from(toTypedArray(sparse, 'bool'))).toEqual([1, 0, 0]);
  });

  it('rejects arbitrary values that lack GPU resource properties', () => {
    for (const value of [null, false, 0, 'texture', {}, [], {width: 3}]) {
      expect(isWebGLData(value)).toBeFalse();
      expect(isWebGPUData(value)).toBeFalse();
    }
  });
});

describeWithFlags('public tensor construction defaults', ALL_ENVS, () => {
  it('infers shape and dtype through rank-specific constructors', async () => {
    const before = tf.memory().numTensors;
    const values = [
      tf.tensor([true, false]),
      tf.tensor1d(new Int32Array([0, 2])),
      tf.tensor2d([[true, false]]),
      tf.tensor3d([[[1, 2]]]),
      tf.tensor4d([[[[1, 2]]]]),
      tf.tensor5d([[[[[1, 2]]]]]),
      tf.tensor6d([[[[[[1, 2]]]]]])
    ];
    try {
      expect(values.map(value => value.shape)).toEqual([
        [2], [2], [1, 2], [1, 1, 2], [1, 1, 1, 2],
        [1, 1, 1, 1, 2], [1, 1, 1, 1, 1, 2]
      ]);
      expect(values.map(value => value.dtype)).toEqual([
        'bool', 'int32', 'bool', 'float32', 'float32', 'float32', 'float32'
      ]);
      for (const value of values) {
        expect((await value.data()).length).toBe(2);
      }
    } finally {
      tf.dispose(values);
    }
    expect(tf.memory().numTensors).toBe(before);
  });

  it('preserves null and omitted dtype inference, scalar encoding and buffer defaults', async () => {
    const before = tf.memory().numTensors;
    const a = tf.tensor2d([1, 2], [1, 2], null);
    const b = tf.scalar(true);
    const c = tf.scalar(new Uint8Array([97]), 'string');
    const d = tf.fill([2], 'x');
    const e = tf.buffer([2], 'int32', null).toTensor();
    try {
      expect(a.dtype).toBe('float32');
      expect(a.shape).toEqual([1, 2]);
      expect(b.dtype).toBe('bool');
      expect(await c.data<'string'>()).toEqual(['a']);
      expect(await d.data<'string'>()).toEqual(['x', 'x']);
      expect(await e.data()).toEqual(new Int32Array([0, 0]));
    } finally {
      tf.dispose([a, b, c, d, e]);
    }
    expect(tf.memory().numTensors).toBe(before);
  });

  it('preserves rank and shape validation before allocation', () => {
    const before = tf.memory().numTensors;
    expect(() => tf.tensor2d([1, 2])).toThrowError(/requires shape to be provided/);
    expect(() => tf.tensor3d([1, 2], null)).toThrowError(/requires shape to be provided/);
    expect(() => tf.tensor([1, 2], [3])).toThrowError(/should have 3 values but has 2/);
    expect(() => tf.tensor([[1, 2], [3, 4]], [1, 4])).toThrowError(/Inferred shape/);
    expect(() => tf.scalar(new Uint8Array([97]))).toThrowError(/value must be a primitive/);
    expect(tf.memory().numTensors).toBe(before);
  });
});
