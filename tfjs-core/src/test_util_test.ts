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
import {ENGINE} from './engine';
import {flatten, toTypedArray} from './util';
import {isWebGLData, isWebGPUData} from './types';
import {ALL_ENVS, describeWithFlags, isRunnerConstructor} from './jasmine_util';
import {expectArraysClose, expectArraysEqual, requiredTestElement, requiredTestValue, requiredTestProperty, requiredTestManifestString, inspectTestOwnProperty} from './test_util';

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

describe('inspectTestOwnProperty', () => {
  it('distinguishes missing, inherited, undefined, null and falsy own values', () => {
    const record: {zero: number, no: boolean, empty: string, nothing: null} =
        {zero: 0, no: false, empty: '', nothing: null};
    Object.defineProperty(record, 'unset', {});
    expect(inspectTestOwnProperty(record, 'missing')).toEqual({kind: 'missing'});
    expect(inspectTestOwnProperty(record, 'toString')).toEqual({kind: 'missing'});
    expect(inspectTestOwnProperty(record, 'unset')).toEqual({kind: 'undefined'});
    expect(inspectTestOwnProperty(record, 'nothing')).toEqual({kind: 'null'});
    expect(inspectTestOwnProperty(record, 'zero')).toEqual({kind: 'value', value: 0});
    expect(inspectTestOwnProperty(record, 'no')).toEqual({kind: 'value', value: false});
    expect(inspectTestOwnProperty(record, 'empty')).toEqual({kind: 'value', value: ''});
  });
  it('reads a present own accessor exactly once', () => {
    let reads = 0;
    const record = {get value() {++reads; return 1;}};
    expect(inspectTestOwnProperty(record, 'value')).toEqual({kind: 'value', value: 1});
    expect(reads).toBe(1);
  });
});

describe('requiredTestManifestString', () => {
  it('reads nested own string fields and preserves empty strings', () => {
    const manifest = {version: '', dependencies: {'@tensorflow/tfjs-core': '1.2.3'}};
    expect(requiredTestManifestString(manifest, 'version')).toBe('');
    expect(requiredTestManifestString(manifest, 'dependencies', '@tensorflow/tfjs-core'))
        .toBe('1.2.3');
  });

  it('rejects absent, inherited and incorrectly typed manifest fields', () => {
    expect(() => requiredTestManifestString({}, 'version')).toThrowError(/Missing manifest field/);
    expect(() => requiredTestManifestString({}, 'toString')).toThrowError(/Missing manifest field/);
    expect(() => requiredTestManifestString({version: 1}, 'version')).toThrowError(/Expected a string/);
    expect(() => requiredTestManifestString({dependencies: null}, 'dependencies', 'core'))
        .toThrowError(/Expected an object/);
    expect(() => requiredTestManifestString({dependencies: ['core']}, 'dependencies', '0'))
        .toThrowError(/Expected an object/);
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


describeWithFlags('Core tensor creation and axis defaults', ALL_ENVS, () => {
  it('preserves typed-array views, sparse values and indexed nested input', () => {
    const view = new Float32Array([99, 2, 3, 88]).subarray(1, 3);
    expect(toTypedArray(view, 'float32')).toBe(view);
    const nested = [[1, 2], [3, 4]];
    Object.defineProperty(nested, Symbol.iterator, {
      value: () => { throw new Error('Unexpected input iteration'); }
    });
    const sparse = new Array<number>(3);
    sparse[1] = 0;
    sparse[2] = 2;
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      const a = tf.tensor(view);
      const b = tf.tensor2d(nested);
      const c = tf.tensor(sparse, [3]);
      const encoded = tf.scalar(new Uint8Array([98, 97, 99]).subarray(1, 2), 'string');
      expect(a.dtype).toBe('float32');
      expect(a.shape).toEqual([2]);
      expect(Array.from(a.dataSync())).toEqual([2, 3]);
      expect(b.shape).toEqual([2, 2]);
      expect(Array.from(b.dataSync())).toEqual([1, 2, 3, 4]);
      expect(c.shape).toEqual([3]);
      expect(Number.isNaN(requiredTestElement(c.dataSync(), 0))).toBeTrue();
      expect(Array.from(c.dataSync()).slice(1)).toEqual([0, 2]);
      expect(encoded.dataSync<'string'>()).toEqual(['a']);
    });
    expect(tf.memory().numTensors).toBe(before);
  });

  it('retains omitted and null axes, scalar and empty shapes, and validation order', () => {
    const before = tf.memory().numTensors;
    let generated = 0;
    const next = () => ++generated;
    tf.tidy(() => {
      const x = tf.tensor3d([1, 2], [1, 2, 1]);
      expect(tf.squeeze(x).shape).toEqual([2]);
      expect(tf.squeeze(x, null).shape).toEqual([2]);
      expect(tf.squeeze(x, []).shape).toEqual([2]);
      const matrix = tf.tensor2d([[1, 2, 3], [4, 5, 6]]);
      expect(Array.from(tf.transpose(matrix).dataSync())).toEqual([1, 4, 2, 5, 3, 6]);
      expect(tf.transpose(matrix, null).shape).toEqual([3, 2]);
      expect(tf.transpose(tf.scalar(7), []).shape).toEqual([]);
      expect(() => tf.transpose(matrix, [])).toThrowError(/rank of input/);
      expect(tf.eye(2, null, null, 'int32').shape).toEqual([2, 2]);
      expect(tf.eye(2, 3, [2]).shape).toEqual([2, 2, 3]);
      expect(() => tf.eye(2, 2, [1, 1, 1, 1])).toThrowError(/batchShapes/);
      expect(tf.rand([0, 2], next).shape).toEqual([0, 2]);
      expect(generated).toBe(0);
      expect(tf.rand([], next, null).dtype).toBe('float32');
      expect(generated).toBe(1);
      expect(() => tf.rand([-1], next)).toThrowError(/positive integers/);
      expect(generated).toBe(1);
    });
    expect(tf.memory().numTensors).toBe(before);
  });

  it('preserves random seed omission, zero and explicit null without changing dtype defaults', () => {
    const entropy = spyOn(Math, 'random').and.returnValue(0.375);
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      const same = (a: tf.Tensor, b: tf.Tensor) => {
        expect(a.dtype).toBe(b.dtype);
        expect(a.shape).toEqual(b.shape);
        expect(Array.from(a.dataSync())).toEqual(Array.from(b.dataSync()));
      };
      same(tf.randomNormal([4]), tf.randomNormal([4], 0, 1, 'float32', null));
      same(tf.randomNormal([4]), tf.randomNormal([4], 0, 1, 'float32', 0));
      same(tf.randomStandardNormal([4]), tf.randomStandardNormal([4], 'float32', null));
      same(tf.truncatedNormal([4]), tf.truncatedNormal([4], 0, 1, 'float32', null));
      same(tf.randomGamma([4], 2), tf.randomGamma([4], 2, 1, 'float32', null));
      same(tf.randomUniform([4]), tf.randomUniform([4], 0, 1, 'float32', null));
      same(tf.randomUniformInt([4], 0, 8), tf.randomUniformInt([4], 0, 8, null));
      same(tf.multinomial([1, 2, 3], 4), tf.multinomial([1, 2, 3], 4, null));
      const x = tf.tensor2d([[1, 2], [3, 4]]);
      same(tf.dropout(x, 0.5), tf.dropout(x, 0.5, null, null));
      const seeded = tf.randomUniform([4], 0, 1, 'float32', 0);
      entropy.and.returnValue(0.625);
      same(seeded, tf.randomUniform([4], 0, 1, 'float32', 0));
    });
    expect(tf.memory().numTensors).toBe(before);
  });
});


describeWithFlags('ordered kernel and gradient saving integration', ALL_ENVS, () => {
  it('passes the actual ordered array unchanged to a registered kernel', () => {
    const name = 'CG305OrderedIdentityFixture';
    const backendName = tf.getBackend();
    const a = tf.tensor1d([2]);
    const b = tf.tensor1d([3]);
    const ordered = new Array<tf.Tensor>(3);
    ordered[0] = b;
    ordered[2] = a;
    tf.registerKernel({kernelName: name, backendName, kernelFunc: ({inputs}) => {
      expect(Object.is(inputs, ordered)).toBeTrue();
      expect(Object.keys(inputs)).toEqual(['0', '2']);
      return a;
    }});
    try {
      expect(ENGINE.runKernel(name, ordered)).toBe(a);
    } finally {
      tf.unregisterKernel(name, backendName);
      tf.dispose([a, b]);
    }
  });

  it('saves named and inherited tensors in requested order and cleans up saved clones', () => {
    const name = 'CG305GradientSaveFixture';
    const backendName = tf.getBackend();
    const before = tf.memory().numTensors;
    const x = tf.tensor1d([2]);
    const other = tf.tensor1d([7]);
    const output = tf.tensor1d([9]);
    const reads: string[] = [];
    const inputs = {x};
    Object.defineProperty(inputs, 'first', {get: () => { reads.push('first'); return x; }});
    const proto = {};
    Object.defineProperty(proto, 'last', {get: () => { reads.push('last'); return other; }});
    expect(Reflect.setPrototypeOf(inputs, proto)).toBeTrue();
    let savedCopies: tf.Tensor[] = [];
    tf.registerKernel({kernelName: name, backendName, kernelFunc: () => output});
    tf.registerGradient({kernelName: name, inputsToSave: ['last', 'first', 'last'],
      gradFunc: (dy: tf.Tensor, saved: tf.Tensor[]) => {
        savedCopies = saved.slice();
        expect(saved.map(t => Array.from(t.dataSync()))).toEqual([[7], [2], [7]]);
        return {x: () => dy};
      }});
    try {
      const gradient = tf.grad(() => ENGINE.runKernel<tf.Tensor>(name, inputs))(x);
      expect(Array.from(gradient.dataSync())).toEqual([1]);
      expect(reads).toEqual(['last', 'first', 'last']);
      expect(savedCopies.length).toBe(3);
      expect(savedCopies.every(t => t.isDisposed)).toBeTrue();
      gradient.dispose();
      reads.length = 0;
      const failedInputs = {x};
      Object.defineProperty(failedInputs, 'first', {get: () => { reads.push('first'); return x; }});
      Object.defineProperty(failedInputs, 'last', {get: () => {
        reads.push('last');
        throw new Error('Late input getter');
      }});
      tf.registerGradient({kernelName: name, inputsToSave: ['first', 'missing', 'last'],
        gradFunc: (dy: tf.Tensor) => ({x: () => dy})});
      expect(() => tf.grad(() => ENGINE.runKernel<tf.Tensor>(name, failedInputs))(x))
          .toThrowError('Late input getter');
      expect(reads).toEqual(['first', 'last']);
    } finally {
      tf.unregisterGradient(name);
      tf.unregisterKernel(name, backendName);
      tf.dispose([x, other, output]);
    }
    expect(tf.memory().numTensors).toBe(before);
  });
});


describeWithFlags('batch normalisation dispatch defaults', ALL_ENVS, () => {
  it('preserves omitted and null inputs, zero epsilon, numeric gradients and disposal', () => {
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      const x2 = tf.tensor2d([[2]]);
      const x3 = tf.tensor3d([2], [1, 1, 1]);
      const x4 = tf.tensor4d([2], [1, 1, 1, 1]);
      const mean = tf.tensor1d([1]);
      const variance = tf.tensor1d([4]);
      const offset = tf.tensor1d([3]);
      const scale = tf.tensor1d([2]);
      const same = (a: tf.Tensor, b: tf.Tensor) => {
        expect(a.shape).toEqual(b.shape);
        expectArraysClose(a.dataSync(), b.dataSync());
      };
      same(tf.batchNorm(x2, mean, variance), tf.batchNorm(x2, mean, variance, null, null, null));
      same(tf.batchNorm2d(x2, mean, variance), tf.batchNorm2d(x2, mean, variance, null, null, null));
      same(tf.batchNorm3d(x3, mean, variance), tf.batchNorm3d(x3, mean, variance, null, null, null));
      same(tf.batchNorm4d(x4, mean, variance), tf.batchNorm4d(x4, mean, variance, null, null, null));
      expectArraysClose(tf.batchNorm4d(x4, mean, variance, offset, scale, 0).dataSync(), [4]);
      const gradient = tf.grad(v => tf.batchNorm(v, mean, variance, offset, scale, 0))(x4);
      expectArraysClose(gradient.dataSync(), [1]);
      expect(() => tf.batchNorm2d(x2, mean, variance, [[[2]]], [[[2]]]))
          .toThrowError(/scale must be rank 2 or rank 1/);
    });
    expect(tf.memory().numTensors).toBe(before);
  });
});


describeWithFlags('loss weight default contracts', ALL_ENVS, () => {
  it('preserves omitted and null weights, explicit zero and reduction semantics', () => {
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      const labels = tf.tensor2d([[0, 1], [1, 0]]);
      const predictions = tf.tensor2d([[0.25, 0.75], [0.8, 0.2]]);
      const weights = tf.tensor2d([[1, 0], [2, 0]]);
      const check = (a: tf.Tensor, b: tf.Tensor) => {
        expect(a.shape).toEqual(b.shape);
        expect(a.dtype).toBe(b.dtype);
        expectArraysClose(a.dataSync(), b.dataSync());
      };
      const losses = tf.losses;
      check(losses.computeWeightedLoss(predictions), losses.computeWeightedLoss(predictions, null));
      check(losses.absoluteDifference(labels, predictions), losses.absoluteDifference(labels, predictions, null));
      check(losses.cosineDistance(labels, predictions, 1), losses.cosineDistance(labels, predictions, 1, null));
      check(losses.hingeLoss(labels, predictions), losses.hingeLoss(labels, predictions, null));
      check(losses.huberLoss(labels, predictions), losses.huberLoss(labels, predictions, null));
      check(losses.logLoss(labels, predictions), losses.logLoss(labels, predictions, null));
      check(losses.meanSquaredError(labels, predictions), losses.meanSquaredError(labels, predictions, null));
      check(losses.sigmoidCrossEntropy(labels, predictions), losses.sigmoidCrossEntropy(labels, predictions, null));
      check(losses.softmaxCrossEntropy(labels, predictions), losses.softmaxCrossEntropy(labels, predictions, null));
      expectArraysClose(losses.softmaxCrossEntropy(labels, predictions, 0, 0, tf.Reduction.NONE).dataSync(), [0, 0]);
      const reduction = tf.Reduction;
      expectArraysClose(losses.computeWeightedLoss(predictions, 0, reduction.NONE).dataSync(), [0, 0, 0, 0]);
      expectArraysClose(losses.computeWeightedLoss(predictions, weights, reduction.SUM).dataSync(), [1.85]);
      expectArraysClose(losses.computeWeightedLoss(predictions, null, reduction.MEAN).dataSync(), [0.5]);
      expectArraysClose(losses.absoluteDifference(labels, predictions, null, reduction.NONE).dataSync(), [0.25, 0.25, 0.2, 0.2]);
      expect(weights.isDisposed).toBeFalse();
      expect(labels.isDisposed).toBeFalse();
      expect(predictions.isDisposed).toBeFalse();
    });
    expect(tf.memory().numTensors).toBe(before);
  });

  it('retains gradient values and shape errors when weight arguments are omitted', () => {
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      const y = tf.tensor1d([1, 3]);
      const x = tf.tensor1d([2, 1]);
      const gradOmitted = tf.grad(v => tf.losses.meanSquaredError(y, v))(x);
      const gradNull = tf.grad(v => tf.losses.meanSquaredError(y, v, null))(x);
      expectArraysClose(gradOmitted.dataSync(), [1, -2]);
      expectArraysClose(gradNull.dataSync(), gradOmitted.dataSync());
      expect(() => tf.losses.meanSquaredError([1, 2], [1])).toThrowError(/shape/i);
      expect(() => tf.losses.meanSquaredError([1, 2], [1], null)).toThrowError(/shape/i);
    });
    expect(tf.memory().numTensors).toBe(before);
  });
});


describeWithFlags('internal operation defaults', ALL_ENVS, () => {
  it('retains FFT padding, cropping and moving-average validation order', () => {
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      const input = tf.tensor1d([1, 2, 3, 4]);
      const original = tf.spectral.rfft(input);
      const omitted = tf.spectral.rfft(input, null);
      expect(original.shape).toEqual([3]);
      expectArraysClose(original.dataSync(), omitted.dataSync());
      expectArraysClose(tf.real(original).dataSync(), [10, -2, -2]);
      expectArraysClose(tf.real(tf.spectral.rfft(input, 2)).dataSync(), [3, -1]);
      expect(tf.spectral.rfft(input, 8).shape).toEqual([5]);
      expectArraysClose(tf.movingAverage([0], [4], 0.5, null, false).dataSync(), [2]);
      expectArraysClose(tf.movingAverage([0], [4], 0.5, 1).dataSync(), [4]);
      expect(() => tf.movingAverage([0], [4], 0.5)).toThrowError(/step is required/);
      expect(() => tf.movingAverage([0], [4, 5], 0.5, null)).toThrowError(/Shape mismatch/);
      expect(input.isDisposed).toBeFalse();
    });
    expect(tf.memory().numTensors).toBe(before);
  });

  it('retains asynchronous boolean-mask axes and caller tensor ownership', async () => {
    const before = tf.memory().numTensors;
    const input = tf.tensor2d([[1, 2], [3, 4]]);
    const mask = tf.tensor1d([true, false], 'bool');
    const outputs: tf.Tensor[] = [];
    try {
      outputs.push(await tf.booleanMaskAsync(input, mask));
      outputs.push(await tf.booleanMaskAsync(input, mask, null));
      outputs.push(await tf.booleanMaskAsync(input, mask, 0));
      outputs.push(await tf.booleanMaskAsync(input, mask, 1));
      for (const output of outputs.slice(0, 3)) {
        expect(output.shape).toEqual([1, 2]);
        expectArraysClose(output.dataSync(), [1, 2]);
      }
      expect(requiredTestElement(outputs, 3).shape).toEqual([2, 1]);
      expectArraysClose(requiredTestElement(outputs, 3).dataSync(), [1, 3]);
      expect(input.isDisposed).toBeFalse();
      expect(mask.isDisposed).toBeFalse();
    } finally {
      tf.dispose([input, mask, ...outputs]);
    }
    expect(tf.memory().numTensors).toBe(before);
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
