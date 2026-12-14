/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/**
 * Unit tests for executor_test.ts.
 */

import {dispose, env, memory, ones, Scalar, Tensor, tensor1d, tensor2d, tensor3d, tidy, zeros, test_util} from '@tensorflow/tfjs-core';

import * as tfl from '../index';
import {LruCache} from '../utils/executor_utils';
import {gradients, LayerVariable} from '../variables';
import {Softmax} from '../layers/advanced_activations';
import {RandomHeight} from '../layers/preprocessing/random_height';
import {RandomWidth} from '../layers/preprocessing/random_width';
import {Resizing} from '../layers/preprocessing/image_resizing';
import {deserialize} from '../layers/serialization';
import {describeMathCPU, describeMathCPUAndGPU, expectTensorsClose, requiredTestElement, requiredTestEntry, requiredTestProperty} from '../utils/test_utils';

import {cachedRecipientCounts, execute, ExecutionProbe, FeedDict, analyzeFetchGraph} from './executor';

// tslint:enable

describeMathCPU('FeedDict', () => {
  const x = tfl.input({shape: [], name: 'x', dtype: 'float32'});
  const y = tfl.input({shape: [], name: 'y', dtype: 'float32'});
  const xValue = tensor1d([42]);
  const yValue = tensor1d([21]);

  it('FeedDict from a single Feed', () => {
    const feedDict = new FeedDict([{key: x, value: xValue}]);

    expect(feedDict.hasKey(x)).toBe(true);
    expect(feedDict.hasKey(y)).toBe(false);
    expect(feedDict.getValue(x)).toEqual(xValue);
    expect(() => feedDict.getValue(y)).toThrowError();
  });
  it('FeedDict from duplicate Feeds throws error', () => {
    const feed = {key: x, value: xValue};
    expect(() => new FeedDict([feed, feed])).toThrowError(/Duplicate key/);
  });
  it('Add key and value', () => {
    const feedDict = new FeedDict();
    expect(feedDict.hasKey(x)).toBe(false);
    expect(feedDict.hasKey(y)).toBe(false);

    expect(feedDict.add(x, xValue)).toEqual(feedDict);
    expect(feedDict.hasKey(x)).toBe(true);
    expect(feedDict.hasKey(y)).toBe(false);

    expect(feedDict.add(y, yValue)).toEqual(feedDict);
    expect(feedDict.hasKey(x)).toBe(true);
    expect(feedDict.hasKey(y)).toBe(true);
    expect(feedDict.getValue(x)).toEqual(xValue);
    expect(feedDict.getValue(y)).toEqual(yValue);
  });
  it('getValue by tensor name', () => {
    const feedDict = new FeedDict();
    expect(feedDict.add(x, xValue)).toEqual(feedDict);
    expect(feedDict.add(y, yValue)).toEqual(feedDict);

    expect(feedDict.getValue(x.name)).toEqual(xValue);
    expect(feedDict.getValue(y.name)).toEqual(yValue);
  });
  it('Copy constructor', () => {
    const feedDict1 = new FeedDict().add(x, xValue);
    const feedDict2 = new FeedDict(feedDict1);
    expect(feedDict2.hasKey(x)).toBe(true);
    expect(feedDict2.getValue(x)).toEqual(xValue);
    expect(feedDict2.hasKey(y)).toBe(false);

    feedDict2.add(y, yValue);
    expect(feedDict2.hasKey(y)).toBe(true);
    expect(feedDict2.getValue(y)).toEqual(yValue);
    expect(feedDict1.hasKey(y)).toBe(false);
  });
  it('Add duplicate key and value leads to error', () => {
    const feedDict = new FeedDict();

    expect(feedDict.add(x, xValue)).toEqual(feedDict);
    expect(() => feedDict.add(x, xValue)).toThrowError(/Duplicate key/);
  });
  it('Feeding compatible value with undetermined dimension works', () => {
    const s = tfl.input({shape: [null, 4], name: 's', dtype: 'float32'});
    const sValue = tensor3d([1, 3, 3, 7], [1, 1, 4]);
    const feedDict = new FeedDict([{key: s, value: sValue}]);
    expect(feedDict.getValue(s)).toEqual(sValue);
  });
});

describeMathCPU('analyzeFetchGraph', () => {
  it('Triangular topology', () => {
    const input = tfl.input({shape: [2, 6]});
    const f1 = tfl.layers.flatten().apply(input) as tfl.SymbolicTensor;
    const r1 = tfl.layers.reLU().apply(f1) as tfl.SymbolicTensor;
    const c1 = tfl.layers.concatenate().apply([f1, r1]) as tfl.SymbolicTensor;
    const relu2 = tfl.layers.reLU().apply(c1) as tfl.SymbolicTensor;

    const {sorted, recipientMap} =
        analyzeFetchGraph(relu2, new FeedDict());
    expect(sorted).toEqual([input, f1, r1, c1, relu2]);
    expect(requiredTestEntry(recipientMap, input.name).size).toEqual(1);
    expect(requiredTestEntry(recipientMap, f1.name).size).toEqual(2);
    expect(requiredTestEntry(recipientMap, r1.name).size).toEqual(1);
    expect(requiredTestEntry(recipientMap, c1.name).size).toEqual(1);
  });

  it('Double triangular topology', () => {
    const input = tfl.input({shape: [2, 6]});
    const f1 = tfl.layers.flatten().apply(input) as tfl.SymbolicTensor;
    const r1 = tfl.layers.reLU().apply(f1) as tfl.SymbolicTensor;
    const c1 = tfl.layers.concatenate().apply([f1, r1]) as tfl.SymbolicTensor;
    const r2 = tfl.layers.reLU().apply(c1) as tfl.SymbolicTensor;
    const c2 = tfl.layers.concatenate().apply([f1, r2]) as tfl.SymbolicTensor;
    const r3 = tfl.layers.reLU().apply(c2) as tfl.SymbolicTensor;

    const {sorted, recipientMap} =
        analyzeFetchGraph(r3, new FeedDict());
    expect(sorted).toEqual([input, f1, r1, c1, r2, c2, r3]);
    expect(requiredTestEntry(recipientMap, input.name).size).toEqual(1);
    expect(requiredTestEntry(recipientMap, f1.name).size).toEqual(3);
    expect(requiredTestEntry(recipientMap, r1.name).size).toEqual(1);
    expect(requiredTestEntry(recipientMap, c1.name).size).toEqual(1);
    expect(requiredTestEntry(recipientMap, r2.name).size).toEqual(1);
    expect(requiredTestEntry(recipientMap, c2.name).size).toEqual(1);
  });
});

describeMathCPUAndGPU('Executor', () => {
  describe('Linear Graph Topology', () => {
    let x: tfl.SymbolicTensor;
    let y: {};
    let u: tfl.SymbolicTensor;
    let v: {};
    let w: {};

    beforeEach(() => {
      x = tfl.input({shape: [2], name: 'fooInput', dtype: 'float32'});
      const denseLayer1 = tfl.layers.dense(
          {units: 5, activation: 'linear', kernelInitializer: 'ones'});
      y = denseLayer1.apply(x);
      u = tfl.input({shape: [2], name: 'footInput', dtype: 'float32'});
      const denseLayer2 = tfl.layers.dense(
          {units: 5, activation: 'linear', kernelInitializer: 'ones'});
      const denseLayer3 = tfl.layers.dense(
          {units: 3, activation: 'linear', kernelInitializer: 'ones'});
      v = denseLayer2.apply(u);
      w = denseLayer3.apply(v as tfl.SymbolicTensor);
    });

    it('Execute Input directly', () => {
      const xValue = ones([2, 2]);
      const feedDict = new FeedDict().add(x, xValue);
      expectTensorsClose(
          execute(x, feedDict) as Tensor, tensor2d([1, 1, 1, 1], [2, 2]));
    });
    it('Input to Dense', () => {
      const xValue = ones([2, 2]);
      const feedDict = new FeedDict([{key: x, value: xValue}]);
      expectTensorsClose(
          execute(y as tfl.SymbolicTensor, feedDict) as Tensor,
          tensor2d([2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [2, 5]));
    });
    it('Input to Dense1 to Dense2', () => {
      const uValue = ones([2, 2]);
      const feedDict = new FeedDict([{key: u, value: uValue}]);
      expectTensorsClose(
          execute(w as tfl.SymbolicTensor, feedDict) as Tensor,
          tensor2d([10, 10, 10, 10, 10, 10], [2, 3]));
    });
    it('Feed value to intermediate layers is supported', () => {
      const vValue = ones([3, 5]);
      const feedDict =
          new FeedDict([{key: v as tfl.SymbolicTensor, value: vValue}]);
      expectTensorsClose(
          execute(w as tfl.SymbolicTensor, feedDict) as Tensor,
          tensor2d([5, 5, 5, 5, 5, 5, 5, 5, 5], [3, 3]));
    });
    it('Calling execute without all Input feeds available leads to error',
       () => {
         const feedDict = new FeedDict();
         expect(() => execute(y as tfl.SymbolicTensor, feedDict)).toThrow();
       });

    it('Maximum memory use under linear graph topology', () => {
      const input = tfl.input({shape: [2, 3]});
      let y: tfl.SymbolicTensor = input;
      for (let i = 0; i < 10; ++i) {
        y = tfl.layers.reshape({targetShape:　i % 2 === 0 ? [6] : [3, 2]})
                .apply(y) as tfl.SymbolicTensor;
      }
      const feedDict = new FeedDict([{key: input, value: zeros([4, 2, 3])}]);
      const numTensors0 = memory().numTensors;
      const probe: ExecutionProbe = {};
      dispose(execute(y, feedDict, null, probe));
      // Assert no memory leak.
      expect(memory().numTensors).toEqual(numTensors0);
      // Assert that intermediate tensors are cleaned up properly during
      // execution.
      expect(requiredTestProperty(probe, 'maxNumTensors')).toBeLessThanOrEqual(numTensors0 + 1);
    });
  });

  describe('Diamond Graph Topology', () => {
    it('Calling execute with two fetches and diamond graph works', () => {
      const x = tfl.input({shape: [2], name: 'fooInput', dtype: 'float32'});
      const denseLayer1 = tfl.layers.dense({
        units: 5,
        activation: 'linear',
        kernelInitializer: 'ones',
        name: 'denseLayer1'
      });
      const y = denseLayer1.apply(x);
      const denseLayer2 = tfl.layers.dense({
        units: 4,
        activation: 'linear',
        kernelInitializer: 'ones',
        name: 'denseLayer2'
      });
      const denseLayer3 = tfl.layers.dense({
        units: 3,
        activation: 'linear',
        kernelInitializer: 'ones',
        name: 'denseLayer3'
      });
      const z1 = denseLayer2.apply(y) as tfl.SymbolicTensor;
      const z2 = denseLayer3.apply(y) as tfl.SymbolicTensor;

      const xValue = ones([2, 2]);
      const feedDict = new FeedDict([{key: x, value: xValue}]);
      let callCounter = 0;
      denseLayer1.setCallHook(() => {
        callCounter++;
      });

      const outputs = execute([z1, z2], feedDict) as Tensor[];
      expectTensorsClose(
          requiredTestElement(outputs, 0), tensor2d([10, 10, 10, 10, 10, 10, 10, 10], [2, 4]));
      expectTensorsClose(
          requiredTestElement(outputs, 1), tensor2d([10, 10, 10, 10, 10, 10], [2, 3]));
      expect(callCounter).toEqual(1);
    });
  });

  describe('Caches', () => {
    it('changes the maxEntries of caches while updating the TOPOLOGICAL_SORT_CACHE_MAX_ENTRIES flag',
       () => {
         const ENV = env();
         expect(cachedRecipientCounts.getMaxEntries()).toBe(100);
         ENV.set('TOPOLOGICAL_SORT_CACHE_MAX_ENTRIES', 50);
         expect(cachedRecipientCounts.getMaxEntries()).toBe(50);
         ENV.set('TOPOLOGICAL_SORT_CACHE_MAX_ENTRIES', 100);
       });
  });
});

describe('LruCache contracts', () => {
  it('returns undefined on a miss and evicts the least recently used entry', () => {
    const cache = new LruCache<string>(2);
    // CG305: A cache miss must be undefined, not null or a fabricated value.
    //@cg-expect-error
    expect(typeof cache.get('missing')).toBe('undefined');

    cache.put('first', 'one');
    cache.put('second', 'two');
    expect((cache.get('first') ?? null)).toBe('one');

    cache.put('third', 'three');
    // CG305: An evicted cache key must return undefined.
    //@cg-expect-error
    expect(typeof cache.get('second')).toBe('undefined');
    expect((cache.get('first') ?? null)).toBe('one');
    expect((cache.get('third') ?? null)).toBe('three');
  });

  it('preserves the existing default and zero-value fallback', () => {
    expect(new LruCache<string>().getMaxEntries()).toBe(100);
    expect(new LruCache<string>(0).getMaxEntries()).toBe(100);
  });
});

describeMathCPU('Recovered executor and preprocessing contracts', () => {
  it('preserves caller-owned probe fields removed during a layer call and ordered reused outputs', () => {
    const input = tfl.input({shape: [2]});
    const firstLayer = tfl.layers.dense({units: 2, useBias: false, kernelInitializer: 'ones'});
    const secondLayer = tfl.layers.dense({units: 1, useBias: false, kernelInitializer: 'ones'});
    const first = firstLayer.apply(input) as tfl.SymbolicTensor;
    const second = secondLayer.apply(first) as tfl.SymbolicTensor;
    const value = tensor2d([[1, 2]]);
    const feeds = new FeedDict().add(input, value);
    expect(feeds.getMask(input)).toBeUndefined();
    expect(() => feeds.getValue(second)).toThrowError(/Nonexistent key/);
    const probe: ExecutionProbe = {};
    firstLayer.setCallHook(() => {
      Reflect.deleteProperty(probe, 'maxNumTensors');
      Reflect.deleteProperty(probe, 'minNumTensors');
    });
    try {
      const outputs = execute([second, input, first], feeds, null, probe) as Tensor[];
      try {
        expect(requiredTestElement(outputs, 1)).toBe(value);
        expect(Array.from(requiredTestElement(outputs, 0).dataSync())).toEqual([6]);
        expect(Array.from(requiredTestElement(outputs, 2).dataSync())).toEqual([3, 3]);
        expect(value.isDisposed).toBeFalse();
        expect(Object.keys(probe).sort()).toEqual(['maxNumTensors', 'minNumTensors']);
        expect(JSON.stringify(probe)).toBe('{}');
      } finally {
        dispose(outputs);
      }
    } finally {
      firstLayer.clearCallHook();
      firstLayer.dispose();
      secondLayer.dispose();
    }
  });

  it('retains last-axis Softmax defaults for empty and sparse axes and serializes the axis', () => {
    const input = tensor2d([[0, 0], [0, 0]]);
    try {
      const sparse = new Array<number>(1);
      Object.defineProperty(sparse, Symbol.iterator, {
        value: () => { throw new Error('Unexpected axis iteration'); }
      });
      for (const axis of [[], sparse, [-1]]) {
        const layer = new Softmax({axis});
        const output = layer.call(input, {}) as Tensor;
        try {
          expect(Array.from(output.dataSync())).toEqual([0.5, 0.5, 0.5, 0.5]);
        } finally {
          output.dispose();
        }
      }
      const original = new Softmax({axis: [0, 1]});
      const restored = deserialize({className: Softmax.className, config: original.getConfig()});
      if (!(restored instanceof Softmax)) {
        throw new Error('Expected a Softmax layer.');
      }
      expect(restored.getConfig()).toEqual(original.getConfig());
      const output = restored.call(input, {}) as Tensor;
      try {
        expect(Array.from(output.dataSync())).toEqual([0.25, 0.25, 0.25, 0.25]);
      } finally {
        output.dispose();
      }
    } finally {
      input.dispose();
    }
  });

  it('retains resizing defaults, unseeded randomness and seeded progression', () => {
    const input = tensor3d([1, 2, 3, 4], [2, 2, 1]);
    try {
      for (const LayerClass of [RandomHeight, RandomWidth]) {
        const seeded = new LayerClass({factor: [0, 0], seed: 3, interpolation: 'nearest'});
        const unseeded = new LayerClass({factor: [0, 0]});
        for (const layer of [seeded, unseeded]) {
          const output = layer.call(input, {}) as Tensor;
          try {
            expect(output.shape).toEqual(input.shape);
            expect(Array.from(output.dataSync())).toEqual([1, 2, 3, 4]);
          } finally {
            output.dispose();
          }
        }
        expect(requiredTestEntry(seeded.getConfig(), 'seed')).toBe(4);
        expect(JSON.stringify(unseeded.getConfig())).not.toContain('"seed"');
        const absent = new LayerClass({factor: [0, 0], interpolation: null});
        const config = absent.getConfig();
        expect(Object.keys(config)).toContain('interpolation');
        expect(JSON.stringify(config)).not.toContain('"interpolation"');
        expect(() => absent.call(input, {})).toThrowError(/Interpolation is undefined/);
      }
      const resizing = new Resizing({height: 2, width: 2});
      const config = resizing.getConfig();
      expect(requiredTestEntry(config, 'interpolation')).toBe('bilinear');
      expect(requiredTestEntry(config, 'cropToAspectRatio')).toBe(false);
      const restored = deserialize({className: Resizing.className, config: {...config}});
      if (!(restored instanceof Resizing)) {
        throw new Error('Expected a Resizing layer.');
      }
      expect(restored.getConfig()).toEqual(config);
    } finally {
      input.dispose();
    }
  });
});


describeMathCPU('training variable gradient lookup', () => {
  it('preserves requested order and absent disconnected gradients', () => {
    const before = memory().numTensors;
    const firstInput = tensor1d([2]);
    const secondInput = tensor1d([3]);
    const disconnectedInput = tensor1d([4]);
    const variables: LayerVariable[] = [];
    try {
      const first: LayerVariable = new LayerVariable(firstInput, 'float32', 'gradient_first');
      variables.push(first);
      const second: LayerVariable = new LayerVariable(secondInput, 'float32', 'gradient_second');
      variables.push(second);
      const disconnected: LayerVariable = new LayerVariable(disconnectedInput, 'float32', 'gradient_disconnected');
      variables.push(disconnected);
      expect(Object.is(first.read(), firstInput)).toBeFalse();
      expect(Object.is(second.read(), secondInput)).toBeFalse();
      expect(Object.is(disconnected.read(), disconnectedInput)).toBeFalse();
      // Each variable retains its own reference to the underlying data.
      dispose([firstInput, secondInput, disconnectedInput]);
      tidy(() => {
        const result = gradients(
            () => first.read().square().add(second.read().mul(3)).sum() as Scalar,
            [second, disconnected, first]);
        expect(result.length).toBe(3);
        expectTensorsClose(requiredTestElement(result, 0), [3]);
        expect(test_util.inspectTestOwnProperty(result, 1).kind).toBe('undefined');
        expectTensorsClose(requiredTestElement(result, 2), [4]);
      });
    } finally {
      for (const variable of variables) {
        variable.dispose();
      }
      for (const input of [firstInput, secondInput, disconnectedInput]) {
        if (!input.isDisposed) {
          input.dispose();
        }
      }
    }
    expect(memory().numTensors).toBe(before);
  });
});
