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
 * =============================================================================
 */

import * as tf from '../index';
import {ALL_ENVS, describeWithFlags} from '../jasmine_util';
import {expectArraysClose, rejectedErrorMessage, requiredTestElement, inspectTestOwnProperty} from '../test_util';
import {ConfigDict, ConfigDictValue, FromConfigMethod, Serializable, SerializableConstructor} from '../serialization';

describeWithFlags('AdamaxOptimizer', ALL_ENVS, () => {
  it('basic', async () => {
    const initialTensors = tf.memory().numTensors;
    const learningRate = 0.1;
    const beta1 = 0.8;
    const beta2 = 0.9;
    const decay = 0.1;
    const optimizer =
        // CG305: Omit epsilon in its positional slot while supplying decay; the default must be selected.
        //@cg-expect-error
        tf.train.adamax(learningRate, beta1, beta2, undefined, decay);

    const x = tf.tensor1d([2, 4]).variable();

    const f: () => tf.Scalar = () => x.square().sum();

    let numTensors = tf.memory().numTensors;

    let cost = optimizer.minimize(f, /* returnCost */ true);

    // Cost & 2 accumulators should be the only additional arrays.
    expect(tf.memory().numTensors).toBe(numTensors + 3);
    // new_first_m = [
    //    beta1 * old_first_m_w1 + (1-beta1) * grad_w1,
    //    beta1 * old_first_m_w2 + (1-beta1) * grad_w2
    // ] = [.8, 1.6]
    //
    // ut_0 = beta2 * old_weighted_inf_norm = [0, 0]
    // u1_1 = [
    //    abs(grad_w1),
    //    abs(grad_w2)
    // ] = [4, 8]
    // new_weighted_inf_norm = max(ut_0, ut_1) = [4, 8]
    //
    // coefficient = alpha / (1-beta1) = 0.5
    // updates = coefficient * [
    //    new_first_m1 / new_weighted_inf_norm1,
    //    new_first_m2 / new_weighted_inf_norm2
    // ] = [0.1, 0.1]
    // w = [
    //    w1_old - updates_1,
    //    w2_old - updates_2
    // ] = [1.9, 3.9]
    //
    expectArraysClose(await x.data(), [1.9, 3.9]);

    cost.dispose();
    numTensors = tf.memory().numTensors;

    cost = optimizer.minimize(f, /* returnCost */ false);

    // gradient = [3.8, 7.8]
    // new_first_m = [
    //    beta1 * old_first_m_w1 + (1-beta1) * grad_w1,
    //    beta1 * old_first_m_w2 + (1-beta1) * grad_w2
    // ] = [
    //    0.8 * 0.8 + 0.2 * 3.8,
    //    0.8 * 1.6 + 0.2 * 7.8
    // ] = [1.4, 2.84]
    //
    // ut_0 = beta2 * old_weighted_inf_norm = [
    //    0.9 * 4,
    //    0.9 * 8
    // ] = [3.6, 7.2]
    // u1_1 = [
    //    abs(grad_w1),
    //    abs(grad_w2)
    // ] = [3.8, 7.8]
    // new_weighted_inf_norm = max(ut_0, ut_1) = [3.8, 7.8]
    //
    // alpha = 0.1 / (1 + 0.1 * 1) = 0.0909090909
    //
    // coefficient = alpha / (1 - beta1*beta1) = 0.25252525
    // updates = coefficient * [
    //    new_first_m1 / new_weighted_inf_norm1,
    //    new_first_m2 / new_weighted_inf_norm2
    // ] = [0.09303, 0.09194]
    // w = [
    //    w1_old - updates_1,
    //    w2_old - updates_2
    // ] = [1.80697, 3.8086]
    //
    expectArraysClose(await x.data(), [1.80697, 3.8086]);
    // There should be no new additional Tensors.
    expect(tf.memory().numTensors).toBe(numTensors);

    expect(cost).toBe(null);

    x.dispose();
    optimizer.dispose();

    // The only additional tensor remaining should be the argument to
    // variable().
    expect(tf.memory().numTensors).toBe(initialTensors + 1);
  });

  it('resumes training from saved moments and learning-rate decay', async () => {
    const original = tf.train.adamax(0.1, 0.8, 0.9, 1e-7, 0.1);
    const restored = tf.train.adamax(0.1, 0.8, 0.9, 1e-7, 0.1);
    const x = tf.tidy(() => tf.tensor1d([2, 4]).variable());
    const y = tf.tidy(() => tf.tensor1d([0, 0]).variable());
    try {
      original.minimize(() => x.square().sum(), false, [x]);
      original.minimize(() => x.square().sum(), false, [x]);
      const weights = await original.getWeights();
      const step = tf.test_util.requiredTestElement(weights, 0);
      try {
        expect(weights.map(weight => weight.name)).toEqual(
            ['iter', `${x.name}/m`, `${x.name}/v`]);
        expect(step.tensor.dtype).toBe('int32');
        y.assign(x);
        await restored.setWeights(weights);
        expect(restored.iterations).toBe(2);
        const before = tf.memory().numTensors;
        await restored.setWeights(weights);
        expect(tf.memory().numTensors).toBe(before);
        expect(await rejectedErrorMessage(restored.setWeights(weights.slice(0, 2))))
            .toBe('Invalid Adamax checkpoint layout.');
        expect(restored.iterations).toBe(2);
      } finally {
        step.tensor.dispose();
      }
      for (let i = 0; i < 3; i++) {
        original.minimize(() => x.square().sum(), false, [x]);
        restored.minimize(() => y.square().sum(), false, [y]);
        expectArraysClose(await y.data(), await x.data());
        expect(restored.iterations).toBe(original.iterations);
      }
    } finally {
      original.dispose();
      restored.dispose();
      x.dispose();
      y.dispose();
    }
  });

  it('preserves explicit variable order and disconnected-gradient skips', async () => {
    const optimizer = tf.train.adamax(0.1, 0.8, 0.9);
    const x = tf.tidy(() => tf.scalar(2).variable());
    const disconnected = tf.tidy(() => tf.scalar(5).variable());
    try {
      const apply = spyOn(optimizer, 'applyGradients').and.callThrough();
      const loss = () => x.square();
      const cost = optimizer.minimize(loss, true, [disconnected, x]);
      try {
        expect(cost).not.toBeNull();
        if (cost != null) {
          expectArraysClose(await cost.data(), [4]);
        }
        const grads = tf.test_util.requiredTestElement(apply.calls.mostRecent().args, 0);
        if (!Array.isArray(grads)) {
          throw new Error('Expected ordered gradient entries.');
        }
        expect(grads.map(grad => grad.name)).toEqual([disconnected.name, x.name]);
        expect(tf.test_util.requiredTestElement(grads, 0).tensor).toBeUndefined();
        expect(tf.test_util.requiredTestElement(grads, 1).tensor.isDisposed).toBeTrue();
        expectArraysClose(await disconnected.data(), [5]);
        expectArraysClose(await x.data(), [1.9]);
      } finally {
        if (cost != null) {
          cost.dispose();
        }
      }
      const weights = await optimizer.getWeights();
      try {
        expect(weights.map(weight => weight.name)).toEqual([
          'iter', disconnected.name + '/m', x.name + '/m',
          disconnected.name + '/v', x.name + '/v'
        ]);
      } finally {
        tf.test_util.requiredTestElement(weights, 0).tensor.dispose();
      }
      expect(optimizer.iterations).toBe(1);
    } finally {
      optimizer.dispose();
      disconnected.dispose();
      x.dispose();
    }
  });

  it('serialization round-trip', () => {
    const originalOpt = tf.train.adamax(0.1, 0.2, 0.3, 2e-8, 0.1);
    const reserialized = tf.AdamaxOptimizer.fromConfig(
        tf.AdamaxOptimizer, originalOpt.getConfig());
    expect(reserialized.getConfig()).toEqual(originalOpt.getConfig());
  });
});


describeWithFlags('optimiser configuration constructor contracts', ALL_ENVS, () => {
  class CapturedConfig extends Serializable {
    static className = 'CapturedOptimiserConfigFixture';
    static constructions = 0;
    readonly args: ConfigDictValue[];
    constructor(...args: ConfigDictValue[]) {
      super();
      CapturedConfig.constructions++;
      this.args = args;
    }
    getConfig(): ConfigDict {
      return {};
    }
  }
  const cases: Array<{restore: FromConfigMethod<CapturedConfig>, keys: string[]}> = [
    {restore: tf.AdamaxOptimizer.fromConfig, keys: ['learningRate', 'beta1', 'beta2', 'epsilon', 'decay']},
    {restore: tf.RMSPropOptimizer.fromConfig, keys: ['learningRate', 'decay', 'momentum', 'epsilon', 'centered']},
    {restore: tf.AdamOptimizer.fromConfig, keys: ['learningRate', 'beta1', 'beta2', 'epsilon']},
    {restore: tf.AdadeltaOptimizer.fromConfig, keys: ['learningRate', 'rho', 'epsilon']},
    {restore: tf.MomentumOptimizer.fromConfig, keys: ['learningRate', 'momentum', 'useNesterov']},
    {restore: tf.AdagradOptimizer.fromConfig, keys: ['learningRate', 'initialAccumulatorValue']},
    {restore: tf.SGDOptimizer.fromConfig, keys: ['learningRate']}
  ];

  it('preserves positional arguments, inherited getters and arbitrary config value identity', () => {
    for (const {restore, keys} of cases) {
      const reads: string[] = [];
      const marker: ConfigDict = {nested: [0, false, null]};
      const proto: ConfigDict = {};
      const config: ConfigDict = {};
      expect(Reflect.setPrototypeOf(config, proto)).toBeTrue();
      keys.forEach((key, i) => {
        Object.defineProperty(i === 0 ? proto : config, key, {
          get() {
            expect(Object.is(this, config)).toBeTrue();
            reads.push(key);
            return marker;
          }
        });
      });
      const result = restore(CapturedConfig, config);
      expect(reads).toEqual(keys);
      expect(result.args.length).toBe(keys.length);
      for (const arg of result.args) {
        expect(Object.is(arg, marker)).toBeTrue();
      }
    }
  });

  it('preserves omitted, own undefined, null, zero and false config values', () => {
    for (const {restore, keys} of cases) {
      const absent = restore(CapturedConfig, {});
      expect(absent.args.length).toBe(keys.length);
      for (const arg of absent.args) {
        expect(typeof arg).toBe('undefined');
      }
      const config: ConfigDict = {};
      const values: ConfigDictValue[] = [null, 0, false, '', 5];
      keys.forEach((key, i) => {
        Object.defineProperty(config, key, {value: requiredTestElement(values, i), configurable: true});
      });
      const supplied = restore(CapturedConfig, config);
      expect(supplied.args.length).toBe(keys.length);
      supplied.args.forEach((arg, i) => {
        expect(Object.is(arg, requiredTestElement(values, i))).toBeTrue();
      });
      // CG305: An explicit own undefined learningRate must reach the original constructor argument.
      //@cg-expect-error
      Object.defineProperty(config, 'learningRate', {value: void 0});
      const explicit = restore(CapturedConfig, config);
      expect(explicit.args.length).toBe(absent.args.length);
      expect(inspectTestOwnProperty(explicit.args, 0).kind).toBe('undefined');
      expect(inspectTestOwnProperty(absent.args, 0).kind).toBe('undefined');
      expect((Object.getOwnPropertyDescriptor(config, 'learningRate') ?? null) !== null).toBeTrue();
    }
  });

  it('throws getter errors before constructing and before reading later fields', () => {
    for (const {restore, keys} of cases) {
      const reads: string[] = [];
      const error = new Error('config getter failure');
      const config: ConfigDict = {};
      keys.forEach((key, i) => {
        Object.defineProperty(config, key, {
          get() {
            reads.push(key);
            if (i === 0) {throw error;}
            return 1;
          }
        });
      });
      const before = CapturedConfig.constructions;
      expect(() => restore(CapturedConfig, config)).toThrow(error);
      expect(reads).toEqual(['learningRate']);
      expect(CapturedConfig.constructions).toBe(before);
    }
  });

  it('round trips all seven real optimiser configs and cleans fixture tensors', () => {
    const before = tf.memory().numTensors;
    function isMomentumFixture(optimizer: tf.Optimizer): optimizer is tf.MomentumOptimizer {
      // Optimizer has a structural Symbol.hasInstance; use the exact prototype.
      return Object.is(Reflect.getPrototypeOf(optimizer), tf.MomentumOptimizer.prototype);
    }
    function releaseFixture(optimizer: tf.Optimizer) {
      optimizer.dispose();
      // Momentum's existing dispose releases its momentum scalar and slots,
      // but not the inherited SGD learning-rate scalar. Clean that fixture
      // resource explicitly; changing the production lifecycle is separate work.
      if (isMomentumFixture(optimizer) && !optimizer['c'].isDisposed) {
        optimizer['c'].dispose();
      }
    }
    function check<T extends tf.Optimizer>(
        original: T, cls: SerializableConstructor<T>,
        restore: FromConfigMethod<T>) {
      try {
        const restored = restore(cls, original.getConfig());
        try {
          expect(JSON.stringify(restored.getConfig())).toBe(JSON.stringify(original.getConfig()));
        } finally {
          releaseFixture(restored);
        }
      } finally {
        releaseFixture(original);
      }
    }
    check(tf.train.adamax(0.1, 0.2, 0.3, 2e-8, 0.1), tf.AdamaxOptimizer, tf.AdamaxOptimizer.fromConfig);
    check(tf.train.rmsprop(0.1, 0.8, 0.2, 2e-8, true), tf.RMSPropOptimizer, tf.RMSPropOptimizer.fromConfig);
    check(tf.train.adam(0.1, 0.2, 0.3, 2e-8), tf.AdamOptimizer, tf.AdamOptimizer.fromConfig);
    check(tf.train.adadelta(0.1, 0.8, 2e-8), tf.AdadeltaOptimizer, tf.AdadeltaOptimizer.fromConfig);
    check(tf.train.momentum(0.1, 0.8, true), tf.MomentumOptimizer, tf.MomentumOptimizer.fromConfig);
    check(tf.train.adagrad(0.1, 0.2), tf.AdagradOptimizer, tf.AdagradOptimizer.fromConfig);
    check(tf.train.sgd(0.1), tf.SGDOptimizer, tf.SGDOptimizer.fromConfig);
    expect(tf.memory().numTensors).toBe(before);
  });
});
