/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import {serialization} from '@tensorflow/tfjs-core';

// Include the backend-independent Error contract specs in the focused CI run.
// Both suites use plain Jasmine with no suite-level hooks.
import '../errors_test';

import {Ones, Zeros} from '../initializers';
import {deserializeActivation} from '../activations';
import {RNN} from './recurrent';
import {Bidirectional} from './wrappers';
import {deserialize} from './serialization';
import {CategoryEncoding} from './preprocessing/category_encoding';
import {Rescaling} from './preprocessing/image_preprocessing';
import {PositionEmbedding} from './nlp/modeling/position_embedding';
import {requiredTestEntry} from '../utils/test_utils';

describe('Deserialization', () => {
  it('Zeros Initialzer', () => {
    const config: serialization.ConfigDict = {};
    config['className'] = 'Zeros';
    config.config = {};
    const initializer = deserialize(config);
    expect(initializer instanceof (Zeros)).toEqual(true);
  });
  it('Ones Initialzer', () => {
    const config: serialization.ConfigDict = {};
    config['className'] = 'Ones';
    config.config = {};
    const initializer = deserialize(config);
    expect(initializer instanceof (Ones)).toEqual(true);
  });
});

describe('Recurrent deserialization boundaries', () => {
  it('rejects missing and malformed serialized cell configurations', () => {
    expect(() => RNN.fromConfig(RNN, {})).toThrowError();
    expect(() => Bidirectional.fromConfig(Bidirectional, {cells: [null]}))
        .toThrowError();
  });
});


describe('public heterogeneous factory deserialization', () => {
  it('preserves custom return identity and fast initialization flags through both wrappers', () => {
    const name = 'CG305FactoryResultFixture';
    const map = serialization.SerializationMap.getMap().classNameMap;
    const marker = {custom: 17};
    const flags: boolean[] = [];
    const factory = (cls: typeof Zeros, config: serialization.ConfigDict,
        custom: serialization.ConfigDict, fast: boolean) => {
      expect(cls).toBe(Zeros);
      expect(fixtureChecks.requiredTestProperty(config, 'customObjects')).toEqual(custom);
      flags.push(fast);
      return marker;
    };
    Object.defineProperty(map, name, {value: [Zeros, factory], configurable: true});
    try {
      expect(Object.is(deserializeActivation({className: name, config: {}}), marker))
          .toBeTrue();
      expect(Object.is(deserialize({className: name, config: {}}, {}, true), marker))
          .toBeTrue();
      expect(flags).toEqual([false, true]);
    } finally {
      Reflect.deleteProperty(map, name);
    }
  });
});

describe('preprocessing configuration defaults', () => {
  it('preserves categorical default and explicit modes through config restoration', () => {
    const defaultLayer = new CategoryEncoding({numTokens: 4});
    const countLayer = new CategoryEncoding({numTokens: 4, outputMode: 'count'});
    expect(requiredTestEntry(defaultLayer.getConfig(), 'outputMode'))
        .toBe('multiHot');
    const restored = CategoryEncoding.fromConfig(
        CategoryEncoding, countLayer.getConfig());
    expect(requiredTestEntry(restored.getConfig(), 'outputMode')).toBe('count');
  });

  it('preserves scalar, singleton and symbolic one-hot shape mutation', () => {
    const layer = new CategoryEncoding({numTokens: 4, outputMode: 'oneHot'});
    const scalar: number[] = [];
    const singleton = [1];
    const symbolic: Array<number|null> = [null, 2];
    expect(layer.computeOutputShape(scalar)).toBe(scalar);
    expect(scalar).toEqual([4]);
    expect(layer.computeOutputShape(singleton)).toBe(singleton);
    expect(singleton).toEqual([4]);
    expect(layer.computeOutputShape(symbolic)).toBe(symbolic);
    expect(symbolic).toEqual([null, 2, 4]);
  });

  it('preserves rescaling offset defaults and explicit nonzero offsets', () => {
    const omitted = new Rescaling({scale: 2});
    const zero = new Rescaling({scale: 2, offset: 0});
    const notANumber = new Rescaling({scale: 2, offset: NaN});
    const negative = new Rescaling({scale: 2, offset: -1});
    expect(requiredTestEntry(omitted.getConfig(), 'offset')).toBe(0);
    expect(requiredTestEntry(zero.getConfig(), 'offset')).toBe(0);
    expect(requiredTestEntry(notANumber.getConfig(), 'offset')).toBe(0);
    const restored = Rescaling.fromConfig(Rescaling, negative.getConfig());
    expect(requiredTestEntry(restored.getConfig(), 'offset')).toBe(-1);
  });

  it('preserves the default position initializer and explicit initializer config', () => {
    const omitted = new PositionEmbedding({sequenceLength: 4});
    const explicit = new PositionEmbedding({
      sequenceLength: 4, initializer: 'glorotUniform'
    });
    const ones = new PositionEmbedding({sequenceLength: 4, initializer: 'ones'});
    expect(requiredTestEntry(omitted.getConfig(), 'initializer'))
        .toEqual(requiredTestEntry(explicit.getConfig(), 'initializer'));
    const restored = PositionEmbedding.fromConfig(
        PositionEmbedding, ones.getConfig());
    expect(requiredTestEntry(restored.getConfig(), 'initializer'))
        .toEqual(requiredTestEntry(ones.getConfig(), 'initializer'));
  });
});

describe('public serialization registration defaults', () => {
  it('retains omitted and explicit registration names', () => {
    class Fixture extends serialization.Serializable {
      static className = 'CG305RegistrationFixture';
      override getConfig(): serialization.ConfigDict { return {}; }
    }
    expect(serialization.registerClass(Fixture)).toBe(Fixture);
    expect(serialization.getRegisteredName(Fixture)).toBe('Custom>CG305RegistrationFixture');
    expect(serialization.registerClass(Fixture, 'CG305Test', '')).toBe(Fixture);
    expect(serialization.getRegisteredName(Fixture)).toBe('CG305Test>');
    Reflect.deleteProperty(serialization.SerializationMap.getMap().classNameMap, Fixture.className);
  });
});
