/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {serialization} from '@tensorflow/tfjs-core';

// Include the backend-independent Error contract specs in the focused CI run.
// Both suites use plain Jasmine with no suite-level hooks.
import '../errors_test';

import {Ones, Zeros} from '../initializers';
import {deserializeActivation} from '../activations';
import {RNN} from './recurrent';
import {Bidirectional} from './wrappers';
import {deserialize} from './serialization';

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
      expect(config['customObjects']).toEqual(custom);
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
