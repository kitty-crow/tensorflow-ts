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

import {InputSpec} from '../engine/topology';
import {Ones, Zeros} from '../initializers';
import {RNN, SimpleRNNCell} from './recurrent';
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

  it('rejects an initial-state specification without a shape', () => {
    const layer = new RNN({cell: new SimpleRNNCell({units: 2})});
    layer.stateSpec = [new InputSpec({})];
    expect(() => layer.build([null, 3, 4])).toThrowError();
  });
});
