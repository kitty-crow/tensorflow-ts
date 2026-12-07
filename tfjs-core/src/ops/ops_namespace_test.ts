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

import {image, linalg, losses, spectral, signal, sparse, string} from './ops';
import * as tf from '../index';
import {ALL_ENVS, describeWithFlags} from '../jasmine_util';
import {resizeBilinear} from './image/resize_bilinear';
import {nonMaxSuppressionWithScoreAsync} from './image/nms_score_async';
import {qr} from './linalg/qr';
import {huberLoss} from './losses/huber_loss';
import {fft} from './spectral/fft';
import {stft} from './signal/stft';
import {sparseReshape} from './sparse/sparse_reshape';
import {staticRegexReplace} from './string/static_regex_replace';

describe('public operation namespaces', () => {
  it('retains image member ordering and operation identity', () => {
    expect(Object.keys(image)).toEqual([
      'flipLeftRight', 'grayscaleToRGB', 'resizeNearestNeighbor',
      'resizeBilinear', 'rgbToGrayscale', 'rotateWithOffset', 'cropAndResize',
      'nonMaxSuppression', 'nonMaxSuppressionAsync',
      'nonMaxSuppressionWithScore', 'nonMaxSuppressionWithScoreAsync',
      'nonMaxSuppressionPadded', 'nonMaxSuppressionPaddedAsync',
      'threshold', 'transform'
    ]);
    expect(image.resizeBilinear).toBe(resizeBilinear);
    expect(image.nonMaxSuppressionWithScoreAsync).toBe(nonMaxSuppressionWithScoreAsync);
  });

  it('retains the original functions in each domain', () => {
    expect(linalg.qr).toBe(qr);
    expect(losses.huberLoss).toBe(huberLoss);
    expect(spectral.fft).toBe(fft);
    expect(signal.stft).toBe(stft);
    expect(sparse.sparseReshape).toBe(sparseReshape);
    expect(string.staticRegexReplace).toBe(staticRegexReplace);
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
      expect(await c.data()).toEqual(['a']);
      expect(await d.data()).toEqual(['x', 'x']);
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
