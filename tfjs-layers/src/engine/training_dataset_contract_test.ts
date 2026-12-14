/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

// Register CPU and chained operations for standalone Jasmine execution.
import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import '../flags_layers';
import '@tensorflow/tfjs-backend-cpu';
import '@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops';
import {scalar, tensor1d, tensor2d} from '@tensorflow/tfjs-core';

import {Input} from './input_layer';
import {LayersModel} from './training';
import {Dataset, LazyIterator} from './dataset_stub';
import {evaluateDataset, FitDatasetElement} from './training_dataset';
import {standardizeWeights} from './training_utils';

function evaluationIterator(): LazyIterator<FitDatasetElement> {
  let reads = 0;
  return {
    next: async (): Promise<IteratorResult<FitDatasetElement, null>> => {
      ++reads;
      if (reads === 1) {
        return {value: {xs: tensor2d([[1]]), ys: tensor2d([[1]])}};
      }
      if (reads === 2) {
        return {done: false, value: {
          xs: tensor2d([[2], [3], [4]]), ys: tensor2d([[2], [3], [4]])
        }};
      }
      return {done: true, value: null};
    }
  };
}

describe('dataset evaluation and class-weight contracts on CPU', () => {
  it('weights uneven batches by example count and accepts omitted done', async () => {
    const input = Input({shape: [1]});
    const model = new LayersModel({inputs: input, outputs: input});
    const dataset: Dataset<FitDatasetElement> = {
      size: 2, iterator: async () => evaluationIterator()
    };
    let calls = 0;
    const result = await evaluateDataset(model, dataset, {}, () => [scalar(++calls)]);
    if (Array.isArray(result)) {
      result.forEach(value => value.dispose());
      throw new Error('Expected a single evaluation metric.');
    }
    try {
      expect(calls).toBe(2);
      expect(result.arraySync()).toBeCloseTo(1.75);
    } finally {
      result.dispose();
      model.dispose();
    }
  });

  it('respects a bound when directly consuming an iterator', async () => {
    const input = Input({shape: [1]});
    const model = new LayersModel({inputs: input, outputs: input});
    const iterator = evaluationIterator();
    let calls = 0;
    const result = await evaluateDataset(model, iterator, {batches: 1},
        () => [scalar(++calls)]);
    if (Array.isArray(result)) {
      result.forEach(value => value.dispose());
      throw new Error('Expected a single evaluation metric.');
    }
    try {
      expect(calls).toBe(1);
      expect(result.arraySync()).toBe(1);
    } finally {
      result.dispose();
      model.dispose();
    }
  });

  it('keeps zero class weights and reports missing classes', async () => {
    const y = tensor1d([0, 1, 0], 'int32');
    try {
      const weights = await standardizeWeights(y, null, {0: 0, 1: 2});
      try {
        expect(weights.dtype).toBe('float32');
        expect(weights.arraySync()).toEqual([0, 2, 0]);
      } finally {
        weights.dispose();
      }
      expect(await fixtureChecks.rejectedErrorMessage(standardizeWeights(y, null, {0: 0}))).toMatch(/class 1 exists in the data but not in classWeight/);
      expect(y.isDisposed).toBe(false);
    } finally {
      y.dispose();
    }
  });
});
