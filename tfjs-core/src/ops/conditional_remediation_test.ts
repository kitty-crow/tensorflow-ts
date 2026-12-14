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

import {nonMaxSuppressionV3Impl, nonMaxSuppressionV4Impl, nonMaxSuppressionV5Impl} from '../backends/non_max_suppression_impl';
import {TensorInfo} from '../tensor_info';
import {Tensor} from '../tensor';
import {checkedNmsResultPair, disposeConvertedNmsInputs, nonMaxSuppSanityCheck, readNonMaxSuppressionInputs} from './nonmax_util';
import {nextFrame} from '../browser_util';
import {Rank} from '../types';
import {gaussianBuffer} from './gaussian_buffer';
import {MPRandGauss, RandGamma, UniformRandom} from './rand_util';
import {getEinsumPermutation} from '../backends/einsum_util';
import {Environment} from '../environment';
import {tensorToString} from '../tensor_format';
import {assertArrayLength} from '../util_base';
import {sequentialConvolutionTestInputs, requiredTestElement, requiredTestEntry, rejectedErrorMessage, testFailureDescription} from '../test_util';

import {prepareSplitSize, splitTensorInfo} from './split_util';
import {validateBincountInputs} from './bincount_util';
import {checkPadOnDimRoundingMode, reshapeForBatchMatMul, validatePool3DRankAndFormat} from './conv_util';

describe('conditional branch regression coverage', () => {
  const input: TensorInfo = {dataId: {}, shape: [2, 6], dtype: 'float32'};

  it('supports equal numeric splits on the selected axis', () => {
    expect(prepareSplitSize(input, 3, 1)).toEqual([2, 2, 2]);
    expect(() => prepareSplitSize(input, 4, 1)).toThrowError(
        'Number of splits must evenly divide the axis.');
  });
  it('preserves inferred split size and array identity', () => {
    const sizes = [2, -1, 1];
    expect(prepareSplitSize(input, sizes, 1)).toBe(sizes);
    expect(sizes).toEqual([2, 3, 1]);
  });
  it('rejects multiple inferred splits or mismatched totals', () => {
    expect(() => prepareSplitSize(input, [-1, -1], 1)).toThrowError();
    expect(() => prepareSplitSize(input, [1, 2], 1)).toThrowError();
  });
  it('checks padding only when a rounding mode is specified', () => {
    expect(() => checkPadOnDimRoundingMode('conv', 'same')).not.toThrow();
    expect(() => checkPadOnDimRoundingMode('conv', 'same', 'ceil'))
        .toThrowError();
    expect(() => checkPadOnDimRoundingMode('conv', 2, 'floor')).not.toThrow();
    expect(() => checkPadOnDimRoundingMode('conv', 0.5, 'floor'))
        .toThrowError();
  });
});


describe('checked split dimensions', () => {
  it('preserves a zero-sized axis and rejects missing dimensions', () => {
    const empty: TensorInfo = {dataId: {}, shape: [0, 3], dtype: 'float32'};
    expect(prepareSplitSize(empty, 2, 0)).toEqual([0, 0]);
    expect(() => prepareSplitSize(empty, 2, 2)).toThrowError(/Missing dimension/);
  });
});

describe('typed numeric and tensor test fixtures', () => {
  it('generates independent sequential arrays including empty inputs', () => {
    const result = sequentialConvolutionTestInputs(3, 2);
    expect(result.input).toEqual([1, 2, 3]);
    expect(result.filter).toEqual([1, 2]);
    result.input[0] = 9;
    expect(result.filter).toEqual([1, 2]);
    expect(sequentialConvolutionTestInputs(0, 0)).toEqual(
        {input: [], filter: []});
  });

  it('retains zero and rejects missing output entries', () => {
    expect(requiredTestElement([0], 0)).toBe(0);
    expect(requiredTestEntry({value: 0}, 'value')).toBe(0);
    expect(() => requiredTestElement([], 0)).toThrowError(/Missing/);
    expect(() => requiredTestEntry({value: 0}, 'missing')).toThrowError(/Missing/);
  });
});


describe('channel split contract', () => {
  it('requires exactly three populated channels without changing their identity', () => {
    const channels = [{id: 1}, {id: 2}, {id: 3}];
    assertArrayLength(channels, 3);
    const [r, g, b] = channels;
    expect([r.id, g.id, b.id]).toEqual([1, 2, 3]);
    expect(() => assertArrayLength([{id: 1}], 3)).toThrowError();
  });
});

describe('tensor formatting storage contracts', () => {
  it('preserves scalar, empty, padded and abbreviated formatting', () => {
    expect(tensorToString(new Float32Array([2]), [], 'float32', false))
        .toBe('Tensor\n    2');
    expect(tensorToString(new Float32Array(0), [0], 'float32', false))
        .toBe('Tensor\n    []');
    expect(tensorToString(new Uint8Array([0]), [], 'bool', false))
        .toBe('Tensor\n    false');
    expect(tensorToString(new Float32Array([1, 2, 30, 4]), [2, 2], 'float32', false))
        .toBe('Tensor\n    [[1 , 2],\n     [30, 4]]');
    expect(tensorToString(Float32Array.from(new Float32Array(21), (_, i) => i), [21], 'float32', false))
        .toBe('Tensor\n    [0, 1, 2, ..., 18, 19, 20]');
  });
  it('preserves complex component ordering and rejects incomplete components', () => {
    expect(tensorToString(new Float32Array([1, 2, 3, 4]), [2], 'complex64', false))
        .toBe('Tensor\n    [1 + 2j, 3 + 4j]');
    expect(() => tensorToString(new Float32Array([1]), [1], 'complex64', false))
        .toThrowError(/Missing tensor format entry/);
  });
});

describe('optional batched matmul operands', () => {
  it('preserves unchanged operands and tracks acquired references', () => {
    const intermediates: TensorInfo[] = [];
    const reshapeInput = jasmine.createSpy('reshapeInput').and.callFake(
        (input: TensorInfo, shape: number[]): TensorInfo => ({...input, shape}));
    const unchanged: TensorInfo = {dataId: {}, shape: [3], dtype: 'float32'};
    expect(reshapeForBatchMatMul(null, true, reshapeInput, intermediates))
        .toBeNull();
    expect(reshapeForBatchMatMul(unchanged, true, reshapeInput, intermediates))
        .toBe(unchanged);
    expect(reshapeInput).not.toHaveBeenCalled();
    expect(intermediates.length).toBe(0);
    const nchw = reshapeForBatchMatMul(
        unchanged, false, reshapeInput, intermediates);
    expect(nchw.shape).toEqual([3, 1]);
    const input: TensorInfo = {dataId: {}, shape: [2, 3, 4], dtype: 'float32'};
    const nhwc = reshapeForBatchMatMul(input, true, reshapeInput, intermediates);
    expect(nhwc.shape).toEqual([6, 4]);
    expect(nhwc.dataId).toBe(input.dataId);
    expect(intermediates).toEqual([nchw, nhwc]);
    expect(input.shape).toEqual([2, 3, 4]);
  });
});

describe('test failure descriptions', () => {
  it('prefers the stack, then message, then the string representation', () => {
    expect(testFailureDescription({stack: 'stack', message: 'message'})).toBe('stack');
    expect(testFailureDescription({stack: 7, message: 'message'})).toBe('message');
    expect(testFailureDescription(null)).toBe('null');
    expect(testFailureDescription('failure')).toBe('failure');
  });
});

describe('checked permutation and environment entries', () => {
  it('retains zero axes and identifies unassigned einsum dimensions', () => {
    expect(getEinsumPermutation(4, [2, 0]))
        .toEqual({permutationIndices: [1, 0], expandDims: [1, 3]});
  });

  it('retains cached falsy flag values and registered set hooks', async () => {
    const environment = new Environment({});
    const hook = jasmine.createSpy('setHook');
    environment.registerFlag('CHECKED_FLAG', () => 0, hook);
    expect(environment.get('CHECKED_FLAG')).toBe(0);
    expect(await environment.getAsync('CHECKED_FLAG')).toBe(0);
    environment.set('CHECKED_FLAG', false);
    expect(environment.get('CHECKED_FLAG')).toBe(false);
    expect(hook).toHaveBeenCalledWith(false);
    expect(() => environment.set('MISSING_FLAG', true)).toThrowError(
        /has not been registered/);
  });
});

describe('awaited rejection contracts', () => {
  it('checks the actual Error message and rejects unexpected fulfilment', async () => {
    expect(await rejectedErrorMessage(Promise.reject(new Error('test error')))).toBe('test error');
    // CG305: Jasmine verifies rejection when the promise unexpectedly resolves.
    //@cg-expect-error
    await expectAsync(rejectedErrorMessage(Promise.resolve(1))).toBeRejectedWithError('Expected promise to reject.');
    // CG305: Jasmine verifies rejection when the reason is not an Error.
    //@cg-expect-error
    await expectAsync(rejectedErrorMessage(Promise.reject('not an Error'))).toBeRejectedWithError('Expected an Error rejection.');
  });
});

describe('typed scheduling and Gaussian sampling', () => {
  it('resolves nextFrame without returning a scheduling handle', async () => {
    expect(await nextFrame()).toBeUndefined();
  });

  it('fills float and integer buffers in generator order', () => {
    let samples = 0;
    const generator = {nextValue: () => ++samples + 0.5};
    const floats = gaussianBuffer<Rank.R1>([3], 'float32', generator);
    expect(Array.from(floats.values)).toEqual([1.5, 2.5, 3.5]);
    const ints = gaussianBuffer<Rank.R1>([2], 'int32', generator);
    expect(Array.from(ints.values)).toEqual([4, 5]);
    expect(gaussianBuffer<Rank.R1>([0], 'float32', generator).values.length)
        .toBe(0);
    expect(samples).toBe(5);
  });
});

describe('versioned non-maximum suppression result contracts', () => {
  const boxes = new Float32Array([0, 0, 1, 1, 0, 0, 1, 1]);
  const scores = new Float32Array([0.75, 0.5]);

  it('exposes only the result keys required by each version', () => {
    expect(nonMaxSuppressionV3Impl(boxes, scores, 2, 0.5, 0))
        .toEqual({selectedIndices: [0]});
    expect(nonMaxSuppressionV4Impl(boxes, scores, 2, 0.5, 0, true))
        .toEqual({selectedIndices: [0, 0], validOutputs: 1});
    expect(nonMaxSuppressionV4Impl(boxes, scores, 2, 0.5, 0, false))
        .toEqual({selectedIndices: [0], validOutputs: 1});
    expect(nonMaxSuppressionV5Impl(boxes, scores, 2, 0.5, 0, 0))
        .toEqual({selectedIndices: [0], selectedScores: [0.75]});
  });

  it('returns a present empty score array or zero count for empty selections', () => {
    expect(nonMaxSuppressionV4Impl(boxes, scores, 2, 0.5, 1, true))
        .toEqual({selectedIndices: [0, 0], validOutputs: 0});
    expect(nonMaxSuppressionV5Impl(boxes, scores, 2, 0.5, 1, 0))
        .toEqual({selectedIndices: [], selectedScores: []});
  });
});


describe('3D pooling rank and layout validation', () => {
  it('preserves the rank-first error order and operation names', () => {
    expect(() => validatePool3DRankAndFormat('avgPool3d', 3, 'NCDHW'))
        .toThrowError('Error in avgPool3d: x must be rank 5 but got rank 3.');
    expect(() => validatePool3DRankAndFormat('maxPool3d', 5, 'NCDHW'))
        .toThrowError('Error in maxPool3d: Only NDHWC is currently supported, but got dataFormat of NCDHW');
    expect(() => validatePool3DRankAndFormat('avgPool3d', 5, 'NDHWC')).not.toThrow();
    expect(() => validatePool3DRankAndFormat('maxPool3d', 5, 'NDHWC')).not.toThrow();
  });
});


describe('random sampler state defaults', () => {
  it('retains the default floating-point and non-truncated sampling paths', () => {
    spyOn(Math, 'random').and.returnValue(0.42);
    const implicit = new MPRandGauss(0, 1);
    const explicit = new MPRandGauss(0, 1, 'float32', false, 0.42);
    const uniform = new UniformRandom();
    const seededUniform = new UniformRandom(0, 1, 'float32', 0.42);
    for (let i = 0; i < 8; i++) {
      expect(implicit.nextValue()).toBe(explicit.nextValue());
      expect(uniform.nextValue()).toBe(seededUniform.nextValue());
    }
  });

  it('retains truncation, integer rounding and seed-zero uniform sampling', () => {
    const truncated = new MPRandGauss(3, 2, 'float32', true, 42);
    const gamma = new RandGamma(2, 1, 'int32', 42);
    const uniform = new UniformRandom(0, 4, 'int32', 0);
    const sameUniform = new UniformRandom(0, 4, 'int32', '0');
    for (let i = 0; i < 16; i++) {
      const sample = truncated.nextValue();
      expect(sample).toBeGreaterThanOrEqual(-1);
      expect(sample).toBeLessThanOrEqual(7);
      expect(Number.isInteger(gamma.nextValue())).toBe(true);
      expect(uniform.nextValue()).toBe(sameUniform.nextValue());
    }
  });
});


describe('async NMS operand contracts', () => {
  it('starts both reads and preserves boxes/scores order', async () => {
    const boxes = new Tensor<Rank.R2>([1, 4], 'float32', {}, 101);
    const scores = new Tensor<Rank.R1>([1], 'float32', {}, 102);
    const boxValues = new Float32Array([0, 0, 1, 1]);
    const scoreValues = new Float32Array([0.5]);
    const readBoxes = spyOn(boxes, 'data').and.returnValue(Promise.resolve(boxValues));
    const readScores = spyOn(scores, 'data').and.returnValue(Promise.resolve(scoreValues));
    const pending = readNonMaxSuppressionInputs(boxes, scores);
    expect(readBoxes).toHaveBeenCalledTimes(1);
    expect(readScores).toHaveBeenCalledTimes(1);
    expect(await pending).toEqual([boxValues, scoreValues]);
    expect(nonMaxSuppSanityCheck(boxes, scores, 3, 0.5, 0)).toEqual({
      maxOutputSize: 1, iouThreshold: 0.5, scoreThreshold: 0, softNmsSigma: 0
    });
    expect(nonMaxSuppSanityCheck(boxes, scores, 3, 0.5, 0, 0.25).softNmsSigma)
        .toBe(0.25);
  });
});

describe('shared backend split dispatch', () => {
  it('preserves negative-axis normalisation, inferred sizes and slice order', () => {
    const input: TensorInfo = {dataId: {}, shape: [2, 5], dtype: 'float32'};
    const sizes = [2, 0, -1];
    const starts: number[][] = [];
    const shapes: number[][] = [];
    const results = splitTensorInfo(input, {axis: -1, numOrSizeSplits: sizes},
        (begin, size) => {
          starts.push(begin.slice());
          shapes.push(size);
          return {dataId: input.dataId, shape: size, dtype: input.dtype};
        });
    expect(starts).toEqual([[0, 0], [0, 2], [0, 2]]);
    expect(shapes).toEqual([[2, 2], [2, 0], [2, 3]]);
    expect(results.map(t => t.shape)).toEqual(shapes);
    expect(results.every(t => t.dataId === input.dataId)).toBe(true);
    expect(sizes).toEqual([2, 0, 3]);
    expect(input.shape).toEqual([2, 5]);
  });

  it('rejects empty and mismatched split lists before dispatch', () => {
    const input: TensorInfo = {dataId: {}, shape: [0], dtype: 'float32'};
    let calls = 0;
    const dispatch = (): TensorInfo => {
      calls++;
      return input;
    };
    // The existing prepareSplitSize contract rejects an empty array.
    expect(() => splitTensorInfo(input, {axis: 0, numOrSizeSplits: []}, dispatch))
        .toThrowError(TypeError);
    expect(() => splitTensorInfo(input, {axis: 0, numOrSizeSplits: [1]}, dispatch))
        .toThrowError('The sum of sizes must match the size of the axis dimension.');
    expect(calls).toBe(0);
  });

  it('dispatches a valid zero-length split on an empty axis', () => {
    const input: TensorInfo = {dataId: {}, shape: [0], dtype: 'float32'};
    const dispatch = jasmine.createSpy('dispatchSlice').and.returnValue(input);
    const sizes = [0];
    expect(splitTensorInfo(input, {axis: 0, numOrSizeSplits: sizes}, dispatch))
        .toEqual([input]);
    expect(dispatch).toHaveBeenCalledOnceWith([0], [0]);
    expect(sizes).toEqual([0]);
  });
});

describe('shared bincount input validation', () => {
  const x = new Tensor<Rank.R1>([2], 'int32', {}, 201);
  const emptyWeights = new Tensor<Rank.R1>([0], 'float32', {}, 202);
  const mismatched = new Tensor<Rank.R1>([1], 'float32', {}, 203);
  const rankThree = new Tensor<Rank.R3>([1, 1, 2], 'int32', {}, 204);
  const nonInteger = new Tensor<Rank.R1>([2], 'float32', {}, 205);

  it('preserves empty weights, zero size and the distinct rank policies', () => {
    expect(() => validateBincountInputs('bincount', x, emptyWeights, 0)).not.toThrow();
    expect(() => validateBincountInputs('denseBincount', x, emptyWeights, 0)).not.toThrow();
    expect(() => validateBincountInputs('bincount', rankThree, emptyWeights, 2)).not.toThrow();
    expect(() => validateBincountInputs('denseBincount', rankThree, emptyWeights, -1))
        .toThrowError('Error in denseBincount: input must be at most rank 2, but got rank 3.');
  });

  it('preserves dtype, size and weight error precedence and exact messages', () => {
    expect(() => validateBincountInputs('bincount', nonInteger, mismatched, -1))
        .toThrowError('Error in bincount: input dtype must be int32, but got float32');
    expect(() => validateBincountInputs('denseBincount', x, mismatched, -1))
        .toThrowError('size must be non-negative, but got -1.');
    expect(() => validateBincountInputs('bincount', x, mismatched, 2))
        .toThrowError('Error in bincount: weights must have the same size as input or0-length, but got input shape: 2, weights shape: 1.');
    expect(() => validateBincountInputs('denseBincount', x, mismatched, 2))
        .toThrowError('Error in denseBincount: weights must have the same shape as x or 0-length, but got x shape: 2, weights shape: 1.');
  });
});


describe('shared NMS result and ownership contracts', () => {
  it('preserves native result identity and rejects incorrect arity', () => {
    const indices = new Tensor<Rank.R1>([1], 'int32', {}, 201);
    const scores = new Tensor<Rank.R1>([1], 'float32', {}, 202);
    const pair: [Tensor, Tensor] = [indices, scores];
    expect(checkedNmsResultPair(pair)).toBe(pair);
    expect(checkedNmsResultPair(pair)).toEqual([indices, scores]);
    expect(() => checkedNmsResultPair([indices])).toThrowError(
        'Expected an array with exactly 2 elements.');
  });

  it('releases only converted operands in box-then-score order', () => {
    const boxes = new Tensor<Rank.R2>([1, 4], 'float32', {}, 203);
    const scores = new Tensor<Rank.R1>([1], 'float32', {}, 204);
    const order: string[] = [];
    const disposeBoxes = spyOn(boxes, 'dispose').and.callFake(() => {order.push('boxes');});
    const disposeScores = spyOn(scores, 'dispose').and.callFake(() => {order.push('scores');});
    disposeConvertedNmsInputs(boxes, scores, boxes, scores);
    expect(disposeBoxes).not.toHaveBeenCalled();
    expect(disposeScores).not.toHaveBeenCalled();
    disposeConvertedNmsInputs(boxes, [0.5], boxes, scores);
    expect(order).toEqual(['scores']);
    order.length = 0;
    disposeConvertedNmsInputs([[0, 0, 1, 1]], [0.5], boxes, scores);
    expect(order).toEqual(['boxes', 'scores']);
  });
});
