/**
 * @license
 * Copyright 2022 CodeSmith LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import { describeMathCPUAndGPU, expectTensorsClose} from '../../utils/test_utils';
import { Tensor, tensor} from '@tensorflow/tfjs-core';
import { CategoryEncoding } from './category_encoding';

describeMathCPUAndGPU('Category Encoding', () => {

   it('Calculates correct output for Count outputMode rank 0', () => {
    const categoryData = tensor(0);
    const expectedOutput = tensor([1,0,0,0]);
    const numTokens = 4;
    const encodingLayer = new CategoryEncoding({numTokens,
                                outputMode: 'count'});
    const computedOutput = encodingLayer.
                          apply(categoryData) as Tensor;

    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output for Count outputMode rank 1 (weights)', () => {
    const categoryData = tensor([1, 2, 3, 3, 0]);
    const weightData = tensor([1, 2, 3, 1, 7]);
    const numTokens = 6;
    const expectedOutput = tensor([7, 1, 2, 4, 0, 0]);
    const encodingLayer = new CategoryEncoding({numTokens,
                                            outputMode: 'count'});

    const computedOutput = encodingLayer.apply(categoryData,
                      {countWeights: weightData}) as Tensor;

    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('accepts a single tensor in a list and a typed weight array', () => {
    const categoryData = tensor([0, 1, 1], [3], 'int32');
    const weightData = tensor([2, 3, 4]);
    const layer = new CategoryEncoding({numTokens: 3, outputMode: 'count'});
    const expected = tensor([2, 7, 0]);
    expectTensorsClose(layer.apply(categoryData, {countWeights: [weightData]}) as Tensor, expected);
    expectTensorsClose(layer.apply(categoryData, {countWeights: new Float32Array([2, 3, 4])}) as Tensor, expected);
    expect(() => layer.apply(categoryData, {countWeights: []})).toThrowError(/Expected Tensor length/);
    expect(() => layer.apply(categoryData, {countWeights: {}})).toThrowError(/Tensor or TensorLike/);
  });

  it('distinguishes omitted, null and supplied count weights', () => {
    const input = tensor([0, 1, 1], [3], 'int32');
    const weights = tensor([2, 0, 4]);
    const layer = new CategoryEncoding({numTokens: 3, outputMode: 'count'});
    const unweighted = layer.apply(input) as Tensor;
    const weighted = layer.apply(input, {countWeights: weights}) as Tensor;
    const expectedUnweighted = tensor([1, 2, 0]);
    const expectedWeighted = tensor([2, 4, 0]);
    expectTensorsClose(unweighted, expectedUnweighted);
    expectTensorsClose(weighted, expectedWeighted);
    expect(() => layer.apply(input, {countWeights: null})).toThrowError(
        /Argument 'weights' passed to 'denseBincount' must be a Tensor or TensorLike, but got 'null'/);
    const wrongSize = tensor([2, 3]);
    expect(() => layer.apply(input, {countWeights: wrongSize})).toThrowError(
        /weights must have the same shape as x or 0-length/);
    [input, weights, wrongSize, unweighted, weighted, expectedUnweighted,
      expectedWeighted].forEach(t => t.dispose());
  });

  it('uses one weight getter result for validation and encoding', () => {
    const input = tensor([0, 1, 1], [3], 'int32');
    const weights = tensor([2, 3, 4]);
    const layer = new CategoryEncoding({numTokens: 3, outputMode: 'count'});
    let reads = 0;
    const options = {
      get countWeights(): Tensor|null {
        reads++;
        return reads === 1 ? weights : null;
      }
    };
    const output = layer.call(input, options) as Tensor;
    const expected = tensor([2, 7, 0]);
    expectTensorsClose(output, expected);
    expect(reads).toBe(1);

    const binaryLayer = new CategoryEncoding({numTokens: 3});
    reads = 0;
    expect(() => binaryLayer.call(input, options)).toThrowError(
        /countWeights is not used when outputMode !== count/);
    expect(reads).toBe(1);
    [input, weights, output, expected].forEach(t => t.dispose());
  });

  it('computes shapes without mutating input metadata', () => {
    const count = new CategoryEncoding({numTokens: 3, outputMode: 'count'});
    const oneHot = new CategoryEncoding({numTokens: 3, outputMode: 'oneHot'});
    const integer = new CategoryEncoding({numTokens: 3, outputMode: 'int'});
    const shape = [2, 4];
    const singleton = [2, 1];
    expect(count.computeOutputShape(shape)).toEqual([2, 3]);
    expect(oneHot.computeOutputShape(singleton)).toEqual([2, 3]);
    expect(oneHot.computeOutputShape([4])).toEqual([4, 3]);
    expect(count.computeOutputShape([])).toEqual([3]);
    expect(integer.computeOutputShape([])).toEqual([]);
    expect(integer.computeOutputShape(shape)).toEqual([2, 4]);
    expect(shape).toEqual([2, 4]);
    expect(singleton).toEqual([2, 1]);
  });

  it('Calculates correct output for Count outputMode rank 2', () => {
    const categoryData   = tensor([[1, 2, 3, 1], [0, 3, 1, 0]]);
    const expectedOutput = tensor([[0, 2, 1, 1, 0, 0], [2, 1, 0, 1, 0, 0]]);
    const numTokens = 6;
    const encodingLayer = new CategoryEncoding({numTokens,
                                            outputMode: 'count'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output for oneHot outputMode rank 0', () => {
    const categoryData = tensor(3);
    const expectedOutput = tensor([0, 0, 0, 1]);
    const numTokens = 4;
    const encodingLayer = new CategoryEncoding({numTokens,
                                          outputMode: 'oneHot'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output and shape for oneHot outputMode rank 1', () => {
    const categoryData   = tensor([3, 2, 0, 1]);
    const expectedOutput = tensor([[0, 0, 0, 1],
                                   [0, 0, 1, 0],
                                   [1, 0, 0, 0],
                                   [0, 1, 0, 0]]);
    const numTokens = 4;
    const encodingLayer = new CategoryEncoding({numTokens,
                                          outputMode: 'oneHot'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output and shape for oneHot outputMode rank 2', () => {
    const categoryData   = tensor([[3], [2], [0], [1]]);
    const expectedOutput = tensor([[0, 0, 0, 1],
                                   [0, 0, 1, 0],
                                   [1, 0, 0, 0],
                                   [0, 1, 0, 0]]);
    const numTokens = 4;
    const encodingLayer = new CategoryEncoding({numTokens,
                                          outputMode: 'oneHot'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output for multiHot outputMode rank 0', () => {
    const categoryData = tensor(3);
    const expectedOutput = tensor([0, 0, 0, 1, 0, 0]);
    const numTokens = 6;
    const encodingLayer = new CategoryEncoding({numTokens,
                                outputMode: 'multiHot'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output for multiHot outputMode rank 1', () => {
    const categoryData   = tensor([3, 2, 0, 1]);
    const expectedOutput = tensor([1, 1, 1, 1, 0, 0]);
    const numTokens = 6;
    const encodingLayer = new CategoryEncoding({numTokens,
                                        outputMode: 'multiHot'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('Calculates correct output for multiHot outputMode rank 2', () => {
    const categoryData   = tensor([[0, 1], [0, 0], [1, 2], [3, 1]]);
    const expectedOutput = tensor([[1, 1, 0, 0],
                                   [1, 0, 0, 0],
                                   [0, 1, 1, 0],
                                   [0, 1, 0, 1]]);
    const numTokens = 4;
    const encodingLayer = new CategoryEncoding({numTokens,
                                        outputMode: 'multiHot'});
    const computedOutput = encodingLayer.apply(categoryData) as Tensor;
    expectTensorsClose(computedOutput, expectedOutput);
  });

  it('rejects count weights in non-count modes', () => {
    const categoryData = tensor([0, 1], [2], 'int32');
    const countWeights = tensor([1, 2]);
    const layer = new CategoryEncoding({numTokens: 3, outputMode: 'multiHot'});
    expect(() => layer.apply(categoryData, {countWeights}))
        .toThrowError(/countWeights is not used when outputMode !== count/);
    expect(() => layer.apply(categoryData, {countWeights: null}))
        .toThrowError(/countWeights is not used when outputMode !== count/);
  });

  it('Raises Value Error if input Tensor has Rank > 2', () =>{
    const categoryData = tensor([[[1], [2]], [[3], [4]]]);
    const numTokens = 6;
    const encodingLayer = new CategoryEncoding({numTokens,
                                        outputMode: 'multiHot'});
    expect(() => encodingLayer.apply(categoryData))
    .toThrowError(`When outputMode is not int, maximum output rank is 2`
    + ` Received outputMode ${'multiHot'} and input shape ${categoryData.shape}`
    + ` which would result in output rank ${categoryData.rank}.`);
  });

  it('Raises Value Error if max input value !<= numTokens', () => {
    const categoryData   = tensor([7, 2, 0, 1]);
    const numTokens = 3;
    const encodingLayer = new CategoryEncoding({numTokens,
                                        outputMode: 'multiHot'});
    expect(() => encodingLayer.apply(categoryData))
    .toThrowError('Input values must be between 0 < values <= numTokens'
      + ` with numTokens=${numTokens}`);
  });

  it('Raises Value Error if min input value < 0', () => {
    const categoryData   = tensor([7, 2, -1, 1]);
    const numTokens = 3;
    const encodingLayer = new CategoryEncoding({numTokens,
                                        outputMode: 'multiHot'});
    expect(() => encodingLayer.apply(categoryData))
    .toThrowError(`Input values must be between 0 < values <= numTokens`
      + ` with numTokens=${numTokens}`);
  });
});
