/**
 * @license
 * Copyright 2023 Google LLC.
 * Licensed under the Apache License, Version 2.0 (the 'License');
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an 'AS IS' BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * =============================================================================
 */

/**
 * Unit Tests for CachedMultiHeadAttention layer.
 */
import { Tensor, linalg, memory, ones, randomUniform, zeros, zerosLike } from '@tensorflow/tfjs-core';

import { inspectTestOwnProperty } from '@tensorflow/tfjs-core/test_util';
import { expectTensorsClose } from '../../../utils/test_utils';
import { sliceUpdate } from '../utils';

import { MultiHeadAttention } from '../multihead_attention';
import { CachedMultiHeadAttention, CachedMultiHeadAttentionOptions } from './cached_multihead_attention';

describe('CachedMultiHeadAttention', () => {
  it('valid call', () => {
    const layer = new CachedMultiHeadAttention({numHeads: 2, keyDim: 4});
    const query = randomUniform([2, 2, 8]);

    expect(() => layer.call(query, {value: query})).not.toThrow();
  });

  it('preserves the omitted and explicit null cache results', () => {
    const layer = new CachedMultiHeadAttention({numHeads: 2, keyDim: 4});
    const query = randomUniform([2, 2, 8]);
    // CG305: This typed regression asserts the public omitted-cache result is exactly undefined.
    //@cg-expect-error
    const omitted: [Tensor, undefined] = layer.callAndReturnCache(query, {value: query});
    const explicit: [Tensor, null] = layer.callAndReturnCache(query, {value: query, cache: null});
    expect(inspectTestOwnProperty(omitted, 1).kind).toBe('undefined');
    expect(inspectTestOwnProperty(explicit, 1).kind).toBe('null');
    expectTensorsClose(omitted[0], explicit[0]);
    // CG305: An explicitly undefined cache is also a valid legacy input and result.
    //@cg-expect-error
    const explicitUndefined: [Tensor, undefined] = layer.callAndReturnCache(query, {value: query, cache: undefined});
    expect(inspectTestOwnProperty(explicitUndefined, 1).kind).toBe('undefined');
    expectTensorsClose(explicitUndefined[0], explicit[0]);
    [query, omitted[0], explicit[0], explicitUndefined[0]].forEach(t => t.dispose());
  });

  it('preserves the base attention-score method and tensor-only call', () => {
    const layer = new CachedMultiHeadAttention({numHeads: 2, keyDim: 4});
    const base: MultiHeadAttention = layer;
    const query = randomUniform([2, 2, 8]);
    const cache = zeros([2, 2, 2, 2, 4]);
    const plain = base.call(query, {value: query});
    // The Python-style flag is not a declared option in this implementation.
    // Supplying it as an extra property must not alter the existing API.
    const [explicitOutput, explicitScores] = base.callAndReturnAttentionScores(
        query, {value: query, key: query, useCausalMask: false});
    for (const returnAttentionScores of [false, true]) {
      const opts = {value: query, cache, return_attention_scores: returnAttentionScores};
      const cachedOnly: Tensor = layer.call(query, opts);
      const cachedResult = layer.callAndReturnCache(query, opts);
      const cachedOutput = cachedResult[0];
      const retainedCache = cachedResult[1];
      expect(retainedCache).toBe(cache);
      expectTensorsClose(cachedOnly, cachedOutput);
      const scoreResult = base.callAndReturnAttentionScores(query, opts);
      const output = scoreResult[0];
      const scores = scoreResult[1];
      expect(scores.shape).toEqual([2, 2, 2, 2]);
      expectTensorsClose(output, plain);
      expectTensorsClose(output, explicitOutput);
      expectTensorsClose(scores, explicitScores);
      [cachedOnly, cachedOutput, output, scores].forEach(t => t.dispose());
    }
    [query, cache, plain, explicitOutput, explicitScores].forEach(t => t.dispose());
  });

  it('handles a dynamically supplied cache without claiming a tensor result', () => {
    const layer = new CachedMultiHeadAttention({numHeads: 2, keyDim: 4});
    const query = ones([2, 2, 8]);
    const cache = zeros([2, 2, 2, 2, 4]);
    function check(options: CachedMultiHeadAttentionOptions,
        expectedKind: 'undefined'|'null'|'value', expectedCache: Tensor|null): Tensor {
      // CG305: Dynamic options retain the three possible cache return states.
      //@cg-expect-error
      const result = layer.callAndReturnCache(query, options);
      expect(inspectTestOwnProperty(result, 1).kind).toBe(expectedKind);
      expect(result[1] ?? null).toBe(expectedCache);
      return result[0];
    }
    const first = check({value: query}, 'undefined', null);
    const second = check({value: query, cache: null}, 'null', null);
    const third = check({value: query, cache}, 'value', cache);
    expectTensorsClose(first, second);
    [query, cache, first, second, third].forEach(t => t.dispose());
  });

  it('cache call is correct', () => {
    const batchSize = 2;
    const seqLen = 5;
    const numHeads = 2;
    const keyDim = 4;
    const hiddenDim = numHeads * keyDim;
    const inputShape = [batchSize, seqLen, hiddenDim];

    const x = randomUniform(inputShape);
    const inputCache = zeros([batchSize, 2, seqLen, numHeads, keyDim]);
    // Use a causal mask.
    const mask = linalg.bandPart(ones([seqLen, seqLen]), -1, 0);
    const outputs = zerosLike(x);

    const layer = new CachedMultiHeadAttention({numHeads, keyDim});
    const [noLoopOutputs, noLoopCache] = layer.callAndReturnCache(
      x,
      {
        value: x,
        cache: inputCache,
        cacheUpdateIndex: 0,
        attentionMask: mask
      }
    );

    function call(outputs: Tensor, cache: Tensor): [Tensor, Tensor] {
      for (let i = 0; i < seqLen; i++) {
        // Compute the rest tokens.
        const nextInput = x.slice([0, i, 0], [batchSize, 1, hiddenDim]);
        const nextMask = mask.slice([i, 0], [1, seqLen]);
        const [nextOutput, nextCache] = layer.callAndReturnCache(
          nextInput,
          {
            value: nextInput,
            cache,
            cacheUpdateIndex: i,
            attentionMask: nextMask,
          }
        );
        outputs = sliceUpdate(outputs, [0, i, 0], nextOutput);
        cache = nextCache;
      }
      return [outputs, cache];
    }
    const [output, outputCache] = call(outputs, inputCache);

    expectTensorsClose(output, noLoopOutputs);
    expectTensorsClose(outputCache, noLoopCache);
  });

  it('preserves the static cache and rejects an update without a cache', () => {
    const layer = new CachedMultiHeadAttention({numHeads: 2, keyDim: 4});
    const query = ones([2, 2, 8]);
    const cache = zeros([2, 2, 2, 2, 4]);
    const [first, firstCache] = layer.callAndReturnCache(
        query, {value: query, cache});
    const [second, secondCache] = layer.callAndReturnCache(
        query, {value: zerosLike(query), cache, cacheUpdateIndex: null});
    expect(firstCache).toBe(cache);
    expect(secondCache).toBe(cache);
    expectTensorsClose(first, second);
    // CG305: This negative test exercises the omitted-cache overload.
    //@cg-expect-error
    expect(() => layer.callAndReturnCache(query, {
      value: query, cacheUpdateIndex: 0
    })).toThrowError(/`cacheUpdateIndex` should not be set.*Received: cache=undefined, cacheUpdateIndex=0/);
    expect(() => layer.callAndReturnCache(query, {
      value: query, cache: null, cacheUpdateIndex: 0
    })).toThrowError(/Received: cache=null, cacheUpdateIndex=0/);
  });

  it('does not leak memory', () => {
    const layer = new CachedMultiHeadAttention({numHeads: 2, keyDim: 2});
    const query = ones([1, 4, 8]);
    // Initial call that builds sublayers and necessary tensors.
    layer.call(query, {value: query});

    const numTensors = memory().numTensors;
    layer.call(query, {value: query});

    expect(memory().numTensors).toEqual(numTensors + 1);
  });
  // TODO(pforderique): Test serialization.
});
