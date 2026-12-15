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
 * Unit Tests for Transformer Decoder.
 */
// Direct Jasmine execution does not load the Layers browser test bootstrap.
// Register the same CPU backend, layer flags, chained ops and gradients.
import '../../../flags_layers';
import '@tensorflow/tfjs-backend-cpu';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/register_all_gradients';
import { Tensor, memory, randomUniform, randomUniformInt, tensor, zeros, zerosLike } from '@tensorflow/tfjs-core';

import { SymbolicTensor } from '../../../engine/topology';
import { input, model } from '../../../exports';
import { expectTensorsClose, requiredTestConfigDict } from '../../../utils/test_utils';
import { Dense } from '../../core';
import { Embedding } from '../../embeddings';
import { Resizing } from '../../preprocessing/image_resizing';
import { sliceUpdate, tensorToArr, tensorArrTo2DArr } from '../utils';

import { TransformerDecoder } from './transformer_decoder';

describe('NLP tensor array contracts', () => {
  it('copies numeric and decoded string values without erasing their types', () => {
    const numbers = tensor([0, -3, 2], [3], 'int32');
    const strings = tensor(['', 'é', '日本語']);
    const empty = tensor([], [0], 'float32');
    const copy = tensorToArr(numbers);
    expect(copy).toEqual([0, -3, 2]);
    copy[0] = 10;
    expect(tensorToArr(numbers)).toEqual([0, -3, 2]);
    expect(tensorArrTo2DArr([numbers, strings, empty]))
        .toEqual([[0, -3, 2], ['', 'é', '日本語'], []]);
    [numbers, strings, empty].forEach(t => t.dispose());
  });
});

describe('TransformerDecoder', () => {
  let originalTimeout: number;

  beforeAll(() => {
    // This test needs more time to finish the async fetch, adjusting
    // jasmine timeout for this test to avoid flakiness. See jasmine
    // documentation for detail:
    // https://jasmine.github.io/2.0/introduction.html#section-42
    originalTimeout = jasmine.DEFAULT_TIMEOUT_INTERVAL;
    jasmine.DEFAULT_TIMEOUT_INTERVAL = 1000000;
  });

  afterAll(() => jasmine.DEFAULT_TIMEOUT_INTERVAL = originalTimeout);

  describe('valid call', () => {
    function testDecoderOnlyCall(
        testcaseName: string, normalizeFirst: boolean) {
      it(`${testcaseName} without cross attention`, () => {
        const decoderInput = randomUniform([4, 6]);
        const decoder = new TransformerDecoder({
          intermediateDim: 4,
          numHeads: 2,
          normalizeFirst,
        });
        expect(() => decoder.apply(decoderInput)).not.toThrow();
      });
    }

    testDecoderOnlyCall('without_norm_first', false);
    testDecoderOnlyCall('with_norm_first', true);
  });

  it('accepts a singleton input list from the graph executor', () => {
    const decoderInput = randomUniform([2, 4, 6]);
    const decoder = new TransformerDecoder({intermediateDim: 4, numHeads: 2});
    const fromList = decoder.apply([decoderInput]) as Tensor;
    const fromTensor = decoder.apply(decoderInput) as Tensor;
    const fromCall = decoder.call([decoderInput], {});
    expect(fromList.shape).toEqual(decoderInput.shape);
    expectTensorsClose(fromList, fromTensor);
    expectTensorsClose(fromCall, fromTensor);
    expect(() => decoder.apply([])).toThrowError(/Expected Tensor length/);
    expect(() => decoder.apply([decoderInput, decoderInput]))
        .toThrowError(/Expected Tensor length/);
    [decoderInput, fromList, fromTensor, fromCall].forEach(t => t.dispose());
  });

  it('invalid call', () => {
    const encoderInput = zeros([4, 6]);
    const decoderInput = zeros([4, 6]);

    // Without cross-attention.
    const decoder = new TransformerDecoder({intermediateDim: 4, numHeads: 2});
    decoder.apply(decoderInput);

    // Should raise ValueError if encoderInput is provided.
    expect(
      () => decoder.apply(decoderInput, {encoderSequence: encoderInput})
    ).toThrow();
  });

  it('error when invalid kernel initializer', () => {
    expect(() => new TransformerDecoder({
      intermediateDim: 4,
      numHeads: 2,
      dropout: 0.5,
      kernelInitializer: 'Invalid',
    })).toThrow();
  });

  it('one training step of transformer without cross attention', async () => {
    const decoderInput = input({shape: [4, 6]});
    const decoder = new TransformerDecoder({intermediateDim: 4, numHeads: 2});
    let outputs = decoder.apply(decoderInput);
    outputs = new Dense({
      units: 10, activation: 'softmax'}).apply(outputs) as SymbolicTensor;
    const tModel = model({inputs: decoderInput, outputs});

    const decoderSequence = randomUniform([2, 4, 6]);
    const label = randomUniformInt([2, 4, 1], 0, 10).asType('float32');

    tModel.compile({loss: 'sparseCategoricalCrossentropy', optimizer: 'adam'});
    const loss = tModel.trainOnBatch(decoderSequence, label);

    expect(await loss).toBeGreaterThan(0);
  });

  it('serialization round trip', () => {
    const testLayer = new TransformerDecoder({intermediateDim: 4, numHeads: 2});

    const config = testLayer.getConfig();
    const restored = TransformerDecoder.fromConfig(TransformerDecoder, config);

    // Initializers don't get serialized with customObjects.
    delete requiredTestConfigDict(
        requiredTestConfigDict(config, 'kernelInitializer'), 'config')['customObjects'];
    delete requiredTestConfigDict(
        requiredTestConfigDict(config, 'biasInitializer'), 'config')['customObjects'];

    expect(restored.getConfig()).toEqual(config);
  });

  it('does not leak memory', () => {
    const decoderInput = randomUniform([4, 6]);
    const decoder = new TransformerDecoder({intermediateDim: 4, numHeads: 2});
    // Initial apply to make sure layer is built.
    decoder.apply(decoderInput);

    const numTensors = memory().numTensors;
    decoder.apply(decoderInput);

    expect(memory().numTensors).toEqual(numTensors + 1);
  });

  it('returns null cache slots when decoding without a cache', () => {
    const layer = new TransformerDecoder({intermediateDim: 4, numHeads: 2});
    const x = randomUniform([2, 4, 6]);
    layer.build(x.shape);
    const [output, selfCache, crossCache] = layer.callAndReturnCaches(x, {});
    const direct = layer.call(x, {});
    const explicit = layer.call(x, {useCausalMask: false});
    expect(selfCache).toBeNull();
    expect(crossCache).toBeNull();
    expectTensorsClose(output, direct);
    expectTensorsClose(output, explicit);
    [x, output, direct, explicit].forEach(t => t.dispose());
  });

  it('cache call is correct', () => {
    const batchSize = 2;
    const seqLen = 5;
    const numHeads = 2;
    const headDim = 4;
    const hiddenDim = numHeads * headDim;

    const layer = new TransformerDecoder({intermediateDim: 4, numHeads});
    const dtype = 'float32';

    const x = randomUniform([batchSize, seqLen, hiddenDim], null, null, dtype);
    const cache = zeros([batchSize, 2, seqLen, numHeads, headDim], dtype);
    const outputs = zerosLike(x);

    layer.build(x.shape);
    const [noLoopOutputs, noLoopCache, crossCache] = layer.callAndReturnCaches(
      x, {selfAttentionCache: cache, selfAttentionCacheUpdateIndex: 0});
    expect(crossCache).toBeNull();
    if (noLoopCache == null) {
      throw new Error('Expected the updated self-attention cache.');
    }
    expect(noLoopCache.shape).toEqual(cache.shape);

    function call(outputs: Tensor, cache: Tensor): [Tensor, Tensor] {
      for (let i = 0; i < seqLen; i++) {
        // Compute the rest tokens.
        const nextInput = x.slice([0, i, 0], [batchSize, 1, hiddenDim]);
        const [nextOutput, nextCache, nextCrossCache] = layer.callAndReturnCaches(
          nextInput,
          {
            selfAttentionCache: cache,
            selfAttentionCacheUpdateIndex: i
          }
        );
        expect(nextCrossCache).toBeNull();
        if (nextCache == null) {
          throw new Error('Expected the updated self-attention cache.');
        }
        outputs = sliceUpdate(outputs, [0, i, 0], nextOutput);
        cache = nextCache;
      }
      return [outputs, cache];
    }
    const [output, outputCache] = call(outputs, cache);

    expectTensorsClose(output, noLoopOutputs);
    expectTensorsClose(outputCache, noLoopCache);
  });

  // TODO(pforderique): Test mask propagation once supported.
});

describe('required symbolic shape coordinates', () => {
  it('retains null dimensions and rejects sparse required coordinates', () => {
    const embedding = new Embedding({inputDim: 8, outputDim: 4, inputLength: 3});
    expect(embedding.computeOutputShape([null, 3])).toEqual([null, 3, 4]);
    const sparse = new Array<number>(2);
    sparse[0] = 2;
    expect(() => embedding.computeOutputShape(sparse))
        .toThrowError(/Missing required element/);
    const resizing = new Resizing({height: 3, width: 5});
    expect(resizing.computeOutputShape([2, 4, null])).toEqual([3, 5, null]);
    expect(() => resizing.computeOutputShape([2, 4]))
        .toThrowError(/Missing required element/);
  });
});
