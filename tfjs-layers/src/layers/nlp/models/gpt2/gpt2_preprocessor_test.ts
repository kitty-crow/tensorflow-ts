/**
 * @license
 * Copyright 2023 Google LLC.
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

/**
 * Unit Tests for GPT2Preprocessor.
 */

// Direct Jasmine execution does not load the Layers browser test bootstrap.
// Register the same CPU backend, layer flags, chained ops and gradients.
import '../../../../flags_layers';
import '@tensorflow/tfjs-backend-cpu';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/register_all_gradients';
import { NamedTensorMap, Tensor, memory, tensor, tensor2d } from '@tensorflow/tfjs-core';

import { GPT2Preprocessor } from './gpt2_preprocessor';
import { GPT2Tokenizer } from './gpt2_tokenizer';
import {matchAll} from '../../match_all_polyfill';
import { expectTensorsClose, requiredTestConfigDict, requiredTestEntry } from '../../../../utils/test_utils';

describe('GPT2Preprocessor', () => {
  let vocabulary: Map<string, number>;
  let merges: string[];
  let preprocessor: GPT2Preprocessor;

  beforeEach(() => {
    vocabulary = new Map([
      ['!', 0],
      ['air', 1],
      ['Ġair', 2],
      ['plane', 3],
      ['Ġat', 4],
      ['port', 5],
      ['<|endoftext|>', 6],
    ]);

    merges = ['Ġ a', 'Ġ t', 'Ġ i', 'Ġ b', 'a i', 'p l', 'n e'].concat(
      ['Ġa t', 'p o', 'r t', 'Ġt h', 'ai r', 'pl a', 'po rt'],
      ['Ġai r', 'Ġa i', 'pla ne']
    );
    preprocessor = new GPT2Preprocessor({
      tokenizer: new GPT2Tokenizer({vocabulary, merges}),
      sequenceLength: 8
    });
  });

  it('preserves a zero special-token id and rejects an absent special token', () => {
    const zeroVocabulary = new Map(vocabulary);
    zeroVocabulary.set('!', 6);
    zeroVocabulary.set('<|endoftext|>', 0);
    const zeroTokenizer = new GPT2Tokenizer({vocabulary: zeroVocabulary, merges});
    expect(zeroTokenizer.startTokenId).toBe(0);
    expect(zeroTokenizer.endTokenId).toBe(0);
    expect(zeroTokenizer.padTokenId).toBe(0);
    const missingVocabulary = new Map(vocabulary);
    missingVocabulary.delete('<|endoftext|>');
    expect(() => new GPT2Tokenizer({vocabulary: missingVocabulary, merges}))
        .toThrowError(/Cannot find token/);
  });

  it('tokenize', () => {
    const inputData = tensor(['airplane at airport']);

    const output =
      preprocessor.callAndPackArgs(inputData, {}) as NamedTensorMap;

    expectTensorsClose(requiredTestEntry(output, 'tokenIds'), tensor2d([[6, 1, 3, 4, 2, 5, 6, 0]]));
    expectTensorsClose(
      requiredTestEntry(output, 'paddingMask'), tensor2d([[1, 1, 1, 1, 1, 1, 1, 0]], [1, 8], 'bool'));
  });

  it('accepts one input segment and rejects empty or multiple segments', () => {
    const inputData = tensor(['airplane at airport']);
    const scalarInput = preprocessor.callAndPackArgs(inputData, {});
    const arrayInput = preprocessor.callAndPackArgs([inputData], {});
    if (Array.isArray(scalarInput) || Array.isArray(arrayInput)) {
      throw new Error('Expected packed tensor maps.');
    }
    expect(requiredTestEntry(arrayInput, 'tokenIds') instanceof Tensor)
        .toBeTrue();
    expect(requiredTestEntry(arrayInput, 'paddingMask') instanceof Tensor)
        .toBeTrue();
    expectTensorsClose(requiredTestEntry(arrayInput, 'tokenIds'), requiredTestEntry(scalarInput, 'tokenIds'));
    expectTensorsClose(requiredTestEntry(arrayInput, 'paddingMask'), requiredTestEntry(scalarInput, 'paddingMask'));
    expect(() => preprocessor.callAndPackArgs(new Array<Tensor>(1), {}))
        .toThrowError(/Missing required element at index 0/);
    expect(() => preprocessor.callAndPackArgs([], {}))
        .toThrowError(/one segment, but received 0/);
    expect(() => preprocessor.callAndPackArgs([inputData, inputData], {}))
        .toThrowError(/one segment, but received 2/);
  });

  it('no start end token', () => {
    const inputData = tensor(Array<string>(4).fill('airplane at airport'));
    preprocessor = new GPT2Preprocessor({
      tokenizer: new GPT2Tokenizer({vocabulary, merges}),
      sequenceLength: 8,
      addStartToken: false,
      addEndToken: false,
    });
    const expectedOutput = {
      tokenIds: tensor2d(Array<number[]>(4).fill([1, 3, 4, 2, 5, 0, 0, 0])),
      paddingMask: tensor2d(
        Array<number[]>(4).fill([1, 1, 1, 1, 1, 0, 0, 0]), [4, 8], 'bool'),
    };

    const output =
      preprocessor.callAndPackArgs(inputData, {}) as NamedTensorMap;

    expectTensorsClose(requiredTestEntry(output, 'tokenIds'), expectedOutput.tokenIds);
    expectTensorsClose(requiredTestEntry(output, 'paddingMask'), expectedOutput.paddingMask);
  });

  it('tokenize labeled batch', () => {
    const inputData = tensor(Array<string>(4).fill('airplane at airport'));
    const yIn = tensor([1, 1, 1, 1]);
    const swIn = tensor([1., 1., 1., 1.]);
    const expectedX = {
      tokenIds: tensor2d(Array<number[]>(4).fill([6, 1, 3, 4, 2, 5, 6, 0])),
      paddingMask: tensor2d(
        Array<number[]>(4).fill([1, 1, 1, 1, 1, 1, 1, 0]), [4, 8], 'bool'),
    };

    const output = preprocessor.callAndPackArgs(
      inputData, {y: yIn, sampleWeight: swIn}
    ) as [NamedTensorMap, Tensor, Tensor];

    expectTensorsClose(requiredTestEntry(output[0], 'tokenIds'), expectedX.tokenIds);
    expectTensorsClose(requiredTestEntry(output[0], 'paddingMask'), expectedX.paddingMask);
    expectTensorsClose(output[1], yIn);
    expectTensorsClose(output[2], swIn);
  });

  it('sequence length override', () => {
    const inputData = tensor(['airplane at airport']);

    const output = preprocessor.callAndPackArgs(
      inputData, {sequenceLength: 4}
    ) as NamedTensorMap;

    expectTensorsClose(requiredTestEntry(output, 'tokenIds'), tensor2d([[6, 1, 3, 6]]));
  });

  it('does not leak memory', () => {
    const inputData = tensor(['airplane at airport']);

    const numTensorsBefore = memory().numTensors;
    preprocessor.callAndPackArgs(inputData, {sequenceLength: 4});
    const numTensorsAfter = memory().numTensors;
    expect(numTensorsAfter).toEqual(numTensorsBefore + 2);
  });

  it('serialization round-trip', () => {
    const reserialized = GPT2Preprocessor.fromConfig(
      GPT2Preprocessor, preprocessor.getConfig());

    const originalConfig = preprocessor.getConfig();
    const reserializedConfig = reserialized.getConfig();

    // TODO(pforderique): Verify any tokenizer name consistency issues.
    delete requiredTestConfigDict(
        requiredTestConfigDict(originalConfig, 'tokenizer'), 'config')['name'];
    delete requiredTestConfigDict(
        requiredTestConfigDict(reserializedConfig, 'tokenizer'), 'config')['name'];

    expect(reserializedConfig).toEqual(originalConfig);
  });
});

describe('tokenizer regular expression match positions', () => {
  it('preserves absolute offsets and the original input after each match', () => {
    const input = 'aa b aaa';
    const matches = Array.from(matchAll(input, /a+/g));
    expect(matches.map(match => match.index ?? null)).toEqual([0, 5]);
    expect(matches.map(match => match.input ?? null)).toEqual([input, input]);
    expect(matches.map(match => match[0] ?? null)).toEqual(['aa', 'aaa']);
  });
});
