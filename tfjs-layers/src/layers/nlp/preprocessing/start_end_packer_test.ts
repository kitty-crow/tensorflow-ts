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
 * Unit Tests for StartEndPacker Layer.
 */

// Direct Jasmine execution does not load the Layers browser test bootstrap.
// Register the same CPU backend, layer flags, chained ops and gradients.
import '../../../flags_layers';
import '@tensorflow/tfjs-backend-cpu';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/register_all_gradients';
import { Tensor1D, Tensor2D, memory, tensor, tensor2d } from '@tensorflow/tfjs-core';

import { StartEndPacker } from './start_end_packer';
import { expectTensorsClose } from '../../../utils/test_utils';
import { ValueError } from '../../../errors';

describe('StartEndPacker', () => {
  it('tensor input', () => {
    const inputData = tensor([5, 6, 7]);
    const startEndPacker = new StartEndPacker({sequenceLength: 5});

    const output = startEndPacker.call(inputData) as Tensor1D;
    const expectedOutput = tensor([5, 6, 7, 0, 0]);

    expectTensorsClose(output, expectedOutput);
  });

  it('preserves rank-one padding mask and token order', () => {
    const input = tensor([0, 7]);
    const packer = new StartEndPacker({sequenceLength: 4});
    const [tokens, mask] = packer.callAndReturnPaddingMask(input);
    expect(tokens.shape).toEqual([4]);
    expect(tokens.arraySync()).toEqual([0, 7, 0, 0]);
    expect(mask.shape).toEqual([4]);
    expect(mask.arraySync()).toEqual([1, 1, 0, 0]);
    input.dispose();
    tokens.dispose();
    mask.dispose();
  });

  it('tensor array input', () => {
    const inputData = [tensor([5, 6, 7])];
    const startEndPacker = new StartEndPacker({sequenceLength: 5});

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([[5, 6, 7, 0, 0]]);

    expectTensorsClose(output, expectedOutput);
  });

  it('uneven tensor array input', () => {
    const inputData = [tensor([5, 6, 7]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({sequenceLength: 5});

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([[5, 6, 7, 0, 0], [8, 9, 10, 11, 0]]);

    expectTensorsClose(output, expectedOutput);
  });

  it('tensor array truncation', () => {
    const inputData = [tensor([5, 6, 7]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({sequenceLength: 3});

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([[5, 6, 7], [8, 9, 10]]);

    expectTensorsClose(output, expectedOutput);
  });

  it('tensor array input error', () => {
    const inputData = [tensor([[5, 6, 7], [8, 9, 10, 11]])];
    const startEndPacker = new StartEndPacker({sequenceLength: 5});

    expect(() => startEndPacker.call(inputData))
      .toThrow(new ValueError(
        'Input must either be a rank 1 Tensor or an array of rank 1 Tensors.'));
  });

  it('start only', () => {
    const inputData = [tensor([5, 6, 7]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 3, startValue: -1
    });

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([[-1, 5, 6], [-1, 8, 9]]);

    expectTensorsClose(output, expectedOutput);
  });

  it('start end token', () => {
    const inputData = [tensor([5, 6, 7]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 6, startValue: 1, endValue: 2,
    });

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([[1, 5, 6, 7, 2, 0], [1, 8, 9, 10, 11, 2]]);

    expectTensorsClose(output, expectedOutput);
  });

  it('start end and padding', () => {
    const inputData = [tensor([5, 6, 7]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 7, startValue: 1, endValue: 2, padValue: 3,
    });

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([
      [1, 5, 6, 7, 2, 3, 3],
      [1, 8, 9, 10, 11, 2, 3],
    ]);

    expectTensorsClose(output, expectedOutput);
  });

  it('end token value during truncation', () => {
    const inputData = [tensor([5, 6]), tensor([8, 9, 10, 11, 12, 13])];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 5, startValue: 1, endValue: 2, padValue: 0,
    });

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([[1, 5, 6, 2, 0], [1, 8, 9, 10, 2]]);

    expectTensorsClose(output, expectedOutput);
  });

  it('string input', () => {
    const inputData = [
      tensor(['TensorflowJS', 'is', 'awesome']),
      tensor(['amazing'])
    ];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 5,
      startValue: '[START]',
      endValue: '[END]',
      padValue: '[PAD]',
    });

    const output = startEndPacker.call(inputData) as Tensor2D;
    const expectedOutput = tensor2d([
      ['[START]', 'TensorflowJS', 'is', 'awesome', '[END]'],
      ['[START]', 'amazing', '[END]', '[PAD]', '[PAD]'],
    ]);

    expectTensorsClose(output, expectedOutput);
    expect(output.dataSync<'string'>()).toEqual(expectedOutput.dataSync<'string'>());
  });

  it('pads rank-one string tokens without losing empty or Unicode values', () => {
    const input = tensor(['', 'é']);
    const packer = new StartEndPacker({sequenceLength: 4});
    const [tokens, mask] = packer.callAndReturnPaddingMask(input);
    try {
      expect(tokens.dataSync<'string'>()).toEqual(['', 'é', '', '']);
      expect(mask.arraySync()).toEqual([1, 1, 0, 0]);
    } finally {
      input.dispose();
      tokens.dispose();
      mask.dispose();
    }
  });

  it('rejects a string padding token for numeric input', () => {
    const input = tensor([1, 2]);
    const packer = new StartEndPacker({sequenceLength: 4, padValue: 'x'});
    try {
      expect(() => packer.call(input))
          .toThrowError('String padding requires a string input tensor.');
    } finally {
      input.dispose();
    }
  });

  it('reads decoded string tensors synchronously and asynchronously', async () => {
    const scalar = tensor('');
    const matrix = tensor2d([['', 'é'], ['a', 'b']]);
    try {
      expect(JSON.stringify(scalar.arraySync())).toBe('""');
      expect(JSON.stringify(await scalar.array())).toBe('""');
      const expected = JSON.stringify([['', 'é'], ['a', 'b']]);
      expect(JSON.stringify(matrix.arraySync())).toBe(expected);
      expect(JSON.stringify(await matrix.array())).toBe(expected);
    } finally {
      scalar.dispose();
      matrix.dispose();
    }
  });

  it('correct mask', () => {
    const inputData = [tensor([5, 6]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 6, startValue: 1, endValue: 2
    });

    const outputMask =
      startEndPacker.callAndReturnPaddingMask(inputData)[1] as Tensor2D;
    const expectedMask = tensor2d([
      [true, true, true, true, false, false],
      [true, true, true, true, true, true],
    ]);

    expectTensorsClose(outputMask, expectedMask);
  });

  it('does not leak memory', () => {
    const inputData = [tensor([5, 6]), tensor([8, 9, 10, 11])];
    const startEndPacker = new StartEndPacker({
      sequenceLength: 6, startValue: 1, endValue: 2
    });

    const numTensorsBefore = memory().numTensors;
    startEndPacker.callAndReturnPaddingMask(inputData);
    const numTensorsAfter = memory().numTensors;

    expect(numTensorsAfter).toEqual(numTensorsBefore + 2);
  });

  it('correct getConfig', () => {
    const config = {
      sequenceLength: 512,
      startValue: 10,
      endValue: 20,
      padValue: 100,
    };
    const startEndPacker = new StartEndPacker(config);
    const outputConfig = startEndPacker.getConfig();

    expect(outputConfig).toEqual(jasmine.objectContaining(config));
  });
});
