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
 *  Start End Packer implementation based on `tf.layers.Layer`.
 */

/* Original source: keras-nlp/start_end_packer.py */
import { Tensor, Tensor1D, Tensor2D, concat, serialization, stack, tensor, tidy } from '@tensorflow/tfjs-core';

import { Layer, LayerArgs } from '../../../engine/topology';
import { ValueError } from '../../../errors';
import { requiredElement } from '../../../utils/generic_utils';

export declare interface StartEndPackerArgs extends LayerArgs {
  /**
   * Integer. The desired output length.
   */
  sequenceLength: number;

  /**
   * Integer or string. The ID or token that is to be placed at the start of
   * each sequence. The dtype must match the dtype of the input tensors to the
   * layer. If undefined, no start value will be added.
   */
  // CG305: Omitting a start token is part of the documented layer configuration.
  //@cg-expect-error
  startValue?: number|string;

  /**
   * Integer or string. The ID or token that is to be placed at the end of each
   * input segment. The dtype must match the dtype of the input tensors to the
   * layer. If undefined, no end value will be added.
   */
  // CG305: Omitting an end token is part of the documented layer configuration.
  //@cg-expect-error
  endValue?: number|string;

  /**
   * Integer or string. The ID or token that is to be placed into the unused
   * positions after the last segment in the sequence. If undefined, 0 or ''
   * will be added depending on the dtype of the input tensor.
   */
  // CG305: An omitted pad token selects a dtype-dependent default.
  //@cg-expect-error
  padValue?: number|string;
}

export declare interface StartEndPackerOptions {
  /**
   * Pass to override the configured `sequenceLength` of the layer.
   */
  // CG305: A call may omit the sequence-length override and use the layer default.
  //@cg-expect-error
  sequenceLength?: number;

  /**
   * Pass `false` to not append a start value for this input.
   * Defaults to true.
   */
  // CG305: A call may omit the start-token override.
  //@cg-expect-error
  addStartValue?: boolean;

  /**
   * Pass `false` to not append an end value for this input.
   * Defaults to true.
   */
  // CG305: A call may omit the end-token override.
  //@cg-expect-error
  addEndValue?: boolean;
}

/**
 * Adds start and end tokens to a sequence and pads to a fixed length.
 *
 *  This layer is useful when tokenizing inputs for tasks like translation,
 *  where each sequence should include a start and end marker. It should
 *  be called after tokenization. The layer will first trim inputs to fit, then
 *  add start/end tokens, and finally pad, if necessary, to `sequence_length`.
 *
 *  Input should be either a `tf.Tensor[]` or a dense `tf.Tensor`, and
 *  either rank-1 or rank-2.
 */
export class StartEndPacker extends Layer {
  /** @nocollapse */
  static readonly className = 'StartEndPacker';

  private sequenceLength: number;
  // CG305: The stored start token preserves omission for getConfig serialization.
  //@cg-expect-error
  private startValue?: number|string;
  // CG305: The stored end token preserves omission for getConfig serialization.
  //@cg-expect-error
  private endValue?: number|string;
  // CG305: The stored pad token preserves omission for getConfig serialization.
  //@cg-expect-error
  private padValue?: number|string;

  constructor(args: StartEndPackerArgs) {
    super(args);

    this.sequenceLength = args.sequenceLength;
    // CG305: Preserve the optional start token from the supplied layer configuration.
    //@cg-expect-error
    this.startValue = args.startValue;
    // CG305: Preserve the optional end token from the supplied layer configuration.
    //@cg-expect-error
    this.endValue = args.endValue;
    // CG305: Preserve the optional pad token from the supplied layer configuration.
    //@cg-expect-error
    this.padValue = args.padValue;
  }

  override call(
    inputs: Tensor|Tensor[],
    kwargs: StartEndPackerOptions={addStartValue: true, addEndValue: true}
  ): Tensor|Tensor2D {
    return this.callAndReturnPaddingMask(inputs, kwargs)[0];
  }

  /**
   * Exactly like `call` except also returns a boolean padding mask of all
   * locations that are filled in with the `padValue`.
   */
  callAndReturnPaddingMask(
    inputs: Tensor|Tensor[],
    kwargs: StartEndPackerOptions={addStartValue: true, addEndValue: true}
  ): [Tensor1D|Tensor2D, Tensor1D|Tensor2D] {
    return tidy(() => {
      // Add a new axis at the beginning if needed.
      let x = inputs instanceof Tensor ? [inputs] : inputs;

      const inputIs1d = inputs instanceof Tensor && inputs.rank === 1;

      if (x.some(t => t.rank !== 1)) {
        throw new ValueError(
          'Input must either be a rank 1 Tensor or an array of rank 1 Tensors.'
        );
      }
      const sequenceLength = kwargs.sequenceLength ?? this.sequenceLength;

      // Concatenate start and end tokens.
      const {addStartValue = false, addEndValue = false} = kwargs;
      const startValue = this.startValue ?? null;
      const endValue = this.endValue ?? null;
      if (addStartValue && startValue != null) {
        const startTokenIdTensor = tensor([startValue]);
        x = x.map(t => concat([startTokenIdTensor, t]));
      }
      if (addEndValue && endValue != null) {
        const endTokenIdTensor = tensor([endValue]);
        // Trim to leave room for end token.
        x = x.map(t => {
          const sliced = t.slice(0, Math.min(t.shape[0], sequenceLength - 1));
          const padded = concat([sliced, endTokenIdTensor]);
          return padded;
        });
      }

      // tf.pad does not allow padding on Tensors with dtype='string'
      function ensureLength(
        input: Tensor, length: number,
        padValue: string|number = input.dtype === 'string' ? '' : 0) {
        if (typeof padValue === 'number') {
          return input.pad([[0, length - input.size]], padValue);
        }

        if (input.dtype !== 'string') {
          throw new ValueError('String padding requires a string input tensor.');
        }
        const strInput = input.dataSync<'string'>();

        if (strInput.length <= length) {
          const pads = Array<string>(length - strInput.length).fill(padValue);
          return tensor(strInput.concat(pads));
        }

        return tensor(strInput.slice(0, strInput.length - length));
      }

      const paddedMask: Tensor[] = x.map(t => {
        // `onesLike` not used since it does not support string tensors.
        const ones = tensor(Array<number>(t.shape[0]).fill(1));
        return ensureLength(ones, sequenceLength, 0).cast('bool');
      });
      const mask = inputIs1d ?
        requiredElement(paddedMask, 0) as Tensor1D
        : stack(paddedMask) as Tensor2D;

      const paddedTensors: Tensor[] =
        // CG305: Passing the absent pad token invokes ensureLength's dtype-dependent default.
        //@cg-expect-error
        x.map(t => ensureLength(t, sequenceLength, this.padValue));
      const outputs = inputIs1d ?
        requiredElement(paddedTensors, 0) as Tensor1D
        : stack(paddedTensors) as Tensor2D;

      return [outputs, mask];
    });
  }

  override getConfig(): serialization.ConfigDict {
    const config = {
      sequenceLength: this.sequenceLength,
      // CG305: Serializing an absent start token preserves the existing config representation.
      //@cg-expect-error
      startValue: this.startValue,
      // CG305: Serializing an absent end token preserves the existing config representation.
      //@cg-expect-error
      endValue: this.endValue,
      // CG305: Serializing an absent pad token preserves the existing config representation.
      //@cg-expect-error
      padValue: this.padValue,
    };
    const baseConfig = super.getConfig();
    Object.assign(config, baseConfig);
    return config;
  }
}
serialization.registerClass(StartEndPacker);
