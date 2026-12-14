/**
 * @license
 * Copyright 2022 CodeSmith LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import { LayerArgs, Layer } from '../../engine/topology';
import { serialization, Tensor, tidy, TensorLike, util} from '@tensorflow/tfjs-core';
import { greater, greaterEqual, max, min} from '@tensorflow/tfjs-core';
import { Shape } from '../../keras_format/common';
import { getExactlyOneShape, getExactlyOneTensor } from '../../utils/types_utils';
import { Kwargs } from '../../types';
import { ValueError } from '../../errors';
import * as K from '../../backend/tfjs_backend';
import * as utils from './preprocessing_utils';
import { OutputMode } from './preprocessing_utils';

export declare interface CategoryEncodingArgs extends LayerArgs {
  numTokens: number;
  // CG305: Public callers may omit the mode to select multiHot.
  //@cg-expect-error
  outputMode?: OutputMode;
 }

export class CategoryEncoding extends Layer {
  /** @nocollapse */
  static className = 'CategoryEncoding';
  private readonly numTokens: number;
  private readonly outputMode: OutputMode;

  constructor(args: CategoryEncodingArgs) {
    super(args);
    this.numTokens = args.numTokens;

    const {outputMode = 'multiHot'} = args;
    this.outputMode = outputMode || 'multiHot';
  }

  override getConfig(): serialization.ConfigDict {
    const config: serialization.ConfigDict = {
      'numTokens': this.numTokens,
      'outputMode': this.outputMode,
    };

    const baseConfig = super.getConfig();
    Object.assign(config, baseConfig);
    return config;
  }

  override computeOutputShape(inputShape: Shape|Shape[]): Shape|Shape[] {
    inputShape = getExactlyOneShape(inputShape);

    if(inputShape == null) {
      return [this.numTokens];
    }

    if (this.outputMode === 'oneHot' &&
        (inputShape[inputShape.length - 1] ?? null) !== 1) {
      inputShape.push(this.numTokens);
      return inputShape;
    }

    inputShape[inputShape.length - 1] = this.numTokens;
    return inputShape;
  }

  override call(inputs: Tensor|Tensor[], kwargs: Kwargs): Tensor[]|Tensor {
    return tidy(() => {

        inputs = getExactlyOneTensor(inputs);
        if(inputs.dtype !== 'int32') {
          inputs = K.cast(inputs, 'int32');
      }

        // CG305: An omitted countWeights value is distinct from a supplied null.
        //@cg-expect-error
        const hasCountWeights = typeof readCountWeight(kwargs) !== 'undefined';
        if (hasCountWeights && this.outputMode !== 'count') {
          throw new ValueError(
              `countWeights is not used when outputMode !== count.
              Received countWeights=${String(readCountWeight(kwargs))}`);
        }
        const countWeights = hasCountWeights ?
            unwrapCountWeight(readCountWeight(kwargs)) : null;

        const maxValue = max(inputs);
        const minValue = min(inputs);
        const greaterEqualMax = greater(this.numTokens, maxValue)
                                                    .bufferSync().get(0);

        const greaterMin = greaterEqual(minValue, 0).bufferSync().get(0);

        if(!(greaterEqualMax && greaterMin)) {

          throw new ValueError('Input values must be between 0 < values <='
            + ` numTokens with numTokens=${this.numTokens}`);
        }

        if (!hasCountWeights) {
          return utils.encodeCategoricalInputs(inputs, this.outputMode, this.numTokens);
        }
        return utils.encodeCategoricalInputs(inputs,
          this.outputMode, this.numTokens, checkedCountWeight(countWeights));
    });
  }
}

serialization.registerClass(CategoryEncoding);

// CG305: The layer kwargs contract permits missing and arbitrary caller values.
//@cg-expect-error
function readCountWeight(kwargs: Kwargs): {}|null|undefined {
  // CG305: Reflect reads the original property, including undefined and getter values.
  //@cg-expect-error
  return Reflect.get(kwargs, 'countWeights');
}

// CG305: Preserve null and undefined until the downstream weight conversion.
//@cg-expect-error
function unwrapCountWeight(value: {}|null|undefined): {}|null|undefined {
  if (!Array.isArray(value)) {
    return value;
  }
  if (value.length !== 1) {
    throw new ValueError(`Expected Tensor length to be 1; got ${value.length}`);
  }
  const entries: Array<{}|null> = value;
  return util.requiredProperty(entries, 0,
      () => new ValueError('Expected a tensor, but the input array is empty.'));
}

// CG305: The original core conversion rejects null but treats undefined as omitted.
//@cg-expect-error
function checkedCountWeight(value: {}|null|undefined): Tensor|TensorLike|null|undefined {
  if (value == null || isCountWeightOperand(value)) {
    return value;
  }
  throw new Error(
      `Argument 'weights' passed to 'denseBincount' must be a Tensor or TensorLike, but got '${value.constructor.name}'`);
}

function isCountWeightOperand(value: {}): value is Tensor|TensorLike {
  // Core tensor conversion validates the elements, shape and dtype of array operands.
  return value instanceof Tensor || Array.isArray(value) || util.isTypedArray(value) ||
      typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string';
}
