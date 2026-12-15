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

    if (this.outputMode === 'int') {
      return inputShape.slice();
    }
    if (inputShape.length === 0) {
      return [this.numTokens];
    }

    const outputShape = inputShape.slice();
    if (this.outputMode === 'oneHot' &&
        (outputShape[outputShape.length - 1] ?? null) !== 1) {
      outputShape.push(this.numTokens);
      return outputShape;
    }

    outputShape[outputShape.length - 1] = this.numTokens;
    return outputShape;
  }

  override call(inputs: Tensor|Tensor[], kwargs: Kwargs): Tensor[]|Tensor {
    return tidy(() => {

        inputs = getExactlyOneTensor(inputs);
        if(inputs.dtype !== 'int32') {
          inputs = K.cast(inputs, 'int32');
      }

        const initialWeight = readCountWeight(kwargs);
        if (initialWeight.kind !== 'absent' && this.outputMode !== 'count') {
          throw new ValueError(
              `countWeights is not used when outputMode !== count.
              Received countWeights=${describeCountWeight(initialWeight)}`);
        }
        const countWeights = unwrapCountWeight(initialWeight);

        const maxValue = max(inputs);
        const minValue = min(inputs);
        const greaterEqualMax = greater(this.numTokens, maxValue)
                                                    .bufferSync().get(0);

        const greaterMin = greaterEqual(minValue, 0).bufferSync().get(0);

        if(!(greaterEqualMax && greaterMin)) {

          throw new ValueError('Input values must be between 0 < values <='
            + ` numTokens with numTokens=${this.numTokens}`);
        }

        if (countWeights.kind === 'absent') {
          return utils.encodeCategoricalInputs(inputs, this.outputMode, this.numTokens);
        }
        return utils.encodeCategoricalInputs(inputs,
          this.outputMode, this.numTokens, checkedCountWeight(countWeights.value));
    });
  }
}

serialization.registerClass(CategoryEncoding);

type CountWeightInput = {kind: 'absent'} | {kind: 'supplied', value: {}|null};

function readCountWeight(kwargs: Kwargs): CountWeightInput {
  // CG305: Open kwargs are an external boundary; preserve missing and explicit null.
  //@cg-expect-error
  const value: {}|null|undefined = Reflect.get(kwargs, 'countWeights');
  if (typeof value === 'undefined') {
    return {kind: 'absent'};
  }
  return {kind: 'supplied', value};
}

function describeCountWeight(weight: CountWeightInput): string {
  return weight.kind === 'absent' ? 'undefined' : `${weight.value}`;
}

/** Validate the container; the only element read is checked by requiredProperty. */
function isCountWeightArray(value: {}|null): value is ReadonlyArray<{}|null> {
  return Array.isArray(value);
}

function unwrapCountWeight(weight: CountWeightInput): CountWeightInput {
  if (weight.kind === 'absent' || !isCountWeightArray(weight.value)) {
    return weight;
  }
  const entries = weight.value;
  if (entries.length !== 1) {
    throw new ValueError(`Expected Tensor length to be 1; got ${entries.length}`);
  }
  return {kind: 'supplied', value: util.requiredProperty(entries, 0,
      () => new ValueError('Expected a tensor, but the input array is empty.'))};
}

function checkedCountWeight(value: {}|null): Tensor|TensorLike|null {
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
