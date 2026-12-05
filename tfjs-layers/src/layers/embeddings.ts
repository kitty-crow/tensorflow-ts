/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/**
 * TensorFlow.js Layers: Embedding Layer.
 *
 * Original source: keras/constraints.py
 */
import {notEqual, reshape, serialization, Tensor, tidy, zerosLike} from '@tensorflow/tfjs-core';

import * as K from '../backend/tfjs_backend';
import {Constraint, ConstraintIdentifier, getConstraint, serializeConstraint} from '../constraints';
import {Layer, LayerArgs} from '../engine/topology';
import {ValueError} from '../errors';
import {getInitializer, Initializer, InitializerIdentifier, serializeInitializer} from '../initializers';
import {Shape} from '../keras_format/common';
import {getRegularizer, Regularizer, RegularizerIdentifier, serializeRegularizer} from '../regularizers';
import {Kwargs} from '../types';
import * as generic_utils from '../utils/generic_utils';
import {getExactlyOneShape, getExactlyOneTensor} from '../utils/types_utils';
import {LayerVariable} from '../variables';

export declare interface EmbeddingLayerArgs extends LayerArgs {
  /**
   * Integer > 0. Size of the vocabulary, i.e. maximum integer index + 1.
   */
  inputDim: number;
  /**
   * Integer >= 0. Dimension of the dense embedding.
   */
  outputDim: number;
  /**
   * Initializer for the `embeddings` matrix.
   */
  // CG305: Embedding initialization can use its default initializer.
  //@cg-expect-error
  embeddingsInitializer?: InitializerIdentifier|Initializer;
  /**
   * Regularizer function applied to the `embeddings` matrix.
   */
  // CG305: Embedding weights may have no regularizer.
  //@cg-expect-error
  embeddingsRegularizer?: RegularizerIdentifier|Regularizer;
  /**
   * Regularizer function applied to the activation.
   */
  // CG305: Embedding output may have no activity regularizer.
  //@cg-expect-error
  activityRegularizer?: RegularizerIdentifier|Regularizer;
  /**
   * Constraint function applied to the `embeddings` matrix.
   */
  // CG305: Embedding weights may have no constraint.
  //@cg-expect-error
  embeddingsConstraint?: ConstraintIdentifier|Constraint;
  /**
   * Whether the input value 0 is a special "padding" value that should be
   * masked out. This is useful when using recurrent layers which may take
   * variable length input.
   *
   * If this is `True` then all subsequent layers in the model need to support
   * masking or an exception will be raised. If maskZero is set to `True`, as a
   * consequence, index 0 cannot be used in the vocabulary (inputDim should
   * equal size of vocabulary + 1).
   */
  // CG305: Zero masking is optional.
  //@cg-expect-error
  maskZero?: boolean;
  /**
   * Length of input sequences, when it is constant.
   *
   * This argument is required if you are going to connect `flatten` then
   * `dense` layers upstream (without it, the shape of the dense outputs cannot
   * be computed).
   */
  // CG305: Embedding input length may be inferred.
  //@cg-expect-error
  inputLength?: number|number[];
}

export class Embedding extends Layer {
  /** @nocollapse */
  static className = 'Embedding';
  private inputDim: number;
  private outputDim: number;
  private embeddingsInitializer: Initializer;
  private maskZero: boolean;
  private inputLength: number|number[];

  private embeddings: LayerVariable = null;

  readonly DEFAULT_EMBEDDINGS_INITIALIZER: InitializerIdentifier =
      'randomUniform';
  // CG305: Embedding weights may have no regularizer.
  //@cg-expect-error
  private readonly embeddingsRegularizer?: Regularizer;
  // CG305: Embedding weights may have no constraint.
  //@cg-expect-error
  private readonly embeddingsConstraint?: Constraint;

  constructor(args: EmbeddingLayerArgs) {
    super(args);
    // CG305: Embedding construction infers the input shape only when neither shape is supplied.
    //@cg-expect-error
    if (args.batchInputShape == null && args.inputShape == null) {
      // Porting Note: This logic is copied from Layer's constructor, since we
      // can't do exactly what the Python constructor does for Embedding().
      // Specifically, the super constructor can not be called after the
      // mutation of the `config` argument.
      const batchSize = args.batchSize ?? null;
      // CG305: Embedding input length may be omitted.
      //@cg-expect-error
      const inputLength = args.inputLength;
      // Match Layer's shape inference for an unspecified or explicit length.
      this.batchInputShape = inputLength == null ? [batchSize, null] :
          [batchSize].concat(generic_utils.toList(inputLength));
    }
    this.inputDim = args.inputDim;
    generic_utils.assertPositiveInteger(this.inputDim, 'inputDim');
    this.outputDim = args.outputDim;
    generic_utils.assertPositiveInteger(this.outputDim, 'outputDim');
    this.embeddingsInitializer = getInitializer(
        // CG305: Embedding initialization defaults when no initializer is supplied.
        //@cg-expect-error
        args.embeddingsInitializer || this.DEFAULT_EMBEDDINGS_INITIALIZER);
    this.embeddingsRegularizer = getRegularizer(args.embeddingsRegularizer ?? null);
    this.activityRegularizer = getRegularizer(args.activityRegularizer ?? null);
    this.embeddingsConstraint = getConstraint(args.embeddingsConstraint ?? null);
    // CG305: The layer retains the optional zero-masking setting.
    //@cg-expect-error
    this.maskZero = args.maskZero;
    // CG305: Masking support follows the optional zero-masking setting.
    //@cg-expect-error
    this.supportsMasking = args.maskZero;
    // CG305: The layer retains optional input length for shape inference.
    //@cg-expect-error
    this.inputLength = args.inputLength;
  }

  public override build(inputShape: Shape|Shape[]): void {
    this.embeddings = this.addWeight(
        'embeddings', [this.inputDim, this.outputDim], this.dtype,
        // CG305: Weight creation supports an absent embedding regularizer.
        //@cg-expect-error
        this.embeddingsInitializer, this.embeddingsRegularizer, true,
        // CG305: Weight creation supports an absent embedding constraint.
        //@cg-expect-error
        this.embeddingsConstraint);
    this.built = true;
  }

  // Override warnOnIncompatibleInputShape because an embedding layer allows
  // the input to have varying ranks.
  protected override warnOnIncompatibleInputShape(inputShape: Shape) {}

  // CG305: Mask computation accepts omitted previous mask.
  //@cg-expect-error
  override computeMask(inputs: Tensor|Tensor[], mask?: Tensor|Tensor[]):
      Tensor {
    return tidy(() => {
      if (!this.maskZero) {
        return null;
      } else {
        inputs = getExactlyOneTensor(inputs);
        return notEqual(inputs, zerosLike(inputs));
      }
    });
  }

  override computeOutputShape(inputShape: Shape|Shape[]): Shape|Shape[] {
    inputShape = getExactlyOneShape(inputShape);
    if (this.inputLength == null) {
      return [...inputShape, this.outputDim];
    }
    // inputLength can be an array if input is 3D or higher.
    const inLens: number[] = generic_utils.toList(this.inputLength);
    if (inLens.length !== inputShape.length - 1) {
      throw new ValueError(
          `"inputLength" is ${this.inputLength}, but received ` +
          `input shape has shape ${inputShape}`);
    }
    for (let k = 0; k < inLens.length; ++k) {
      const s1 = inLens[k] ?? null;
      const s2 = generic_utils.requiredElement(inputShape, k + 1);
      if (s1 != null && s2 != null && s1 !== s2) {
        throw new ValueError(
            `"inputLength" is ${this.inputLength}, but received ` +
            `input shape has shape ${inputShape}`);
      }
      if (s1 == null) {
        inLens[k] = s2;
      }
    }
    return [generic_utils.requiredElement(inputShape, 0), ...inLens, this.outputDim];
  }

  override call(inputs: Tensor|Tensor[], kwargs: Kwargs): Tensor|Tensor[] {
    return tidy(() => {
      this.invokeCallHook(inputs, kwargs);
      // Embedding layer accepts only a single input.
      let input = getExactlyOneTensor(inputs);
      if (input.dtype !== 'int32') {
        input = K.cast(input, 'int32');
      }
      const output =
          K.gather(this.embeddings.read(), reshape(input, [input.size]));
      return reshape(
          output, getExactlyOneShape(this.computeOutputShape(input.shape)));
    });
  }

  override getConfig(): serialization.ConfigDict {
    const config = {
      inputDim: this.inputDim,
      outputDim: this.outputDim,
      embeddingsInitializer: serializeInitializer(this.embeddingsInitializer),
      // CG305: Serialization supports an absent embedding regularizer.
      //@cg-expect-error
      embeddingsRegularizer: serializeRegularizer(this.embeddingsRegularizer),
      activityRegularizer: serializeRegularizer(this.activityRegularizer),
      // CG305: Serialization supports an absent embedding constraint.
      //@cg-expect-error
      embeddingsConstraint: serializeConstraint(this.embeddingsConstraint),
      maskZero: this.maskZero,
      inputLength: this.inputLength
    };
    const baseConfig = super.getConfig();
    Object.assign(config, baseConfig);
    return config;
  }
}
serialization.registerClass(Embedding);
