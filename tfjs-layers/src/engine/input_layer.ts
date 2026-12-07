/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {DataType, serialization, Tensor} from '@tensorflow/tfjs-core';

import {getUid} from '../backend/state';
import {ValueError} from '../errors';
import {Shape} from '../keras_format/common';
import {Kwargs} from '../types';
import {requiredElement} from '../utils/generic_utils';

import {DisposeResult, Layer, Node, SymbolicTensor} from './topology';

/**
 * Constructor arguments for InputLayer.
 *
 * Note: You should provide only inputShape or batchInputShape (not both).
 * If only inputShape is provided, then the batchInputShape is determined by
 * the batchSize argument and the inputShape: [batchSize].concat(inputShape).
 */
export declare interface InputLayerArgs {
  /** Input shape, not including the batch axis. */
  // CG305: InputLayer accepts batchInputShape instead; resolveInputLayerShape enforces exactly one shape.
  //@cg-expect-error
  inputShape?: Shape;
  /** Optional input batch size (integer or null). */
  // CG305: The batch size may be unknown and is normalized to null.
  //@cg-expect-error
  batchSize?: number;
  /** Batch input shape, including the batch axis. */
  // CG305: InputLayer accepts inputShape instead; resolveInputLayerShape enforces exactly one shape.
  //@cg-expect-error
  batchInputShape?: Shape;
  /** Datatype of the input.  */
  // CG305: The input constructor defaults dtype to float32.
  //@cg-expect-error
  dtype?: DataType;
  /**
   * Whether the placeholder created is meant to be sparse.
   */
  // CG305: The input constructor defaults sparse to false.
  //@cg-expect-error
  sparse?: boolean;  // TODO(michaelterry): Not clear whether we'll need this.

  /** Name of the layer. */
  // CG305: The input constructor generates a name when none is supplied.
  //@cg-expect-error
  name?: string;
}

function resolveInputLayerShape(args: InputLayerArgs): Shape {
  const inputShape = args.inputShape ?? null;
  const batchShape = args.batchInputShape ?? null;
  const batchSize = args.batchSize ?? null;
  if (inputShape != null && batchShape != null) {
    throw new ValueError(
        'Only provide the inputShape OR ' +
        'batchInputShape argument to inputLayer, not both at the same time.');
  }
  if (batchShape != null && batchSize != null) {
    // TODO(michaelterry): Backport to PyKeras
    throw new ValueError(
        'Cannot specify batchSize if batchInputShape is ' +
        'specified when creating an InputLayer.');
  }
  if (batchShape != null) {
    return batchShape;
  }
  if (inputShape == null) {
    throw new ValueError(
        'An InputLayer should be passed either a ' +
        '`batchInputShape` or an `inputShape`.');
  }
  return [batchSize, ...inputShape];
}

export class InputLayer extends Layer {
  /** @nocollapse */
  static readonly className = 'InputLayer';
  sparse: boolean;
  constructor(args: InputLayerArgs) {
    super({
      // CG305: The superclass receives omitted dtype exactly as supplied.
      //@cg-expect-error
      dtype: args.dtype,
      name: args.name ?? getUid('input').toString()
    });
    // Normalize config.batchSize and config.sparse
    // CG305: Normalize an omitted batch size on the original caller config.
    //@cg-expect-error
    if (args.batchSize == null) {
      args.batchSize = null;
    }
    // CG305: Normalize an omitted sparse option on the original caller config.
    //@cg-expect-error
    if (args.sparse == null) {
      args.sparse = false;
    }

    this.trainable = false;
    this.built = true;
    this.sparse = args.sparse;

    const batchInputShape = resolveInputLayerShape(args);

    // CG305: The existing truthy fallback covers omitted dtype.
    //@cg-expect-error
    const dtype = args.dtype || 'float32';

    this.batchInputShape = batchInputShape;
    this.dtype = dtype;
    // TODO(michaelterry): Backport this to PyKeras?
    this.inputSpec = [{shape: batchInputShape}];

    const inputTensor = new SymbolicTensor(
        this.dtype, this.batchInputShape, this, [], {}, this.name);
    inputTensor.nodeIndex = 0;
    inputTensor.tensorIndex = 0;

    // Create an input node to add to this.outboundNode.
    // (This call has side effects.)
    // tslint:disable-next-line:no-unused-expression
    new Node({
      outboundLayer: this,
      inboundLayers: [],
      nodeIndices: [],
      tensorIndices: [],
      inputTensors: [inputTensor],
      outputTensors: [inputTensor],
      inputMasks: [null],
      outputMasks: [null],
      inputShapes: [batchInputShape],
      outputShapes: [batchInputShape]
    });
  }

  override apply(
      inputs: Tensor|Tensor[]|SymbolicTensor|SymbolicTensor[],
      // CG305: Override retains the optional kwargs argument of Layer.apply even though InputLayer rejects calls.
      //@cg-expect-error
      kwargs?: Kwargs): Tensor|Tensor[]|SymbolicTensor {
    throw new ValueError(
        'Cannot pass any input to an ' +
        `InputLayer's apply() method. InputLayer name: ${this.name}`);
  }

  override dispose(): DisposeResult {
    // dispose() for InputLayer is overridden as no-op.
    return {refCountAfterDispose: this._refCount, numDisposedVariables: 0};
  }

  override getConfig(): serialization.ConfigDict {
    return {
      batchInputShape: this.batchInputShape,
      dtype: this.dtype,
      sparse: this.sparse,
      name: this.name
    };
  }
}
serialization.registerClass(InputLayer);

/**
 * Config for the Input function.
 *
 * Note: You should provide only shape or batchShape (not both).
 * If only shape is provided, then the batchShape becomes
 * [null].concat(inputShape).
 */
export interface InputConfig {
  /**
   * A shape, not including the batch size. For instance, `shape=[32]`
   * indicates that the expected input will be batches of 32-dimensional
   * vectors.
   */
  // CG305: Input accepts batchShape instead and checks that exactly one shape is supplied.
  //@cg-expect-error
  shape?: Shape;
  /**
   * A shape tuple (integer), including the batch size. For instance,
   * `batchShape=[10, 32]` indicates that the expected input will be batches of
   * 10 32-dimensional vectors. `batchShape=[null, 32]` indicates batches of an
   * arbitrary number of 32-dimensional vectors.
   */
  // CG305: Input accepts shape instead and constructs the batch shape.
  //@cg-expect-error
  batchShape?: Shape;
  /**
   * An optional name string for the layer. Should be unique in a model (do not
   * reuse the same name twice). It will be autogenerated if it isn't provided.
   */
  // CG305: Input generates a unique name when none is supplied.
  //@cg-expect-error
  name?: string;
  // CG305: Input defaults dtype to float32.
  //@cg-expect-error
  dtype?: DataType;
  /**
   * A boolean specifying whether the placeholder to be created is sparse.
   */
  // CG305: Input defaults to a dense placeholder.
  //@cg-expect-error
  sparse?: boolean;
}

export function Input(config: InputConfig): SymbolicTensor {
  const suppliedBatchShape = config.batchShape ?? null;
  const shape = config.shape ?? null;
  if (suppliedBatchShape == null && shape == null) {
    throw new Error(
        'Please provide to Input either a `shape`' +
        ' or a `batchShape` argument. Note that ' +
        '`shape` does not include the batch ' +
        'dimension.');
  }
  if (suppliedBatchShape != null && shape != null) {
    // TODO(michaelterry): Backport to PyKeras.
    throw new ValueError(
        'Please provide either a `shape` or `batchShape` ' +
        'argument to Input, but not both.');
  }
  let batchShape = suppliedBatchShape;
  if (batchShape == null) {
    // The mutually exclusive input validation above guarantees a shape here.
    batchShape = [null, ...(shape ?? [])];
  }
  const dtype = config.dtype ?? 'float32';

  const inputLayer = new InputLayer({
    batchInputShape: batchShape,
    // CG305: The optional name is forwarded to InputLayer for automatic naming.
    //@cg-expect-error
    name: config.name,
    dtype,
    // CG305: The optional sparse setting is forwarded to InputLayer for defaulting.
    //@cg-expect-error
    sparse: config.sparse
  });

  const outputs = requiredElement(inputLayer.inboundNodes, 0).outputTensors;
  return requiredElement(outputs, 0);
}
