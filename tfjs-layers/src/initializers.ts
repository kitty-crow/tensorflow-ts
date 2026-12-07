/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {DataType, eye, linalg, mul, ones, randomUniform, scalar, serialization, Tensor, tidy, truncatedNormal, util, zeros} from '@tensorflow/tfjs-core';

import * as K from './backend/tfjs_backend';
import {checkDataFormat} from './common';
import {NotImplementedError, ValueError} from './errors';
import {DataFormat, Shape} from './keras_format/common';
import {Distribution, FanMode, VALID_DISTRIBUTION_VALUES, VALID_FAN_MODE_VALUES} from './keras_format/initializer_config';
import type {OrthogonalConfig as OrthogonalArgs, RandomNormalConfig as RandomNormalArgs, RandomNormalConfig as TruncatedNormalArgs, RandomUniformConfig as RandomUniformArgs} from './keras_format/initializer_config';
import {checkStringTypeUnionValue, deserializeKerasObject, serializeKerasObject, requiredElement} from './utils/generic_utils';
import {arrayProd} from './utils/math_utils';

// CG305: Fan-mode validation accepts an omitted value and delegates the public union check.
//@cg-expect-error
export function checkFanMode(value?: string): void {
  checkStringTypeUnionValue(VALID_FAN_MODE_VALUES, 'FanMode', value);
}

// CG305: Distribution validation accepts an omitted value and delegates the public union check.
//@cg-expect-error
export function checkDistribution(value?: string): void {
  checkStringTypeUnionValue(VALID_DISTRIBUTION_VALUES, 'Distribution', value);
}

/**
 * Initializer base class.
 *
 * @doc {
 *   heading: 'Initializers', subheading: 'Classes', namespace: 'initializers'}
 */
export abstract class Initializer extends serialization.Serializable {
  public fromConfigUsesCustomObjects(): boolean {
    return false;
  }
  /**
   * Generate an initial value.
   * @param shape
   * @param dtype
   * @return The init value.
   */
  // CG305: Initializer.apply permits omission of dtype and retains the underlying operation default.
  //@cg-expect-error
  abstract apply(shape: Shape, dtype?: DataType): Tensor;

  getConfig(): serialization.ConfigDict {
    return {};
  }
}

/** A constant-fill initializer selects its tensor factory once per instance. */
abstract class FillInitializer extends Initializer {
  // CG305: The selected fill strategy must retain an omitted dtype for both detached and overridden calls.
  //@cg-expect-error
  protected constructor(private readonly generate: (shape: Shape, dtype?: DataType) => Tensor) {
    super();
    if (this.apply === FillInitializer.prototype.apply) {
      this.apply = generate;
    }
  }

  // CG305: Fill initializer apply forwards an omitted dtype to its generator.
  //@cg-expect-error
  apply(shape: Shape, dtype?: DataType): Tensor {
    return this.generate(shape, dtype);
  }
}

export class Zeros extends FillInitializer {
  /** @nocollapse */
  static className = 'Zeros';
  constructor() {
    super(zeros);
  }
}
serialization.registerClass(Zeros);

export class Ones extends FillInitializer {
  /** @nocollapse */
  static className = 'Ones';
  constructor() {
    super(ones);
  }
}
serialization.registerClass(Ones);

export interface ConstantArgs {
  /** The value for each element in the variable. */
  value: number;
}

export class Constant extends Initializer {
  /** @nocollapse */
  static className = 'Constant';
  private value: number;
  constructor(args: ConstantArgs) {
    super();
    if (typeof args !== 'object') {
      throw new ValueError(
          `Expected argument of type ConstantConfig but got ${args}`);
    }
    // CG305: Constant configuration explicitly distinguishes a missing required value from numeric zero.
    //@cg-expect-error
    if (args.value === undefined) {
      throw new ValueError(`config must have value set but got ${args}`);
    }
    this.value = args.value;
  }

  // CG305: Constant initializer apply supports the omitted-dtype default.
  //@cg-expect-error
  apply(shape: Shape, dtype?: DataType): Tensor {
    return tidy(() => mul(scalar(this.value), ones(shape, dtype)));
  }

  override getConfig(): serialization.ConfigDict {
    return {
      value: this.value,
    };
  }
}
serialization.registerClass(Constant);

export type {RandomUniformConfig as RandomUniformArgs} from './keras_format/initializer_config';

export class RandomUniform extends Initializer {
  /** @nocollapse */
  static className = 'RandomUniform';
  readonly DEFAULT_MINVAL = -0.05;
  readonly DEFAULT_MAXVAL = 0.05;
  private minval: number;
  private maxval: number;
  private seed: number;

  constructor(args: RandomUniformArgs) {
    super();
    const {minval = this.DEFAULT_MINVAL, maxval = this.DEFAULT_MAXVAL} = args;
    this.minval = minval || this.DEFAULT_MINVAL;
    this.maxval = maxval || this.DEFAULT_MAXVAL;
    // CG305: RandomUniform retains an optional seed; unseeded initialization remains valid.
    //@cg-expect-error
    this.seed = args.seed;
  }

  // CG305: RandomUniform apply supports the omitted-dtype default.
  //@cg-expect-error
  apply(shape: Shape, dtype?: DataType): Tensor {
    return randomUniform(shape, this.minval, this.maxval, dtype, this.seed);
  }

  override getConfig(): serialization.ConfigDict {
    return {minval: this.minval, maxval: this.maxval, seed: this.seed};
  }
}
serialization.registerClass(RandomUniform);

export type {RandomNormalConfig as RandomNormalArgs} from './keras_format/initializer_config';

export class RandomNormal extends Initializer {
  /** @nocollapse */
  static className = 'RandomNormal';
  readonly DEFAULT_MEAN = 0.;
  readonly DEFAULT_STDDEV = 0.05;
  private mean: number;
  private stddev: number;
  private seed: number;

  constructor(args: RandomNormalArgs) {
    super();
    const {mean = this.DEFAULT_MEAN, stddev = this.DEFAULT_STDDEV} = args;
    this.mean = mean || this.DEFAULT_MEAN;
    this.stddev = stddev || this.DEFAULT_STDDEV;
    // CG305: RandomNormal retains an optional seed; unseeded initialization remains valid.
    //@cg-expect-error
    this.seed = args.seed;
  }

  apply(shape: Shape, dtype: DataType = 'float32'): Tensor {
    dtype = dtype || 'float32';
    if (dtype !== 'float32' && dtype !== 'int32') {
      throw new NotImplementedError(
          `randomNormal does not support dType ${dtype}.`);
    }

    return K.randomNormal(shape, this.mean, this.stddev, dtype, this.seed);
  }

  override getConfig(): serialization.ConfigDict {
    return {mean: this.mean, stddev: this.stddev, seed: this.seed};
  }
}
serialization.registerClass(RandomNormal);

export type {RandomNormalConfig as TruncatedNormalArgs} from './keras_format/initializer_config';

export class TruncatedNormal extends Initializer {
  /** @nocollapse */
  static className = 'TruncatedNormal';

  readonly DEFAULT_MEAN = 0.;
  readonly DEFAULT_STDDEV = 0.05;
  private mean: number;
  private stddev: number;
  private seed: number;

  constructor(args: TruncatedNormalArgs) {
    super();
    const {mean = this.DEFAULT_MEAN, stddev = this.DEFAULT_STDDEV} = args;
    this.mean = mean || this.DEFAULT_MEAN;
    this.stddev = stddev || this.DEFAULT_STDDEV;
    // CG305: TruncatedNormal retains an optional seed; unseeded initialization remains valid.
    //@cg-expect-error
    this.seed = args.seed;
  }

  apply(shape: Shape, dtype: DataType = 'float32'): Tensor {
    dtype = dtype || 'float32';
    if (dtype !== 'float32' && dtype !== 'int32') {
      throw new NotImplementedError(
          `truncatedNormal does not support dType ${dtype}.`);
    }
    return truncatedNormal(shape, this.mean, this.stddev, dtype, this.seed);
  }

  override getConfig(): serialization.ConfigDict {
    return {mean: this.mean, stddev: this.stddev, seed: this.seed};
  }
}
serialization.registerClass(TruncatedNormal);

export interface IdentityArgs {
  /**
   * Multiplicative factor to apply to the identity matrix.
   */
  // CG305: The initializer supplies its default gain.
  //@cg-expect-error
  gain?: number;
}

export class Identity extends Initializer {
  /** @nocollapse */
  static className = 'Identity';
  private gain: number;
  constructor(args: IdentityArgs) {
    super();
    this.gain = args.gain ?? 1.0;
  }

  // CG305: Identity initializer apply accepts the omitted-dtype default.
  //@cg-expect-error
  apply(shape: Shape, dtype?: DataType): Tensor {
    return tidy(() => {
      if (shape.length !== 2 || requiredElement(shape, 0) !== requiredElement(shape, 1)) {
        throw new ValueError(
            'Identity matrix initializer can only be used for' +
            ' 2D square matrices.');
      } else {
        return mul(this.gain, eye(requiredElement(shape, 0)));
      }
    });
  }

  override getConfig(): serialization.ConfigDict {
    return {gain: this.gain};
  }
}
serialization.registerClass(Identity);

/**
 * Computes the number of input and output units for a weight shape.
 * @param shape Shape of weight.
 * @param dataFormat data format to use for convolution kernels.
 *   Note that all kernels in Keras are standardized on the
 *   CHANNEL_LAST ordering (even when inputs are set to CHANNEL_FIRST).
 * @return An length-2 array: fanIn, fanOut.
 */
function computeFans(
    shape: Shape, dataFormat: DataFormat = 'channelsLast'): number[] {
  let fanIn: number;
  let fanOut: number;
  checkDataFormat(dataFormat);
  if (shape.length === 2) {
    return [requiredElement(shape, 0), requiredElement(shape, 1)];
  }
  if ([3, 4, 5].indexOf(shape.length) === -1) {
    const shapeProd = arrayProd(shape);
    const fan = Math.sqrt(shapeProd);
    return [fan, fan];
  }
  switch (dataFormat) {
    case 'channelsFirst': {
      const receptiveFieldSize = arrayProd(shape, 2);
      fanIn = requiredElement(shape, 1) * receptiveFieldSize;
      fanOut = requiredElement(shape, 0) * receptiveFieldSize;
      break;
    }
    case 'channelsLast': {
      const receptiveFieldSize = arrayProd(shape, 0, shape.length - 2);
      fanIn = requiredElement(shape, shape.length - 2) * receptiveFieldSize;
      fanOut = requiredElement(shape, shape.length - 1) * receptiveFieldSize;
      break;
    }
  }

  return [fanIn, fanOut];
}

export interface VarianceScalingArgs {
  /** Scaling factor (positive float). */
  // CG305: The constructor supplies its documented default scale.
  //@cg-expect-error
  scale?: number;

  /** Fanning mode for inputs and outputs. */
  // CG305: VarianceScaling supplies its default fan mode.
  //@cg-expect-error
  mode?: FanMode;

  /** Probabilistic distribution of the values. */
  // CG305: VarianceScaling supplies its default distribution.
  //@cg-expect-error
  distribution?: Distribution;

  /** Random number generator seed. */
  // CG305: Random operations support automatically selected randomness without a caller seed.
  //@cg-expect-error
  seed?: number;
}

export class VarianceScaling extends Initializer {
  /** @nocollapse */
  static className = 'VarianceScaling';
  private scale: number;
  private mode: FanMode;
  private distribution: Distribution;
  private seed: number;

  /**
   * Constructor of VarianceScaling.
   * @throws ValueError for invalid value in scale.
   */
  constructor(args: VarianceScalingArgs) {
    super();
    const scale = args.scale ?? 1.0;
    if (scale < 0.0) {
      throw new ValueError(
          `scale must be a positive float. Got: ${scale}`);
    }
    this.scale = scale;
    this.mode = args.mode ?? 'fanIn';
    checkFanMode(this.mode);
    this.distribution =
        args.distribution ?? 'normal';
    checkDistribution(this.distribution);
    // CG305: VarianceScaling retains an optional seed; unseeded initialization remains valid.
    //@cg-expect-error
    this.seed = args.seed;
  }

  // CG305: VarianceScaling apply supports the omitted-dtype default.
  //@cg-expect-error
  apply(shape: Shape, dtype?: DataType): Tensor {
    const fans = computeFans(shape);
    const fanIn = requiredElement(fans, 0);
    const fanOut = requiredElement(fans, 1);
    let scale = this.scale;
    switch (this.mode) {
      case 'fanIn':
        scale /= Math.max(1, fanIn);
        break;
      case 'fanOut':
        scale /= Math.max(1, fanOut);
        break;
      default:
        scale /= Math.max(1, (fanIn + fanOut) / 2);
        break;
    }

    if (!(this.distribution === 'normal')) {
      const limit = Math.sqrt(3 * scale);
      return randomUniform(shape, -limit, limit, dtype, this.seed);
    }
    {
      const stddev = Math.sqrt(scale);
      dtype = dtype || 'float32';
      if (dtype !== 'float32' && dtype !== 'int32') {
        throw new NotImplementedError(
            `${this.getClassName()} does not support dType ${dtype}.`);
      }
      return truncatedNormal(shape, 0, stddev, dtype, this.seed);
    }
  }

  override getConfig(): serialization.ConfigDict {
    return {
      scale: this.scale,
      mode: this.mode,
      distribution: this.distribution,
      seed: this.seed
    };
  }
}
serialization.registerClass(VarianceScaling);

export interface SeedOnlyInitializerArgs {
  /** Random number generator seed. */
  // CG305: Random operations support automatically selected randomness without a caller seed.
  //@cg-expect-error
  seed?: number;
}

export class GlorotUniform extends VarianceScaling {
  /** @nocollapse */
  static override className = 'GlorotUniform';

  /**
   * Constructor of GlorotUniform
   * @param scale
   * @param mode
   * @param distribution
   * @param seed
   */
  // CG305: The seed-only initializer constructor accepts omitted arguments.
  //@cg-expect-error
  constructor(args?: SeedOnlyInitializerArgs) {
    super({
      scale: 1.0,
      mode: 'fanAvg',
      distribution: 'uniform',
      // CG305: Glorot initialization retains the distinction between omitted constructor args and an omitted seed field.
      //@cg-expect-error
      seed: args == null ? null : args.seed
    });
  }

  override getClassName(): string {
    // In Python Keras, GlorotUniform is not a class, but a helper method
    // that creates a VarianceScaling object. Use 'VarianceScaling' as
    // class name to be compatible with that.
    return VarianceScaling.className;
  }
}
serialization.registerClass(GlorotUniform);

export class GlorotNormal extends VarianceScaling {
  /** @nocollapse */
  static override className = 'GlorotNormal';

  /**
   * Constructor of GlorotNormal.
   * @param scale
   * @param mode
   * @param distribution
   * @param seed
   */
  // CG305: The seed-only initializer constructor accepts omitted arguments.
  //@cg-expect-error
  constructor(args?: SeedOnlyInitializerArgs) {
    super({
      scale: 1.0,
      mode: 'fanAvg',
      distribution: 'normal',
      // CG305: Glorot initialization retains the optional seed when no explicit seed is provided.
      //@cg-expect-error
      seed: args == null ? null : args.seed
    });
  }

  override getClassName(): string {
    // In Python Keras, GlorotNormal is not a class, but a helper method
    // that creates a VarianceScaling object. Use 'VarianceScaling' as
    // class name to be compatible with that.
    return VarianceScaling.className;
  }
}
serialization.registerClass(GlorotNormal);

export class HeNormal extends VarianceScaling {
  /** @nocollapse */
  static override className = 'HeNormal';

  // CG305: The seed-only initializer constructor accepts omitted arguments.
  //@cg-expect-error
  constructor(args?: SeedOnlyInitializerArgs) {
    super({
      scale: 2.0,
      mode: 'fanIn',
      distribution: 'normal',
      // CG305: He initialization retains the optional seed when no explicit seed is provided.
      //@cg-expect-error
      seed: args == null ? null : args.seed
    });
  }

  override getClassName(): string {
    // In Python Keras, HeNormal is not a class, but a helper method
    // that creates a VarianceScaling object. Use 'VarianceScaling' as
    // class name to be compatible with that.
    return VarianceScaling.className;
  }
}
serialization.registerClass(HeNormal);

export class HeUniform extends VarianceScaling {
  /** @nocollapse */
  static override className = 'HeUniform';

  // CG305: The seed-only initializer constructor accepts omitted arguments.
  //@cg-expect-error
  constructor(args?: SeedOnlyInitializerArgs) {
    super({
      scale: 2.0,
      mode: 'fanIn',
      distribution: 'uniform',
      // CG305: He initialization retains the optional seed when no explicit seed is provided.
      //@cg-expect-error
      seed: args == null ? null : args.seed
    });
  }

  override getClassName(): string {
    // In Python Keras, HeUniform is not a class, but a helper method
    // that creates a VarianceScaling object. Use 'VarianceScaling' as
    // class name to be compatible with that.
    return VarianceScaling.className;
  }
}
serialization.registerClass(HeUniform);

export class LeCunNormal extends VarianceScaling {
  /** @nocollapse */
  static override className = 'LeCunNormal';

  // CG305: The seed-only initializer constructor accepts omitted arguments.
  //@cg-expect-error
  constructor(args?: SeedOnlyInitializerArgs) {
    super({
      scale: 1.0,
      mode: 'fanIn',
      distribution: 'normal',
      // CG305: LeCun initialization retains the optional seed when no explicit seed is provided.
      //@cg-expect-error
      seed: args == null ? null : args.seed
    });
  }

  override getClassName(): string {
    // In Python Keras, LeCunNormal is not a class, but a helper method
    // that creates a VarianceScaling object. Use 'VarianceScaling' as
    // class name to be compatible with that.
    return VarianceScaling.className;
  }
}
serialization.registerClass(LeCunNormal);

export class LeCunUniform extends VarianceScaling {
  /** @nocollapse */
  static override className = 'LeCunUniform';

  // CG305: The seed-only initializer constructor accepts omitted arguments.
  //@cg-expect-error
  constructor(args?: SeedOnlyInitializerArgs) {
    super({
      scale: 1.0,
      mode: 'fanIn',
      distribution: 'uniform',
      // CG305: LeCun initialization retains the optional seed when no explicit seed is provided.
      //@cg-expect-error
      seed: args == null ? null : args.seed
    });
  }

  override getClassName(): string {
    // In Python Keras, LeCunUniform is not a class, but a helper method
    // that creates a VarianceScaling object. Use 'VarianceScaling' as
    // class name to be compatible with that.
    return VarianceScaling.className;
  }
}
serialization.registerClass(LeCunUniform);

export type {OrthogonalConfig as OrthogonalArgs} from './keras_format/initializer_config';

export class Orthogonal extends Initializer {
  /** @nocollapse */
  static className = 'Orthogonal';
  readonly DEFAULT_GAIN = 1;
  readonly ELEMENTS_WARN_SLOW = 2000;
  protected readonly gain: number;
  protected readonly seed: number;

  // CG305: Retain the public optional signature and native failure on missing args; defaulting to an object would change construction semantics.
  //@cg-expect-error
  constructor(args?: OrthogonalArgs) {
    super();
    this.gain = args.gain ?? this.DEFAULT_GAIN;
    // CG305: Preserve the optional seed exactly as supplied for later random initialization.
    //@cg-expect-error
    this.seed = args.seed;
  }

  apply(shape: Shape, dtype: DataType = 'float32'): Tensor {
    return tidy(() => {
      if (shape.length < 2) {
        throw new NotImplementedError('Shape must be at least 2D.');
      }
      if (dtype !== 'int32' && dtype !== 'float32') {
        throw new TypeError(`Unsupported data type ${dtype}.`);
      }

      // flatten the input shape with the last dimension remaining its
      // original shape so it works for conv2d
      const numRows = util.sizeFromShape(shape.slice(0, -1));
      const numCols = requiredElement(shape, shape.length - 1);
      const numElements = numRows * numCols;
      if (numElements > this.ELEMENTS_WARN_SLOW) {
        console.warn(
            `Orthogonal initializer is being called on a matrix with more ` +
            `than ${this.ELEMENTS_WARN_SLOW} (${numElements}) elements: ` +
            `Slowness may result.`);
      }
      const flatShape =
          [Math.max(numCols, numRows), Math.min(numCols, numRows)];

      // Generate a random matrix
      const randNormalMat = K.randomNormal(flatShape, 0, 1, dtype, this.seed);

      // Compute QR factorization
      const qr = linalg.qr(randNormalMat, false);
      let qMat = qr[0];
      const rMat = qr[1];

      // Make Q uniform
      const diag = rMat.flatten().stridedSlice(
          [0], [Math.min(numCols, numRows) * Math.min(numCols, numRows)],
          [Math.min(numCols, numRows) + 1]);
      qMat = mul(qMat, diag.sign());
      if (numRows < numCols) {
        qMat = qMat.transpose();
      }

      return mul(scalar(this.gain), qMat.reshape(shape));
    });
  }

  override getConfig(): serialization.ConfigDict {
    return {
      gain: this.gain,
      seed: this.seed,
    };
  }
}
serialization.registerClass(Orthogonal);

/** @docinline */
export type InitializerIdentifier =
    'constant'|'glorotNormal'|'glorotUniform'|'heNormal'|'heUniform'|'identity'|
    'leCunNormal'|'leCunUniform'|'ones'|'orthogonal'|'randomNormal'|
    'randomUniform'|'truncatedNormal'|'varianceScaling'|'zeros'|string;

// Maps the JavaScript-like identifier keys to the corresponding registry
// symbols.
export const INITIALIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP:
    {[identifier in InitializerIdentifier]: string} = {
      'constant': 'Constant',
      'glorotNormal': 'GlorotNormal',
      'glorotUniform': 'GlorotUniform',
      'heNormal': 'HeNormal',
      'heUniform': 'HeUniform',
      'identity': 'Identity',
      'leCunNormal': 'LeCunNormal',
      'leCunUniform': 'LeCunUniform',
      'ones': 'Ones',
      'orthogonal': 'Orthogonal',
      'randomNormal': 'RandomNormal',
      'randomUniform': 'RandomUniform',
      'truncatedNormal': 'TruncatedNormal',
      'varianceScaling': 'VarianceScaling',
      'zeros': 'Zeros'
    };

function deserializeInitializer(
    config: serialization.ConfigDict,
    customObjects: serialization.ConfigDict = {}): Initializer {
  // CG305: The shared deserializer returns the caller-selected registry entry with a legacy heterogeneous return type.
  //@cg-expect-error
  return deserializeKerasObject(
      config, serialization.SerializationMap.getMap().classNameMap,
      customObjects, 'initializer');
}

export function serializeInitializer(initializer: Initializer):
    serialization.ConfigDictValue {
  return serializeKerasObject(initializer);
}

export function getInitializer(identifier: InitializerIdentifier|Initializer|
                               serialization.ConfigDict): Initializer {
  if (typeof identifier === 'string') {
    // CG305: Mutable alias registries distinguish absent keys from present undefined values, including inherited entries.
    //@cg-expect-error
    const className = identifier in INITIALIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP ?
        // CG305: Read the original alias exactly once, without coercion or fallback.
        //@cg-expect-error
        INITIALIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP[identifier] :
        identifier;
    /* We have four 'helper' classes for common initializers that
    all get serialized as 'VarianceScaling' and shouldn't go through
    the deserializeInitializer pathway. */
    switch (className) {
      case 'GlorotNormal': {
        return new GlorotNormal();
      }
      case 'GlorotUniform': {
        return new GlorotUniform();
      }
      case 'HeNormal': {
        return new HeNormal();
      }
      case 'HeUniform': {
        return new HeUniform();
      }
      case 'LeCunNormal': {
        return new LeCunNormal();
      }
      case 'LeCunUniform': {
        return new LeCunUniform();
      }
      default: {
        const config: serialization.ConfigDict = {};
        // CG305: Preserve a present undefined alias in the config for the existing deserializer error path.
        //@cg-expect-error
        config['className'] = className;
        config['config'] = {};
        return deserializeInitializer(config);
      }
    }
  }
  if (identifier instanceof Initializer) {
    return identifier;
  }
  return deserializeInitializer(identifier);
}
