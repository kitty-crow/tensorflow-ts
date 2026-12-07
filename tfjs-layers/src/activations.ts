/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

// Layer activation functions
import * as tfc from '@tensorflow/tfjs-core';
import {serialization, Tensor, tidy} from '@tensorflow/tfjs-core';
import * as K from './backend/tfjs_backend';
import {ActivationIdentifier} from './keras_format/activation_config';
import {deserializeKerasObject} from './utils/generic_utils';

/**
 * Base class for Activations.
 *
 * Special note: due to cross-language compatibility reasons, the
 * static readonly className field in this family of classes must be set to
 * the initialLowerCamelCase name of the activation.
 */
export abstract class Activation extends serialization.Serializable {
  // CG305: Each activation defines its own optional axis or parameter default; omitted values remain part of the public contract.
  //@cg-expect-error
  abstract apply(tensor: Tensor, axis?: number): Tensor;
  getConfig(): serialization.ConfigDict {
    return {};
  }
}

/** Bind stateless activation strategies once per instance, including detached calls. */
abstract class UnaryActivation extends Activation {
  protected constructor(private readonly transform: (x: Tensor) => Tensor) {
    super();
    // A detached invocation must retain the selected strategy. An overriding
    // subclass can still supply its own prototype implementation.
    if (this.apply === UnaryActivation.prototype.apply) {
      this.apply = transform;
    }
  }

  apply(x: Tensor): Tensor {
    return this.transform(x);
  }
}

/** Activations whose second argument has a class-specific default. */
abstract class TunableActivation extends Activation {
  protected constructor(
      private readonly transform: (x: Tensor, parameter: number) => Tensor,
      private readonly defaultValue: number) {
    super();
    if (this.apply === TunableActivation.prototype.apply) {
      this.apply = (x: Tensor, parameter: number = defaultValue) => transform(x, parameter);
    }
  }

  apply(x: Tensor, parameter = this.defaultValue): Tensor {
    return this.transform(x, parameter);
  }
}

function relu6Transform(x: Tensor): Tensor {
  return tidy(() => tfc.minimum(6.0, tfc.relu(x)));
}

function geluTransform(x: Tensor): Tensor {
  return tidy(() => {
    return tfc.tidy(() => {
      const sqrtTwo = Math.sqrt(2);
      // Compute Φ(x) using the erf function
      const cdf = tfc.mul(0.5, tfc.add(1, tfc.erf(tfc.div(x, sqrtTwo))));
      // Compute GELU(x) = x * Φ(x)
      return tfc.mul(x, cdf);
    });
  });
}

function geluNewTransform(x: Tensor): Tensor {
  return tidy(() => {
    return tfc.mul(
      0.5,
      tfc.mul(
        x,
        tfc.add(
            1,
            tfc.tanh(
              tfc.mul(
                tfc.sqrt(tfc.div(2, Math.PI)),
                tfc.add(x, tfc.mul(0.044715, tfc.pow(x, 3)))
                )
            )
        )
      )
    );
  });
}

function mishTransform(x: Tensor): Tensor {
  return tidy(() => tfc.mul(x, tfc.tanh(tfc.softplus(x))));
}

function swishTransform(x: Tensor, alpha: number): Tensor {
  return tidy(() => tfc.mul(tfc.sigmoid(tfc.mul(x, alpha)), x));
}

/**
 * Exponential linear unit (ELU).
 * Reference: https://arxiv.org/abs/1511.07289
 */
export class Elu extends TunableActivation {
  /** @nocollapse */
  static readonly className = 'elu';
  /**
   * Calculate the activation function.
   *
   * @param x: Input.
   * @param alpha: Scaling factor the negative section.
   * @return Output of the ELU activation.
   */
  constructor() {
    super(K.elu, 1);
  }
}
serialization.registerClass(Elu);

/**
 * Scaled Exponential Linear Unit. (Klambauer et al., 2017).
 * Reference: Self-Normalizing Neural Networks, https://arxiv.org/abs/1706.02515
 * Notes:
 *   - To be used together with the initialization "lecunNormal".
 *   - To be used together with the dropout variant "AlphaDropout".
 */
export class Selu extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'selu';
  constructor() {
    super(tfc.selu);
  }
}
serialization.registerClass(Selu);

/**
 *  Rectified linear unit
 */
export class Relu extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'relu';
  constructor() {
    super(tfc.relu);
  }
}
serialization.registerClass(Relu);

/**
 * Rectified linear unit activation maxing out at 6.0.
 */
export class Relu6 extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'relu6';
  constructor() {
    super(relu6Transform);
  }
}
serialization.registerClass(Relu6);

//* Linear activation (no-op) */
export class Linear extends Activation {
  /** @nocollapse */
  static readonly className = 'linear';
  apply(x: Tensor): Tensor {
    return x;
  }
}
serialization.registerClass(Linear);

/**
 * Sigmoid activation function.
 */
export class Sigmoid extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'sigmoid';
  constructor() {
    super(tfc.sigmoid);
  }
}
serialization.registerClass(Sigmoid);

/**
 * Segment-wise linear approximation of sigmoid.
 */
export class HardSigmoid extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'hardSigmoid';
  constructor() {
    super(K.hardSigmoid);
  }
}
serialization.registerClass(HardSigmoid);

/**
 * Softplus activation function.
 */
export class Softplus extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'softplus';
  constructor() {
    super(tfc.softplus);
  }
}
serialization.registerClass(Softplus);

/**
 * Softsign activation function.
 */
export class Softsign extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'softsign';
  constructor() {
    super(K.softsign);
  }
}
serialization.registerClass(Softsign);

/**
 * Hyperbolic tangent function.
 */
export class Tanh extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'tanh';
  constructor() {
    super(tfc.tanh);
  }
}
serialization.registerClass(Tanh);

/**
 * Softmax activation function
 */
export class Softmax extends TunableActivation {
  /** @nocollapse */
  static readonly className = 'softmax';
  /**
   * Calculate the activation function.
   *
   * @param x Tensor.
   * @param axis Integer, axis along which the softmax normalization is applied.
   * Invalid if < 2, as softmax across 1 (the batch dimension) is assumed to be
   * an error.
   *
   * @returns a Tensor of the same shape as x
   *
   * @throws ValueError: In case `dim(x) < 2`.
   */
  constructor() {
    super(tfc.softmax, -1);
  }
}
serialization.registerClass(Softmax);

/**
 * Log softmax activation function
 */
export class LogSoftmax extends TunableActivation {
  /** @nocollapse */
  static readonly className = 'logSoftmax';
  /**
   * Calculate the activation function of log softmax:
   * log( exp(x_i) / sum(exp(x)) )
   *
   * @param x Tensor.
   * @param axis Integer, axis along which the softmax normalization is applied.
   * Invalid if < 2, as softmax across 1 (the batch dimension) is assumed to be
   * an error.
   *
   * @returns a Tensor of the same shape as x
   *
   * @throws ValueError: In case `dim(x) < 2`.
   */
  constructor() {
    super(tfc.logSoftmax, -1);
  }
}
serialization.registerClass(LogSoftmax);

/**
 * Gelu activation function
 */
export class Gelu extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'gelu';
  /**
   * Calculate the activation function.
   *
   * @param x Tensor.
   * @returns a Tensor of the same shape as x
   */
  constructor() {
    super(geluTransform);
  }
}
serialization.registerClass(Gelu);

/**
 * GeluNew activation function
 */
export class GeluNew extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'gelu_new';
  /**
   * Calculate the activation function.
   *
   * @param x Tensor.
   * @returns a Tensor of the same shape as x
   */
  constructor() {
    super(geluNewTransform);
  }
}
serialization.registerClass(GeluNew);

/**
 * Mish activation function
 */
export class Mish extends UnaryActivation {
  /** @nocollapse */
  static readonly className = 'mish';
  /**
   * Calculate the activation function.
   *
   * @param x Tensor.
   * @returns a Tensor of the same shape as x
   */
  constructor() {
    super(mishTransform);
  }
}
serialization.registerClass(Mish);

/**
 * Swish activation function
 */
export class Swish extends TunableActivation {
  /** @nocollapse */
  static readonly className = 'swish';
  /**
   * Calculate the activation function.
   *
   * @param x Tensor.
   * @param alpha Scaling factor for the sigmoid function.
   * @returns a Tensor of the same shape as x
   */
  constructor() {
    super(swishTransform, 1);
  }
}
serialization.registerClass(Swish);

export function serializeActivation(activation: Activation): string {
  return activation.getClassName();
}

export function deserializeActivation(
    config: serialization.ConfigDict,
    customObjects: serialization.ConfigDict = {}): Activation {
  // CG305: The legacy open registry may return arbitrary custom factory results; preserve them without imposing an instanceof check.
  //@cg-expect-error
  return deserializeKerasObject(
      config, serialization.SerializationMap.getMap().classNameMap,
      customObjects, 'activation');
}

export function getActivation(identifier: ActivationIdentifier|
                              serialization.ConfigDict|Activation): Activation {
  if (identifier == null) {
    const config: serialization.ConfigDict = {};
    config['className'] = 'linear';
    config['config'] = {};
    return deserializeActivation(config);
  }
  if (typeof identifier === 'string') {
    const config: serialization.ConfigDict = {};
    config['className'] = identifier;
    config['config'] = {};
    return deserializeActivation(config);
  }
  if (identifier instanceof Activation) {
    return identifier;
  } else {
    return deserializeActivation(identifier);
  }
}
