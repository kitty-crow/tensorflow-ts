/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/* Original source: keras/callbacks.py */

import {BaseCallback} from './base_callbacks';
import {Container} from './engine/container';
import {LayersModel} from './engine/training';
import {NotImplementedError} from './errors';
import {Logs, resolveScalarsInLogs} from './logs';

export abstract class Callback extends BaseCallback {
  /** Instance of `keras.models.Model`. Reference of the model being trained. */
  override model: LayersModel = null;

  override setModel(model: Container): void {
    if (!(model instanceof LayersModel)) {
      throw new Error('model must be a LayersModel, not some other Container');
    }
    this.model = model;
  }
}

export interface EarlyStoppingCallbackArgs {
  /**
   * Quantity to be monitored.
   *
   * Defaults to 'val_loss'.
   */
  // CG305: Early stopping can use its default monitored metric.
  //@cg-expect-error
  monitor?: string;

  /**
   * Minimum change in the monitored quantity to qualify as improvement,
   * i.e., an absolute change of less than `minDelta` will count as no
   * improvement.
   *
   * Defaults to 0.
   */
  // CG305: Early stopping can use its default minimum delta.
  //@cg-expect-error
  minDelta?: number;

  /**
   * Number of epochs with no improvement after which training will be stopped.
   *
   * Defaults to 0.
   */
  // CG305: Early stopping can use its default patience.
  //@cg-expect-error
  patience?: number;

  /** Verbosity mode. */
  // CG305: Early stopping can use its default verbosity.
  //@cg-expect-error
  verbose?: number;

  /**
   * Mode: one of 'min', 'max', and 'auto'.
   * - In 'min' mode, training will be stopped when the quantity monitored has
   *   stopped decreasing.
   * - In 'max' mode, training will be stopped when the quantity monitored has
   *   stopped increasing.
   * - In 'auto' mode, the direction is inferred automatically from the name of
   *   the monitored quantity.
   *
   * Defaults to 'auto'.
   */
  // CG305: Early stopping can infer the optimization direction.
  //@cg-expect-error
  mode?: 'auto'|'min'|'max';

  /**
   * Baseline value of the monitored quantity.
   *
   * If specified, training will be stopped if the model doesn't show
   * improvement over the baseline.
   */
  // CG305: Early stopping need not have a baseline.
  //@cg-expect-error
  baseline?: number;

  /**
   * Whether to restore model weights from the epoch with the best value
   * of the monitored quantity. If `False`, the model weights obtained at the
   * last step of training are used.
   *
   * **`True` is not supported yet.**
   */
  // CG305: Early stopping need not restore the best weights.
  //@cg-expect-error
  restoreBestWeights?: boolean;
}

function less(currVal: number, prevVal: number) {
  return currVal < prevVal;
}

function greater(currVal: number, prevVal: number) {
  return currVal > prevVal;
}

/**
 * A Callback that stops training when a monitored quantity has stopped
 * improving.
 */
export class EarlyStopping extends Callback {
  protected readonly monitor: string;
  protected readonly minDelta: number;
  protected readonly patience: number;
  protected readonly baseline: number;
  protected readonly verbose: number;
  protected readonly mode: 'auto'|'min'|'max';

  protected monitorFunc: (currVal: number, prevVal: number) => boolean;

  private wait: number;
  private stoppedEpoch: number;
  private best: number;

  /** Early stopping minimises loss and maximises accuracy by default. The
   * selected comparison determines the sign of minDelta so that the same
   * threshold denotes a required improvement in either direction.
   */
  // CG305: Early stopping can be constructed with default arguments.
  //@cg-expect-error
  constructor(args?: EarlyStoppingCallbackArgs) {
    super();
    if (args == null) {
      args = {};
    }
    // Restoring a checkpoint requires owning a separate set of model weights;
    // the current callback only tracks the scalar optimum, not those weights.
    // CG305: Restoring best weights is opt-in.
    //@cg-expect-error
    if (args.restoreBestWeights) {
      throw new NotImplementedError(
          'restoreBestWeights = True is not implemented in EarlyStopping yet.');
    }

    // CG305: The monitored metric defaults to val_loss.
    //@cg-expect-error
    this.monitor = args.monitor || 'val_loss';
    // CG305: Minimum delta defaults to zero.
    //@cg-expect-error
    this.minDelta = Math.abs(args.minDelta || 0);
    // CG305: Patience defaults to zero.
    //@cg-expect-error
    this.patience = args.patience || 0;
    // CG305: Verbosity defaults to zero.
    //@cg-expect-error
    this.verbose = args.verbose || 0;
    // CG305: Mode defaults to automatic selection.
    //@cg-expect-error
    this.mode = args.mode || 'auto';
    // CG305: An absent baseline means no baseline is configured.
    //@cg-expect-error
    this.baseline = args.baseline;

    if (['auto', 'min', 'max'].indexOf(this.mode) === -1) {
      console.warn(
          `EarlyStopping mode '${this.mode}' is invalid. ` +
          `Falling back to mode 'auto'.`);
      this.mode = 'auto';
    }

    switch (this.mode) {
      case 'min':
        this.monitorFunc = less;
        break;
      case 'max':
        this.monitorFunc = greater;
        break;
      default:
        // Accuracy metrics are maximised; losses and other monitored quantities
        // are minimised unless the caller explicitly selects the opposite mode.
        this.monitorFunc = this.monitor.indexOf('acc') !== -1 ? greater : less;
        break;
    }

    // The comparison is against current - minDelta, so minimisation needs
    // the opposite sign to enforce the same absolute improvement threshold.
    if (this.monitorFunc === less) {
      this.minDelta *= -1;
    }
  }

  // CG305: Training-begin callbacks can receive no logs.
  //@cg-expect-error
  override async onTrainBegin(logs?: Logs) {
    this.wait = 0;
    this.stoppedEpoch = 0;
    if (this.baseline != null) {
      this.best = this.baseline;
    } else {
      this.best = this.monitorFunc === less ? Infinity : -Infinity;
    }
  }

  // CG305: Epoch-end callbacks can receive no logs.
  //@cg-expect-error
  override async onEpochEnd(epoch: number, logs?: Logs) {
    await resolveScalarsInLogs(logs);
    const current = this.getMonitorValue(logs) ?? null;
    if (current == null) {
      return;
    }

    if (this.monitorFunc(current - this.minDelta, this.best)) {
      this.best = current;
      this.wait = 0;
      // TODO(cais): Logic for restoreBestWeights.
      return;
    }
    this.wait++;
    if (this.wait >= this.patience) {
      this.stoppedEpoch = epoch;
      this.model.stopTraining = true;
    }
    // TODO(cais): Logic for restoreBestWeights.
  }

  // CG305: Training-end callbacks can receive no logs.
  //@cg-expect-error
  override async onTrainEnd(logs?: Logs) {
    if (this.stoppedEpoch > 0 && this.verbose) {
      console.log(`Epoch ${this.stoppedEpoch}: early stopping.`);
    }
  }

  private getMonitorValue(logs: Logs) {
    if (logs == null) {
      logs = {};
    }
    const monitorValue = logs[this.monitor] ?? null;
    if (monitorValue == null) {
      console.warn(
          `Metric for EarlyStopping ${this.monitor} is not available. ` +
          `Available metrics are: ${Object.keys(logs)}`);
    }
    return monitorValue;
  }
}

/**
 * Factory function for a Callback that stops training when a monitored
 * quantity has stopped improving.
 *
 * Early stopping is a type of regularization, and protects model against
 * overfitting.
 *
 * The following example based on fake data illustrates how this callback
 * can be used during `tf.LayersModel.fit()`:
 *
 * ```js
 * const model = tf.sequential();
 * model.add(tf.layers.dense({
 *   units: 3,
 *   activation: 'softmax',
 *   kernelInitializer: 'ones',
 *   inputShape: [2]
 * }));
 * const xs = tf.tensor2d([1, 2, 3, 4], [2, 2]);
 * const ys = tf.tensor2d([[1, 0, 0], [0, 1, 0]], [2, 3]);
 * const xsVal = tf.tensor2d([4, 3, 2, 1], [2, 2]);
 * const ysVal = tf.tensor2d([[0, 0, 1], [0, 1, 0]], [2, 3]);
 * model.compile(
 *     {loss: 'categoricalCrossentropy', optimizer: 'sgd', metrics: ['acc']});
 *
 * // Without the EarlyStopping callback, the val_acc value would be:
 * //   0.5, 0.5, 0.5, 0.5, ...
 * // With val_acc being monitored, training should stop after the 2nd epoch.
 * const history = await model.fit(xs, ys, {
 *   epochs: 10,
 *   validationData: [xsVal, ysVal],
 *   callbacks: tf.callbacks.earlyStopping({monitor: 'val_acc'})
 * });
 *
 * // Expect to see a length-2 array.
 * console.log(history.history.val_acc);
 * ```
 *
 * @doc {
 *   heading: 'Callbacks',
 *   namespace: 'callbacks'
 * }
 */
// CG305: The public early stopping factory accepts omitted arguments.
//@cg-expect-error
export function earlyStopping(args?: EarlyStoppingCallbackArgs) {
  return new EarlyStopping(args);
}

export const callbacks = {earlyStopping};
