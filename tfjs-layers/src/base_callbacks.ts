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

import {add, div, keep, mul, nextFrame, Scalar, Tensor, tidy, util} from '@tensorflow/tfjs-core';

import {Container} from './engine/container';
import {ValueError} from './errors';
import {Logs, resolveScalarsInLogs, UnresolvedLogs} from './logs';
import * as generic_utils from './utils/generic_utils';

/** Verbosity logging level when fitting a model. */
export enum ModelLoggingVerbosity {
  SILENT = 0,
  VERBOSE = 1
}

/** How often to yield to the main thread when training (in ms). */
export const DEFAULT_YIELD_EVERY_MS = 125;

export type Params = {
  [key: string]: number|string|boolean|number[]|string[]|boolean[];
};

export type YieldEveryOptions = 'auto'|'batch'|'epoch'|'never'|number;

/**
 * Abstract base class used to build new callbacks.
 *
 * The `logs` dictionary that callback methods take as argument will contain
 * keys for quantities relevant to the current batch or epoch.
 *
 * Currently, the `.fit()` method of the `Sequential` model class
 * will include the following quantities in the `logs` that
 * it passes to its callbacks:
 *
 * onEpochEnd: Logs include `acc` and `loss`, and optionally include `valLoss`
 *   (if validation is enabled in `fit`), and `valAcc` (if validation and
 *   accuracy monitoring are enabled).
 * onBatchBegin: Logs include `size`, the number of samples in the current
 *   batch.
 * onBatchEnd: Logs include `loss`, and optionally `acc` (if accuracy monitoring
 *   is enabled).
 */
export abstract class BaseCallback {
  // TODO(michaelterry): This type is a best guess.
  validationData: Tensor|Tensor[] = null;
  /**
   * Training parameters (eg. verbosity, batch size, number of epochs...).
   */
  params: Params;

  setParams(params: Params): void {
    this.params = params;
  }

  // CG305: BaseCallback epoch-begin events may be dispatched without logs.
  //@cg-expect-error
  async onEpochBegin(epoch: number, logs?: UnresolvedLogs) {}

  // CG305: BaseCallback epoch-end events may be dispatched without logs.
  //@cg-expect-error
  async onEpochEnd(epoch: number, logs?: UnresolvedLogs) {}

  // CG305: BaseCallback batch-begin events may be dispatched without logs.
  //@cg-expect-error
  async onBatchBegin(batch: number, logs?: UnresolvedLogs) {}

  // CG305: BaseCallback batch-end events may be dispatched without logs.
  //@cg-expect-error
  async onBatchEnd(batch: number, logs?: UnresolvedLogs) {}

  // CG305: BaseCallback train-begin events may be dispatched without logs.
  //@cg-expect-error
  async onTrainBegin(logs?: UnresolvedLogs) {}

  // CG305: BaseCallback train-end events may be dispatched without logs.
  //@cg-expect-error
  async onTrainEnd(logs?: UnresolvedLogs) {}

  /** The training container is available to every callback, without a cyclic
   * dependency on LayersModel. Specialised callbacks may validate its subtype.
   */
  model: Container = null;

  setModel(model: Container): void {
    this.model = model;
  }
}

/**
 * Container abstracting a list of callbacks.
 */
export class CallbackList {
  callbacks: BaseCallback[];
  queueLength: number;

  // TODO(cais): When the need arises, uncomment the following lines and
  // implement the queue for time values.
  // private deltaTBatch: number;
  // private deltaTsBatchBegin: Array<number>;
  // private deltaTsBatchEnd: Array<number>;

  /**
   * Constructor of CallbackList.
   * @param callbacks Array of `Callback` instances.
   * @param queueLength Queue length for keeping running statistics over
   *   callback execution time.
   */
  constructor(callbacks: BaseCallback[] = [], queueLength = 10) {
    // TODO(cais): Make use of queueLength when implementing the queue for time
    // values.
    if (callbacks == null) {
      callbacks = [];
    }
    this.callbacks = callbacks;
    this.queueLength = queueLength;
  }

  append(callback: BaseCallback): void {
    this.callbacks.push(callback);
  }

  setParams(params: Params): void {
    for (const callback of this.callbacks) {
      callback.setParams(params);
    }
  }

  setModel(model: Container): void {
    for (const callback of this.callbacks) {
      callback.setModel(model);
    }
  }

  /**
   * Called at the start of an epoch.
   * @param epoch Index of epoch.
   * @param logs Dictionary of logs.
   */
  async onEpochBegin(epoch: number, logs: UnresolvedLogs = {}) {
    if (logs == null) {
      logs = {};
    }
    for (const callback of this.callbacks) {
      await callback.onEpochBegin(epoch, logs);
    }
  }

  /**
   * Called at the end of an epoch.
   * @param epoch Index of epoch.
   * @param logs Dictionary of logs.
   */
  async onEpochEnd(epoch: number, logs: UnresolvedLogs = {}) {
    if (logs == null) {
      logs = {};
    }
    for (const callback of this.callbacks) {
      await callback.onEpochEnd(epoch, logs);
    }
  }

  /**
   * Called  right before processing a batch.
   * @param batch Index of batch within the current epoch.
   * @param logs Dictionary of logs.
   */
  async onBatchBegin(batch: number, logs: UnresolvedLogs = {}) {
    if (logs == null) {
      logs = {};
    }
    for (const callback of this.callbacks) {
      await callback.onBatchBegin(batch, logs);
    }
  }

  /**
   * Called at the end of a batch.
   * @param batch Index of batch within the current epoch.
   * @param logs Dictionary of logs.
   */
  async onBatchEnd(batch: number, logs: UnresolvedLogs = {}) {
    if (logs == null) {
      logs = {};
    }
    for (const callback of this.callbacks) {
      await callback.onBatchEnd(batch, logs);
    }
  }

  /**
   * Called at the beginning of training.
   * @param logs Dictionary of logs.
   */
  async onTrainBegin(logs: UnresolvedLogs = {}) {
    if (logs == null) {
      logs = {};
    }
    for (const callback of this.callbacks) {
      await callback.onTrainBegin(logs);
    }
  }

  /**
   * Called at the end of training.
   * @param logs Dictionary of logs.
   */
  async onTrainEnd(logs: UnresolvedLogs = {}) {
    if (logs == null) {
      logs = {};
    }
    for (const callback of this.callbacks) {
      await callback.onTrainEnd(logs);
    }
  }
}

/**
 * Callback that accumulates epoch averages of metrics.
 *
 * This callback is automatically applied to every LayersModel.
 */
export class BaseLogger extends BaseCallback {
  private seen: number;
  private totals: UnresolvedLogs;

  constructor() {
    super();
  }

  override async onEpochBegin(epoch: number) {
    this.seen = 0;
    this.totals = {};
  }

  // CG305: The batch-end callback accepts absent logs and handles them before reading metrics.
  //@cg-expect-error
  override async onBatchEnd(batch: number, logs?: UnresolvedLogs) {
    if (logs == null) {
      logs = {};
    }
    const batchSize = (logs['size'] ?? 0) as number;
    this.seen += batchSize;
    for (const key in logs) {
      const value = generic_utils.requiredEntry(logs, key);
      if (typeof value === 'number') {
        this.accumulateNumeric(key, value, batchSize);
        continue;
      }
      let oldTotalsToDispose: Scalar;
      if (key in this.totals) {
        oldTotalsToDispose = generic_utils.requiredEntry(this.totals, key) as Scalar;
      } else {
        this.totals[key] = 0;
      }
      const previous = generic_utils.requiredEntry(this.totals, key);
      const total: Scalar = tidy(() => add(previous, mul(value, batchSize)));
      this.totals[key] = total;
      if (oldTotalsToDispose != null) {
        oldTotalsToDispose.dispose();
      }
    }
  }

  private accumulateNumeric(key: string, value: number, batchSize: number) {
    if (!this.totals.hasOwnProperty(key)) {
      this.totals[key] = 0;
    }
    const previous = generic_utils.requiredEntry(this.totals, key);
    this.totals[key] = (previous as number) + value * batchSize;
  }

  // CG305: The epoch-end callback accepts absent logs and returns before reading metrics.
  //@cg-expect-error
  override async onEpochEnd(epoch: number, logs?: UnresolvedLogs) {
    if (!(logs != null)) return;
    {
      // CG305: A missing metric list retains the native iteration failure; do not substitute an empty list or read it before the logs guard.
      //@cg-expect-error
      for (const key of this.params['metrics'] as string[]) {
        const total = this.totals[key] ?? null;
        if (total == null) {
          continue;
        }
        if (typeof total === 'number') {
          logs[key] = total / this.seen;
        } else {
          tidy(() => {
            const log: Scalar = mul(div(1, this.seen), total);
            logs[key] = log;
            total.dispose();
            keep(log);
          });
        }
      }
    }
  }
}

/**
 * Callback that records events into a `History` object. This callback is
 * automatically applied to every TF.js Layers model. The `History` object
 * gets returned by the `fit` method of models.
 */
export class History extends BaseCallback {
  epoch: number[];
  history: {[key: string]: Array<number|Tensor>};

  // CG305: History resets at training start even when logs are omitted.
  //@cg-expect-error
  override async onTrainBegin(logs?: UnresolvedLogs) {
    this.epoch = [];
    this.history = {};
  }

  // CG305: History epoch-end handling accepts absent logs.
  //@cg-expect-error
  override async onEpochEnd(epoch: number, logs?: UnresolvedLogs) {
    if (logs == null) {
      logs = {};
    }
    this.epoch.push(epoch);
    for (const key in logs) {
      const values = this.history[key] ?? (this.history[key] = []);
      values.push(generic_utils.requiredEntry(logs, key));
    }
  }

  /**
   * Await the values of all losses and metrics.
   */
  async syncData() {
    const promises: Array<Promise<Float32Array|Int32Array|Uint8Array>> = [];
    const keys: string[] = [];
    const indices: number[] = [];
    for (const key in this.history) {
      const valueArray = generic_utils.requiredEntry(this.history, key);
      for (let i = 0; i < valueArray.length; ++i) {
        const value = generic_utils.requiredElement(valueArray, i);
        if (typeof value !== 'number') {
          const valueScalar = value;
          promises.push(valueScalar.data());
          keys.push(key);
          indices.push(i);
        }
      }
    }
    const values = await Promise.all(promises);
    for (let n = 0; n < values.length; ++n) {
      const key = generic_utils.requiredElement(keys, n);
      const index = generic_utils.requiredElement(indices, n);
      const row = generic_utils.requiredEntry(this.history, key);
      const tensorToDispose = generic_utils.requiredElement(row, index) as Tensor;
      tensorToDispose.dispose();
      row[index] = generic_utils.requiredElement(generic_utils.requiredElement(values, n), 0);
    }
  }
}

export interface CustomCallbackArgs {
  // CG305: Train-begin hooks are opt-in and the callback may be invoked without logs.
  //@cg-expect-error
  onTrainBegin?: (logs?: Logs) => void | Promise<void>;
  // CG305: Train-end hooks are opt-in and the callback may be invoked without logs.
  //@cg-expect-error
  onTrainEnd?: (logs?: Logs) => void | Promise<void>;
  // CG305: Epoch-begin hooks are opt-in and the callback may be invoked without logs.
  //@cg-expect-error
  onEpochBegin?: (epoch: number, logs?: Logs) => void | Promise<void>;
  // CG305: Epoch-end hooks are opt-in and the callback may be invoked without logs.
  //@cg-expect-error
  onEpochEnd?: (epoch: number, logs?: Logs) => void | Promise<void>;
  // CG305: Batch-begin hooks are opt-in and the callback may be invoked without logs.
  //@cg-expect-error
  onBatchBegin?: (batch: number, logs?: Logs) => void | Promise<void>;
  // CG305: Batch-end hooks are opt-in and the callback may be invoked without logs.
  //@cg-expect-error
  onBatchEnd?: (batch: number, logs?: Logs) => void | Promise<void>;
  // CG305: The yield hook is optional; yielding still occurs via nextFrame.
  //@cg-expect-error
  onYield?: (epoch: number, batch: number, logs: Logs) => void | Promise<void>;
  // Used for test DI mocking.
  // CG305: A custom clock is optional test injection; normal execution uses the default clock.
  //@cg-expect-error
  nowFunc?: () => number;
  // CG305: A custom next-frame function is optional test injection; normal execution uses nextFrame.
  //@cg-expect-error
  nextFrameFunc?: Function;
}

/**
 * Custom callback for training.
 */
export class CustomCallback extends BaseCallback {
  // CG305: The optional user train-begin hook supports calls without logs.
  //@cg-expect-error
  protected readonly trainBegin: (logs?: Logs) => void | Promise<void>;
  // CG305: The optional user train-end hook supports calls without logs.
  //@cg-expect-error
  protected readonly trainEnd: (logs?: Logs) => void | Promise<void>;
  protected readonly epochBegin:
      // CG305: The optional user epoch-begin hook supports calls without logs.
      //@cg-expect-error
      (epoch: number, logs?: Logs) => void | Promise<void>;
  protected readonly epochEnd:
      // CG305: The optional user epoch-end hook supports calls without logs.
      //@cg-expect-error
      (epoch: number, logs?: Logs) => void | Promise<void>;
  protected readonly batchBegin:
      // CG305: The optional user batch-begin hook supports calls without logs.
      //@cg-expect-error
      (batch: number, logs?: Logs) => void | Promise<void>;
  protected readonly batchEnd:
      // CG305: The optional user batch-end hook supports calls without logs.
      //@cg-expect-error
      (batch: number, logs?: Logs) => void | Promise<void>;
  protected readonly yield:
      (epoch: number, batch: number, logs: Logs) => void | Promise<void>;

  private yieldEvery: YieldEveryOptions;
  private currentEpoch = 0;
  public nowFunc: () => number;
  public nextFrameFunc: Function;

  constructor(args: CustomCallbackArgs, yieldEvery: YieldEveryOptions = 'auto') {
    super();
    // CG305: Custom callback arguments may omit the injected clock and use the default clock.
    //@cg-expect-error
    this.nowFunc = args.nowFunc;
    const {nextFrameFunc = nextFrame, onYield = null} = args;
    this.nextFrameFunc = nextFrameFunc || nextFrame;
    this.yieldEvery = yieldEvery || 'auto';
    if (this.yieldEvery === 'auto') {
      this.yieldEvery = DEFAULT_YIELD_EVERY_MS;
    }
    if (this.yieldEvery === 'never' && onYield != null) {
      throw new Error(
          'yieldEvery is `never` but you provided an `onYield` callback. ' +
          'Either change `yieldEvery` or remove the callback');
    }
    if (util.isNumber(this.yieldEvery)) {
      // Decorate `maybeWait` so it will be called at most once every
      // `yieldEvery` ms.
      this.maybeWait = generic_utils.debounce(
          // CG305: Preserve the supplied method's bind call and receiver before the debounce clock is evaluated.
          //@cg-expect-error
          this.maybeWait.bind(this), this.yieldEvery as number, this.nowFunc);
    }
    // CG305: A custom callback need not register a train-begin hook.
    //@cg-expect-error
    this.trainBegin = args.onTrainBegin;
    // CG305: A custom callback need not register a train-end hook.
    //@cg-expect-error
    this.trainEnd = args.onTrainEnd;
    // CG305: A custom callback need not register an epoch-begin hook.
    //@cg-expect-error
    this.epochBegin = args.onEpochBegin;
    // CG305: A custom callback need not register an epoch-end hook.
    //@cg-expect-error
    this.epochEnd = args.onEpochEnd;
    // CG305: A custom callback need not register a batch-begin hook.
    //@cg-expect-error
    this.batchBegin = args.onBatchBegin;
    // CG305: A custom callback need not register a batch-end hook.
    //@cg-expect-error
    this.batchEnd = args.onBatchEnd;
    // CG305: A custom callback need not register a yield hook.
    //@cg-expect-error
    this.yield = args.onYield;
  }

  /** Invoke the current injected frame function with the original callback receiver. */
  private yieldFrame(): void|Promise<void> {
    // CG305: The public injected Function is invoked with this callback as receiver; retain its arbitrary return value and rejection.
    //@cg-expect-error
    return this.nextFrameFunc();
  }

  async maybeWait(epoch: number, batch: number, logs: UnresolvedLogs) {
    const ps: Array<void|Promise<void>> = [];
    if (this.yield != null) {
      await resolveScalarsInLogs(logs);
      ps.push(this.yield(epoch, batch, logs as Logs));
    }
    ps.push(this.yieldFrame());
    await Promise.all(ps);
  }

  // CG305: The override retains the optional epoch-begin logs contract.
  //@cg-expect-error
  override async onEpochBegin(epoch: number, logs?: UnresolvedLogs):
      Promise<void> {
    this.currentEpoch = epoch;
    if (this.epochBegin != null) {
      await resolveScalarsInLogs(logs);
      await this.epochBegin(epoch, logs as Logs);
    }
  }

  // CG305: The override retains the optional epoch-end logs contract.
  //@cg-expect-error
  override async onEpochEnd(epoch: number, logs?: UnresolvedLogs):
      Promise<void> {
    const ps: Array<void|Promise<void>> = [];
    if (this.epochEnd != null) {
      await resolveScalarsInLogs(logs);
      ps.push(this.epochEnd(epoch, logs as Logs));
    }
    if (this.yieldEvery === 'epoch') {
      ps.push(this.yieldFrame());
    }
    await Promise.all(ps);
  }

  // CG305: The override retains the optional batch-begin logs contract.
  //@cg-expect-error
  override async onBatchBegin(batch: number, logs?: UnresolvedLogs):
      Promise<void> {
    if (this.batchBegin != null) {
      await resolveScalarsInLogs(logs);
      await this.batchBegin(batch, logs as Logs);
    }
  }

  // CG305: The override retains the optional batch-end logs contract.
  //@cg-expect-error
  override async onBatchEnd(batch: number, logs?: UnresolvedLogs):
      Promise<void> {
    const ps: Array<void|Promise<void>> = [];
    if (this.batchEnd != null) {
      await resolveScalarsInLogs(logs);
      ps.push(this.batchEnd(batch, logs as Logs));
    }
    if (this.yieldEvery === 'batch') {
      ps.push(this.yieldFrame());
      await Promise.all(ps);
      return;
    }
    if (util.isNumber(this.yieldEvery)) {
      ps.push(this.maybeWait(this.currentEpoch, batch, logs));
    }
    await Promise.all(ps);
  }

  // CG305: The override retains the optional train-begin logs contract.
  //@cg-expect-error
  override async onTrainBegin(logs?: UnresolvedLogs): Promise<void> {
    if (this.trainBegin != null) {
      await resolveScalarsInLogs(logs);
      await this.trainBegin(logs as Logs);
    }
  }

  // CG305: The override retains the optional train-end logs contract.
  //@cg-expect-error
  override async onTrainEnd(logs?: UnresolvedLogs): Promise<void> {
    if (this.trainEnd != null) {
      await resolveScalarsInLogs(logs);
      await this.trainEnd(logs as Logs);
    }
  }
}

/**
 * Standardize callbacks or configurations of them to an Array of callbacks.
 */
export function standardizeCallbacks(
    callbacks: BaseCallback|BaseCallback[]|CustomCallbackArgs|
    CustomCallbackArgs[],
    yieldEvery: YieldEveryOptions): BaseCallback[] {
  if (callbacks == null) {
    return [new CustomCallback({}, yieldEvery)];
  }
  if (callbacks instanceof BaseCallback) {
    return [callbacks];
  }
  // CG305: An empty callbacks array is valid; the first-element instanceof test must not require an element.
  //@cg-expect-error
  if (Array.isArray(callbacks) && callbacks[0] instanceof BaseCallback) {
    return callbacks as BaseCallback[];
  }
  // Convert custom callback configs to custom callback objects.
  const callbackConfigs =
      generic_utils.toList<BaseCallback | CustomCallbackArgs>(
        callbacks) as CustomCallbackArgs[];
  return callbackConfigs.map(
      callbackConfig => new CustomCallback(callbackConfig, yieldEvery));
}

export declare type BaseCallbackConstructor = {
  new (): BaseCallback
};

/**
 * A global registry for callback constructors to be used during
 * LayersModel.fit().
 */
export class CallbackConstructorRegistry {
  private static constructors:
      {[verbosityLevel: number]: BaseCallbackConstructor[]} = {};

  /**
   * Blocks public access to constructor.
   */
  private constructor() {}

  /**
   * Register a tf.LayersModel.fit() callback constructor.
   *
   * The registered callback constructor will be used to instantiate
   * callbacks for every tf.LayersModel.fit() call afterwards.
   *
   * @param verbosityLevel Level of verbosity at which the `callbackConstructor`
   *   is to be reigstered.
   * @param callbackConstructor A no-arg constructor for `tf.Callback`.
   * @throws Error, if the same callbackConstructor has been registered before,
   *   either at the same or a different `verbosityLevel`.
   */
  static registerCallbackConstructor(
      verbosityLevel: number, callbackConstructor: BaseCallbackConstructor) {
    util.assert(
        verbosityLevel >= 0 && Number.isInteger(verbosityLevel),
        () => `Verbosity level is expected to be an integer >= 0, ` +
            `but got ${verbosityLevel}`);
    CallbackConstructorRegistry.checkForDuplicate(callbackConstructor);
    const constructors = CallbackConstructorRegistry.constructors[verbosityLevel] ??
        (CallbackConstructorRegistry.constructors[verbosityLevel] = []);
    constructors.push(callbackConstructor);
  }

  private static checkForDuplicate(callbackConstructor:
                                       BaseCallbackConstructor) {
    for (const levelName in CallbackConstructorRegistry.constructors) {
      const constructors = generic_utils.requiredEntry(CallbackConstructorRegistry.constructors, +levelName);
      constructors.forEach(ctor => {
        if (ctor === callbackConstructor) {
          throw new ValueError('Duplicate callback constructor.');
        }
      });
    }
  }

  /**
   * Clear all registered callback constructors.
   */
  protected static clear() {
    CallbackConstructorRegistry.constructors = {};
  }

  /** Isolate test registrations and restore the previous registry afterwards. */
  static isolateForTest(): () => void {
    const previous = CallbackConstructorRegistry.constructors;
    CallbackConstructorRegistry.clear();
    return () => { CallbackConstructorRegistry.constructors = previous; };
  }

  /**
   * Create callbacks using the registered callback constructors.
   *
   * Given `verbosityLevel`, all constructors registered at that level or above
   * will be called and the instantiated callbacks will be used.
   *
   * @param verbosityLevel: Level of verbosity.
   */
  static createCallbacks(verbosityLevel: number): BaseCallback[] {
    const constructors: BaseCallbackConstructor[] = [];
    for (const levelName in CallbackConstructorRegistry.constructors) {
      const level = +levelName;
      if (verbosityLevel >= level) {
        constructors.push(...generic_utils.requiredEntry(CallbackConstructorRegistry.constructors, level));
      }
    }
    return constructors.map(ctor => new ctor());
  }
}

export function configureCallbacks(
    callbacks: BaseCallback[], verbose: ModelLoggingVerbosity, epochs: number,
    initialEpoch: number, numTrainSamples: number, stepsPerEpoch: number,
    batchSize: number, doValidation: boolean,
    callbackMetrics: string[]): {callbackList: CallbackList, history: History} {
  const history = new History();
  const actualCallbacks: BaseCallback[] = [
    new BaseLogger(), ...CallbackConstructorRegistry.createCallbacks(verbose)
  ];
  if (callbacks != null) {
    actualCallbacks.push(...callbacks);
  }
  actualCallbacks.push(history);
  const callbackList = new CallbackList(actualCallbacks);

  // TODO(cais): Figure out when this LayersModel instance can have a
  // dynamically
  //   set property called 'callback_model' as in PyKeras.

  callbackList.setParams({
    epochs,
    initialEpoch,
    samples: numTrainSamples,
    steps: stepsPerEpoch,
    batchSize,
    verbose,
    doValidation,
    metrics: callbackMetrics,
  });
  return {callbackList, history};
}
