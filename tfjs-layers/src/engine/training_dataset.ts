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
 * Interfaces and methods for training models using TensorFlow.js datasets.
 */

import * as tfc from '@tensorflow/tfjs-core';
import {scalar} from '@tensorflow/tfjs-core';
import {BaseCallback, configureCallbacks, CustomCallbackArgs, History, ModelLoggingVerbosity, standardizeCallbacks, YieldEveryOptions} from '../base_callbacks';
import {NotImplementedError, ValueError} from '../errors';
import {disposeTensorsInLogs, UnresolvedLogs} from '../logs';
import {TensorOrArrayOrMap} from '../types';
import {requiredElement, singletonOrArray, toList} from '../utils/generic_utils';

import {Dataset, LazyIterator} from './dataset_stub';
import type {LayersModel} from './training';
import {ClassWeight, ClassWeightMap, standardizeClassWeights, standardizeWeights} from './training_utils';

/**
 * Interface for configuring model training based on a dataset object.
 */
export interface ModelFitDatasetArgs<T> {
  /**
   * (Optional) Total number of steps (batches of samples) before
   * declaring one epoch finished and starting the next epoch. It should
   * typically be equal to the number of samples of your dataset divided by
   * the batch size, so that `fitDataset`() call can utilize the entire dataset.
   * If it is not provided, use `done` return value in `iterator.next()` as
   * signal to finish an epoch.
   */
  // CG305: Dataset training uses iterator exhaustion when batchesPerEpoch is omitted.
  //@cg-expect-error
  batchesPerEpoch?: number;

  /**
   * Integer number of times to iterate over the training dataset.
   */
  epochs: number;

  /**
   * Verbosity level.
   *
   * Expected to be 0, 1, or 2. Default: 1.
   *
   * 0 - No printed message during fit() call.
   * 1 - In Node.js (tfjs-node), prints the progress bar, together with
   *     real-time updates of loss and metric values and training speed.
   *     In the browser: no action. This is the default.
   * 2 - Not implemented yet.
   */
  // CG305: Dataset training defaults verbosity to one.
  //@cg-expect-error
  verbose?: ModelLoggingVerbosity;

  /**
   * List of callbacks to be called during training.
   * Can have one or more of the following callbacks:
   *   - `onTrainBegin(logs)`: called when training starts.
   *   - `onTrainEnd(logs)`: called when training ends.
   *   - `onEpochBegin(epoch, logs)`: called at the start of every epoch.
   *   - `onEpochEnd(epoch, logs)`: called at the end of every epoch.
   *   - `onBatchBegin(batch, logs)`: called at the start of every batch.
   *   - `onBatchEnd(batch, logs)`: called at the end of every batch.
   *   - `onYield(epoch, batch, logs)`: called every `yieldEvery` milliseconds
   *      with the current epoch, batch and logs. The logs are the same
   *      as in `onBatchEnd()`. Note that `onYield` can skip batches or
   *      epochs. See also docs for `yieldEvery` below.
   */
  // CG305: Dataset training may run without caller-provided callbacks.
  //@cg-expect-error
  callbacks?: BaseCallback[]|CustomCallbackArgs|CustomCallbackArgs[];

  /**
   * Data on which to evaluate the loss and any model
   * metrics at the end of each epoch. The model will not be trained on this
   * data. This could be any of the following:
   *
   *   - An array `[xVal, yVal]`, where the two values may be `tf.Tensor`,
   *     an array of Tensors, or a map of string to Tensor.
   *   - Similarly, an array ` [xVal, yVal, valSampleWeights]`
   *     (not implemented yet).
   *   - a `Dataset` object with elements of the form `{xs: xVal, ys: yVal}`,
   *     where `xs` and `ys` are the feature and label tensors, respectively.
   *
   * If `validationData` is an Array of Tensor objects, each `tf.Tensor` will be
   * sliced into batches during validation, using the parameter
   * `validationBatchSize` (which defaults to 32). The entirety of the
   * `tf.Tensor` objects will be used in the validation.
   *
   * If `validationData` is a dataset object, and the `validationBatches`
   * parameter is specified, the validation will use `validationBatches` batches
   * drawn from the dataset object. If `validationBatches` parameter is not
   * specified, the validation will stop when the dataset is exhausted.
   *
   * The model will not be trained on this data.
   */
  // CG305: Dataset training may run without validation data.
  //@cg-expect-error
  validationData?: [
    TensorOrArrayOrMap, TensorOrArrayOrMap
  ]|[TensorOrArrayOrMap, TensorOrArrayOrMap, TensorOrArrayOrMap]|Dataset<T>;

  /**
   * Optional batch size for validation.
   *
   * Used only if `validationData` is an array of `tf.Tensor` objects, i.e., not
   * a dataset object.
   *
   * If not specified, its value defaults to 32.
   */
  // CG305: Tensor validation batches default to 32 when no override is supplied.
  //@cg-expect-error
  validationBatchSize?: number;

  /**
   * (Optional) Only relevant if `validationData` is specified and is a dataset
   * object.
   *
   * Total number of batches of samples to draw from `validationData` for
   * validation purpose before stopping at the end of every epoch. If not
   * specified, `evaluateDataset` will use `iterator.next().done` as signal to
   * stop validation.
   */
  // CG305: Dataset validation uses iterator exhaustion when validationBatches is omitted.
  //@cg-expect-error
  validationBatches?: number;

  /**
   * Configures the frequency of yielding the main thread to other tasks.
   *
   * In the browser environment, yielding the main thread can improve the
   * responsiveness of the page during training. In the Node.js environment,
   * it can ensure tasks queued in the event loop can be handled in a timely
   * manner.
   *
   * The value can be one of the following:
   *   - `'auto'`: The yielding happens at a certain frame rate (currently set
   *               at 125ms). This is the default.
   *   - `'batch'`: yield every batch.
   *   - `'epoch'`: yield every epoch.
   *   - a `number`: Will yield every `number` milliseconds.
   *   - `'never'`: never yield. (But yielding can still happen through `await
   *      nextFrame()` calls in custom callbacks.)
   */
  // CG305: Dataset training defaults its yield frequency to auto.
  //@cg-expect-error
  yieldEvery?: YieldEveryOptions;

  /**
   * Epoch at which to start training (useful for resuming a previous training
   * run). When this is used, `epochs` is the index of the "final epoch".
   * The model is not trained for a number of iterations given by `epochs`,
   * but merely until the epoch of index `epochs` is reached.
   */
  // CG305: Dataset training starts at the initial epoch unless a resume index is supplied.
  //@cg-expect-error
  initialEpoch?: number;

  /**
   * Optional object mapping class indices (integers) to
   * a weight (float) to apply to the model's loss for the samples from this
   * class during training. This can be useful to tell the model to "pay more
   * attention" to samples from an under-represented class.
   *
   * If the model has multiple outputs, a class weight can be specified for
   * each of the outputs by setting this field an array of weight object
   * or an object that maps model output names (e.g., `model.outputNames[0]`)
   * to weight objects.
   */
  // CG305: Dataset training can use equal class weights without an override.
  //@cg-expect-error
  classWeight?: ClassWeight|ClassWeight[]|ClassWeightMap;
}

export interface FitDatasetElement {
  xs: TensorOrArrayOrMap;
  ys: TensorOrArrayOrMap;
}

/**
 * Interface for configuring model evaluation based on a dataset object.
 */
export interface ModelEvaluateDatasetArgs {
  /**
   * Number of batches to draw from the dataset object before ending the
   * evaluation.
   */
  // CG305: Dataset evaluation may use iterator exhaustion instead of a batch limit.
  //@cg-expect-error
  batches?: number;

  /**
   * Verbosity mode.
   */
  // CG305: Dataset evaluation uses its default verbosity when not specified.
  //@cg-expect-error
  verbose?: ModelLoggingVerbosity;
}

// Default batch size used during tensor-based validation.
const DEFAULT_VALIDATION_BATCH_SIZE = 32;

/**
 * Standardize the output of a dataset iterator for use by
 * LayersModel.fitDataset().
 *
 * @param model: A `tf.LayersModel` object.
 * @param iteratorOut The output of a dataset iterator. It is required to be
 *   an object of the form `{xs: TensorOrArrayOrMap, ys:
 * TensorOrArrayOrMap}`, where `TensorOrArrayOrMap` is a single `tf.Tensor`,
 * a `tf.Tensor[]`, or a flat map from string names to `tf.Tensor`s.
 * @returns A flat array of `tf.Tensor` objects: the input `tf.Tensor`s
 *   followed by the target `tf.Tensor`s.  When `tf.Tensor`s are provided
 *   as a map, the order in the resulting array is taken from the `inputNames`
 *   and `outputNames` of the model.
 */
function standardizeDataIteratorOutput(
    model: LayersModel, iteratorOut: {}): {xs: tfc.Tensor[], ys: tfc.Tensor[]} {
  let xs: TensorOrArrayOrMap;
  let ys: TensorOrArrayOrMap;

  const iteratorOutObj = iteratorOut as FitDatasetElement;
  xs = iteratorOutObj['xs'];
  ys = iteratorOutObj['ys'];
  tfc.util.assert(
      xs != null && ys != null,
      () => 'A Dataset iterator for fitDataset() is expected to generate ' +
          'objects of the form `{xs: xVal, ys: yVal}`, where the two ' +
          'values may be `tf.Tensor`, an array of Tensors, or a map of ' +
          'string to Tensor.  The provided Dataset instead generates ' +
          `${iteratorOut}`);

  const flattenedXs: tfc.Tensor[] =
      flattenTensorOrArrayOrMap('input', model.inputNames, xs);
  const flattenedYs: tfc.Tensor[] =
      flattenTensorOrArrayOrMap('output', model.outputNames, ys);

  const batchSize: number = requiredElement(requiredElement(flattenedXs, 0).shape, 0);

  tfc.util.assert(
      flattenedXs.length === model.inputs.length,
      () => `LayersModel has ${model.inputs.length} inputs, but the dataset ` +
          `provides ${flattenedXs.length} inputs.  (Expected input keys: ` +
          `${JSON.stringify(model.inputNames)})`);

  tfc.util.assert(
      flattenedYs.length === model.outputs.length,
      () =>
          `LayersModel has ${model.outputs.length} outputs, but the dataset ` +
          `provides ${flattenedYs.length} outputs.  (Expected output keys: ` +
          `${JSON.stringify(model.outputNames)})`);

  for (let xIndex = 0; xIndex < flattenedXs.length; xIndex++) {
    tfc.util.assert(
        requiredElement(requiredElement(flattenedXs, xIndex).shape, 0) === batchSize,
        () => `Batch size mismatch: input ` +
            `${requiredElement(model.inputNames, xIndex)} has ${
                  requiredElement(requiredElement(flattenedXs, xIndex).shape, 0)}; ` +
            `expected  ${batchSize} based on input ${requiredElement(model.inputNames, 0)}.`);
  }

  for (let yIndex = 0; yIndex < flattenedYs.length; yIndex++) {
    tfc.util.assert(
        requiredElement(requiredElement(flattenedYs, yIndex).shape, 0) === batchSize,
        () => `Batch size mismatch: output ` +
            `${requiredElement(model.outputNames, yIndex)} has ${
                  requiredElement(requiredElement(flattenedYs, yIndex).shape, 0)}; ` +
            `expected  ${batchSize} based on input ${requiredElement(model.inputNames, 0)}.`);
  }

  return {xs: flattenedXs, ys: flattenedYs};
}

function flattenTensorOrArrayOrMap(
    inputOrOutput: string, names: string[], values: TensorOrArrayOrMap) {
  if (values instanceof tfc.Tensor) {
    return [values];
  }
  if (Array.isArray(values)) {
    tfc.util.assert(
        values.length === names.length,
        () => `Received an array of ${values.length} Tensors, but expected ${
            names.length} to match the ${inputOrOutput} keys ${names}.`);
    return values;
  }
  const result: tfc.Tensor[] = [];
  // Check that all the required keys are available.
  for (const name of names) {
    const value = tfc.util.requiredProperty(values, name,
        () => new ValueError(
          `The feature data generated by the dataset lacks the required ` +
          `${inputOrOutput} key '${name}'.`));
    result.push(value);
  }
  return result;
}

function standardizeTensorValidationData<T>(
    data:
        [
          tfc.Tensor|tfc.Tensor[], tfc.Tensor|tfc.Tensor[]
        ]|[tfc.Tensor | tfc.Tensor[], tfc.Tensor | tfc.Tensor[],
           tfc.Tensor | tfc.Tensor[]]):
    {xs: tfc.Tensor|tfc.Tensor[], ys: tfc.Tensor|tfc.Tensor[]} {
  if (data.length === 3) {
    throw new NotImplementedError(
        'Validation with sample weights is not implemented yet.');
  }
  return {xs: requiredElement(data, 0), ys: requiredElement(data, 1)};
}

/** Internal access to the training state owned by LayersModel. */
interface DatasetFitState {
  getIsTraining(): boolean;
  setIsTraining(value: boolean): void;
  makeTrainFunction(): (data: tfc.Tensor[]) => tfc.Scalar[];
  getDedupedMetricsNames(): string[];
  getStopTraining(): boolean;
  setStopTraining(value: boolean): void;
}

export async function fitDataset<T>(
    model: LayersModel, dataset: Dataset<T>,
    args: ModelFitDatasetArgs<T>, state: DatasetFitState): Promise<History> {
  tfc.util.assert(
      model.optimizer != null,
      () => 'You must compile a model before training/testing. Use ' +
          'LayersModel.compile(modelCompileConfig).');

  tfc.util.assert(
      args != null,
      () => `For fitDataset(), the 2nd argument (config) is required, ` +
          `but it is not provided in this call.`);
  tfc.util.assert(
      args.epochs != null && args.epochs > 0 && Number.isInteger(args.epochs),
      () => `For fitDataset(), config.epochs is expected to be a positive ` +
          `integer, but got ${args.epochs}`);
  const {batchesPerEpoch = null} = args;
  const hasBatchesPerEpoch = batchesPerEpoch != null;
  tfc.util.assert(
      batchesPerEpoch == null ||
          (batchesPerEpoch > 0 && Number.isInteger(batchesPerEpoch)),
      () => `For fitDataset(), config.batchesPerEpoch is expected to be a ` +
          `positive integer if specified, but got ${batchesPerEpoch}`);
  tfc.util.assert(
      // CG305: The API rejects unsupported validationSplit on an otherwise open caller configuration.
      //@cg-expect-error
      (!('validationSplit' in args) || args.validationSplit == null),
      () => '`validationSplit` is not supported by `fitDataset()`. ' +
          'Use validationData instead.');

  if (state.getIsTraining()) {
    throw new Error(
        'Cannot start training because another fit() call is ongoing.');
  }
  state.setIsTraining(true);

  try {
    const {validationData: initialValidationData = null} = args;
    const doValidation = initialValidationData != null;
    let valXs: tfc.Tensor|tfc.Tensor[];
    let valYs: tfc.Tensor|tfc.Tensor[];
    const datasetValidation = doValidation && isDatasetObject(initialValidationData);
    if (datasetValidation) {
      const {validationBatches = null} = args;
      tfc.util.assert(
          validationBatches == null ||
              (validationBatches > 0 && Number.isInteger(validationBatches)),
          () => `For fitDataset() with dataset-based validation, ` +
              `config.validationBatches is expected not to be provided, ` +
              `or to be a positive integer, but got ${validationBatches}`);
    }
    if (doValidation && !datasetValidation) {
      const validationData = standardizeTensorValidationData(
          initialValidationData as
              [tfc.Tensor | tfc.Tensor[], tfc.Tensor | tfc.Tensor[]] |
              [tfc.Tensor | tfc.Tensor[], tfc.Tensor | tfc.Tensor[],
               tfc.Tensor | tfc.Tensor[]]);
      valXs = validationData.xs;
      valYs = validationData.ys;
    }

    const trainFunction: (data: tfc.Tensor[]) => tfc.Scalar[] =
        state.makeTrainFunction();
    const outLabels = state.getDedupedMetricsNames();

    let callbackMetrics: string[];
    if (doValidation) {
      callbackMetrics =
          outLabels.slice().concat(outLabels.map(n => 'val_' + n));
    } else {
      callbackMetrics = outLabels.slice();
    }

    const {callbacks: callbackArgs = null, yieldEvery = null} = args;
    const callbacks = standardizeCallbacks(callbackArgs, yieldEvery);
    const verbose = args.verbose ?? 1;
    const {callbackList, history} = configureCallbacks(
        callbacks, verbose, args.epochs, null, null,
        getStepsPerEpoch(dataset, args),
        null,  // Batch size determined by the dataset itself.
        doValidation, callbackMetrics);
    callbackList.setModel(model);
    model.history = history;

    await callbackList.onTrainBegin();
    state.setStopTraining(false);
    let epoch = args.initialEpoch ?? 0;

    let dataIterator = await dataset.iterator();
    while (epoch < args.epochs) {
      const epochLogs: UnresolvedLogs = {};
      await callbackList.onEpochBegin(epoch);
      let stepsDone = 0;
      let batchIndex = 0;
      if (!hasBatchesPerEpoch) {
        dataIterator = await dataset.iterator();
      }
      while (!hasBatchesPerEpoch ||
             // CG305: The live per-epoch limit is optional and may change between callbacks.
             //@cg-expect-error
             (args.batchesPerEpoch != null && stepsDone < args.batchesPerEpoch)) {
        const iteratorOut = await dataIterator.next();

        // If `batchesPerEpoch` is specified, the dataset should not be
        // exhausted until all epoches are done.
        // CG305: IteratorResult.done is optional for yielded data; truthiness determines exhaustion.
        //@cg-expect-error
        if (hasBatchesPerEpoch && iteratorOut.done) {
          console.warn(
              'You provided `batchesPerEpoch` as ' +
              // CG305: The warning must report the live caller-supplied batch limit, including its absence.
              //@cg-expect-error
              `${args.batchesPerEpoch}, ` +
              'but your dataset iterator ran out of data after ' +
              `${stepsDone} batches; ` +
              'interrupting training. Make sure that your ' +
              'dataset can generate at least `batchesPerEpoch * epochs` ' +
              'batches (in this case, ' +
              // CG305: The warning retains the existing arithmetic on the live caller-supplied limit.
              //@cg-expect-error
              `${args.batchesPerEpoch * args.epochs} batches). ` +
              'You may need to use the repeat() function when building ' +
              'your dataset.');
          break;
        }

        if (iteratorOut.value != null) {
          const {xs, ys} =
              standardizeDataIteratorOutput(model, iteratorOut.value);
          const batchLogs: UnresolvedLogs = {};
          batchLogs['batch'] = batchIndex;
          batchLogs['size'] = requiredElement(requiredElement(xs, 0).shape, 0);

          await callbackList.onBatchBegin(batchIndex, batchLogs);

          const {classWeight = null} = args;
          const sampleWeights: tfc.Tensor[] = classWeight != null ?
              await resolveDatasetSampleWeights(classWeight, model.outputNames, ys) : [];

          // Train on batch.
          const ins = xs.concat(ys).concat(sampleWeights);
          const outs = trainFunction(ins);
          tfc.dispose(ins);
          for (let i = 0; i < outLabels.length; ++i) {
            const label = requiredElement(outLabels, i);
            const out = requiredElement(outs, i);
            batchLogs[label] = out;
            tfc.keep(out);
          }

          await callbackList.onBatchEnd(batchIndex, batchLogs);
          disposeTensorsInLogs(batchLogs);

          batchIndex++;
          stepsDone++;
        }

        // CG305: The epoch-end check deliberately rereads the live optional limit after callbacks.
        //@cg-expect-error
        const liveLimit = hasBatchesPerEpoch ? args.batchesPerEpoch : null;
        const epochFinished = hasBatchesPerEpoch ?
            (liveLimit === null || (liveLimit != null && stepsDone >= liveLimit)) :
            // CG305: Yielded iterator results may omit done; Boolean preserves the existing exhaustion semantics.
            //@cg-expect-error
            Boolean(iteratorOut.done);
        if (!epochFinished && state.getStopTraining()) {
          break;
        }
        if (!epochFinished) {
          continue;
        }
        if (doValidation) {
          // CG305: Validation data is optional and may be dataset-backed or tensor-backed.
          //@cg-expect-error
          const valOuts = isDatasetObject(args.validationData) ?
              toList(await model.evaluateDataset(
                  // CG305: Dataset validation may omit its batch limit.
                  //@cg-expect-error
                  args.validationData, {batches: args.validationBatches})) :
              toList(model.evaluate(valXs, valYs, {
                batchSize: args.validationBatchSize ?? DEFAULT_VALIDATION_BATCH_SIZE,
                verbose: 0
              }));
          for (let i = 0; i < model.metricsNames.length; ++i) {
            epochLogs[`val_${requiredElement(model.metricsNames, i)}`] = requiredElement(valOuts, i);
          }
        }
        // Validation takes precedence when the epoch has finished.
        break;
      }
      await callbackList.onEpochEnd(epoch, epochLogs);
      epoch++;
      if (state.getStopTraining()) {
        break;
      }
    }
    await callbackList.onTrainEnd();
    await model.history.syncData();
    return model.history;
  } finally {
    state.setIsTraining(false);
  }
}

/** Helper function that determines number of steps (batches) per epoch. */
function getStepsPerEpoch<T>(
    dataset: Dataset<T>, args: ModelFitDatasetArgs<T>): number {
  // Attempt to determine # of batches in an epoch.
  const limit = args.batchesPerEpoch ?? null;
  if (limit != null) {
    return limit;
  }
  const size = dataset.size;
  return Number.isFinite(size) ? size : null;
}

// Check if provided object is a Dataset object by checking its .iterator
// element.
function isDatasetObject<T>(
    dataset:
        [
          TensorOrArrayOrMap, TensorOrArrayOrMap
        ]|[TensorOrArrayOrMap, TensorOrArrayOrMap, TensorOrArrayOrMap]|
    Dataset<T>): dataset is Dataset<T> {
  return (typeof (dataset as Dataset<T>).iterator === 'function');
}

// Check if provided object is a LazyIterator object by checking it's .next
// element.
function isLazyIteratorObject<T>(iterator: Dataset<T>|
                                 LazyIterator<T>): iterator is LazyIterator<T> {
  return (typeof (iterator as LazyIterator<T>).next === 'function');
}

export async function evaluateDataset<T>(
    model: LayersModel, dataset: Dataset<T>|LazyIterator<T>,
    args: ModelEvaluateDatasetArgs|null,
    f: (data: tfc.Tensor[]) => tfc.Scalar[]): Promise<tfc.Scalar|tfc.Scalar[]> {
  args = args || {};
  const {batches = null, verbose = 0} = args;
  const hasBatches = batches != null;
  let outs: tfc.Scalar[] = [];
  if (verbose != null && verbose > 0) {
    throw new NotImplementedError('Verbose mode is not implemented yet.');
  }

  tfc.util.assert(
      batches == null || (batches > 0 && Number.isInteger(batches)),
      () => 'Test loop expects `batches` to be a positive integer, but ' +
          `received ${JSON.stringify(batches)}`);
  const dataIterator = isLazyIteratorObject(dataset) ?
      dataset : await dataset.iterator();
  // Keeps track of number of examples used in this evaluation.
  let numExamples = 0;
  let batch = 0;

  // CG305: Evaluation retains the live optional limit instead of capturing a different caller contract.
  //@cg-expect-error
  while (!hasBatches || (args.batches != null && batch < args.batches)) {
    const iteratorOut = await dataIterator.next();
    outs = tfc.tidy(() => {
      if (!iteratorOut.value) {
        return outs;
      }
      // TODO(cais): Once real dataset is available, use
      //   `map(x => standardizeDataIteratorOutput(model, x).map(f)`.
      const {xs, ys} =
          standardizeDataIteratorOutput(model, iteratorOut.value);
      const xsAndYs = xs.concat(ys);
      const batchOuts = tfc.tidy(() => f(xsAndYs));
      tfc.dispose(xsAndYs);

      if (batch === 0) {
        for (let i = 0; i < batchOuts.length; ++i) {
          outs.push(scalar(0));
        }
      }

      const batchSize = requiredElement(requiredElement(xsAndYs, 0).shape, 0);
      for (let i = 0; i < batchOuts.length; ++i) {
        const batchOut = requiredElement(batchOuts, i);
        const oldScalar = requiredElement(outs, i);
        outs[i] =
            tfc.tidy(() => tfc.add(oldScalar, tfc.mul(batchSize, batchOut)));
        if (batch > 0) {
          tfc.dispose(oldScalar);
        }
      }
      tfc.dispose(batchOuts);
      numExamples += batchSize;

      ++batch;
      return outs;
    });

    // CG305: Yielded iterator results may omit done; only truthy completion ends evaluation.
    //@cg-expect-error
    if (!(iteratorOut.done)) continue;
    {
      if (hasBatches) {
        console.warn(
            'Your dataset iterator ran out of data during evaluateDataset(). ' +
            'Interrupting evalution. Make sure that your ' +
            'dataset can generate at least `batches` ' +
            // CG305: The exhaustion warning reports the live optional evaluation limit.
            //@cg-expect-error
            `batches (in this case, ${args.batches} batches). ` +
            'You may need to use the repeat() function when building ' +
            'your dataset.');
      }
      break;
    }
  }

  for (let i = 0; i < outs.length; ++i) {
    const oldScalar = requiredElement(outs, i);
    outs[i] = tfc.div(oldScalar, numExamples);
    tfc.dispose(oldScalar);
  }

  return singletonOrArray(outs);
}

/** Compute the per-output sample weights in the original sequential order. */
async function resolveDatasetSampleWeights(
    classWeight: ClassWeight|ClassWeight[]|ClassWeightMap,
    outputNames: string[], ys: tfc.Tensor[]): Promise<tfc.Tensor[]> {
  const sampleWeights: tfc.Tensor[] = [];
  if (classWeight == null) {
    return sampleWeights;
  }
  const standardClassWeights = standardizeClassWeights(classWeight, outputNames);
  for (let i = 0; i < standardClassWeights.length; ++i) {
    sampleWeights.push(await standardizeWeights(requiredElement(ys, i), null, requiredElement(standardClassWeights, i)));
  }
  return sampleWeights;
}
