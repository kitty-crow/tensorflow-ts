/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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
 * IOHandlers that pass through the in-memory ModelArtifacts format.
 */

import {LoadingIOHandler, LoadingIOHandlerSync, LoadHandler, ModelArtifacts, SavingIOHandler, SavingIOHandlerSync, SaveResult, TrainingConfig, WeightData, WeightsManifestEntry} from './types';

class PassthroughLoader implements LoadingIOHandlerSync {
  constructor(private readonly modelArtifacts: ModelArtifacts) {}

  load(): ModelArtifacts {
    return this.modelArtifacts;
  }
}

class PassthroughSaver<R extends SaveResult | Promise<SaveResult>> {
  constructor(
    private readonly saveHandler: (artifacts: ModelArtifacts) => R) {}

  save(modelArtifacts: ModelArtifacts): R {
    return this.saveHandler(modelArtifacts);
  }
}

class PassthroughAsync implements LoadingIOHandler {
  readonly load: LoadHandler;

  constructor(handler: LoadingIOHandlerSync) {
    this.load = () => Promise.resolve(handler.load());
  }
}

/**
 * Creates an IOHandler that loads model artifacts from memory.
 *
 * When used in conjunction with `tf.loadLayersModel`, an instance of
 * `tf.LayersModel` (Keras-style) can be constructed from the loaded artifacts.
 *
 * ```js
 * const model = await tf.loadLayersModel(tf.io.fromMemory(
 *     modelTopology, weightSpecs, weightData));
 * ```
 *
 * @param modelArtifacts a object containing model topology (i.e., parsed from
 *   the JSON format).
 * @param weightSpecs An array of `WeightsManifestEntry` objects describing the
 *   names, shapes, types, and quantization of the weight data. Optional.
 * @param weightData A single `ArrayBuffer` containing the weight data,
 *   concatenated in the order described by the weightSpecs. Optional.
 * @param trainingConfig Model training configuration. Optional.
 *
 * @returns A passthrough `IOHandler` that simply loads the provided data.
 */
export function fromMemory(
    // CG305: The legacy memory loader permits omitted weight specs.
    //@cg-expect-error
    modelArtifacts: {}|ModelArtifacts, weightSpecs?: WeightsManifestEntry[],
    // CG305: The legacy memory loader permits omitted bytes and training configuration.
    //@cg-expect-error
    weightData?: WeightData, trainingConfig?: TrainingConfig): LoadingIOHandler {
  const handler = arguments.length === 1 ?
      fromMemorySync(modelArtifacts) :
      fromMemorySync(modelArtifacts, weightSpecs, weightData, trainingConfig);
  return new PassthroughAsync(handler);
}

/**
 * Creates an IOHandler that loads model artifacts from memory.
 *
 * When used in conjunction with `tf.loadLayersModel`, an instance of
 * `tf.LayersModel` (Keras-style) can be constructed from the loaded artifacts.
 *
 * ```js
 * const model = await tf.loadLayersModel(tf.io.fromMemory(
 *     modelTopology, weightSpecs, weightData));
 * ```
 *
 * @param modelArtifacts a object containing model topology (i.e., parsed from
 *   the JSON format).
 * @param weightSpecs An array of `WeightsManifestEntry` objects describing the
 *   names, shapes, types, and quantization of the weight data. Optional.
 * @param weightData A single `ArrayBuffer` containing the weight data,
 *   concatenated in the order described by the weightSpecs. Optional.
 * @param trainingConfig Model training configuration. Optional.
 *
 * @returns A passthrough `IOHandlerSync` that simply loads the provided data.
 */
export function fromMemorySync(
    // CG305: The synchronous legacy loader permits omitted weight specs.
    //@cg-expect-error
    modelArtifacts: {}|ModelArtifacts, weightSpecs?: WeightsManifestEntry[],
    // CG305: The synchronous legacy loader permits omitted bytes and training configuration.
    //@cg-expect-error
    weightData?: WeightData, trainingConfig?: TrainingConfig): LoadingIOHandlerSync {
  if (!(arguments.length === 1)) {
    // Legacy support.
    // TODO(cais): Remove this deprecated API.
    console.warn(
        'Please call tf.io.fromMemory() with only one argument. ' +
        'The argument should be of type ModelArtifacts. ' +
        'The multi-argument signature of tf.io.fromMemory() has been ' +
        'deprecated and will be removed in a future release.');
    return new PassthroughLoader({
      modelTopology: modelArtifacts as {},
      // CG305: The legacy loader preserves the exact optional weight specification field.
      //@cg-expect-error
      weightSpecs,
      // CG305: The legacy loader preserves the exact optional weight data field.
      //@cg-expect-error
      weightData,
      // CG305: The legacy loader preserves omitted training configuration.
      //@cg-expect-error
      trainingConfig
    });
  }
  {
    const isModelArtifacts =
        // CG305: ModelArtifacts may omit topology in a weights-only save.
        //@cg-expect-error
        (modelArtifacts as ModelArtifacts).modelTopology != null ||
        // CG305: The alternate check recognises weights-only artifacts with optional specifications.
        //@cg-expect-error
        (modelArtifacts as ModelArtifacts).weightSpecs != null;
    if (isModelArtifacts) {
      return new PassthroughLoader(modelArtifacts as ModelArtifacts);
    } else {
      // Legacy support: with only modelTopology.
      // TODO(cais): Remove this deprecated API.
      console.warn(
          'Please call tf.io.fromMemory() with only one argument. ' +
          'The argument should be of type ModelArtifacts. ' +
          'The multi-argument signature of tf.io.fromMemory() has been ' +
          'deprecated and will be removed in a future release.');
      return new PassthroughLoader({modelTopology: modelArtifacts as {}});
    }
  }
}

/**
 * Creates an IOHandler that passes saved model artifacts to a callback.
 *
 * ```js
 * function handleSave(artifacts) {
 *   // ... do something with the artifacts ...
 *   return {modelArtifactsInfo: {...}, ...};
 * }
 *
 * const saveResult = model.save(tf.io.withSaveHandler(handleSave));
 * ```
 *
 * @param saveHandler A function that accepts a `ModelArtifacts` and returns a
 *     promise that resolves to a `SaveResult`.
 */
export function withSaveHandler(
    saveHandler: (artifacts: ModelArtifacts) =>
        Promise<SaveResult>): SavingIOHandler {
  return new PassthroughSaver(saveHandler);
}

/**
 * Creates an IOHandlerSync that passes saved model artifacts to a callback.
 *
 * ```js
 * function handleSave(artifacts) {
 *   // ... do something with the artifacts ...
 *   return {modelArtifactsInfo: {...}, ...};
 * }
 *
 * const saveResult = model.save(tf.io.withSaveHandler(handleSave));
 * ```
 *
 * @param saveHandler A function that accepts a `ModelArtifacts` and returns a
 *     `SaveResult`.
 */
export function withSaveHandlerSync(
    saveHandler: (artifacts: ModelArtifacts) => SaveResult): SavingIOHandlerSync {
  return new PassthroughSaver<SaveResult>(saveHandler);
}
