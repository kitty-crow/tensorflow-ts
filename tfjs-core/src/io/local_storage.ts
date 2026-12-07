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

import '../flags';
import {env} from '../environment';

import {assert, setNamedEntry} from '../util';
import {arrayBufferToBase64String, base64StringToArrayBuffer, copyGraphMetadata, getModelArtifactsInfoForJSON} from './io_utils';
import {CompositeArrayBuffer} from './composite_array_buffer';
import {IORouter, IORouterRegistry} from './router_registry';
import {IOHandler, LoadingAndSavingIOHandler, ModelArtifacts, ModelArtifactsInfo, ModelJSON, ModelStoreManager, SaveResult} from './types';

const PATH_SEPARATOR = '/';
const PATH_PREFIX = 'tensorflowjs_models';
const INFO_SUFFIX = 'info';
const MODEL_TOPOLOGY_SUFFIX = 'model_topology';
const WEIGHT_SPECS_SUFFIX = 'weight_specs';
const WEIGHT_DATA_SUFFIX = 'weight_data';
const MODEL_METADATA_SUFFIX = 'model_metadata';

/**
 * Purge all tensorflow.js-saved model artifacts from local storage.
 *
 * @returns Paths of the models purged.
 */
export function purgeLocalStorageArtifacts(): string[] {
  if (!env().getBool('IS_BROWSER') || typeof window === 'undefined' ||
      typeof window.localStorage === 'undefined') {
    throw new Error(
        'purgeLocalStorageModels() cannot proceed because local storage is ' +
        'unavailable in the current environment.');
  }
  return purgeStoredModelArtifacts(window.localStorage);
}

/** Snapshot matching keys before removing them from the live storage index. */
export function purgeStoredModelArtifacts(
    storage: Pick<Storage, 'length'|'key'|'removeItem'>): string[] {
  const keys: string[] = [];
  const prefix = PATH_PREFIX + PATH_SEPARATOR;
  for (let i = 0; i < storage.length; ++i) {
    const key = storage.key(i);
    if (key != null && key.startsWith(prefix) && key.length > prefix.length) {
      keys.push(key);
    }
  }
  const purgedModelPaths = new Set<string>();
  for (const key of keys) {
    storage.removeItem(key);
    purgedModelPaths.add(getModelPathFromKey(key));
  }
  return Array.from(purgedModelPaths);
}

type LocalStorageKeys = {
  /** Key of the localStorage entry storing `ModelArtifactsInfo`. */
  info: string,
  /**
   * Key of the localStorage entry storing the 'modelTopology' key of
   * `model.json`
   */
  topology: string,
  /**
   * Key of the localStorage entry storing the `weightsManifest.weights` entries
   * of `model.json`
   */
  weightSpecs: string,
  /** Key of the localStorage entry storing the weight data in Base64 */
  weightData: string,
  /**
   * Key of the localStorage entry storing the remaining fields of `model.json`
   * @see {@link ModelMetadata}
   */
  modelMetadata: string,
};

type ModelMetadata = Omit<ModelJSON, 'modelTopology'|'weightsManifest'>;

function getModelKeys(path: string): LocalStorageKeys {
  return {
    info: [PATH_PREFIX, path, INFO_SUFFIX].join(PATH_SEPARATOR),
    topology: [PATH_PREFIX, path, MODEL_TOPOLOGY_SUFFIX].join(PATH_SEPARATOR),
    weightSpecs: [PATH_PREFIX, path, WEIGHT_SPECS_SUFFIX].join(PATH_SEPARATOR),
    weightData: [PATH_PREFIX, path, WEIGHT_DATA_SUFFIX].join(PATH_SEPARATOR),
    modelMetadata:
        [PATH_PREFIX, path, MODEL_METADATA_SUFFIX].join(PATH_SEPARATOR)
  };
}

function removeItems(keys: LocalStorageKeys): void {
  for (const key of Object.values(keys)) {
    window.localStorage.removeItem(key);
  }
}

/**
 * Get model path from a local-storage key.
 *
 * E.g., 'tensorflowjs_models/my/model/1/info' --> 'my/model/1'
 *
 * @param key
 */
function getModelPathFromKey(key: string) {
  const items = key.split(PATH_SEPARATOR);
  if (items.length < 3) {
    throw new Error(`Invalid key format: ${key}`);
  }
  return items.slice(1, items.length - 1).join(PATH_SEPARATOR);
}

function maybeStripScheme(key: string) {
  return key.startsWith(BrowserLocalStorage.URL_SCHEME) ?
      key.slice(BrowserLocalStorage.URL_SCHEME.length) :
      key;
}

/** Restore optional model fields from the local-storage metadata record. */
function assignLocalStorageMetadata(
    artifacts: ModelArtifacts, metadata: ModelMetadata): void {
  // CG305: Model metadata can omit its format and loading preserves that absence.
  //@cg-expect-error
  artifacts.format = metadata.format;
  // CG305: Model metadata can omit its generator and loading preserves that absence.
  //@cg-expect-error
  artifacts.generatedBy = metadata.generatedBy;
  // CG305: Model metadata can omit its converter and loading preserves that absence.
  //@cg-expect-error
  artifacts.convertedBy = metadata.convertedBy;
  copyGraphMetadata(metadata, artifacts);
  const {trainingConfig = null} = metadata;
  if (trainingConfig != null) {
    artifacts.trainingConfig = trainingConfig;
  }
}


/**
 * IOHandler subclass: Browser Local Storage.
 *
 * See the doc string to `browserLocalStorage` for more details.
 */
export class BrowserLocalStorage implements IOHandler {
  protected readonly LS: Storage;
  protected readonly modelPath: string;
  protected readonly keys: LocalStorageKeys;

  static readonly URL_SCHEME = 'localstorage://';

  constructor(modelPath: string) {
    if (!env().getBool('IS_BROWSER') || typeof window === 'undefined' ||
        typeof window.localStorage === 'undefined') {
      // TODO(cais): Add more info about what IOHandler subtypes are
      // available.
      //   Maybe point to a doc page on the web and/or automatically determine
      //   the available IOHandlers and print them in the error message.
      throw new Error(
          'The current environment does not support local storage.');
    }
    this.LS = window.localStorage;

    if (modelPath == null || !modelPath) {
      throw new Error(
          'For local storage, modelPath must not be null, undefined or empty.');
    }
    this.modelPath = modelPath;
    this.keys = getModelKeys(this.modelPath);
  }

  /**
   * Save model artifacts to browser local storage.
   *
   * See the documentation to `browserLocalStorage` for details on the saved
   * artifacts.
   *
   * @param modelArtifacts The model artifacts to be stored.
   * @returns An instance of SaveResult.
   */
  async save(modelArtifacts: ModelArtifacts): Promise<SaveResult> {
    // LocalStorage stores JSON topology and separately encoded weights. Any
    // quota failure must remove all saved keys to avoid a partial model.
    // CG305: The topology is optional in model artifacts; binary topology is rejected separately.
    //@cg-expect-error
    if (modelArtifacts.modelTopology instanceof ArrayBuffer) {
      throw new Error(
          'BrowserLocalStorage.save() does not support saving model topology ' +
          'in binary formats yet.');
    }
    // CG305: Topology serialization preserves the model artifact's optional topology field.
    //@cg-expect-error
    const topology = JSON.stringify(modelArtifacts.modelTopology);
    // CG305: Weight specifications are optional for weightless artifacts.
    //@cg-expect-error
    const weightSpecs = JSON.stringify(modelArtifacts.weightSpecs);

    const modelArtifactsInfo = getModelArtifactsInfoForJSON(modelArtifacts);

    // TODO(mattsoulanille): Support saving models over 2GB that exceed
    // Chrome's ArrayBuffer size limit.
    // CG305: Weight data can be absent for a weightless model.
    //@cg-expect-error
    const weightBuffer = CompositeArrayBuffer.join(modelArtifacts.weightData);

    try {
      this.LS.setItem(this.keys.info, JSON.stringify(modelArtifactsInfo));
      this.LS.setItem(this.keys.topology, topology);
      this.LS.setItem(this.keys.weightSpecs, weightSpecs);
      this.LS.setItem(
          this.keys.weightData,
          arrayBufferToBase64String(weightBuffer));

      this.saveMetadata(modelArtifacts);

      return {modelArtifactsInfo};
    } catch (err) {
      // If saving failed, clean up all items saved so far.
      removeItems(this.keys);

      throw new Error(
          `Failed to save model '${this.modelPath}' to local storage: ` +
          `size quota being exceeded is a possible cause of this failure: ` +
          `modelTopologyBytes=${modelArtifactsInfo.modelTopologyBytes}, ` +
          `weightSpecsBytes=${modelArtifactsInfo.weightSpecsBytes}, ` +
          `weightDataBytes=${modelArtifactsInfo.weightDataBytes}.`);
    }
  }

  private saveMetadata(modelArtifacts: ModelArtifacts): void {
    // Preserve explicit null converter metadata, while omitting absent
    // signatures, initializers, training configuration and user metadata.
    const metadata: ModelMetadata = {
      // CG305: Serialized model metadata can omit format.
      //@cg-expect-error
      format: modelArtifacts.format,
      // CG305: Serialized model metadata can omit the generator.
      //@cg-expect-error
      generatedBy: modelArtifacts.generatedBy,
      // CG305: Serialized model metadata can omit the converter.
      //@cg-expect-error
      convertedBy: modelArtifacts.convertedBy
    };
    copyGraphMetadata(modelArtifacts, metadata);
    const {trainingConfig = null} = modelArtifacts;
    if (trainingConfig != null) {
      metadata.trainingConfig = trainingConfig;
    }
    this.LS.setItem(this.keys.modelMetadata, JSON.stringify(metadata));
  }

  /**
   * Load a model from local storage.
   *
   * See the documentation to `browserLocalStorage` for details on the saved
   * artifacts.
   *
   * @returns The loaded model (if loading succeeds).
   */
  async load(): Promise<ModelArtifacts> {
    return loadStoredModelArtifacts(this.LS, this.modelPath, this.keys);
  }
}

/**
 * Local storage supports JSON topology only. A missing or JSON-null info
 * record means the model does not exist; reject unsupported topology types
 * before touching the payload. Topology and weight specs must be non-null,
 * metadata is optional, and an empty weight-data string is valid.
 * Keep info, topology, specs, metadata, then binary data in this order:
 * existing callers observe the first missing or malformed record, including
 * native JSON syntax errors, and must not see a later error instead.
 */
export function loadStoredModelArtifacts(
    storage: Pick<Storage, 'getItem'>, modelPath: string,
    keys = getModelKeys(modelPath)): ModelArtifacts {
  const info =
      // CG305: Stored info retains native JSON syntax errors and the later JSON-topology check.
      //@cg-expect-error
      JSON.parse(storage.getItem(keys.info)) as ModelArtifactsInfo;
  if (info == null) {
    throw new Error(
        `In local storage, there is no model with name '${modelPath}'`);
  }

  if (info.modelTopologyType !== 'JSON') {
    throw new Error(
        'BrowserLocalStorage does not support loading non-JSON model ' +
        'topology yet.');
  }

  const out: ModelArtifacts = {};

  // Load topology.
  // CG305: JSON.parse is an untyped platform boundary; a successful JSON parse yields a non-null JSON value or null, which is checked immediately.
  //@cg-expect-error
  const topology: {}|null = JSON.parse(storage.getItem(keys.topology));
  if (topology == null) {
    throw new Error(
        `In local storage, the topology of model '${modelPath}' ` +
        `is missing.`);
  }
  out.modelTopology = topology;

  // Load weight specs.
  // CG305: Stored weight specs retain the legacy non-null JSON contract; missing or JSON-null records fail below.
  //@cg-expect-error
  const weightSpecs = JSON.parse(storage.getItem(keys.weightSpecs));
  if (weightSpecs == null) {
    throw new Error(
        `In local storage, the weight specs of model '${modelPath}' ` +
        `are missing.`);
  }
  // CG305: The non-null stored weight-spec payload is passed through without a new schema restriction.
  //@cg-expect-error
  out.weightSpecs = weightSpecs;

  // Load meta-data fields.
  const metadataString = storage.getItem(keys.modelMetadata);
  if (metadataString != null) {
    assignLocalStorageMetadata(
        // CG305: Optional stored metadata retains native JSON syntax errors and existing metadata assignment semantics.
        //@cg-expect-error
        out, JSON.parse(metadataString) as ModelMetadata);
  }

  // Load weight data.
  const weightDataBase64 = storage.getItem(keys.weightData);
  if (weightDataBase64 == null) {
    throw new Error(
        `In local storage, the binary weight values of model ` +
        `'${modelPath}' are missing.`);
  }
  out.weightData = base64StringToArrayBuffer(weightDataBase64);

  return out;
}

export const localStorageRouter: IORouter = (url: string|string[]) => {
  if (!env().getBool('IS_BROWSER') || Array.isArray(url) ||
      !url.startsWith(BrowserLocalStorage.URL_SCHEME)) {
    return null;
  }
  return browserLocalStorage(
      url.slice(BrowserLocalStorage.URL_SCHEME.length));
};
IORouterRegistry.registerSaveRouter(localStorageRouter);
IORouterRegistry.registerLoadRouter(localStorageRouter);

/**
 * Factory function for local storage IOHandler.
 *
 * This `IOHandler` supports both `save` and `load`.
 *
 * For each model's saved artifacts, four items are saved to local storage.
 *   - `${PATH_SEPARATOR}/${modelPath}/info`: Contains meta-info about the
 *     model, such as date saved, type of the topology, size in bytes, etc.
 *   - `${PATH_SEPARATOR}/${modelPath}/topology`: Model topology. For Keras-
 *     style models, this is a stringized JSON.
 *   - `${PATH_SEPARATOR}/${modelPath}/weight_specs`: Weight specs of the
 *     model, can be used to decode the saved binary weight values (see
 *     item below).
 *   - `${PATH_SEPARATOR}/${modelPath}/weight_data`: Concatenated binary
 *     weight values, stored as a base64-encoded string.
 *
 * Saving may throw an `Error` if the total size of the artifacts exceed the
 * browser-specific quota.
 *
 * @param modelPath A unique identifier for the model to be saved. Must be a
 *   non-empty string.
 * @returns An instance of `IOHandler`, which can be used with, e.g.,
 *   `tf.Model.save`.
 */
export function browserLocalStorage(modelPath: string): LoadingAndSavingIOHandler {
  return new BrowserLocalStorage(modelPath);
}

export class BrowserLocalStorageManager implements ModelStoreManager {
  private readonly LS: Storage;

  constructor() {
    assert(
        env().getBool('IS_BROWSER'),
        () => 'Current environment is not a web browser');
    assert(
        typeof window === 'undefined' ||
            typeof window.localStorage !== 'undefined',
        () => 'Current browser does not appear to support localStorage');
    this.LS = window.localStorage;
  }

  async listModels(): Promise<{[path: string]: ModelArtifactsInfo}> {
    return listStoredModels(this.LS);
  }

  async removeModel(path: string): Promise<ModelArtifactsInfo> {
    path = maybeStripScheme(path);
    const keys = getModelKeys(path);
    if (this.LS.getItem(keys.info) == null) {
      throw new Error(`Cannot find model at path '${path}'`);
    }
    // CG305: Preserve the second storage read and native JSON parser semantics, including a value removed since the first read.
    //@cg-expect-error
    const info = JSON.parse(this.LS.getItem(keys.info)) as ModelArtifactsInfo;
    removeItems(keys);
    return info;
  }
}


/** Read stored model metadata without treating model paths as prototypes. */
export function listStoredModels(
    storage: Pick<Storage, 'length'|'key'|'getItem'>):
    {[path: string]: ModelArtifactsInfo} {
  const out: {[path: string]: ModelArtifactsInfo} = {};
  const prefix = PATH_PREFIX + PATH_SEPARATOR;
  const suffix = PATH_SEPARATOR + INFO_SUFFIX;
  for (let i = 0; i < storage.length; ++i) {
    const key = storage.key(i);
    if (key != null && key.startsWith(prefix) && key.endsWith(suffix)) {
      const modelPath = getModelPathFromKey(key);
      // CG305: Listing retains the stored metadata representation, including date strings and original parse errors.
      //@cg-expect-error
      setNamedEntry(out, modelPath, JSON.parse(storage.getItem(key)) as ModelArtifactsInfo);
    }
  }
  return out;
}
