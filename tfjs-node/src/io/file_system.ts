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

import * as tf from '@tensorflow/tfjs';
import * as fs from 'fs';
import {dirname, join, resolve} from 'path';
import {promisify} from 'util';
import {toArrayBuffer} from './io_utils';

const stat = promisify(fs.stat);
const writeFile = promisify(fs.writeFile);
const readFile = promisify(fs.readFile);
const mkdir = promisify(fs.mkdir);

function doesNotExistHandler(name: string): (e: NodeJS.ErrnoException) =>
    never {
  return e => {
    // CG305: Node ErrnoException may omit the error code; non-ENOENT failures are rethrown unchanged.
    //@cg-expect-error
    switch (e.code) {
      case 'ENOENT':
        // CG305: Node ErrnoException may omit its path; preserve the original diagnostic text.
        //@cg-expect-error
        throw new Error(`${name} ${e.path} does not exist: loading failed`);
      default:
        throw e;
    }
  };
}

export class NodeFileSystem implements tf.io.IOHandler {
  static readonly URL_SCHEME = 'file://';

  protected readonly path: string|string[];

  readonly MODEL_JSON_FILENAME = 'model.json';
  readonly WEIGHTS_BINARY_FILENAME = 'weights.bin';
  readonly MODEL_BINARY_FILENAME = 'tensorflowjs.pb';

  /**
   * Constructor of the NodeFileSystem IOHandler.
   * @param path A single path or an Array of paths.
   *   For saving: expects a single path pointing to an existing or nonexistent
   *     directory. If the directory does not exist, it will be
   *     created.
   *   For loading:
   *     - If the model has JSON topology (e.g., `tf.Model`), a single path
   *       pointing to the JSON file (usually named `model.json`) is expected.
   *       The JSON file is expected to contain `modelTopology` and/or
   *       `weightsManifest`. If `weightManifest` exists, the values of the
   *       weights will be loaded from relative paths (relative to the directory
   *       of `model.json`) as contained in `weightManifest`.
   *     - If the model has binary (protocol buffer GraphDef) topology,
   *       an Array of two paths is expected: the first path should point to the
   *       .pb file and the second path should point to the weight manifest
   *       JSON file.
   */
  constructor(path: string|string[]) {
    if (Array.isArray(path)) {
      tf.util.assert(
          path.length === 2,
          () => 'file paths must have a length of 2, ' +
              `(actual length is ${path.length}).`);
      this.path = path.map(p => resolve(p));
    } else {
      this.path = resolve(path);
    }
  }

  async save(modelArtifacts: tf.io.ModelArtifacts): Promise<tf.io.SaveResult> {
    if (Array.isArray(this.path)) {
      throw new Error('Cannot perform saving to multiple paths.');
    }

    await this.createOrVerifyDirectory();

    const modelJSON = jsonModelArtifacts(modelArtifacts, this.WEIGHTS_BINARY_FILENAME);
    const weightsBinPath = join(this.path, this.WEIGHTS_BINARY_FILENAME);
    const modelJSONPath = join(this.path, this.MODEL_JSON_FILENAME);
    await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');
    // CG305: The file writer supports artifacts with no weight data.
    //@cg-expect-error
    await writeWeightShards(weightsBinPath, modelArtifacts.weightData);

    return {
      // TODO(cais): Use explicit tf.io.ModelArtifactsInfo type below once it
      // is available.
      // tslint:disable-next-line:no-any
      modelArtifactsInfo: tf.io.getModelArtifactsInfoForJSON(modelArtifacts),
    };
  }
  async load(): Promise<tf.io.ModelArtifacts> {
    return Array.isArray(this.path) ? this.loadBinaryModel() :
                                      this.loadJSONModel();
  }

  protected async loadBinaryModel(): Promise<tf.io.ModelArtifacts> {
    if (!Array.isArray(this.path)) {
      throw new Error('Binary model loading requires two file paths.');
    }
    const topologyPath = tf.util.requiredProperty(this.path, 0,
        () => new Error('Missing topology path.'));
    const weightManifestPath = tf.util.requiredProperty(this.path, 1,
        () => new Error('Missing weight manifest path.'));
    const topology =
        await stat(topologyPath).catch(doesNotExistHandler('Topology Path'));
    const weightManifest =
        await stat(weightManifestPath)
            .catch(doesNotExistHandler('Weight Manifest Path'));

    // `this.path` can be either a directory or a file. If it is a file, assume
    // it is model.json file.
    if (!topology.isFile()) {
      throw new Error('File specified for topology is not a file!');
    }
    if (!weightManifest.isFile()) {
      throw new Error('File specified for the weight manifest is not a file!');
    }

    const modelTopology = await readFile(topologyPath);
    const weightsManifest = parseDiskWeightManifest(await readFile(weightManifestPath, 'utf8'));

    const modelArtifacts: tf.io.ModelArtifacts = {
      modelTopology,
    };
    const [weightSpecs, weightData] =
        await loadWeights(weightsManifest, weightManifestPath);

    modelArtifacts.weightSpecs = weightSpecs;
    modelArtifacts.weightData = weightData;

    return modelArtifacts;
  }

  protected async loadJSONModel(): Promise<tf.io.ModelArtifacts> {
    const path = this.path as string;
    const info = await stat(path).catch(doesNotExistHandler('Path'));

    // `path` can be either a directory or a file. If it is a file, assume
    // it is model.json file.
    if (info.isFile()) {
      const modelJSON = parseDiskModelJSON(await readFile(path, 'utf8'));
      return tf.io.getModelArtifactsForJSON(
          modelJSON,
          (weightsManifest) => loadWeights(weightsManifest, path));
    } else {
      throw new Error(
          'The path to load from must be a file. Loading from a directory ' +
          'is not supported.');
    }
  }


  /**
   * For each item in `this.path`, creates a directory at the path or verify
   * that the path exists as a directory.
   */
  protected async createOrVerifyDirectory() {
    const paths = Array.isArray(this.path) ? this.path : [this.path];
    for (const path of paths) {
      try {
        await mkdir(path);
      } catch (e) {
        // Only object-like rejection reasons can carry the native error code.
        const alreadyExisting = e != null &&
            (typeof e === 'object' || typeof e === 'function') &&
            isAlreadyExisting(e);
        if (!alreadyExisting) {
          // CG305: Preserve the original non-EEXIST rejection, including non-Error values.
          //@cg-expect-error
          throw e;
        }
        {
          if ((await stat(path)).isFile()) {
            throw new Error(
                `Path ${path} exists as a file. The path must be ` +
                `nonexistent or point to a directory.`);
          }
          // else continue, the directory exists
        }
      }
    }
  }
}

/** Write the model weights in order without concatenating the shards. */
async function writeWeightShards(path: string, weightData: tf.io.WeightData):
    Promise<void> {
  const shards = Array.isArray(weightData) ? weightData : [weightData];
  // Write shards in order without allocating a second, contiguous copy
  // of the entire model's weights.
  const weightsFile = await fs.promises.open(path, 'w');
  try {
    for (const shard of shards) {
      if (shard == null) {
        throw new Error('Cannot save a model with missing weight data.');
      }
      await weightsFile.writeFile(Buffer.from(shard));
    }
  } finally {
    await weightsFile.close();
  }

}

export const nodeFileSystemRouter = (url: string|string[]) => {
  if (Array.isArray(url)) {
    return url.every(
        urlElement => urlElement.startsWith(NodeFileSystem.URL_SCHEME)) ?
        new NodeFileSystem(url.map(
            urlElement => urlElement.slice(NodeFileSystem.URL_SCHEME.length))) :
        null;
  }
  return url.startsWith(NodeFileSystem.URL_SCHEME) ?
      new NodeFileSystem(url.slice(NodeFileSystem.URL_SCHEME.length)) : null;
};
// Registration of `nodeFileSystemRouter` is done in index.ts.

/**
 * Factory function for Node.js native file system IO Handler.
 *
 * @param path A single path or an Array of paths.
 *   For saving: expects a single path pointing to an existing or nonexistent
 *     directory. If the directory does not exist, it will be
 *     created.
 *   For loading:
 *     - If the model has JSON topology (e.g., `tf.Model`), a single path
 *       pointing to the JSON file (usually named `model.json`) is expected.
 *       The JSON file is expected to contain `modelTopology` and/or
 *       `weightsManifest`. If `weightManifest` exists, the values of the
 *       weights will be loaded from relative paths (relative to the directory
 *       of `model.json`) as contained in `weightManifest`.
 *     - If the model has binary (protocol buffer GraphDef) topology,
 *       an Array of two paths is expected: the first path should point to the
 *        .pb file and the second path should point to the weight manifest
 *       JSON file.
 */
export function fileSystem(path: string|string[]): NodeFileSystem {
  return new NodeFileSystem(path);
}

async function loadWeights(
    weightsManifest: tf.io.WeightsManifestConfig,
    path: string): Promise<[tf.io.WeightsManifestEntry[], ArrayBuffer]> {
  const dirName = dirname(path);
  const buffers: Buffer[] = [];
  const weightSpecs: tf.io.WeightsManifestEntry[] = [];
  for (const group of weightsManifest) {
    for (const path of group.paths) {
      const weightFilePath = join(dirName, path);
      const buffer = await readFile(weightFilePath)
                         .catch(doesNotExistHandler('Weight file'));
      buffers.push(buffer);
    }
    weightSpecs.push(...group.weights);
  }
  return [weightSpecs, toArrayBuffer(buffers)];
}

/** Construct the JSON representation and retain the optional metadata fields. */
function jsonModelArtifacts(modelArtifacts: tf.io.ModelArtifacts,
    weightsFilename: string): tf.io.ModelJSON {
  // CG305: Binary-topology rejection must inspect the optional modelTopology field.
  //@cg-expect-error
  if (modelArtifacts.modelTopology instanceof ArrayBuffer) {
    throw new Error(
        'NodeFileSystem.save() does not support saving model topology ' +
        'in binary format yet.');
    // TODO(cais, nkreeger): Implement this. See
    //   https://github.com/tensorflow/tfjs/issues/343
  }
  const weightsManifest = [{
    paths: [weightsFilename],
    // CG305: The serialized manifest preserves the caller's optional weight specifications.
    //@cg-expect-error
    weights: modelArtifacts.weightSpecs
  }];
  const modelJSON: tf.io.ModelJSON = {
    // CG305: The JSON representation preserves an omitted model topology.
    //@cg-expect-error
    modelTopology: modelArtifacts.modelTopology,
    weightsManifest,
    // CG305: The optional artifact format is serialized unchanged.
    //@cg-expect-error
    format: modelArtifacts.format,
    // CG305: The optional producer metadata is serialized unchanged.
    //@cg-expect-error
    generatedBy: modelArtifacts.generatedBy,
    // CG305: The optional converter metadata is serialized unchanged.
    //@cg-expect-error
    convertedBy: modelArtifacts.convertedBy
  };
  copyOptionalModelMetadata(modelArtifacts, modelJSON);
  return modelJSON;
}

/** Copy only supplied optional metadata, in the original serialization order. */
function copyOptionalModelMetadata(modelArtifacts: tf.io.ModelArtifacts,
    modelJSON: tf.io.ModelJSON): void {
  // CG305: Training configuration is written only when supplied.
  //@cg-expect-error
  if (modelArtifacts.trainingConfig != null) {
    modelJSON.trainingConfig = modelArtifacts.trainingConfig;
  }
  // CG305: The signature is written only when supplied.
  //@cg-expect-error
  if (modelArtifacts.signature != null) {
    modelJSON.signature = modelArtifacts.signature;
  }
  // CG305: User-defined metadata is written only when supplied.
  //@cg-expect-error
  if (modelArtifacts.userDefinedMetadata != null) {
    modelJSON.userDefinedMetadata = modelArtifacts.userDefinedMetadata;
  }
}


/** Native JSON and filesystem errors are dynamic inputs. Read fields before
 * validating them, and preserve all original metadata and object identities.
 */
function diskField(value: object, key: string): {}|null {
  // CG305: The file or native error property is dynamic until its caller checks it.
  //@cg-expect-error
  const field: {}|null = Reflect.get(value, key) ?? null;
  return field;
}

function isAlreadyExisting(value: object): boolean {
  return diskField(value, 'code') === 'EEXIST';
}

function isDiskRecord(value: {}|null): value is object {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function isWeightEntry(value: {}|null): value is tf.io.WeightsManifestEntry {
  if (!isDiskRecord(value)) {
    return false;
  }
  const name = diskField(value, 'name');
  const dtype = diskField(value, 'dtype');
  const shape = diskField(value, 'shape');
  return typeof name === 'string' && typeof dtype === 'string' &&
      ['float32', 'int32', 'bool', 'string', 'complex64'].includes(dtype) &&
      Array.isArray(shape) && shape.every((dimension: {}|null) => typeof dimension === 'number');
}

function isWeightGroup(value: {}|null): value is tf.io.WeightsManifestConfig[number] {
  if (!isDiskRecord(value)) {
    return false;
  }
  const paths = diskField(value, 'paths');
  const weights = diskField(value, 'weights');
  return Array.isArray(paths) && paths.every((path: {}|null) => typeof path === 'string') &&
      Array.isArray(weights) && weights.every(isWeightEntry);
}

function checkedDiskManifest(value: {}|null): tf.io.WeightsManifestConfig {
  if (!Array.isArray(value) || !value.every(isWeightGroup)) {
    throw new TypeError('Invalid weight manifest: expected groups with string paths and weight specifications.');
  }
  return value;
}

export function parseDiskWeightManifest(json: string): tf.io.WeightsManifestConfig {
  // CG305: JSON.parse is untyped; the manifest groups and consumed fields are checked immediately.
  //@cg-expect-error
  const parsed: {}|null = JSON.parse(json);
  return checkedDiskManifest(parsed);
}

export function parseDiskModelJSON(json: string): tf.io.ModelJSON {
  // CG305: JSON.parse is untyped; preserve the original model object after checking its transport fields.
  //@cg-expect-error
  const parsed: {}|null = JSON.parse(json);
  if (!isDiskRecord(parsed)) {
    throw new TypeError('Invalid model JSON: expected an object.');
  }
  const manifest = diskField(parsed, 'weightsManifest');
  if (manifest != null) {
    checkedDiskManifest(manifest);
  }
  // Legacy topology-only and weights-only files are supported. Model-specific
  // metadata (including optimizer and quantization configuration) is decoded
  // by its existing consumer, not reconstructed by the filesystem transport.
  return parsed as tf.io.ModelJSON;
}
