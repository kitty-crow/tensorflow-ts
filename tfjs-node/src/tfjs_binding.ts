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

import {backend_util} from '@tensorflow/tfjs';

export declare class TensorMetadata {
  id: number;
  shape: number[];
  dtype: number;
}

export declare class TFEOpAttr {
  name: string;
  type: number;
  value: boolean|number|object|string|number[];
}

export interface TFJSBinding {
  // Creates a tensor with the backend.
  createTensor(
      shape: number[], dtype: number,
      buffer: backend_util.BackendValues): number;

  // Deletes a tensor with the backend.
  deleteTensor(tensorId: number): void;

  // Reads data-sync from a tensor on the backend.
  tensorDataSync(tensorId: number): Float32Array|Int32Array|Uint8Array;

  // Executes an Op on the backend, returns an array of output TensorMetadata.
  executeOp(
      opName: string, opAttrs: TFEOpAttr[], inputTensorIds: number[],
      numOutputs: number): TensorMetadata[];

  // Load a SavedModel from a path.
  loadSavedModel(exportDir: string, tags: string): number;

  // Remove a SavedModel from memory.
  deleteSavedModel(savedModelId: number): void;

  // Execute a SavedModel with input, returns an array of output TensorMetadata.
  runSavedModel(
      savedModelId: number, inputTensorIds: number[], inputOpNames: string,
      outputOpNames: string): TensorMetadata[];

  getNumOfSavedModels(): number;
  getNumOfTensors(): number;
  isUsingGpuDevice(): boolean;

  // TF Types
  TF_FLOAT: number;
  TF_INT32: number;
  TF_INT64: number;
  TF_BOOL: number;
  TF_COMPLEX64: number;
  TF_STRING: number;
  TF_RESOURCE: number;
  TF_UINT8: number;

  // TF OpAttrTypes
  TF_ATTR_STRING: number;
  TF_ATTR_INT: number;
  TF_ATTR_FLOAT: number;
  TF_ATTR_BOOL: number;
  TF_ATTR_TYPE: number;
  TF_ATTR_SHAPE: number;

  TF_Version: string;
}


/** N-API exports non-enumerable properties; read and check their actual values. */
function nativeExport(module: object, name: string): {}|null {
  // CG305: Native module exports are dynamically typed. Consumers below check the required export kinds.
  //@cg-expect-error
  const value: {}|null = Reflect.get(module, name) ?? null;
  return value;
}

interface NativeModuleLocator {
  find(packageJson: string): string;
}

function isNativeModuleLocator(value: {}): value is NativeModuleLocator {
  return value != null && (typeof value === 'object' || typeof value === 'function') &&
      typeof nativeExport(value, 'find') === 'function';
}

export function findNativeBindingPath(packageJson: string): string {
  // CG305: node-pre-gyp's CommonJS entrypoint is dynamically typed; verify the locator interface.
  //@cg-expect-error
  const locator: {} = require('@mapbox/node-pre-gyp');
  if (!isNativeModuleLocator(locator)) {
    throw new TypeError('Invalid node-pre-gyp module locator.');
  }
  const bindingPath = locator.find(packageJson);
  if (typeof bindingPath !== 'string') {
    throw new TypeError('Expected native binding path.');
  }
  return bindingPath;
}

/** Validate the exact runtime export inventory in binding/tfjs_binding.cc. */
export function isNativeBinding(value: {}): value is TFJSBinding {
  if (value == null || typeof value !== 'object') {
    return false;
  }
  const methods = ['createTensor', 'deleteTensor', 'tensorDataSync', 'executeOp',
    'loadSavedModel', 'deleteSavedModel', 'runSavedModel', 'getNumOfSavedModels',
    'getNumOfTensors', 'isUsingGpuDevice'];
  const constants = ['TF_FLOAT', 'TF_INT32', 'TF_INT64', 'TF_BOOL', 'TF_COMPLEX64',
    'TF_STRING', 'TF_RESOURCE', 'TF_UINT8', 'TF_ATTR_STRING', 'TF_ATTR_INT',
    'TF_ATTR_FLOAT', 'TF_ATTR_BOOL', 'TF_ATTR_TYPE', 'TF_ATTR_SHAPE'];
  return methods.every(name => typeof nativeExport(value, name) === 'function') &&
      constants.every(name => typeof nativeExport(value, name) === 'number') &&
      typeof nativeExport(value, 'TF_Version') === 'string';
}

export function loadNativeBinding(bindingPath: string): TFJSBinding {
  // CG305: The N-API addon is dynamically loaded; all declared runtime exports are checked before use.
  //@cg-expect-error
  const module: {} = require(bindingPath);
  if (!isNativeBinding(module)) {
    throw new TypeError('Invalid TensorFlow native binding exports.');
  }
  return module;
}


/** Validate the package identity consumed by native backend registration. */
export function nativePackageName(manifest: {}): string {
  if (manifest == null || typeof manifest !== 'object') {
    throw new TypeError('Invalid TensorFlow Node package manifest.');
  }
  const name = nativeExport(manifest, 'name');
  if (typeof name !== 'string') {
    throw new TypeError('TensorFlow Node package manifest requires a name.');
  }
  return name;
}
