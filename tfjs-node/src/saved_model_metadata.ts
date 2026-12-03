/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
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

import type {DataType, MetaGraph, ModelTensorInfo, SignatureDefEntry} from '@tensorflow/tfjs-core';

const SAVED_MODEL_INIT_OP_KEY = '__saved_model_init_op';

// Generated jspb code is a JavaScript boundary. Validate the actual returned
// values instead of asserting a TypeScript type for the entire generated API.
function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function requireRecord(value: unknown, label: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new Error(`Expected a protobuf object for ${label}`);
  }
  return value;
}

/** Invoke the generated API with its original receiver, then decode the result. */
function readMethod<T>(message: unknown, name: string,
    decode: (value: unknown) => T, ...args: string[]): T {
  const record = requireRecord(message, name);
  const method = record[name];
  if (typeof method !== 'function') {
    throw new Error(`Missing protobuf method ${name}`);
  }
  return decode(Reflect.apply(method, message, args));
}

function readList<T>(message: unknown, method: string, label: string,
    decode: (value: unknown) => T): T[] {
  return readMethod(message, method, value => {
    if (!Array.isArray(value)) {
      throw new Error(`Expected a protobuf list for ${label}`);
    }
    const elements: unknown[] = value;
    return elements.map(decode);
  });
}

function readString(value: unknown, label: string): string {
  if (typeof value !== 'string') {
    throw new Error(`Expected a string for ${label}`);
  }
  return value;
}

function readNumber(value: unknown, label: string): number {
  if (typeof value !== 'number') {
    throw new Error(`Expected a number for ${label}`);
  }
  return value;
}

function readMap<T>(message: unknown, readValue: (value: unknown) => T,
                    skip: string|null = null): Record<string, T> {
  const iterator = readMethod(message, 'keys', value => requireRecord(value, 'next'));
  const entries: Array<[string, T]> = [];
  // jspb's map keys() has a next() method, but is not necessarily an iterable.
  for (;;) {
    const next = readMethod(iterator, 'next', value => requireRecord(value, 'map iterator'));
    if (next.done === true) {
      break;
    }
    if (next.done !== false) {
      throw new Error('Invalid protobuf map iterator state');
    }
    const key = readString(next.value, 'map key');
    if (key !== skip) {
      entries.push([key, readMethod(message, 'get', readValue, key)]);
    }
  }
  return Object.fromEntries(entries);
}

/** Return the enum key matching the protobuf numeric value, if present. */
export function getEnumKeyFromValue(object: object, value: number): string|undefined {
  const entries: Array<[string, unknown]> = Object.entries(object);
  return entries.find(([, entry]) => entry === value)?.[0];
}

function mapTFDtypeToJSDtype(tfDtype: string): DataType {
  switch (tfDtype) {
    case 'DT_FLOAT': return 'float32';
    case 'DT_INT64':
    case 'DT_INT32':
    case 'DT_UINT8': return 'int32';
    case 'DT_BOOL': return 'bool';
    case 'DT_COMPLEX64': return 'complex64';
    case 'DT_STRING': return 'string';
    default:
      throw new Error(
          'Unsupported tensor DataType: ' + tfDtype +
          ', try to modify the model in python to convert the datatype');
  }
}

function readTensorInfo(message: unknown, dataTypes: object): ModelTensorInfo {
  const dtypeCode = readMethod(message, 'getDtype', value => readNumber(value, 'tensor dtype'));
  const tfDtype = getEnumKeyFromValue(dataTypes, dtypeCode) ?? null;
  if (tfDtype == null) {
    throw new Error('Unsupported tensor DataType: undefined, try to modify the model in python to convert the datatype');
  }
  const dtype = mapTFDtypeToJSDtype(tfDtype);
  const name = readMethod(message, 'getName', value => readString(value, 'tensor name'));
  // getDimList() returns protobuf Dim objects, not numeric dimension sizes.
  const shape = readMethod(message, 'getTensorShape', shapeMessage =>
      readList(shapeMessage, 'getDimList', 'tensor dimensions', dim =>
          readMethod(dim, 'getSize', value => readNumber(value, 'dimension size'))));
  return {dtype, tfDtype, name, shape};
}

/** Inspect the generated message without depending on the native TF binding. */
export function inspectSavedModelMetadata(message: unknown, rawDataTypes: unknown): MetaGraph[] {
  const dataTypes = requireRecord(rawDataTypes, 'DataType enum');
  const readTensor = (value: unknown) => readTensorInfo(value, dataTypes);
  const readSignature = (value: unknown): SignatureDefEntry => ({
    inputs: readMethod(value, 'getInputsMap', map => readMap(map, readTensor)),
    outputs: readMethod(value, 'getOutputsMap', map => readMap(map, readTensor))
  });
  return readList(message, 'getMetaGraphsList', 'metagraphs', graph => {
    const tags = readMethod(graph, 'getMetaInfoDef', metaInfo =>
        readList(metaInfo, 'getTagsList', 'metagraph tags',
            tag => readString(tag, 'metagraph tag')));
    const signatureDefs = readMethod(graph, 'getSignatureDefMap', map =>
        readMap(map, readSignature, SAVED_MODEL_INIT_OP_KEY));
    return {tags, signatureDefs};
  });
}
