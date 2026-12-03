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

/**
 * Checked access to the generated JavaScript protocol. Values stay at the
 * boundary until a consumer requests a concrete string, number, list or map.
 * Methods are always invoked with the original receiver (including jspb maps).
 */
class ProtoValue {
  constructor(private readonly value: unknown) {}

  record(label: string): Record<string, unknown> {
    const value = this.value;
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
      throw new Error(`Expected a protobuf object for ${label}`);
    }
    return value as Record<string, unknown>;
  }

  method(name: string, ...args: string[]): ProtoValue {
    const method = this.record(name)[name];
    if (typeof method !== 'function') {
      throw new Error(`Missing protobuf method ${name}`);
    }
    return new ProtoValue(Reflect.apply(method, this.value, args));
  }

  string(label: string): string {
    if (typeof this.value !== 'string') {
      throw new Error(`Expected a string for ${label}`);
    }
    return this.value;
  }

  number(label: string): number {
    if (typeof this.value !== 'number') {
      throw new Error(`Expected a number for ${label}`);
    }
    return this.value;
  }

  list<T>(label: string, decode: (item: ProtoValue) => T): T[] {
    if (!Array.isArray(this.value)) {
      throw new Error(`Expected a protobuf list for ${label}`);
    }
    const elements: unknown[] = this.value;
    return elements.map(item => decode(new ProtoValue(item)));
  }

  map<T>(decode: (item: ProtoValue) => T, skip: string|null = null):
      Record<string, T> {
    const cursor = this.method('keys');
    cursor.record('next');
    const entries: Array<[string, T]> = [];
    // jspb's keys() cursor need not implement Symbol.iterator.
    for (;;) {
      const next = cursor.method('next').record('map iterator');
      if (next.done === true) {
        break;
      }
      if (next.done !== false) {
        throw new Error('Invalid protobuf map iterator state');
      }
      const key = new ProtoValue(next.value).string('map key');
      if (key !== skip) {
        entries.push([key, decode(this.method('get', key))]);
      }
    }
    return Object.fromEntries(entries);
  }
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

function readTensorInfo(message: ProtoValue, dataTypes: object): ModelTensorInfo {
  const dtypeCode = message.method('getDtype').number('tensor dtype');
  const tfDtype = getEnumKeyFromValue(dataTypes, dtypeCode) ?? null;
  if (tfDtype == null) {
    throw new Error('Unsupported tensor DataType: undefined, try to modify the model in python to convert the datatype');
  }
  const dtype = mapTFDtypeToJSDtype(tfDtype);
  const name = message.method('getName').string('tensor name');
  // getDimList() returns protobuf Dim objects, not numeric dimension sizes.
  const shape = message.method('getTensorShape').method('getDimList')
      .list('tensor dimensions', dim => dim.method('getSize').number('dimension size'));
  return {dtype, tfDtype, name, shape};
}

/** Inspect the generated message without depending on the native TF binding. */
export function inspectSavedModelMetadata(message: unknown, rawDataTypes: unknown): MetaGraph[] {
  const dataTypes = new ProtoValue(rawDataTypes).record('DataType enum');
  const readTensor = (value: ProtoValue) => readTensorInfo(value, dataTypes);
  const readSignature = (value: ProtoValue): SignatureDefEntry => ({
    inputs: value.method('getInputsMap').map(readTensor),
    outputs: value.method('getOutputsMap').map(readTensor)
  });
  return new ProtoValue(message).method('getMetaGraphsList').list('metagraphs', graph => {
    const tags = graph.method('getMetaInfoDef').method('getTagsList')
        .list('metagraph tags', tag => tag.string('metagraph tag'));
    const signatureDefs = graph.method('getSignatureDefMap')
        .map(readSignature, SAVED_MODEL_INIT_OP_KEY);
    return {tags, signatureDefs};
  });
}
