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
  // CG305: The generated protobuf boundary accepts arbitrary message values before runtime validation.
  //@cg-expect-error
  constructor(private readonly value: unknown) {}

  // CG305: A protobuf object has dynamically named generated members whose values require validation.
  //@cg-expect-error
  record(label: string): Record<string, unknown> {
    // CG305: Inspect the unclassified protobuf value before deciding whether it is an object.
    //@cg-expect-error
    const value = this.value;
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
      throw new Error(`Expected a protobuf object for ${label}`);
    }
    // CG305: The checked object may contain arbitrary generated protobuf members.
    //@cg-expect-error
    return value as Record<string, unknown>;
  }

  method(name: string, ...args: string[]): ProtoValue {
    // CG305: A generated method is looked up dynamically and checked for callability before invocation.
    //@cg-expect-error
    const method = this.record(name)[name];
    if (typeof method !== 'function') {
      throw new Error(`Missing protobuf method ${name}`);
    }
    // CG305: Generated protobuf methods have arbitrary return types; preserve their original receiver and validate the result in ProtoValue.
    //@cg-expect-error
    return new ProtoValue(Reflect.apply(method, this.value, args));
  }

  string(label: string): string {
    // CG305: The generated field is checked for string type before returning it.
    //@cg-expect-error
    if (typeof this.value !== 'string') {
      throw new Error(`Expected a string for ${label}`);
    }
    return this.value;
  }

  number(label: string): number {
    // CG305: The generated field is checked for numeric type before returning it.
    //@cg-expect-error
    if (typeof this.value !== 'number') {
      throw new Error(`Expected a number for ${label}`);
    }
    return this.value;
  }

  list<T>(label: string, decode: (item: ProtoValue) => T): T[] {
    // CG305: The generated field is checked for array type before decoding its members.
    //@cg-expect-error
    if (!Array.isArray(this.value)) {
      throw new Error(`Expected a protobuf list for ${label}`);
    }
    // CG305: Array elements remain unclassified until the supplied protobuf decoder examines them.
    //@cg-expect-error
    const elements: unknown[] = this.value;
    // CG305: Each generated list item is independently decoded.
    //@cg-expect-error
    return elements.map(item => decode(new ProtoValue(item)));
  }

  map<T>(decode: (item: ProtoValue) => T, skip: string|null = null):
      Record<string, T> {
    const cursor = this.method('keys');
    // CG305: Validate the generated map cursor object before advancing it.
    //@cg-expect-error
    cursor.record('next');
    const entries: Array<[string, T]> = [];
    // jspb's keys() cursor need not implement Symbol.iterator.
    for (;;) {
      // CG305: The generated map iterator result is validated before reading done and value.
      //@cg-expect-error
      const next = cursor.method('next').record('map iterator');
      // CG305: The generated iterator's done flag must be inspected for exact true.
      //@cg-expect-error
      if (next.done === true) {
        break;
      }
      // CG305: The generated iterator's done flag must be exact false for a yielded item.
      //@cg-expect-error
      if (next.done !== false) {
        throw new Error('Invalid protobuf map iterator state');
      }
      // CG305: The generated iterator value is checked as a string key.
      //@cg-expect-error
      const key = new ProtoValue(next.value).string('map key');
      if (key !== skip) {
        entries.push([key, decode(this.method('get', key))]);
      }
    }
    return Object.fromEntries(entries);
  }
}

/** Return the enum key matching the protobuf numeric value, if present. */
// CG305: An unmatched enum value returns undefined as documented.
//@cg-expect-error
export function getEnumKeyFromValue(object: object, value: number): string|undefined {
  // CG305: The enum object can contain heterogeneous entries; equality checks the actual values.
  //@cg-expect-error
  const entries: Array<[string, unknown]> = Object.entries(object);
  // CG305: A missing enum match must return undefined rather than a fabricated dtype.
  //@cg-expect-error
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
// CG305: The generated message and enum are intentionally unclassified at the native binding boundary.
//@cg-expect-error
export function inspectSavedModelMetadata(message: unknown, rawDataTypes: unknown): MetaGraph[] {
  // CG305: The generated enum is validated as an object before lookup.
  //@cg-expect-error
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
