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

import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import {getEnumKeyFromValue, inspectSavedModelMetadata} from './saved_model_metadata';

describe('SavedModel metadata', () => {
  const types = {DT_FLOAT: 1, DT_INT32: 3};

  function tensor(name: string, dimensions: number[], dtype = 1) {
    return {
      getDtype: () => dtype,
      getName: () => name,
      getTensorShape: () => ({getDimList: () => dimensions.map(size => ({getSize: () => size}))})
    };
  }

  function graph(inputs: Map<string, ReturnType<typeof tensor>>,
                 outputs: Map<string, ReturnType<typeof tensor>>) {
    return {
      getMetaGraphsList: () => [{
        getMetaInfoDef: () => ({getTagsList: () => ['serve']}),
        getSignatureDefMap: () => new Map([
          ['__saved_model_init_op', {}],
          ['serving_default', {getInputsMap: () => inputs, getOutputsMap: () => outputs}]
        ])
      }]
    };
  }

  it('projects numeric dimensions, scalar shapes, dtypes and tags', () => {
    const model = graph(new Map([['input', tensor('x:0', [-1, 3])]]),
        new Map([['output', tensor('y:0', [], 3)]]));
    expect(inspectSavedModelMetadata(model, types)).toEqual([{
      tags: ['serve'],
      signatureDefs: {serving_default: {
        inputs: {input: {name: 'x:0', shape: [-1, 3], tfDtype: 'DT_FLOAT', dtype: 'float32'}},
        outputs: {output: {name: 'y:0', shape: [], tfDtype: 'DT_INT32', dtype: 'int32'}}
      }}
    }]);
  });

  it('rejects unsupported dtypes and malformed generated messages', () => {
    expect(() => inspectSavedModelMetadata(
        graph(new Map([['input', tensor('x:0', [], 42)]]), new Map<string, ReturnType<typeof tensor>>()), types))
        .toThrowError(/Unsupported tensor DataType/);
    expect(() => inspectSavedModelMetadata({}, types))
        .toThrowError('Missing protobuf method getMetaGraphsList');
  });

  it('validates each nested list and dimension at the generated API boundary', () => {
    const invalid = graph(new Map([['input', tensor('x:0', [2])]]),
        new Map<string, ReturnType<typeof tensor>>());
    const metagraph = invalid.getMetaGraphsList()[0] ?? null;
    if (metagraph == null) {
      throw new Error('Missing metagraph fixture');
    }
    expect(() => inspectSavedModelMetadata({
      getMetaGraphsList: () => [{...metagraph, getMetaInfoDef: () => ({
        getTagsList: () => 'serve'
      })}]
    }, types)).toThrowError('Expected a protobuf list for metagraph tags');
    const malformed = {
      ...tensor('bad:0', []),
      getTensorShape: () => ({getDimList: () => [{getSize: () => '2'}]})
    };
    const model = {
      getMetaGraphsList: () => [{
        getMetaInfoDef: () => ({getTagsList: () => ['serve']}),
        getSignatureDefMap: () => new Map([['serving_default', {
          getInputsMap: () => new Map([['input', malformed]]),
          getOutputsMap: () => new Map<string, ReturnType<typeof tensor>>()
        }]])
      }]
    };
    expect(() => inspectSavedModelMetadata(model, types))
        .toThrowError('Expected a number for dimension size');
  });

  it('preserves the receiver while invoking generated methods', () => {
    const model = graph(new Map([['input', tensor('x:0', [2])]]),
        new Map<string, ReturnType<typeof tensor>>());
    const messages = model.getMetaGraphsList();
    const wrapper = {
      messages,
      getMetaGraphsList() { return this.messages; }
    };
    expect(inspectSavedModelMetadata(wrapper, types))
        .toEqual(inspectSavedModelMetadata(model, types));
  });

  it('supports non-iterable jspb map cursors and own special-name entries', () => {
    const input = tensor('x:0', [0, -1]);
    const values = new Map([['__proto__', input], ['constructor', input]]);
    const inputMap = {
      values,
      keys() {
        const keys = Array.from(this.values.keys());
        let index = 0;
        return {next: () => index === keys.length ? {done: true} :
            {done: false, value: fixtureChecks.requiredTestElement(keys, index++)}};
      },
      // CG305: The mock protobuf map must return undefined for an absent key, just like the generated API.
      //@cg-expect-error
      get(key: string) { return this.values.get(key); }
    };
    const model = {
      getMetaGraphsList: () => [{
        getMetaInfoDef: () => ({getTagsList: () => ['serve']}),
        getSignatureDefMap: () => new Map([['serving_default', {
          getInputsMap: () => inputMap,
          getOutputsMap: () => new Map<string, ReturnType<typeof tensor>>()
        }]])
      }]
    };
    const result = inspectSavedModelMetadata(model, types);
    const metagraph = result[0] ?? null;
    if (metagraph == null) {
      throw new Error('Missing decoded metagraph');
    }
    const signature = metagraph.signatureDefs['serving_default'] ?? null;
    if (signature == null) {
      throw new Error('Missing serving_default signature');
    }
    const inputs = signature.inputs;
    expect(Object.keys(inputs)).toEqual(['__proto__', 'constructor']);
    const protoInput = inputs['__proto__'] ?? null;
    if (protoInput == null) {
      throw new Error('Missing __proto__ input');
    }
    expect(fixtureChecks.requiredTestProperty(protoInput, "shape")).toEqual([0, -1]);
    const constructorInput = inputs['constructor'] ?? null;
    if (constructorInput == null) {
      throw new Error('Missing constructor input');
    }
    expect(constructorInput.name).toBe('x:0');
    expect(Reflect.getPrototypeOf(inputs)).toBe(Object.prototype);
  });

  it('rejects malformed map cursors before reading entries', () => {
    const model = {
      getMetaGraphsList: () => [{
        getMetaInfoDef: () => ({getTagsList: (): string[] => []}),
        getSignatureDefMap: () => ({
          keys: () => ({next: () => ({done: 'false', value: 'key'})}),
          get: () => { throw new Error('unexpected entry read'); }
        })
      }]
    };
    expect(() => inspectSavedModelMetadata(model, types))
        .toThrowError('Invalid protobuf map iterator state');
  });

  it('preserves enum lookup for known and unknown numeric values', () => {
    expect(getEnumKeyFromValue(types, 3) ?? null).toBe('DT_INT32');
    // CG305: The enum lookup fixture explicitly checks undefined for an unknown numeric value.
    //@cg-expect-error
    expect(getEnumKeyFromValue(types, 42)).toBeUndefined();
  });
});
