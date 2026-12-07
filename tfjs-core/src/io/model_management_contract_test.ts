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

// Initialise the real platform for standalone Jasmine execution.
import '../base_side_effects';
import './passthrough_test';

import {ModelStoreManagerRegistry, moveModel} from './model_management';
import {getModelArtifactsForJSONSync, getModelArtifactsInfoForJSON, getModelJSONForModelArtifacts} from './io_utils';
import {listStoredModels, loadStoredModelArtifacts, purgeStoredModelArtifacts} from './local_storage';
import {IORouterRegistry} from './router_registry';
import {ModelArtifacts, ModelArtifactsInfo, ModelJSON} from './types';
import {HTTPRequest, httpRouter} from './http';
import {requiredTestEntry, requiredTestProperty, rejectedErrorMessage} from '../test_util';

describe('HTTP model and weight transport boundaries', () => {
  it('keeps topology-only metadata and omitted weight fields', async () => {
    const url = 'https://example.test/model.json';
    const json = {modelTopology: {name: 'model'}, userDefinedMetadata: {nested: [0, false, null]}};
    const requests: string[] = [];
    const handler = new HTTPRequest(url, {fetchFunc: async input => {
      requests.push(String(input));
      return new Response(JSON.stringify(json));
    }});
    const artifacts = await handler.load();
    expect(requests).toEqual([url]);
    expect(artifacts.modelTopology).toEqual(json.modelTopology);
    expect(artifacts.userDefinedMetadata).toEqual(json.userDefinedMetadata);
    expect(Object.keys(artifacts)).toEqual([
      'modelTopology', 'format', 'generatedBy', 'convertedBy', 'userDefinedMetadata'
    ]);
    expect(Object.prototype.hasOwnProperty.call(artifacts, 'weightData')).toBeFalse();
  });

  it('loads weight specs and shard bytes in manifest order', async () => {
    const url = 'https://example.test/model.json?v=1';
    const json: ModelJSON = {modelTopology: {}, weightsManifest: [
      {paths: ['a', 'b'], weights: [{name: 'one', dtype: 'float32', shape: [1]}]},
      {paths: ['c'], weights: [{name: 'two', dtype: 'float32', shape: [1]}]}
    ]};
    const requests: string[] = [];
    const handler = new HTTPRequest(url, {fetchFunc: async input => {
      const request = String(input);
      requests.push(request);
      if (request === url) {
        return new Response(JSON.stringify(json));
      }
      const shard = new Map([['a', [0, 1]], ['b', [2, 3]], ['c', [4, 5, 6, 7]]]);
      const name = request.slice(request.lastIndexOf('/') + 1, request.indexOf('?'));
      return new Response(new Uint8Array(shard.get(name) ?? []));
    }});
    const artifacts = await handler.load();
    expect(requests).toEqual([url, 'https://example.test/a?v=1',
      'https://example.test/b?v=1', 'https://example.test/c?v=1']);
    const specs = requiredTestProperty(artifacts, 'weightSpecs');
    expect(specs.map(spec => spec.name)).toEqual(['one', 'two']);
    const bytes = requiredTestProperty(artifacts, 'weightData');
    if (!Array.isArray(bytes)) {
      throw new Error('Expected ordered HTTP shard buffers.');
    }
    expect(bytes.map(buffer => Array.from(new Uint8Array(buffer))))
        .toEqual([[0, 1], [2, 3], [4, 5, 6, 7]]);
  });

  it('retains the JSON parse diagnostic and supports the HTTP URL pair router', async () => {
    const url = 'https://example.test/model.json';
    const handler = new HTTPRequest(url, {fetchFunc: async () => new Response('{')});
    expect(await rejectedErrorMessage(handler.load())).toBe(
        'Failed to parse model JSON of response from ' + url +
        '. Please make sure the server is serving valid JSON for this request.');
    expect(new HTTPRequest(url)).toBeInstanceOf(HTTPRequest);
    expect(new HTTPRequest(url, null)).toBeInstanceOf(HTTPRequest);
    expect(httpRouter([url, 'https://example.test/weights.bin'])).toBeInstanceOf(HTTPRequest);
    expect(httpRouter([url, 'file://weights.bin'])).toBeNull();
  });
});

describe('model JSON metadata round trip', () => {
  it('retains present graph metadata and omits null metadata in wire order', () => {
    const signature = {inputs: {}};
    const artifacts: ModelArtifacts = {
      modelTopology: {}, convertedBy: null, signature,
      userDefinedMetadata: null, modelInitializer: {},
      initializerSignature: null
    };
    const json = getModelJSONForModelArtifacts(artifacts, []);
    expect(Object.keys(json)).toEqual(['modelTopology', 'format', 'generatedBy',
      'convertedBy', 'weightsManifest', 'signature', 'modelInitializer']);
    const restored = getModelArtifactsForJSONSync(json, [], new ArrayBuffer(0));
    expect(requiredTestProperty(restored, 'signature')).toBe(signature);
    expect(requiredTestProperty(restored, 'convertedBy')).toBeNull();
    expect(Object.keys(restored)).toEqual(['modelTopology', 'format', 'generatedBy',
      'convertedBy', 'weightSpecs', 'weightData', 'signature', 'modelInitializer']);
  });
});

describe('model store scheme identity', () => {
  it('registers prototype-named schemes as own entries', () => {
    const restore = ModelStoreManagerRegistry.isolateForTest();
    const info: ModelArtifactsInfo = {
      dateSaved: new Date(0), modelTopologyType: 'JSON'
    };
    const manager = {listModels: async () => ({}), removeModel: async () => info};
    try {
      expect(() => ModelStoreManagerRegistry.getManager('constructor'))
          .toThrowError("Cannot find model manager for scheme 'constructor'");
      for (const scheme of ['__proto__', 'constructor', 'toString']) {
        ModelStoreManagerRegistry.registerManager(`${scheme}://`, manager);
        expect(ModelStoreManagerRegistry.getManager(scheme)).toBe(manager);
        expect(() => ModelStoreManagerRegistry.registerManager(scheme, manager))
            .toThrowError(`A model store manager is already registered for scheme '${scheme}'.`);
      }
      expect(ModelStoreManagerRegistry.getSchemes()).toEqual(
          ['__proto__', 'constructor', 'toString']);
    } finally {
      restore();
    }
  });
});

describe('model move storage boundary', () => {
  const source = 'probe-source://model';
  const destination = 'probe-destination://model';
  const sameDestination = 'probe-source://new-model';
  const info: ModelArtifactsInfo = {
    dateSaved: new Date(0), modelTopologyType: 'JSON'
  };
  const artifacts: ModelArtifacts = {modelTopology: {}};
  let events: string[];
  let restore: () => void;

  beforeEach(() => {
    events = [];
    restore = IORouterRegistry.isolateForTest();
    IORouterRegistry.registerLoadRouter(url => url === source ? {
      load: async () => { events.push('load'); return artifacts; }
    } : null);
    spyOn(ModelStoreManagerRegistry, 'getManager').and.returnValue({
      listModels: async () => ({}),
      removeModel: async (path: string) => { events.push(`remove:${path}`); return info; }
    });
  });
  afterEach(() => restore());

  it('deletes the original only after a cross-medium save succeeds', async () => {
    IORouterRegistry.registerSaveRouter(url => url === destination ? {
      save: async data => {
        expect(data).toBe(artifacts);
        events.push('save');
        return {modelArtifactsInfo: info};
      }
    } : null);
    expect(await moveModel(source, destination)).toBe(info);
    expect(events).toEqual(['load', 'save', 'remove:model']);
  });

  it('retains the original when a cross-medium save fails', async () => {
    const failure = new Error('destination unavailable');
    IORouterRegistry.registerSaveRouter(url => url === destination ? {
      save: async () => { events.push('save'); throw failure; }
    } : null);
    await moveModel(source, destination).then(
        () => { throw new Error('Expected move to reject.'); },
        (error: Error) => { expect(error).toBe(failure); });
    expect(events).toEqual(['load', 'save']);
  });

  it('retains the same-medium space-saving order', async () => {
    IORouterRegistry.registerSaveRouter(url => url === sameDestination ? {
      save: async () => { events.push('save'); return {modelArtifactsInfo: info}; }
    } : null);
    await moveModel(source, sameDestination);
    expect(events).toEqual(['load', 'remove:model', 'save']);
  });
});


describe('local storage enumeration contracts', () => {
  it('lists own model paths and removes every matching key in original order', () => {
    const info = JSON.stringify({dateSaved: new Date(0), modelTopologyType: 'JSON'});
    const entries = new Map<string, string>([
      ['tensorflowjs_models/__proto__/info', info],
      ['tensorflowjs_models/__proto__/weight_data', 'a'],
      ['unrelated', 'keep'],
      ['tensorflowjs_models/constructor/info', info],
      ['tensorflowjs_models/constructor/model_topology', '{}'],
      ['tensorflowjs_models/normal/info', info],
      ['tensorflowjs_models/normal/weight_specs', '[]'],
      ['tensorflowjs_models/', 'keep']
    ]);
    const storage = {
      get length() { return entries.size; },
      key(index: number) { return Array.from(entries.keys())[index] ?? null; },
      getItem(key: string) { return entries.get(key) ?? null; },
      removeItem(key: string) { entries.delete(key); }
    };
    const models = listStoredModels(storage);
    expect(Object.keys(models)).toEqual(['__proto__', 'constructor', 'normal']);
    expect(Reflect.getPrototypeOf(models)).toBe(Object.prototype);
    expect(JSON.stringify(requiredTestEntry(models, '__proto__'))).toBe(info);
    expect(purgeStoredModelArtifacts(storage)).toEqual(['__proto__', 'constructor', 'normal']);
    expect(Array.from(entries.keys())).toEqual(['unrelated', 'tensorflowjs_models/']);
    expect(purgeStoredModelArtifacts(storage)).toEqual([]);
  });
});


describe('JSON artifact byte measurements', () => {
  it('always measures all three sizes, including omitted fields', () => {
    const empty = getModelArtifactsInfoForJSON({});
    expect(empty.modelTopologyBytes).toBe(0);
    expect(empty.weightSpecsBytes).toBe(0);
    expect(empty.weightDataBytes).toBe(0);
    const complete = getModelArtifactsInfoForJSON({
      modelTopology: {}, weightSpecs: [], weightData: new ArrayBuffer(8)
    });
    expect(complete.modelTopologyBytes).toBe(2);
    expect(complete.weightSpecsBytes).toBe(2);
    expect(complete.weightDataBytes).toBe(8);
  });
});

describe('stored artifact load boundaries', () => {
  const prefix = 'tensorflowjs_models/probe/';
  function fixture(): Map<string, string> {
    return new Map([
      ['info', '{"modelTopologyType":"JSON","dateSaved":"1970-01-01T00:00:00.000Z"}'],
      ['model_topology', '{"node":[]}'],
      ['weight_specs', '[]'],
      ['weight_data', '']
    ]);
  }
  function load(entries: Map<string, string>): ModelArtifacts {
    return loadStoredModelArtifacts({
      getItem: key => entries.get(key.slice(prefix.length)) ?? null
    }, 'probe');
  }
  it('loads valid records and preserves absent metadata', () => {
    const result = load(fixture());
    expect(requiredTestProperty(result, 'modelTopology')).toEqual({node: []});
    expect(requiredTestProperty(result, 'weightSpecs')).toEqual([]);
    expect(requiredTestProperty(result, 'weightData')).toEqual(new ArrayBuffer(0));
    expect(Object.keys(result)).toEqual(['modelTopology', 'weightSpecs', 'weightData']);
  });
  it('reports missing records in the existing read order', () => {
    const entries = fixture();
    entries.delete('info');
    entries.delete('model_topology');
    expect(() => load(entries)).toThrowError(/no model with name 'probe'/);
    entries.set('info', '{"modelTopologyType":"JSON"}');
    expect(() => load(entries)).toThrowError(/topology.*missing/);
    entries.set('model_topology', '{}');
    entries.delete('weight_specs');
    expect(() => load(entries)).toThrowError(/weight specs.*missing/);
    entries.set('weight_specs', '[]');
    entries.delete('weight_data');
    expect(() => load(entries)).toThrowError(/binary weight values.*missing/);
  });
  it('validates format before payloads and metadata before binary data', () => {
    const entries = fixture();
    const reads: string[] = [];
    const storage = {getItem: (key: string): string|null => {
      const suffix = key.slice(prefix.length);
      reads.push(suffix);
      return entries.get(suffix) ?? null;
    }};
    entries.set('info', '{"modelTopologyType":"GraphDef"}');
    entries.set('model_topology', '{');
    expect(() => loadStoredModelArtifacts(storage, 'probe'))
        .toThrowError(/does not support loading non-JSON/);
    expect(reads).toEqual(['info']);

    entries.set('info', '{"modelTopologyType":"JSON"}');
    entries.set('model_topology', '{}');
    entries.set('model_metadata', '{');
    entries.delete('weight_data');
    reads.length = 0;
    expect(() => loadStoredModelArtifacts(storage, 'probe')).toThrowError(SyntaxError);
    expect(reads).toEqual(['info', 'model_topology', 'weight_specs', 'model_metadata']);

    entries.delete('model_metadata');
    reads.length = 0;
    expect(() => loadStoredModelArtifacts(storage, 'probe'))
        .toThrowError(/binary weight values.*missing/);
    expect(reads).toEqual(['info', 'model_topology', 'weight_specs', 'model_metadata', 'weight_data']);
  });
  it('preserves native JSON syntax failures and null topology rejection', () => {
    for (const key of ['info', 'model_topology', 'weight_specs', 'model_metadata']) {
      const entries = fixture();
      entries.set(key, '{');
      expect(() => load(entries)).toThrowError(SyntaxError);
    }
    const entries = fixture();
    entries.set('model_topology', 'null');
    expect(() => load(entries)).toThrowError(/topology.*missing/);
  });
  it('retains the legacy non-null JSON topology and metadata date representation', () => {
    const entries = fixture();
    entries.set('model_topology', '0');
    expect(requiredTestProperty(load(entries), 'modelTopology')).toBe(0);
    const info = listStoredModels({
      length: 1, key: () => prefix + 'info',
      getItem: () => '{"modelTopologyType":"JSON","dateSaved":"1970-01-01T00:00:00.000Z"}'
    });
    expect(JSON.stringify(requiredTestEntry(info, 'probe')))
        .toBe('{"modelTopologyType":"JSON","dateSaved":"1970-01-01T00:00:00.000Z"}');
  });
});
