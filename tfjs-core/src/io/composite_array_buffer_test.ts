/**
 * @license
 * Copyright 2023 Google LLC. All Rights Reserved.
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

import {expectArraysEqual, requiredTestEntry, requiredTestProperty, rejectedErrorMessage, inspectTestOwnProperty} from '../test_util';
import {CompositeArrayBuffer, search} from './composite_array_buffer';
import {ENGINE} from '../engine';
import {Tensor} from '../tensor';
import {NamedTensorMap} from '../tensor_types';
import {decodeWeights, decodeWeightsStream, getModelArtifactsForJSON, getModelArtifactsForJSONSync} from './io_utils';
import {ModelJSON, requiredWeightByteSize, WeightData, WeightsManifestEntry} from './types';
import {streamWeights, weightsLoaderFactory} from './weights_loader';

describe('weight shard selection', () => {
  it('retains quantised and ordinary weight offsets across shards', async () => {
    const values = new Map<number, number[]>();
    let id = 801;
    spyOn(ENGINE, 'makeTensor').and.callFake((data, shape, dtype) => {
      if (!(data instanceof Float32Array)) {
        throw new Error('Expected float weights');
      }
      const result = new Tensor(shape, dtype, {}, id++);
      values.set(result.id, Array.from(data));
      return result;
    });
    const bytes = new Uint8Array(6);
    bytes.set([2, 4]);
    bytes.set(new Uint8Array(new Float32Array([9]).buffer), 2);
    const specs: WeightsManifestEntry[] = [
      {name: 'quantised', dtype: 'float32', shape: [2],
        quantization: {dtype: 'uint8', min: -1, scale: 0.5}},
      {name: 'plain', dtype: 'float32', shape: [1]}
    ];
    const load = weightsLoaderFactory(async urls => {
      expect(urls).toEqual(['./first', './second']);
      return [bytes.slice(0, 3).buffer, bytes.slice(3).buffer];
    });
    const weights = await load([{paths: ['first', 'second'], weights: specs}],
        './', ['plain', 'quantised']);
    expect(Object.keys(weights)).toEqual(['quantised', 'plain']);
    expect((values.get(requiredTestEntry(weights, 'quantised').id) ?? null)).toEqual([0, 1]);
    expect((values.get(requiredTestEntry(weights, 'plain').id) ?? null)).toEqual([9]);
  });

  it('rejects present but absent quantisation before fetching shards', async () => {
    const malformed: WeightsManifestEntry = {
      name: 'bad', dtype: 'float32', shape: [1]
    };
    // CG305: Explicit own undefined quantization metadata is the malformed-input fixture.
    //@cg-expect-error
    Object.defineProperty(malformed, 'quantization', {value: undefined});
    let calls = 0;
    const load = weightsLoaderFactory(async () => {
      calls++;
      return [];
    });
    expect(await rejectedErrorMessage(load([{paths: ['bad'], weights: [malformed]}])))
        .toMatch(/dtype/);
    expect(calls).toBe(0);
  });
  it('requests only selected groups in manifest order and retains path order', async () => {
    const failure = new Error('stop before decoding');
    const requests: string[][] = [];
    const load = weightsLoaderFactory(async urls => {
      requests.push(urls.slice());
      throw failure;
    });
    // CG305: Jasmine async matcher permits arbitrary rejection reasons when testing failed weight loading.
    //@cg-expect-error
    await expectAsync(load([
      {paths: ['a', 'b'], weights: [{name: 'first', dtype: 'float32', shape: [1]}]},
      {paths: ['c'], weights: [{name: 'ignored', dtype: 'float32', shape: [1]}]},
      {paths: ['d'], weights: [{name: 'last', dtype: 'float32', shape: [1]}]}
    ], './', ['last', 'first', 'first'])).toBeRejectedWith(failure);
    expect(requests).toEqual([['./a', './b', './d']]);
  });

  it('rejects missing names before requesting data and handles no selection', async () => {
    let calls = 0;
    const load = weightsLoaderFactory(async urls => {
      calls++;
      expect(urls).toEqual([]);
      return [];
    });
    const manifest: import('./types').WeightsManifestConfig = [
      {paths: ['a'], weights: [{name: 'present', dtype: 'float32', shape: [1]}]}
    ];
    // CG305: Jasmine async matcher permits arbitrary rejection reasons when testing duplicate weight names.
    //@cg-expect-error
    await expectAsync(load(manifest, './', ['missing', 'missing']))
        .toBeRejectedWithError(/Could not find weights in manifest with names: missing, missing/);
    expect(calls).toBe(0);
    expect(await load(manifest, './', [])).toEqual({});
    expect(calls).toBe(1);
  });
});

describe('weight stream response boundary', () => {
  it('retains chunk order across response boundaries and reports progress', async () => {
    const urls: string[] = [];
    const fractions: number[] = [];
    const reader = streamWeights(['first', 'second'], {
      fetchFunc: async url => {
        urls.push(String(url));
        const values = url === 'first' ? [[0, 1], [2]] : [[3, 4]];
        return new Response(new ReadableStream<Uint8Array>({
          start(controller) {
            for (const value of values) {
              controller.enqueue(new Uint8Array(value));
            }
            controller.close();
          }
        }));
      },
      onProgress: fraction => {fractions.push(fraction);}
    }).getReader();
    const bytes: number[] = [];
    for (;;) {
      const result = await reader.read();
      if (result.done) {
        break;
      }
      bytes.push(...new Uint8Array(result.value));
    }
    expect(bytes).toEqual([0, 1, 2, 3, 4]);
    expect(urls).toEqual(['first', 'second']);
    expect(fractions).toEqual([0, 0.5, 1]);
  });

  it('rejects a response with no readable body', async () => {
    const urls: string[] = [];
    const reader = streamWeights(['empty'], {
      fetchFunc: async url => {
        urls.push(String(url));
        return new Response(null);
      }
    }).getReader();
    // CG305: Jasmine async matcher permits arbitrary rejection reasons when testing the stream reader.
    //@cg-expect-error
    await expectAsync(reader.read()).toBeRejectedWithError(
        'Weight response has no readable body.');
    expect(urls).toEqual(['empty']);
  });
});

describe('sorted buffer search', () => {
  it('passes sparse slots unchanged to the comparator', () => {
    const slots = new Array<number>(1);
    const received: number[] = [];
    const compare = (value: number) => {received.push(value); return 0;};
    expect(search(slots, compare)).toBe(0);
    expect(received.length).toBe(1);
    expect(inspectTestOwnProperty(received, 0).kind).toBe('undefined');
  });
  it('returns minus one for missing values without reading outside the array', () => {
    const values = [1, 3, 5];
    expect(search([], (value: number) => 3 - value)).toBe(-1);
    expect(search(values, value => 0 - value)).toBe(-1);
    expect(search(values, value => 4 - value)).toBe(-1);
    expect(search(values, value => 6 - value)).toBe(-1);
    expect(search(values, value => 1 - value)).toBe(0);
    expect(search(values, value => 5 - value)).toBe(2);
    expect(search([null], value => value === null ? 0 : -1)).toBe(0);
  });
});

describe('CompositeArrayBuffer', () => {
  const uniformBuffers = [
    new Uint8Array([0, 1, 2, 3]).buffer,
    new Uint8Array([4, 5, 6, 7]).buffer,
    new Uint8Array([8, 9, 10, 11]).buffer,
    new Uint8Array([12, 13, 14, 15]).buffer,
    new Uint8Array([16]).buffer,
  ];

  const nonUniformBuffers = [
    new Uint8Array([0, 1, 2]).buffer,
    new Uint8Array([3, 4, 5, 6, 7]).buffer,
    new Uint8Array([8, 9, 10, 11]).buffer,
    new Uint8Array([12, 13, 14, 15, 16]).buffer,
  ];

  const bufferTestCases = [
    ['uniform', uniformBuffers],
    ['non-uniform', nonUniformBuffers]
  ] as const;

  for (const [buffersType, buffers] of bufferTestCases) {
    let composite: CompositeArrayBuffer;
    beforeEach(() => {
      composite = new CompositeArrayBuffer(buffers);
    });

    it(`${buffersType}: slices across multiple buffers`, () => {
      expectArraysEqual(new Uint8Array(composite.slice(1, 13)),
                        [1,2,3,4,5,6,7,8,9,10,11,12]);
    });

    it(`${buffersType}: slices to the end of the array when \'end\' is not ` +
      'specified', () => {
        expectArraysEqual(new Uint8Array(composite.slice(5)),
                          [5,6,7,8,9,10,11,12,13,14,15,16]);
      });

    it(`${buffersType}: makes a copy when slice() is called with no arguments`,
       () => {
         expectArraysEqual(new Uint8Array(composite.slice()),
                           [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]);
       });

    it(`${buffersType}: slices from zero when start is negative`, () => {
      expectArraysEqual(new Uint8Array(composite.slice(-4, 5)),
                        [0,1,2,3,4]);
    });

    it(`${buffersType}: slices to the end when end is greater than length`,
       () => {
         expectArraysEqual(new Uint8Array(composite.slice(7, 1000)),
                           [7,8,9,10,11,12,13,14,15,16]);
       });

    it(`${buffersType}: slices multiple ranges out of order`, () => {
      expectArraysEqual(new Uint8Array(composite.slice(13, 15)), [13, 14]);
      expectArraysEqual(new Uint8Array(composite.slice(0, 2)), [0, 1]);
      expectArraysEqual(new Uint8Array(composite.slice(9, 13)),
                        [9, 10, 11, 12]);
    });
  }

  it('can be created from an empty arraybuffer', () => {
    const array = new Uint8Array([]);
    const singleComposite = new CompositeArrayBuffer(array.buffer);
    expectArraysEqual(new Uint8Array(singleComposite.slice()), []);
  });

  it('can be created from a single array', () => {
    const array = new Uint8Array([1,2,3]);
    const singleComposite = new CompositeArrayBuffer(array.buffer);
    expectArraysEqual(new Uint8Array(singleComposite.slice()), array);
  });

  it('retains empty join and construction for absent buffers', () => {
    expect(CompositeArrayBuffer.join().byteLength).toBe(0);
    expect(CompositeArrayBuffer.join(null).byteLength).toBe(0);
    expect(new CompositeArrayBuffer(null).byteLength).toBe(0);
    const bytes = new Uint8Array([0, 2, 255]);
    expectArraysEqual(new Uint8Array(CompositeArrayBuffer.join(bytes.buffer)), bytes);
  });

  it('can be created from zero arrays', () => {
    const singleComposite = new CompositeArrayBuffer([]);
    expectArraysEqual(new Uint8Array(singleComposite.slice()),
                      new Uint8Array());
  });

  it('can be created from undefined input', () => {
    const singleComposite = new CompositeArrayBuffer();
    expectArraysEqual(new Uint8Array(singleComposite.slice()),
                      new Uint8Array());
  });

  it('treats NaN as zero when passed as the start of slice', () => {
    const array = new Uint8Array([1,2,3]);
    const composite = new CompositeArrayBuffer(array.buffer);
    expectArraysEqual(new Uint8Array(composite.slice(NaN, 2)), [1,2]);
  });

  it('treats NaN as zero when passed as the end of slice', () => {
    const array = new Uint8Array([1,2,3]);
    const composite = new CompositeArrayBuffer(array.buffer);
    expectArraysEqual(new Uint8Array(composite.slice(0, NaN)), []);
  });

  it('reports zero bytes for missing or empty input', () => {
    expect(new CompositeArrayBuffer().byteLength).toBe(0);
    expect(new CompositeArrayBuffer([]).byteLength).toBe(0);
  });

  it('ignores empty shards when calculating byte offsets', () => {
    const composite = new CompositeArrayBuffer([
      new ArrayBuffer(0), new Uint8Array([1, 2]).buffer,
      new ArrayBuffer(0), new Uint8Array([3]).buffer
    ]);
    expect(composite.byteLength).toBe(3);
    expectArraysEqual(new Uint8Array(composite.slice(1, 3)), [2, 3]);
  });

  it('slices across typed array shards with the registered platform', () => {
    const composite = new CompositeArrayBuffer([
      new Uint8Array([1, 2]), new Uint8Array([3, 4, 5])
    ]);
    expectArraysEqual(new Uint8Array(composite.slice(1, 4)), [2, 3, 4]);
  });

  it('retains the backing-buffer extent for an offset typed-array view', () => {
    const backing = new Uint8Array([8, 1, 2, 9]);
    const view = backing.subarray(1, 3);
    const composite = new CompositeArrayBuffer(view);
    expect(view.byteOffset).toBe(1);
    expect(view.byteLength).toBe(2);
    expect(composite.byteLength).toBe(4);
    expectArraysEqual(new Uint8Array(composite.slice(1, 3)), [1, 2]);
    expectArraysEqual(new Uint8Array(composite.slice()), backing);
  });

  it('supports TypedArray input', () => {
    // This support is necessary for some tests in tfjs-converter. Maybe those
    // tests are misconfigured?
    const array = new Uint8Array([1,2,3]);
    const composite = new CompositeArrayBuffer(array);
    expectArraysEqual(new Uint8Array(composite.slice(0, 2)), [1,2]);
  });
});

describe('checked fixed-width weight sizes', () => {
  it('retains each supported storage width', () => {
    expect(requiredWeightByteSize('float32', 'a')).toBe(4);
    expect(requiredWeightByteSize('int32', 'b')).toBe(4);
    expect(requiredWeightByteSize('complex64', 'c')).toBe(8);
    expect(requiredWeightByteSize('bool', 'd')).toBe(1);
    expect(requiredWeightByteSize('uint8', 'e')).toBe(1);
    expect(requiredWeightByteSize('uint16', 'f')).toBe(2);
    expect(requiredWeightByteSize('float16', 'g')).toBe(2);
  });
  it('rejects missing and inherited byte-size entries', () => {
    expect(() => requiredWeightByteSize('invalid', 'weight'))
        .toThrowError(/Unsupported dtype/);
    expect(() => requiredWeightByteSize('toString', 'weight'))
        .toThrowError(/Unsupported dtype/);
  });
});

describe('model artifact loading', () => {
  it('does not request weights for a topology-only model', async () => {
    const topology = {name: 'model'};
    const json: ModelJSON = {modelTopology: topology, weightsManifest: null};
    const result = await getModelArtifactsForJSON(json, async () => {
      throw new Error('Unexpected weight load');
    });
    expect(requiredTestProperty(result, 'modelTopology')).toBe(topology);
    expect('weightSpecs' in result).toBe(false);
    expect('weightData' in result).toBe(false);
  });

  it('requests weights even for an empty manifest', async () => {
    const manifest: ModelJSON['weightsManifest'] = [];
    const json: ModelJSON = {modelTopology: {}, weightsManifest: manifest};
    const specs: WeightsManifestEntry[] = [];
    const data = new ArrayBuffer(0);
    let calls = 0;
    const result = await getModelArtifactsForJSON(json, async entries => {
      expect(entries).toBe(manifest);
      calls++;
      const pair: [WeightsManifestEntry[], WeightData] = [specs, data];
      return pair;
    });
    expect(calls).toBe(1);
    expect(requiredTestProperty(result, 'weightSpecs')).toBe(specs);
    expect(requiredTestProperty(result, 'weightData')).toBe(data);
  });
});

describe('required manifest inputs', () => {
  it('rejects missing manifest inputs in their original order', () => {
    const json: ModelJSON = {modelTopology: {}, weightsManifest: []};
    expect(() => getModelArtifactsForJSONSync(json)).toThrowError(
        'modelJSON has weightsManifest but weightSpecs is null');
    expect(() => getModelArtifactsForJSONSync(json, [])).toThrowError(
        'modelJSON has weightsManifest but weightData is null');
  });
});


describe('mixed shard stride', () => {
  it('retains search-based indexing after a nonuniform middle shard', () => {
    const composite = new CompositeArrayBuffer([
      new Uint8Array([0, 1, 2]).buffer, new Uint8Array([3]).buffer,
      new Uint8Array([4, 5, 6]).buffer, new Uint8Array([7, 8]).buffer
    ]);
    expectArraysEqual(new Uint8Array(composite.slice(4, 8)), [4, 5, 6, 7]);
    expectArraysEqual(new Uint8Array(composite.slice(3, 4)), [3]);
    expectArraysEqual(new Uint8Array(composite.slice(0, 9)), [0,1,2,3,4,5,6,7,8]);
  });
});


describe('weight names are own data entries', () => {
  it('retains special keys across buffered, streamed and sharded decoding', async () => {
    // Capture real decoder output at allocation, without requiring a GPU or CPU kernel.
    const valuesById = new Map<number, number[]>();
    let id = 900;
    spyOn(ENGINE, 'makeTensor').and.callFake((values, shape, dtype) => {
      if (!(values instanceof Float32Array)) {
        throw new Error('Expected float weights');
      }
      const result = new Tensor(shape, dtype, {}, id++);
      valuesById.set(result.id, Array.from(values));
      return result;
    });
    const specs: WeightsManifestEntry[] = [
      {name: '__proto__', dtype: 'float32', shape: [1]},
      {name: 'constructor', dtype: 'float32', shape: [1]},
      {name: 'ordinary', dtype: 'float32', shape: [1]}
    ];
    const data = new Float32Array([1, 2, 3]).buffer;
    const check = (map: NamedTensorMap) => {
      expect(Object.keys(map)).toEqual(['__proto__', 'constructor', 'ordinary']);
      expect(Reflect.getPrototypeOf(map)).toBe(Object.prototype);
      for (const [key, expected] of [['__proto__', 1], ['constructor', 2], ['ordinary', 3]] as const) {
        expect(requiredTestProperty({values: valuesById.get(requiredTestEntry(map, key).id) ?? null}, 'values')).toEqual([expected]);
      }
    };
    check(decodeWeights(data, specs));
    const stream = new ReadableStream<ArrayBuffer>({start(controller) {
      controller.enqueue(data);
      controller.close();
    }});
    check(await decodeWeightsStream(stream, specs));
    const load = weightsLoaderFactory(async () => [data]);
    check(await load([{paths: ['weights'], weights: specs}], './'));
  });
});
