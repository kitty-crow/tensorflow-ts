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
 *
 * =============================================================================
 */

import {test_util as fixtureTestUtil} from '@tensorflow/tfjs-core';
import {urlChunkIterator} from './url_chunk_iterator';

const TEST_STRING = 'abcdefghijklmnopqrstuvwxyz';

describe('URLChunkIterator', () => {
  const fetchFunc = (path: string): {ok: true, arrayBuffer: () => Promise<ArrayBuffer>} => {
    const buf = new ArrayBuffer(TEST_STRING.length);
    const bufView = new Uint8Array(buf);
    const strLen = TEST_STRING.length;
    for (let i = 0; i < strLen; i++) {
      bufView[i] = TEST_STRING.charCodeAt(i);
    }

    return {
      ok: true,
      arrayBuffer: async () => {
        return buf;
      }
    };
  };

  it('Reads the entire file and then closes the stream', async () => {
    const readIterator = await urlChunkIterator('', {chunkSize: 10}, fetchFunc);
    const result = await readIterator.toArrayForTest();
    expect(result.length).toEqual(3);
    const totalBytes = result.map(x => x.length).reduce((a, b) => a + b);
    expect(totalBytes).toEqual(26);
  });

  it('forwards the request and preserves fetch failure text', async () => {
    const request = new Request('https://example.test/chunks', {method: 'POST'});
    let fetchCalls = 0;
    const failingFetch = (path: string, init?: RequestInit): {ok: false, statusText: string} => {
      fetchCalls++;
      expect(path).toBe(request.url);
      if (init == null) {
        throw new Error('Expected request options.');
      }
      expect(fixtureTestUtil.requiredTestProperty(init, 'method')).toBe('POST');
      return {ok: false, statusText: 'Unavailable'};
    };
    expect(await fixtureTestUtil.rejectedErrorMessage(urlChunkIterator(request, {}, failingFetch)))
        .toBe('Unavailable');
    expect(fetchCalls).toBe(1);
  });

  it('retains default chunk sizing and explicit starting offsets', async () => {
    const defaultIterator = await urlChunkIterator('', {}, fetchFunc);
    const defaultChunks = await defaultIterator.toArrayForTest();
    expect(defaultChunks.length).toBe(1);
    expect(fixtureTestUtil.requiredTestElement(defaultChunks, 0).length).toBe(26);
    const offsetIterator = await urlChunkIterator('', {offset: 2, chunkSize: 0}, fetchFunc);
    const chunks = await offsetIterator.toArrayForTest();
    expect(chunks.length).toBe(1);
    const chunk = fixtureTestUtil.requiredTestElement(chunks, 0);
    expect(chunk.length).toBe(24);
    expect(fixtureTestUtil.requiredTestElement(chunk, 0)).toBe('c'.charCodeAt(0));
  });

  it('Reads chunks in order', async () => {
    const readIterator = await urlChunkIterator('', {chunkSize: 10}, fetchFunc);

    const result = await readIterator.toArrayForTest();
    expect(fixtureTestUtil.requiredTestElement(fixtureTestUtil.requiredTestElement(result, 0), 0)).toEqual('a'.charCodeAt(0));
    expect(fixtureTestUtil.requiredTestElement(fixtureTestUtil.requiredTestElement(result, 1), 0)).toEqual('k'.charCodeAt(0));
    expect(fixtureTestUtil.requiredTestElement(fixtureTestUtil.requiredTestElement(result, 2), 0)).toEqual('u'.charCodeAt(0));
  });

  it('Reads chunks of expected sizes', async () => {
    const readIterator = await urlChunkIterator('', {chunkSize: 10}, fetchFunc);

    const result = await readIterator.toArrayForTest();
    expect(fixtureTestUtil.requiredTestElement(result, 0).length).toEqual(10);
    expect(fixtureTestUtil.requiredTestElement(result, 1).length).toEqual(10);
    expect(fixtureTestUtil.requiredTestElement(result, 2).length).toEqual(6);
  });
});
