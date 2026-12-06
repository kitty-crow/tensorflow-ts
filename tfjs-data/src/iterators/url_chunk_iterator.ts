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

import {util} from '@tensorflow/tfjs-core';
import {FileChunkIterator, FileChunkIteratorOptions} from './file_chunk_iterator';

type ChunkFetchResponse = Pick<Response, 'ok'|'arrayBuffer'|'statusText'>|
    {ok: true, arrayBuffer: () => ArrayBuffer|PromiseLike<ArrayBuffer>}|
    {ok: false, statusText: string};

// CG305: The optional RequestInit argument matches the fetch contract.
//@cg-expect-error
type ChunkFetch = (url: string, init?: RequestInit) =>
    ChunkFetchResponse|PromiseLike<ChunkFetchResponse>;

/**
 * Provide a stream of chunks from a URL.
 *
 * Note this class first downloads the entire file into memory before providing
 * the first element from the stream.  This is because the Fetch API does not
 * yet reliably provide a reader stream for the response body.
 */
export async function urlChunkIterator(
    url: RequestInfo, options: FileChunkIteratorOptions = {},
    // CG305: The injected fetch function may be omitted to select the platform fetch.
    //@cg-expect-error
    fetchFunc?: ChunkFetch): Promise<FileChunkIterator> {
  let urlString: string;
  // CG305: An absent request configuration is passed to fetch unchanged.
  //@cg-expect-error
  let requestInit: RequestInit|undefined;
  if (typeof url === 'string') {
    urlString = url;
  } else {
    urlString = url.url;
    requestInit = getRequestInitFromRequest(url);
  }
  const response = await (fetchFunc || util.fetch)(urlString, requestInit);
  if (response.ok === true) {
    const uint8Array = new Uint8Array(await response.arrayBuffer());
    return new FileChunkIterator(uint8Array, options);
  } else {
    throw new Error(response.statusText);
  }
}

// Generate RequestInit from Request to match tf.util.fetch signature.
const getRequestInitFromRequest = (request: Request) => {
  const init = {
    method: request.method,
    headers: request.headers,
    body: request.body,
    mode: request.mode,
    credentials: request.credentials,
    cache: request.cache,
    redirect: request.redirect,
    referrer: request.referrer,
    integrity: request.integrity,
  };
  return init;
};
