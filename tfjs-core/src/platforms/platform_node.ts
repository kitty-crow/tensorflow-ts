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
import {env} from '../environment';
import {Platform} from './platform';

// We are wrapping this within an object so it can be stubbed by Jasmine.
export const getNodeFetch = {
  // tslint:disable-next-line:no-require-imports
  // CG305: Node's lazy CommonJS fetch import is untyped; the wrapper declares the actual FetchFn contract.
  //@cg-expect-error
  importFetch: (): FetchFn => require('node-fetch')
};

// CG305: Fetch callers may omit RequestInit.
//@cg-expect-error
type FetchFn = (url: string, init?: RequestInit) => Promise<Response>;
let systemFetch: FetchFn;
// These getters and setters are for testing so we don't export a mutable
// variable.
export function resetSystemFetch() {
  systemFetch = null;
}
export function setSystemFetch(fetchFn: FetchFn) {
  systemFetch = fetchFn;
}
export function getSystemFetch(): FetchFn {
  return systemFetch;
}

export class PlatformNode implements Platform {
  private textEncoder: InstanceType<typeof import('util').TextEncoder>;
  util: typeof import('util');

  constructor() {
    // tslint:disable-next-line:no-require-imports
    // CG305: The runtime util module is loaded via CommonJS and assigned to its declared module type.
    //@cg-expect-error
    this.util = require('util');
    // According to the spec, the built-in encoder can do only UTF-8 encoding.
    // https://developer.mozilla.org/en-US/docs/Web/API/TextEncoder/TextEncoder
    this.textEncoder = new this.util.TextEncoder();
  }

  // CG305: The platform fetch contract accepts omitted RequestInit.
  //@cg-expect-error
  fetch(path: string, requestInits?: RequestInit): Promise<Response> {
    // CG305: The environment deliberately accepts injected host globals; availability of host fetch is checked before dispatch.
    //@cg-expect-error
    if (env().global.fetch != null) {
      // CG305: Preserve the receiver and arguments of the runtime host fetch.
      //@cg-expect-error
      return env().global.fetch(path, requestInits);
    }

    if (systemFetch == null) {
      systemFetch = getNodeFetch.importFetch();
    }
    return systemFetch(path, requestInits);
  }

  now(): number {
    const time = process.hrtime();
    return time[0] * 1000 + time[1] / 1000000;
  }

  encode(text: string, encoding: string): Uint8Array {
    if (encoding !== 'utf-8' && encoding !== 'utf8') {
      throw new Error(
          `Node built-in encoder only supports utf-8, but got ${encoding}`);
    }
    return this.textEncoder.encode(text);
  }
  decode(bytes: Uint8Array, encoding: string): string {
    if (bytes.length === 0) {
      return '';
    }
    return new this.util.TextDecoder(encoding).decode(bytes);
  }
  // CG305: The type predicate must accept arbitrary input before testing typed-array brands.
  //@cg-expect-error
  isTypedArray(a: unknown): a is Float32Array | Int32Array | Uint8Array
    | Uint8ClampedArray {
    return this.util.types.isFloat32Array(a)
      || this.util.types.isInt32Array(a)
      || this.util.types.isUint8Array(a)
      || this.util.types.isUint8ClampedArray(a);
  }
}

if (env().get('IS_NODE') && !env().get('IS_BROWSER')) {
  env().setPlatform('node', new PlatformNode());
}
