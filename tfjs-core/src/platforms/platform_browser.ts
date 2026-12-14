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

import '../flags';

import {env} from '../environment';
import {BrowserIndexedDB, BrowserIndexedDBManager} from '../io/indexed_db';
import {BrowserLocalStorage, BrowserLocalStorageManager} from '../io/local_storage';
import {ModelStoreManagerRegistry} from '../io/model_management';

import {Platform} from './platform';
import {isTypedArrayBrowser} from './is_typed_array_browser';

export class PlatformBrowser implements Platform {
  // According to the spec, the built-in encoder can do only UTF-8 encoding.
  // https://developer.mozilla.org/en-US/docs/Web/API/TextEncoder/TextEncoder
  private textEncoder: TextEncoder;

  // For setTimeoutCustom
  private static nextMessageId = 0;
  private readonly messageName =
      `setTimeoutCustom:${PlatformBrowser.nextMessageId++}`;
  private nextFunctionId = 0;
  private readonly functionRefs = new Map<number, Function>();
  private hasEventListener = false;

  // CG305: Preserve the optional native Fetch RequestInit argument.
  //@cg-expect-error
  fetch(path: string, init?: RequestInit): Promise<Response> {
    return fetch(path, init);
  }

  now(): number {
    return performance.now();
  }

  encode(text: string, encoding: string): Uint8Array {
    if (encoding !== 'utf-8' && encoding !== 'utf8') {
      throw new Error(
          `Browser's encoder only supports utf-8, but got ${encoding}`);
    }
    if (this.textEncoder == null) {
      this.textEncoder = new TextEncoder();
    }
    return this.textEncoder.encode(text);
  }
  decode(bytes: Uint8Array, encoding: string): string {
    return new TextDecoder(encoding).decode(bytes);
  }

  // If the setTimeout nesting level is greater than 5 and timeout is less
  // than 4ms, timeout will be clamped to 4ms, which hurts the perf.
  // Interleaving window.postMessage and setTimeout will trick the browser and
  // avoid the clamp.
  setTimeoutCustom(functionRef: Function, delay: number): void {
    if (typeof window === 'undefined' ||
        !env().getBool('USE_SETTIMEOUTCUSTOM')) {
      setTimeout(functionRef, delay);
      return;
    }

    const index = this.nextFunctionId++;
    this.functionRefs.set(index, functionRef);
    setTimeout(() => {
      window.postMessage({name: this.messageName, index}, '*');
    }, delay);

    if (!this.hasEventListener) {
      this.hasEventListener = true;
      // CG305: Window messages are untrusted external input; the callback validates origin, shape and fields.
      //@cg-expect-error
      window.addEventListener('message', (event: MessageEvent<unknown>) => {
        // CG305: Message data must remain unknown until the following checks.
        //@cg-expect-error
        const data = event.data;
        if (event.source !== window || data == null || typeof data !== 'object' ||
            // CG305: The untrusted name field is compared with the unique message name.
            //@cg-expect-error
            !('name' in data) || data.name !== this.messageName ||
            // CG305: The untrusted index field is checked for numeric type before map lookup.
            //@cg-expect-error
            !('index' in data) || typeof data.index !== 'number') {
          return;
        }
        const callback = this.functionRefs.get(data.index) ?? null;
        if (callback == null) {
          return;
        }
        event.stopPropagation();
        this.functionRefs.delete(data.index);
        // CG305: The platform scheduler accepts a generic Function and invokes it without a receiver.
        //@cg-expect-error
        callback();
      }, true);
    }
  }

  // CG305: Typed-array detection accepts arbitrary JavaScript values before the brand test.
  //@cg-expect-error
  isTypedArray(a: unknown): a is Uint8Array | Float32Array | Int32Array
    | Uint8ClampedArray {
    return isTypedArrayBrowser(a);
  }
}

if (env().get('IS_BROWSER')) {
  env().setPlatform('browser', new PlatformBrowser());

  // Register LocalStorage IOHandler
  try {
    ModelStoreManagerRegistry.registerManager(
        BrowserLocalStorage.URL_SCHEME, new BrowserLocalStorageManager());
  } catch (err) {
    // Browser storage may be unavailable or restricted; other IO remains usable.
    // CG305: Browser storage registration may throw an arbitrary value; retain it in the warning.
    //@cg-expect-error
    console.warn('Could not register LocalStorage model storage:', err);
  }

  // Register IndexedDB IOHandler
  try {
    ModelStoreManagerRegistry.registerManager(
        BrowserIndexedDB.URL_SCHEME, new BrowserIndexedDBManager());
  } catch (err) {
    // Browser storage may be unavailable or restricted; other IO remains usable.
    // CG305: IndexedDB registration may throw an arbitrary value; retain it in the warning.
    //@cg-expect-error
    console.warn('Could not register IndexedDB model storage:', err);
  }
}
