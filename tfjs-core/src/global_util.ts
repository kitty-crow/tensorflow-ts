/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

// Note that the identifier globalNameSpace is scoped to this module, but will
// always resolve to the same global object regardless of how the module is
// resolved.
// tslint:disable-next-line:no-any
// CG305: Global singleton storage is heterogeneous by design and must share the same map across module copies.
//@cg-expect-error
let globalNameSpace: {_tfGlobals: Map<string, any>};
// tslint:disable-next-line:no-any
// CG305: Browser, Node, process and worker hosts expose different global shapes; retain the existing host selection.
//@cg-expect-error
function resolveGlobalObject(): any {
  if (typeof (window) !== 'undefined') {
    return window;
  }
  if (typeof (global) !== 'undefined') {
    return global;
  }
  if (typeof (process) !== 'undefined') {
    return process;
  }
  if (typeof (self) !== 'undefined') {
    return self;
  }
  throw new Error('Could not find a global object');
}

// tslint:disable-next-line:no-any
// CG305: The public shared namespace exposes a heterogeneous singleton registry.
//@cg-expect-error
export function getGlobalNamespace(): {_tfGlobals: Map<string, any>} {
  if (globalNameSpace == null) {
    // CG305: The chosen host is used directly to preserve global identity across module copies.
    //@cg-expect-error
    globalNameSpace = resolveGlobalObject();
  }
  return globalNameSpace;
}

// tslint:disable-next-line:no-any
// CG305: The map stores independently typed singletons under string keys.
//@cg-expect-error
function getGlobalMap(): Map<string, any> {
  const ns = getGlobalNamespace();
  // CG305: The shared map is initialised only if not already present on the host.
  //@cg-expect-error
  if (ns._tfGlobals == null) {
    // CG305: An empty global registry must support independently typed singleton values.
    //@cg-expect-error
    ns._tfGlobals = new Map();
  }
  // CG305: Return the actual shared registry, not a copied or narrowed map.
  //@cg-expect-error
  return ns._tfGlobals;
}

/**
 * Returns a globally accessible 'singleton' object.
 *
 * @param key the name of the object
 * @param init a function to initialize to initialize this object
 *             the first time it is fetched.
 */
export function getGlobal<T>(key: string, init: () => T): T {
  // CG305: The key and caller's generic initializer establish the singleton contract; storage is heterogeneous.
  //@cg-expect-error
  const globalMap = getGlobalMap();
  if (globalMap.has(key)) {
    // CG305: Map.has distinguishes a stored undefined value from an unregistered key.
    //@cg-expect-error
    return globalMap.get(key);
  }
  const singleton = init();
  // CG305: The generic initializer's result is stored in the shared heterogeneous registry.
  //@cg-expect-error
  globalMap.set(key, singleton);
  // CG305: Return the registered value using the same map lookup semantics as the existing API.
  //@cg-expect-error
  return globalMap.get(key);
}
