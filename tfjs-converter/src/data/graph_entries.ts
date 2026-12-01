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
/** Graph names and signature aliases are data, not object prototype members. */
export function ownGraphValue<T>(entries: {[key: string]: T}, name: string): T|undefined {
  if (!Object.prototype.hasOwnProperty.call(entries, name)) {
    return undefined;
  }
  return entries[name];
}

export function ownGraphEntry<T>(entries: {[key: string]: T}, name: string): T|null {
  return ownGraphValue(entries, name) ?? null;
}

/** Store graph entries without invoking the inherited __proto__ setter. */
export function setGraphEntry<T>(entries: {[key: string]: T}, name: string, value: T): void {
  if (Object.prototype.hasOwnProperty.call(entries, name)) {
    entries[name] = value;
    return;
  }
  Object.defineProperty(entries, name, {
    value, enumerable: true, configurable: true, writable: true
  });
}

/** Shallow-copy own graph entries without invoking inherited setters. */
export function copyGraphEntries<T>(entries: {[key: string]: T}): {[key: string]: T} {
  return Object.fromEntries(Object.entries(entries));
}
