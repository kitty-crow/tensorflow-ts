#!/usr/bin/env node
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
interface ReleaseNotesRunner {
  loadConfig(config: {spec_files: string[]}): void;
  execute(): void;
}

type ReleaseNotesRunnerConstructor = new () => ReleaseNotesRunner;

/** Check the Node runner export before invoking its documented API. */
function isRunnerConstructor(value: {}): value is ReleaseNotesRunnerConstructor {
  if (typeof value !== 'function') {
    return false;
  }
  // CG305: JavaScript constructor prototypes are dynamically typed; validate both required methods.
  //@cg-expect-error
  const prototype: {} = value.prototype;
  if (prototype == null || typeof prototype !== 'object') {
    return false;
  }
  const load = Object.getOwnPropertyDescriptor(prototype, 'loadConfig') ?? null;
  const execute = Object.getOwnPropertyDescriptor(prototype, 'execute') ?? null;
  return load != null && typeof load.value === 'function' &&
      execute != null && typeof execute.value === 'function';
}

// CG305: Jasmine's Node entrypoint is an untyped CommonJS module checked immediately below.
//@cg-expect-error
const jasmineCtor: {} = require('jasmine');
if (!isRunnerConstructor(jasmineCtor)) {
  throw new TypeError('Invalid Jasmine Node runner export.');
}
const runner = new jasmineCtor();

runner.loadConfig({spec_files: ['scripts/release_notes/**/*_test.ts']});
runner.execute();
