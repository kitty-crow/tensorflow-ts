/**
 * @license
 * Copyright 2017 Google LLC. All Rights Reserved.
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

/** The subset of Jasmine's Node runner API used by the repository's entrypoints. */
interface RunnerConfig {
  spec_files: string[];
}

interface OrderedRunnerConfig extends RunnerConfig {
  random: boolean;
}

interface CommonJSRunnerConfig extends OrderedRunnerConfig {
  jsLoader: 'require';
}

interface NodeTestRunner {
  loadConfig(config: RunnerConfig|OrderedRunnerConfig|CommonJSRunnerConfig): void;
  seed(value: string): void;
  execute(): void;
}

type RunnerConstructor = new () => NodeTestRunner;

/** Validate the actual CommonJS export and the runner methods before use. */
export function isRunnerConstructor(value: {}): value is RunnerConstructor {
  if (typeof value !== 'function') {
    return false;
  }
  const prototype: {} = value.prototype;
  return prototype != null && typeof prototype === 'object' &&
      'loadConfig' in prototype && typeof prototype.loadConfig === 'function' &&
      'execute' in prototype && typeof prototype.execute === 'function' &&
      'seed' in prototype && typeof prototype.seed === 'function';
}

/** Load Jasmine only from Node test entrypoints, not browser test bundles. */
export function createNodeTestRunner(): NodeTestRunner {
  const candidate: {} = require('jasmine');
  if (!isRunnerConstructor(candidate)) {
    throw new TypeError('Invalid Jasmine Node runner export.');
  }
  return new candidate();
}

/** Preserve arbitrary rejection reasons and fail the process just as before. */
export function failOnUnhandledRejection(): void {
  process.on('unhandledRejection', reason => {
    throw reason;
  });
}
