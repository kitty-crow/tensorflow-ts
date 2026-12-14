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

// We use the pattern below (as opposed to require('jasmine') to create the
// jasmine module in order to avoid loading node specific modules which may
// be ignored in browser environments but cannot be ignored in react-native
// due to the pre-bundling of dependencies that it must do.
// tslint:disable-next-line:no-require-imports
// CG305: Jasmine's browser-compatible CommonJS entry has no typed module declaration.
//@cg-expect-error
const jasmineRequire = require('jasmine-core/lib/jasmine-core/jasmine.js');
// CG305: The untyped Jasmine-core factory must receive its original module object.
//@cg-expect-error
const jasmineCore = jasmineRequire.core(jasmineRequire);
import {KernelBackend} from './backends/backend';
import {ENGINE} from './engine';
import {env, Environment, Flags} from './environment';
import {purgeLocalStorageArtifacts} from './io/local_storage';
import {isPromise} from './util_base';

Error.stackTraceLimit = Infinity;
jasmineCore.DEFAULT_TIMEOUT_INTERVAL = 20000;

export type Constraints = {
  // CG305: Test environment constraints can omit flags.
  //@cg-expect-error
  flags?: Flags,
  // CG305: Test environment constraints can omit a predicate.
  //@cg-expect-error
  predicate?: (testEnv: TestEnv) => boolean,
};

export const NODE_ENVS: Constraints = {
  predicate: () => env().platformName === 'node'
};
export const CHROME_ENVS: Constraints = {
  flags: {'IS_CHROME': true}
};
export const BROWSER_ENVS: Constraints = {
  predicate: () => env().platformName === 'browser'
};

export const SYNC_BACKEND_ENVS: Constraints = {
  // CG305: An environment need not advertise synchronous data reads.
  //@cg-expect-error
  predicate: (testEnv: TestEnv) => testEnv.isDataSync === true
};

export const HAS_WORKER = {
  predicate: () => typeof (Worker) !== 'undefined' &&
      typeof (Blob) !== 'undefined' && typeof (URL) !== 'undefined'
};

export const HAS_NODE_WORKER = {
  predicate: () => {
    let hasWorker = true;
    try {
      require.resolve('worker_threads');
    } catch {
      hasWorker = false;
    }
    return typeof (process) !== 'undefined' && hasWorker;
  }
};

export const ALL_ENVS: Constraints = {};

// Tests whether the current environment satisfies the set of constraints.
export function envSatisfiesConstraints(
    env: Environment, testEnv: TestEnv, constraints: Constraints): boolean {
  if (constraints == null) {
    return true;
  }

  // CG305: Flag matching is conditional on a supplied flag constraint.
  //@cg-expect-error
  if (constraints.flags != null && !matchesFlags(env, constraints.flags)) {
    return false;
  }
  // CG305: Predicate evaluation is conditional on a supplied predicate.
  //@cg-expect-error
  if (constraints.predicate != null && !constraints.predicate(testEnv)) {
    return false;
  }
  return true;
}

/** Match enumerable flags, including inherited flags, in iteration order. */
function matchesFlags(env: Environment, flags: Flags): boolean {
  for (const flagName in flags) {
    // CG305: A flag constraint lookup preserves the actual value, including absent entries.
    //@cg-expect-error
    const flagValue = flags[flagName];
    if (env.get(flagName) !== flagValue) {
      return false;
    }
  }
  return true;
}

export interface TestFilter {
  // CG305: Spec filtering may omit a substring include rule.
  //@cg-expect-error
  include?: string;
  // CG305: Spec filtering may omit a prefix rule.
  //@cg-expect-error
  startsWith?: string;
  // CG305: Spec filtering may omit exclusion strings.
  //@cg-expect-error
  excludes?: string[];
}

/**
 * Add test filtering logic to Jasmine's specFilter hook.
 *
 * @param testFilters Used for include a test suite, with the ability
 *     to selectively exclude some of the tests.
 *     Either `include` or `startsWith` must exist for a `TestFilter`.
 *     Tests that have the substrings specified by the include or startsWith
 *     will be included in the test run, unless one of the substrings specified
 *     by `excludes` appears in the name.
 * @param customInclude Function to programmatically include a test.
 *     If this function returns true, a test will immediately run. Otherwise,
 *     `testFilters` is used for fine-grained filtering.
 *
 * If a test is not handled by `testFilters` or `customInclude`, the test will
 * be excluded in the test run.
 */
export function setupTestFilters(
    testFilters: TestFilter[], customInclude: (name: string) => boolean) {
  const env = jasmine.getEnv();

  // Account for --grep flag passed to karma by saving the existing specFilter.
  const config = env.configuration();
  // CG305: Jasmine config may omit its existing spec filter.
  //@cg-expect-error
  const grepFilter = config.specFilter;

  /**
   * Filter method that returns boolean, if a given test should run or be
   * ignored based on its name. The exclude list has priority over the
   * include list. Thus, if a test matches both the exclude and the include
   * list, it will be excluded.
   */
  // CG305: The composed filter preserves the optional Jasmine filter contract.
  //@cg-expect-error
  const specFilter: typeof grepFilter = spec => {
    // Filter out tests if the --grep flag is passed.
    if (!grepFilter(spec)) {
      return false;
    }

    const name = spec.getFullName();

    if (customInclude(name)) {
      return true;
    }

    return matchesTestFilters(name, testFilters);
  };

  env.configure({...config, specFilter});
}

/** Evaluate filters in order, retaining the first matching filter's exclusion policy. */
export function matchesTestFilters(name: string, testFilters: TestFilter[]): boolean {
  for (const filter of testFilters) {
    // CG305: Any of the include, prefix or exclude rules may be absent.
    //@cg-expect-error
    const {include, startsWith, excludes} = filter;
    if (!((include != null && name.indexOf(include) > -1) ||
          (startsWith != null && name.startsWith(startsWith)))) {
      continue;
    }
    if (excludes == null) {
      return true;
    }
    for (const excluded of excludes) {
      if (name.indexOf(excluded) > -1) {
        return false;
      }
    }
    return true;
  }
  return false;
}

function readKarmaOverrides(args: string[]): {flags: Flags, testEnvName: string} {
  let flags: Flags;
  let testEnvName: string;

  args.forEach((arg, i) => {
    switch (arg) {
      case '--flags': {
        // CG305: JSON.parse accepts the raw command-line string and throws for missing or malformed input; preserve that validation.
        //@cg-expect-error
        flags = JSON.parse(args[i + 1]);
        break;
      }
      case '--testEnv': {
        // CG305: A missing --testEnv argument retains the existing absent-name behaviour.
        //@cg-expect-error
        testEnvName = args[i + 1];
        break;
      }
    }
  });

  return {flags, testEnvName};
}

export function parseTestEnvFromKarmaFlags(
    args: string[], registeredTestEnvs: TestEnv[]): TestEnv {
  const {flags, testEnvName} = readKarmaOverrides(args);

  const testEnvNames = registeredTestEnvs.map(env => env.name).join(', ');
  if (flags != null && testEnvName == null) {
    throw new Error(
        '--testEnv flag is required when --flags is present. ' +
        `Available values are [${testEnvNames}].`);
  }
  if (testEnvName == null) {
    return null;
  }

  let testEnv: TestEnv;
  registeredTestEnvs.forEach(env => {
    if (env.name === testEnvName) {
      testEnv = env;
    }
  });
  if (testEnv == null) {
    throw new Error(
        `Test environment with name ${testEnvName} not ` +
        `found. Available test environment names are ` +
        `${testEnvNames}`);
  }
  if (flags != null) {
    testEnv.flags = flags;
  }

  return testEnv;
}

/** Select an explicit Karma override, otherwise retain the caller's fallback.
 * A null fallback leaves the registered environments untouched.
 */
export function selectKarmaTestEnvs(
    args: string[], registered: TestEnv[], fallback: TestEnv[]|null):
    TestEnv[]|null {
  const override = parseTestEnvFromKarmaFlags(args, registered);
  return override == null ? fallback : [override];
}

export function describeWithFlags(
    name: string, constraints: Constraints, tests: (env: TestEnv) => void) {
  if (TEST_ENVS.length === 0) {
    throw new Error(
        `Found no test environments. This is likely due to test environment ` +
        `registries never being imported or test environment registries ` +
        `being registered too late.`);
  }

  TEST_ENVS.forEach(testEnv => {
    // CG305: An environment may omit flags.
    //@cg-expect-error
    env().setFlags(testEnv.flags);
    env().set('IS_TEST', true);
    if (envSatisfiesConstraints(env(), testEnv, constraints)) {
      const testName =
          // CG305: The environment name suffix uses an empty object when flags are absent.
          //@cg-expect-error
          name + ' ' + testEnv.name + ' ' + JSON.stringify(testEnv.flags || {});
      executeTests(testName, tests, testEnv);
    }
  });
}

export interface TestEnv {
  name: string;
  backendName: string;
  // CG305: An environment may omit flag overrides.
  //@cg-expect-error
  flags?: Flags;
  // CG305: An environment may omit synchronous-data capability metadata.
  //@cg-expect-error
  isDataSync?: boolean;
}

export const TEST_ENVS: TestEnv[] = [];

// Whether a call to setTestEnvs has been called so we turn off
// registration. This allows command line overriding or programmatic
// overriding of the default registrations.
let testEnvSet = false;
export function setTestEnvs(testEnvs: TestEnv[]) {
  testEnvSet = true;
  TEST_ENVS.length = 0;
  TEST_ENVS.push(...testEnvs);
}

export function registerTestEnv(testEnv: TestEnv) {
  // When using an explicit call to setTestEnvs, turn off registration of
  // test environments because the explicit call will set the test
  // environments.
  if (testEnvSet) {
    return;
  }
  TEST_ENVS.push(testEnv);
}

function executeTests(
    testName: string, tests: (env: TestEnv) => void, testEnv: TestEnv) {
  describe(testName, () => {
    beforeAll(async () => {
      ENGINE.reset();
      // CG305: Only environments supplying flags require flag overrides.
      //@cg-expect-error
      if (testEnv.flags != null) {
        env().setFlags(testEnv.flags);
      }
      env().set('IS_TEST', true);
      // Await setting the new backend since it can have async init.
      await ENGINE.setBackend(testEnv.backendName);
    });

    beforeEach(() => {
      ENGINE.startScope();
    });

    afterEach(() => {
      ENGINE.endScope();
      ENGINE.disposeVariables();
    });

    afterAll(() => {
      ENGINE.reset();
    });

    tests(testEnv);
  });
}

/** Backend contract used by registry and storage test doubles with an ID. */
export interface TestBackendWithId extends KernelBackend {
  id: number;
}

export class TestKernelBackend extends KernelBackend {
  override dispose(): void {}
}

let lock = Promise.resolve();

/**
 * Wraps a Jasmine spec's test function so it is run exclusively to others that
 * use runWithLock.
 *
 * @param spec The function that runs the spec. Must return a promise or call
 *     `done()`.
 *
 */
// CG305: Jasmine invokes either promise-based specs or callback specs with optional done.
//@cg-expect-error
export function runWithLock(spec: (done?: DoneFn) => Promise<void>| void) {
  return () => {
    lock = lock.then(async () => {
      let done: DoneFn;
      const donePromise = new Promise<void>((resolve, reject) => {
        done = (() => {
                 resolve();
               }) as DoneFn;
        // CG305: Jasmine done.fail supports an omitted diagnostic.
        //@cg-expect-error
        done.fail = (message?) => {
          reject(message);
        };
      });

      purgeLocalStorageArtifacts();
      const result = spec(done);

      if (isPromise(result)) {
        await result;
      } else {
        await donePromise;
      }
    });
    return lock;
  };
}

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
  const prototype = runnerField(value, 'prototype');
  return prototype != null && typeof prototype === 'object' &&
      typeof runnerField(prototype, 'loadConfig') === 'function' &&
      typeof runnerField(prototype, 'execute') === 'function' &&
      typeof runnerField(prototype, 'seed') === 'function';
}

/** Read native constructor properties, including inherited runner methods. */
function runnerField(source: object, key: string): {}|null {
  // CG305: The dynamically loaded constructor's properties are checked by the caller.
  //@cg-expect-error
  const value: {}|null = Reflect.get(source, key) ?? null;
  return value;
}

/** Validate a Node-only module passed in by the entrypoint; never load it here. */
export function createNodeTestRunner(candidate: {}): NodeTestRunner {
  if (!isRunnerConstructor(candidate)) {
    throw new TypeError('Invalid Jasmine Node runner export.');
  }
  return new candidate();
}

/** The entrypoint supplies its Node loader, so browser bundles never import Jasmine's Node runner. */
export function loadNodeTestRunner(load: (moduleName: string) => object): NodeTestRunner {
  return createNodeTestRunner(load('jasmine'));
}

/** Preserve arbitrary rejection reasons and fail the process just as before. */
export function failOnUnhandledRejection(): void {
  // CG305: The rejection event may carry any reason; the handler deliberately rethrows it unchanged.
  //@cg-expect-error
  process.on('unhandledRejection', reason => {
    throw reason;
  });
}
