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

import {Platform} from './platforms/platform';
import {isPromise, requiredNamedEntry, requiredProperty} from './util_base';

// Expects flags from URL in the format ?tfjsflags=FLAG1:1,FLAG2:true.
const TENSORFLOWJS_FLAGS_PREFIX = 'tfjsflags';

type FlagValue = number|boolean|string;
type FlagEvaluationFn = (() => FlagValue)|(() => Promise<FlagValue>);
export type Flags = {
  [featureName: string]: FlagValue
};
export type FlagRegistryEntry = {
  evaluationFn: FlagEvaluationFn;
  // CG305: Flag registrations may omit a hook.
  //@cg-expect-error
  setHook?: (value: FlagValue) => void;
};

/**
 * The environment contains evaluated flags as well as the registered platform.
 * This is always used as a global singleton and can be retrieved with
 * `tf.env()`.
 *
 * @doc {heading: 'Environment'}
 */
export class Environment {
  private flags: Flags = {};
  private flagRegistry: {[flagName: string]: FlagRegistryEntry} = {};

  private urlFlags: Flags = {};

  platformName: string;
  platform: Platform;

  // Jasmine spies on this in 'environment_test.ts'
  getQueryParams = getQueryParams;

  // tslint:disable-next-line: no-any
  // CG305: Environment accepts injected browser, Node and test host objects with heterogeneous properties.
  //@cg-expect-error
  constructor(public global: any) {
    this.populateURLFlags();
  }

  setPlatform(platformName: string, platform: Platform) {
    if (this.platform != null &&
        !(env().getBool('IS_TEST') || env().getBool('PROD'))) {
      console.warn(
          `Platform ${this.platformName} has already been set. ` +
          `Overwriting the platform with ${platformName}.`);
    }
    this.platformName = platformName;
    this.platform = platform;
  }

  registerFlag(
      flagName: string, evaluationFn: FlagEvaluationFn,
      // CG305: Registering a flag may omit its update hook.
      //@cg-expect-error
      setHook?: (value: FlagValue) => void) {
    // CG305: Store the optional hook without replacing the caller's value.
    //@cg-expect-error
    this.flagRegistry[flagName] = {evaluationFn, setHook};

    // Override the flag value from the URL. This has to happen here because
    // the environment is initialized before flags get registered.
    const flagValue = this.urlFlags[flagName] ?? null;
    if (flagValue == null) {
      return;
    }
    if (!(env().getBool('IS_TEST') || env().getBool('PROD'))) {
      console.warn(
          `Setting feature override from URL ${flagName}: ${flagValue}.`);
    }
    this.set(flagName, flagValue);
  }

  async getAsync(flagName: string): Promise<FlagValue> {
    if (flagName in this.flags) {
      return requiredNamedEntry(this.flags, flagName);
    }

    const flagValue = await this.evaluateFlag(flagName);
    this.flags[flagName] = flagValue;
    return flagValue;
  }

  get(flagName: string): FlagValue {
    if (flagName in this.flags) {
      return requiredNamedEntry(this.flags, flagName);
    }

    const flagValue = this.evaluateFlag(flagName);
    if (isPromise(flagValue)) {
      throw new Error(
          `Flag ${flagName} cannot be synchronously evaluated. ` +
          `Please use getAsync() instead.`);
    }

    this.flags[flagName] = flagValue;
    return this.flags[flagName];
  }

  getNumber(flagName: string): number {
    return this.get(flagName) as number;
  }

  getBool(flagName: string): boolean {
    return this.get(flagName) as boolean;
  }

  getString(flagName: string): string {
    return this.get(flagName) as string;
  }

  getFlags(): Flags {
    return this.flags;
  }
  // For backwards compatibility.
  get features(): Flags {
    return this.flags;
  }

  set(flagName: string, value: FlagValue): void {
    const entry = requiredProperty(this.flagRegistry, flagName,
        () => new Error(
          `Cannot set flag ${flagName} as it has not been registered.`));
    this.flags[flagName] = value;
    // CG305: A flag registration may not contain a set hook.
    //@cg-expect-error
    if (entry.setHook != null) {
      entry.setHook(value);
    }
  }

  private evaluateFlag(flagName: string): FlagValue|Promise<FlagValue> {
    const entry = requiredProperty(this.flagRegistry, flagName,
        () => new Error(
          `Cannot evaluate flag '${flagName}': no evaluation function found.`));
    return entry.evaluationFn();
  }

  setFlags(flags: Flags) {
    this.flags = Object.assign({}, flags);
  }

  reset() {
    this.flags = {};
    this.urlFlags = {};
    this.populateURLFlags();
  }

  private populateURLFlags(): void {
    // CG305: The injected host is heterogeneous; location availability is checked before access.
    //@cg-expect-error
    if (typeof this.global === 'undefined' ||
        // CG305: The host may omit location, including in non-browser environments.
        //@cg-expect-error
        typeof this.global.location === 'undefined' ||
        // CG305: The host may omit location.search; preserve the early return.
        //@cg-expect-error
        typeof this.global.location.search === 'undefined') {
      return;
    }

    // CG305: Query parsing consumes the selected host's location search value.
    //@cg-expect-error
    const urlParams = this.getQueryParams(this.global.location.search);
    if (TENSORFLOWJS_FLAGS_PREFIX in urlParams) {
      const keyValues = urlParams[TENSORFLOWJS_FLAGS_PREFIX].split(',');
      keyValues.forEach(keyValue => {
        const [key, value] = keyValue.split(':') as [string, string];
        this.urlFlags[key] = parseValue(key, value);
      });
    }
  }
}

export function getQueryParams(queryString: string): {[key: string]: string} {
  const params: {[key: string]: string} = {};
  queryString.replace(/[?&]([^=?&]+)(?:=([^&]*))?/g, (match, name: string, value: string) => {
    decodeParam(params, name, value);
    return match;
  });
  return params;
}

function decodeParam(
    // CG305: A query argument may omit its value under the existing flag parser contract.
    //@cg-expect-error
    params: {[key: string]: string}, name: string, value?: string) {
  params[decodeURIComponent(name)] = decodeURIComponent(value || '');
}

function parseValue(flagName: string, value: string): FlagValue {
  const lowerCaseValue = value.toLowerCase();
  if (lowerCaseValue === 'true' || lowerCaseValue === 'false') {
    return lowerCaseValue === 'true';
  }
  if (`${+ lowerCaseValue}` === lowerCaseValue) {
    return +lowerCaseValue;
  }
  return value;
}

/**
 * Returns the current environment (a global singleton).
 *
 * The environment object contains the evaluated feature values as well as the
 * active platform.
 *
 * @doc {heading: 'Environment'}
 */
export function env() {
  return ENV;
}

export let ENV: Environment = null;
export function setEnvironmentGlobal(environment: Environment) {
  ENV = environment;
}
