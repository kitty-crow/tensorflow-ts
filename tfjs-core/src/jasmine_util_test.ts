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

import {requiredTestProperty, TEST_BACKEND_NAME} from './test_util';
import {Environment} from './environment';
import {envSatisfiesConstraints, matchesTestFilters, parseTestEnvFromKarmaFlags, selectKarmaTestEnvs, TestEnv} from './jasmine_util';

const backendName = TEST_BACKEND_NAME;

describe('jasmine_util.envSatisfiesConstraints', () => {

  it('ENV satisfies empty constraints', () => {
    const env = new Environment({});
    env.setFlags({});

    const constraints = {};

    expect(
        envSatisfiesConstraints(env, {name: 'test', backendName}, constraints))
        .toBe(true);
  });

  it('short-circuits the predicate after a flag mismatch', () => {
    const env = new Environment({});
    env.setFlags({'TEST-FLAG': false});
    const predicate = jasmine.createSpy('predicate').and.returnValue(true);
    expect(envSatisfiesConstraints(env, {name: 'test', backendName},
        {flags: {'TEST-FLAG': true}, predicate})).toBe(false);
    expect(predicate).not.toHaveBeenCalled();
  });

  it('ENV satisfies matching flag constraints no predicate', () => {
    const env = new Environment({});
    env.setFlags({'TEST-FLAG': true});

    const constraints = {flags: {'TEST-FLAG': true}};

    expect(
        envSatisfiesConstraints(env, {name: 'test', backendName}, constraints))
        .toBe(true);
  });

  it('ENV satisfies matching flag and predicate is true', () => {
    const env = new Environment({});
    env.setFlags({'TEST-FLAG': true});

    const constraints = {flags: {'TEST-FLAG': true}, predicate: () => true};

    expect(
        envSatisfiesConstraints(env, {name: 'test', backendName}, constraints))
        .toBe(true);
  });

  it('ENV doesnt satisfy flags and predicate is true', () => {
    const env = new Environment({});
    env.setFlags({'TEST-FLAG': true});

    const constraints = {flags: {'TEST-FLAG': false}, predicate: () => true};

    expect(
        envSatisfiesConstraints(env, {name: 'test', backendName}, constraints))
        .toBe(false);
  });

  it('ENV satisfies flags and predicate is false', () => {
    const env = new Environment({});
    env.setFlags({'TEST-FLAG': true});

    const constraints = {flags: {'TEST-FLAG': true}, predicate: () => false};

    expect(
        envSatisfiesConstraints(env, {name: 'test', backendName}, constraints))
        .toBe(false);
  });

  it('ENV doesnt satiisfy flags and predicate is false', () => {
    const env = new Environment({});
    env.setFlags({'TEST-FLAG': true});

    const constraints = {flags: {'TEST-FLAG': false}, predicate: () => false};

    expect(
        envSatisfiesConstraints(env, {name: 'test', backendName}, constraints))
        .toBe(false);
  });
});

describe('jasmine_util.parseKarmaFlags', () => {
  const registeredTestEnvs: TestEnv[] = [
    {name: 'test-env', backendName, isDataSync: true, flags: {}}
  ];

  it('preserves last matching environment and last flag value', () => {
    const first: TestEnv = {name: 'duplicate', backendName, flags: {}};
    const second: TestEnv = {name: 'duplicate', backendName, flags: {ORIGINAL: true}};
    const selected = parseTestEnvFromKarmaFlags(
        ['--testEnv', 'missing', '--flags', '{"FIRST":true}',
         '--testEnv', 'duplicate', '--flags', '{"LAST":true}'], [first, second]);
    expect(selected).toBe(second);
    expect(requiredTestProperty(selected, 'flags')).toEqual({LAST: true});
    expect(requiredTestProperty(first, 'flags')).toEqual({});
  });

  it('preserves the absent-name and null-flags behavior', () => {
    const original: TestEnv = {name: 'local', backendName, flags: {KEEP: true}};
    expect(parseTestEnvFromKarmaFlags(['--testEnv'], [original])).toBeNull();
    expect(parseTestEnvFromKarmaFlags(['--flags', 'null'], [original])).toBeNull();
    expect(parseTestEnvFromKarmaFlags(
        ['--flags', 'null', '--testEnv', 'local'], [original])).toBe(original);
    expect(requiredTestProperty(original, 'flags')).toEqual({KEEP: true});
    expect(() => parseTestEnvFromKarmaFlags(
        ['--flags', '{}', '--testEnv'], [original])).toThrowError(/--testEnv flag is required/);
  });

  it('parse empty args', () => {
    const res = parseTestEnvFromKarmaFlags([], registeredTestEnvs);
    expect(res).toBeNull();
  });

  it('--testEnv test-env --flags {"IS_NODE": true}', () => {
    const res = parseTestEnvFromKarmaFlags(
        ['--testEnv', 'test-env', '--flags', '{"IS_NODE": true}'],
        registeredTestEnvs);
    expect(res.name).toBe('test-env');
    expect(res.backendName).toBe(backendName);
    expect(requiredTestProperty(res, 'flags')).toEqual({IS_NODE: true});
  });

  it('"--testEnv unknown" throws error', () => {
    expect(
        () => parseTestEnvFromKarmaFlags(
            ['--testEnv', 'unknown'], registeredTestEnvs))
        .toThrowError();
  });

  it('"--flags {}" throws error since --testEnv is missing', () => {
    expect(
        () => parseTestEnvFromKarmaFlags(['--flags', '{}'], registeredTestEnvs))
        .toThrowError();
  });

  it('"--testEnv cpu --flags" throws error since features value is missing',
     () => {
       expect(
           () => parseTestEnvFromKarmaFlags(
               ['--testEnv', 'test-env', '--flags'], registeredTestEnvs))
           .toThrowError();
     });

  it('"--backend cpu --flags notJson" throws error', () => {
    expect(
        () => parseTestEnvFromKarmaFlags(
            ['--testEnv', 'test-env', '--flags', 'notJson'],
            registeredTestEnvs))
        .toThrowError();
  });
});


describe('jasmine_util.matchesTestFilters', () => {
  it('matches inclusion and prefixes while rejecting unmatched names', () => {
    const filters = [{include: 'math'}, {startsWith: 'io '}];
    expect(matchesTestFilters('tensor math add', filters)).toBeTrue();
    expect(matchesTestFilters('io load', filters)).toBeTrue();
    expect(matchesTestFilters('tensor io load', filters)).toBeFalse();
    expect(matchesTestFilters('anything', [])).toBeFalse();
  });

  it('retains first-match exclusion priority and empty exclusions', () => {
    const filters = [
      {include: 'math', excludes: ['slow']}, {startsWith: 'math'}
    ];
    expect(matchesTestFilters('math slow', filters)).toBeFalse();
    expect(matchesTestFilters('math fast', filters)).toBeTrue();
    expect(matchesTestFilters('math slow', [{include: 'math', excludes: []}]))
        .toBeTrue();
  });
});

describe('selectKarmaTestEnvs', () => {
  const cpu: TestEnv = {name: 'cpu', backendName: 'cpu'};
  const webgl: TestEnv = {name: 'webgl', backendName: 'webgl'};
  const registered = [cpu, webgl];

  it('leaves backend registrations unchanged without an explicit override', () => {
    expect(selectKarmaTestEnvs([], registered, null)).toBeNull();
    expect(registered).toEqual([cpu, webgl]);
  });

  it('uses the layers fallback only when no override was supplied', () => {
    const fallback = [cpu];
    expect(selectKarmaTestEnvs([], registered, fallback)).toBe(fallback);
    expect(selectKarmaTestEnvs(['--testEnv', 'webgl'], registered, fallback))
        .toEqual([webgl]);
    expect(registered).toEqual([cpu, webgl]);
  });

  it('rejects an invalid explicit environment rather than using the fallback', () => {
    expect(() => selectKarmaTestEnvs(
        ['--testEnv', 'missing'], registered, [cpu])).toThrowError();
  });
});
