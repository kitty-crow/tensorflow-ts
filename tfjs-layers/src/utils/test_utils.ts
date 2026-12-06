/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/**
 * Testing utilities.
 */

import {memory, serialization, Tensor, test_util, util} from '@tensorflow/tfjs-core';
// tslint:disable-next-line: no-imports-from-dist
import {ALL_ENVS, describeWithFlags} from '@tensorflow/tfjs-core/dist/jasmine_util';

import type {History} from '../base_callbacks';
import {Callback} from '../callbacks';
import {Layer, LayerArgs, SymbolicTensor} from '../engine/topology';
import {ValueError} from '../errors';
import type {Logs} from '../logs';
import {PyJsonDict, PyJsonValue} from '../keras_format/types';

/** Deliberately invalid mode for image interpolation rejection tests. */
export const INVALID_INTERPOLATION = 'unimplemented';

export const requiredTestElement = test_util.requiredTestElement;
export const requiredTestValue = test_util.requiredTestValue;
export const requiredTestProperty = test_util.requiredTestProperty;
export const requiredTestEntry = test_util.requiredTestEntry;

/** JSON.parse without a reviver produces a JSON value. Require a dictionary
 * at the fixture boundary rather than letting the parser's any escape. */
export function parseTestJsonDict(json: string): PyJsonDict {
  // CG305: JSON.parse is an untyped fixture boundary; requireTestJsonDict checks the parsed shape.
  //@cg-expect-error
  const parsed: PyJsonValue = JSON.parse(json);
  return requireTestJsonDict(parsed, 'JSON fixture');
}

/** Extract the required topology from an enveloped model fixture. */
export function parseTestModelTopology(json: string): PyJsonDict {
  const envelope = parseTestJsonDict(json);
  // CG305: A JSON fixture may lack modelTopology; the validation helper reports that error.
  //@cg-expect-error
  return requireTestJsonDict(envelope['modelTopology'], 'modelTopology');
}

/** A fixture field expected to contain a JSON dictionary, not an array. */
export function requireTestJsonDict(
    // CG305: The JSON field validator must accept a missing field to report its existing diagnostic.
    //@cg-expect-error
    value: PyJsonValue|undefined, name: string): PyJsonDict {
  if (value == null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(`Expected a JSON dictionary for ${name}.`);
  }
  return value;
}

/** Read a required nested serialized configuration without asserting its type. */
export function requiredTestConfigDict(
    config: serialization.ConfigDict, key: string): serialization.ConfigDict {
  const value = requiredTestEntry(config, key);
  if (value == null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(`Expected a configuration dictionary for ${key}.`);
  }
  return value;
}

/** Validate the shape of the converted fixture before passing it to a layer. */
export function checkedTestConfig(value: serialization.ConfigDictValue):
    serialization.ConfigDict {
  if (value == null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Expected a converted configuration dictionary.');
  }
  return value;
}

export function testConfigNumber(config: serialization.ConfigDict, key: string):
    number {
  const value = requiredTestEntry(config, key);
  if (typeof value !== 'number') {
    throw new Error(`Expected a numeric configuration field ${key}.`);
  }
  return value;
}

/** Keep floating-point dropout checks separate from exact config comparisons. */
export function splitRecurrentDropoutConfig(config: serialization.ConfigDict): {
  configPrime: serialization.ConfigDict, dropout: number, recurrentDropout: number
} {
  const configPrime = {...config};
  const dropout = testConfigNumber(configPrime, 'dropout');
  const recurrentDropout = testConfigNumber(configPrime, 'recurrentDropout');
  delete configPrime['dropout'];
  delete configPrime['recurrentDropout'];
  return {configPrime, dropout, recurrentDropout};
}

export function testConfigBoolean(config: serialization.ConfigDict, key: string):
    boolean {
  const value = requiredTestEntry(config, key);
  if (typeof value !== 'boolean') {
    throw new Error(`Expected a boolean configuration field ${key}.`);
  }
  return value;
}

export function testConfigNumbers(config: serialization.ConfigDict, key: string):
    number[] {
  const value = requiredTestEntry(config, key);
  if (!Array.isArray(value) ||
      !value.every((item): item is number => typeof item === 'number')) {
    throw new Error(`Expected a numeric array configuration field ${key}.`);
  }
  return value;
}

export function testConfigPair(config: serialization.ConfigDict, key: string):
    [number, number] {
  const values = testConfigNumbers(config, key);
  if (values.length !== 2) {
    throw new Error(`Expected two configuration values for ${key}.`);
  }
  return [checkedNumericAt(values, 0), checkedNumericAt(values, 1)];
}

export function testConfigChoice<T extends string>(
    config: serialization.ConfigDict, key: string, choices: readonly T[]): T {
  const value = requiredTestEntry(config, key);
  const choice = choices.find(candidate => candidate === value) ?? null;
  if (choice == null) {
    throw new Error(`Unexpected configuration value for ${key}.`);
  }
  return choice;
}

/** Preserve JSON serialization semantics while returning an independent copy. */
export function cloneTestJsonDict(value: PyJsonDict): PyJsonDict {
  return parseTestJsonDict(JSON.stringify(value));
}

/** A completed fit must contain the requested metric with numeric values. */
export function historyMetric(history: History, name: string): number[] {
  const values = util.requiredProperty(history.history, name,
      () => new Error(`Training history is missing metric "${name}".`));
  return values.map((value, index) => {
    if (typeof value !== 'number') {
      throw new Error(`Metric "${name}" at epoch ${index} has not been resolved.`);
    }
    return value;
  });
}

/** Fail at the missing fixture value, not later in a numeric comparison. */
export function checkedNumericAt(values: readonly number[], index: number): number {
  const value = values[index] ?? null;
  if (typeof value !== 'number') {
    throw new Error(`Expected a numeric value at index ${index}.`);
  }
  return value;
}

/** Read a required epoch value from a completed training history. */
export function historyMetricAt(history: History, name: string, index: number): number {
  return checkedNumericAt(historyMetric(history, name), index);
}

/** Minimal layer used by topology and container tests. */
export class LayerForTest extends Layer {
  static className = 'LayerForTest';
  constructor(args: LayerArgs = {}) {
    super(args);
  }

  checkInput(inputs: Tensor|Tensor[]|SymbolicTensor|SymbolicTensor[]): void {
    this.assertInputCompatibility(inputs);
  }
}

/** Stops a training test at the end of its requested batch. */
export class StopAfterNBatches extends Callback {
  private readonly batchesToTrain: number;
  constructor(batchesToTrain: number) {
    super();
    this.batchesToTrain = batchesToTrain;
  }

  // CG305: The callback contract permits absent batch logs.
  //@cg-expect-error
  override async onBatchEnd(batch: number, logs?: Logs) {
    if (batch === this.batchesToTrain - 1) {
      this.model.stopTraining = true;
    }
  }
}

/**
 * Expect values are close between a Tensor or number array.
 * @param actual
 * @param expected
 */
export function expectTensorsClose(
    // CG305: Tensor comparison may omit its tolerance to use the existing default.
    //@cg-expect-error
    actual: Tensor|number[], expected: Tensor|number[], epsilon?: number) {
  if (actual == null) {
    throw new ValueError(
        'First argument to expectTensorsClose() is not defined.');
  }
  if (expected == null) {
    throw new ValueError(
        'Second argument to expectTensorsClose() is not defined.');
  }
  if (actual instanceof Tensor && expected instanceof Tensor) {
    assertMatchingTensorMetadata(actual, expected);
  }
  const actualData = actual instanceof Tensor ? actual.dataSync() : actual;
  const expectedData =
      expected instanceof Tensor ? expected.dataSync() : expected;
  test_util.expectArraysClose(actualData, expectedData, epsilon);
}

/** Check dtype before shape, retaining the original failure diagnostics. */
function assertMatchingTensorMetadata(actual: Tensor, expected: Tensor): void {
  if (actual.dtype !== expected.dtype) {
    throw new Error(
        `Data types do not match. Actual: '${actual.dtype}'. ` +
        `Expected: '${expected.dtype}'`);
  }
  if (!util.arraysEqual(actual.shape, expected.shape)) {
    throw new Error(
        `Shapes do not match. Actual: [${actual.shape}]. ` +
        `Expected: [${expected.shape}].`);
  }
}

/**
 * Expect values are not close between a Tensor or number array.
 * @param t1
 * @param t2
 */
export function expectTensorsNotClose(
  // CG305: The negative tensor comparison may omit its tolerance.
  //@cg-expect-error
  t1: Tensor|number[], t2: Tensor|number[], epsilon?: number) {
try {
  expectTensorsClose(t1, t2, epsilon);
} catch (error) {
  return;
}
throw new Error('The two values are close at all elements.');
}

/**
 * Expect values in array are within a specified range, boundaries inclusive.
 * @param actual
 * @param expected
 */
export function expectTensorsValuesInRange(
    actual: Tensor, low: number, high: number) {
  if (actual == null) {
    throw new ValueError(
        'First argument to expectTensorsClose() is not defined.');
  }
  test_util.expectValuesInRange(actual.dataSync(), low, high);
}

/**
 * Describe tests to be run on CPU and GPU.
 * @param testName
 * @param tests
 */
export function describeMathCPUAndGPU(testName: string, tests: () => void) {
  describeWithFlags(testName, ALL_ENVS, () => {
    tests();
  });
}

/**
 * Describe tests to be run on CPU and GPU WebGL2.
 * @param testName
 * @param tests
 */
export function describeMathCPUAndWebGL2(testName: string, tests: () => void) {
  describeWithFlags(
      testName, {
        predicate: testEnv =>
            // CG305: Backend test flags are optional; omitted flags retain the WebGL2 eligibility convention.
            //@cg-expect-error
            (testEnv.flags == null || testEnv.flags['WEBGL_VERSION'] === 2)
      },
      () => {
        tests();
      });
}

/**
 * Describe tests to be run on CPU only.
 * @param testName
 * @param tests
 */
export function describeMathCPU(testName: string, tests: () => void) {
  describeWithFlags(
      testName, {predicate: testEnv => testEnv.backendName === 'cpu'}, () => {
        tests();
      });
}

/**
 * Describe tests to be run on GPU only.
 * @param testName
 * @param tests
 */
export function describeMathGPU(testName: string, tests: () => void) {
  describeWithFlags(
      testName, {predicate: testEnv => testEnv.backendName === 'webgl'}, () => {
        tests();
      });
}

/**
 * Describe tests to be run on WebGL2 GPU only.
 * @param testName
 * @param tests
 */
export function describeMathWebGL2(testName: string, tests: () => void) {
  describeWithFlags(
      testName, {
        predicate: testEnv => testEnv.backendName === 'webgl' &&
            // CG305: WebGL test selection permits omitted flags under the existing convention.
            //@cg-expect-error
            (testEnv.flags == null || testEnv.flags['WEBGL_VERSION'] === 2)

      },
      () => {
        tests();
      });
}

/**
 * Check that a function only generates the expected number of new Tensors.
 *
 * The test  function is called twice, once to prime any regular constants and
 * once to ensure that additional copies aren't created/tensors aren't leaked.
 *
 * @param testFunc A fully curried (zero arg) version of the function to test.
 * @param numNewTensors The expected number of new Tensors that should exist.
 */
export function expectNoLeakedTensors(
    // tslint:disable-next-line:no-any
    testFunc: () => void, numNewTensors: number) {
  testFunc();
  const numTensorsBefore = memory().numTensors;
  testFunc();
  const numTensorsAfter = memory().numTensors;
  const actualNewTensors = numTensorsAfter - numTensorsBefore;
  if (actualNewTensors !== numNewTensors) {
    throw new ValueError(
        `Created an unexpected number of new ` +
        `Tensors.  Expected: ${numNewTensors}, created : ${
            actualNewTensors}. ` +
        `Please investigate the discrepency and/or use tidy.`);
  }
}
