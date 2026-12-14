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

/**
 * Unit tests for indexed_db.ts.
 */

import * as fixtureChecks from "../test_util";
import * as tf from '../index';
import {BROWSER_ENVS, describeWithFlags, runWithLock} from '../jasmine_util';
import {expectArrayBuffersEqual, requiredTestValue, requiredTestProperty} from '../test_util';
import {browserIndexedDB, BrowserIndexedDB, BrowserIndexedDBManager, deleteDatabase, indexedDBRouter} from './indexed_db';
import {CompositeArrayBuffer} from './composite_array_buffer';

describeWithFlags('IndexedDB', BROWSER_ENVS, () => {
  // Test data.
  const modelTopology1: {} = {
    'class_name': 'Sequential',
    'keras_version': '2.1.4',
    'config': [{
      'class_name': 'Dense',
      'config': {
        'kernel_initializer': {
          'class_name': 'VarianceScaling',
          'config': {
            'distribution': 'uniform',
            'scale': 1.0,
            'seed': null,
            'mode': 'fan_avg'
          }
        },
        'name': 'dense',
        'kernel_constraint': null,
        'bias_regularizer': null,
        'bias_constraint': null,
        'dtype': 'float32',
        'activation': 'linear',
        'trainable': true,
        'kernel_regularizer': null,
        'bias_initializer': {'class_name': 'Zeros', 'config': {}},
        'units': 1,
        'batch_input_shape': [null, 3],
        'use_bias': true,
        'activity_regularizer': null
      }
    }],
    'backend': 'tensorflow'
  };
  const weightSpecs1: tf.io.WeightsManifestEntry[] = [
    {
      name: 'dense/kernel',
      shape: [3, 1],
      dtype: 'float32',
    },
    {
      name: 'dense/bias',
      shape: [1],
      dtype: 'float32',
    }
  ];
  const weightData1 = new ArrayBuffer(16);
  const artifacts1: tf.io.ModelArtifacts = {
    modelTopology: modelTopology1,
    weightSpecs: weightSpecs1,
    weightData: weightData1,
    format: 'layers-model',
    generatedBy: 'TensorFlow.js v0.0.0',
    convertedBy: null,
    modelInitializer: {}
  };

  const weightSpecs2: tf.io.WeightsManifestEntry[] = [
    {
      name: 'dense/new_kernel',
      shape: [5, 1],
      dtype: 'float32',
    },
    {
      name: 'dense/new_bias',
      shape: [1],
      dtype: 'float32',
    }
  ];

  beforeEach(deleteDatabase);

  afterEach(deleteDatabase);

  it('Save-load round trip', runWithLock(async () => {
       const testStartDate = new Date();
       const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://FooModel'), 0);

       const saveResult = await handler.save(artifacts1);
       expect(saveResult.modelArtifactsInfo.dateSaved.getTime())
           .toBeGreaterThanOrEqual(testStartDate.getTime());
       // Note: The following two assertions work only because there is no
       //   non-ASCII characters in `modelTopology1` and `weightSpecs1`.
       // CG305: modelTopologyBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'))
           .toEqual(JSON.stringify(modelTopology1).length);
       // CG305: weightSpecsBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'))
           .toEqual(JSON.stringify(weightSpecs1).length);
       // CG305: weightDataBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'))
           .toEqual(weightData1.byteLength);

       const load = requiredTestProperty(handler, 'load');
       const loadedArtifacts = await Reflect.apply(load, handler, []);
       // CG305: modelTopology is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.modelTopology, 'modelTopology')).toEqual(modelTopology1);
       // CG305: weightSpecs is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.weightSpecs, 'weightSpecs')).toEqual(weightSpecs1);
       // CG305: format is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.format, 'format')).toEqual('layers-model');
       // CG305: generatedBy is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.generatedBy, 'generatedBy')).toEqual('TensorFlow.js v0.0.0');
       // CG305: convertedBy is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.convertedBy, 'convertedBy')).toEqual(null);
       // CG305: modelInitializer is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.modelInitializer, 'modelInitializer')).toEqual({});
       expectArrayBuffersEqual(CompositeArrayBuffer.join(requiredTestProperty(loadedArtifacts, 'weightData')), weightData1);
  }));

  it('Save two models and load one', runWithLock(async () => {
       const weightData2 = new ArrayBuffer(24);
       const artifacts2: tf.io.ModelArtifacts = {
         modelTopology: modelTopology1,
         weightSpecs: weightSpecs2,
         weightData: weightData2,
       };
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://Model/1'), 0);
       const saveResult1 = await handler1.save(artifacts1);
       // Note: The following two assertions work only because there is no
       // non-ASCII characters in `modelTopology1` and `weightSpecs1`.
       // CG305: modelTopologyBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult1.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'))
           .toEqual(JSON.stringify(modelTopology1).length);
       // CG305: weightSpecsBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult1.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'))
           .toEqual(JSON.stringify(weightSpecs1).length);
       // CG305: weightDataBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult1.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'))
           .toEqual(weightData1.byteLength);

       const handler2 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://Model/2'), 0);
       const saveResult2 = await handler2.save(artifacts2);
       expect(saveResult2.modelArtifactsInfo.dateSaved.getTime())
           .toBeGreaterThanOrEqual(
               saveResult1.modelArtifactsInfo.dateSaved.getTime());
       // Note: The following two assertions work only because there is
       // no non-ASCII characters in `modelTopology1` and
       // `weightSpecs1`.
       // CG305: modelTopologyBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult2.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'))
           .toEqual(JSON.stringify(modelTopology1).length);
       // CG305: weightSpecsBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult2.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'))
           .toEqual(JSON.stringify(weightSpecs2).length);
       // CG305: weightDataBytes is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(saveResult2.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'))
           .toEqual(weightData2.byteLength);

       const load = requiredTestProperty(handler1, 'load');
       const loadedArtifacts = await Reflect.apply(load, handler1, []);
       // CG305: modelTopology is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.modelTopology, 'modelTopology')).toEqual(modelTopology1);
       // CG305: weightSpecs is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loadedArtifacts.weightSpecs, 'weightSpecs')).toEqual(weightSpecs1);
       expect(requiredTestProperty(loadedArtifacts, 'weightData')).toBeDefined();
       expectArrayBuffersEqual(CompositeArrayBuffer.join(requiredTestProperty(loadedArtifacts, 'weightData')), weightData1);
     }));

  it('Loading nonexistent model fails', runWithLock(async () => {
       const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://NonexistentModel'), 0);

       const load = requiredTestProperty(handler, 'load');
       expect(await fixtureChecks.rejectedErrorMessage(Reflect.apply(load, handler, []))).toBe('Cannot find model ' +
                 'with path \'NonexistentModel\' in IndexedDB.');
     }));

  it('Null, undefined or empty modelPath throws Error', () => {
    expect(() => browserIndexedDB(null))
        .toThrowError(
            /IndexedDB, modelPath must not be null, undefined or empty/);
    // CG305: The negative test explicitly supplies undefined as an invalid model path.
    //@cg-expect-error
    expect(() => browserIndexedDB(undefined))
        .toThrowError(
            /IndexedDB, modelPath must not be null, undefined or empty/);
    expect(() => browserIndexedDB(''))
        .toThrowError(
            /IndexedDB, modelPath must not be null, undefined or empty./);
  });

  it('router', () => {
    expect(indexedDBRouter('indexeddb://bar') instanceof BrowserIndexedDB)
        .toEqual(true);
    expect(indexedDBRouter('localstorage://bar')).toBeNull();
    expect(indexedDBRouter('qux')).toBeNull();
  });

  it('Manager: List models: 0 result', runWithLock(async () => {
       // Before any model is saved, listModels should return empty result.
       const models = await new BrowserIndexedDBManager().listModels();
       expect(models).toEqual({});
     }));

  it('Manager: Retains prototype-named model paths', runWithLock(async () => {
       const handler = browserIndexedDB('__proto__');
       const saved = await handler.save(artifacts1);
       const models = await new BrowserIndexedDBManager().listModels();
       expect(Object.keys(models)).toEqual(['__proto__']);
       expect(Reflect.getPrototypeOf(models)).toBe(Object.prototype);
       expect(tf.test_util.requiredTestEntry(models, '__proto__'))
           .toEqual(saved.modelArtifactsInfo);
     }));

  it('Manager: List models: 1 result', runWithLock(async () => {
       const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://baz/QuxModel'), 0);
       const saveResult = await handler.save(artifacts1);

       // After successful saving, there should be one model.
       const models = await new BrowserIndexedDBManager().listModels();
       expect(Object.keys(models).length).toEqual(1);
       expect(tf.test_util.requiredTestEntry(models, 'baz/QuxModel').modelTopologyType)
           .toEqual(saveResult.modelArtifactsInfo.modelTopologyType);
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'baz/QuxModel'), 'modelTopologyBytes'))
           // CG305: modelTopologyBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'baz/QuxModel'), 'weightSpecsBytes'))
           // CG305: weightSpecsBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'baz/QuxModel'), 'weightDataBytes'))
           // CG305: weightDataBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
     }));

  it('Manager: List models: 2 results', runWithLock(async () => {
       // First, save a model.
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://QuxModel'), 0);
       const saveResult1 = await handler1.save(artifacts1);

       // Then, save the model under another path.
       const handler2 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://repeat/QuxModel'), 0);
       const saveResult2 = await handler2.save(artifacts1);

       // After successful saving, there should be two models.
       const models = await new BrowserIndexedDBManager().listModels();
       expect(Object.keys(models).length).toEqual(2);
       expect(tf.test_util.requiredTestEntry(models, 'QuxModel').modelTopologyType)
           .toEqual(saveResult1.modelArtifactsInfo.modelTopologyType);
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'QuxModel'), 'modelTopologyBytes'))
           // CG305: modelTopologyBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'QuxModel'), 'weightSpecsBytes'))
           // CG305: weightSpecsBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'QuxModel'), 'weightDataBytes'))
           // CG305: weightDataBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
       expect(tf.test_util.requiredTestEntry(models, 'repeat/QuxModel').modelTopologyType)
           .toEqual(saveResult2.modelArtifactsInfo.modelTopologyType);
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'repeat/QuxModel'), 'modelTopologyBytes'))
           // CG305: modelTopologyBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'repeat/QuxModel'), 'weightSpecsBytes'))
           // CG305: weightSpecsBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(models, 'repeat/QuxModel'), 'weightDataBytes'))
           // CG305: weightDataBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
     }));

  it('Manager: Successful removeModel', runWithLock(async () => {
       // First, save a model.
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://QuxModel'), 0);
       const saveResult = await handler1.save(artifacts1);

       // Then, save the model under another path.
       const handler2 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://repeat/QuxModel'), 0);
       await handler2.save(artifacts1);

       // After successful saving, delete the first save, and then
       // `listModel` should give only one result.
       const manager = new BrowserIndexedDBManager();
       const removed = await manager.removeModel('QuxModel');
       expect(removed).toEqual(saveResult.modelArtifactsInfo);

       const models = await manager.listModels();
       expect(Object.keys(models)).toEqual(['repeat/QuxModel']);
     }));

  it('Manager: Successful removeModel with URL scheme',
     runWithLock(async () => {
       // First, save a model.
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://QuxModel'), 0);
       const saveResult = await handler1.save(artifacts1);

       // Then, save the model under another path.
       const handler2 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://repeat/QuxModel'), 0);
       await handler2.save(artifacts1);

       // After successful saving, delete the first save, and then
       // `listModel` should give only one result.
       const manager = new BrowserIndexedDBManager();

       // Delete a model specified with a path that includes the
       // indexeddb:// scheme prefix should work.
       const removed = await manager.removeModel('indexeddb://QuxModel');
       expect(removed).toEqual(saveResult.modelArtifactsInfo);

       const models = await manager.listModels();
       expect(Object.keys(models)).toEqual(['repeat/QuxModel']);
     }));

  it('Manager: Failed removeModel', runWithLock(async () => {
       expect(await fixtureChecks.rejectedErrorMessage(
           new BrowserIndexedDBManager().removeModel('nonexistent')))
           .toEqual("Cannot find model with path 'nonexistent' in IndexedDB.");
     }));
});
