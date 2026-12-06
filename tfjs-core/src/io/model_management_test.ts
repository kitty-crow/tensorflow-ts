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

import * as tf from '../index';
import {requiredTestValue, requiredTestProperty} from '../test_util';
import {CHROME_ENVS, describeWithFlags, runWithLock} from '../jasmine_util';
import {deleteDatabase} from './indexed_db';
import {CompositeArrayBuffer} from './composite_array_buffer';
import {purgeLocalStorageArtifacts} from './local_storage';

// Disabled for non-Chrome browsers due to:
// https://github.com/tensorflow/tfjs/issues/427
describeWithFlags('ModelManagement', CHROME_ENVS, () => {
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
  };

  beforeEach(async () => {
    purgeLocalStorageArtifacts();
    await deleteDatabase();
  });

  afterEach(async () => {
    purgeLocalStorageArtifacts();
    await deleteDatabase();
  });

  // TODO(cais): Reenable this test once we fix
  // https://github.com/tensorflow/tfjs/issues/1198
  // tslint:disable-next-line:ban
  xit('List models: 0 result', async () => {
    // Before any model is saved, listModels should return empty result.
    const out = await tf.io.listModels();
    expect(out).toEqual({});
  });

  // TODO(cais): Reenable this test once we fix
  // https://github.com/tensorflow/tfjs/issues/1198
  // tslint:disable-next-line:ban
  xit('List models: 1 result', async () => {
    const url = 'localstorage://baz/QuxModel';
    const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url), 0);
    const saveResult = await handler.save(artifacts1);
    // After successful saving, there should be one model.
    const out = await tf.io.listModels();
    expect(Object.keys(out).length).toEqual(1);
    expect(tf.test_util.requiredTestEntry(out, url).modelTopologyType)
        .toEqual(saveResult.modelArtifactsInfo.modelTopologyType);
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url), 'modelTopologyBytes'))
        // CG305: modelTopologyBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url), 'weightSpecsBytes'))
        // CG305: weightSpecsBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url), 'weightDataBytes'))
        // CG305: weightDataBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
  });

  // TODO(cais): Reenable this test once we fix
  // https://github.com/tensorflow/tfjs/issues/1198
  // tslint:disable-next-line:ban
  xit('Manager: List models: 2 results in 2 mediums', async () => {
    const url1 = 'localstorage://QuxModel';
    const url2 = 'indexeddb://QuxModel';

    // First, save a model in Local Storage.
    const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url1), 0);
    const saveResult1 = await handler1.save(artifacts1);
    // Then, save the model in IndexedDB.
    const handler2 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url2), 0);
    const saveResult2 = await handler2.save(artifacts1);
    // After successful saving, there should be two models.
    const out = await tf.io.listModels();
    expect(Object.keys(out).length).toEqual(2);
    expect(tf.test_util.requiredTestEntry(out, url1).modelTopologyType)
        .toEqual(
            saveResult1.modelArtifactsInfo.modelTopologyType);
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url1), 'modelTopologyBytes'))
        .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo
                     .modelTopologyBytes, 'modelTopologyBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url1), 'weightSpecsBytes'))
        .toEqual(
            // CG305: weightSpecsBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult1.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url1), 'weightDataBytes'))
        .toEqual(
            // CG305: weightDataBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult1.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
    expect(tf.test_util.requiredTestEntry(out, url2).modelTopologyType)
        .toEqual(
            saveResult2.modelArtifactsInfo.modelTopologyType);
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'modelTopologyBytes'))
        .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo
                     .modelTopologyBytes, 'modelTopologyBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'weightSpecsBytes'))
        .toEqual(
            // CG305: weightSpecsBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult2.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'weightDataBytes'))
        .toEqual(
            // CG305: weightDataBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult2.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
  });

  // TODO(cais): Reenable this test once we fix
  // https://github.com/tensorflow/tfjs/issues/1198
  // tslint:disable-next-line:ban
  xit('Successful removeModel', async () => {
    const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://QuxModel'), 0);
    await handler1.save(artifacts1);
    const handler2 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('indexeddb://repeat/QuxModel'), 0);
    await handler2.save(artifacts1);
    await tf.io.removeModel('indexeddb://repeat/QuxModel');
    expect(Object.keys(await tf.io.listModels())).toEqual(['localstorage://QuxModel']);
    await tf.io.removeModel('localstorage://QuxModel');
    expect(Object.keys(await tf.io.listModels())).toEqual([]);
  });

  // TODO(cais): Reenable this test once we fix
  // https://github.com/tensorflow/tfjs/issues/1198
  // tslint:disable-next-line:ban
  xit('Successful copyModel between mediums', async () => {
    const url1 = 'localstorage://a1/FooModel';
    const url2 = 'indexeddb://a1/FooModel';
    // First, save a model.
    const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url1), 0);
    const saveResult = await handler1.save(artifacts1);
    // Once model is saved, copy the model to another path.
    await tf.io.copyModel(url1, url2);
    const out = await tf.io.listModels();
    expect(Object.keys(out).length).toEqual(2);
    expect(tf.test_util.requiredTestEntry(out, url1).modelTopologyType)
        .toEqual(saveResult.modelArtifactsInfo.modelTopologyType);
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url1), 'modelTopologyBytes'))
        .toEqual(
            // CG305: modelTopologyBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url1), 'weightSpecsBytes'))
        // CG305: weightSpecsBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url1), 'weightDataBytes'))
        // CG305: weightDataBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
    expect(tf.test_util.requiredTestEntry(out, url2).modelTopologyType)
        .toEqual(saveResult.modelArtifactsInfo.modelTopologyType);
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'modelTopologyBytes'))
        .toEqual(
            // CG305: modelTopologyBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'weightSpecsBytes'))
        // CG305: weightSpecsBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'weightDataBytes'))
        // CG305: weightDataBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));

    // Load the copy and verify the content.
    const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers(url2), 0);
    const loaded = await handler2.load();
    // CG305: modelTopology is optional in the public IO contract;
    // requiredTestValue rejects its absence before the assertion.
    //@cg-expect-error
    expect(requiredTestValue(loaded.modelTopology, 'modelTopology')).toEqual(modelTopology1);
    // CG305: weightSpecs is optional in the public IO contract;
    // requiredTestValue rejects its absence before the assertion.
    //@cg-expect-error
    expect(requiredTestValue(loaded.weightSpecs, 'weightSpecs')).toEqual(weightSpecs1);
    expect(requiredTestProperty(loaded, 'weightData')).toBeDefined();
    expect(new Uint8Array(
      CompositeArrayBuffer.join(requiredTestProperty(loaded, 'weightData'))))
        .toEqual(new Uint8Array(weightData1));
  });

  // TODO(cais): Reenable this test once we fix
  // https://github.com/tensorflow/tfjs/issues/1198
  // tslint:disable-next-line:ban
  xit('Successful moveModel between mediums', async () => {
    const url1 = 'localstorage://a1/FooModel';
    const url2 = 'indexeddb://a1/FooModel';
    // First, save a model.
    const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url1), 0);
    const saveResult = await handler1.save(artifacts1);
    // Once model is saved, move the model to another path.
    await tf.io.moveModel(url1, url2);
    const out = await tf.io.listModels();
    expect(Object.keys(out)).toEqual([url2]);
    expect(tf.test_util.requiredTestEntry(out, url2).modelTopologyType)
        .toEqual(saveResult.modelArtifactsInfo.modelTopologyType);
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'modelTopologyBytes'))
        .toEqual(
            // CG305: modelTopologyBytes is optional in the public IO contract;
            // requiredTestValue rejects its absence before the assertion.
            //@cg-expect-error
            requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'weightSpecsBytes'))
        // CG305: weightSpecsBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
    expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, url2), 'weightDataBytes'))
        // CG305: weightDataBytes is optional in the public IO contract;
        // requiredTestValue rejects its absence before the assertion.
        //@cg-expect-error
        .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));

    // Load the copy and verify the content.
    const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers(url2), 0);
    const loaded = await handler2.load();
    // CG305: modelTopology is optional in the public IO contract;
    // requiredTestValue rejects its absence before the assertion.
    //@cg-expect-error
    expect(requiredTestValue(loaded.modelTopology, 'modelTopology')).toEqual(modelTopology1);
    // CG305: weightSpecs is optional in the public IO contract;
    // requiredTestValue rejects its absence before the assertion.
    //@cg-expect-error
    expect(requiredTestValue(loaded.weightSpecs, 'weightSpecs')).toEqual(weightSpecs1);
    expect(new Uint8Array(
      CompositeArrayBuffer.join(requiredTestProperty(loaded, 'weightData'))))
        .toEqual(new Uint8Array(weightData1));
  });

  it('Failed copyModel to invalid source URL', runWithLock(async () => {
    // CG305: Jasmine's asynchronous matcher permits arbitrary rejection values; this test verifies the invalid source URL.
    //@cg-expect-error
    await expectAsync(tf.io.copyModel('invalidurl', 'localstorage://a1/FooModel'))
        .toBeRejectedWithError(
            'Copying failed because no load handler is found for source URL invalidurl.');
  }));

  it('Failed copyModel to invalid destination URL', runWithLock(async () => {
    const url1 = 'localstorage://a1/FooModel';
    const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url1), 0);
    await handler.save(artifacts1);
    // CG305: The rejection matcher verifies an invalid destination URL.
    //@cg-expect-error
    await expectAsync(tf.io.copyModel(url1, 'invalidurl')).toBeRejectedWithError(
        'Copying failed because no save handler is found for destination URL invalidurl.');
  }));

  it('Failed moveModel to invalid destination URL', runWithLock(async () => {
    const url1 = 'localstorage://a1/FooModel';
    const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(url1), 0);
    await handler.save(artifacts1);
    // CG305: The rejection matcher verifies an invalid move destination URL.
    //@cg-expect-error
    await expectAsync(tf.io.moveModel(url1, 'invalidurl')).toBeRejectedWithError(
        'Copying failed because no save handler is found for destination URL invalidurl.');
    expect(Object.keys(await tf.io.listModels())).toEqual([url1]);
  }));

  it('Failed deletedModel: Absent scheme', runWithLock(async () => {
    // CG305: The rejection matcher verifies an invalid model name.
    //@cg-expect-error
    await expectAsync(tf.io.removeModel('foo')).toBeRejectedWithError(
        /(?=[\s\S]*The url string provided does not contain a scheme)(?=[\s\S]*localstorage)(?=[\s\S]*indexeddb)/);
  }));

  it('Failed deletedModel: Invalid scheme', runWithLock(async () => {
    // CG305: The rejection matcher verifies an unregistered URL scheme.
    //@cg-expect-error
    await expectAsync(tf.io.removeModel('invalidscheme://foo')).toBeRejectedWithError(
        "Cannot find model manager for scheme 'invalidscheme'");
  }));

  it('Failed deletedModel: Nonexistent model', runWithLock(async () => {
    // CG305: The rejection matcher verifies removal of a nonexistent model.
    //@cg-expect-error
    await expectAsync(tf.io.removeModel('indexeddb://nonexistent')).toBeRejectedWithError(
        "Cannot find model with path 'nonexistent' in IndexedDB.");
  }));

  it('Failed copyModel', runWithLock(async () => {
    // CG305: The rejection matcher verifies copying a nonexistent model.
    //@cg-expect-error
    await expectAsync(tf.io.copyModel('indexeddb://nonexistent', 'indexeddb://destination'))
        .toBeRejectedWithError("Cannot find model with path 'nonexistent' in IndexedDB.");
  }));

  it('copyModel: Identical oldPath and newPath leads to Error', runWithLock(async () => {
    // CG305: The rejection matcher verifies a source equal to destination.
    //@cg-expect-error
    await expectAsync(tf.io.copyModel('a/1', 'a/1')).toBeRejectedWithError(
        "Old path and new path are the same: 'a/1'");
  }));

  it('moveModel: Identical oldPath and newPath leads to Error', runWithLock(async () => {
    // CG305: The rejection matcher verifies moving to the same destination.
    //@cg-expect-error
    await expectAsync(tf.io.moveModel('a/1', 'a/1')).toBeRejectedWithError(
        "Old path and new path are the same: 'a/1'");
  }));
});
