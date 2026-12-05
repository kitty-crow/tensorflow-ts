/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the 'License');
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an 'AS IS' BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * =============================================================================
 */

import * as tf from '../index';
import {parseTestJsonObject, requiredTestValue, requiredTestErrorMessage, requiredTestProperty} from '../test_util';
import {BROWSER_ENVS, describeWithFlags, runWithLock} from '../jasmine_util';
import {arrayBufferToBase64String, base64StringToArrayBuffer} from './io_utils';
import {browserLocalStorage, BrowserLocalStorage, BrowserLocalStorageManager, localStorageRouter, purgeLocalStorageArtifacts} from './local_storage';

describeWithFlags('LocalStorage', BROWSER_ENVS, () => {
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
  const trainingConfig1: tf.io.TrainingConfig = {
    loss: 'categorical_crossentropy',
    metrics: ['accuracy'],
    optimizer_config: {class_name: 'SGD', config: {learningRate: 0.1}}
  };

  const artifacts1: tf.io.ModelArtifacts = {
    modelTopology: modelTopology1,
    weightSpecs: weightSpecs1,
    weightData: weightData1,
    format: 'layers-model',
    generatedBy: 'TensorFlow.js v0.0.0',
    convertedBy: '1.13.1',
    signature: null,
    userDefinedMetadata: {},
    modelInitializer: {},
    initializerSignature: null,
    trainingConfig: trainingConfig1,
  };

  const artifactsV0: tf.io.ModelArtifacts = {
    modelTopology: modelTopology1,
    weightSpecs: weightSpecs1,
    weightData: weightData1
  };

  function findOverflowingByteSize(): number {
    const LS = window.localStorage;
    const probeKey =
        `tfjs_test_probe_values_${new Date().getTime()}_${Math.random()}`;
    const minKilobytes = 200;
    const stepKilobytes = 200;
    const maxKilobytes = 40000;
    for (let kilobytes = minKilobytes; kilobytes < maxKilobytes;
         kilobytes += stepKilobytes) {
      const bytes = kilobytes * 1024;
      const data = new ArrayBuffer(bytes);
      try {
        const encoded = arrayBufferToBase64String(data);
        LS.setItem(probeKey, encoded);
      } catch (err) {
        return bytes;
      }
      LS.removeItem(probeKey);
    }
    throw new Error(
        `Unable to determined overflowing byte size up to ${maxKilobytes} kB.`);
  }

  beforeEach(() => {
    purgeLocalStorageArtifacts();
  });

  afterEach(() => {
    purgeLocalStorageArtifacts();
  });

  it('Save artifacts succeeds', runWithLock(async () => {
       const testStartDate = new Date();
       const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://foo/FooModel'), 0);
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
       expect(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes')).toEqual(16);

       // Check the content of the saved items in local storage.
       const LS = window.localStorage;
       const infoText = LS.getItem('tensorflowjs_models/foo/FooModel/info');
       if (infoText == null) {
         throw new Error('Expected saved model information.');
       }
       const info = parseTestJsonObject(infoText);
       // CG305: The parsed storage metadata fixture validates presence and string type of dateSaved.
       //@cg-expect-error
       if (!('dateSaved' in info) || typeof info.dateSaved !== 'string') {
         throw new Error('Expected a saved date string.');
       }
       expect(Date.parse(info.dateSaved))
           .toEqual(saveResult.modelArtifactsInfo.dateSaved.getTime());
       // CG305: The Jasmine object matcher compares a dynamically parsed metadata object.
       //@cg-expect-error
       expect(info).toEqual(jasmine.objectContaining({
         modelTopologyBytes: JSON.stringify(modelTopology1).length,
         weightSpecsBytes: JSON.stringify(weightSpecs1).length,
         weightDataBytes: 16
       }));

       const topologyString =
           LS.getItem('tensorflowjs_models/foo/FooModel/model_topology');
       expect(JSON.stringify(modelTopology1)).toEqual(topologyString);

       const weightSpecsString =
           LS.getItem('tensorflowjs_models/foo/FooModel/weight_specs');
       expect(JSON.stringify(weightSpecs1)).toEqual(weightSpecsString);

       const metadataText =
           LS.getItem('tensorflowjs_models/foo/FooModel/model_metadata');
       expect(metadataText).toBe(JSON.stringify({
         format: 'layers-model',
         generatedBy: 'TensorFlow.js v0.0.0',
         convertedBy: '1.13.1',
         userDefinedMetadata: {},
         modelInitializer: {},
         trainingConfig: trainingConfig1
       }));

       const weightDataBase64String =
           LS.getItem('tensorflowjs_models/foo/FooModel/weight_data');
       expect(base64StringToArrayBuffer(weightDataBase64String))
           .toEqual(weightData1);
     }));

  it('Save-load round trip succeeds', runWithLock(async () => {
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://FooModel'), 0);

       await handler1.save(artifacts1);
       const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers('localstorage://FooModel'), 0);
       const loaded = await handler2.load();
       // CG305: modelTopology is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.modelTopology, 'modelTopology')).toEqual(modelTopology1);
       // CG305: weightSpecs is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.weightSpecs, 'weightSpecs')).toEqual(weightSpecs1);
       // CG305: weightData is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.weightData, 'weightData')).toEqual(weightData1);
       // CG305: format is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.format, 'format')).toEqual('layers-model');
       // CG305: generatedBy is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.generatedBy, 'generatedBy')).toEqual('TensorFlow.js v0.0.0');
       // CG305: convertedBy is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.convertedBy, 'convertedBy')).toEqual('1.13.1');
       // CG305: userDefinedMetadata is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.userDefinedMetadata, 'userDefinedMetadata')).toEqual({});
       // CG305: modelInitializer is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.modelInitializer, 'modelInitializer')).toEqual({});
       // CG305: The fixture asserts the initializer signature is absent.
       //@cg-expect-error
       expect(loaded.initializerSignature).toBeUndefined();
       // CG305: trainingConfig is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.trainingConfig, 'trainingConfig')).toEqual(trainingConfig1);
     }));

  it('Save-load round trip succeeds: v0 format', runWithLock(async () => {
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://FooModel'), 0);

       await handler1.save(artifactsV0);
       const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers('localstorage://FooModel'), 0);
       const loaded = await handler2.load();
       // CG305: modelTopology is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.modelTopology, 'modelTopology')).toEqual(modelTopology1);
       // CG305: weightSpecs is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.weightSpecs, 'weightSpecs')).toEqual(weightSpecs1);
       // CG305: weightData is optional in the public IO contract;
       // requiredTestValue rejects its absence before the assertion.
       //@cg-expect-error
       expect(requiredTestValue(loaded.weightData, 'weightData')).toEqual(weightData1);
       // CG305: The legacy artifact fixture asserts omitted format stays undefined.
       //@cg-expect-error
       expect(loaded.format).toBeUndefined();
       // CG305: The legacy artifact fixture asserts omitted generatedBy stays undefined.
       //@cg-expect-error
       expect(loaded.generatedBy).toBeUndefined();
       // CG305: The legacy artifact fixture asserts omitted convertedBy stays undefined.
       //@cg-expect-error
       expect(loaded.convertedBy).toBeUndefined();
       // CG305: The legacy artifact fixture asserts omitted user metadata stays undefined.
       //@cg-expect-error
       expect(loaded.userDefinedMetadata).toBeUndefined();
       // CG305: The legacy artifact fixture asserts omitted training configuration stays undefined.
       //@cg-expect-error
       expect(loaded.trainingConfig).toBeUndefined();
       // CG305: The legacy artifact fixture asserts omitted initializer stays undefined.
       //@cg-expect-error
       expect(loaded.modelInitializer).toBeUndefined();
       // CG305: The legacy artifact fixture asserts omitted initializer signature stays undefined.
       //@cg-expect-error
       expect(loaded.initializerSignature).toBeUndefined();
       // CG305: The fixture explicitly checks omitted training configuration.
       //@cg-expect-error
       expect(loaded.trainingConfig).toBeUndefined();
     }));

  it('Loading nonexistent model fails.', runWithLock(async () => {
       const handler =
           tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://NonexistentModel'), 0);
       // CG305: The storage handler's load capability is optional in the common interface; the rejection assertion tests its actual behavior.
       //@cg-expect-error
       await expectAsync(handler.load()).toBeRejectedWithError(
                 'In local storage, there is no model with name ' +
                 '\'NonexistentModel\'');
     }));

  it('Loading model with missing topology fails.', runWithLock(async () => {
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://FooModel'), 0);
       await handler1.save(artifacts1);
       // Manually remove the topology item from local storage.
       window.localStorage.removeItem(
           'tensorflowjs_models/FooModel/model_topology');

       const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers('localstorage://FooModel'), 0);
       // CG305: The Jasmine rejection assertion checks the exact storage load failure.
       //@cg-expect-error
       await expectAsync(handler2.load()).toBeRejectedWithError(
                 'In local storage, the topology of model ' +
                 '\'FooModel\' is missing.');
     }));

  it('Loading model with missing weight specs fails.', runWithLock(async () => {
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://FooModel'), 0);
       await handler1.save(artifacts1);
       // Manually remove the weight specs item from local storage.
       window.localStorage.removeItem(
           'tensorflowjs_models/FooModel/weight_specs');

       const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers('localstorage://FooModel'), 0);
       // CG305: The Jasmine rejection assertion checks the exact storage load failure.
       //@cg-expect-error
       await expectAsync(handler2.load()).toBeRejectedWithError(
                 'In local storage, the weight specs of model ' +
                 '\'FooModel\' are missing.');
     }));

  it('Loading model with missing weight data fails.', runWithLock(async () => {
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://FooModel'), 0);
       await handler1.save(artifacts1);

       // Manually remove the weight data item from local storage.
       window.localStorage.removeItem(
           'tensorflowjs_models/FooModel/weight_data');

       const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers('localstorage://FooModel'), 0);
       // CG305: The Jasmine rejection assertion checks the exact storage load failure.
       //@cg-expect-error
       await expectAsync(handler2.load()).toBeRejectedWithError(
                 'In local storage, the binary weight values of model ' +
                 '\'FooModel\' are missing.');
     }));

  it('Data size too large leads to error thrown', runWithLock(async () => {
       const overflowByteSize = findOverflowingByteSize();
       const overflowArtifacts: tf.io.ModelArtifacts = {
         modelTopology: modelTopology1,
         weightSpecs: weightSpecs1,
         weightData: new ArrayBuffer(overflowByteSize),
       };
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://FooModel'), 0);
       try {
         await handler1.save(overflowArtifacts);
         fail(
             'Saving of model of overflowing-size weight data succeeded ' +
             'unexpectedly.');
       } catch (err) {
         expect(
             // CG305: Caught exceptions can be arbitrary values and the helper checks the message.
             //@cg-expect-error
             (requiredTestErrorMessage(err) as string)
                 .indexOf('Failed to save model \'FooModel\' to local storage'))
             .toEqual(0);
       }
     }));

  it('Null, undefined or empty modelPath throws Error', () => {
    expect(() => browserLocalStorage(null))
        .toThrowError(
            /local storage, modelPath must not be null, undefined or empty/);
    // CG305: The negative fixture deliberately passes undefined to verify missing model-path validation.
    //@cg-expect-error
    expect(() => browserLocalStorage(undefined))
        .toThrowError(
            /local storage, modelPath must not be null, undefined or empty/);
    expect(() => browserLocalStorage(''))
        .toThrowError(
            /local storage, modelPath must not be null, undefined or empty./);
  });

  it('router', () => {
    expect(
        localStorageRouter('localstorage://bar') instanceof BrowserLocalStorage)
        .toEqual(true);
    expect(localStorageRouter('indexeddb://bar')).toBeNull();
    expect(localStorageRouter('qux')).toBeNull();
  });

  it('Manager: List models: 0 result', runWithLock(async () => {
       // Before any model is saved, listModels should return empty result.
       const out = await new BrowserLocalStorageManager().listModels();
       expect(out).toEqual({});
     }));

  it('Manager: List models: 1 result', runWithLock(async () => {
       const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://baz/QuxModel'), 0);
       const saveResult = await handler.save(artifacts1);

       // After successful saving, there should be one model.
       const out = await new BrowserLocalStorageManager().listModels();
       if (Object.keys(out).length !== 1) {
         console.log(JSON.stringify(out, null, 2));
       }

       expect(Object.keys(out).length).toEqual(1);
       expect(tf.test_util.requiredTestEntry(out, 'baz/QuxModel').modelTopologyType)
           .toEqual(saveResult.modelArtifactsInfo.modelTopologyType);
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'baz/QuxModel'), 'modelTopologyBytes'))
           // CG305: modelTopologyBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'baz/QuxModel'), 'weightSpecsBytes'))
           // CG305: weightSpecsBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'baz/QuxModel'), 'weightDataBytes'))
           // CG305: weightDataBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
     }));

  it('Manager: List models: 2 results', runWithLock(async () => {
       // First, save a model.
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://QuxModel'), 0);
       const saveResult1 = await handler1.save(artifacts1);

       // Then, save the model under another path.
       const handler2 =
           tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://repeat/QuxModel'), 0);
       const saveResult2 = await handler2.save(artifacts1);

       // After successful saving, there should be two models.
       const out = await new BrowserLocalStorageManager().listModels();
       if (Object.keys(out).length !== 2) {
         console.log(JSON.stringify(out, null, 2));
       }
       expect(Object.keys(out).length).toEqual(2);
       expect(tf.test_util.requiredTestEntry(out, 'QuxModel').modelTopologyType)
           .toEqual(saveResult1.modelArtifactsInfo.modelTopologyType);
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'QuxModel'), 'modelTopologyBytes'))
           // CG305: modelTopologyBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'QuxModel'), 'weightSpecsBytes'))
           // CG305: weightSpecsBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'QuxModel'), 'weightDataBytes'))
           // CG305: weightDataBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult1.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
       expect(tf.test_util.requiredTestEntry(out, 'repeat/QuxModel').modelTopologyType)
           .toEqual(saveResult2.modelArtifactsInfo.modelTopologyType);
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'repeat/QuxModel'), 'modelTopologyBytes'))
           // CG305: modelTopologyBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo.modelTopologyBytes, 'modelTopologyBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'repeat/QuxModel'), 'weightSpecsBytes'))
           // CG305: weightSpecsBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo.weightSpecsBytes, 'weightSpecsBytes'));
       expect(requiredTestProperty(tf.test_util.requiredTestEntry(out, 'repeat/QuxModel'), 'weightDataBytes'))
           // CG305: weightDataBytes is optional in the public IO contract;
           // requiredTestValue rejects its absence before the assertion.
           //@cg-expect-error
           .toEqual(requiredTestValue(saveResult2.modelArtifactsInfo.weightDataBytes, 'weightDataBytes'));
     }));

  it('Manager: Successful deleteModel', runWithLock(async () => {
       // First, save a model.
       const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://QuxModel'), 0);
       await handler1.save(artifacts1);

       // Then, save the model under another path.
       const handler2 =
           tf.test_util.requiredTestElement(tf.io.getSaveHandlers('localstorage://repeat/QuxModel'), 0);
       await handler2.save(artifacts1);

       // After successful saving, delete the first save, and then
       // `listModel` should give only one result.
       const manager = new BrowserLocalStorageManager();
       await manager.removeModel('QuxModel');
       const out = await manager.listModels();
       expect(Object.keys(out)).toEqual(['repeat/QuxModel']);
     }));
});
