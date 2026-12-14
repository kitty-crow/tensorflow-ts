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

import * as tf from '@tensorflow/tfjs';

import * as tfn from '../index';

// We still need node-fetch so that we can mock the core
// tf.env().platform.fetch call and return a valid response.
// tslint:disable-next-line:no-require-imports
// CG305: The Node fetch implementation is required through CommonJS to create a compatible mock Response.
//@cg-expect-error
const fetch = require('node-fetch');

import {OCTET_STREAM_MIME_TYPE as OCTET_STREAM_TYPE, JSON_TYPE} from '@tensorflow/tfjs-core/dist/io/http';

// Test data;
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

function fakeWeightFileContentType(path: string): string {
  if (path.endsWith('model.json')) {
    return JSON_TYPE;
  }
  if (path.endsWith('weightfile0') || path.endsWith('weightfile1')) {
    return OCTET_STREAM_TYPE;
  }
  return '';
}

describe('nodeHTTPRequest-load', () => {
  it('classifies supported fixture paths and rejects other suffixes', () => {
    expect(fakeWeightFileContentType('/model.json')).toBe(JSON_TYPE);
    expect(fakeWeightFileContentType('/weightfile0')).toBe(OCTET_STREAM_TYPE);
    expect(fakeWeightFileContentType('/weightfile1')).toBe(OCTET_STREAM_TYPE);
    expect(fakeWeightFileContentType('/weightfile2')).toBe('');
  });
  let requestInits: RequestInit[];
  const setupFakeWeightFiles = (fileBufferMap: {
    [filename: string]: string|Float32Array|Int32Array|ArrayBuffer|Uint8Array|
    Uint16Array
  }) => {
    spyOn(tf.env().platform, 'fetch')
        .and.callFake((path: string, init: RequestInit) => {
          return new Promise((resolve, reject) => {
            const contentType = fakeWeightFileContentType(path);
            if (contentType === '') {
              reject(new Error(`Invalid path: ${path}`));
            }
            requestInits.push(init);
            // CG305: The CommonJS mock Response constructor is not typed by this import.
            //@cg-expect-error
            resolve(new fetch.Response(
                // CG305: The fixture lookup intentionally permits a missing body, preserving node-fetch Response semantics.
                //@cg-expect-error
                fileBufferMap[path],
                {'headers': {'Content-Type': contentType}}));
          });
        });
  };

  beforeEach(() => {
    requestInits = [];
  });

  it('Constructor', () => {
    const handler = tfn.io.nodeHTTPRequest('./foo_model.json');
    expect(handler == null).toEqual(false);
    // CG305: The constructor test verifies presence of the optional IOHandler load hook.
    //@cg-expect-error
    expect(typeof handler.load).toEqual('function');
    // CG305: The constructor test verifies presence of the optional IOHandler save hook.
    //@cg-expect-error
    expect(typeof handler.save).toEqual('function');
  });

  it('Load through NodeHTTPRequest object', async () => {
    const weightManifest1: tf.io.WeightsManifestConfig = [{
      paths: ['weightfile0'],
      weights: [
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
      ]
    }];
    const trainingConfig1: tf.io.TrainingConfig = {
      loss: 'categorical_crossentropy',
      metrics: ['accuracy'],
      optimizer_config: {class_name: 'SGD', config: {learningRate: 0.1}}
    };
    const floatData = new Float32Array([1, 3, 3, 7]);
    setupFakeWeightFiles({
      'http://localhost/model.json': JSON.stringify({
        modelTopology: modelTopology1,
        weightsManifest: weightManifest1,
        trainingConfig: trainingConfig1
      }),
      'http://localhost/weightfile0': floatData,
    });

    const handler = tfn.io.nodeHTTPRequest(
        'http://localhost/model.json',
        {credentials: 'include', cache: 'no-cache'});
    // The Node HTTP factory always supplies the loading capability.
    const load = tf.util.requiredProperty(handler, 'load',
        () => new Error('Expected the HTTP handler to implement load().'));
    const modelArtifacts = await load.bind(handler)();
    expect(tf.test_util.requiredTestProperty(modelArtifacts, 'modelTopology')).toEqual(modelTopology1);
    expect(tf.test_util.requiredTestProperty(modelArtifacts, 'weightSpecs')).toEqual(tf.test_util.requiredTestElement(weightManifest1, 0).weights);
    expect(tf.test_util.requiredTestProperty(modelArtifacts, 'trainingConfig')).toEqual(trainingConfig1);
    expect(new Float32Array(tf.io.CompositeArrayBuffer.join(
      tf.test_util.requiredTestProperty(modelArtifacts, 'weightData')))).toEqual(floatData);

    expect(requestInits).toEqual([
      {credentials: 'include', cache: 'no-cache'},
      {credentials: 'include', cache: 'no-cache'}
    ]);
  });

  it('Load through registered handler', async () => {
    const weightManifest1: tf.io.WeightsManifestConfig = [{
      paths: ['weightfile0'],
      weights: [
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
      ]
    }];
    const floatData = new Float32Array([1, 3, 3, 7]);
    setupFakeWeightFiles({
      'https://localhost/model.json': JSON.stringify(
          {modelTopology: modelTopology1, weightsManifest: weightManifest1}),
      'https://localhost/weightfile0': floatData,
    });

    const model = await tf.loadLayersModel('https://localhost/model.json');
    expect(model.inputs.length).toEqual(1);
    expect(tf.test_util.requiredTestElement(model.inputs, 0).shape).toEqual([null, 3]);
    expect(model.outputs.length).toEqual(1);
    expect(tf.test_util.requiredTestElement(model.outputs, 0).shape).toEqual([null, 1]);
  });
});
