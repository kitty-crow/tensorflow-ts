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
import * as fs from 'fs';
import * as path from 'path';
import * as rimraf from 'rimraf';
import {promisify} from 'util';

import * as tfn from '../index';

import {NodeFileSystem, nodeFileSystemRouter, parseDiskModelJSON, parseDiskWeightManifest} from './file_system';

describe('File system IOHandler', () => {
  const mkdtemp = promisify(fs.mkdtemp);
  const readFile = promisify(fs.readFile);
  const writeFile = promisify(fs.writeFile);
  const rimrafPromise = promisify(rimraf);

  const modelTopology1: {} = {
    'class_name': 'Sequential',
    'keras_version': '2.1.6',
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

  let testDir: string;
  beforeEach(async () => {
    testDir = await mkdtemp('tfjs_node_fs_test');
  });

  afterEach(async () => {
    await rimrafPromise(testDir);
  });


  it('rejects binary topology before writing model and weight files', async () => {
    const handler = new NodeFileSystem(testDir);
    expect(await tf.test_util.rejectedErrorMessage(handler.save({
      modelTopology: new ArrayBuffer(1),
      weightSpecs: weightSpecs1,
      weightData: weightData1
    }))).toMatch(/does not support saving model topology/);
    expect(fs.readdirSync(testDir)).toEqual([]);
  });

  it('save succeeds with newly created directory', async () => {
    const t0 = new Date();
    const dir = path.join(testDir, 'save-destination');
    const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(`file://${dir}`), 0);

    const saveResult = await handler.save({
      modelTopology: modelTopology1,
      weightSpecs: weightSpecs1,
      weightData: weightData1,
    });

    expect(saveResult.modelArtifactsInfo.dateSaved.getTime())
      .toBeGreaterThanOrEqual(t0.getTime());
    expect(saveResult.modelArtifactsInfo.modelTopologyType)
      .toEqual('JSON');

    const modelJSONPath = path.join(dir, 'model.json');
    const weightsBinPath = path.join(dir, 'weights.bin');
    expect(tf.test_util.parseTestJsonObject(await readFile(modelJSONPath, 'utf8')))
        .toEqual(jasmine.objectContaining({
          modelTopology: modelTopology1,
          weightsManifest: [jasmine.objectContaining({
            paths: ['weights.bin'], weights: weightSpecs1
          })]
        }));

    const weightData = new Uint8Array(await readFile(weightsBinPath));
    expect(weightData.length).toEqual(16);
    weightData.forEach(value => expect(value).toEqual(0));
  });

  it('saves multiple weight data shards in order', async () => {
    const handler = new NodeFileSystem(testDir);
    const first = new Float32Array([1, 2, 3]);
    const second = new Float32Array([4]);
    await handler.save({
      modelTopology: modelTopology1,
      weightSpecs: weightSpecs1,
      weightData: [first.buffer, second.buffer],
    });
    const data = await readFile(path.join(testDir, 'weights.bin'));
    expect(Array.from(data)).toEqual(
        Array.from(new Uint8Array(new Float32Array([1, 2, 3, 4]).buffer)));
  });

  it('save fails if path exists as a file', async () => {
    const dir = path.join(testDir, 'save-destination');
    // Create a file at the locatin.
    await writeFile(dir, 'foo');
    const handler = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(`file://${dir}`), 0);
    expect(await tf.test_util.rejectedErrorMessage(handler.save({
      modelTopology: modelTopology1,
      weightSpecs: weightSpecs1,
      weightData: weightData1,
    }))).toMatch(/.*exists as a file.*directory.*/);
  });

  it('save-load round trip: one weight file', async () => {
    const handler1 = tf.test_util.requiredTestElement(tf.io.getSaveHandlers(`file://${testDir}`), 0);
    await handler1.save({
      modelTopology: modelTopology1,
      weightSpecs: weightSpecs1,
      weightData: weightData1,
      trainingConfig: trainingConfig1,
    });
    const modelJSONPath = path.join(testDir, 'model.json');
    const handler2 = tf.test_util.requiredTestElement(tf.io.getLoadHandlers(`file://${modelJSONPath}`), 0);
    const modelArtifacts = await handler2.load();
    expect(tf.test_util.requiredTestProperty(modelArtifacts, 'modelTopology')).toEqual(modelTopology1);
    expect(tf.test_util.requiredTestProperty(modelArtifacts, 'weightSpecs')).toEqual(weightSpecs1);
    expect(tf.test_util.requiredTestProperty(modelArtifacts, 'trainingConfig')).toEqual(trainingConfig1);
    expect(new Float32Array(tf.io.CompositeArrayBuffer.join(
      tf.test_util.requiredTestProperty(modelArtifacts, 'weightData'))))
        .toEqual(new Float32Array([0, 0, 0, 0]));
  });

  describe('load json model', () => {
    it('load: two weight files', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];
      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest,
      };

      // Write model.json file.
      const modelJSONPath = path.join(testDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

      // Write the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');
      const weightsData2 = Buffer.from(new Float32Array([-7.7]).buffer);
      await writeFile(
          path.join(testDir, 'weights.2.bin'), weightsData2, 'binary');

      // Load the artifacts consisting of a model.json and two binary weight
      // files.
      const handler = tf.test_util.requiredTestElement(tf.io.getLoadHandlers(`file://${modelJSONPath}`), 0);
      const modelArtifacts = await handler.load();
      expect(tf.test_util.requiredTestProperty(modelArtifacts, 'modelTopology')).toEqual(modelTopology1);
      expect(tf.test_util.requiredTestProperty(modelArtifacts, 'weightSpecs')).toEqual([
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
      ]);
      tf.test_util.expectArraysClose(
        new Float32Array(tf.io.CompositeArrayBuffer.join(
          tf.test_util.requiredTestProperty(modelArtifacts, 'weightData'))),
        new Float32Array([-1.1, -3.3, -3.3, -7.7]));
    });

    it('loading from nonexistent model.json path fails', async () => {
      const handler =
          tf.test_util.requiredTestElement(tf.io.getLoadHandlers(`file://${testDir}/foo/model.json`), 0);
      expect(await tf.test_util.rejectedErrorMessage(handler.load())).toMatch(/model\.json.*does not exist.*loading failed/);
    });

    it('loading from missing weights path fails', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];
      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest,
      };

      // Write model.json file.
      const modelJSONPath = path.join(testDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

      // Write only first of the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');

      // Load the artifacts consisting of a model.json and two binary weight
      // files.
      const handler = tf.test_util.requiredTestElement(tf.io.getLoadHandlers(`file://${modelJSONPath}`), 0);
      expect(await tf.test_util.rejectedErrorMessage(handler.load())).toMatch(/Weight file .*weights\.2\.bin does not exist/);
    });
  });

  describe('load binary model', () => {
    it('load: two weight files', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];

      // Write model.pb file.
      const modelPath = path.join(testDir, 'model.pb');
      const modelData = Buffer.from(new Uint8Array([1, 2, 3]).buffer);
      await writeFile(modelPath, modelData, 'binary');

      // Write manifest.json file
      const modelManifestJSONPath = path.join(testDir, 'manifest.json');
      await writeFile(
          modelManifestJSONPath, JSON.stringify(weightsManifest), 'utf8');

      // Write the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');
      const weightsData2 = Buffer.from(new Float32Array([-7.7]).buffer);
      await writeFile(
          path.join(testDir, 'weights.2.bin'), weightsData2, 'binary');

      // Load the artifacts consisting of a model.pb, manifest.json and two
      // binary weight files.
      const handler =
          new NodeFileSystem([`${modelPath}`, `${modelManifestJSONPath}`]);
      const modelArtifacts = await handler.load();
      const topology = tf.test_util.requiredTestProperty(modelArtifacts, 'modelTopology');
      if (!(topology instanceof ArrayBuffer)) {
        throw new Error('Expected binary model topology');
      }
      tf.test_util.expectArraysClose(
        new Uint8Array(topology),
        new Uint8Array(modelData));
      expect(tf.test_util.requiredTestProperty(modelArtifacts, 'weightSpecs')).toEqual([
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
      ]);
      tf.test_util.expectArraysClose(
        new Float32Array(tf.io.CompositeArrayBuffer.join(
          tf.test_util.requiredTestProperty(modelArtifacts, 'weightData'))),
        new Float32Array([-1.1, -3.3, -3.3, -7.7]));
    });

    it('path length does not equal 2 fails', () => {
      expect(() => new NodeFileSystem([`${testDir}/foo/model.pb`]))
          .toThrowError(
              /file paths must have a length of 2.*actual length is 1.*/);
    });

    it('loading from nonexistent model.json path fails', async () => {
      const handler = new NodeFileSystem(
          [`${testDir}/foo/model.pb`, `${testDir}/foo/manifest.json`]);
      expect(await tf.test_util.rejectedErrorMessage(handler.load())).toMatch(/model\.pb.*does not exist.*loading failed/);
    });

    it('loading from missing weights path fails', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];

      const modelPath = path.join(testDir, 'model.pb');
      const modelData = Buffer.from(new Uint8Array([1, 2, 3]).buffer);
      await writeFile(modelPath, modelData, 'binary');

      // Write manifest.json file
      const modelManifestJSONPath = path.join(testDir, 'manifest.json');
      await writeFile(
          modelManifestJSONPath, JSON.stringify(weightsManifest), 'utf8');

      // Write only first of the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');

      // Load the artifacts consisting of a model.json and two binary weight
      // files.
      const handler =
          new NodeFileSystem([`${modelPath}`, `${modelManifestJSONPath}`]);
      expect(await tf.test_util.rejectedErrorMessage(handler.load())).toMatch(/Weight file .*weights\.2\.bin does not exist/);
    });
  });

  it('Exported file-system handler class exists', () => {
    const handler = tfn.io.fileSystem(testDir);
    expect(typeof handler.save).toEqual('function');
    expect(typeof handler.load).toEqual('function');
  });

  it('Save and load model with loss and optimizer', async () => {
    const model = tf.sequential();
    model.add(tf.layers.dense(
        {units: 1, kernelInitializer: 'zeros', inputShape: [1]}));
    model.compile({loss: 'meanSquaredError', optimizer: tf.train.adam(2.5e-2)});

    const xs = tf.tensor2d([1, 2, 3, 4], [4, 1]);
    const ys = tf.tensor2d([-1, -3, -5, -7], [4, 1]);
    await model.fit(xs, ys, {epochs: 2, shuffle: false, verbose: 0});

    const saveURL = `file://${testDir}`;
    const loadURL = `file://${testDir}/model.json`;

    await model.save(saveURL, {includeOptimizer: true});
    const model2 = await tf.loadLayersModel(loadURL);
    const optimizerConfig = model2.optimizer.getConfig();
    expect(model2.optimizer.getClassName()).toEqual('Adam');
    expect(tf.test_util.requiredTestEntry(optimizerConfig, 'learningRate'))
        .toEqual(2.5e-2);

    // Test that model2 can be trained immediately, without a compile() call
    // due to the loaded optimizer and loss information.
    const history2 =
        await model2.fit(xs, ys, {epochs: 2, shuffle: false, verbose: 0});
    // The final loss value from training the model twice, 2 epochs
    // at a time, should be equal to the final loss of training the
    // model only once with 4 epochs.
    const loss = tf.test_util.requiredTestElement(tf.test_util.requiredTestEntry(history2.history, 'loss'), 1);
    if (typeof loss !== 'number') {
      throw new Error('Expected numeric loss');
    }
    expect(loss).toBeCloseTo(18.603);
  });

  it('Save and load model with user-defined metadata', async () => {
    const model = tf.sequential();
    model.add(tf.layers.dense({units: 3, inputShape: [4]}));
    model.setUserDefinedMetadata(
        {'outputLabels': ['Label1', 'Label2', 'Label3']});

    const saveURL = `file://${testDir}`;
    const loadURL = `file://${testDir}/model.json`;

    await model.save(saveURL);
    const model2 = await tf.loadLayersModel(loadURL);
    expect(model2.getUserDefinedMetadata()).toEqual({
      'outputLabels': ['Label1', 'Label2', 'Label3']
    });
  });

  it('Compile, save with includeOptimizer: true, load and fit model',
     async () => {
       const model = tf.sequential();
       model.add(tf.layers.dense({units: 3, inputShape: [4]}));
       model.compile(
           {optimizer: 'sgd', loss: 'meanSquaredError', metrics: ['accuracy']});

       const saveURL = `file://${testDir}`;
       const loadURL = `file://${testDir}/model.json`;

       await model.save(saveURL, {includeOptimizer: true});
       const model2 = await tf.loadLayersModel(loadURL);
       expect(() => model2.fit(tf.zeros([1, 4]), tf.zeros([1, 3])))
           .not.toThrow();
     });

  describe('nodeFileSystemRouter', () => {
    it('should handle single path', () => {
      expect(nodeFileSystemRouter('file://model.json')).toBeDefined();
    });

    it('should handle multiple paths', () => {
      expect(nodeFileSystemRouter([
        'file://model.json', 'file://weights.json'
      ])).toBeDefined();
    });

    it('should return null for non file path', () => {
      expect(nodeFileSystemRouter('http://model.json')).toBeNull();
    });

    it('should return null for multiple paths with mismatched scheme', () => {
      expect(nodeFileSystemRouter([
        'file://model.json', 'http://weights.json'
      ])).toBeNull();
    });
  });
});


describe('disk model transport validation', () => {
  it('preserves topology-only and weights-only JSON, including optional metadata', () => {
    const topology: {modelTopology: {name: string}, convertedBy: null} =
        {modelTopology: {name: 'fixture'}, convertedBy: null};
    expect<object>(parseDiskModelJSON(JSON.stringify(topology))).toEqual(topology);
    const weights: {weightsManifest: tf.io.WeightsManifestConfig} =
        {weightsManifest: [{paths: ['weights.bin'], weights: [
      {name: 'x', shape: [1], dtype: 'float32', quantization: {dtype: 'float16'}}
    ]}]};
    expect<object>(parseDiskModelJSON(JSON.stringify(weights))).toEqual(weights);
    expect(parseDiskWeightManifest(JSON.stringify(weights.weightsManifest))).toEqual(weights.weightsManifest);
  });
  it('rejects invalid transport fields without reading shard files', () => {
    expect(() => parseDiskModelJSON('null')).toThrowError(TypeError);
    expect(() => parseDiskModelJSON('{"weightsManifest":[{"paths":[1],"weights":[]}]}')).toThrowError(TypeError);
    expect(() => parseDiskWeightManifest('[{"paths":["a"],"weights":[{"name":"x","shape":["1"],"dtype":"float32"}]}]')).toThrowError(TypeError);
    expect(() => parseDiskWeightManifest('{')).toThrowError(SyntaxError);
  });
});
