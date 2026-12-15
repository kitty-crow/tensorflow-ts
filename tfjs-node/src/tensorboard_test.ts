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

import {HistogramPluginData, SummaryMetadata} from './proto/api_pb';
import * as tf from '@tensorflow/tfjs';
import {scalar, tensor1d} from '@tensorflow/tfjs';
import * as fs from 'fs';
import * as path from 'path';
import {promisify} from 'util';

import * as tfn from './index';

// tslint:disable-next-line:no-require-imports
// CG305: Rimraf is loaded through its legacy CommonJS runtime interface.
//@cg-expect-error
const rimraf = require('rimraf');
// tslint:disable-next-line:no-require-imports
// CG305: The tmp fixture dependency exposes a legacy CommonJS interface.
//@cg-expect-error
const tmp = require('tmp');

const rimrafPromise = promisify(rimraf);

describe('histogram summary protobuf contract', () => {
  it('round trips the plugin content, description and default display name', () => {
    const content = new HistogramPluginData().setVersion(0);
    const plugin = new SummaryMetadata.PluginData()
        .setPluginName('histograms').setContent(content.serializeBinary());
    const summary = new SummaryMetadata().setPluginData(plugin)
        .setDisplayName(null).setSummaryDescription('bucket description');
    const decoded = SummaryMetadata.deserializeBinary(summary.serializeBinary());
    const decodedPlugin = decoded.getPluginData() ?? null;
    if (decodedPlugin == null) {
      throw new Error('Missing histogram plugin metadata');
    }
    expect(decodedPlugin.getPluginName()).toBe('histograms');
    expect(HistogramPluginData.deserializeBinary(decodedPlugin.getContent_asU8()).getVersion()).toBe(0);
    expect(decoded.getDisplayName()).toBe('');
    expect(decoded.getSummaryDescription()).toBe('bucket description');
  });
});

describe('tensorboard', () => {
  let tmpLogDir: string;

  beforeEach(() => {
    // CG305: The external tmp API supplies the temporary directory name.
    //@cg-expect-error
    tmpLogDir = tmp.dirSync().name;
  });

  afterEach(async () => {
    if (tmpLogDir != null) {
      // CG305: The promisified legacy rimraf callback must finish deleting the test directory before teardown.
      //@cg-expect-error
      await rimrafPromise(tmpLogDir);
    }
  });

  describe('SummaryFileWriter', () => {
    it('empty logdir leads to error', () => {
      expect(() => tfn.node.summaryFileWriter('')).toThrowError(/empty string/);
    });
  });

  describe('SummaryFileWriter cache', () => {
    it('does not confuse an inherited object key with a writer', () => {
      const originalDirectory = process.cwd();
      try {
        process.chdir(tmpLogDir);
        const writer = tfn.node.summaryFileWriter('constructor');
        expect(writer).toBe(tfn.node.summaryFileWriter('constructor'));
        writer.scalar('foo', 42, 0);
        writer.flush();
        expect(fs.readdirSync(path.join(tmpLogDir, 'constructor')).length)
            .toBeGreaterThan(0);
      } finally {
        process.chdir(originalDirectory);
      }
    });
  });

  describe('SummaryFileWriter.scalar', () => {
    it('Create summaryFileWriter and write scalar', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      writer.scalar('foo', 42, 0);
      writer.flush();

      // Currently, we only verify that the file exists and the size
      // increases in a sensible way as we write more scalars to it.
      // The difficulty is in reading the protobuf contents of the event
      // file in JavaScript/TypeScript.
      const fileNames = fs.readdirSync(tmpLogDir);
      expect(fileNames.length).toEqual(1);
      const eventFilePath = path.join(tmpLogDir, tf.test_util.requiredTestElement(fileNames, 0));
      const fileSize0 = fs.statSync(eventFilePath).size;

      writer.scalar('foo', 43, 1);
      writer.flush();
      const fileSize1 = fs.statSync(eventFilePath).size;
      const incrementPerScalar = fileSize1 - fileSize0;
      expect(incrementPerScalar).toBeGreaterThan(0);

      writer.scalar('foo', 44, 2);
      writer.scalar('foo', 45, 3);
      writer.flush();
      const fileSize2 = fs.statSync(eventFilePath).size;
      expect(fileSize2 - fileSize1).toEqual(2 * incrementPerScalar);
    });

    it('Writing tf.Scalar works', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      writer.scalar('foo', scalar(42), 0);
      writer.flush();

      // Currently, we only verify that the file exists and the size
      // increases in a sensible way as we write more scalars to it.
      // The difficulty is in reading the protobuf contents of the event
      // file in JavaScript/TypeScript.
      const fileNames = fs.readdirSync(tmpLogDir);
      expect(fileNames.length).toEqual(1);
    });

    it('Writing tf.Scalar no memory leak', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      const beforeNumTFTensors = writer.backend.getNumOfTFTensors();
      const value = scalar(42);
      writer.scalar('foo', value, 0);
      writer.flush();
      value.dispose();
      expect(writer.backend.getNumOfTFTensors()).toBe(beforeNumTFTensors);
    });

    it('No crosstalk between two summary writers', () => {
      const logDir1 = path.join(tmpLogDir, '1');
      const writer1 = tfn.node.summaryFileWriter(logDir1);
      writer1.scalar('foo', 42, 0);
      writer1.flush();

      const logDir2 = path.join(tmpLogDir, '2');
      const writer2 = tfn.node.summaryFileWriter(logDir2);
      writer2.scalar('foo', 1.337, 0);
      writer2.flush();

      // Currently, we only verify that the file exists and the size
      // increases in a sensible way as we write more scalars to it.
      // The difficulty is in reading the protobuf contents of the event
      // file in JavaScript/TypeScript.
      let fileNames = fs.readdirSync(logDir1);
      expect(fileNames.length).toEqual(1);
      const eventFilePath1 = path.join(logDir1, tf.test_util.requiredTestElement(fileNames, 0));
      const fileSize1Num0 = fs.statSync(eventFilePath1).size;

      fileNames = fs.readdirSync(logDir2);
      expect(fileNames.length).toEqual(1);
      const eventFilePath2 = path.join(logDir2, tf.test_util.requiredTestElement(fileNames, 0));
      const fileSize2Num0 = fs.statSync(eventFilePath2).size;
      expect(fileSize2Num0).toBeGreaterThan(0);

      writer1.scalar('foo', 43, 1);
      writer1.flush();
      const fileSize1Num1 = fs.statSync(eventFilePath1).size;
      const incrementPerScalar = fileSize1Num1 - fileSize1Num0;
      expect(incrementPerScalar).toBeGreaterThan(0);

      writer1.scalar('foo', 44, 2);
      writer1.scalar('foo', 45, 3);
      writer1.flush();
      const fileSize1Num2 = fs.statSync(eventFilePath1).size;
      expect(fileSize1Num2 - fileSize1Num1).toEqual(2 * incrementPerScalar);

      const fileSize2Num1 = fs.statSync(eventFilePath2).size;
      expect(fileSize2Num1).toEqual(fileSize2Num0);

      writer2.scalar('foo', 1.336, 1);
      writer2.scalar('foo', 1.335, 2);
      writer2.flush();

      const fileSize1Num3 = fs.statSync(eventFilePath1).size;
      expect(fileSize1Num3).toEqual(fileSize1Num2);
      const fileSize2Num2 = fs.statSync(eventFilePath2).size;
      expect(fileSize2Num2 - fileSize2Num1).toEqual(2 * incrementPerScalar);
    });

    it('Writing into existing directory works', () => {
      fs.mkdirSync(tmpLogDir, {recursive: true});
      const writer = tfn.node.summaryFileWriter(path.join(tmpLogDir, '22'));
      writer.scalar('foo', 42, 0);
      writer.flush();

      const fileNames = fs.readdirSync(tmpLogDir);
      expect(fileNames.length).toEqual(1);
    });
  });

  describe('SummaryFileWriter.histogram', () => {
    it('Create summaryFileWriter and write tensor', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      writer.histogram('foo', tensor1d([1, 2, 3, 4, 5], 'int32'), 0, 5);
      writer.flush();

      // Currently, we only verify that the file exists and the size
      // increases in a sensible way as we write more histograms to it.
      // The difficulty is in reading the protobuf contents of the event
      // file in JavaScript/TypeScript.
      const fileNames = fs.readdirSync(tmpLogDir);
      expect(fileNames.length).toEqual(1);
      const eventFilePath = path.join(tmpLogDir, tf.test_util.requiredTestElement(fileNames, 0));
      const fileSize0 = fs.statSync(eventFilePath).size;

      writer.histogram('foo', tensor1d([1, 1, 1, 1, 1], 'int32'), 1, 5);
      writer.flush();
      const fileSize1 = fs.statSync(eventFilePath).size;
      const incrementPerScalar = fileSize1 - fileSize0;
      expect(incrementPerScalar).toBeGreaterThan(0);

      writer.histogram('foo', tensor1d([2, 2, 2, 2, 2], 'int32'), 2, 5);
      writer.histogram('foo', tensor1d([3, 3, 3, 3, 3], 'int32'), 3, 5);
      writer.flush();
      const fileSize2 = fs.statSync(eventFilePath).size;
      expect(fileSize2 - fileSize1).toEqual(2 * incrementPerScalar);
    });

    it('preserves omitted bucket defaults and rejects invalid nonempty counts', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      const before = writer.backend.getNumOfTFTensors();
      const data = tensor1d([1, 2, 3, 4, 5], 'int32');
      const empty = tensor1d([], 'int32');
      try {
        writer.histogram('default', data, 0);
        writer.histogram('explicit', data, 1, 30, 'description');
        expect(() => writer.histogram('invalid', data, 2, 0))
            .toThrowError('Expected bucket count to be a strictly positive integer, but it was 0');
        expect(() => writer.histogram('invalid', data, 2, 1.5))
            .toThrowError('Expected bucket count to be a strictly positive integer, but it was 1.5');
        // The empty-data fast path intentionally precedes bucket validation.
        writer.histogram('empty', empty, 3, 0);
        writer.flush();
      } finally {
        data.dispose();
        empty.dispose();
      }
      expect(writer.backend.getNumOfTFTensors()).toBe(before);
    });

    it('summaryFileWriter no memory leak', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      const beforeNumTFTensors = writer.backend.getNumOfTFTensors();
      const value = tensor1d([1, 2, 3, 4, 5], 'int32');
      writer.histogram('foo', value, 0, 5);
      writer.flush();
      value.dispose();
      expect(writer.backend.getNumOfTFTensors()).toBe(beforeNumTFTensors);
    });
    it('Can create multiple normal distribution', () => {
      const writer = tfn.node.summaryFileWriter(tmpLogDir);
      tf.tidy(() => {
        for (let i = 0; i < 10; ++i) {
          const normal = tf.randomNormal([1000]).add(i / 10);
          writer.histogram(
              'random normal', normal, i, 5,
              'This is a *test* of **Markdown**');
        }
        writer.flush();
      });
    });
  });
});

describe('tensorBoard callback', () => {
  let tmpLogDir: string;

  beforeEach(() => {
    // CG305: The external tmp API supplies the callback fixture directory.
    //@cg-expect-error
    tmpLogDir = tmp.dirSync().name;
  });

  afterEach(async () => {
    if (tmpLogDir != null) {
      // CG305: Teardown waits for the legacy cleanup callback to finish.
      //@cg-expect-error
      await rimrafPromise(tmpLogDir);
    }
  });

  function createModelForTest(): tfn.LayersModel {
    const model = tfn.sequential();
    model.add(
        tfn.layers.dense({units: 5, activation: 'relu', inputShape: [10]}));
    model.add(tfn.layers.dense({units: 1}));
    model.compile(
        {loss: 'meanSquaredError', optimizer: 'sgd', metrics: ['MAE']});
    return model;
  }

  it('fit(): default epoch updateFreq, with validation', async () => {
    const model = createModelForTest();
    const xs = tfn.randomUniform([100, 10]);
    const ys = tfn.randomUniform([100, 1]);
    const valXs = tfn.randomUniform([10, 10]);
    const valYs = tfn.randomUniform([10, 1]);

    // Warm-up training.
    await model.fit(xs, ys, {
      epochs: 1,
      verbose: 0,
      validationData: [valXs, valYs],
      callbacks: tfn.node.tensorBoard(tmpLogDir)
    });

    // Get the initial size of the file.
    // Verify the content of the train and val sub-logdirs.
    const subDirs = fs.readdirSync(tmpLogDir);
    expect(subDirs).toContain('train');
    expect(subDirs).toContain('val');

    const trainLogDir = path.join(tmpLogDir, 'train');
    const trainFiles = fs.readdirSync(trainLogDir);
    const trainFileSize0 =
        fs.statSync(path.join(trainLogDir, tf.test_util.requiredTestElement(trainFiles, 0))).size;
    expect(trainFileSize0).toBeGreaterThan(0);
    const valLogDir = path.join(tmpLogDir, 'val');
    const valFiles = fs.readdirSync(valLogDir);
    const valFileSize0 = fs.statSync(path.join(valLogDir, tf.test_util.requiredTestElement(valFiles, 0))).size;
    expect(valFileSize0).toBeGreaterThan(0);
    // With updateFreq === epoch, the train and val subset should have generated
    // the same amount of logs.
    expect(valFileSize0).toEqual(trainFileSize0);

    // Actual training run.
    const history = await model.fit(xs, ys, {
      epochs: 3,
      verbose: 0,
      validationData: [valXs, valYs],
      callbacks: tfn.node.tensorBoard(tmpLogDir)
    });
    expect(tf.test_util.requiredTestEntry(history.history, 'loss').length).toEqual(3);
    expect(tf.test_util.requiredTestEntry(history.history, 'val_loss').length).toEqual(3);
    expect(tf.test_util.requiredTestEntry(history.history, 'MAE').length).toEqual(3);
    expect(tf.test_util.requiredTestEntry(history.history, 'val_MAE').length).toEqual(3);

    const trainFileSize1 =
        fs.statSync(path.join(trainLogDir, tf.test_util.requiredTestElement(trainFiles, 0))).size;
    const valFileSize1 = fs.statSync(path.join(valLogDir, tf.test_util.requiredTestElement(valFiles, 0))).size;
    // We currently only assert that new content has been written to the log
    // file.
    expect(trainFileSize1).toBeGreaterThan(trainFileSize0);
    expect(valFileSize1).toBeGreaterThan(valFileSize0);
    // With updateFreq === epoch, the train and val subset should have generated
    // the same amount of logs.
    expect(valFileSize1).toEqual(trainFileSize1);
  });

  it('fit(): batch updateFreq, with validation', async () => {
    const model = createModelForTest();
    const xs = tfn.randomUniform([100, 10]);
    const ys = tfn.randomUniform([100, 1]);
    const valXs = tfn.randomUniform([10, 10]);
    const valYs = tfn.randomUniform([10, 1]);

    // Warm-up training.
    await model.fit(xs, ys, {
      epochs: 1,
      verbose: 0,
      validationData: [valXs, valYs],
      // Use batch updateFreq here.
      callbacks: tfn.node.tensorBoard(tmpLogDir, {updateFreq: 'batch'})
    });

    // Get the initial size of the file.
    // Verify the content of the train and val sub-logdirs.
    const subDirs = fs.readdirSync(tmpLogDir);
    expect(subDirs).toContain('train');
    expect(subDirs).toContain('val');

    const trainLogDir = path.join(tmpLogDir, 'train');
    const trainFiles = fs.readdirSync(trainLogDir);
    const trainFileSize0 =
        fs.statSync(path.join(trainLogDir, tf.test_util.requiredTestElement(trainFiles, 0))).size;
    expect(trainFileSize0).toBeGreaterThan(0);
    const valLogDir = path.join(tmpLogDir, 'val');
    const valFiles = fs.readdirSync(valLogDir);
    const valFileSize0 = fs.statSync(path.join(valLogDir, tf.test_util.requiredTestElement(valFiles, 0))).size;
    expect(valFileSize0).toBeGreaterThan(0);
    // The train subset should have generated more logs than the val subset,
    // because the train subset gets logged every batch, while the val subset
    // gets logged every epoch.
    expect(trainFileSize0).toBeGreaterThan(valFileSize0);

    // Actual training run.
    const history = await model.fit(xs, ys, {
      epochs: 3,
      verbose: 0,
      validationData: [valXs, valYs],
      callbacks: tfn.node.tensorBoard(tmpLogDir)
    });
    expect(tf.test_util.requiredTestEntry(history.history, 'loss').length).toEqual(3);
    expect(tf.test_util.requiredTestEntry(history.history, 'val_loss').length).toEqual(3);
    expect(tf.test_util.requiredTestEntry(history.history, 'MAE').length).toEqual(3);
    expect(tf.test_util.requiredTestEntry(history.history, 'val_MAE').length).toEqual(3);

    const trainFileSize1 =
        fs.statSync(path.join(trainLogDir, tf.test_util.requiredTestElement(trainFiles, 0))).size;
    const valFileSize1 = fs.statSync(path.join(valLogDir, tf.test_util.requiredTestElement(valFiles, 0))).size;
    // We currently only assert that new content has been written to the log
    // file.
    expect(trainFileSize1).toBeGreaterThan(trainFileSize0);
    expect(valFileSize1).toBeGreaterThan(valFileSize0);
    // The train subset should have generated more logs than the val subset,
    // because the train subset gets logged every batch, while the val subset
    // gets logged every epoch.
    expect(trainFileSize1).toBeGreaterThan(valFileSize1);
  });

  it('fit(): batch updateFreq, with initialEpoch', async () => {
    const model = createModelForTest();
    const xs = tfn.randomUniform([100, 10]);
    const ys = tfn.randomUniform([100, 1]);
    const valXs = tfn.randomUniform([10, 10]);
    const valYs = tfn.randomUniform([10, 1]);

    // Warm-up training. Also ensures that `callback.trainWriter` and
    // `callback.valWriter` are created.
    await model.fit(xs, ys, {
      epochs: 2,
      validationData: [valXs, valYs],
      verbose: 0,
    });

    const callback = tfn.node.tensorBoard(tmpLogDir, {updateFreq: 'epoch'});
    // White-box fixture access retains the actual writer and scalar types.
    callback['ensureTrainWriterCreated']();
    callback['ensureValWriterCreated']();
    const trainWriterScalarSpy = spyOn(callback['trainWriter'], 'scalar');
    const valWriterScalarSpy = spyOn(callback['valWriter'], 'scalar');

    // Train for 2 more epochs, using initialEpoch and callback.
    await model.fit(xs, ys, {
      epochs: 4,
      initialEpoch: 2,
      validationData: [valXs, valYs],
      callbacks: [callback],
    });
    expect(trainWriterScalarSpy).toHaveBeenCalledTimes(4);
    // CG305: Jasmine exposes the raw scalar-spy argument tuples, whose optional arguments must be retained.
    //@cg-expect-error
    const trainCallArgs = trainWriterScalarSpy.calls.allArgs();
    // Assert that the epoch numbers used to log the epoch-end loss and metric
    // reflect initialEpoch.
    // CG305: The scalar-spy assertion checks the original optional step argument without supplying a default.
    //@cg-expect-error
    expect(trainCallArgs.map(([name, , step]) => ({name, step}))).toEqual([
        {name: 'epoch_loss', step: 3}, {name: 'epoch_MAE', step: 3},
        {name: 'epoch_loss', step: 4}, {name: 'epoch_MAE', step: 4}
      ]);
    expect(valWriterScalarSpy).toHaveBeenCalledTimes(4);
    // CG305: Jasmine exposes the validation scalar-spy argument tuples.
    //@cg-expect-error
    const valCallArgs = valWriterScalarSpy.calls.allArgs();
    // CG305: The validation spy must retain the actual logged step argument.
    //@cg-expect-error
    expect(valCallArgs.map(([name, , step]) => ({name, step}))).toEqual([
        {name: 'epoch_loss', step: 3}, {name: 'epoch_MAE', step: 3},
        {name: 'epoch_loss', step: 4}, {name: 'epoch_MAE', step: 4}
      ]);
  });

  it('fit(): histogramFreq 2, with validation', async () => {
    const model = createModelForTest();
    const xs = tfn.randomUniform([100, 10]);
    const ys = tfn.randomUniform([100, 1]);
    const valXs = tfn.randomUniform([10, 10]);
    const valYs = tfn.randomUniform([10, 1]);

    // Warm-up training.
    await model.fit(xs, ys, {
      epochs: 1,
      verbose: 0,
      validationData: [valXs, valYs],
      callbacks: tfn.node.tensorBoard(tmpLogDir, {histogramFreq: 2})
    });

    // Get the initial size of the file.
    // Verify the content of the train sub-logdir, where .
    const subDirs = fs.readdirSync(tmpLogDir);
    expect(subDirs).toContain('train');

    const trainLogDir = path.join(tmpLogDir, 'train');
    const trainFiles = fs.readdirSync(trainLogDir);
    const trainFileSize0 =
        fs.statSync(path.join(trainLogDir, tf.test_util.requiredTestElement(trainFiles, 0))).size;
    expect(trainFileSize0).toBeGreaterThan(0);

    // Actual training run.
    await model.fit(xs, ys, {
      epochs: 4,
      verbose: 0,
      validationData: [valXs, valYs],
      callbacks: tfn.node.tensorBoard(tmpLogDir, {histogramFreq: 2})
    });

    const trainFileSize1 =
        fs.statSync(path.join(trainLogDir, tf.test_util.requiredTestElement(trainFiles, 0))).size;

    // We currently only assert that new content has been written to the log
    // file.
    expect(trainFileSize1).toBeGreaterThan(trainFileSize0);
  });

  it('Invalid updateFreq value causes error', async () => {
    expect(() => tfn.node.tensorBoard(tmpLogDir, {
      // tslint:disable-next-line:no-any
      // CG305: This deliberately invalid updateFreq fixture bypasses the public union to exercise runtime validation.
      //@cg-expect-error
      updateFreq: 'foo' as any
    })).toThrowError(/Expected updateFreq/);
  });

  it('Invalid histogramFreq value causes error ', async () => {
    expect(() => tfn.node.tensorBoard(tmpLogDir, {
      histogramFreq: -1
    })).toThrowError(/Expected histogramFreq/);

    expect(() => tfn.node.tensorBoard(tmpLogDir, {
      histogramFreq: 1.3
    })).toThrowError(/Expected histogramFreq/);
  });
});
