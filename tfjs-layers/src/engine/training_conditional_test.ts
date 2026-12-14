/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import type {DenseLayerConfig} from '../keras_format/layers/core_serialization';
import type {SimpleRNNCellConfig} from '../keras_format/layers/recurrent_serialization';
import type {ConvLayerArgs} from '../layers/convolutional';
import type {LeakyReLULayerArgs, ELULayerArgs} from '../layers/advanced_activations';
import {Optimizer, Rank, Scalar, Tensor} from '@tensorflow/tfjs-core';
import {concatenate} from '../backend/tfjs_backend';
import {LayerVariable} from '../variables';
import {getInitializer, Identity, INITIALIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP, VarianceScaling} from '../initializers';
import {CONSTRAINT_IDENTIFIER_REGISTRY_SYMBOL_MAP, getConstraint} from '../constraints';
import {checkDataFormat, checkInterpolationFormat, checkPaddingMode, checkPoolMode, getScopedTensorName, getUniqueTensorName, nameScope} from '../common';
import {BaseLogger, CallbackConstructorRegistry, CustomCallback, History, standardizeCallbacks} from '../base_callbacks';
import {EarlyStopping} from '../callbacks';
import {Resizing} from '../layers/preprocessing/image_resizing';
import {RandomHeight} from '../layers/preprocessing/random_height';
import {RandomWidth} from '../layers/preprocessing/random_width';
import {randomResizeBounds, validateRandomResizeInterpolation} from './base_random_layer';
import {Shape} from '../keras_format/common';
import {getSourceInputs, InputSpec, SymbolicTensor} from './topology';
import {Input, InputLayer, InputLayerArgs} from './input_layer';
import {disposeTensorsInLogs, resolveScalarsInLogs, UnresolvedLogs} from '../logs';
import {analyzeEinsumString} from '../layers/nlp/einsum_dense';
import {BytePairTokenizerCache, StaticHashTable, regexSplit} from '../layers/nlp/tokenizers_utils';
import '@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops';
import '../flags_layers';

import {ReLULayerConfig, SoftmaxLayerConfig} from '../keras_format/layers/advanced_activation_serialization';
import {ConcatenateLayerConfig} from '../keras_format/layers/merge_serialization';
import {RepeatVectorLayerConfig} from '../keras_format/layers/core_serialization';
import {LayerMetadata} from '../keras_format/topology_config';
import {ELU, LeakyReLU, ReLU} from '../layers/advanced_activations';
import {Dense, Dropout, Flatten, FlattenLayerArgs, RepeatVector, Reshape} from '../layers/core';
import {Embedding} from '../layers/embeddings';
import {get as getMetric, getLossOrMetricName, metricsMap} from '../metrics';
import {get as getLoss, lossesMap} from '../losses';
import {GlobalMaxPooling2D, GlobalPooling2DLayerArgs, MaxPooling1D, MaxPooling2D, MaxPooling3D} from '../layers/pooling';
import {ZeroPadding2D} from '../layers/padding';
import {Dot} from '../layers/merge';
import {TimeDistributed, Bidirectional} from '../layers/wrappers';
import {LayerNormalization} from '../layers/normalization';
import {GRUCell, LSTMCell, readRnnInitialState, readRnnMask, SimpleRNN, SimpleRNNCell, SimpleRNNLayerArgs, StackedRNNCells, standardizeArgs} from '../layers/recurrent';
import {debounce, deserializeKerasObject, objectListUid, requiredElement, requiredEntry} from '../utils/generic_utils';
import {checkedTestConfig, cloneTestJsonDict, LayerForTest, parseTestJsonDict, parseTestModelTopology, requireTestJsonDict, testConfigBoolean, testConfigChoice, testConfigNumber, testConfigNumbers, testConfigPair, requiredTestProperty, splitRecurrentDropoutConfig} from '../utils/test_utils';
import {convertPythonicToTs, convertTsToPythonic} from '../utils/serialization_utils';
import {getExactlyOneShape, isArrayOfShapes, normalizeShapeList} from '../utils/types_utils';
import {arrayProd, median, min, max, sum, variance} from '../utils/math_utils';
import {Conv1D, Conv2D, Conv3D, Cropping2D, SeparableConv2D} from '../layers/convolutional';
import {DepthwiseConv2D} from '../layers/convolutional_depthwise';
import {ConvLSTM2DCell} from '../layers/convolutional_recurrent';
import {Sequential, loadLayersModelFromIOHandler} from '../models';
import {PyJsonDict} from '../keras_format/types';
import * as publicRegularizers from '../exports_regularizers';
import {plainObjectCheck, checkUserDefinedMetadata} from '../user_defined_metadata';
import {getOptimizer} from '../optimizers';
import {getRegularizer, L1L2, l1, REGULARIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP} from '../regularizers';
import {collectMetrics, LayersModel, selectValidationMode, standardizeInputData, standardizeLossWeights} from './training';
import {standardizeClassWeights} from './training_utils';
import {trainingMode, Kwargs} from '../types';
import {printSummary} from '../utils/layer_utils';
import {Dataset} from './dataset_stub';
import {fitDataset} from './training_dataset';
import {disposeNewTensors, ensureTensorsRank2OrHigher} from './training_tensors';

describe('convolutional recurrent channel contract', () => {
  it('rejects missing and symbolic channel dimensions before creating weights', () => {
    const cell = new ConvLSTM2DCell({filters: 2, kernelSize: 1});
    expect(() => cell.build([1, 3, 3, null]))
        .toThrowError(/channel dimension.*Found null/);
    const sparse = [1, 3, 3];
    sparse.length = 4;
    expect(() => cell.build(sparse))
        .toThrowError(/channel dimension.*Found undefined/);
  });
});

describe('layers concatenation input contract', () => {
  it('rejects missing required inputs before selecting the concatenation axis', () => {
    expect(() => concatenate([])).toThrowError(/Missing required element/);
    expect(() => concatenate([], 0)).toThrowError(/Missing required element/);
  });
});


describe('cropping, tokenizer and symbolic shape regressions', () => {
  it('expands scalar, symmetric and asymmetric cropping', () => {
    expect(new Cropping2D({cropping: 1}).computeOutputShape([2, 8, 9, 3]))
        .toEqual([2, 6, 7, 3]);
    expect(new Cropping2D({cropping: [1, 2]}).computeOutputShape([2, 8, 9, 3]))
        .toEqual([2, 6, 5, 3]);
    expect(new Cropping2D({cropping: [[1, 2], [0, 3]], dataFormat: 'channelsFirst'})
        .computeOutputShape([2, 3, 8, 9])).toEqual([2, 3, 5, 6]);
  });

  it('retains or discards string and regex delimiters as requested', () => {
    expect(regexSplit(['a,b,,c'], ',')).toEqual([['a', 'b', 'c']]);
    expect(regexSplit(['a,b,,c'], ',', true)).toEqual([['a', ',', 'b', ',', ',', 'c']]);
    expect(regexSplit(['a,b'], /,/)).toEqual([['a', 'b']]);
    expect(regexSplit(['a,b'], /,/, true)).toEqual([['a', ',', 'b']]);
  });

  it('preserves identity and multi-depth symbolic output shapes', () => {
    const input = Input({shape: [8, 9, 3]});
    const identity = new LayersModel({inputs: input, outputs: input});
    expect(identity.computeOutputShape([2, 8, 9, 3])).toEqual([2, 8, 9, 3]);
    const output = new Cropping2D({cropping: [1, 2]}).apply(input);
    if (!(output instanceof SymbolicTensor)) {
      throw new Error('Expected a symbolic output.');
    }
    const model = new LayersModel({inputs: input, outputs: output});
    expect(model.computeOutputShape([2, 8, 9, 3])).toEqual([2, 6, 5, 3]);
  });
});

describe('dataset and callback boundary regressions', () => {
  it('retains default, empty and existing callback array semantics', async () => {
    const defaults = standardizeCallbacks(null, 'never');
    expect(defaults.length).toBe(1);
    expect(requiredElement(defaults, 0) instanceof CustomCallback).toBe(true);
    const empty: CustomCallback[] = [];
    expect(standardizeCallbacks(empty, 'never')).toEqual([]);
    expect(standardizeCallbacks(empty, 'never')).not.toBe(empty);
    const existing = [new CustomCallback({}, 'never')];
    expect(standardizeCallbacks(existing, 'never')).toBe(existing);
    await requiredElement(defaults, 0).onBatchEnd(0);
  });

  it('preserves iterator construction, exhaustion and missing config checks', async () => {
    const model = jasmine.createSpyObj<LayersModel>('model', ['evaluateDataset'], {
      optimizer: jasmine.createSpyObj<Optimizer>('optimizer', ['dispose'])
    });
    let training = false;
    const state = {
      getIsTraining: () => training,
      setIsTraining: (value: boolean) => { training = value; },
      makeTrainFunction: (): ((data: Tensor[]) => Scalar[]) => () => [],
      getDedupedMetricsNames: (): string[] => [],
      getStopTraining: () => false,
      setStopTraining: () => {}
    };
    let factories = 0;
    let reads = 0;
    const dataset: Dataset<null> = {
      size: 0,
      iterator: async () => {
        ++factories;
        let first = true;
        return {next: async (): Promise<IteratorResult<null, null>> => {
          ++reads;
          if (first) {
            first = false;
            return {value: null};
          }
          return {done: true, value: null};
        }};
      }
    };
    const restore = CallbackConstructorRegistry.isolateForTest();
    try {
      // CG305: Jasmine checks the rejection for omitted dataset fit configuration.
      //@cg-expect-error
      await expectAsync(fitDataset(model, dataset, null, state))
          .toBeRejectedWithError(/config.*required/);
      for (const batchesPerEpoch of [0, -1, NaN, 1.5, Infinity]) {
        // CG305: Jasmine verifies rejection of invalid batchesPerEpoch values.
        //@cg-expect-error
        await expectAsync(fitDataset(model, dataset, {epochs: 1, batchesPerEpoch}, state))
            .toBeRejectedWithError(/batchesPerEpoch.*positive integer/);
      }
      // CG305: Jasmine verifies the expected invalid dataset training argument rejection.
      //@cg-expect-error
      await expectAsync(fitDataset(model, dataset, {
        epochs: 1, validationData: dataset, validationBatches: 0
      }, state)).toBeRejectedWithError(/validationBatches.*positive integer/);
      const tensor = new Tensor([1, 1], 'float32', {}, 101);
      // CG305: Jasmine verifies the expected invalid dataset training argument rejection.
      //@cg-expect-error
      await expectAsync(fitDataset(model, dataset, {
        epochs: 1, validationData: [tensor, tensor, tensor]
      }, state)).toBeRejectedWithError(/Validation with sample weights/);
      expect(training).toBe(false);
      expect(factories).toBe(0);
      const history = await fitDataset(model, dataset,
          {epochs: 2, callbacks: [], yieldEvery: 'never'}, state);
      expect(history.epoch).toEqual([0, 1]);
      expect(factories).toBe(3);
      expect(reads).toBe(4);
      expect(training).toBe(false);
      const warning = spyOn(console, 'warn');
      factories = 0;
      reads = 0;
      const bounded = await fitDataset(model, dataset,
          {epochs: 2, batchesPerEpoch: 1, callbacks: [], yieldEvery: 'never'}, state);
      expect(bounded.epoch).toEqual([0, 1]);
      expect(factories).toBe(1);
      expect(reads).toBe(3);
      expect(warning.calls.count()).toBe(2);
      expect(training).toBe(false);
    } finally {
      restore();
    }
  });
});

describe('training conditional regression coverage', () => {
  it('selects explicit validation data before split and step settings', () => {
    const x = new Tensor([2, 1], 'float32', {}, 101);
    const y = new Tensor([2, 1], 'float32', {}, 102);
    const mode = selectValidationMode({validationData: [x, y], validationSplit: 0.5, validationSteps: 1});
    expect(mode).toEqual({kind: 'data', data: [x, y]});
    expect(selectValidationMode({validationSplit: 0.5, validationSteps: 1}))
        .toEqual({kind: 'split', fraction: 0.5});
    expect(selectValidationMode({validationSplit: 0, validationSteps: 0}))
        .toEqual({kind: 'steps'});
    expect(selectValidationMode({validationSplit: 1})).toEqual({kind: 'none'});
    expect(selectValidationMode({validationSplit: NaN})).toEqual({kind: 'none'});
    expect(selectValidationMode({})).toEqual({kind: 'none'});
  });

  it('retains shared metric arrays and dictionary output order', () => {
    const shared = ['accuracy'];
    const result = collectMetrics(shared, ['first', 'second']);
    expect(requiredElement(result, 0)).toBe(shared);
    expect(requiredElement(result, 1)).toBe(shared);
    const single = collectMetrics('accuracy', ['first', 'second']);
    expect(requiredElement(single, 0)).toBe(requiredElement(single, 1));
    expect(requiredElement(single, 0)).toEqual(['accuracy']);
    expect(collectMetrics({second: 'mse'}, ['first', 'second']))
        .toEqual([[], ['mse']]);
  });

  it('handles caller dictionaries with special keys and rejects inherited registry names', () => {
    const metrics = {hasOwnProperty: 'mse'};
    expect(collectMetrics(metrics, ['hasOwnProperty', 'constructor']))
        .toEqual([['mse'], []]);
    // CG305: The fixture intentionally constructs a null-prototype metric dictionary.
    //@cg-expect-error
    Object.setPrototypeOf(metrics, null);
    expect(collectMetrics(metrics, ['hasOwnProperty'])).toEqual([['mse']]);
    const inputs = {hasOwnProperty: new Tensor([1, 2], 'float32', {}, 12)};
    expect(() => standardizeInputData(inputs, [])).toThrowError(/expected no data/);
    const empty = {};
    // CG305: The fixture intentionally constructs an empty null-prototype dictionary.
    //@cg-expect-error
    Object.setPrototypeOf(empty, null);
    expect(standardizeInputData(empty, [])).toEqual([]);
    for (const name of ['constructor', 'toString', '__proto__']) {
      expect(() => getLoss(name)).toThrowError(/Unknown loss/);
      expect(() => getMetric(name)).toThrowError(/Unknown metric/);
    }
    expect(getLoss('meanSquaredError')).toBe(requiredEntry(lossesMap, 'meanSquaredError'));
    expect(getMetric('binaryAccuracy')).toBe(requiredEntry(metricsMap, 'binaryAccuracy'));
  });

  it('retains own special output keys in training configuration', () => {
    const model = new class extends LayersModel {
      trainingConfig() { return this.getTrainingConfig(); }
    }({inputs: [], outputs: []});
    const optimizer = jasmine.createSpyObj<Optimizer>('optimizer', ['getClassName', 'getConfig']);
    optimizer.getClassName.and.returnValue('SGD');
    optimizer.getConfig.and.returnValue({});
    model.optimizer = optimizer;
    model.loss = {['__proto__']: 'meanSquaredError', normal: 'mse'};
    model.metrics = {['__proto__']: 'binaryAccuracy', normal: 'mse'};
    const config = model.trainingConfig();
    expect(JSON.stringify(config.loss)).toBe('{"__proto__":"mean_squared_error","normal":"mse"}');
    // CG305: The serialization assertion observes the optional metrics field without substituting a default.
    //@cg-expect-error
    expect(JSON.stringify(config.metrics)).toBe('{"__proto__":"binary_accuracy","normal":"mse"}');
  });

  it('preserves named input order and reports missing or excess inputs', () => {
    const a = new Tensor([1, 2], 'float32', {}, 1);
    const b = new Tensor([1, 2], 'float32', {}, 2);
    expect(standardizeInputData({a, b}, ['b', 'a'])).toEqual([b, a]);
    expect(() => standardizeInputData({a}, ['a', 'b']))
        .toThrowError(/No data provided for "b"/);
    expect(() => standardizeInputData([a, b], ['a'])).toThrowError();
    expect(standardizeInputData(null, [])).toEqual([]);
    expect(() => standardizeInputData([], [])).toThrowError();
  });

  it('preserves rank-two tensors and rejects scalars before expanding', () => {
    const matrix = new Tensor([1, 2], 'float32', {}, 1);
    const scalar = new Tensor([], 'float32', {}, 2);
    expect(requiredElement(ensureTensorsRank2OrHigher(matrix), 0)).toBe(matrix);
    expect(() => ensureTensorsRank2OrHigher(scalar))
        .toThrowError(/Expected tensor to be at least 1D/);
  });

  it('disposes only new tensor identities across container representations', () => {
    // Use actual Tensor instances, observing dispose without allocating a backend.
    const retained = new Tensor([1, 2], 'float32', {}, 1);
    const added = new Tensor([1, 2], 'float32', {}, 2);
    const retainedDispose = spyOn(retained, 'dispose');
    const addedDispose = spyOn(added, 'dispose');
    disposeNewTensors({retained, added}, [retained]);
    expect(retainedDispose).not.toHaveBeenCalled();
    expect(addedDispose).toHaveBeenCalledTimes(1);
    addedDispose.calls.reset();
    disposeNewTensors(added, {retained});
    expect(addedDispose).toHaveBeenCalledTimes(1);
    addedDispose.calls.reset();
    disposeNewTensors([added], added);
    expect(addedDispose).not.toHaveBeenCalled();
  });
});

describe('recurrent argument parsing regression coverage', () => {
  it('splits positional input, recurrent states and trailing constants', () => {
    const input = new Tensor([1, 2, 3], 'float32', {}, 11);
    const state = new Tensor([1, 4], 'float32', {}, 12);
    const constant = new Tensor([1, 5], 'float32', {}, 13);
    const parsed = standardizeArgs([input, state, constant], null, null, 1);
    expect(parsed.inputs).toBe(input);
    expect(parsed.initialState).toEqual([state]);
    expect(parsed.constants).toEqual([constant]);
    expect(standardizeArgs(input, state, constant).initialState).toEqual([state]);
    expect(() => standardizeArgs([input], state, null)).toThrowError(/neither initialState or constants/);
    expect(() => standardizeArgs([], null, null)).toThrowError(/requires its input tensor/);
  });
});

describe('RepeatVector runtime and serialisation contracts', () => {
  it('retains repeat count, unknown batch size and serialised count', () => {
    const config: RepeatVectorLayerConfig = {n: 3};
    const layer = new RepeatVector({n: config.n});
    expect(layer.computeOutputShape([null, 4])).toEqual([null, 3, 4]);
    expect(layer.n).toBe(config.n);
    expect(requiredEntry(layer.getConfig(), 'n') === config.n).toBeTrue();
  });
});

describe('shared layer metadata contract', () => {
  it('preserves runtime and Keras configuration fields and casing', () => {
    const metadata: LayerMetadata = {
      dtype: 'int32', name: 'metadata_regression', trainable: false
    };
    const serialised: ReLULayerConfig = {
      ...metadata, input_shape: [2], max_value: 6
    };
    const layer = new ReLU({...metadata, inputShape: [2], maxValue: 6});
    expect(layer.name).toBe(requiredTestProperty(serialised, 'name'));
    expect(layer.dtype).toBe(requiredTestProperty(serialised, 'dtype'));
    expect(layer.trainable).toBe(requiredTestProperty(serialised, 'trainable'));
    expect(layer.batchInputShape).toEqual([null, 2]);
    expect(layer.maxValue).toBe(requiredTestProperty(serialised, 'max_value'));
    const config = layer.getConfig();
    expect(requiredEntry(config, 'name') === requiredTestProperty(serialised, 'name')).toBe(true);
    expect(requiredEntry(config, 'dtype') === requiredTestProperty(serialised, 'dtype')).toBe(true);
    expect(requiredEntry(config, 'trainable') === requiredTestProperty(serialised, 'trainable')).toBe(true);
    expect(requiredEntry(config, 'maxValue') === requiredTestProperty(serialised, 'max_value')).toBe(true);
    const omitted: LayerMetadata = {};
    const defaultLayer = new ReLU({...omitted, inputShape: [2]});
    expect(defaultLayer.dtype).toBe('float32');
    expect(defaultLayer.trainable).toBe(true);
  });
});


describe('required layer entries', () => {
  it('preserves symbolic null dimensions, zero values and identity', () => {
    const shape = [null, 0, 3];
    expect(requiredElement(shape, 0)).toBeNull();
    expect(requiredElement(shape, 1)).toBe(0);
    expect(requiredEntry({shape}, 'shape')).toBe(shape);
    expect(requiredEntry({zero: 0}, 'zero')).toBe(0);
    expect(() => requiredElement(shape, 3)).toThrowError(/Missing required element/);
    expect(() => requiredEntry({shape}, 'other')).toThrowError(/Missing required entry/);
  });
  it('retains symbolic convolution shapes in both layouts', () => {
    const last = new Conv2D({filters: 3, kernelSize: 3, padding: 'same'});
    const first = new Conv2D({filters: 3, kernelSize: 3, padding: 'same', dataFormat: 'channelsFirst'});
    expect(last.computeOutputShape([null, 5, null, 2])).toEqual([null, 5, null, 3]);
    expect(first.computeOutputShape([null, 2, 5, null])).toEqual([null, 3, 5, null]);
  });
  it('retains unknown reference dimensions and rejects rank and size mismatches', () => {
    const a = new Tensor([1, 2], 'float32', {}, 51);
    expect(standardizeInputData([a], ['a'], [[null, 2]], false)).toEqual([a]);
    expect(() => standardizeInputData([a], ['a'], [[null, 3]], false)).toThrowError();
    expect(() => standardizeInputData([a], ['a'], [[null, 2, 1]], false)).toThrowError();
  });
});

describe('checked symbolic model and depthwise shapes', () => {
  it('keeps sequential graph outputs aligned when adding and removing layers', () => {
    const model = new Sequential({layers: [new ReLU({inputShape: [2]})]});
    const firstOutput = requiredElement(model.outputs, 0);
    expect(firstOutput.shape).toEqual([null, 2]);
    model.add(new ReLU({}));
    expect(requiredElement(model.outputs, 0).shape).toEqual([null, 2]);
    expect(model.layers.length).toBe(2);
    model.pop();
    expect(requiredElement(model.outputs, 0)).toBe(firstOutput);
    expect(model.layers.length).toBe(1);
  });
  it('keeps unknown spatial dimensions through depthwise convolution', () => {
    const layer = new DepthwiseConv2D({kernelSize: 3, depthMultiplier: 2, padding: 'same'});
    expect(layer.computeOutputShape([null, 5, null, 2])).toEqual([null, 5, null, 4]);
  });
});

describe('checked callback shape contracts', () => {
  it('normalizes a single nested shape without allocating weights', () => {
    const layer = new LayerNormalization({axis: [-1, 1], center: false, scale: false});
    layer.build([[null, 0, 4]]);
    expect(layer.built).toBe(true);
    expect(requiredEntry(layer.getConfig(), 'axis')).toEqual([2, 1]);
    const missing = new LayerNormalization({axis: 1, center: false, scale: false});
    const shape = new Array<number>(2);
    shape[0] = 1;
    expect(() => missing.build(shape)).toThrowError(/Missing required element/);
  });

  it('passes the selected input and each preceding cell output shape in order', () => {
    const first = new SimpleRNNCell({units: 3});
    const second = new LSTMCell({units: 5});
    const third = new SimpleRNNCell({units: 7});
    const firstBuild = spyOn(first, 'build');
    const secondBuild = spyOn(second, 'build');
    const thirdBuild = spyOn(third, 'build');
    const stack = new StackedRNNCells({cells: [first, second, third]});
    const shape = [null, 2];
    stack.build([shape, [null, 9]]);
    expect(firstBuild.calls.mostRecent().args[0]).toBe(shape);
    expect(secondBuild).toHaveBeenCalledOnceWith([null, 3]);
    expect(thirdBuild).toHaveBeenCalledOnceWith([null, 5]);
    expect(stack.built).toBe(true);
    const flatShape = [0, 2];
    stack.build(flatShape);
    expect(firstBuild.calls.mostRecent().args[0]).toBe(flatShape);
    expect(secondBuild.calls.mostRecent().args[0]).toEqual([0, 3]);
    expect(thirdBuild.calls.mostRecent().args[0]).toEqual([0, 5]);
  });
});

describe('checked tokenizer lookup metadata', () => {
  it('preserves zero token IDs, empty strings and lookup defaults', () => {
    const ids = new StaticHashTable(['zero', 'one'], [0, 1], -1);
    expect(ids.get('zero')).toBe(0);
    expect(ids.get('unknown')).toBe(-1);
    const tokens = new StaticHashTable([0, 1], ['', 'one'], 'missing');
    expect(tokens.get(0)).toBe('');
    expect(tokens.get(2)).toBe('missing');
    const cache = new BytePairTokenizerCache();
    cache.insert(['empty', 'word'], ['', 'w ord']);
    expect(cache.lookup(['word', 'unknown', 'empty'])).toEqual(['w ord', '', '']);
    expect(() => cache.insert(['missing'], [])).toThrowError();
  });
});

describe('checked training history entries', () => {
  it('retains numeric zero, epoch order and independent metric arrays', async () => {
    const history = new History();
    await history.onTrainBegin();
    await history.onEpochEnd(0, {loss: 0, accuracy: 1});
    await history.onEpochEnd(1, {loss: 2, accuracy: 0});
    await history.syncData();
    expect(history.epoch).toEqual([0, 1]);
    expect(history.history).toEqual({loss: [0, 2], accuracy: [1, 0]});
  });
});


describe('numeric layer statistics', () => {
  it('preserves empty, zero and NaN cases for typed and ordinary arrays', () => {
    expect(Number.isNaN(min([]))).toBe(true);
    expect(Number.isNaN(max(new Float32Array()))).toBe(true);
    expect(sum([])).toBe(0);
    const values = new Float32Array([-2, 0, 2]);
    expect(min(values)).toBe(-2);
    expect(max(values)).toBe(2);
    expect(sum(values)).toBe(0);
    expect(variance(values)).toBeCloseTo(8 / 3);
    expect(min([NaN, 0])).toBe(0);
    expect(Number.isNaN(sum([NaN, 0]))).toBe(true);
  });
});

describe('checked model graph reconstruction', () => {
  it('reconstructs a weightless symbolic graph and checks required output indices', () => {
    const config = {
      name: 'checked_graph',
      inputLayers: [['checked_input', 0, 0]],
      outputLayers: [['checked_relu', 0, 0]],
      layers: [
        {
          className: 'InputLayer',
          config: {batchInputShape: [null, 2], dtype: 'float32', name: 'checked_input', sparse: false},
          name: 'checked_input',
          inboundNodes: [] as string[][]
        },
        {
          className: 'ReLU',
          config: {name: 'checked_relu'},
          name: 'checked_relu',
          inboundNodes: [[['checked_input', 0, 0, {}]]]
        }
      ]
    };
    const model = LayersModel.fromConfig(LayersModel, config);
    if (!(model instanceof LayersModel)) {
      throw new Error('Expected graph reconstruction to return a LayersModel');
    }
    expect(model.name).toBe('checked_graph');
    expect(model.findLayer(0)).toBe(requiredElement(model.layers, 0));
    expect(() => model.findLayer(-1)).toThrowError(/Missing required element/);
    expect(() => model.findLayer(0.5)).toThrowError(/Missing required element/);
    expect(requiredElement(model.inputs, 0).shape).toEqual([null, 2]);
    expect(requiredElement(model.outputs, 0).shape).toEqual([null, 2]);
    expect(() => LayersModel.fromConfig(LayersModel, {
      ...config, outputLayers: [['checked_relu', 0, 1]]
    })).toThrowError(/Missing required element/);
  });
});


describe('typed JSON test fixture boundaries', () => {
  it('extracts a model topology without losing nested fields or falsy values', () => {
    expect(parseTestModelTopology('{"modelTopology":{"config":{"units":0,"trainable":false},"shape":[null,2]}}'))
        .toEqual({config: {units: 0, trainable: false}, shape: [null, 2]});
    expect(() => parseTestModelTopology('{}')).toThrowError(/modelTopology/);
    expect(() => parseTestModelTopology('{"modelTopology":[]}')).toThrowError(/modelTopology/);
  });
  it('preserves JSON values and makes independent nested copies', () => {
    const source = {config: {name: 'original', count: 0, enabled: false},
      shape: [null, 2]};
    const copy = cloneTestJsonDict(source);
    requireTestJsonDict(requiredTestProperty(copy, 'config'), 'config')['name'] = 'changed';
    expect(source.config.name).toBe('original');
    expect(JSON.stringify(copy)).toBe(
        '{"config":{"name":"changed","count":0,"enabled":false},"shape":[null,2]}');
  });
  it('rejects non-dictionary JSON rather than passing it to fixtures', () => {
    expect(() => parseTestJsonDict('null')).toThrowError(/JSON dictionary/);
    expect(() => parseTestJsonDict('[1]')).toThrowError(/JSON dictionary/);
    expect(() => parseTestJsonDict('false')).toThrowError(/JSON dictionary/);
    expect(() => parseTestJsonDict('{')).toThrow();
    expect(() => requireTestJsonDict(null, 'config')).toThrowError(/config/);
  });
});


describe('checked training log and source graph contracts', () => {
  it('retains weighted numeric metrics and skips absent metrics', async () => {
    const logger = new BaseLogger();
    logger.setParams({metrics: ['loss', 'absent']});
    await logger.onEpochBegin(0);
    await logger.onBatchEnd(0, {size: 2, loss: 0});
    await logger.onBatchEnd(1, {size: 1, loss: 6});
    const logs: UnresolvedLogs = {};
    await logger.onEpochEnd(0, logs);
    expect(logs).toEqual({loss: 2});
  });

  it('resolves scalar logs in place and disposes only the original tensors', async () => {
    const scalar = new Tensor<Rank.R0>([], 'float32', {}, 100);
    spyOn(scalar, 'data').and.returnValue(Promise.resolve(new Float32Array([4])));
    const disposed = spyOn(scalar, 'dispose');
    const logs: UnresolvedLogs = {scalar, zero: 0};
    await resolveScalarsInLogs(logs);
    expect(logs).toEqual({scalar: 4, zero: 0});
    expect(disposed).toHaveBeenCalledTimes(1);
    disposeTensorsInLogs(logs);
    expect(disposed).toHaveBeenCalledTimes(1);
    disposeTensorsInLogs({scalar});
    expect(disposed).toHaveBeenCalledTimes(2);
  });

  it('follows symbolic source identity through multiple layers', () => {
    const model = new Sequential({layers: [new ReLU({inputShape: [2]}), new ReLU({})]});
    const input = requiredElement(model.inputs, 0);
    const output = requiredElement(model.outputs, 0);
    expect(getSourceInputs(output)).toEqual([input]);
    expect(getSourceInputs(input)).toEqual([input]);
  });
});


describe('einsum shape indexing', () => {
  it('preserves symbolic dimensions and leading or trailing ellipses', () => {
    expect(analyzeEinsumString('...b,bc->...c', 'c', [null, null, 32], [64]))
        .toEqual([[32, 64], [64], [null, null, 64]]);
    expect(analyzeEinsumString('bc...,cde->bde...', 'e', [null, 1, 2], [3, 4]))
        .toEqual([[1, 3, 4], [4, 1], [null, 3, 4, 2]]);
    expect(analyzeEinsumString('ab,bc->ac', null, [null, 0], [4]))
        .toEqual([[0, 4], null, [null, 4]]);
  });
  it('rejects a bias axis absent from the output and an unspecified weight axis', () => {
    expect(() => analyzeEinsumString('ab,bc->ac', 'b', [null, 2], [4]))
        .toThrowError(/Bias dimension 'b'/);
    expect(() => analyzeEinsumString('ab,bdc->ac', null, [null, 2], [4]))
        .toThrowError(/Weight dimension 'd'/);
  });
  it('rejects a required missing input dimension', () => {
    expect(() => analyzeEinsumString('ab,bc->ac', null, [null], [4]))
        .toThrowError(/Missing einsum dimension/);
  });
});

describe('input layer shape normalisation', () => {
  it('retains symbolic batch dimensions and explicit zero dimensions', () => {
    const args: InputLayerArgs = {inputShape: [0, 2]};
    const layer = new InputLayer(args);
    expect(requiredTestProperty(args, 'batchSize')).toBeNull();
    expect(requiredTestProperty(args, 'sparse')).toBe(false);
    expect(layer.batchInputShape).toEqual([null, 0, 2]);
    expect(Input({shape: [2]}).shape).toEqual([null, 2]);
    const input = Input({batchShape: [0, 3], dtype: 'int32', sparse: true});
    expect(input.shape).toEqual([0, 3]);
    expect(input.dtype).toBe('int32');
  });

  it('rejects missing or conflicting shape arguments', () => {
    expect(() => Input({})).toThrowError(/Please provide/);
    expect(() => Input({shape: [2], batchShape: [1, 2]})).toThrowError(/not both/);
    expect(() => new InputLayer({})).toThrowError(/An InputLayer/);
    expect(() => new InputLayer({inputShape: [2], batchInputShape: [1, 2]}))
        .toThrowError(/not both/);
    expect(() => new InputLayer({batchInputShape: [0, 2], batchSize: 0}))
        .toThrowError(/Cannot specify batchSize/);
  });
});

describe('model summary traversal', () => {
  it('reads live trainable weights only when printing parameter counts', () => {
    const model = new Sequential({layers: [new ReLU({inputShape: [2]})]});
    const rows: string[] = [];
    const weight = jasmine.createSpyObj<LayerVariable>('summaryWeight', ['read'],
        {shape: [2, 3]});
    const trainable = spyOnProperty(model, 'trainableWeights', 'get').and.returnValue([]);
    model.summary(90, null, line => {
      rows.push(line);
      if (line.startsWith('Layer (type)')) {
        trainable.and.returnValue([weight]);
      }
    });
    expect(rows).toContain('Trainable params: 6');
    expect(rows).toContain('Total params: 6');
  });

  it('prints layer rows and parameter counts through a string callback', () => {
    const model = new Sequential({layers: [
      new ReLU({inputShape: [2], name: 'summary_relu'})
    ]});
    const rows: string[] = [];
    model.summary(90, null, (...lines: string[]) => {
      expect(lines.length).toBe(1);
      rows.push(requiredElement(lines, 0));
    });
    expect(rows.some(line => line.includes('summary_relu (ReLU)'))).toBe(true);
    expect(rows).toContain('Total params: 0');
    expect(rows).toContain('Trainable params: 0');
    expect(rows).toContain('Non-trainable params: 0');
  });
});

describe('stacked RNN weight assignment', () => {
  it('uses cell order, leaves the supplied array intact, and checks shapes first', () => {
    const first = new SimpleRNNCell({units: 2});
    const second = new SimpleRNNCell({units: 3});
    const a = jasmine.createSpyObj<LayerVariable>('firstWeight', ['read', 'write'],
        {shape: [1, 2]});
    const b = jasmine.createSpyObj<LayerVariable>('secondWeight', ['read', 'write'],
        {shape: [2, 3]});
    spyOnProperty(first, 'weights', 'get').and.returnValue([a]);
    spyOnProperty(second, 'weights', 'get').and.returnValue([b]);
    const stack = new StackedRNNCells({cells: [first, second]});
    const firstValue = new Tensor([1, 2], 'float32', {}, 201);
    const secondValue = new Tensor([2, 3], 'float32', {}, 202);
    const weights = [firstValue, secondValue];
    a.read.and.returnValue(firstValue);
    b.read.and.returnValue(secondValue);
    expect(stack.getWeights()).toEqual(weights);
    expect(() => stack.setWeights([firstValue])).toThrowError(/Expected 2 weights/);
    expect(() => stack.setWeights([firstValue, firstValue])).toThrowError(/Weight 1 shape/);
    expect(a.write).not.toHaveBeenCalled();
    expect(b.write).not.toHaveBeenCalled();
    stack.setWeights(weights);
    expect(a.write).toHaveBeenCalledOnceWith(firstValue);
    expect(b.write).toHaveBeenCalledOnceWith(secondValue);
    expect(weights).toEqual([firstValue, secondValue]);
  });
});

describe('layer boundary contracts', () => {
  it('uses input dimensions only for absent dropout noise dimensions', () => {
    class InspectableDropout extends Dropout {
      noiseShapeFor(input: Tensor) {
        return this.getNoiseShape(input);
      }
    }
    const input = new Tensor<Rank.R2>([2, 3], 'float32', {}, 0);
    expect(new InspectableDropout({rate: 0.5, noiseShape: [null, 1]})
               .noiseShapeFor(input)).toEqual([2, 1]);
    expect(new InspectableDropout({rate: 0.5, noiseShape: [0, 1]})
               .noiseShapeFor(input)).toEqual([0, 1]);
    expect(() => new InspectableDropout(
        {rate: 0.5, noiseShape: [1, 1, null]}).noiseShapeFor(input))
        .toThrowError();
  });

  it('forwards the public updates contract through nested wrappers', () => {
    const updates = [new Tensor<Rank.R1>([1], 'float32', {}, 0)];
    class UpdatedLayer extends LayerForTest {
      override get updates(): Tensor[] {
        return updates;
      }
    }
    const inner = new TimeDistributed({layer: new UpdatedLayer()});
    const outer = new TimeDistributed({layer: inner});
    expect(inner.updates).toBe(updates);
    expect(outer.updates).toBe(updates);
  });
});

describe('optimizer name dispatch', () => {
  it('rejects unknown names, including inherited object members', () => {
    for (const name of ['constructor', 'toString', 'ADAM', 'unknown']) {
      expect(() => getOptimizer(name)).toThrowError(/Unknown Optimizer/);
    }
  });
});

describe('omitted public layer configuration', () => {
  it('accepts absent and null enum values while rejecting invalid strings', () => {
    for (const validate of [checkDataFormat, checkInterpolationFormat,
      checkPaddingMode, checkPoolMode]) {
      expect(() => validate()).not.toThrow();
      expect(() => validate(null)).not.toThrow();
      expect(() => validate('')).toThrowError(/not a valid/);
    }
    expect(() => checkDataFormat('channelsLast')).not.toThrow();
    expect(() => checkInterpolationFormat('nearest')).not.toThrow();
    expect(() => checkPaddingMode('valid')).not.toThrow();
    expect(() => checkPoolMode('avg')).not.toThrow();
  });

  it('restores outer name scope on nested failure and returns callback results', () => {
    const initialName = getScopedTensorName('weight');
    expect(nameScope('outer', () => {
      expect(getScopedTensorName('weight')).toBe('outer/' + initialName);
      expect(() => nameScope('inner', () => {
        expect(getScopedTensorName('weight')).toBe('outer/inner/' + initialName);
        throw new Error('scope failure');
      })).toThrowError('scope failure');
      return getScopedTensorName('weight');
    })).toBe('outer/' + initialName);
    expect(getScopedTensorName('weight')).toBe(initialName);
  });
  it('retains defaults and explicit false or zero overrides', () => {
    const recurrent = new SimpleRNNCell({units: 2}).getConfig();
    expect(requiredEntry(recurrent, 'useBias')).toBe(true);
    expect(requiredEntry(recurrent, 'dropout')).toBe(0);
    expect(requiredEntry(recurrent, 'recurrentDropout')).toBe(0);
    const explicit =
        new SimpleRNNCell({units: 2, useBias: false, dropout: 0}).getConfig();
    expect(requiredEntry(explicit, 'useBias')).toBe(false);
    const convolution = new Conv2D({filters: 2, kernelSize: 3}).getConfig();
    expect(requiredEntry(convolution, 'strides')).toEqual([1, 1]);
    expect(requiredEntry(convolution, 'padding')).toBe('valid');
    expect(requiredEntry(convolution, 'dataFormat')).toBe('channelsLast');
    const normalization =
        new LayerNormalization({center: false, scale: false}).getConfig();
    expect(requiredEntry(normalization, 'center')).toBe(false);
    expect(requiredEntry(normalization, 'scale')).toBe(false);
    expect(requiredEntry(normalization, 'epsilon')).toBe(0.001);
  });
});


describe('single-read configuration defaults', () => {
  it('keeps explicit zero gain and reads the supplied property once', () => {
    let reads = 0;
    const initializer = new Identity({get gain() {
      reads++;
      return 0;
    }});
    expect(reads).toBe(1);
    expect(requiredEntry(initializer.getConfig(), 'gain')).toBe(0);
    expect(requiredEntry(new Identity({}).getConfig(), 'gain')).toBe(1);
  });
});

describe('pooling and padding shape contracts', () => {
  it('preserves pooling stride defaults and explicit tuple identity', () => {
    const pool: [number, number] = [2, 3];
    const stride: [number, number, number] = [1, 2, 3];
    const one = new MaxPooling1D({poolSize: 3});
    const two = new MaxPooling2D({poolSize: pool});
    const three = new MaxPooling3D({poolSize: 2, strides: stride});
    expect(requiredEntry(one.getConfig(), 'strides')).toEqual([3]);
    expect(requiredEntry(two.getConfig(), 'poolSize')).toBe(pool);
    expect(requiredEntry(two.getConfig(), 'strides')).toBe(pool);
    expect(requiredEntry(three.getConfig(), 'strides')).toBe(stride);
    expect(requiredEntry(three.getConfig(), 'poolSize')).toEqual([2, 2, 2]);
    expect(() => new MaxPooling1D({strides: 0})).toThrowError();
    expect(() => new MaxPooling2D({poolSize: 0})).toThrowError();
    expect(() => new MaxPooling3D({strides: 0})).toThrowError();
  });

  it('normalizes padding and preserves unknown spatial dimensions', () => {
    expect(new ZeroPadding2D().padding).toEqual([[1, 1], [1, 1]]);
    expect(new ZeroPadding2D({padding: 0}).padding).toEqual([[0, 0], [0, 0]]);
    const layer = new ZeroPadding2D({padding: [2, 3]});
    expect(layer.computeOutputShape([null, 4, -1, 2]))
        .toEqual([null, 8, null, 2]);
    const first = new ZeroPadding2D({
      padding: [[1, 2], [3, 4]], dataFormat: 'channelsFirst'
    });
    expect(first.computeOutputShape([null, 2, 4, null]))
        .toEqual([null, 2, 7, null]);
  });
});

describe('layer shape defaults and metric names', () => {
  it('preserves explicit zero batch size and omitted batch size', () => {
    expect(new Dense({units: 2, inputDim: 3, batchSize: 0}).batchInputShape)
        .toEqual([0, 3]);
    expect(new Dense({units: 2, inputDim: 3}).batchInputShape)
        .toEqual([null, 3]);
    const embedding = new Embedding({inputDim: 8, outputDim: 2, inputLength: [3, 4]});
    expect(embedding.batchInputShape).toEqual([null, 3, 4]);
    expect(embedding.computeOutputShape([null, 3, 4])).toEqual([null, 3, 4, 2]);
    expect(() => embedding.computeOutputShape([null, 3, 5])).toThrowError();
  });
  it('preserves the first registered loss or metric name and custom names', () => {
    for (const [key, fn] of Object.entries(lossesMap)) {
      const first: [string, typeof fn] =
          Object.entries(lossesMap).find(([, loss]) => loss === fn) ?? [key, fn];
      expect(getLossOrMetricName(fn)).toBe(first[0]);
    }
    expect(getLossOrMetricName(requiredEntry(metricsMap, 'binaryAccuracy')))
        .toBe('binaryAccuracy');
    const customMetric = (actual: Tensor, predicted: Tensor) => actual;
    expect(getLossOrMetricName(customMetric)).toBe('customMetric');
    expect(getLossOrMetricName('custom')).toBe('custom');
  });
});

describe('dot shape validation', () => {
  it('shares shape validation between build and inference', () => {
    const dot = new Dot({axes: 1});
    dot.build([[null, 3], [null, 3]]);
    expect(dot.computeOutputShape([[null, 3], [null, 3]])).toEqual([null, 1]);
    expect(() => dot.build([[null, 2], [null, 3]]))
        .toThrowError(/Dimension incompatibility/);
    const negative = new Dot({axes: [-1, -1]});
    negative.build([[null, 3], [null, 3]]);
    expect(negative.computeOutputShape([[null, 3], [null, 3]])).toEqual([null, 1]);
    expect(() => dot.computeOutputShape([null, 3]))
        .toThrowError(/exactly 2 inputs/);
  });
});


describe('class weight normalization branches', () => {
  it('preserves a single array, named weights, and output ordering', () => {
    const first = {0: 2};
    const second = {1: 3};
    const single = [first];
    expect(standardizeClassWeights(single, ['first'])).toBe(single);
    expect(standardizeClassWeights({first}, ['first'])).toEqual([first]);
    expect(standardizeClassWeights(first, ['first'])).toEqual([first]);
    expect(standardizeClassWeights({second, first}, ['first', 'second']))
        .toEqual([first, second]);
    const zero = {0: 0};
    expect(standardizeClassWeights({first: zero}, ['first', 'second']))
        .toEqual([zero, null]);
    expect(standardizeClassWeights([], ['first', 'second'])).toEqual([null, null]);
    expect(() => standardizeClassWeights(single, ['first', 'second']))
        .toThrowError(/model has 2 outputs/);
  });
});

describe('reshape dimension validation regressions', () => {
  it('infers one unknown dimension and preserves fully known shapes', () => {
    expect(new Reshape({targetShape: [-1, 2]}).computeOutputShape([2, 2, 3]))
        .toEqual([2, 3, 2]);
    expect(new Reshape({targetShape: [3, 2]}).computeOutputShape([2, 2, 3]))
        .toEqual([2, 3, 2]);
    expect(new Reshape({targetShape: [0, 2]}).computeOutputShape([2, 0, 3]))
        .toEqual([2, 0, 2]);
  });

  it('rejects multiple unknown dimensions and mismatched total sizes', () => {
    expect(() => new Reshape({targetShape: [-1, -1]})
        .computeOutputShape([2, 2, 3]))
        .toThrowError('Can only specifiy one unknown dimension.');
    expect(() => new Reshape({targetShape: [-1, 4]})
        .computeOutputShape([2, 2, 3]))
        .toThrowError('Total size of new array must be unchanged.');
    expect(() => new Reshape({targetShape: [4, 2]})
        .computeOutputShape([2, 2, 3]))
        .toThrowError('Total size of new array must be unchanged.');
  });
});

describe('metadata and sequential serialization contracts', () => {
  it('round-trips named Sequential config and retains the layers-field contract', () => {
    const original = new Sequential({name: 'roundtrip_config', layers: [
      new ReLU({name: 'first_roundtrip', inputShape: [2]}),
      new ReLU({name: 'second_roundtrip'})
    ]});
    const config = original.getConfig();
    const expected = JSON.stringify(config);
    const restored = Sequential.fromConfig(Sequential, config);
    if (!(restored instanceof Sequential)) {
      throw new Error('Expected Sequential configuration to restore a Sequential model.');
    }
    expect(JSON.stringify(restored.getConfig())).toBe(expected);
    expect(restored.layers.map(layer => layer.name))
        .toEqual(['first_roundtrip', 'second_roundtrip']);
    expect((Object.getOwnPropertyDescriptor(config, 'layers') ?? null) !== null).toBeFalse();
    expect(() => Sequential.fromConfig(Sequential, {name: 'missing_layers'}))
        .toThrowError(/it must be an Object that contains the 'layers' field/);
  });

  it('loads unwrapped and wrapped JSON topology with the same layer order', async () => {
    const topology: PyJsonDict = {
      class_name: 'Sequential',
      config: {name: 'io_topology', layers: [
        {class_name: 'ReLU', config: {name: 'io_first',
          batch_input_shape: [null, 2], dtype: 'float32', trainable: true}},
        {class_name: 'ReLU', config: {name: 'io_second'}}
      ]}
    };
    const variants: PyJsonDict[] = [
      topology, {...topology, model_config: null}, {model_config: topology}
    ];
    for (const modelTopology of variants) {
      const loaded = await loadLayersModelFromIOHandler({
        load: async () => ({modelTopology})
      });
      expect(loaded.name).toBe('io_topology');
      expect(loaded.layers.map(layer => layer.name)).toEqual(['io_first', 'io_second']);
      expect(loaded.layers.map(layer => layer.getClassName())).toEqual(['ReLU', 'ReLU']);
    }
  });

  it('retains omitted and explicit null public regularizer defaults and zero coefficients', () => {
    expect(publicRegularizers.l1().getConfig()).toEqual({l1: 0.01, l2: 0});
    expect(publicRegularizers.l1(null).getConfig()).toEqual({l1: 0.01, l2: 0});
    expect(publicRegularizers.l2().getConfig()).toEqual({l1: 0, l2: 0.01});
    expect(publicRegularizers.l2(null).getConfig()).toEqual({l1: 0, l2: 0.01});
    expect(publicRegularizers.l1l2().getConfig()).toEqual({l1: 0.01, l2: 0.01});
    expect(publicRegularizers.l1l2(null).getConfig()).toEqual({l1: 0.01, l2: 0.01});
    expect(publicRegularizers.l1l2({l1: 0, l2: 0}).getConfig()).toEqual({l1: 0, l2: 0});
  });

  it('preserves null and omitted advanced-activation defaults', () => {
    expect(new ReLU(null).maxValue).toBeUndefined();
    expect(new ReLU().maxValue).toBeUndefined();
    expect(requiredEntry(new LeakyReLU(null).getConfig(), 'alpha')).toBe(0.3);
    expect(requiredEntry(new LeakyReLU().getConfig(), 'alpha')).toBe(0.3);
    expect(requiredEntry(new ELU(null).getConfig(), 'alpha')).toBe(1);
    expect(requiredEntry(new ELU().getConfig(), 'alpha')).toBe(1);
  });
  it('retains valid nested values and rejects sparse and non-plain values', () => {
    const metadata = {labels: ['zero', null, false], count: 0};
    expect(plainObjectCheck(metadata)).toBe(true);
    expect(() => checkUserDefinedMetadata(metadata, 'regression')).not.toThrow();
    expect(plainObjectCheck(new Array<number>(1))).toBe(false);
    expect(plainObjectCheck(new Date(0))).toBe(false);
  });

  it('stops reading object properties at the first invalid value', () => {
    let laterReads = 0;
    const metadata = {
      first: new Date(0),
      get later() {
        laterReads++;
        return 0;
      }
    };
    expect(plainObjectCheck(metadata)).toBe(false);
    expect(laterReads).toBe(0);
  });

  it('serialises a sequential model name and layer configuration order', () => {
    const model = new Sequential({name: 'ordered_config', layers: [
      new ReLU({name: 'first_relu', inputShape: [2]}),
      new ReLU({name: 'second_relu'})
    ]});
    const config = model.getConfig();
    expect(config.name).toBe('ordered_config');
    expect(config.layers.length).toBe(2);
    expect(config.layers.map(layer => requiredEntry(layer, 'className') === 'ReLU'))
        .toEqual([true, true]);
    expect(config.layers.map(layer => JSON.stringify(requiredEntry(layer, 'config'))))
        .toEqual(model.layers.map(layer => JSON.stringify(layer.getConfig())));
  });
});

describe('bidirectional output and mask contracts', () => {
  it('distinguishes omitted merge mode from null and preserves state shapes', () => {
    const merged = new Bidirectional({
      layer: new SimpleRNN({units: 4, returnState: true})
    });
    expect(merged.mergeMode).toBe('concat');
    expect(merged.computeOutputShape([1, 2, 3]))
        .toEqual([[1, 8], [1, 4], [1, 4]]);
    const separate = new Bidirectional({
      layer: new SimpleRNN({units: 4, returnState: true}), mergeMode: null
    });
    expect(separate.computeOutputShape([1, 2, 3]))
        .toEqual([[1, 4], [1, 4], [1, 4], [1, 4]]);
  });
  it('preserves merged and separate output shapes and sequence masks', () => {
    const input = new Tensor([1, 2, 3], 'float32', {}, 201);
    const mask = new Tensor([1, 2], 'bool', {}, 202);
    const merged = new Bidirectional({
      layer: new SimpleRNN({units: 4, returnSequences: true}), mergeMode: 'concat'
    });
    expect(merged.computeOutputShape([1, 2, 3])).toEqual([1, 2, 8]);
    expect(merged.computeMask(input, mask) === mask).toBe(true);
    const separate = new Bidirectional({
      layer: new SimpleRNN({units: 4, returnSequences: true}), mergeMode: null
    });
    expect(separate.computeOutputShape([1, 2, 3]))
        .toEqual([[1, 2, 4], [1, 2, 4]]);
    expect(separate.computeMask(input, mask)).toEqual([mask, mask]);
    const last = new Bidirectional({
      layer: new SimpleRNN({units: 4}), mergeMode: null
    });
    expect(last.computeMask(input, mask)).toEqual([null, null]);
  });
});

describe('layer normalization axis validation', () => {
  it('accepts integer axes and rejects fractional or missing array axes', () => {
    expect(() => new LayerNormalization({axis: -1})).not.toThrow();
    expect(() => new LayerNormalization({axis: [0, -1]})).not.toThrow();
    expect(() => new LayerNormalization({axis: 0.5}))
        .toThrowError(/Expected axis to be an integer/);
    expect(() => new LayerNormalization({axis: [0, 1.5]}))
        .toThrowError(/Expected axis to be an array of integers/);
    expect(() => new LayerNormalization({axis: new Array<number>(1)}))
        .toThrowError(/Expected axis to be an array of integers/);
  });
});

describe('checked recurrent keyword arguments', () => {
  it('preserves concrete tensors and the original state array', () => {
    const mask = new Tensor([1, 2], 'bool', {}, 310);
    const state = new Tensor([1, 2], 'float32', {}, 311);
    const states = [state];
    expect(readRnnMask({mask})).toBe(mask);
    expect(readRnnInitialState({initialState: states})).toBe(states);
    expect(readRnnInitialState({initialState: []})).toEqual([]);
    expect(readRnnInitialState({})).toBeNull();
    expect(readRnnMask(null)).toBeNull();
    expect(readRnnMask({mask: null})).toBeNull();
    expect(readRnnInitialState({initialState: null})).toBeNull();
  });
  it('rejects malformed concrete states and masks', () => {
    expect(() => readRnnMask({mask: 'invalid'}))
        .toThrowError(/mask must be a Tensor/);
    expect(() => readRnnInitialState({initialState: [1]}))
        .toThrowError(/initialState must be an array of Tensors/);
  });
});

describe('callback and resizing regression coverage', () => {
  it('aggregates multiple numeric metrics including zero by batch size', async () => {
    const logger = new BaseLogger();
    logger.setParams({metrics: ['loss', 'acc']});
    await logger.onEpochBegin(0);
    await logger.onBatchEnd(0, {size: 2, loss: 3, acc: 0});
    await logger.onBatchEnd(1, {size: 1, loss: 9, acc: 1});
    const logs: UnresolvedLogs = {};
    await logger.onEpochEnd(0, logs);
    expect(requiredEntry(logs, 'loss')).toBe(5);
    expect(requiredEntry(logs, 'acc')).toBeCloseTo(1 / 3);
  });

  it('resets early stopping patience on improvement', async () => {
    const model = new LayersModel({inputs: [], outputs: []});
    const callback = new EarlyStopping({patience: 2});
    callback.setModel(model);
    await callback.onTrainBegin();
    await callback.onEpochEnd(0, {val_loss: 10});
    await callback.onEpochEnd(1, {val_loss: 11});
    await callback.onEpochEnd(2, {val_loss: 9});
    await callback.onEpochEnd(3, {val_loss: 10});
    expect(model.stopTraining).not.toBe(true);
    await callback.onEpochEnd(4, {val_loss: 10});
    expect(model.stopTraining).toBe(true);
  });

  it('preserves the default and explicit resizing interpolation', () => {
    expect(requiredEntry(new Resizing({height: 2, width: 3}).getConfig(), 'interpolation'))
        .toBe('bilinear');
    expect(requiredEntry(new Resizing({height: 2, width: 3, interpolation: 'nearest'})
        .getConfig(), 'interpolation')).toBe('nearest');
  });
});


describe('shared random resize validation', () => {
  it('preserves symmetric and explicit bounds including zero and minus one', () => {
    expect(randomResizeBounds(0.5)).toEqual([-0.5, 0.5]);
    expect(randomResizeBounds([-1, 0])).toEqual([-1, 0]);
    expect(randomResizeBounds([0, 0])).toEqual([0, 0]);
    expect(requiredEntry(new RandomHeight({factor: [-1, 0]}).getConfig(), 'factor'))
        .toEqual([-1, 0]);
    expect(requiredEntry(new RandomWidth({factor: 0.5}).getConfig(), 'factor'))
        .toBe(0.5);
  });

  it('preserves distinct validation errors in both layers', () => {
    for (const LayerClass of [RandomHeight, RandomWidth]) {
      expect(() => new LayerClass({factor: 0}))
          .toThrowError(/Must be positive number or tuple of 2 numbers/);
      expect(() => new LayerClass({factor: [-2, 0]}))
          .toThrowError(/factor must have values larger than -1/);
      expect(() => new LayerClass({factor: [0.5, 0]}))
          .toThrowError(/factor cannot have upper bound less than lower bound/);
    }
  });
});

describe('Keras registry lookup precedence', () => {
  it('returns explicit custom values before module values', () => {
    const moduleValue = {kind: 'module'};
    const customValue = {kind: 'custom'};
    const modules = {shared: moduleValue, moduleOnly: moduleValue};
    // CG305: Custom registry values are arbitrary objects and the fixture asserts identity and precedence.
    //@cg-expect-error
    expect(deserializeKerasObject('shared', modules, {shared: customValue}) ===
        customValue).toBe(true);
    // CG305: An explicit null registry value is distinct from a missing entry.
    //@cg-expect-error
    expect(deserializeKerasObject('shared', modules, {shared: null}) === null)
        .toBe(true);
    // CG305: The module-only registry value is checked by exact identity.
    //@cg-expect-error
    expect(deserializeKerasObject('moduleOnly', modules) === moduleValue)
        .toBe(true);
    // CG305: The test verifies the missing registry entry throws rather than returning an arbitrary object.
    //@cg-expect-error
    expect(() => deserializeKerasObject('missing', modules))
        .toThrowError(/Unknown object: missing/);
  });

  it('restores the custom registry when either construction path throws', () => {
    class FailingConstructor {
      constructor() { throw new Error('constructor failed'); }
    }
    class RegisteredObject {}
    const marker = {unique: true};
    const custom = {FailedRegistryLeak: marker};
    const config = {className: 'FailedLoad', config: {}};
    // CG305: The failing custom constructor fixture checks the thrown error.
    //@cg-expect-error
    expect(() => deserializeKerasObject(
        config, {FailedLoad: [FailingConstructor, null]}, custom))
        .toThrowError('constructor failed');
    // CG305: The failed registry entry must not leak into subsequent deserialization.
    //@cg-expect-error
    expect(() => deserializeKerasObject('FailedRegistryLeak'))
        .toThrowError(/Unknown object: FailedRegistryLeak/);
    // CG305: The failing custom factory fixture checks the thrown error.
    //@cg-expect-error
    expect(() => deserializeKerasObject(
        config, {FailedLoad: [RegisteredObject, () => {
          throw new Error('fromConfig failed');
        }]}, custom)).toThrowError('fromConfig failed');
    // CG305: The failed registry entry must not leak into subsequent deserialization.
    //@cg-expect-error
    expect(() => deserializeKerasObject('FailedRegistryLeak'))
        .toThrowError(/Unknown object: FailedRegistryLeak/);
  });

  it('selects a custom class before a module class for a config object', () => {
    class ModuleObject {}
    class CustomObject {}
    // CG305: The custom factory can return an arbitrary object; the test checks its actual result.
    //@cg-expect-error
    const result = deserializeKerasObject(
        {className: 'SharedObject', config: {}},
        {SharedObject: [ModuleObject, null]},
        {SharedObject: [CustomObject, null]});
    expect(result instanceof CustomObject).toBe(true);
    // CG305: The missing class fixture deliberately checks runtime rejection.
    //@cg-expect-error
    expect(() => deserializeKerasObject({className: 'MissingObject', config: {}}))
        .toThrowError(/Unknown object: MissingObject/);
  });
});

describe('layer first application and symbolic graph output', () => {
  it('visits a shared graph prefix once while preserving output order', () => {
    const input = Input({shape: [2]});
    const shared = new ReLU({name: 'shared_prefix'});
    const prefix = shared.apply(input) as SymbolicTensor;
    const left = new ReLU({name: 'left_branch'}).apply(prefix) as SymbolicTensor;
    const right = new ReLU({name: 'right_branch'}).apply(prefix) as SymbolicTensor;
    const model = new LayersModel({inputs: input, outputs: [right, left]});
    expect(model.layers.filter(layer => layer === shared)).toEqual([shared]);
    expect(model.outputs).toEqual([right, left]);
    expect(shared.inboundNodes.length).toBe(1);
  });

  it('builds once and retains all symbolic inbound nodes', () => {
    class TrackingLayer extends LayerForTest {
      buildCalls = 0;
      override build(inputShape: Shape|Shape[]) {
        this.buildCalls++;
        super.build(inputShape);
      }
    }
    const layer = new TrackingLayer();
    const input = Input({shape: [2]});
    const first = layer.apply(input);
    const second = layer.apply(input);
    expect(layer.buildCalls).toBe(1);
    expect(layer.inboundNodes.length).toBe(2);
    expect(Array.isArray(first)).toBe(false);
    expect(Array.isArray(second)).toBe(false);
  });
});

describe('custom batch yield scheduling', () => {
  it('uses the injected numeric clock to throttle frame yields', async () => {
    let now = 0;
    const yieldedBatches: number[] = [];
    let frames = 0;
    const callback = new CustomCallback({
      nowFunc: () => now,
      onYield: (_epoch, batch) => {yieldedBatches.push(batch);},
      nextFrameFunc: async () => {frames++;}
    }, 10);

    now = 9;
    await callback.onBatchEnd(0, {});
    expect(frames).toBe(0);
    now = 10;
    await callback.onBatchEnd(1, {});
    now = 19;
    await callback.onBatchEnd(2, {});
    expect(frames).toBe(1);
    now = 20;
    await callback.onBatchEnd(3, {});
    expect(frames).toBe(2);
    expect(yieldedBatches).toEqual([1, 3]);
  });

  it('runs the batch hook before the requested frame and skips never yields', async () => {
    const events: string[] = [];
    const args = {
      onBatchEnd: () => {events.push('batch');},
      nextFrameFunc: async () => {events.push('frame');},
    };
    await new CustomCallback(args, 'batch').onBatchEnd(0, {});
    await new CustomCallback(args, 'never').onBatchEnd(1, {});
    expect(events).toEqual(['batch', 'frame', 'batch']);
  });
});

describe('invalid callback configuration', () => {
  it('rejects onYield when yielding is disabled', () => {
    expect(() => new CustomCallback({onYield: () => {}}, 'never'))
        .toThrowError(/yieldEvery is `never` but you provided an `onYield` callback/);
  });
});


describe('checked layer configuration fixtures', () => {
  it('retains converted fields and validates constructor arguments', () => {
    const layer = new Reshape({targetShape: [2, 3], name: 'fixture'});
    const config = checkedTestConfig(
        convertPythonicToTs(convertTsToPythonic(layer.getConfig())));
    const rebuilt = new Reshape({
      ...config, targetShape: testConfigNumbers(config, 'targetShape')
    });
    expect(rebuilt.getConfig()).toEqual(layer.getConfig());
    expect(testConfigPair(config, 'targetShape')).toEqual([2, 3]);
    const values = {n: 0, enabled: false, format: 'channelsFirst'};
    expect(testConfigNumber(values, 'n')).toBe(0);
    expect(testConfigBoolean(values, 'enabled')).toBe(false);
    expect(testConfigChoice(values, 'format', ['channelsFirst'] as const))
        .toBe('channelsFirst');
  });
  it('rejects invalid configuration shapes and field types', () => {
    expect(() => checkedTestConfig([1])).toThrowError();
    expect(() => testConfigNumber({n: '1'}, 'n')).toThrowError();
    expect(() => testConfigBoolean({enabled: 0}, 'enabled')).toThrowError();
    expect(() => testConfigNumbers({dims: [1, '2']}, 'dims')).toThrowError();
    expect(() => testConfigPair({dims: [1]}, 'dims')).toThrowError();
    expect(() => testConfigChoice({format: 'invalid'}, 'format', ['channelsFirst'] as const))
        .toThrowError();
  });
});

describe('optional layer resolver inputs', () => {
  it('uses the same defaults for omitted and explicit null configuration', () => {
    const omitted = new Dense({units: 2});
    const explicit = new Dense({
      units: 2, activation: null, kernelRegularizer: null,
      biasRegularizer: null, activityRegularizer: null,
      kernelConstraint: null, biasConstraint: null
    });
    for (const layer of [omitted, explicit]) {
      const config = layer.getConfig();
      expect(requiredEntry(config, 'activation')).toBe('linear');
      for (const key of [
        'kernelRegularizer', 'biasRegularizer', 'activityRegularizer',
        'kernelConstraint', 'biasConstraint'
      ]) {
        expect(requiredEntry(config, key)).toBeNull();
      }
    }
  });
});


describe('layer naming and variance scaling defaults', () => {
  it('keeps independent naming counters and reserves generated suffixes', () => {
    expect(getUniqueTensorName('remediation/a')).toBe('remediation/a');
    expect(getUniqueTensorName('remediation/b')).toBe('remediation/b');
    expect(getUniqueTensorName('remediation/a')).toBe('remediation/a_1');
    expect(getUniqueTensorName('remediation/a_1')).toBe('remediation/a_1_1');
    expect(getUniqueTensorName('remediation/b')).toBe('remediation/b_1');
    expect(getUniqueTensorName('remediation/a')).toBe('remediation/a_2');
  });
  it('defaults omitted scale, preserves zero, and rejects negative scale', () => {
    expect(requiredEntry(new VarianceScaling({}).getConfig(), 'scale')).toBe(1);
    expect(requiredEntry(new VarianceScaling({scale: 0}).getConfig(), 'scale')).toBe(0);
    expect(() => new VarianceScaling({scale: -1})).toThrowError(/scale must be a positive float/);
  });
});

describe('shared recurrent layer and cell options', () => {
  it('keeps omitted activations distinct from explicitly null activations', () => {
    for (const Cell of [GRUCell, LSTMCell]) {
      const defaults = new Cell({units: 2}).getConfig();
      expect(requiredEntry(defaults, 'activation')).toBe('tanh');
      expect(requiredEntry(defaults, 'recurrentActivation')).toBe('hardSigmoid');
      const explicit = new Cell({
        units: 2, activation: null, recurrentActivation: null
      }).getConfig();
      expect(requiredEntry(explicit, 'activation')).toBe('linear');
      expect(requiredEntry(explicit, 'recurrentActivation')).toBe('linear');
    }
  });

  it('retains cell options alongside the layer sequence configuration', () => {
    const args: SimpleRNNLayerArgs = {units: 2, useBias: false, dropout: 0, returnSequences: true};
    const cell = new SimpleRNNCell(args);
    const layer = new SimpleRNN({...args});
    expect(requiredTestProperty(cell.getConfig(), 'useBias')).toBe(false);
    expect(requiredTestProperty(layer.getConfig(), 'returnSequences')).toBe(true);
  });
});


describe('shared axis and channel-order configuration', () => {
  it('keeps omitted axes and explicit zero distinct on both wire contracts', () => {
    const softmax: SoftmaxLayerConfig = {axis: 0};
    const concatenate: ConcatenateLayerConfig = {};
    expect(requiredTestProperty(softmax, 'axis')).toBe(0);
    expect(Object.keys(concatenate)).not.toContain('axis');
    concatenate.axis = requiredTestProperty(softmax, 'axis');
    expect(requiredTestProperty(concatenate, 'axis')).toBe(0);
  });

  it('accepts the same channel-order options for distinct layer operations', () => {
    const flattenArgs: FlattenLayerArgs = {dataFormat: 'channelsFirst'};
    const poolingArgs: GlobalPooling2DLayerArgs = flattenArgs;
    expect(new Flatten(flattenArgs).computeOutputShape([2, 3, 4, 5]))
        .toEqual([2, 60]);
    expect(new GlobalMaxPooling2D(poolingArgs).computeOutputShape([2, 3, 4, 5]))
        .toEqual([2, 3]);
  });
});


describe('random resize interpolation validation', () => {
  it('honours the individual layer method set and omitted interpolation', () => {
    const methods = new Set<'nearest'|'bilinear'>(['nearest']);
    expect(() => validateRandomResizeInterpolation('nearest', methods)).not.toThrow();
    expect(() => validateRandomResizeInterpolation(null, methods)).not.toThrow();
    expect(() => validateRandomResizeInterpolation('bilinear', methods))
        .toThrowError('Invalid interpolation parameter: bilinear is not implemented');
  });
});


describe('convolution filter count validation', () => {
  it('rejects zero filters in each convolution rank and separable convolution', () => {
    expect(() => new Conv1D({filters: 0, kernelSize: 1})).toThrowError(/filters/);
    expect(() => new Conv2D({filters: 0, kernelSize: 1})).toThrowError(/filters/);
    expect(() => new Conv3D({filters: 0, kernelSize: 1})).toThrowError(/filters/);
    expect(() => new SeparableConv2D({filters: 0, kernelSize: 1})).toThrowError(/filters/);
  });
});

describe('callback registry isolation', () => {
  it('restores outer registrations after a nested isolated test', () => {
    class First extends BaseLogger {}
    class Second extends BaseLogger {}
    const restoreOuter = CallbackConstructorRegistry.isolateForTest();
    try {
      CallbackConstructorRegistry.registerCallbackConstructor(1, First);
      const restoreInner = CallbackConstructorRegistry.isolateForTest();
      try {
        expect(CallbackConstructorRegistry.createCallbacks(1)).toEqual([]);
        CallbackConstructorRegistry.registerCallbackConstructor(1, Second);
        // CG305: Jasmine constructor matchers accept arbitrary actual objects.
        //@cg-expect-error
        expect(CallbackConstructorRegistry.createCallbacks(1)).toEqual([
          // CG305: Jasmine's instance matcher checks the registered second constructor.
          //@cg-expect-error
          jasmine.any(Second)
        ]);
      } finally {
        restoreInner();
      }
      expect(CallbackConstructorRegistry.createCallbacks(0)).toEqual([]);
      // CG305: Jasmine constructor matchers accept arbitrary actual objects.
      //@cg-expect-error
      expect(CallbackConstructorRegistry.createCallbacks(1)).toEqual([
        // CG305: Jasmine's instance matcher checks the registered first constructor.
        //@cg-expect-error
        jasmine.any(First)
      ]);
    } finally {
      restoreOuter();
    }
  });
});

describe('typed layers utility contracts', () => {
  it('uses the supplied numeric clock and caches the last result', () => {
    let now = 0;
    let calls = 0;
    const wrapped = debounce(() => ++calls, 10, () => now);
    now = 10;
    expect(wrapped()).toBe(1);
    now = 15;
    expect(wrapped()).toBe(1);
    now = 20;
    expect(wrapped()).toBe(2);
  });
});


describe('numeric product and median bounds', () => {
  it('preserves valid subranges and the empty product identity', () => {
    expect(arrayProd([2, 3, 4], 1, 3)).toBe(12);
    expect(arrayProd([2, 3, 4], 1, 1)).toBe(1);
    expect(arrayProd(new Float32Array([2, 0, 4]))).toBe(0);
    expect(Number.isNaN(arrayProd([2], 0, 2))).toBeTrue();
  });
  it('retains odd and even median ordering without modifying input', () => {
    const values = [5, 1, 3];
    expect(median(values)).toBe(3);
    expect(values).toEqual([5, 1, 3]);
    expect(median(new Float32Array([4, 0]))).toBe(2);
    expect(Number.isNaN(median([]))).toBeTrue();
    expect(Number.isNaN(median(new Array<number>(1)))).toBeTrue();
  });
});


describe('recurrent dropout fixture contract', () => {
  it('separates numeric tolerances without changing the source config', () => {
    const config = {dropout: 0, recurrentDropout: 0.2, units: 3};
    expect(splitRecurrentDropoutConfig(config)).toEqual({
      configPrime: {units: 3}, dropout: 0, recurrentDropout: 0.2
    });
    expect(config).toEqual({dropout: 0, recurrentDropout: 0.2, units: 3});
  });
  it('rejects a malformed numeric field', () => {
    expect(() => splitRecurrentDropoutConfig({dropout: '0.1', recurrentDropout: 0}))
        .toThrowError(/numeric configuration field dropout/);
  });
});


describe('symbolic singleton shape compatibility', () => {
  it('uses the original shape for direct and singleton-list inputs', () => {
    const warn = spyOn(console, 'warn');
    for (const batchShape of [[null, 5], [2, 5], [0, 5]]) {
      const layer = new LayerForTest({batchInputShape: [null, 5]});
      const input = Input({batchShape});
      const direct = layer.apply(input);
      const singleton = layer.apply([input]);
      if (!(direct instanceof SymbolicTensor) ||
          !(singleton instanceof SymbolicTensor)) {
        throw new Error('Expected symbolic outputs.');
      }
      expect(singleton.shape).toEqual(direct.shape);
      expect(singleton.shape).toEqual(batchShape);
      expect(layer.inboundNodes.length).toBe(2);
    }
    expect(warn).not.toHaveBeenCalled();
  });

  it('reports the same incompatible shape for both input forms', () => {
    const warn = spyOn(console, 'warn');
    const input = Input({shape: [4]});
    const layer = new LayerForTest({batchInputShape: [null, 5]});
    layer.apply(input);
    layer.apply([input]);
    expect(warn.calls.count()).toBe(2);
    // CG305: The spy records arbitrary warning arguments; both complete argument lists are compared.
    //@cg-expect-error
    expect(warn.calls.argsFor(0)).toEqual(warn.calls.argsFor(1));
    expect(() => layer.apply([])).toThrowError(/must be all/);
  });

  it('keeps null dimensions distinct from missing axis entries', () => {
    const layer = new LayerForTest();
    const shape = new SymbolicTensor('float32', [null, 2], layer, [], {});
    layer.inputSpec = [new InputSpec({axes: {[-1]: 2, 0: 3}})];
    expect(() => layer.checkInput(shape)).not.toThrow();
    const sparse = new SymbolicTensor('float32', new Array<number>(2), layer, [], {});
    expect(() => layer.checkInput(sparse)).toThrowError(/expected axis/);
    layer.inputSpec = [new InputSpec({shape: [3, 2]})];
    expect(() => layer.checkInput(sparse)).not.toThrow();
    layer.inputSpec = [new InputSpec({axes: {0: 0}})];
    expect(() => layer.checkInput(new SymbolicTensor('float32', [0, 2], layer, [], {}))).not.toThrow();
    layer.inputSpec = [new InputSpec({axes: {2: 3}})];
    expect(() => layer.checkInput(shape)).toThrowError(/expected axis/);
  });
});

describe('loss weight validation order', () => {
  it('preserves zero, output order, and independent list storage', () => {
    expect(standardizeLossWeights(0, ['a'])).toEqual([0]);
    expect(standardizeLossWeights({b: 2, a: 0}, ['a', 'b'])).toEqual([0, 2]);
    const weights = [0, 2];
    const normalized = standardizeLossWeights(weights, ['a', 'b']);
    expect(normalized).toEqual(weights);
    expect(normalized).not.toBe(weights);
  });
  it('reports all missing outputs before malformed present weights', () => {
    const weights: {[key: string]: number} = {};
    Reflect.set(weights, 'a', 'invalid');
    expect(() => standardizeLossWeights(weights, ['a', 'b', 'c']))
        .toThrowError(/missing output\(s\): b,c/);
    expect(() => standardizeLossWeights({...weights, extra: 0}, ['a', 'b']))
        .toThrowError(/Unknown output.*extra/);
  });
});

describe('custom callback frame receiver', () => {
  it('invokes the injected frame function with the callback instance as receiver', async () => {
    const receivers: CustomCallback[] = [];
    const callback = new CustomCallback({
      nextFrameFunc: function(this: CustomCallback) { receivers.push(this); }
    }, 'batch');
    await callback.onBatchEnd(0, {});
    expect(receivers).toEqual([callback]);
  });
});

describe('Keras custom config factory result', () => {
  it('preserves arbitrary custom factory results and fast initialization arguments', () => {
    class RegisteredObject {}
    const custom = {marker: {kind: 'custom'}};
    const config = {className: 'Factory', config: {}};
    const factory = jasmine.createSpy('factory').and.returnValue(17);
    // CG305: The custom factory result is checked against its expected value.
    //@cg-expect-error
    expect(deserializeKerasObject(config, {Factory: [RegisteredObject, factory]},
        custom, 'object', true) === 17).toBe(true);
    expect(factory).toHaveBeenCalledOnceWith(RegisteredObject, config.config, custom, true);
  });
});

describe('shared layer option contracts', () => {
  it('preserves optional affine weight options and distinct recurrent options', () => {
    const dense: DenseLayerConfig = {units: 2, use_bias: false};
    const recurrent: SimpleRNNCellConfig = {...dense, recurrent_dropout: 0.2};
    expect(recurrent.units).toBe(2);
    expect(requiredTestProperty(recurrent, 'use_bias')).toBe(false);
    expect(requiredTestProperty(recurrent, 'recurrent_dropout')).toBe(0.2);
    expect(Object.keys(recurrent)).toEqual(['units', 'use_bias', 'recurrent_dropout']);
  });

  it('retains convolution geometry and optional activation coefficients', () => {
    const geometry: ConvLayerArgs = {filters: 2, kernelSize: [2, 3], padding: 'same'};
    const cell = new ConvLSTM2DCell({filters: geometry.filters, kernelSize: geometry.kernelSize,
      padding: 'same'});
    expect(requiredEntry(cell.getConfig(), 'kernelSize')).toEqual([2, 3]);
    const leaky: LeakyReLULayerArgs = {};
    const elu: ELULayerArgs = {alpha: 1};
    expect(Object.keys(leaky)).toEqual([]);
    expect(requiredTestProperty(elu, 'alpha')).toBe(1);
  });
});

describe('regularizer coefficient defaults', () => {
  it('retains zero and defaults missing coefficients independently', () => {
    expect(new L1L2().getConfig()).toEqual({l1: 0.01, l2: 0.01});
    expect(new L1L2({l1: 0}).getConfig()).toEqual({l1: 0, l2: 0.01});
    expect(new L1L2({l2: 0}).getConfig()).toEqual({l1: 0.01, l2: 0});
    expect(l1().getConfig()).toEqual({l1: 0.01, l2: 0});
  });
});

describe('dynamic UID contract', () => {
  it('retains numeric coercion and order for arbitrary ID-bearing objects', () => {
    expect(objectListUid([{id: -3}, {id: '-4'}, {id: false}])).toBe('3, 4, 0');
    expect(objectListUid({id: {valueOf: () => -7}})).toBe('7');
    expect(objectListUid({id: 'invalid'})).toBe('NaN');
    expect(objectListUid([])).toBe('');
  });
  it('retains inherited IDs and the getter receiver', () => {
    const parent = {get id() { return this.value; }, value: -1};
    const child = {};
    expect(Reflect.setPrototypeOf(child, parent)).toBeTrue();
    Object.defineProperty(child, 'value', {value: -9});
    expect(objectListUid(child)).toBe('9');
  });
  it('retains repeated reads of accessor-backed IDs', () => {
    let reads = 0;
    const item = {get id() { return ++reads; }};
    expect(objectListUid(item)).toBe('2');
    expect(reads).toBe(2);
  });
  it('retains missing-ID and native coercion failures', () => {
    expect(() => objectListUid({})).toThrowError(/without an id/);
    expect(() => objectListUid({id: null})).toThrowError(/without an id/);
    expect(() => objectListUid(null)).toThrowError(TypeError);
    expect(() => objectListUid({id: Symbol('id')})).toThrowError(TypeError);
  });
});

describe('shape and serialization presence contracts', () => {
  it('distinguishes nested shapes from empty or sparse ordinary shapes', () => {
    const sparse = new Array<number>(2);
    expect(isArrayOfShapes([])).toBeFalse();
    expect(isArrayOfShapes(sparse)).toBeFalse();
    expect(normalizeShapeList([])).toEqual([]);
    expect(getExactlyOneShape(sparse)).toBe(sparse);
    expect(normalizeShapeList([null, 2])).toEqual([[null, 2]]);
    expect(getExactlyOneShape([[null, 2]])).toEqual([null, 2]);
  });
  it('preserves the different handling of sparse Pythonic and TS arrays', () => {
    const sparse = new Array<number>(2);
    sparse[1] = 0;
    expect(convertTsToPythonic(sparse)).toEqual([null, 0]);
    expect(() => convertPythonicToTs(sparse)).toThrowError(TypeError);
  });
});


describe('mutable factory alias contracts', () => {
  it('distinguishes inherited aliases, present undefined and null from absent names', () => {
    const name = 'CG305AliasFixture';
    const registries = [
      {registry: INITIALIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP, resolve: getInitializer,
        target: 'Zeros'},
      {registry: CONSTRAINT_IDENTIFIER_REGISTRY_SYMBOL_MAP, resolve: getConstraint,
        target: 'NonNeg'},
      {registry: REGULARIZER_IDENTIFIER_REGISTRY_SYMBOL_MAP, resolve: getRegularizer,
        target: 'L1L2'}
    ];
    for (const {registry, resolve, target} of registries) {
      const original = Reflect.getPrototypeOf(registry);
      const inherited = {};
      let reads = 0;
      Object.defineProperty(inherited, name, {get: function() {
        expect(this === registry).toBeTrue();
        reads++;
        return target;
      }});
      expect(Reflect.setPrototypeOf(registry, inherited)).toBeTrue();
      try {
        expect(resolve(name).getClassName()).toBe(target);
        expect(reads).toBe(1);
        Object.defineProperty(registry, name, {configurable: true});
        expect(() => resolve(name)).toThrowError(/Improper config format: {"config":{}}/);
        Object.defineProperty(registry, name, {value: null});
        expect(() => resolve(name)).toThrowError(/Improper config format: {"className":null,"config":{}}/);
        expect(reads).toBe(1);
        Reflect.deleteProperty(registry, name);
        expect(Reflect.setPrototypeOf(registry, original)).toBeTrue();
        expect(() => resolve(name)).toThrowError(/Unknown .*CG305AliasFixture/);
        expect(resolve(target).getClassName()).toBe(target);
      } finally {
        Reflect.deleteProperty(registry, name);
        expect(Reflect.setPrototypeOf(registry, original)).toBeTrue();
      }
    }
  });
});

describe('metadata reflection contracts', () => {
  it('preserves proxy prototype and property read order, including the first invalid value', () => {
    const events: string[] = [];
    const metadata = new Proxy({first: false, second: new Date(0), later: 7}, {
      getPrototypeOf(target) {
        events.push('prototype');
        return Reflect.getPrototypeOf(target);
      },
      ownKeys(target) {
        events.push('keys');
        return Reflect.ownKeys(target);
      },
      get(target, key) {
        events.push(String(key));
        switch (key) {
          case 'first': return target.first;
          case 'second': return target.second;
          case 'later': return target.later;
          default: throw new Error('Unexpected metadata read: ' + String(key));
        }
      }
    });
    expect(() => checkUserDefinedMetadata(metadata, 'fixture')).toThrowError(
        /expected to be a JSON object/);
    expect(events).toEqual(['prototype', 'prototype', 'keys', 'first', 'second']);
  });

  it('validates values yielded by custom array iterators rather than indexed contents', () => {
    const values = [new Date(0)];
    Object.defineProperty(values, Symbol.iterator, {
      configurable: true,
      value: function*(): Generator<false|null, void, void> { yield false; yield null; }
    });
    expect(plainObjectCheck(values)).toBeTrue();
    Object.defineProperty(values, Symbol.iterator, {
      value: function*(): Generator<Date, void, void> { yield new Date(0); }
    });
    expect(plainObjectCheck(values)).toBeFalse();
  });
});

describe('class weight presence and evaluation order', () => {
  it('retains undefined, null and inherited entries in output order', () => {
    const first = {0: 2};
    const inherited = {1: 3};
    const reads: string[] = [];
    const map = {
      get first() { reads.push('first'); return first; }
    };
    Object.defineProperty(map, 'unset', {get() { reads.push('unset'); }});
    Object.defineProperty(map, 'empty', {get() { reads.push('empty'); return null; }});
    expect(Reflect.setPrototypeOf(map, {get inherited() { reads.push('inherited'); return inherited; }})).toBeTrue();
    const result = standardizeClassWeights(map, ['inherited', 'missing', 'unset', 'empty', 'first']);
    expect(reads).toEqual(['first', 'inherited', 'unset', 'empty', 'first']);
    expect(requiredElement(result, 0)).toBe(inherited);
    expect(JSON.stringify(result)).toBe('[{"1":3},null,null,null,{"0":2}]');
    expect(Object.keys(result)).toEqual(['0', '1', '2', '3', '4']);
    expect(Object.getOwnPropertyDescriptor(result, '1') ?? null).toEqual({value: null, writable: true, enumerable: true, configurable: true});
    expect(Object.getOwnPropertyDescriptor(result, '2') ?? null).toEqual((Object.getOwnPropertyDescriptor(Object.defineProperty({}, '0', {
          writable: true, enumerable: true, configurable: true
        }), '0') ?? null));
    const single = standardizeClassWeights(map, ['unset']);
    expect(JSON.stringify(single)).toBe('[null]');
    expect(Object.getOwnPropertyDescriptor(single, '0') ?? null).toEqual((Object.getOwnPropertyDescriptor(result, '2') ?? null));
  });

  it('accepts null as an object-valued first weight and rejects an undefined first weight', () => {
    expect(standardizeClassWeights({first: null}, ['first', 'second'])).toEqual([null, null]);
    const map = {};
    Object.defineProperty(map, 'first', {enumerable: true});
    expect(() => standardizeClassWeights(map, ['first', 'second']))
        .toThrowError(/model has multiple/);
    const thrown = new Error('first weight getter');
    Object.defineProperty(map, 'throwing', {enumerable: true, get() { throw thrown; }});
    // The first undefined weight triggers the existing diagnostic serialization,
    // which subsequently reads the throwing getter.
    expect(() => standardizeClassWeights(map, ['first', 'second'])).toThrow(thrown);
  });
});


describe('training-mode and callback lookup contracts', () => {
  it('reads inherited training once and validates only present non-null values', () => {
    expect(trainingMode(null)).toBeFalse();
    expect(trainingMode({})).toBeFalse();
    expect(trainingMode({training: null})).toBeFalse();
    const unset = {};
    Object.defineProperty(unset, 'training', {
      writable: true, enumerable: true, configurable: true
    });
    expect(trainingMode(unset)).toBeFalse();
    const reads: string[] = [];
    const kwargs: Kwargs = {};
    const proto = {};
    Object.defineProperty(proto, 'training', {
      get() {
        expect(Object.is(this, kwargs)).toBeTrue();
        reads.push('training');
        return false;
      }
    });
    expect(Reflect.setPrototypeOf(kwargs, proto)).toBeTrue();
    expect(trainingMode(kwargs)).toBeFalse();
    expect(reads).toEqual(['training']);
    expect(trainingMode({training: true})).toBeTrue();
    for (const value of [0, '', [], {}]) {
      expect(() => trainingMode({training: value}))
          .toThrowError('The training argument must be a boolean.');
    }
  });

  it('does not read metrics for absent logs and retains inherited metric order', async () => {
    const logger = new BaseLogger();
    await logger.onEpochBegin(0);
    await logger.onBatchEnd(0, {size: 2, loss: 4, acc: 0});
    const reads: string[] = [];
    const params = {};
    const proto = {};
    Object.defineProperty(proto, 'metrics', {
      get() {
        expect(Object.is(this, params)).toBeTrue();
        reads.push('metrics');
        return ['acc', 'loss', 'missing'];
      }
    });
    expect(Reflect.setPrototypeOf(params, proto)).toBeTrue();
    logger.setParams(params);
    await logger.onEpochEnd(0);
    expect(reads).toEqual([]);
    const logs: UnresolvedLogs = {};
    await logger.onEpochEnd(0, logs);
    expect(reads).toEqual(['metrics']);
    expect(Object.keys(logs)).toEqual(['acc', 'loss']);
    expect(logs).toEqual({acc: 0, loss: 4});
    logger.setParams({});
    expect((await fixtureChecks.rejectedError(logger.onEpochEnd(0, {}))) instanceof TypeError).toBeTrue();
  });

  it('preserves the bind receiver, clock order and rejected frame callback', async () => {
    const events: string[] = [];
    const failure = new Error('frame failure');
    const method = CustomCallback.prototype.maybeWait;
    const original = Object.getOwnPropertyDescriptor(method, 'bind') ?? null;
    Object.defineProperty(method, 'bind', {
      configurable: true,
      value(receiver: CustomCallback) {
        expect(Object.is(this, method)).toBeTrue();
        events.push('bind');
        return (epoch: number, batch: number, logs: UnresolvedLogs) =>
            Reflect.apply(method, receiver, [epoch, batch, logs]);
      }
    });
    try {
      let now = 0;
      const callback = new CustomCallback({
        nowFunc: () => {events.push('clock'); return now;},
        onYield: function(this: CustomCallback) {
          expect(Object.is(this, callback)).toBeTrue();
          events.push('yield');
        },
        nextFrameFunc: function(this: CustomCallback) {
          expect(Object.is(this, callback)).toBeTrue();
          events.push('frame');
          return Promise.reject(failure);
        }
      }, 10);
      expect(events).toEqual(['bind', 'clock']);
      now = 10;
      expect(await fixtureChecks.rejectedError(callback.onBatchEnd(1, {}))).toEqual(failure);
      expect(events).toEqual(['bind', 'clock', 'clock', 'yield', 'frame']);
    } finally {
      if (original == null) {Reflect.deleteProperty(method, 'bind');}
      else {Object.defineProperty(method, 'bind', original);}
    }
  });
});

describe('training lookup and cleanup ordering', () => {
  it('retains loss registry priority and stops before a later metric getter', () => {
    const marker = (actual: Tensor, predicted: Tensor) => actual;
    const reads: string[] = [];
    Object.defineProperty(lossesMap, 'fixtureLoss', {
      configurable: true, enumerable: true,
      get() {reads.push('loss'); return marker;}
    });
    Object.defineProperty(metricsMap, 'fixtureMetric', {
      configurable: true, enumerable: true,
      get() {reads.push('metric'); return marker;}
    });
    try {
      expect(getLossOrMetricName(marker)).toBe('fixtureLoss');
      expect(reads).toEqual(['loss']);
      Reflect.deleteProperty(lossesMap, 'fixtureLoss');
      expect(getLossOrMetricName(marker)).toBe('fixtureMetric');
      expect(reads).toEqual(['loss', 'metric']);
    } finally {
      Reflect.deleteProperty(lossesMap, 'fixtureLoss');
      Reflect.deleteProperty(metricsMap, 'fixtureMetric');
    }
  });

  it('re-reads a loss after its missing warning, in output order', () => {
    const input = Input({shape: [2]});
    const left = new ReLU({name: 'loss_left'}).apply(input) as SymbolicTensor;
    const right = new ReLU({name: 'loss_right'}).apply(input) as SymbolicTensor;
    const model = new LayersModel({inputs: input, outputs: [left, right]});
    const optimizer = jasmine.createSpyObj<Optimizer>('optimizer',
        ['minimize', 'computeGradients', 'applyGradients']);
    const reads: string[] = [];
    let first = true;
    const loss: {[key: string]: string} = {};
    const leftName = requiredElement(model.outputNames, 0);
    const rightName = requiredElement(model.outputNames, 1);
    const proto = {};
    Object.defineProperty(proto, leftName, {
      enumerable: true,
      get(): string {
        expect(Object.is(this, loss)).toBeTrue();
        reads.push('left');
        if (first) {first = false; return null;}
        return 'meanSquaredError';
      }
    });
    expect(Reflect.setPrototypeOf(loss, proto)).toBeTrue();
    Object.defineProperty(loss, rightName, {
      enumerable: true,
      get() {reads.push('right'); return 'meanAbsoluteError';}
    });
    const warn = spyOn(console, 'warn').and.callFake(() => {reads.push('warn');});
    model.compile({optimizer, loss});
    expect(reads).toEqual(['left', 'warn', 'left', 'right', 'right']);
    expect(warn.calls.count()).toBe(1);
    expect(model.lossFunctions).toEqual([getLoss('meanSquaredError'), getLoss('meanAbsoluteError')]);
    expect(model.metricsNames).toEqual(['loss', leftName + '_loss', rightName + '_loss']);
  });

  it('visits inherited tensor entries before disposal and retains native missing-value errors', () => {
    const retained = new Tensor([1], 'float32', {}, 801);
    const added = new Tensor([1], 'float32', {}, 802);
    const events: string[] = [];
    const disposed = spyOn(added, 'dispose').and.callFake(() => {events.push('dispose');});
    const container = {added};
    const proto = {};
    Object.defineProperty(proto, 'retained', {
      enumerable: true,
      get() {events.push('inherited'); return retained;}
    });
    expect(Reflect.setPrototypeOf(container, proto)).toBeTrue();
    disposeNewTensors(container, retained);
    expect(events).toEqual(['inherited', 'dispose']);
    disposed.calls.reset();
    Object.defineProperty(proto, 'missing', {enumerable: true});
    expect(() => disposeNewTensors(container, retained)).toThrowError(TypeError);
    expect(disposed.calls.count()).toBe(0);
  });
});

describe('summary and shape bounds compatibility', () => {
  it('keeps defaults and sparse columns without changing supplied positions', () => {
    const model = new Sequential({layers: [new ReLU({inputShape: [2], name: 'bounds_relu'})]});
    const defaults: string[] = [];
    const explicit: string[] = [];
    printSummary(model, () => 0, null, null, line => defaults.push(line));
    printSummary(model, () => 0, 0, null, line => explicit.push(line));
    expect(defaults).toEqual(explicit);
    const positions = [20, 40, 60, 80];
    Reflect.deleteProperty(positions, '1');
    const before = Object.keys(positions);
    const rows: string[] = [];
    printSummary(model, () => 0, 80, positions, line => rows.push(line));
    expect(Object.keys(positions)).toEqual(before);
    // A missing column end leaves the field unpadded; the following field
    // replaces its final character, as in the published baseline.
    expect(requiredElement(rows, 1)).toBe(
        'Layer (type)        Input Shap Output shape                 Param #             ');
    expect(rows).toContain('Total params: 0');
    expect(arrayProd([2, 3, 4], null, null)).toBe(24);
    expect(arrayProd([2, 3, 4], 0, 0)).toBe(1);
  });
});
