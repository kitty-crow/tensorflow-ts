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
import * as tfc from '@tensorflow/tfjs-core';
import {io, scalar, Tensor} from '@tensorflow/tfjs-core';

import * as tensorflow from '../data/compiled_api';
import {deregisterOp, registerOp} from '../operations/custom_op/register';
import {RecursiveSpy, spyOnAllFunctions} from '../operations/executors/spy_ops';
import {GraphNode} from '../operations/types';

import {GraphModel, loadGraphModel, loadGraphModelSync} from './graph_model';
import {HASH_TABLE_MODEL_V2} from './test_data/hash_table_v2_model_loader';
import {STRUCTURED_OUTPUTS_MODEL} from './test_data/structured_outputs_model_loader';
// tslint:disable-next-line: no-imports-from-dist
import {expectArrayBuffersEqual, requiredTestProperty, requiredTestErrorMessage, requiredTestEntry, requiredTestElement} from '@tensorflow/tfjs-core/dist/test_util';

const HOST = 'http://example.org';
const MODEL_URL = `${HOST}/model.json`;
const RELATIVE_MODEL_URL = '/path/model.pb';
let model: GraphModel;
const bias = tfc.tensor1d([1], 'int32');

const weightsManifest: tfc.io.WeightsManifestEntry[] =
    [{'name': 'Const', 'dtype': 'int32', 'shape': [1]}];

const weightsManifestWithInitializer: tfc.io.WeightsManifestEntry[] = [
  {'dtype': 'string', 'name': 'transform/keys', 'shape': [1]},
  {'dtype': 'float32', 'name': 'transform/values', 'shape': [1]}
];

const SIMPLE_MODEL: tensorflow.IGraphDef = {
  node: [
    {
      name: 'Input',
      op: 'Placeholder',
      attr: {
        dtype: {
          type: tensorflow.DataType.DT_INT32,
        },
        shape: {shape: {dim: [{size: -1}, {size: 1}]}}
      }
    },
    {
      name: 'Const',
      op: 'Const',
      attr: {
        dtype: {type: tensorflow.DataType.DT_INT32},
        value: {
          tensor: {
            dtype: tensorflow.DataType.DT_INT32,
            tensorShape: {dim: [{size: 1}]},
          }
        },
        index: {i: 0},
        length: {i: 4}
      }
    },
    {name: 'Add1', op: 'Add', input: ['Input', 'Const'], attr: {}},
    {name: 'Add', op: 'Add', input: ['Add1', 'Const'], attr: {}}
  ],
  versions: {producer: 1.0, minConsumer: 3}
};

const CONTROL_FLOW_MODEL: tensorflow.IGraphDef = {
  node: [
    {
      name: 'Input',
      op: 'Placeholder',
      attr: {
        dtype: {
          type: tensorflow.DataType.DT_INT32,
        },
        shape: {shape: {dim: [{size: -1}, {size: 1}]}}
      }
    },
    {name: 'Enter', op: 'Enter', attr: {}, input: ['Input']},
  ],
  versions: {producer: 1.0, minConsumer: 3}
};

const DYNAMIC_SHAPE_MODEL: tensorflow.IGraphDef = {
  node: [
    {
      name: 'Input',
      op: 'Placeholder',
      attr: {
        dtype: {
          type: tensorflow.DataType.DT_BOOL,
        },
        shape: {shape: {dim: [{size: -1}, {size: 1}]}}
      }
    },
    {name: 'Where', op: 'Where', attr: {}, input: ['Input']}
  ],
  versions: {producer: 1.0, minConsumer: 3}
};

const SIGNATURE: tensorflow.ISignatureDef = {
  inputs: {x: {name: 'Input:0', dtype: tensorflow.DataType.DT_INT32}},
  outputs: {y: {name: 'Add:0', dtype: tensorflow.DataType.DT_INT32}}
};
const SIMPLE_HTTP_MODEL_LOADER = {
  load: async () => {
    return {
      modelTopology: SIMPLE_MODEL,
      weightSpecs: weightsManifest,
      weightData: bias.dataSync(),
      format: 'tfjs-graph-model',
      generatedBy: '1.15',
      convertedBy: '1.3.1',
      userDefinedMetadata: {signature: SIGNATURE}
    };
  }
};

const SIMPLE_STREAMING_MODEL_LOADER = {
  load: async () => {
    return {
      modelTopology: SIMPLE_MODEL,
      weightSpecs: weightsManifest,
      getWeightStream: () => {
        const data = bias.dataSync();
        const blob = new Blob([data]);
        return blob.stream();
      },
      format: 'tfjs-graph-model',
      generatedBy: '1.15',
      convertedBy: '1.3.1',
      userDefinedMetadata: {signature: SIGNATURE}
    };
  }
};

const NO_INPUT_SIGNATURE_MODEL_LOADER = {
  load: async () => {
    return {
      modelTopology: SIMPLE_MODEL,
      weightSpecs: weightsManifest,
      weightData: bias.dataSync(),
      format: 'tfjs-graph-model',
      generatedBy: '1.15',
      convertedBy: '1.3.1',
      // CG305: The graph metadata fixture forwards the optional signature output map.
      //@cg-expect-error
      userDefinedMetadata: {signature: {outputs: SIGNATURE.outputs}}
    };
  }
};

const CUSTOM_OP_MODEL: tensorflow.IGraphDef = {
  node: [
    {
      name: 'Input',
      op: 'Placeholder',
      attr: {
        dtype: {
          type: tensorflow.DataType.DT_INT32,
        },
        shape: {shape: {dim: [{size: -1}, {size: 1}]}}
      }
    },
    {
      name: 'Const',
      op: 'Const',
      attr: {
        dtype: {type: tensorflow.DataType.DT_INT32},
        value: {
          tensor: {
            dtype: tensorflow.DataType.DT_INT32,
            tensorShape: {dim: [{size: 1}]},
          }
        },
        index: {i: 0},
        length: {i: 4}
      }
    },
    {name: 'Add1', op: 'Add', input: ['Input', 'Const'], attr: {}},
    {name: 'CustomOp', op: 'CustomOp', input: ['Add1'], attr: {}}
  ],
  versions: {producer: 1.0, minConsumer: 3}
};

const CUSTOM_HTTP_MODEL_LOADER = {
  load: async () => {
    return {
      modelTopology: CUSTOM_OP_MODEL,
      weightSpecs: weightsManifest,
      weightData: bias.dataSync(),
      format: 'tfjs-graph-model',
      generatedBy: '1.15',
      convertedBy: '1.3.1'
    };
  }
};

const CONTROL_SIGNATURE: tensorflow.ISignatureDef = {
  inputs: {x: {name: 'Input:0', dtype: tensorflow.DataType.DT_INT32}},
  outputs: {y: {name: 'Enter:0', dtype: tensorflow.DataType.DT_INT32}}
};
const CONTROL_FLOW_HTTP_MODEL_LOADER = {
  load: async () => {
    return {
      modelTopology: CONTROL_FLOW_MODEL,
      weightSpecs: weightsManifest,
      weightData: bias.dataSync(),
      userDefinedMetadata: {signature: CONTROL_SIGNATURE},
      format: 'tfjs-graph-model',
      generatedBy: '1.15',
      convertedBy: '1.3.1'
    };
  }
};

const STRUCTURED_OUTPUTS_MODEL_LOADER = {
  load: async () => {
    return STRUCTURED_OUTPUTS_MODEL;
  }
};

const INITIALIZER_GRAPHDEF: tensorflow.IGraphDef = {
  node: [
    {
      name: 'transform/values',
      op: 'Const',
      attr: {
        dtype: {type: tensorflow.DataType.DT_FLOAT},
        value: {
          tensor: {
            dtype: tensorflow.DataType.DT_FLOAT,
            tensorShape: {dim: [{size: 1}]}
          }
        }
      }
    },
    {
      name: 'transform/keys',
      op: 'Const',
      attr: {
        dtype: {type: tensorflow.DataType.DT_STRING},
        value: {
          tensor: {
            dtype: tensorflow.DataType.DT_STRING,
            tensorShape: {dim: [{size: 1}]}
          }
        }
      }
    },
    {
      name: 'transform/hash_table',
      op: 'HashTableV2',
      attr: {
        value_dtype: {type: tensorflow.DataType.DT_FLOAT},
        use_node_name_sharing: {b: false},
        key_dtype: {type: tensorflow.DataType.DT_STRING},
        container: {s: ''},
        shared_name: {s: 'dGFibGVuYW1l' /* base64 'tablename' */}
      }
    },
    {
      name: 'transform/key_value_init/LookupTableImportV2',
      op: 'LookupTableImportV2',
      input: ['transform/hash_table', 'transform/keys', 'transform/values'],
      attr: {
        Tin: {type: tensorflow.DataType.DT_FLOAT},
        Tout: {type: tensorflow.DataType.DT_STRING}
      }
    }
  ],
  versions: {producer: 1.0, minConsumer: 3}
};

const HASH_TABLE_MODEL: tensorflow.IGraphDef = {
  node: [
    {
      name: 'Input',
      op: 'Placeholder',
      attr: {
        dtype: {
          type: tensorflow.DataType.DT_STRING,
        },
        shape: {shape: {dim: [{size: 1}]}}
      }
    },
    {
      name: 'Input_1',
      op: 'Placeholder',
      attr: {
        dtype: {
          type: tensorflow.DataType.DT_FLOAT,
        },
        shape: {shape: {dim: [{size: 1}]}}
      }
    },
    {
      name: 'transform/hash_table',
      op: 'HashTableV2',
      input: [],
      attr: {
        value_dtype: {type: tensorflow.DataType.DT_FLOAT},
        use_node_name_sharing: {b: false},
        key_dtype: {type: tensorflow.DataType.DT_STRING},
        container: {s: ''},
        shared_name: {s: 'dGFibGVuYW1l' /* base64 'tablename' */}
      }
    },
    {
      name: 'LookupTableFindV2',
      op: 'LookupTableFindV2',
      input: ['transform/hash_table', 'Input', 'Input_1'],
      attr: {}
    }
  ],
  versions: {producer: 1.0, minConsumer: 3}
};

const HASH_TABLE_SIGNATURE: tensorflow.ISignatureDef = {
  inputs: {
    keys: {name: 'Input:0', dtype: tensorflow.DataType.DT_STRING},
    defaultValues: {name: 'Input_1:0', dtype: tensorflow.DataType.DT_FLOAT}
  },
  outputs: {
    values: {name: 'LookupTableFindV2:0', dtype: tensorflow.DataType.DT_FLOAT}
  }
};
const HASHTABLE_V1_HTTP_MODEL_LOADER = {
  load: async () => {
    return {
      modelTopology: HASH_TABLE_MODEL,
      weightSpecs: weightsManifestWithInitializer,
      weightData: new ArrayBuffer(16),
      format: 'tfjs-graph-model',
      generatedBy: '1.15',
      convertedBy: '2.4',
      userDefinedMetadata: {signature: HASH_TABLE_SIGNATURE},
      modelInitializer: INITIALIZER_GRAPHDEF
    };
  }
};

const HASHTABLE_V2_MODEL_LOADER = {
  load: async () => {
    return HASH_TABLE_MODEL_V2;
  }
};

class IOHandlerForTest implements tfc.io.IOHandler {
  savedArtifacts: tfc.io.ModelArtifacts;

  async save(modelArtifacts: tfc.io.ModelArtifacts):
      Promise<tfc.io.SaveResult> {
    this.savedArtifacts = modelArtifacts;
    return {modelArtifactsInfo: null};
  }
}

describe('loadSync', () => {
  let artifacts: io.ModelArtifacts;

  beforeEach(() => {
    model = new GraphModel(MODEL_URL);
    artifacts = {
      format: 'graph-model',
      generatedBy: '0.0.0',
      modelTopology: SIMPLE_MODEL,
      weightSpecs: weightsManifest,
      weightData: new Int32Array([5]).buffer
    };
  });

  it('Can load old model.', () => {
    artifacts.convertedBy = 'TensorFlow.js Converter v1.3.2';
    artifacts.userDefinedMetadata = {signature: SIGNATURE};
    const loaded = model.loadSync(artifacts);

    expect(loaded).toBe(true);
    expect(model.modelSignature).toEqual(SIGNATURE);
  });

  it('Can load new model.', () => {
    artifacts.convertedBy = 'TensorFlow.js Converter v2.8.0';
    artifacts.signature = SIGNATURE;
    const loaded = model.loadSync(artifacts);

    expect(loaded).toBe(true);
    expect(model.modelSignature).toEqual(SIGNATURE);
  });

  it('preserves metadata signature precedence and reads graph versions once', () => {
    let versionReads = 0;
    artifacts.modelTopology = {
      ...SIMPLE_MODEL,
      get versions() {
        if (++versionReads !== 1) {
          throw new Error('Graph versions read more than once');
        }
        return {producer: 1, minConsumer: 3};
      }
    };
    artifacts.signature = {};
    artifacts.userDefinedMetadata = {signature: SIGNATURE};
    expect(model.loadSync(artifacts)).toBeTrue();
    try {
      expect(versionReads).toBe(1);
      expect(model.modelVersion).toBe('1.3');
      expect(model.modelSignature).toBe(SIGNATURE);
    } finally {
      model.dispose();
    }
  });

  it('preserves absent and null version components', () => {
    artifacts.modelTopology = {
      ...SIMPLE_MODEL, versions: {producer: null}
    };
    expect(model.loadSync(artifacts)).toBeTrue();
    try {
      expect(model.modelVersion).toBe('null.undefined');
    } finally {
      model.dispose();
    }
  });

  it('reads the optional initializer graph once', () => {
    let reads = 0;
    Object.defineProperty(artifacts, 'modelInitializer', {
      get() {
        if (++reads !== 1) {
          throw new Error('Initializer read more than once');
        }
        return {node: [], versions: {}};
      }
    });
    expect(model.loadSync(artifacts)).toBeTrue();
    try {
      expect(reads).toBe(1);
    } finally {
      model.dispose();
    }
  });

  it('Can load model without signature.', () => {
    const loaded = model.loadSync(artifacts);

    expect(loaded).toBe(true);
    expect(model.modelSignature).toBeUndefined();
  });

  it('Can load model with structured_outputs.', () => {
    artifacts.convertedBy = 'TensorFlow.js Converter v3.19.0';
    artifacts.userDefinedMetadata = {structuredOutputKeys: ['a', 'b', 'c']};
    const loaded = model.loadSync(artifacts);

    expect(loaded).toBe(true);
    expect(model.modelStructuredOutputKeys).toEqual(['a', 'b', 'c']);
  });

  it('Can load model with different convertedBy language.', () => {
    artifacts.convertedBy = '1.3.2';
    artifacts.userDefinedMetadata = {signature: SIGNATURE};
    const loaded = model.loadSync(artifacts);

    expect(loaded).toBe(true);
    expect(model.modelSignature).toEqual(SIGNATURE);
  });
});

describe('loadGraphModel', () => {
  let spyIo: RecursiveSpy<typeof io>;

  beforeEach(() => {
    spyIo = spyOnAllFunctions(io);
  });

  it('Pass a custom io handler', async () => {
    const customLoader: tfc.io.IOHandler = {
      load: async () => {
        return {
          modelTopology: SIMPLE_MODEL,
          weightSpecs: weightsManifest,
          weightData: new Int32Array([5]).buffer,
        };
      }
    };
    const model = await loadGraphModel(customLoader);
    expect(model).toBeDefined();
    const bias = requiredTestElement(requiredTestEntry(model.weights, 'Const'), 0);
    expect(bias.dtype).toBe('int32');
    expect(bias.dataSync()).toEqual(new Int32Array([5]));
  });

  it('Expect an error when moderUrl is null', async () => {
    // CG305: The test deliberately passes a null model URL and checks its rejection.
    //@cg-expect-error
    await expectAsync(loadGraphModel(null)).toBeRejectedWithError(/modelUrl in loadGraphModel\(\) cannot be null/);
  });

  it('Pass a fetchFunc', async () => {
    // CG305: The fetch stub deliberately implements only the capability needed by this fixture.
    //@cg-expect-error
    const fetchFunc = (() => {}) as unknown as typeof fetch;
    spyIo.getLoadHandlers.and.returnValue([CUSTOM_HTTP_MODEL_LOADER]);
    await loadGraphModel(MODEL_URL, {fetchFunc}, spyIo);
    expect(spyIo.getLoadHandlers).toHaveBeenCalledWith(MODEL_URL, {fetchFunc});
  });
});

describe('loadGraphModelSync', () => {
  // CG305: The test helper accepts GraphModel with arbitrary URL typing across constructor overloads.
  //@cg-expect-error
  function checkModel(model: GraphModel<unknown>) {
    // CG305: The assertion verifies the supplied model exists regardless of its URL type.
    //@cg-expect-error
    expect(model).toBeDefined();
    const bias = requiredTestElement(requiredTestEntry(model.weights, 'Const'), 0);
    expect(bias.dtype).toBe('int32');
    expect(bias.dataSync()).toEqual(new Int32Array([5]));
  }

  it('Pass a custom io handler', () => {
    const customLoader: tfc.io.IOHandlerSync = {
      load: () => {
        return {
          modelTopology: SIMPLE_MODEL,
          weightSpecs: weightsManifest,
          weightData: new Int32Array([5]).buffer,
        };
      }
    };
    const model = loadGraphModelSync(customLoader);
    checkModel(model);
  });

  it('Pass the model artifacts directly', () => {
    const modelArtifacts: tfc.io.ModelArtifacts = {
      modelTopology: SIMPLE_MODEL,
      weightSpecs: weightsManifest,
      weightData: new Int32Array([5]).buffer,
    };
    const model = loadGraphModelSync(modelArtifacts);
    checkModel(model);
  });

  it('Pass the model JSON and weights', () => {
    const modelJson: tfc.io.ModelJSON = {
      modelTopology: SIMPLE_MODEL,
      weightsManifest: [{paths: [], weights: weightsManifest}],
    };
    const weights = new Int32Array([5]).buffer;
    const model = loadGraphModelSync([modelJson, weights]);
    checkModel(model);
  });

  it('Throws an error if ModelJSON is passed without weights', () => {
    const modelJson: tfc.io.ModelJSON = {
      modelTopology: SIMPLE_MODEL,
      weightsManifest: [{paths: [], weights: weightsManifest}],
    };
    expect(() => {
      return loadGraphModelSync(
          // CG305: The malformed tuple deliberately omits the weight buffer to exercise runtime validation.
          //@cg-expect-error
          [modelJson] as unknown as [io.ModelJSON, ArrayBuffer]);
    })
        .toThrowMatching(
            // CG305: Jasmine matching callbacks inspect arbitrary thrown values through the checked error helper.
            //@cg-expect-error
            err => requiredTestErrorMessage(err).includes('weights must be the second element'));
  });

  it('Throws an error if modelJSON is missing \'modelTopology\'', () => {
    const badInput = {
      weightsManifest: [{paths: [] as string[], weights: weightsManifest}],
    };
    const weights = new Int32Array([5]).buffer;
    expect(() => {
      return loadGraphModelSync([badInput as io.ModelJSON, weights]);
    })
        .toThrowMatching(
            // CG305: Jasmine matching callbacks inspect arbitrary thrown values through the checked error helper.
            //@cg-expect-error
            err => requiredTestErrorMessage(err).includes('missing \'modelTopology\''));
  });

  it('Throws an error if modelJSON is missing \'weightsManifest\'', () => {
    const badInput = {
      modelTopology: SIMPLE_MODEL,
    };
    const weights = new Int32Array([5]).buffer;
    expect(() => {
      return loadGraphModelSync([badInput as io.ModelJSON, weights]);
    })
        .toThrowMatching(
            // CG305: Jasmine matching callbacks inspect arbitrary thrown values through the checked error helper.
            //@cg-expect-error
            err => requiredTestErrorMessage(err).includes('missing \'weightsManifest\''));
  });

  it('Throws an error if modelSource is an unknown format', () => {
    const badInput = {foo: 'bar'};
    expect(() => {
      return loadGraphModelSync(badInput as io.ModelArtifacts);
    // CG305: Jasmine matching callbacks inspect arbitrary thrown values through the checked error helper.
    //@cg-expect-error
    }).toThrowMatching(err => requiredTestErrorMessage(err).includes('Unknown model format'));
  });

  it('Expect an error when moderUrl is null', () => {
    expect(() => loadGraphModelSync(null)).toThrowError(/modelUrl in loadGraphModelSync\(\) cannot be null/);
  });
});

describe('Model', () => {
  let spyIo: RecursiveSpy<typeof io>;

  beforeEach(() => {
    spyIo = spyOnAllFunctions(io);
    // CG305: The constructor fixture deliberately omits load options while supplying its IO spy.
    //@cg-expect-error
    model = new GraphModel(MODEL_URL, undefined, spyIo);
  });

  describe('custom model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([CUSTOM_HTTP_MODEL_LOADER]);
      registerOp('CustomOp', (nodeValue: GraphNode) => {
        const x = requiredTestElement(nodeValue.inputs, 0);
        return [tfc.add(x, scalar(1, 'int32'))];
      });
    });
    afterEach(() => deregisterOp('CustomOp'));
    it('load', async () => {
      const loaded = await model.load();
      expect(loaded).toBe(true);
    });

    describe('predict', () => {
      it('should generate the output for single tensor', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.predict(input);
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });
    });

    describe('save', () => {
      it('should call the save io handler', async () => {
        await model.load();
        const handler = new IOHandlerForTest();

        await model.save(handler);
        expect(requiredTestProperty(handler.savedArtifacts, 'format')).toEqual('tfjs-graph-model');
        expect(requiredTestProperty(handler.savedArtifacts, 'generatedBy')).toEqual('1.15');
        expect(requiredTestProperty(handler.savedArtifacts, 'convertedBy')).toEqual('1.3.1');
        expect(requiredTestProperty(handler.savedArtifacts, 'modelTopology')).toEqual(CUSTOM_OP_MODEL);
        expect(requiredTestProperty(handler.savedArtifacts, 'weightSpecs')).toEqual(weightsManifest);
        tfc.test_util.expectArraysClose(
            new Int32Array(io.CompositeArrayBuffer.join(
                requiredTestProperty(handler.savedArtifacts, 'weightData'))), bias.dataSync());
      });
    });
  });

  describe('simple model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.callFake((_url: string|string[],
                                          // CG305: The IO router fixture supports omitted loading options.
                                          //@cg-expect-error
                                          loadOptions?: io.LoadOptions) => {
        // CG305: The fixture only chooses streaming IO when requested.
        //@cg-expect-error
        if (loadOptions != null && loadOptions.streamWeights) {
          return [SIMPLE_STREAMING_MODEL_LOADER];
        }
        return [SIMPLE_HTTP_MODEL_LOADER];
      });
      spyIo.browserHTTPRequest.and.returnValue(SIMPLE_HTTP_MODEL_LOADER);
    });
    it('load', async () => {
      const loaded = await model.load();
      expect(loaded).toBe(true);
    });

    describe('save', () => {
      it('should call the save io handler', async () => {
        await model.load();
        const handler = new IOHandlerForTest();

        await model.save(handler);
        expect(requiredTestProperty(handler.savedArtifacts, 'format')).toEqual('tfjs-graph-model');
        expect(requiredTestProperty(handler.savedArtifacts, 'generatedBy')).toEqual('1.15');
        expect(requiredTestProperty(handler.savedArtifacts, 'convertedBy')).toEqual('1.3.1');
        expect(requiredTestProperty(handler.savedArtifacts, 'modelTopology')).toEqual(SIMPLE_MODEL);
        expect(requiredTestProperty(handler.savedArtifacts, 'userDefinedMetadata')).toEqual({
          signature: SIGNATURE
        });
        expect(requiredTestProperty(handler.savedArtifacts, 'weightSpecs')).toEqual(weightsManifest);
        tfc.test_util.expectArraysClose(
            new Int32Array(io.CompositeArrayBuffer.join(
                requiredTestProperty(handler.savedArtifacts, 'weightData'))), bias.dataSync());
      });
    });

    describe('predict', () => {
      it('should generate the output for single tensor', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.predict(input);
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });

      it('should support signature keys', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.predict({x: input});
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });

      it('should generate the output for tensor array', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.predict([input]);
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });

      it('should generate the output for tensor map', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.predict({'Input': input});
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });

      it('should throw error if wrong signature key is used', async () => {
        await model.load();
        const input = tfc.tensor1d([1], 'int32');
        expect(() => model.predict({x1: input})).toThrow();
      });

      it('should throw error if input size mismatch', async () => {
        await model.load();
        const input = tfc.tensor1d([1], 'int32');
        expect(() => model.predict([input, input])).toThrow();
      });

      it('should throw exception if inputs shapes do not match', () => {
        const input = tfc.tensor2d([1, 1], [1, 2], 'int32');
        expect(() => model.predict([input])).toThrow();
      });

      it('should throw exception if inputs dtype does not match graph', () => {
        const input = tfc.tensor1d([1], 'float32');
        expect(() => model.predict([input])).toThrow();
      });
    });

    describe('execute', () => {
      it('should generate the default output', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute({'Input': input});
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });
      it('should allow signature keys', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute({x: input}, ['y']);
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });
      it('should generate the output array', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute({'Input': input}, ['Add', 'Const']);
        expect(Array.isArray(output)).toBeTruthy();
        expect(requiredTestElement(requiredTestElement(output as tfc.Tensor[], 0).dataSync(), 0)).toEqual(3);
        expect(requiredTestElement(requiredTestElement(output as tfc.Tensor[], 1).dataSync(), 0)).toEqual(1);
      });
      it('should throw exception if inputs shapes do not match', () => {
        const input = tfc.tensor2d([1, 1], [1, 2], 'int32');
        expect(() => model.execute([input])).toThrow();
      });

      it('should throw exception if inputs dtype does not match graph', () => {
        const input = tfc.tensor2d([1, 1], [2, 1], 'float32');
        expect(() => model.predict([input])).toThrow();
      });

      it('should throw error if input size mismatch', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');

        expect(() => model.execute([input, input])).toThrow();
      });

      it('should allow feed intermediate node', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute({'Add1': input}) as tfc.Tensor;
        tfc.test_util.expectArraysClose(await output.data(), [2, 2]);
      });
      it('should allow feed intermediate node with index', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute({'Add1:0': input}) as tfc.Tensor;
        tfc.test_util.expectArraysClose(await output.data(), [2, 2]);
      });
    });

    describe('dispose', () => {
      it('should dispose the weights', async () => {
        const numOfTensors = tfc.memory().numTensors;
        // CG305: The constructor fixture deliberately omits load options while supplying its IO spy.
        //@cg-expect-error
        model = new GraphModel(MODEL_URL, undefined, spyIo);

        await model.load();
        model.dispose();

        expect(tfc.memory().numTensors).toEqual(numOfTensors);
      });
    });

    describe('getVersion', () => {
      it('should return the version info from the tf model', async () => {
        await model.load();
        expect(model.modelVersion).toEqual('1.3');
      });
    });

    describe('relative path', () => {
      beforeEach(() => {
        // CG305: The relative URL fixture deliberately omits load options.
        //@cg-expect-error
        model = new GraphModel(RELATIVE_MODEL_URL, undefined, spyIo);
      });

      it('load', async () => {
        const loaded = await model.load();
        expect(loaded).toBe(true);
      });
    });

    it('should loadGraphModel', async () => {
      // CG305: The public loader fixture deliberately omits load options.
      //@cg-expect-error
      const model = await loadGraphModel(MODEL_URL, undefined, spyIo);
      expect(model).not.toBeUndefined();
    });

    it('should loadGraphModel with request options', async () => {
      const model = await loadGraphModel(
          MODEL_URL, {requestInit: {credentials: 'include'}}, spyIo);
      expect(spyIo.browserHTTPRequest).toHaveBeenCalledWith(MODEL_URL, {
        requestInit: {credentials: 'include'}
      });
      expect(model).not.toBeUndefined();
    });

    it('should call loadGraphModel for TfHub Module', async () => {
      const url = `${HOST}/model/1`;
      const model = await loadGraphModel(url, {fromTFHub: true}, spyIo);
      expect(model).toBeDefined();
    });

    it('should stream graph model weights', async () => {
      const model = await loadGraphModel(MODEL_URL, {streamWeights: true},
                                         spyIo);
      expect(model).toBeDefined();
      expectArrayBuffersEqual(requiredTestElement(requiredTestEntry(model.weights, 'Const'), 0).dataSync(),
                              bias.dataSync());
    });

    describe('InferenceModel interface', () => {
      it('should expose inputs', async () => {
        await model.load();
        expect(model.inputs).toEqual([
          {name: 'Input', shape: [-1, 1], dtype: 'int32'}
        ]);
      });
      it('should expose outputs', async () => {
        await model.load();
        expect(model.outputs).toEqual([
          // CG305: The expected graph output deliberately has absent shape and dtype metadata.
          //@cg-expect-error
          {name: 'Add', shape: undefined, dtype: undefined}
        ]);
      });
    });
  });

  describe('no signature input model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([NO_INPUT_SIGNATURE_MODEL_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(NO_INPUT_SIGNATURE_MODEL_LOADER);
    });

    it('load', async () => {
      const loaded = await model.load();
      expect(loaded).toBe(true);
    });

    describe('predict', () => {
      it('should generate default output', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute({'Input': input});
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });
    });

    describe('execute', () => {
      it('should generate default output', async () => {
        await model.load();
        const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
        const output = model.execute(input);
        expect(requiredTestElement((output as tfc.Tensor).dataSync(), 0)).toEqual(3);
      });
    });
  });

  describe('structured outputs model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([STRUCTURED_OUTPUTS_MODEL_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(STRUCTURED_OUTPUTS_MODEL_LOADER);
    });
    it('load', async () => {
      const loaded = await model.load();
      expect(loaded).toBe(true);
    });

    describe('save', () => {
      it('should call the save io handler', async () => {
        await model.load();
        const handler = new IOHandlerForTest();

        await model.save(handler);
        expect(requiredTestProperty(handler.savedArtifacts, 'format'))
            .toEqual(STRUCTURED_OUTPUTS_MODEL.format);
        expect(requiredTestProperty(handler.savedArtifacts, 'generatedBy'))
            .toEqual(STRUCTURED_OUTPUTS_MODEL.generatedBy);
        expect(requiredTestProperty(handler.savedArtifacts, 'convertedBy'))
            .toEqual(STRUCTURED_OUTPUTS_MODEL.convertedBy);
        expect(requiredTestProperty(handler.savedArtifacts, 'modelTopology'))
            .toEqual(STRUCTURED_OUTPUTS_MODEL.modelTopology);
        expect(requiredTestProperty(handler.savedArtifacts, 'userDefinedMetadata'))
            .toEqual(STRUCTURED_OUTPUTS_MODEL.userDefinedMetadata);
      });
    });

    describe('predict', () => {
      it('should support structured outputs', async () => {
        await model.load();

        const input = tfc.tensor2d([[1]]);
        const output =
            model.predict({input1: input, input2: input, input3: input}) as
            tfc.NamedTensorMap;
        expect(Object.keys(output)).toEqual(['a', 'b', 'c']);
      });
    });

    describe('execute', () => {
      it('should generate the list output', async () => {
        await model.load();
        const input = tfc.tensor2d([[1]]);
        const output =
            model.execute({input1: input, input2: input, input3: input});
        expect(Array.isArray(output)).toBeTruthy();
      });
    });

    describe('dispose', () => {
      it('should dispose the weights', async () => {
        const numOfTensors = tfc.memory().numTensors;
        await model.load();
        model.dispose();

        expect(tfc.memory().numTensors).toEqual(numOfTensors);
      });
    });
  });

  describe('control flow model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([CONTROL_FLOW_HTTP_MODEL_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(CONTROL_FLOW_HTTP_MODEL_LOADER);
    });

    describe('save', () => {
      it('should call the save io handler', async () => {
        await model.load();
        const handler = new IOHandlerForTest();

        await model.save(handler);
        expect(requiredTestProperty(handler.savedArtifacts, 'format')).toEqual('tfjs-graph-model');
        expect(requiredTestProperty(handler.savedArtifacts, 'generatedBy')).toEqual('1.15');
        expect(requiredTestProperty(handler.savedArtifacts, 'convertedBy')).toEqual('1.3.1');
        expect(requiredTestProperty(handler.savedArtifacts, 'modelTopology'))
            .toEqual(CONTROL_FLOW_MODEL);
        expect(requiredTestProperty(handler.savedArtifacts, 'userDefinedMetadata')).toEqual({
          signature: CONTROL_SIGNATURE
        });
        expect(requiredTestProperty(handler.savedArtifacts, 'weightSpecs')).toEqual(weightsManifest);
        tfc.test_util.expectArraysClose(
            new Int32Array(io.CompositeArrayBuffer.join(requiredTestProperty(handler.savedArtifacts, 'weightData'))), bias.dataSync());
      });
    });

    it('should throw error if call predict directly', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');

      expect(() => model.predict([input])).toThrow();
    });

    it('should throw error if call execute directly', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');

      expect(() => model.predict([input])).toThrow();
    });

    it('should be success if call executeAsync', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
      const res = await model.executeAsync([input]);
      expect(res).not.toBeNull();
    });

    it('should be success if call executeAsync with signature keys',
       async () => {
         await model.load();
         const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
         const res = await model.executeAsync({x: input}, ['y']);
         expect(res).not.toBeNull();
       });

    it('should allow feed intermediate node with executeAsync', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
      const res = await model.executeAsync({Enter: input});
      expect(res).not.toBeNull();
    });
  });
  const DYNAMIC_SIGNATURE: tensorflow.ISignatureDef = {
    inputs: {x: {name: 'Input:0', dtype: tensorflow.DataType.DT_INT32}},
    outputs: {y: {name: 'Where:0', dtype: tensorflow.DataType.DT_INT32}}
  };
  const DYNAMIC_HTTP_MODEL_LOADER = {
    load: async () => {
      return {
        modelTopology: DYNAMIC_SHAPE_MODEL,
        weightSpecs: weightsManifest,
        weightData: bias.dataSync(),
        userDefinedMetadata: {signature: DYNAMIC_SIGNATURE}
      };
    }
  };
  const DYNAMIC_HTTP_MODEL_NEW_LOADER = {
    load: async () => {
      return {
        convertedBy: '2.8',
        modelTopology: DYNAMIC_SHAPE_MODEL,
        weightSpecs: weightsManifest,
        weightData: bias.dataSync(),
        signature: DYNAMIC_SIGNATURE,
        userDefinedMetadata: {metadata1: {a: '1'}}
      };
    }
  };
  describe('dynamic shape model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([DYNAMIC_HTTP_MODEL_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(DYNAMIC_HTTP_MODEL_LOADER);
    });

    it('should throw error if call predict directly', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');

      expect(() => model.predict([input])).toThrow();
    });

    it('should throw error if call execute directly', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');

      expect(() => model.execute([input])).toThrow();
    });

    it('should be success if call executeAsync', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'bool');
      const res = await model.executeAsync([input]);
      expect(res).not.toBeNull();
    });

    it('should be success if call executeAsync with signature key',
       async () => {
         await model.load();
         const input = tfc.tensor2d([1, 1], [2, 1], 'bool');
         const res = await model.executeAsync({x: input}, ['y']);
         expect(res).not.toBeNull();
       });

    it('should allow feed intermediate node with executeAsync', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
      const res = await model.executeAsync({Where: input});
      expect(res).not.toBeNull();
    });
  });
  describe('dynamic shape model with metadata', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([DYNAMIC_HTTP_MODEL_NEW_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(DYNAMIC_HTTP_MODEL_NEW_LOADER);
    });

    it('should be success if call executeAsync with signature key',
       async () => {
         await model.load();
         const input = tfc.tensor2d([1, 1], [2, 1], 'bool');
         const res = await model.executeAsync({x: input}, ['y']);
         expect(res).not.toBeNull();
         expect(model.metadata).toEqual({metadata1: {a: '1'}});
       });

    it('should allow feed intermediate node with executeAsync', async () => {
      await model.load();
      const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
      const res = await model.executeAsync({Where: input});
      expect(res).not.toBeNull();
    });
  });

  describe('Hashtable V1 model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([HASHTABLE_V1_HTTP_MODEL_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(HASHTABLE_V1_HTTP_MODEL_LOADER);
    });
    it('should be successful if call executeAsync', async () => {
      await model.load();
      const keys = tfc.tensor1d(['a'], 'string');
      const defaultValues = tfc.tensor1d([0]);
      const res = await model.executeAsync({keys, defaultValues});
      expect(res).not.toBeNull();
    });
  });

  describe('Hashtable V2 model', () => {
    beforeEach(() => {
      spyIo.getLoadHandlers.and.returnValue([HASHTABLE_V2_MODEL_LOADER]);
      spyIo.browserHTTPRequest.and.returnValue(HASHTABLE_V2_MODEL_LOADER);
    });
    it('load', async () => {
      const loaded = await model.load();
      expect(loaded).toBe(true);
    });

    describe('execute', () => {
      it('should be successful if call executeAsync', async () => {
        await model.load();
        const res = await model.executeAsync(
                        {'input': tfc.tensor1d(['a', 'b', 'c'])}) as Tensor;
        expect(Array.from(res.dataSync())).toEqual([0, 1, -1]);
      });
    });

    describe('dispose', () => {
      it('should dispose the weights', async () => {
        const startTensors = tfc.memory().numTensors;

        await model.load();

        const input = tfc.tensor1d(['a', 'b', 'c']);
        const output = await model.executeAsync({input}) as Tensor;
        input.dispose();
        output.dispose();

        model.dispose();

        expect(tfc.memory().numTensors).toEqual(startTensors);
      });
    });
  });
});

describe('Graph execution gives actionable errors', () => {
  it('executeAsync warns when there are no dynamic ops', async () => {
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: SIMPLE_MODEL,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    spyOn(console, 'warn');
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    await model.executeAsync(input);
    expect(console.warn).toHaveBeenCalledTimes(1);
    expect(console.warn)
        .toHaveBeenCalledWith(
            'This model execution did not contain any nodes with control ' +
            'flow or dynamic output shapes. You can use model.execute() ' +
            'instead.');
  });

  it('executeAsync does not warn when there are dynamic ops', async () => {
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: CONTROL_FLOW_MODEL,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    spyOn(console, 'warn');
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    await model.executeAsync(input);
    expect(console.warn).toHaveBeenCalledTimes(0);
  });

  it('executeAsync warns when the subgraph has no dynamic ops', async () => {
    const graphDef: tensorflow.IGraphDef = {
      node: [
        {name: 'input', op: 'Placeholder'},
        {name: 'intermediate', op: 'Enter', input: ['input']},
        {name: 'intermediate2', op: 'Sqrt', input: ['intermediate']},
        {name: 'output', op: 'Square', input: ['intermediate2']},
      ],
      versions: {producer: 1.0, minConsumer: 3}
    };
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: graphDef,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    spyOn(console, 'warn');
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    await model.executeAsync({'intermediate2': input});
    expect(console.warn).toHaveBeenCalledTimes(1);
    expect(console.warn)
        .toHaveBeenCalledWith(
            'This model execution did not contain any nodes with control ' +
            'flow or dynamic output shapes. You can use model.execute() ' +
            'instead.');
  });

  it('executeAsync works when the subgraph has no unknown ops', async () => {
    const graphDef: tensorflow.IGraphDef = {
      node: [
        {name: 'input', op: 'Placeholder'},
        {name: 'intermediate', op: 'Unknown', input: ['input']},
        {name: 'intermediate2', op: 'Sqrt', input: ['intermediate']},
        {name: 'output', op: 'Square', input: ['intermediate2']},
      ],
      versions: {producer: 1.0, minConsumer: 3}
    };
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: graphDef,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    spyOn(console, 'warn');
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    await model.executeAsync({'intermediate2': input});
  });

  it('executeAsync throws when the subgraph has unknown ops', async () => {
    const graphDef: tensorflow.IGraphDef = {
      node: [
        {name: 'input', op: 'Placeholder'},
        {name: 'intermediate', op: 'Unknown', input: ['input']},
        {name: 'intermediate2', op: 'Sqrt', input: ['intermediate']},
        {name: 'output', op: 'Square', input: ['intermediate2']},
      ],
      versions: {producer: 1.0, minConsumer: 3}
    };
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: graphDef,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    // CG305: The async rejection assertion checks the graph execution error.
    //@cg-expect-error
    await expectAsync(model.executeAsync({'input': input})).toBeRejectedWithError(
              'Unknown op \'Unknown\'. File an issue at ' +
              'https://github.com/tensorflow/tfjs/issues so we can add it, ' +
              'or register a custom execution with tf.registerOp()');
  });

  it('execute fails when there are dynamic ops', async () => {
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: CONTROL_FLOW_MODEL,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    expect(() => model.execute(input))
        .toThrowError(/This execution contains the node 'Enter'/);
  });

  it('execute does not warn when there are no dynamic ops', async () => {
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: SIMPLE_MODEL,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    spyOn(console, 'warn');
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    model.execute(input);
    expect(console.warn).toHaveBeenCalledTimes(0);
  });

  it('execute err when there are no dynamic ops', async () => {
    const customLoader: tfc.io.IOHandler = {
      load: async () => ({
        modelTopology: SIMPLE_MODEL,
        weightSpecs: weightsManifest,
        weightData: new Int32Array([5]).buffer,
      })
    };
    const model = await loadGraphModel(customLoader);
    spyOn(console, 'warn');
    const input = tfc.tensor2d([1, 1], [2, 1], 'int32');
    model.execute(input);
    expect(console.warn).toHaveBeenCalledTimes(0);
  });
});
