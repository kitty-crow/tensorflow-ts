/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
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

import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import {env, io, NamedTensorMap, Rank, Tensor, test_util} from '@tensorflow/tfjs-core';
import * as tensorflow from '../../data/compiled_api';
import {copyGraphEntries, ownGraphValue, ownGraphEntry, setGraphEntry} from '../../data/graph_entries';
import {ExecutionContext} from '../../executor/execution_context';
import {assertShapesMatchAllowUndefinedSize, mergeElementShape} from '../../executor/tensor_utils';
import {Graph, Node, OpExecutor, OpMapper} from '../types';
import {executeOp} from '../operation_executor';
import {getExecutionSubgraph, topologicalNodes, getNodeLiveUntilMap} from '../../executor/model_analysis';
import {GraphExecutor} from '../../executor/graph_executor';
import {GraphModel} from '../../executor/graph_model';
import {getBoolArrayParam, getDtypeArrayParam, getNumericArrayParam, getStringArrayParam, getTensorShapeArrayParam, OperationMapper, parseDtypeParam, parseStringParam} from '../operation_mapper';

import {NodeValueImpl} from './node_value_impl';
import {spyOnAllFunctions} from '../executors/spy_ops';
import {getPadding, parseNodeName, getParamValue, getTensor, getTensorsForCurrentContext, validateFusedBiasArguments} from '../executors/utils';
import {deregisterOp, getRegisteredOp, registerOp} from './register';
import {ResourceManager} from '../../executor/resource_manager';
import {validateParam} from '../executors/test_helper';
// tslint:disable-next-line: no-imports-from-dist
import * as tfOps from '@tensorflow/tfjs-core/dist/ops/ops_for_converter';
import {executeOp as executeGraphOp} from '../executors/graph_executor';
import {executeOp as executeConvolution} from '../executors/convolution_executor';
import {executeOp as executeSliceJoin} from '../executors/slice_join_executor';

describe('custom node attribute conditional dispatch', () => {
  it('preserves scalar/list precedence and all list representations', () => {
    const node: Node = {
      name: 'attributes', op: 'const', category: 'custom',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: [],
      rawAttrs: {
        scalarFirst: {i: 7, list: {i: [1]}},
        numericFirst: {list: {i: [3, 6, 0], s: ['TkhXQw==']}},
        floats: {list: {f: [1.5, 2.5]}},
        strings: {list: {s: ['TkhXQw==']}},
        bools: {list: {b: [true, false]}},
        shapes: {list: {shape: [{dim: [{size: 2}, {size: 3}]}]}},
        types: {list: {type: [tensorflow.DataType.DT_INT32]}},
        empty: {},
        emptyList: {list: {}}
      }
    };
    const result = new NodeValueImpl(node, {}, new ExecutionContext({}, {}, {}));
    expect(test_util.requiredTestEntry(result.attrs, 'scalarFirst')).toBe(7);
    expect(test_util.requiredTestEntry(result.attrs, 'numericFirst')).toEqual([3, 6, 0]);
    expect(test_util.requiredTestEntry(result.attrs, 'floats')).toEqual([1.5, 2.5]);
    expect(test_util.requiredTestEntry(result.attrs, 'strings')).toEqual(['nhwc']);
    expect(test_util.requiredTestEntry(result.attrs, 'bools')).toEqual([true, false]);
    expect(test_util.requiredTestEntry(result.attrs, 'shapes')).toEqual([[2, 3]]);
    expect(test_util.requiredTestEntry(result.attrs, 'types')).toEqual(['int32']);
    // CG305: The empty protobuf attribute deliberately has no decoded value.
    //@cg-expect-error
    expect(result.attrs['empty']).toBeUndefined();
    // CG305: The empty protobuf list deliberately has no decoded value.
    //@cg-expect-error
    expect(result.attrs['emptyList']).toBeUndefined();
  });
});

describe('execution context frame invariants', () => {
  it('preserves root, frame and iteration identifiers through transitions', () => {
    const context = new ExecutionContext();
    expect(context.currentContextId).toBe('');
    context.enterFrame('loop');
    expect(context.currentContextId).toBe('/loop-0');
    expect(context.currentContextIds).toEqual(['/loop-0', '']);
    context.nextIteration();
    expect(context.currentContextId).toBe('/loop-1');
    context.exitFrame();
    expect(context.currentContextId).toBe('');
    expect(context.currentContextIds).toEqual(['']);
    expect(() => context.exitFrame()).toThrowError(/Cannot exit frame/);
  });
});


describe('graph executor map contracts', () => {
  it('retains function signatures and ordered input/output names', () => {
    const input: Node = {name: 'first', op: 'Placeholder', category: 'graph',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: [],
      signatureKey: 'feature'};
    const output: Node = {...input, name: 'second', signatureKey: 'result',
      defaultOutput: 1, attrParams: {shape: {type: 'number[]', value: [0, -1]},
        dtype: {type: 'dtype', value: 'int32'}}};
    const signature = {inputs: {}, outputs: {}};
    const functionGraph: Graph = {nodes: {}, placeholders: [], inputs: [],
      outputs: [], weights: [], signature};
    const graph: Graph = {nodes: {first: input, second: output},
      placeholders: [input], inputs: [input], outputs: [output], weights: [],
      functions: {inner: functionGraph}};
    const executor = new GraphExecutor(graph);
    expect(executor.inputNodes).toEqual(['feature']);
    expect(executor.outputNodes).toEqual(['result:1']);
    const inputInfo = test_util.requiredTestElement(executor.inputs, 0);
    expect(inputInfo.name).toBe('first');
    // CG305: The graph metadata fixture asserts that a missing input shape remains undefined.
    //@cg-expect-error
    expect(inputInfo.shape).toBeUndefined();
    expect(inputInfo.dtype).toBeUndefined();
    expect(executor.outputs).toEqual([{name: 'second', shape: [0, -1], dtype: 'int32'}]);
    expect(executor.functions).toEqual({inner: signature});
    executor.weightMap = {};
    expect(executor.weightIds).toEqual([]);
    expect(() => executor.dispose()).not.toThrow();
  });
});

describe('graph analysis traversal and lifetime contracts', () => {
  it('retains dependency order and releases both nodes at the last consumer', () => {
    const input: Node = {name: 'first', op: 'Placeholder', category: 'graph',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: []};
    const output: Node = {...input, name: 'second', op: 'Identity',
      inputNames: ['first'], inputs: [input], children: []};
    input.children.push(output);
    const graph: Graph = {nodes: {first: input, second: output},
      placeholders: [], inputs: [], outputs: [output], weights: [input]};
    const info = getExecutionSubgraph({}, [output], {}, [input]);
    expect(info.missingInputs).toEqual([]);
    const ordered = topologicalNodes(graph, info);
    expect(ordered.map(node => node.name)).toEqual(['first', 'second']);
    const release = getNodeLiveUntilMap(ordered);
    // CG305: The lifetime map lookup is checked by requiredTestValue before verifying the release list.
    //@cg-expect-error
    expect(test_util.requiredTestValue(release.get('second'), 'second')).toEqual([input, output]);
  });
});

describe('converter indexed metadata contracts', () => {
  it('preserves node names, optional output labels and numeric conversion', () => {
    const cases: Array<[string, string, number, string|null]> = [
      ['', '', 0, null],
      ['op', 'op', 0, null],
      ['op:2', 'op', 2, null],
      ['op:output:3', 'op', 3, 'output'],
      ['op:a:b:4', 'op', 4, null],
      [':0', '', 0, null]
    ];
    for (const [input, name, index, label] of cases) {
      // CG305: The name parser returns a three-slot tuple whose optional output label is asserted against the independent fixture.
      //@cg-expect-error
      expect(parseNodeName(input)).withContext(input).toEqual([
        // CG305: The expected output label is explicitly undefined for unnamed outputs.
        //@cg-expect-error
        name, index, label === null ? undefined : label
      ]);
    }
    // CG305: The parsed tuple may omit the output label; the test checks NaN index conversion.
    //@cg-expect-error
    expect(Number.isNaN(parseNodeName('op:invalid')[1])).toBe(true);
  });
  it('preserves explicit padding order and zeroes and rejects missing entries', () => {
    const node: Node = {name: 'padding', op: 'Conv2D', category: 'convolution',
      inputNames: [], inputs: [], inputParams: {}, children: [],
      attrParams: {pad: {value: 'explicit', type: 'string'},
        explicitPaddings: {value: [0, 0, 1, 2, 3, 4, 0, 0], type: 'number[]'}}};
    const context = new ExecutionContext({}, {}, {});
    const padding = getPadding(node, {}, context);
    if (!Array.isArray(padding)) {
      throw new Error('Expected explicit padding pairs.');
    }
    const pairs: number[][] = [];
    for (const pair of padding) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new Error('Expected a pair of explicit padding values.');
      }
      // CG305: The explicit padding fixture checks both potentially missing pair entries before collecting numeric values.
      //@cg-expect-error
      const [before, after] = pair;
      if (typeof before !== 'number' || typeof after !== 'number') {
        throw new Error('Expected numeric explicit padding values.');
      }
      pairs.push([before, after]);
    }
    expect(pairs).toEqual([[0, 0], [1, 2], [3, 4], [0, 0]]);
    node.attrParams.explicitPaddings = {value: [0, 0], type: 'number[]'};
    expect(() => getPadding(node, {}, context)).toThrowError(/explicit padding/);
  });
});

describe('tensor list shape metadata', () => {
  it('preserves wildcard dimensions, zero dimensions and unknown rank', () => {
    expect(mergeElementShape([-1, 0], [4, -1])).toEqual([4, 0]);
    expect(mergeElementShape(-1, [2, 0])).toEqual([2, 0]);
    expect(() => assertShapesMatchAllowUndefinedSize([-1, 0], [4, 0])).not.toThrow();
    expect(() => mergeElementShape([2], [3])).toThrowError(/Incompatible shape/);
    expect(() => mergeElementShape(new Array<number>(1), [2]))
        .toThrowError(/Missing numeric entry/);
  });
});


describe('checked function signature mapping', () => {
  const dtype = tensorflow.DataType.DT_FLOAT;
  it('keeps argument order and maps output names to their returned tensor', () => {
    const graph = OperationMapper.Instance.transformGraph({
      node: [], library: {function: [{
        signature: {name: 'inner', inputArg: [{name: 'arg', type: dtype}],
          outputArg: [{name: 'result', type: dtype}]},
        nodeDef: [], ret: {result: 'arg:0'}
      }]}
    });
    const inner = test_util.requiredTestEntry(graph.functions, 'inner');
    const input = test_util.requiredTestElement(inner.inputs, 0);
    expect(test_util.requiredTestProperty(input, 'signatureKey')).toBe('arg');
    expect(test_util.requiredTestElement(inner.outputs, 0)).toBe(input);
    expect(test_util.requiredTestProperty(inner, 'signature')).toEqual({
      methodName: 'inner', inputs: {arg: {name: 'arg', dtype}},
      outputs: {result: {name: 'arg:0', dtype}}
    });
  });

  it('rejects missing return names and permits an empty signature', () => {
    const definition: tensorflow.IOpDef = {name: 'inner', inputArg: [],
      outputArg: [{name: 'result', type: dtype}]};
    expect(() => OperationMapper.Instance.transformGraph({
      node: [], library: {function: [{signature: definition, ret: {}}]}
    })).toThrowError(/missing return "result"/);
    const empty = OperationMapper.Instance.transformGraph({
      node: [], library: {function: [{
        signature: {name: 'empty', inputArg: [], outputArg: []}
      }]}
    });
    const fn = test_util.requiredTestEntry(empty.functions, 'empty');
    expect(test_util.requiredTestProperty(fn, 'signature')).toEqual({methodName: 'empty', inputs: {}, outputs: {}});
  });

  it('retains float precedence, zero, integer strings and empty numeric arrays', () => {
    expect(getNumericArrayParam({a: {list: {f: [0, 1.5], i: [3]}}}, 'a', [9]))
        .toEqual([0, 1.5]);
    expect(getNumericArrayParam({a: {list: {f: [], i: ['2', 0]}}}, 'a', [9]))
        .toEqual([2, 0]);
    expect(getNumericArrayParam({a: {list: {}}}, 'a', [9])).toEqual([]);
    expect(getNumericArrayParam({}, 'a', [9])).toEqual([9]);
    expect(() => getNumericArrayParam({a: {}}, 'a', [])).toThrowError(/missing its list/);
    expect(parseStringParam([], true)).toBe('');
  });
});


describe('converter legacy attribute fallback', () => {
  it('uses legacy squeeze axes only if the modern attribute is absent', () => {
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'input', op: 'Placeholder'},
      {name: 'legacy', op: 'Squeeze', input: ['input'], attr: {
        squeeze_dims: {list: {i: [1, 2]}}
      }},
      {name: 'modern', op: 'Squeeze', input: ['input'], attr: {
        axis: {list: {i: [0]}}, squeeze_dims: {list: {i: [1, 2]}}
      }},
      {name: 'empty', op: 'Squeeze', input: ['input'], attr: {
        axis: {list: {i: []}}, squeeze_dims: {list: {i: [1, 2]}}
      }},
      {name: 'emptyList', op: 'Squeeze', input: ['input'], attr: {
        axis: {list: {}}, squeeze_dims: {list: {i: [1, 2]}}
      }},
      {name: 'nullAxis', op: 'Squeeze', input: ['input'], attr: {
        axis: null, squeeze_dims: {list: {i: [1, 2]}}
      }},
      {name: 'absent', op: 'Squeeze', input: ['input']}
    ]});
    const axisEntry = (name: string) => test_util.requiredTestEntry(
        test_util.requiredTestEntry(graph.nodes, name).attrParams, 'axis');
    const axis = (name: string) =>
        test_util.requiredTestProperty(axisEntry(name), 'value');
    expect(axis('legacy')).toEqual([1, 2]);
    expect(axis('modern')).toEqual([0]);
    expect(axis('empty')).toEqual([]);
    expect(axis('emptyList')).toEqual([]);
    expect(axis('nullAxis')).toEqual([1, 2]);
    const absentEntry = axisEntry('absent');
    // CG305: An absent mapped attribute must retain an undefined value.
    //@cg-expect-error
    expect(absentEntry.value).toBeUndefined();
    // CG305: This assertion checks that the absent mapped value still has its own property.
    //@cg-expect-error
    expect(Object.prototype.hasOwnProperty.call(absentEntry, 'value')).toBeTrue();
  });

  it('does not fall back from a malformed present modern attribute', () => {
    expect(() => OperationMapper.Instance.transformGraph({node: [
      {name: 'input', op: 'Placeholder'},
      {name: 'malformed', op: 'Squeeze', input: ['input'], attr: {
        axis: {}, squeeze_dims: {list: {i: [1, 2]}}
      }}
    ]})).toThrowError(/missing its list/);
  });
});


describe('converter spy module entries', () => {
  it('retains the exempt constructor and calls through nested spies', () => {
    class CompositeArrayBuffer {
      constructor(readonly size: number) {}
    }
    const array = [1, 2];
    const source: {
      CompositeArrayBuffer: typeof CompositeArrayBuffer,
      nested: {add: (a: number, b: number) => number},
      array: number[],
      label: string,
      absent: null
    } = {CompositeArrayBuffer, nested: {add: (a: number, b: number) => a + b},
      array, label: 'module', absent: null};
    const spies = spyOnAllFunctions(source);
    expect(spies.CompositeArrayBuffer).toBe(CompositeArrayBuffer);
    expect(new spies.CompositeArrayBuffer(3).size).toBe(3);
    expect(Object.is(spies.array, array)).toBeTrue();
    expect(Object.is(spies.label, 'module')).toBeTrue();
    expect(Object.is(spies.absent, null)).toBeTrue();
    const nestedAdd: jasmine.Spy<typeof source.nested.add> = spies.nested.add;
    expect(nestedAdd(2, 3)).toBe(5);
    expect(nestedAdd).toHaveBeenCalledWith(2, 3);
  });
});

describe('operation mapper fixture validation', () => {
  it('checks required mapper definitions and preserves omitted input ends', () => {
    const node: Node = {name: 'test', op: 'Identity', category: 'graph',
      inputNames: ['x'], inputs: [], children: [],
      inputParams: {x: {type: 'tensor', inputIndexStart: 0}},
      attrParams: {}};
    expect(validateParam(node, [{tfOpName: 'Identity',
      inputs: [{name: 'x', type: 'tensor', start: 0}]}])).toBe(true);
    expect(validateParam(node, [{tfOpName: 'Identity',
      inputs: [{name: 'x', type: 'tensor', start: 0, end: 0}]}])).toBe(false);
    expect(validateParam(node, [{tfOpName: 'Identity'}])).toBe(false);
    expect(() => validateParam(node, [])).toThrowError(/No operation mapper/);
  });
});

describe('graph signature tensor names', () => {
  it('rejects an incomplete output signature before graph traversal', () => {
    const graph: Graph = {nodes: {}, placeholders: [], inputs: [],
      outputs: [], weights: [], signature: {outputs: {result: {}}}};
    const executor = new GraphExecutor(graph);
    executor.weightMap = {};
    expect(() => executor.execute({}, ['result']))
        .toThrowError(/Missing signature tensor name for output 'result'/);
  });
});

describe('protobuf JSON presence contracts', () => {
  it('preserves absent wire fields and explicitly false attributes', () => {
    const empty: tensorflow.ITensor = {};
    const partial: tensorflow.ITensor = {
      dtype: tensorflow.DataType.DT_FLOAT,
      tensorShape: {dim: [{size: 2}]}
    };
    expect(JSON.stringify(empty)).toBe('{}');
    expect(Object.keys(partial)).toEqual(['dtype', 'tensorShape']);
    expect('floatVal' in partial).toBe(false);
    const raw: tensorflow.IAttrValue = {b: false};
    expect(raw).toEqual({b: false});
    expect('i' in raw).toBe(false);
  });
});

describe('converter cache and attribute fallback regressions', () => {
  it('reuses cached tuple identity and preserves the empty-name bypass', () => {
    // CG305: The cache stores parser tuples with an optional output label and preserves their identity.
    //@cg-expect-error
    const cache = new Map<string, [string, number, string?]>();
    const context = new ExecutionContext({}, {}, {}, {}, cache);
    // CG305: The parsed tuple's optional output label is part of the contract under test.
    //@cg-expect-error
    const first = parseNodeName('op:output:3', context);
    // CG305: This assertion compares the exact parsed three-slot tuple.
    //@cg-expect-error
    expect(first).toEqual(['op', 3, 'output']);
    // CG305: The cache must return the same tuple object, even though the tuple type permits an absent output label.
    //@cg-expect-error
    expect(parseNodeName('op:output:3', context)).toBe(first);
    // CG305: The required cached tuple is checked for presence and exact object identity.
    //@cg-expect-error
    expect(test_util.requiredTestValue(cache.get('op:output:3'), 'cached tuple')).toBe(first);
    // CG305: The empty-name parser bypass must return an explicit undefined output label.
    //@cg-expect-error
    expect(parseNodeName('', context)).toEqual(['', 0, undefined]);
    expect(cache.has('')).toBe(false);
  });

  it('retains attribute fallback and non-explicit padding', () => {
    const node: Node = {name: 'pad', op: 'Conv2D', category: 'convolution',
      inputNames: [], inputs: [], children: [], inputParams: {},
      attrParams: {pad: {value: 'same', type: 'string'}}};
    const context = new ExecutionContext();
    // Compare before invoking Jasmine to avoid expanding recursive ValueType.
    expect(getParamValue('pad', node, {}, context) === 'same').toBe(true);
    // CG305: The absent parameter deliberately resolves to undefined; the test verifies that contract.
    //@cg-expect-error
    expect(getParamValue('absent', node, {}, context) === undefined).toBe(true);
    expect(getPadding(node, {}, context) === 'same').toBe(true);
  });
});

describe('graph classification and dtype dispatch', () => {
  it('classifies placeholders, constants and other zero-input nodes separately', () => {
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'placeholder', op: 'Placeholder'},
      {name: 'weight', op: 'Const'},
      {name: 'init', op: 'NoOp'},
      {name: 'consumer', op: 'Identity', input: ['placeholder']}
    ]});
    expect(graph.placeholders.map(node => node.name)).toEqual(['placeholder']);
    expect(graph.weights.map(node => node.name)).toEqual(['weight']);
    expect(test_util.requiredTestProperty(graph, 'initNodes')
        .map(node => node.name)).toEqual(['init']);
  });
  it('keeps numeric and string dtype aliases and rejects unknown names', () => {
    expect(parseDtypeParam(tensorflow.DataType.DT_FLOAT)).toBe('float32');
    expect(parseDtypeParam('DT_FLOAT')).toBe('float32');
    expect(parseDtypeParam('DT_INT64')).toBe('int32');
    expect(parseDtypeParam('invalid')).toBeNull();
  });
  it('rejects a function definition without its signature name', () => {
    expect(() => OperationMapper.Instance.transformGraph({
      node: [], library: {function: [{signature: {}}]}
    })).toThrowError(/missing its signature name/);
  });
});


describe('typed executor operation doubles', () => {
  it('preserves the original function and permits a typed stub result', () => {
    const original = {add: (a: number, b: number) => a + b};
    const operations: typeof original = {...original};
    const add = spyOn(operations, 'add').and.callThrough();
    expect(operations.add(2, 3)).toBe(5);
    expect(add).toHaveBeenCalledWith(2, 3);
    add.and.returnValue(7);
    expect(operations.add(2, 3)).toBe(7);
    expect(original.add(2, 3)).toBe(5);
  });
});


describe('operation mapper list attribute defaults', () => {
  it('preserves defaults for absent lists and preserves present empty lists', () => {
    const attrs: {[key: string]: tensorflow.IAttrValue} = {
      missingList: {}, emptyList: {list: {}},
      explicitEmpty: {list: {type: [], s: [], shape: [], b: []}}
    };
    const dtypeDefault: Array<'float32'> = ['float32'];
    const stringDefault = ['fallback'];
    const shapeDefault = [[2]];
    const boolDefault = [true];
    for (const key of ['missing', 'missingList', 'emptyList']) {
      expect(getDtypeArrayParam(attrs, key, dtypeDefault)).toBe(dtypeDefault);
      expect(getStringArrayParam(attrs, key, stringDefault)).toBe(stringDefault);
      expect(getTensorShapeArrayParam(attrs, key, shapeDefault)).toBe(shapeDefault);
      expect(getBoolArrayParam(attrs, key, boolDefault)).toBe(boolDefault);
    }
    expect(getDtypeArrayParam(attrs, 'explicitEmpty', dtypeDefault)).toEqual([]);
    expect(getStringArrayParam(attrs, 'explicitEmpty', stringDefault)).toEqual([]);
    expect(getTensorShapeArrayParam(attrs, 'explicitEmpty', shapeDefault)).toEqual([]);
    expect(getBoolArrayParam(attrs, 'explicitEmpty', boolDefault)).toEqual([]);
  });

  it('retains case selection, zero dimensions and false boolean values', () => {
    const attrs = {values: {list: {s: ['TkhXQw=='],
      shape: [{dim: [{size: 0}, {size: '3'}]}],
      type: [tensorflow.DataType.DT_INT32], b: [false, true]}}};
    expect(getStringArrayParam(attrs, 'values', [], true)).toEqual(['NHWC']);
    expect(getStringArrayParam(attrs, 'values', [])).toEqual(['nhwc']);
    expect(getTensorShapeArrayParam(attrs, 'values', [])).toEqual([[0, 3]]);
    expect(getDtypeArrayParam(attrs, 'values', [])).toEqual(['int32']);
    expect(getBoolArrayParam(attrs, 'values', [])).toEqual([false, true]);
  });
});


describe('graph signature mapping', () => {
  it('classifies init nodes and preserves input alias precedence', () => {
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'input', op: 'Placeholder'},
      {name: 'weight', op: 'Const'},
      {name: 'init', op: 'NoOp'},
      {name: 'result', op: 'Identity', input: ['input']}
    ]}, {
      inputs: {inputAlias: {name: 'input:0'}},
      outputs: {outputAlias: {name: 'input:0'}, missing: {name: 'absent:0'}}
    });
    expect(graph.placeholders.map(node => node.name)).toEqual(['input']);
    expect(graph.weights.map(node => node.name)).toEqual(['weight']);
    expect(test_util.requiredTestProperty(graph, 'initNodes')
        .map(node => node.name)).toEqual(['init']);
    expect(graph.inputs.map(node => node.name)).toEqual(['input']);
    expect(graph.outputs.map(node => node.name)).toEqual(['input']);
    expect(new GraphExecutor(graph).outputNodes).toEqual(['inputAlias']);
  });
  it('preserves signature order, aliases and missing-node filtering', () => {
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'first', op: 'Placeholder'},
      {name: 'second', op: 'Placeholder'},
      {name: 'result', op: 'Identity', input: ['first']}
    ]}, {
      inputs: {secondAlias: {name: 'second:0'}, missing: {name: 'absent:0'},
        firstAlias: {name: 'first:0'}},
      outputs: {resultAlias: {name: 'result:0'}, missing: {name: 'absent:0'}}
    });
    expect(graph.inputs.map(node => node.name)).toEqual(['second', 'first']);
    expect(graph.inputs.map(node => test_util.requiredTestProperty(node, 'signatureKey'))).toEqual(['secondAlias', 'firstAlias']);
    expect(graph.outputs.map(node => node.name)).toEqual(['result']);
    expect(graph.outputs.map(node => test_util.requiredTestProperty(node, 'signatureKey'))).toEqual(['resultAlias']);
    expect(graph.outputs.map(node => node.inputs.map(input => input.name))).toEqual([['first']]);
  });
});


describe('graph executor input and output metadata', () => {
  it('preserves missing attributes, scalar shape and shape identity', () => {
    const shape: number[] = [];
    const input: Node = {name: 'input', op: 'Placeholder', category: 'graph',
      inputNames: [], inputs: [], inputParams: {}, children: [],
      attrParams: {shape: {value: shape, type: 'shape'},
        dtype: {value: 'float32', type: 'dtype'}}};
    const output: Node = {...input, name: 'output', attrParams: {}};
    const graph: Graph = {nodes: {input, output}, placeholders: [input],
      inputs: [input], outputs: [output], weights: []};
    const executor = new GraphExecutor(graph);
    const inputInfo = test_util.requiredTestElement(executor.inputs, 0);
    const outputInfo = test_util.requiredTestElement(executor.outputs, 0);
    expect(inputInfo.name).toBe('input');
    expect(test_util.requiredTestProperty(inputInfo, 'shape')).toBe(shape);
    expect(inputInfo.dtype).toBe('float32');
    expect(outputInfo.name).toBe('output');
    // CG305: The missing output shape is asserted to remain undefined.
    //@cg-expect-error
    expect(outputInfo.shape).toBeUndefined();
    expect(outputInfo.dtype).toBeUndefined();
    expect(Object.keys(outputInfo)).toEqual(['name', 'shape', 'dtype']);
  });
});

describe('graph dictionaries treat names as data', () => {
  it('keeps own accessor values, nulls and missing weights distinct', () => {
    const value = new Tensor<Rank.R0>([], 'float32', {}, 421);
    const weights = [value];
    let reads = 0;
    const entries: {[name: string]: Tensor[]|null} = {
      ['__proto__']: weights, absent: null,
      get accessor() {
        reads++;
        return weights;
      }};
    // CG305: Verify that inherited constructor is not an own graph value.
    //@cg-expect-error
    expect(typeof ownGraphValue(entries, 'constructor')).toBe('undefined');
    // CG305: Verify missing graph value remains undefined rather than null.
    //@cg-expect-error
    expect(typeof ownGraphValue(entries, 'missing')).toBe('undefined');
    // CG305: Verify explicit own null remains distinct from missing graph entries.
    //@cg-expect-error
    expect(ownGraphValue(entries, 'absent') === null).toBeTrue();
    expect((ownGraphValue(entries, 'accessor') ?? null)).toBe(weights);
    expect(reads).toBe(1);
    expect(ownGraphEntry(entries, 'missing')).toBeNull();
    const context = new ExecutionContext(entries);
    expect(context.getWeight('missing')).toBeUndefined();
    expect(context.getWeight('__proto__')).toBe(weights);
    expect(context.getWeight('accessor')).toBe(weights);
    expect(reads).toBe(2);
  });
  it('rejects inherited entries but preserves own names and context precedence', () => {
    const context = new ExecutionContext();
    const value = new Tensor<Rank.R0>([], 'float32', {}, 420);
    const resourceManager = new ResourceManager();
    expect(getTensor('constructor', {}, context, resourceManager)).toBeUndefined();
    expect(getTensorsForCurrentContext('toString', {}, context)).toBeUndefined();
    const tensors = {['__proto__']: [value], constructor: [value]};
    expect(getTensor('__proto__', tensors, context)).toBe(value);
    expect(getTensor('constructor', tensors, context, resourceManager)).toBe(value);
    context.enterFrame('frame');
    const nested = copyGraphEntries(tensors);
    setGraphEntry(nested, 'constructor-/frame-0', []);
    // CG305: The graph dictionary test verifies own-property presence of a prototype-named key.
    //@cg-expect-error
    expect(Object.prototype.hasOwnProperty.call(nested, '__proto__')).toBe(true);
    expect(Reflect.getPrototypeOf(nested)).toBe(Object.prototype);
    expect(getTensor('constructor', nested, context)).toBeUndefined();
    expect(getTensor('__proto__', nested, context)).toBe(value);
  });

  it('preserves own weight names in both execution paths', async () => {
    // These are pre-existing weights, so neither path needs a backend kernel.
    const environment = env();
    const originalGetBool = environment.getBool;
    const getBool = (name: string): boolean =>
        Reflect.apply(originalGetBool, environment, [name]);
    spyOn(environment, 'getBool').and.callFake(name =>
        name === 'KEEP_INTERMEDIATE_TENSORS' ? false : getBool(name));
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: '__proto__', op: 'Const'},
      {name: 'constructor', op: 'Const'}
    ]});
    const first = new Tensor<Rank.R0>([], 'float32', {}, 423);
    const second = new Tensor<Rank.R0>([], 'float32', {}, 424);
    const executor = new GraphExecutor(graph);
    const weights = {['__proto__']: [first], constructor: [second]};
    executor.weightMap = weights;
    const outputs = ['__proto__', 'constructor'];
    const sync = executor.execute({}, outputs);
    expect(test_util.requiredTestElement(sync, 0)).toBe(first);
    expect(test_util.requiredTestElement(sync, 1)).toBe(second);
    const asyncResult = await executor.executeAsync({}, outputs);
    expect(test_util.requiredTestElement(asyncResult, 0)).toBe(first);
    expect(test_util.requiredTestElement(asyncResult, 1)).toBe(second);
    expect(executor.weightMap).toBe(weights);
    expect(Object.keys(weights)).toEqual(outputs);
  });

  it('registers and deregisters op names without prototype collisions', () => {
    expect(getRegisteredOp('constructor')).toBeUndefined();
    const value = new Tensor<Rank.R0>([], 'float32', {}, 421);
    try {
      registerOp('__proto__', () => value);
      expect(test_util.requiredTestProperty(getRegisteredOp('__proto__'), 'tfOpName')).toBe('__proto__');
    } finally {
      deregisterOp('__proto__');
    }
    expect(getRegisteredOp('__proto__')).toBeUndefined();
  });

  it('preserves special graph names, aliases and topological ordering', () => {
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'constructor', op: 'Placeholder'},
      {name: '__proto__', op: 'Identity', input: ['constructor']}
    ]}, {
      inputs: {['__proto__']: {name: 'constructor:0'}},
      outputs: {result: {name: '__proto__:0'}, missing: {name: 'toString:0'}}
    });
    expect(Object.keys(graph.nodes)).toEqual(['constructor', '__proto__']);
    expect(graph.inputs.map(node => test_util.requiredTestProperty(node, 'signatureKey'))).toEqual(['__proto__']);
    expect(graph.outputs.map(node => node.name)).toEqual(['__proto__']);
    const value = new Tensor<Rank.R0>([], 'float32', {}, 422);
    const inputs = {constructor: value};
    const info = getExecutionSubgraph(inputs, graph.outputs, {});
    expect(info.missingInputs).toEqual([]);
    expect(topologicalNodes(graph, info).map(node => node.name)).toEqual(['constructor', '__proto__']);
    expect(() => OperationMapper.Instance.transformGraph({node: [
      {name: 'bad', op: 'Identity', input: ['constructor']}
    ]})).toThrowError(/Missing input node/);
  });
});


describe('graph feed and model names', () => {
  beforeEach(() => {
    const environment = env();
    const originalGetBool = environment.getBool;
    const getBool = (name: string): boolean =>
        Reflect.apply(originalGetBool, environment, [name]);
    spyOn(environment, 'getBool').and.callFake(name =>
        name === 'KEEP_INTERMEDIATE_TENSORS' ? false : getBool(name));
  });

  it('retains distinct output slots of one fed node in sync and async execution', async () => {
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: '__proto__', op: 'Placeholder'}
    ]});
    const first = new Tensor<Rank.R0>([], 'float32', {}, 901);
    const second = new Tensor<Rank.R0>([], 'float32', {}, 902);
    const weight = new Tensor<Rank.R0>([], 'float32', {}, 903);
    const executor = new GraphExecutor(graph);
    const weightSlots = [weight];
    executor.weightMap = {['__proto__']: weightSlots};
    const outputs = ['__proto__:0', '__proto__:1'];
    for (const feeds of [
      {'__proto__:0': first, '__proto__:1': second},
      {'__proto__:1': second, '__proto__:0': first}
    ]) {
      expect(executor.execute(feeds, outputs)).toEqual([first, second]);
      expect(await executor.executeAsync(feeds, outputs)).toEqual([first, second]);
      expect(test_util.requiredTestEntry(executor.weightMap, '__proto__')).toBe(weightSlots);
      expect(weightSlots).toEqual([weight]);
    }
  });

  it('preserves positional input aliases and structured result keys', async () => {
    const signature: tensorflow.ISignatureDef = {
      inputs: {['__proto__']: {name: 'input:0'}},
      outputs: {['__proto__']: {name: 'input:0'}}
    };
    const artifacts: io.ModelArtifacts = {modelTopology: {
      versions: {producer: 1, minConsumer: 0},
      node: [{name: 'input', op: 'Placeholder'}]},
      weightData: new ArrayBuffer(0), weightSpecs: [], signature,
      userDefinedMetadata: {structuredOutputKeys: ['__proto__']}};
    const model = new GraphModel({load: () => artifacts});
    expect(model.load()).toBe(true);
    const asyncModel = new GraphModel({load: async () => artifacts});
    expect(await asyncModel.load()).toBe(true);
    const input = new Tensor<Rank.R0>([], 'float32', {}, 904);
    const named: NamedTensorMap = {['__proto__']: input};
    const check = (result: Tensor|Tensor[]|NamedTensorMap) => {
      if (result instanceof Tensor || Array.isArray(result)) {
        throw new Error('Expected structured outputs');
      }
      expect(Object.keys(result)).toEqual(['__proto__']);
      expect(Reflect.getPrototypeOf(result)).toBe(Object.prototype);
      expect(test_util.requiredTestEntry(result, '__proto__')).toBe(input);
    };
    // Use the input alias as output alias too, since both refer to one node.
    check(model.predict(input));
    check(await asyncModel.predictAsync(named));
  });

  it('retains captured resource keys and weight names without changing the caller map prototype', () => {
    const captured = new Tensor<Rank.R0>([], 'float32', {}, 905);
    const signature: tensorflow.ISignatureDef = {
      inputs: {['__proto__']: {name: 'input:0', resourceId: 0}},
      outputs: {['__proto__']: {name: 'input:0'}}
    };
    const initializerSignature: tensorflow.ISignatureDef = {
      outputs: {['__proto__']: {name: '__proto__:0', resourceId: 0}}
    };
    const model = new GraphModel('unused', {}, {
      ...io, decodeWeights: () => ({['__proto__']: captured})
    });
    model.loadSync({modelTopology: {versions: {producer: 1, minConsumer: 0},
      node: [{name: 'input', op: 'Placeholder'}]},
      modelInitializer: {node: [{name: '__proto__', op: 'Const'}]},
      weightData: new ArrayBuffer(0), weightSpecs: [], signature, initializerSignature});
    const named: NamedTensorMap = {};
    expect(model.execute(named)).toBe(captured);
    expect(Object.keys(named)).toEqual(['__proto__']);
    expect(Reflect.getPrototypeOf(named)).toBe(Object.prototype);
    expect(test_util.requiredTestEntry(named, '__proto__')).toBe(captured);
    expect(Object.keys(model.weights)).toEqual(['__proto__']);
    expect(Reflect.getPrototypeOf(model.weights)).toBe(Object.prototype);
    expect(test_util.requiredTestEntry(model.weights, '__proto__')).toEqual([captured]);
    expect(model.execute([])).toBe(captured);
  });
});


describe('graph debug flag failure recovery', () => {
  it('executes both paths when flag lookup throws a non-Error value', async () => {
    const environment = env();
    const originalGetBool = environment.getBool;
    const getBool = (name: string): boolean =>
        Reflect.apply(originalGetBool, environment, [name]);
    spyOn(environment, 'getBool').and.callFake(name => {
      if (name === 'KEEP_INTERMEDIATE_TENSORS') {
        throw null;
      }
      return getBool(name);
    });
    const warn = spyOn(console, 'warn');
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'input', op: 'Placeholder'}
    ]});
    const value = new Tensor<Rank.R0>([], 'float32', {}, 906);
    const executor = new GraphExecutor(graph);
    expect(executor.weightIds).toEqual([]);
    expect(executor.execute({input: value}, ['input'])).toEqual([value]);
    // CG305: Jasmine console spies have variadic arbitrary arguments; the test checks the complete first warning list.
    //@cg-expect-error
    expect(warn.calls.allArgs()).toEqual([['null']]);
    expect(await executor.executeAsync({input: value}, ['input'])).toEqual([value]);
    // CG305: Jasmine console spies have variadic arbitrary arguments; the test checks the complete ordered warning list.
    //@cg-expect-error
    expect(warn.calls.allArgs()).toEqual([
      ['null'], ['null'],
      ['This model execution did not contain any nodes with control ' +
       'flow or dynamic output shapes. You can use model.execute() instead.']
    ]);
  });
});


describe('mapped tensor range contracts', () => {
  it('selects a single tensor for an omitted end even at the last index', () => {
    const first = new Tensor<Rank.R0>([], 'float32', {}, 910);
    const second = new Tensor<Rank.R0>([], 'float32', {}, 911);
    const third = new Tensor<Rank.R0>([], 'float32', {}, 912);
    const graph = OperationMapper.Instance.transformGraph({node: [
      {name: 'first', op: 'Placeholder'},
      {name: 'second', op: 'Placeholder'},
      {name: 'third', op: 'Placeholder'},
      {name: 'skip', op: 'NoOp'},
      {name: 'target', op: 'Identity', input: ['first', 'second', 'third']}
    ]});
    const node = test_util.requiredTestEntry(graph.nodes, 'target');
    const tensors = {first: [first], second: [second], third: [third]};
    const context = new ExecutionContext();
    const check = (start: number, expected: Tensor[], end: number = null) => {
      node.inputParams.x = end == null ?
          {type: 'tensors', inputIndexStart: start} :
          {type: 'tensors', inputIndexStart: start, inputIndexEnd: end};
      const result = getParamValue('x', node, tensors, context);
      if (!Array.isArray(result)) {
        throw new Error('Expected mapped tensor list');
      }
      expect(result.length).toBe(expected.length);
      for (const [index, tensor] of expected.entries()) {
        expect(test_util.requiredTestElement(result, index) === tensor).toBeTrue();
      }
    };
    check(-1, [third]);
    check(-2, [second]);
    check(1, [second]);
    check(-2, [second, third], 0);
    check(-2, [second], -1);
    check(3, []);
    check(-4, []);
    node.inputs[1] = test_util.requiredTestEntry(graph.nodes, 'skip');
    node.inputNames[1] = 'skip';
    check(0, [first, third], 0);
    check(1, []);
    node.inputs = [];
    node.inputNames = [];
    check(-1, []);
  });
});

describe('fused bias operand counts', () => {
  it('accepts each exact count and preserves the operation-specific errors', () => {
    expect(() => validateFusedBiasArguments(1, false, 'Fused MatMul')).not.toThrow();
    expect(() => validateFusedBiasArguments(2, true, 'Fused MatMul')).not.toThrow();
    expect(() => validateFusedBiasArguments(0, false, 'Fused MatMul'))
        .toThrowError('Fused MatMul with BiasAdd must have one extra argument: bias.');
    expect(() => validateFusedBiasArguments(1, true, 'Fused MatMul'))
        .toThrowError('Fused MatMul with BiasAdd and Prelu must have two extra arguments: bias and alpha.');
    expect(() => validateFusedBiasArguments(3, false, 'FusedConv2d and DepthwiseConv2d'))
        .toThrowError('FusedConv2d and DepthwiseConv2d with BiasAdd must have one extra argument: bias.');
    expect(() => validateFusedBiasArguments(1, true, 'FusedConv2d and DepthwiseConv2d'))
        .toThrowError('FusedConv2d and DepthwiseConv2d with BiasAdd and Prelu must have two extra arguments: bias and alpha.');
  });
});


describe('validated custom operation dispatch', () => {
  it('keeps registration misses, callback receiver, output order and async results', async () => {
    const op = 'CG305CustomDispatchFixture';
    const a = new Tensor<Rank.R0>([], 'float32', {}, 601);
    const b = new Tensor<Rank.R0>([], 'float32', {}, 602);
    const node: Node = {name: 'custom', op, category: 'custom', inputNames: [],
      inputs: [], inputParams: {}, attrParams: {}, children: [],
      rawAttrs: {zero: {i: 0}, disabled: {b: false}, absent: {}}};
    const context = new ExecutionContext();
    expect(() => executeOp(node, {}, context)).toThrowError(TypeError,
        'Custom op CG305CustomDispatchFixture is not registered.');
    let receiverMatches = false;
    let reads = 0;
    registerOp(op, () => [a, b]);
    try {
      const mapper = getRegisteredOp(op);
      const callback: OpExecutor = function(this: OpMapper, value) {
        receiverMatches = this === mapper;
        expect(test_util.requiredTestEntry(value.attrs, 'zero')).toBe(0);
        expect(test_util.requiredTestEntry(value.attrs, 'disabled')).toBeFalse();
        expect(Object.keys(value.attrs)).toEqual(['zero', 'disabled', 'absent']);
        expect(JSON.stringify(value.attrs)).toBe('{"zero":0,"disabled":false}');
        return [a, b];
      };
      Object.defineProperty(mapper, 'customExecutor', {configurable: true,
        get: () => { reads++; return callback; }});
      expect(executeOp(node, {}, context)).toEqual([a, b]);
      expect(receiverMatches).toBeTrue();
      expect(reads).toBe(2);
      registerOp(op, async () => [b, a]);
      expect(await executeOp(node, {}, context)).toEqual([b, a]);
      Reflect.deleteProperty(getRegisteredOp(op), 'customExecutor');
      expect(() => executeOp(node, {}, context)).toThrowError(TypeError,
          'Custom op CG305CustomDispatchFixture is not registered.');
    } finally {
      deregisterOp(op);
    }
  });

  it('retains scalar precedence and does not read later protobuf fields', () => {
    const raw: tensorflow.IAttrValue = {i: 0, f: null,
      get s(): never { throw new Error('Unexpected string read'); },
      get list(): never { throw new Error('Unexpected list read'); }};
    const node: Node = {name: 'presence', op: 'custom', category: 'custom',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: [],
      rawAttrs: {value: raw, nullScalar: {i: null, b: false}, empty: {list: {}}}};
    const value = new NodeValueImpl(node, {}, new ExecutionContext());
    expect(test_util.requiredTestEntry(value.attrs, 'value')).toBe(0);
    expect(test_util.requiredTestEntry(value.attrs, 'nullScalar')).toBeFalse();
    expect(Object.keys(value.attrs)).toEqual(['value', 'nullScalar', 'empty']);
    expect(JSON.stringify(value.attrs)).toBe('{"value":0,"nullScalar":false}');
  });
});


describe('graph model loader field and ownership contracts', () => {
  it('passes inherited and omitted decoder inputs unchanged, then reads topology and metadata', () => {
    const reads: string[] = [];
    const first = new Tensor<Rank.R0>([], 'float32', {}, 931);
    const second = new Tensor<Rank.R0>([], 'float32', {}, 932);
    spyOn(first, 'dispose').and.callFake(() => {reads.push('first.dispose');});
    spyOn(second, 'dispose').and.callFake(() => {reads.push('second.dispose');});
    const specs: io.WeightsManifestEntry[] = [];
    const artifacts: io.ModelArtifacts = {
      get modelTopology() {
        reads.push('topology');
        return {versions: {producer: 3, minConsumer: 0}, node: [
          {name: 'first', op: 'Const'}, {name: 'second', op: 'Const'}]};
      },
      get userDefinedMetadata() {
        reads.push('metadata');
        return {structuredOutputKeys: ['first', 'second']};
      }
    };
    expect(Reflect.setPrototypeOf(artifacts, {
      get weightData(): null {
        expect(Object.is(this, artifacts)).toBeTrue();
        reads.push('data');
        return null;
      },
      get weightSpecs() {
        expect(Object.is(this, artifacts)).toBeTrue();
        reads.push('specs');
        return specs;
      }
    })).toBeTrue();
    const seen: Array<{data: io.WeightData, specs: io.WeightsManifestEntry[]}> = [];
    const model = new GraphModel({load: () => artifacts}, {}, {
      ...io, decodeWeights: (data, weights) => {
        reads.push('decode');
        seen.push({data, specs: weights});
        return {first, second};
      }
    });
    expect(model.load()).toBeTrue();
    expect(reads).toEqual(['data', 'specs', 'decode', 'topology', 'metadata']);
    expect(test_util.requiredTestElement(seen, 0).data).toBeNull();
    expect(test_util.requiredTestElement(seen, 0).specs).toBe(specs);
    expect(model.modelVersion).toBe('3.0');
    expect(Object.keys(model.weights)).toEqual(['first', 'second']);
    expect(test_util.requiredTestEntry(model.weights, 'first')).toEqual([first]);
    model.dispose();
    expect(reads.slice(-2)).toEqual(['first.dispose', 'second.dispose']);

    const omitted: io.ModelArtifacts = {
      modelTopology: {versions: {producer: 1, minConsumer: 0}, node: []}
    };
    const decoder = new GraphModel('unused', {}, {
      ...io, decodeWeights: (data, weights) => {
        seen.push({data, specs: weights});
        return {};
      }
    });
    expect(decoder.loadSync(omitted)).toBeTrue();
    Object.defineProperty(omitted, 'weightData', {enumerable: true});
    Object.defineProperty(omitted, 'weightSpecs', {enumerable: true});
    expect(decoder.loadSync(omitted)).toBeTrue();
    expect(test_util.requiredTestElement(seen, 1).data).toBeUndefined();
    expect(test_util.requiredTestElement(seen, 1).specs).toBeUndefined();
    expect(test_util.requiredTestElement(seen, 2)).toEqual(test_util.requiredTestElement(seen, 1));
    decoder.dispose();
  });

  it('retains the original decoder failure and missing-topology error order', () => {
    const reads: string[] = [];
    const original = new Error('decode fixture');
    const artifacts: io.ModelArtifacts = {
      get weightData(): ArrayBuffer {reads.push('data'); return new ArrayBuffer(0);},
      get weightSpecs(): io.WeightsManifestEntry[] {reads.push('specs'); return [];},
      get userDefinedMetadata() {reads.push('metadata'); return {};}
    };
    const broken = new GraphModel('unused', {}, {
      ...io, decodeWeights: () => {reads.push('decode'); throw original;}
    });
    expect(() => broken.loadSync(artifacts)).toThrow(original);
    expect(reads).toEqual(['data', 'specs', 'decode']);
    const model = new GraphModel('unused', {}, {
      ...io, decodeWeights: () => {reads.push('decode'); return {};}
    });
    expect(() => model.loadSync(artifacts)).toThrowError(TypeError);
    expect(reads).toEqual(['data', 'specs', 'decode', 'data', 'specs', 'decode', 'metadata']);
  });

  it('retains streaming callback receiver, getter order and decoder error timing', async () => {
    const reads: string[] = [];
    const stream = new ReadableStream<ArrayBuffer>({start(controller) {controller.close();}});
    const reader: () => ReadableStreamDefaultReader<ArrayBuffer> = stream.getReader;
    Object.defineProperty(stream, 'getReader', {
      configurable: true,
      value() {
        reads.push('reader');
        return Reflect.apply(reader, stream, []);
      }
    });
    const artifacts: io.ModelArtifacts = {
      get modelTopology(): tensorflow.IGraphDef {
        reads.push('topology');
        return {versions: {producer: 1, minConsumer: 0}, node: []};
      },
      get weightSpecs(): io.WeightsManifestEntry[] {reads.push('specs'); return [];},
      get getWeightStream() {
        reads.push('stream getter');
        return function(this: io.ModelArtifacts) {
          expect(Object.is(this, artifacts)).toBeTrue();
          reads.push('stream call');
          return stream;
        };
      }
    };
    const model = new GraphModel({load: async () => artifacts});
    expect(await model.load()).toBeTrue();
    expect(reads).toEqual(['stream getter', 'stream getter', 'stream getter',
      'stream call', 'specs', 'reader', 'topology']);
    expect(stream.locked).toBeTrue();
    model.dispose();

    const missing = new ReadableStream<ArrayBuffer>({start(controller) {controller.close();}});
    const invalid: io.ModelArtifacts = {getWeightStream: () => missing,
      get modelTopology(): {} {throw new Error('Topology must not be read');}};
    const failing = new GraphModel({load: async () => invalid});
    expect((await fixtureChecks.rejectedError(failing.load())) instanceof TypeError).toBeTrue();
    expect(missing.locked).toBeTrue();
  });
});

describe('legacy graph executor lookup and print contracts', () => {
  it('preserves Const direct inherited access and absent versus null results', () => {
    const value = new Tensor<Rank.R0>([], 'float32', {}, 933);
    const values = [value];
    const node: Node = {name: 'entry', op: 'Const', category: 'graph',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: []};
    const context = new ExecutionContext();
    let reads = 0;
    const entries: {[key: string]: Tensor[]} = {};
    expect(Reflect.setPrototypeOf(entries, {get entry() {
      expect(this).toBe(entries);
      reads++;
      return values;
    }})).toBeTrue();
    expect(executeGraphOp(node, entries, context)).toBe(values);
    expect(reads).toBe(1);
    Object.defineProperty(entries, 'entry', {value: null, configurable: true});
    expect(executeGraphOp(node, entries, context)).toBeNull();
    Object.defineProperty(entries, 'entry', {configurable: true});
    Reflect.deleteProperty(entries, 'entry');
    Object.defineProperty(entries, 'entry', {configurable: true});
    expect(executeGraphOp(node, entries, context)).toBeUndefined();
    expect(executeGraphOp(node, {}, context)).toBeUndefined();
    expect(reads).toBe(1);
  });

  it('prints indexed data in order without using custom tensor or value iterators', () => {
    const input = new Tensor<Rank.R0>([], 'float32', {}, 934);
    const first = new Tensor<Rank.R1>([3], 'float32', {}, 935);
    const second = new Tensor<Rank.R1>([3], 'float32', {}, 936);
    const data = [first, second];
    const values = new Float32Array([3, 7, 9]);
    Object.defineProperty(data, Symbol.iterator, {value: () => {throw new Error('tensor iterator');}});
    Object.defineProperty(values, Symbol.iterator, {value: () => {throw new Error('value iterator');}});
    const firstRead = spyOn(first, 'dataSync').and.returnValue(values);
    const secondRead = spyOn(second, 'dataSync').and.returnValue(new Float32Array([4, 6, 8]));
    const node: Node = {name: 'print', op: 'Print', category: 'graph',
      inputNames: [], inputs: [], inputParams: {}, children: [], attrParams: {
        x: {type: 'tensor', value: input}, data: {type: 'tensors', value: data},
        message: {type: 'string', value: 'fixture'}, summarize: {type: 'number', value: 2}
      }};
    const logged: Array<Array<string|number[]>> = [];
    spyOn(console, 'log').and.callFake((...args: Array<string|number[]>) => {logged.push(args);});
    spyOn(console, 'warn');
    expect(executeGraphOp(node, {}, new ExecutionContext())).toEqual([input]);
    expect(logged).toEqual([['fixture'], [[3, 7]], [[4, 6]]]);
    expect(firstRead).toHaveBeenCalledBefore(secondRead);
    secondRead.and.throwError('second read failure');
    logged.length = 0;
    expect(() => executeGraphOp(node, {}, new ExecutionContext())).toThrowError('second read failure');
    expect(logged).toEqual([['fixture'], [[3, 7]]]);
  });
});

describe('mapped convolution and reverse parameter resolution', () => {
  it('preserves omitted activation and bias, operand identities and validation order', () => {
    const x = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 937);
    const filter = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 938);
    const bias = new Tensor<Rank.R1>([1], 'float32', {}, 939);
    const ops = {...tfOps, fused: {...tfOps.fused}};
    const conv = spyOn(ops.fused, 'conv2d').and.returnValue(x);
    const depth = spyOn(ops.fused, 'depthwiseConv2d').and.returnValue(x);
    const node: Node = {name: 'fused', op: '_FusedConv2D', category: 'convolution',
      inputNames: [], inputs: [], children: [], inputParams: {}, attrParams: {
        x: {type: 'tensor', value: x}, filter: {type: 'tensor', value: filter},
        args: {type: 'tensors', value: [bias]},
        fusedOps: {type: 'string[]', value: ['biasadd']},
        numArgs: {type: 'number', value: 1},
        strides: {type: 'number[]', value: [1, 1, 1, 1]},
        dilations: {type: 'number[]', value: [1, 1, 1, 1]},
        pad: {type: 'string', value: 'same'}, dataFormat: {type: 'string', value: 'nhwc'},
        leakyreluAlpha: {type: 'number', value: 0}
      }};
    const context = new ExecutionContext();
    expect(executeConvolution(node, {}, context, ops)).toEqual([x]);
    expect(conv.calls.count()).toBe(1);
    const convCall = conv.calls.mostRecent().args;
    expect(convCall.length).toBe(1);
    const convParams = fixtureChecks.requiredTestElement(convCall, 0);
    expect(Object.keys(convParams).sort()).toEqual([
      'activation', 'bias', 'dataFormat', 'dilations', 'filter',
      'leakyreluAlpha', 'pad', 'preluActivationWeights', 'strides', 'x'
    ]);
    expect(fixtureChecks.inspectTestOwnProperty(convParams, 'activation').kind).toBe('undefined');
    expect(fixtureChecks.inspectTestOwnProperty(convParams, 'preluActivationWeights').kind).toBe('undefined');
    const convOperands = {
      x: fixtureChecks.requiredTestProperty(convParams, 'x'),
      filter: fixtureChecks.requiredTestProperty(convParams, 'filter'),
      strides: fixtureChecks.requiredTestProperty(convParams, 'strides'),
      pad: fixtureChecks.requiredTestProperty(convParams, 'pad'),
      dataFormat: fixtureChecks.requiredTestProperty(convParams, 'dataFormat'),
      dilations: fixtureChecks.requiredTestProperty(convParams, 'dilations'),
      bias: fixtureChecks.requiredTestProperty(convParams, 'bias'),
      leakyreluAlpha: fixtureChecks.requiredTestProperty(convParams, 'leakyreluAlpha')
    };
    expect(convOperands).toEqual({
      x, filter, strides: [1, 1], pad: 'same', dataFormat: 'NHWC',
      dilations: [1, 1], bias, leakyreluAlpha: 0
    });
    expect(convOperands.x).toBe(x);
    expect(convOperands.filter).toBe(filter);
    expect(convOperands.bias).toBe(bias);
    node.op = 'FusedDepthwiseConv2dNative';
    node.attrParams.fusedOps = {type: 'string[]', value: []};
    node.attrParams.args = {type: 'tensors', value: []};
    expect(executeConvolution(node, {}, context, ops)).toEqual([x]);
    expect(depth.calls.count()).toBe(1);
    const depthCall = depth.calls.mostRecent().args;
    expect(depthCall.length).toBe(1);
    const depthParams = fixtureChecks.requiredTestElement(depthCall, 0);
    expect(Object.keys(depthParams).sort()).toEqual([
      'activation', 'bias', 'dataFormat', 'dilations', 'filter',
      'leakyreluAlpha', 'pad', 'preluActivationWeights', 'strides', 'x'
    ]);
    expect(fixtureChecks.inspectTestOwnProperty(depthParams, 'activation').kind).toBe('undefined');
    expect(fixtureChecks.inspectTestOwnProperty(depthParams, 'preluActivationWeights').kind).toBe('undefined');
    expect(fixtureChecks.inspectTestOwnProperty(depthParams, 'bias').kind).toBe('undefined');
    const depthOperands = {
      x: fixtureChecks.requiredTestProperty(depthParams, 'x'),
      filter: fixtureChecks.requiredTestProperty(depthParams, 'filter'),
      strides: fixtureChecks.requiredTestProperty(depthParams, 'strides'),
      pad: fixtureChecks.requiredTestProperty(depthParams, 'pad'),
      dataFormat: fixtureChecks.requiredTestProperty(depthParams, 'dataFormat'),
      dilations: fixtureChecks.requiredTestProperty(depthParams, 'dilations'),
      leakyreluAlpha: fixtureChecks.requiredTestProperty(depthParams, 'leakyreluAlpha')
    };
    expect(depthOperands).toEqual({
      x, filter, strides: [1, 1], pad: 'same', dataFormat: 'NHWC',
      dilations: [1, 1], leakyreluAlpha: 0
    });
    expect(depthOperands.x).toBe(x);
    expect(depthOperands.filter).toBe(filter);
    node.attrParams.fusedOps = {type: 'string[]', value: ['fusedbatchnorm']};
    Object.defineProperty(node.attrParams, 'strides', {get: () => {
      throw new Error('stride read too early');
    }});
    expect(() => executeConvolution(node, {}, context, ops))
        .toThrowError('FusedConv2d and DepthwiseConv2d with FusedBatchNorm is not supported');
    expect(depth.calls.count()).toBe(1);
  });

  it('skips sparse false reverse dimensions but respects inherited true entries', () => {
    const x = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 940);
    const dims = new Array<boolean>(4);
    dims[0] = true;
    dims[2] = false;
    const proto = [false, false, false, true];
    Reflect.deleteProperty(proto, '0');
    Reflect.deleteProperty(proto, '1');
    Reflect.deleteProperty(proto, '2');
    expect(Reflect.setPrototypeOf(dims, proto)).toBeTrue();
    const ops = {...tfOps};
    const reverse = spyOn(ops, 'reverse').and.returnValue(x);
    const node: Node = {name: 'reverse', op: 'Reverse', category: 'slice_join',
      inputNames: [], inputs: [], inputParams: {}, children: [],
      attrParams: {dims: {type: 'bool[]', value: dims}, x: {type: 'tensor', value: x}}};
    expect(executeSliceJoin(node, {}, new ExecutionContext(), ops)).toEqual([x]);
    expect(reverse).toHaveBeenCalledOnceWith(x, [0, 3]);
  });
});

describe('captured resource identifier wire representation', () => {
  it('retains omitted, explicit undefined, null and zero identifiers', () => {
    const absent: tensorflow.ITensorInfo = {name: 'input:0'};
    const unset: tensorflow.ITensorInfo = {...absent};
    Object.defineProperty(unset, 'resourceId', {enumerable: true});
    expect(Object.keys(absent)).toEqual(['name']);
    expect(Object.keys(unset)).toEqual(['name', 'resourceId']);
    expect(JSON.stringify(unset)).toBe(JSON.stringify(absent));
    expect(JSON.stringify({...absent, resourceId: null})).toBe('{"name":"input:0","resourceId":null}');
    expect(JSON.stringify({...absent, resourceId: 0})).toBe('{"name":"input:0","resourceId":0}');
  });
});
