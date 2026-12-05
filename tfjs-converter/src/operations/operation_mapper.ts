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

import {DataType, env} from '@tensorflow/tfjs-core';

import * as tensorflow from '../data/compiled_api';
import {ownGraphEntry, setGraphEntry} from '../data/graph_entries';

import {getRegisteredOp} from './custom_op/register';
import {getNodeNameAndIndex} from './executors/utils';
import * as arithmetic from './op_list/arithmetic';
import * as basicMath from './op_list/basic_math';
import * as control from './op_list/control';
import * as convolution from './op_list/convolution';
import * as creation from './op_list/creation';
import * as dynamic from './op_list/dynamic';
import * as evaluation from './op_list/evaluation';
import * as graph from './op_list/graph';
import * as hashTable from './op_list/hash_table';
import * as image from './op_list/image';
import * as logical from './op_list/logical';
import * as matrices from './op_list/matrices';
import * as normalization from './op_list/normalization';
import * as ragged from './op_list/ragged';
import * as reduction from './op_list/reduction';
import * as sliceJoin from './op_list/slice_join';
import * as sparse from './op_list/sparse';
import * as spectral from './op_list/spectral';
import * as string from './op_list/string';
import * as transformation from './op_list/transformation';
import {AttributeValue, AttrParamMapper, Graph, InputParamValue, Node, OpMapper, ParamValue} from './types';

/** Preserve legacy fallback only for absent modern values, not falsy values. */
function readMappedAttribute<T>(
    // CG305: Mapped protobuf attributes can omit their default; readers must preserve that fallback.
    //@cg-expect-error
    param: AttrParamMapper, read: (name: string, def: AttributeValue|undefined) => T,
    // CG305: Deprecated attribute readers use the same optional default contract.
    //@cg-expect-error
    readDeprecated: (name: string, def: AttributeValue|undefined) => T = read): T {
  // CG305: A mapper can omit its TensorFlow attribute name and default value.
  //@cg-expect-error
  const value = read(param.tfName, param.defaultValue);
  const deprecatedName = param.tfDeprecatedName ?? '';
  // CG305: Deprecated-name fallback triggers only on undefined, not zero or false.
  //@cg-expect-error
  return value === undefined && deprecatedName ?
      // CG305: The deprecated attribute uses the same optional mapper default.
      //@cg-expect-error
      readDeprecated(deprecatedName, param.defaultValue) : value;
}

/** Resolve edges once, after every node has been registered. */
function linkNodes(nodes: {[key: string]: Node}): void {
  for (const node of Object.values(nodes)) {
    node.inputNames.forEach((name, index) => {
      const [nodeName, , outputName] = getNodeNameAndIndex(name);
      const inputNode = ownGraphEntry(nodes, nodeName);
      if (inputNode == null) {
        throw new Error(`Missing input node "${nodeName}" for "${node.name}".`);
      }
      const {outputs = null} = inputNode;
      const outputIndex = outputs == null ? -1 : outputs.indexOf(outputName);
      if (outputIndex !== -1) {
        node.inputNames[index] = `${nodeName}:${outputIndex}`;
      }
      node.inputs.push(inputNode);
      inputNode.children.push(node);
    });
  }
}

function mapSignatureEntries(entries: {[k: string]: tensorflow.ITensorInfo}) {
  return Object.entries(entries || {})
      .reduce<{[key: string]: string}>((prev, [key, entry]) => {
        const {name = null} = entry;
        if (name == null) {
          throw new Error(`Signature entry "${key}" is missing its tensor name.`);
        }
        setGraphEntry(prev, name, key);
        return prev;
      }, {});
}

/** Resolve signature entries in declaration order; omit unknown graph nodes. */
function signatureNodes(
    nodes: {[key: string]: Node}, names: {[key: string]: string}): Node[] {
  const result: Node[] = [];
  for (const [name, key] of Object.entries(names)) {
    const [nodeName] = getNodeNameAndIndex(name);
    const node = ownGraphEntry(nodes, nodeName);
    if (node != null) {
      node.signatureKey = key;
      result.push(node);
    }
  }
  return result;
}

export class OperationMapper {
  private static _instance: OperationMapper;

  private opMappers: {[key: string]: OpMapper};

  // Singleton instance for the mapper
  public static get Instance() {
    return this._instance || (this._instance = new this());
  }

  // Loads the op mapping from the JSON file.
  private constructor() {
    const ops = [
      arithmetic, basicMath, control, convolution, creation, dynamic,
      evaluation, graph, hashTable, image, logical, matrices, normalization,
      ragged, reduction, sliceJoin, sparse, spectral, string, transformation
    ];
    const mappersJson: OpMapper[] = [].concat(...ops.map(op => op.json));

    this.opMappers = mappersJson.reduce<{[key: string]: OpMapper}>(
        (map, mapper: OpMapper) => {
          setGraphEntry(map, mapper.tfOpName, mapper);
          return map;
        },
        {});
  }

  // Converts the model inference graph from Tensorflow GraphDef to local
  // representation for TensorFlow.js API
  transformGraph(
      graph: tensorflow.IGraphDef,
      signature: tensorflow.ISignatureDef = {}): Graph & {functions: {[key: string]: Graph}} {
    const tfNodes = graph.node ?? null;
    if (tfNodes == null) {
      throw new Error('Graph definition is missing its node list.');
    }
    const {nodes, placeholders, weights, initNodes} = this.mapGraphNodes(tfNodes);
    const {inputs: inputSignature = null, outputs: outputSignature = null} =
        signature || {};
    const inputNodeNameToKey = mapSignatureEntries(inputSignature);
    const outputNodeNameToKey = mapSignatureEntries(outputSignature);
    linkNodes(nodes);

    // Resolve outputs before inputs so that the input signature retains
    // precedence when the same node appears in both.
    const outputs = Object.keys(outputNodeNameToKey).length === 0 ?
        Object.values(nodes).filter(node => node.children.length === 0) :
        signatureNodes(nodes, outputNodeNameToKey);
    const inputs = Object.keys(inputNodeNameToKey).length === 0 ?
        placeholders : signatureNodes(nodes, inputNodeNameToKey);
    const functions = this.mapGraphFunctions(graph);

    const result: Graph & {functions: {[key: string]: Graph}} =
        {nodes, inputs, outputs, weights, placeholders, signature, functions};

    if (initNodes.length > 0) {
      result.initNodes = initNodes;
    }

    return result;
  }

  /** Classify nodes while building the graph's name index in source order. */
  private mapGraphNodes(tfNodes: tensorflow.INodeDef[]) {
    const placeholders: Node[] = [];
    const weights: Node[] = [];
    const initNodes: Node[] = [];
    const nodes = tfNodes.reduce<{[key: string]: Node}>((map, node) => {
      const mapped = this.mapNode(node);
      setGraphEntry(map, mapped.name, mapped);
      if (mapped.op.startsWith('Placeholder')) {
        placeholders.push(mapped);
        return map;
      }
      if (mapped.op === 'Const') {
        weights.push(mapped);
        return map;
      }
      if (mapped.inputNames.length === 0) {
        initNodes.push(mapped);
      }
      return map;
    }, {});
    return {nodes, placeholders, weights, initNodes};
  }

  /** Build function subgraphs using their declared signature names. */
  private mapGraphFunctions(graph: tensorflow.IGraphDef) {
    const functions: {[key: string]: Graph} = {};
    const {library = null} = graph;
    const definitions = library == null ? [] : library.function ?? [];
    for (const func of definitions) {
      const signature = func.signature ?? null;
      const name = signature == null ? null : (signature.name ?? null);
      if (signature == null || name == null) {
        throw new Error('Graph function is missing its signature name.');
      }
      setGraphEntry(functions, name, this.mapFunction(func, signature, name));
    }
    return functions;
  }

  private mapNode(node: tensorflow.INodeDef): Node {
    const name = node.name ?? null;
    const op = node.op ?? null;
    if (name == null || op == null) {
      throw new Error('A graph node requires both a name and an operation.');
    }
    // Unsupported ops will cause an error at run-time (not parse time), since
    // they may not be used by the actual execution subgraph.
    const mapper: OpMapper =
        getRegisteredOp(op) || ownGraphEntry(this.opMappers, op) || {tfOpName: op};
    const attrs = node.attr ?? (node.attr = {});
    const {input: inputsFromNode = []} = node;

    const newNode: Node = {
      name,
      op,
      // CG305: An unsupported or custom mapper can have no category; conversion must defer unsupported-op failure until execution.
      //@cg-expect-error
      category: mapper.category,
      inputNames: (inputsFromNode || []).map(input =>
          input.startsWith('^') ? input.slice(1) : input),
      inputs: [],
      children: [],
      inputParams: {},
      attrParams: {},
      rawAttrs: attrs,
      // CG305: Only operations with named outputs carry an outputs mapping.
      //@cg-expect-error
      outputs: mapper.outputs
    };

    const {inputs = null, attrs: mappedAttrs = null} = mapper;
    if (inputs != null) {
      newNode.inputParams =
          inputs.reduce<{[key: string]: InputParamValue}>(
              (map, param) => {
                setGraphEntry(map, param.name, {
                  type: param.type,
                  inputIndexStart: param.start,
                  // CG305: An omitted input end denotes a single operand rather than an explicit range.
                  //@cg-expect-error
                  inputIndexEnd: param.end
                });
                return map;
              },
              {});
    }
    if (mappedAttrs != null) {
      newNode.attrParams =
          mappedAttrs.reduce<{[key: string]: ParamValue}>((map, param) => {
            const type = param.type;
            // CG305: A mapped attribute may have no value, notably omitted shape attributes and tensor-input mappings.
            //@cg-expect-error
            let value: ParamValue['value'];
            switch (param.type) {
              case 'string':
                value = readMappedAttribute(param,
                    // CG305: String attribute conversion receives the mapper's optional default.
                    //@cg-expect-error
                    (name, def) => getStringParam(attrs, name, def as string, param.keepCase ?? false));
                break;
              case 'string[]':
                value = readMappedAttribute(param,
                    // CG305: String list attribute conversion receives the mapper's optional default.
                    //@cg-expect-error
                    (name, def) => getStringArrayParam(attrs, name, def as string[], param.keepCase ?? false));
                break;
              case 'number':
                value = readMappedAttribute(param,
                    // CG305: The primary numeric mapping retains its historical zero fallback.
                    //@cg-expect-error
                    (name, def) => getNumberParam(attrs, name, (def || 0) as number),
                    // CG305: The deprecated numeric mapping receives the optional mapper default.
                    //@cg-expect-error
                    (name, def) => getNumberParam(attrs, name, def as number));
                break;
              case 'number[]':
                value = readMappedAttribute(param,
                    // CG305: Numeric list mapping may omit its default.
                    //@cg-expect-error
                    (name, def) => getNumericArrayParam(attrs, name, def as number[]));
                break;
              case 'bool':
                value = readMappedAttribute(param,
                    // CG305: Boolean mapping may omit its default; false remains distinct.
                    //@cg-expect-error
                    (name, def) => getBoolParam(attrs, name, def as boolean));
                break;
              case 'bool[]':
                value = readMappedAttribute(param,
                    // CG305: Boolean list mapping may omit its default.
                    //@cg-expect-error
                    (name, def) => getBoolArrayParam(attrs, name, def as boolean[]));
                break;
              case 'shape':
                // CG305: Shape mapping preserves the undefined unknown-rank sentinel.
                //@cg-expect-error
                value = readMappedAttribute(param,
                    // CG305: Shape attribute conversion preserves an optional default and unknown-rank result.
                    //@cg-expect-error
                    (name, def) => getTensorShapeParam(attrs, name, def as number[]));
                break;
              case 'shape[]':
                value = readMappedAttribute(param,
                    // CG305: Shape list mapping may omit its default.
                    //@cg-expect-error
                    (name, def) => getTensorShapeArrayParam(attrs, name, def as number[][]));
                break;
              case 'dtype':
                value = readMappedAttribute(param,
                    // CG305: Dtype mapping may omit its default.
                    //@cg-expect-error
                    (name, def) => getDtypeParam(attrs, name, def as DataType));
                break;
              case 'dtype[]':
                value = readMappedAttribute(param,
                    // CG305: Dtype list mapping may omit its default.
                    //@cg-expect-error
                    (name, def) => getDtypeArrayParam(attrs, name, def as DataType[]));
                break;
              case 'func':
                value = readMappedAttribute(param,
                    // CG305: Function attribute mapping may omit its default.
                    //@cg-expect-error
                    (name, def) => getFuncParam(attrs, name, def as string));
                break;
              case 'tensor':
              case 'tensors':
                break;
              default:
                throw new Error(
                    `Unsupported param type: ${param.type} for op: ${op}`);
            }
            // CG305: The attribute entry deliberately retains its value key even when the value is absent; the regression fixture verifies own-property presence.
            //@cg-expect-error
            setGraphEntry(map, param.name, {value, type});
            return map;
          }, {});
    }
    return newNode;
  }

  // map the TFunctionDef to TFJS graph object
  private mapFunction(
      functionDef: tensorflow.IFunctionDef, definition: tensorflow.IOpDef,
      methodName: string): Graph {
    const tfNodes = functionDef.nodeDef ?? null;
    const placeholders: Node[] = [];
    const weights: Node[] = [];
    let nodes: {[key: string]: Node} = {};
    if (tfNodes != null) {
      nodes = tfNodes.reduce<{[key: string]: Node}>((map, node) => {
        const mapped = this.mapNode(node);
        setGraphEntry(map, mapped.name, mapped);
        if (mapped.op === 'Const') {
          weights.push(mapped);
        }
        return map;
      }, {});
    }
    const inputs: Node[] = [];
    const outputs: Node[] = [];

    const inputArgs = definition.inputArg ?? null;
    const outputArgs = definition.outputArg ?? null;
    if (inputArgs == null || outputArgs == null) {
      throw new Error(`Graph function "${methodName}" is missing its argument lists.`);
    }
    const inputSignature: {[key: string]: tensorflow.ITensorInfo} = {};
    const outputSignature: {[key: string]: tensorflow.ITensorInfo} = {};
    inputArgs.forEach(arg => {
      const name = arg.name ?? null;
      if (name == null) {
        throw new Error(`Graph function "${methodName}" has an unnamed input.`);
      }
      const [nodeName, ] = getNodeNameAndIndex(name);
      const node: Node = {
        name: nodeName,
        op: 'Placeholder',
        inputs: [],
        inputNames: [],
        category: 'graph',
        inputParams: {},
        // CG305: Function argument protobuf metadata can omit its dtype.
        //@cg-expect-error
        attrParams: {dtype: {value: parseDtypeParam(arg.type), type: 'dtype'}},
        children: []
      };
      node.signatureKey = name;
      inputs.push(node);
      setGraphEntry(nodes, nodeName, node);
      // CG305: Function input signature retains absent dtype metadata.
      //@cg-expect-error
      setGraphEntry(inputSignature, name, {name, dtype: arg.type});
    });

    linkNodes(nodes);

    const returnNodeMap = functionDef.ret ?? {};

    outputArgs.forEach(output => {
      const name = output.name ?? null;
      if (name == null) {
        throw new Error(`Graph function "${methodName}" has an unnamed output.`);
      }
      const returnName = ownGraphEntry(returnNodeMap, name);
      if (returnName == null) {
        throw new Error(`Graph function "${methodName}" is missing return "${name}".`);
      }
      const [nodeName, index] = getNodeNameAndIndex(returnName);
      // CG305: Function output signature retains absent dtype metadata.
      //@cg-expect-error
      setGraphEntry(outputSignature, name, {name: returnName, dtype: output.type});
      const node = ownGraphEntry(nodes, nodeName);
      if (node != null) {
        node.defaultOutput = index;
        outputs.push(node);
      }
    });

    const signature: tensorflow.ISignatureDef = {
      methodName, inputs: inputSignature, outputs: outputSignature
    };
    return {nodes, inputs, outputs, weights, placeholders, signature};
  }
}

export function decodeBase64(text: string): string {
  // CG305: The runtime global differs between browser and Node; atob is optional because Buffer is the fallback.
  //@cg-expect-error
  const global: {atob?: (text: string) => string} = env().global;
  // CG305: The browser decoder may be absent and must be tested before falling back to Buffer.
  //@cg-expect-error
  if (typeof global.atob !== 'undefined') {
    return global.atob(text);
  }
  if (typeof Buffer !== 'undefined') {
    return new Buffer(text, 'base64').toString();
  } else {
    throw new Error(
        'Unable to decode base64 in this environment. ' +
        'Missing built-in atob() or Buffer()');
  }
}

export function parseStringParam(s: []|string, keepCase: boolean): string {
  const value =
      Array.isArray(s) ? String.fromCharCode(...s) : decodeBase64(s);
  return keepCase ? value : value.toLowerCase();
}

export function getStringParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string, def: string,
    keepCase = false): string {
  const param = ownGraphEntry(attrs, name);
  if (param != null) {
    // CG305: A protobuf string attribute can omit its bytes field.
    //@cg-expect-error
    return parseStringParam(param.s, keepCase);
  }
  return def;
}

export function getBoolParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: boolean): boolean {
  const param = ownGraphEntry(attrs, name);
  // CG305: The protobuf bool field can be absent even when its enclosing attribute exists; false and absent values are distinct.
  //@cg-expect-error
  return param ? param.b : def;
}

export function getNumberParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: number): number {
  const {i = null, f = null} = ownGraphEntry(attrs, name) || {};
  const value = i ?? f ?? def;
  return (typeof value === 'number') ? value : parseInt(value, 10);
}

/** Map TensorFlow dtypes to the supported TFJS storage types.
 * Half/double precision share float32 storage; narrower and wider integers
 * share int32 storage. An unsupported dtype is deferred until execution so an
 * unused graph branch does not prevent loading the model.
 */
export function parseDtypeParam(value: string|tensorflow.DataType): DataType {
  const resolved = typeof value === 'string' ?
      tensorflow.DataType[value as keyof typeof tensorflow.DataType] : value;
  if (typeof resolved !== 'number') {
    return null;
  }
  switch (resolved) {
    case tensorflow.DataType.DT_FLOAT:
    case tensorflow.DataType.DT_HALF:
      return 'float32';
    case tensorflow.DataType.DT_INT32:
    case tensorflow.DataType.DT_INT64:
    case tensorflow.DataType.DT_INT8:
    case tensorflow.DataType.DT_UINT8:
      return 'int32';
    case tensorflow.DataType.DT_BOOL:
      return 'bool';
    case tensorflow.DataType.DT_DOUBLE:
      return 'float32';
    case tensorflow.DataType.DT_STRING:
      return 'string';
    case tensorflow.DataType.DT_COMPLEX64:
    case tensorflow.DataType.DT_COMPLEX128:
      return 'complex64';
    default:
      // Unknown dtype error will happen at runtime (instead of parse time),
      // since these nodes might not be used by the actual subgraph execution.
      return null;
  }
}

export function getFuncParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: string): string {
  const {func = null} = ownGraphEntry(attrs, name) ?? {};
  if (func) {
    // CG305: A function reference protobuf can omit its name.
    //@cg-expect-error
    return func.name;
  }
  return def;
}

export function getDtypeParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: DataType): DataType {
  const {type = null} = ownGraphEntry(attrs, name) ?? {};
  return type ? parseDtypeParam(type) : def;
}

/** Missing list attributes use the caller's default; a present empty list stays empty. */
function getListParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string) {
  const param = ownGraphEntry(attrs, name);
  return param == null ? null : (param.list ?? null);
}

export function getDtypeArrayParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: DataType[]): DataType[] {
  const {type: values = null} = getListParam(attrs, name) ?? {};
  if (values) {
    return values.map(v => parseDtypeParam(v));
  }
  return def;
}

// CG305: An unknown-rank tensor shape has no dimensions and is represented by undefined.
//@cg-expect-error
export function parseTensorShapeParam(shape: tensorflow.ITensorShape): number[]|
    // CG305: Undefined is the unknown-rank shape sentinel, not an empty scalar shape.
    //@cg-expect-error
    undefined {
  const {unknownRank = false, dim = []} = shape;
  if (unknownRank) {
    // CG305: An explicitly unknown rank must produce undefined rather than an empty array.
    //@cg-expect-error
    return undefined;
  }
  return (dim ?? []).map(({size = null}) =>
      typeof size === 'number' ? size : parseInt(size, 10));
}

// CG305: Shape attributes can be absent or unknown-rank; the caller's optional default is preserved.
//@cg-expect-error
export function getTensorShapeParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    // CG305: A caller may omit the shape default, and an unknown-rank value must remain undefined.
    //@cg-expect-error
    def?: number[]): number[]|undefined {
  const {shape = null} = ownGraphEntry(attrs, name) ?? {};
  // CG305: The reader distinguishes an absent shape from an explicit unknown-rank shape.
  //@cg-expect-error
  return shape ? parseTensorShapeParam(shape) : def;
}

export function getNumericArrayParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: number[]): number[] {
  const param = ownGraphEntry(attrs, name);
  if (param == null) {
    return def;
  }
  const list = param.list ?? null;
  if (list == null) {
    throw new Error(`Numeric array attribute "${name}" is missing its list.`);
  }
  const floats = list.f ?? [];
  const values = floats.length ? floats : (list.i ?? []);
  return values.map(v => typeof v === 'number' ? v : parseInt(v, 10));
}

export function getStringArrayParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string, def: string[],
    keepCase = false): string[] {
  const {s: values = null} = getListParam(attrs, name) ?? {};
  if (values) {
    return values.map(v => parseStringParam(v, keepCase));
  }
  return def;
}

export function getTensorShapeArrayParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: number[][]): number[][] {
  const {shape: values = null} = getListParam(attrs, name) ?? {};
  if (values) {
    // CG305: Each list element may have unknown rank; preserving undefined entries retains positional shape information.
    //@cg-expect-error
    return values.map(v => parseTensorShapeParam(v));
  }
  return def;
}

export function getBoolArrayParam(
    attrs: {[key: string]: tensorflow.IAttrValue}, name: string,
    def: boolean[]): boolean[] {
  const {b: values = null} = getListParam(attrs, name) ?? {};
  if (values) {
    return values;
  }
  return def;
}
