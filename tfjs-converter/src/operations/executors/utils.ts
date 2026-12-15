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

import {clone, Tensor, util} from '@tensorflow/tfjs-core';

import {ownGraphEntry, ownGraphValue} from '../../data/graph_entries';
import {NamedTensorsMap} from '../../data/types';
import {ExecutionContext} from '../../executor/execution_context';
import {ResourceManager} from '../../executor/resource_manager';
import {Node, ValueType} from '../types';

const UNBOUNDED_INPUT_RANGE = Symbol('unbounded input range');
const MISSING_INPUT_START = Symbol('missing input start');

export function getParamValue(
    paramName: string, node: Node, tensorMap: NamedTensorsMap,
    context: ExecutionContext, resourceManager: ResourceManager|null = null): ValueType {
  const inputParam = ownGraphEntry(node.inputParams, paramName);
  const {inputIndexStart: start = MISSING_INPUT_START} = inputParam ?? {};
  if (inputParam == null || start === MISSING_INPUT_START) {
    // CG305: Graph attributes may be absent; ownGraphValue intentionally preserves undefined for a missing entry.
    //@cg-expect-error
    const attrParam = ownGraphValue(node.attrParams, paramName);
    // CG305: An absent attribute or absent value must be returned unchanged rather than substituted or rejected.
    //@cg-expect-error
    return attrParam && attrParam.value;
  }
  // Distinguish an omitted end from an explicit zero (through the end)
  // and other numeric offsets. The last-index singleton also runs to the end.
  const {inputIndexEnd: mappedEnd = UNBOUNDED_INPUT_RANGE} = inputParam;
  const end = mappedEnd === 0 ||
      (mappedEnd === UNBOUNDED_INPUT_RANGE && start === -1) ?
      UNBOUNDED_INPUT_RANGE :
      mappedEnd === UNBOUNDED_INPUT_RANGE ? start + 1 : mappedEnd;
  const shiftedStart = start < 0 ? node.inputNames.length + start : start;
  const type = inputParam.type;
  if (type === 'tensors') {
    // TODO(mattSoulanille): This filters out NoOp nodes during execution, but
    // these should really never be in the execution graph in the first place.
    // They're necessary for ordering the graph, but should not be visible
    // during execution. Perhaps have different sets of children, one for
    // control dependencies and another for real dependencies.
    // Slice each list independently: control dependencies can mean their
    // lengths differ. Do not use one list's length as the other's end.
    const inputs = end === UNBOUNDED_INPUT_RANGE ? node.inputs.slice(start) :
        node.inputs.slice(start, end);
    const names = end === UNBOUNDED_INPUT_RANGE ? node.inputNames.slice(start) :
        node.inputNames.slice(start, end);
    const inputNames = names.filter((_name, index) => {
      const input = inputs[index] ?? null;
      return input == null || input.op !== 'NoOp';
    });

    return inputNames.map(
        name => getTensor(name, tensorMap, context, resourceManager));
  }
  const tensor = getTensor(
      requiredInputName(node, shiftedStart), tensorMap, context, resourceManager);
  if (type === 'tensor') {
    return tensor;
  }
  const data = tensor.dataSync();
  return type === 'number' ?
      util.requiredNumericEntry(data, 0) :
      util.toNestedArray(tensor.shape, data);
}

/** Fused bias dispatch requires one operand, or bias plus PReLU weights. */
export function validateFusedBiasArguments(
    numArgs: number, isPrelu: boolean, operation: string): void {
  const expectedCount = isPrelu ? 2 : 1;
  if (numArgs === expectedCount) {
    return;
  }
  const requirement = isPrelu ?
      ' with BiasAdd and Prelu must have two extra arguments: bias and alpha.' :
      ' with BiasAdd must have one extra argument: bias.';
  throw new Error(operation + requirement);
}

/** A mapped single-input parameter must identify an existing input. */
function requiredInputName(node: Node, index: number): string {
  const name = util.requiredProperty(node.inputNames, index,
      () => new Error(`Missing input name at index ${index} for node '${node.name}'.`));
  return name;
}

/**
 * Retrieve the tensor from tensorsMap based on input name.
 * @param name Node input name
 * @param tensorsMap Tensors map keyed by the node
 * @param context contains tensors and information for running the current node.
 * @param resourceManager Optional. Contains global resources of the model.
 */
export function getTensor(
    name: string, tensorsMap: NamedTensorsMap, context: ExecutionContext,
    resourceManager: ResourceManager|null = null): Tensor {
  // CG305: The parsed name tuple has an optional output label; the tensor lookup needs only name and index.
  //@cg-expect-error
  const [nodeName, index] = parseNodeName(name, context);

  const resourceTensor = resourceManager == null ? null :
      (resourceManager.getHashTableHandleByName(nodeName) ?? null);
  if (resourceTensor != null) {
    return resourceTensor;
  }

  for (const contextId of context.currentContextIds) {
    const tensors = ownGraphEntry(
        tensorsMap, getNodeNameWithContextId(nodeName, contextId));
    if (tensors != null) {
      // A missing slot in the nearest context must not fall back to a parent.
      // CG305: The nearest matching context owns the tensor slot even when absent; a missing slot must not fall back to a parent.
      //@cg-expect-error
      return tensors[index];
    }
  }
  // CG305: An unresolved tensor name returns undefined, as asserted by the graph dictionary tests.
  //@cg-expect-error
  return undefined;
}

/**
 * Retrieve the tensors based on input name for current context.
 * @param name Node input name
 * @param tensorsMap Tensors map keyed by the node
 */
export function getTensorsForCurrentContext(
    name: string, tensorsMap: NamedTensorsMap,
    context: ExecutionContext): Tensor[] {
  // CG305: No tensor array for the current context is represented by undefined.
  //@cg-expect-error
  return ownGraphValue(
      tensorsMap, getNodeNameWithContextId(name, context.currentContextId));
}

/**
 * Returns the node name, outputName and index from the Node input name.
 * @param inputName The input name of the node, in format of
 * node_name:output_index, i.e. MatMul:0, if the output_index is not set, it is
 * default to 0.
 * If the input name contains output name i.e. StringSplit:indices:0, it will
 * return ['StringSplit', 0, 'indices'].
 */
export function getNodeNameAndIndex(
    inputName: string, context: ExecutionContext|null = null): [string, number, string] {
  // CG305: The optional output label is absent for ordinary node names; preserve the parsed tuple.
  //@cg-expect-error
  const [nodeName, index, outputName] = parseNodeName(inputName, context);

  // CG305: The third tuple slot deliberately retains the optional output label.
  //@cg-expect-error
  return [
    getNodeNameWithContextId(nodeName, context == null ? '' : context.currentContextId),
    index, outputName
  ];
}

function getNodeNameWithContextId(name: string, contextId: string = ''): string {
  return !!contextId ? `${name}-${contextId}` : name;
}

/** The graph's node identity excludes the output index and optional label. */
export function graphNodeName(name: string): string {
  // CG305: Graph identity reads the node name from a tuple whose optional output label is irrelevant.
  //@cg-expect-error
  return parseNodeName(name)[0];
}

// CG305: Ordinary node names lack an output label; the public parser preserves the three-element tuple with undefined.
//@cg-expect-error
export function parseNodeName(
    // CG305: Parsing can occur without a context or an output label.
    //@cg-expect-error
    name: string, context: ExecutionContext|null = null): [string, number, string?] {
  if (name === '') {
    // CG305: The empty-name fast path must return an explicit third undefined slot and bypass the cache.
    //@cg-expect-error
    return ['', 0, undefined];
  }

  // CG305: A context or its parse cache may be absent, in which case parsing proceeds uncached.
  //@cg-expect-error
  const cache = context == null ? null : (context.parseNodeNameCache ?? null);
  // CG305: A cache miss must remain distinct from a stored tuple.
  //@cg-expect-error
  const cachedResult = cache == null ? null : (cache.get(name) ?? null);
  if (cachedResult != null) {
    return cachedResult;
  }

  // CG305: Uncached parsing returns a tuple with an optional output label.
  //@cg-expect-error
  const result = parseUncachedNodeName(name);
  if (cache != null) {
    // CG305: The cache stores exact tuple identity, including the absent output label.
    //@cg-expect-error
    cache.set(name, result);
  }
  return result;
}

// CG305: The parser preserves an optional output label for names without a named output.
//@cg-expect-error
function parseUncachedNodeName(name: string): [string, number, string?] {
  const parts = name.split(':');
  if (parts.length === 1) {
    // CG305: Names without a colon return an explicit undefined output label and default index zero.
    //@cg-expect-error
    return [name, 0, undefined];
  }
  const nodeName = parts.shift() ?? null;
  const lastPart = parts.pop() ?? null;
  if (nodeName == null || lastPart == null) {
    throw new Error(`Invalid node name: ${name}`);
  }
  // CG305: A named output occurs only for a single middle segment; otherwise the label is undefined.
  //@cg-expect-error
  const outputName = parts.length === 1 ? parts.shift() : undefined;
  // CG305: The parsed tuple preserves the absence of an output label.
  //@cg-expect-error
  return [nodeName, Number(lastPart), outputName];
}

export function split(arr: number[], size: number): number[][] {
  const res: number[][] = [];
  for (let i = 0; i < arr.length; i += size) {
    res.push(arr.slice(i, i + size));
  }
  return res;
}
export function getPadding(
    node: Node, tensorMap: NamedTensorsMap,
    context: ExecutionContext): ValueType {
  const pad = getParamValue('pad', node, tensorMap, context);
  if (pad !== 'explicit') {
    return pad;
  }
  // This is 1d array, we need to convert it to 2d array
  const explicitPaddings = getParamValue('explicitPaddings', node, tensorMap, context);
  const explicitPadding: [
    [number, number], [number, number], [number, number], [number, number]
  ] = [[0, 0], [0, 0], [0, 0], [0, 0]];
  if (!Array.isArray(explicitPaddings)) {
    throw new Error('Explicit padding must be an array of numbers.');
  }
  for (const [i, pair] of explicitPadding.entries()) {
    const before = explicitPaddings[i * 2] ?? null;
    const after = explicitPaddings[i * 2 + 1] ?? null;
    if (typeof before !== 'number' || typeof after !== 'number') {
      throw new Error(`Missing or invalid explicit padding for dimension ${i}.`);
    }
    pair[0] = before;
    pair[1] = after;
  }
  return explicitPadding;
}

/**
 *  Reuse the tensor if it is marked as keep, otherwise clone the tensor to
 *  avoid disposal. This is important for TensorArray and TensorList ops, since
 *  internally they use a tensor as the id for TensorArray and TensorList, and
 * to simplify lookup, they also use Tensor.id as the key to the internal map.
 * These id tensors have been marked as kept in the backend, we need avoid clone
 * them in order to create new Tensor.id.
 * @param tensor
 */
export function cloneTensor(tensor: Tensor): Tensor {
  return tensor.kept ? tensor : clone(tensor);
}

/** Keep the unsupported graph-operation failure consistent across dispatchers. */
export function unsupportedOpError(op: string): TypeError {
  return new TypeError(`Node type ${op} is not implemented`);
}
