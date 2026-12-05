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

export function getParamValue(
    paramName: string, node: Node, tensorMap: NamedTensorsMap,
    context: ExecutionContext, resourceManager?: ResourceManager): ValueType {
  const inputParam = ownGraphEntry(node.inputParams, paramName);
  if (inputParam == null || inputParam.inputIndexStart === undefined) {
    const attrParam = ownGraphValue(node.attrParams, paramName);
    return attrParam && attrParam.value;
  }
  const start = inputParam.inputIndexStart;
  const mappedEnd = inputParam.inputIndexEnd;
  let end = mappedEnd;
  // An omitted end selects one element, including the last element at -1.
  if (mappedEnd === undefined && start !== -1) {
    end = start + 1;
  }
  if (mappedEnd === 0) {
    end = undefined;
  }
  const shiftedStart = start < 0 ? node.inputNames.length + start : start;
  if (inputParam.type === 'tensor') {
    return getTensor(
        requiredInputName(node, shiftedStart), tensorMap, context, resourceManager);
  }
  if (inputParam.type === 'tensors') {
    // TODO(mattSoulanille): This filters out NoOp nodes during execution, but
    // these should really never be in the execution graph in the first place.
    // They're necessary for ordering the graph, but should not be visible
    // during execution. Perhaps have different sets of children, one for
    // control dependencies and another for real dependencies.
    const inputs = node.inputs.slice(start, end);
    const inputNames = node.inputNames.slice(start, end)
      .filter((_name, index) => {
        const input = inputs[index] ?? null;
        return input == null || input.op !== 'NoOp';
      });

    return inputNames.map(
        name => getTensor(name, tensorMap, context, resourceManager));
  }
  const tensor = getTensor(
      requiredInputName(node, shiftedStart), tensorMap, context, resourceManager);
  const data = tensor.dataSync();
  return inputParam.type === 'number' ?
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
    resourceManager?: ResourceManager): Tensor {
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
      return tensors[index];
    }
  }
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
    inputName: string, context?: ExecutionContext): [string, number, string] {
  const [nodeName, index, outputName] = parseNodeName(inputName, context);

  return [
    getNodeNameWithContextId(nodeName, context && context.currentContextId),
    index, outputName
  ];
}

function getNodeNameWithContextId(name: string, contextId: string = ''): string {
  return !!contextId ? `${name}-${contextId}` : name;
}

/** The graph's node identity excludes the output index and optional label. */
export function graphNodeName(name: string): string {
  return parseNodeName(name)[0];
}

export function parseNodeName(
    name: string, context?: ExecutionContext): [string, number, string?] {
  if (name === '') {
    return ['', 0, undefined];
  }

  const cache = context == null ? null : (context.parseNodeNameCache ?? null);
  const cachedResult = cache == null ? null : (cache.get(name) ?? null);
  if (cachedResult != null) {
    return cachedResult;
  }

  const result = parseUncachedNodeName(name);
  if (cache != null) {
    cache.set(name, result);
  }
  return result;
}

function parseUncachedNodeName(name: string): [string, number, string?] {
  const parts = name.split(':');
  if (parts.length === 1) {
    return [name, 0, undefined];
  }
  const nodeName = parts.shift() ?? null;
  const lastPart = parts.pop() ?? null;
  if (nodeName == null || lastPart == null) {
    throw new Error(`Invalid node name: ${name}`);
  }
  const outputName = parts.length === 1 ? parts.shift() : undefined;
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
    const before = explicitPaddings[i * 2];
    const after = explicitPaddings[i * 2 + 1];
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
