/**
 * @license
 * Copyright 2017 Google LLC. All Rights Reserved.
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

import {requiredKernelEntry} from './ops/shape_dimension';
import {Tensor} from './tensor';
import {NamedTensorMap} from './tensor_types';
import * as util from './util';

export interface TapeNode {
  id: number;
  kernelName: string;
  outputs: Tensor[];
  inputs: NamedTensorMap;
  // Optional params, defined only for ops with gradient impl.
  // CG305: Tape nodes without a gradient implementation omit the callback.
  //@cg-expect-error
  gradient?: (dys: Tensor[]) => NamedGradientMap;
  // CG305: Tape nodes that save no tensors may omit the saved list.
  //@cg-expect-error
  saved?: Tensor[];
}

export type NamedGradientMap = {
  [inputName: string]: () => Tensor;
};

/**
 * Computes a list of TapeNodes that connect x to y, filtering everything else
 * out and preserving the order of the original tape elements.
 *
 * @param tape The tape elements to filter.
 * @param xs The input Tensors.
 * @param y The output Tensor.
 */
export function getFilteredNodesXToY(
    tape: TapeNode[], xs: Tensor[], y: Tensor): TapeNode[] {
  // Forward pass to compute all the nodes and Tensors that are transitively a
  // function of x.
  const tensorsFromX = new Set<number>();
  const nodesFromX = new Set<number>();
  for (let i = 0; i < xs.length; i++) {
    tensorsFromX.add(requiredKernelEntry(xs, i).id);
  }

  for (let i = 0; i < tape.length; i++) {
    const node = requiredKernelEntry(tape, i);
    const nodeInputs = node.inputs;
    for (const inputName in nodeInputs) {
      const input = util.requiredNamedEntry(nodeInputs, inputName);

      if (tensorsFromX.has(input.id)) {
        node.outputs.forEach(output => tensorsFromX.add(output.id));
        nodesFromX.add(node.id);
        break;
      }
    }
  }

  // Backward pass to find all of the nodes and Tensors that lead to y.
  const tensorsLeadToY = new Set<number>();
  tensorsLeadToY.add(y.id);
  const nodesToY = new Set<number>();

  for (let i = tape.length - 1; i >= 0; i--) {
    const node = requiredKernelEntry(tape, i);
    const nodeInputs = node.inputs;

    // If any of the outputs lead to y, mark all of the inputs as leading to y.
    for (let j = 0; j < node.outputs.length; j++) {
      if (tensorsLeadToY.has(requiredKernelEntry(node.outputs, j).id)) {
        for (const inputName in nodeInputs) {
          tensorsLeadToY.add(util.requiredNamedEntry(nodeInputs, inputName).id);
          nodesToY.add(node.id);
        }
        break;
      }
    }
  }

  // Return the paths that come from x and lead to y.
  const filteredTape: TapeNode[] = [];
  for (let i = 0; i < tape.length; i++) {
    const node = requiredKernelEntry(tape, i);

    if (!(nodesFromX.has(node.id) && nodesToY.has(node.id))) continue;
    {
      // Prune the inputs from the node that aren't a function of x.
      const prunedInputs: {[inputName: string]: Tensor} = {};
      for (const inputName in node.inputs) {
        const nodeInput = util.requiredNamedEntry(node.inputs, inputName);
        if (tensorsFromX.has(nodeInput.id)) {
          prunedInputs[inputName] = nodeInput;
        }
      }

      // Copy the node and overwrite inputsAndArgs to the pruned version.
      const prunedNode = Object.assign({}, node);
      prunedNode.inputs = prunedInputs;
      prunedNode.outputs = node.outputs;

      filteredTape.push(prunedNode);
    }
  }

  return filteredTape;
}

/**
 * Backpropagate gradients through the filtered TapeNodes.
 *
 * @param tensorAccumulatedGradientMap A map of Tensor to its gradient. This map
 * is mutated by this method.
 * @param filteredTape The filtered TapeNodes to backprop through.
 */
export function backpropagateGradients(
    tensorAccumulatedGradientMap: {[tensorId: number]: Tensor},
    filteredTape: TapeNode[], tidy: (f: Function) => Tensor,
    add: (a: Tensor, b: Tensor) => Tensor) {
  // Walk the tape backward and keep a map of Tensor to its gradient.
  for (let i = filteredTape.length - 1; i >= 0; i--) {
    const node = requiredKernelEntry(filteredTape, i);

    const dys: Tensor[] = [];
    node.outputs.forEach(o => {
      const gradTensor = tensorAccumulatedGradientMap[o.id] ?? null;
      if (gradTensor != null) {
        dys.push(gradTensor);
      } else {
        // This particular output is not in the back-propagation subgraph, so it
        // does not affect the final output, thus we put null for its dy.
        dys.push(null);
      }
    });

    if ((node.gradient ?? null) == null) {
      throw new Error(
          `Cannot compute gradient: gradient function not found ` +
          `for ${node.kernelName}.`);
    }

    // Backprop dy through this node and accumulate gradients over the inputs.
    const gradientFn = util.requiredProperty(node, 'gradient', () =>
      new TypeError('Gradient callback is missing.'));
    const inputGradients = Reflect.apply(gradientFn, node, [dys]);

    for (const inputName in node.inputs) {
      if (!(inputName in inputGradients)) {
        throw new Error(
            `Cannot backprop through input ${inputName}. ` +
            `Available gradients found: ${Object.keys(inputGradients)}.`);
      }

      // Call the gradient function.
      const gradient = util.requiredNamedEntry(inputGradients, inputName);
      // Invoke the validated callback with its original receiver, without reading
      // a user-defined property named 'call' on the callback itself.
      const dx = tidy(() => Reflect.apply(gradient, inputGradients, []));
      const x = validateInputGradient(node, inputName, dx);

      const curGradient = tensorAccumulatedGradientMap[x.id] ?? null;
      if (curGradient == null) {
        tensorAccumulatedGradientMap[x.id] = dx;
      } else {
        tensorAccumulatedGradientMap[x.id] = add(curGradient, dx);
        curGradient.dispose();
      }
    }
  }
}

/** Validate the gradient before updating the accumulated gradient map. */
function validateInputGradient(node: TapeNode, inputName: string, dx: Tensor): Tensor {
  if (dx.dtype !== 'float32') {
    throw new Error(
        `Error in gradient for op ${
            node.kernelName}. The gradient of input ` +
        `${inputName} must have 'float32' dtype, but has '${dx.dtype}'`);
  }
  const x = util.requiredNamedEntry(node.inputs, inputName);
  if (!util.arraysEqual(dx.shape, x.shape)) {
    throw new Error(
        `Error in gradient for op ${
            node.kernelName}. The gradient of input ` +
        `'${inputName}' has shape '${dx.shape}', which does not match ` +
        `the shape of the input '${x.shape}'`);
  }
  return x;
}
