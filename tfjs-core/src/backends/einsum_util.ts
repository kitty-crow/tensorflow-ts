/**
 * @license
 * Copyright 2021 Google LLC. All Rights Reserved.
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

/**
 * Utility functions for computing einsum (tensor contraction and summation
 * based on Einstein summation.)
 */

import {requiredDimension, requiredKernelEntry} from '../ops/shape_dimension';
import {TensorInfo} from '../tensor_info';
import {arraysEqual, assert, requiredProperty} from '../util_base';

const ARROW = '->';
const ARROW_REGEX = /->/g;
const COMMA = ',';
const ELLIPSIS = '...';

/**
 * Parse an equation for einsum.
 *
 * @param equation The einsum equation (e.g., "ij,jk->ik").
 * @param numTensors Number of tensors provided along with `equation`. Used to
 *   check matching number of input tensors.
 * @returns An object consisting of the following fields:
 *   - allDims: all dimension names as strings.
 *   - summedDims: a list of all dimensions being summed over, as indices to
 *     the elements of `allDims`.
 *   - idDims: indices of the dimensions in each input tensor, as indices to
 *     the elements of `allDims.
 */
export function decodeEinsumEquation(equation: string, numTensors: number): {
  allDims: string[],
  summedDims: number[],
  idDims: number[][],
} {
  equation = equation.replace(/\s/g, '');  // Remove witespace in equation.
  const numArrows =
      (equation.length - equation.replace(ARROW_REGEX, '').length) /
      ARROW.length;
  if (numArrows < 1) {
    throw new Error('Equations without an arrow are not supported.');
  }
  if (numArrows > 1) {
    throw new Error(`Equation must contain exactly one arrow ("${ARROW}").`);
  }
  const terms = equation.split(ARROW);
  const inputString = requiredProperty(terms, 0,
      () => new Error('Invalid einsum equation.'));
  const outputString = requiredProperty(terms, 1,
      () => new Error('Invalid einsum equation.'));
  assert(
      inputString.indexOf(ELLIPSIS) === -1,
      () => `The ellipsis notation ("${ELLIPSIS}") is not supported yet.`);
  const inputTerms = inputString.split(COMMA);
  const numInputs = inputTerms.length;
  if (numTensors !== numInputs) {
    throw new Error(
        `Expected ${numInputs} input tensors, received ${numTensors}`);
  }
  if (numInputs > 2) {
    throw new Error(
        'Support for more than 2 input tensors is not implemented yet.');
  }

  const allDims: string[] = [];
  for (let i = 0; i < outputString.length; ++i) {
    const dimName = outputString.charAt(i);
    if (!inputTerms.some(inputTerm => inputTerm.indexOf(dimName) !== -1)) {
      throw new Error(
          `Output subscripts contain the label ${dimName} ` +
          `not present in the input subscripts.`);
    }
    if (allDims.indexOf(dimName) === -1) {
      allDims.push(dimName);
    }
  }
  for (let i = 0; i < inputString.length; ++i) {
    const dimName = inputString.charAt(i);
    if (allDims.indexOf(dimName) === -1 && dimName !== COMMA) {
      allDims.push(dimName);
    }
  }

  const idDims: number[][] = [];
  for (const term of inputTerms) {
    if (new Set(term.split('')).size !== term.length) {
      throw new Error(
          `Found duplicate axes in input component ${term}. ` +
          `Support for duplicate axes in input is not implemented yet.`);
    }
    const dims: number[] = [];
    for (let j = 0; j < term.length; ++j) {
      dims.push(allDims.indexOf(term.charAt(j)));
    }
    idDims.push(dims);
  }

  const numDims = allDims.length;          // Number of unique dimensions.
  const numOutDims = outputString.length;  // Number of output dimensions.
  const summedDims: number[] = [];         // Dimensions being summed over.
  for (let i = numOutDims; i < numDims; ++i) {
    summedDims.push(i);
  }
  return {allDims, summedDims, idDims};
}

/**
 * Get the permutation for a given input tensor.
 *
 * @param nDims Total number of dimension of all tensors involved in the einsum
 *   operation.
 * @param idDims Dimension indices involve in the tensor in question.
 * @returns An object consisting of the following fields:
 *   - permutationIndices: Indices to permute the axes of the tensor with.
 *   - expandDims: Indices to the dimension that need to be expanded from the
 *     tensor after permutation.
 */
export function getEinsumPermutation(nDims: number, idDims: number[]):
    {permutationIndices: number[], expandDims: number[]} {
  let permutationIndices: number[] = new Array<number>(nDims);
  permutationIndices.fill(-1);
  for (let i = 0; i < idDims.length; ++i) {
    permutationIndices[requiredDimension(idDims, i)] = i;
  }
  const expandDims: number[] = [];
  for (let i = 0; i < nDims; ++i) {
    if (requiredDimension(permutationIndices, i) === -1) {
      expandDims.push(i);
    }
  }
  permutationIndices = permutationIndices.filter(d => d !== -1);
  return {permutationIndices, expandDims};
}

/**
 * Checks that the dimension sizes from different input tensors match the
 * equation.
 */
export function checkEinsumDimSizes(
    nDims: number, idDims: number[][], tensors: TensorInfo[]) {
  const dimSizes: Array<number|null> = new Array<number|null>(nDims).fill(null);
  for (let i = 0; i < tensors.length; ++i) {
    const missing = () => new Error(`Missing einsum tensor or dimensions at index ${i}.`);
    const tensor = requiredProperty(tensors, i, missing);
    const dims = requiredProperty(idDims, i, missing);
    const shape = tensor.shape;
    for (let j = 0; j < dims.length; ++j) {
      const axis = requiredDimension(dims, j);
      const size = requiredDimension(shape, j);
      const knownSize = dimSizes[axis] ?? null;
      if (knownSize === null) {
        dimSizes[axis] = size;
      } else {
        assert(
            knownSize === size,
            () => `Expected dimension ${knownSize} at axis ${j} ` +
                `of input shaped ${JSON.stringify(shape)}, ` +
                `but got dimension ${size}`);
      }
    }
  }
}

/**
 * Gets path of computation for einsum.
 *
 * @param summedDims indices to the dimensions being summed over.
 * @param idDims A look up table for the dimensions present in each input
 *     tensor.Each constituent array contains indices for the dimensions in the
 *     corresponding input tensor.
 *
 * @return A map with two fields:
 *   - path: The path of computation, with each element indicating the dimension
 *     being summed over after the element-wise multiplication in that step.
 *   - steps: With the same length as `path`. Each element contains the indices
 *     to the input tensors being used for element-wise multiplication in the
 *     corresponding step.
 */
export function getEinsumComputePath(summedDims: number[], idDims: number[][]):
    {path: number[], steps: number[][]} {
  const path: number[] = summedDims;
  const steps: number[][] = [];
  let nSteps = 0;
  if (summedDims.length === 0) {
    // Einsum that involes no summing: e.g., transpose and outer product.
    path.push(-1);
  }
  nSteps = summedDims.length + 1;
  for (let i = 0; i < nSteps; ++i) {
    steps.push([]);
  }
  const computedTermIndices: number[] = [];
  for (let i = 0; i < path.length; ++i) {
    const summedDim = requiredDimension(path, i);
    const step = requiredProperty(steps, i,
        () => new Error(`Missing einsum step at index ${i}.`));
    const termIndices = findTermsWithDim(idDims, summedDim);
    for (const termIndex of termIndices) {
      if (computedTermIndices.indexOf(termIndex) === -1) {
        step.push(termIndex);
        computedTermIndices.push(termIndex);
      }
    }
  }
  return {path, steps};
}

/** Determines if an axes permutation is the identity permutation. */
export function isIdentityPermutation(perm: number[]): boolean {
  return perm.every((dim: number, index: number) => dim === index);
}

function findTermsWithDim(idDims: number[][], dim: number): number[] {
  const termIndices: number[] = [];
  for (let i = 0; i < idDims.length; ++i) {
    const dims = requiredProperty(idDims, i,
        () => new Error(`Missing einsum term at index ${i}.`));
    if (dims.length === 0 || dims.indexOf(dim) !== -1 || dim === -1) {
      termIndices.push(i);
    }
  }
  return termIndices;
}

/** Backend-specific tensor operations used by the shared einsum traversal. */
export interface EinsumTensorOperations {
  transpose(input: TensorInfo, perm: number[]): TensorInfo;
  reshape(input: TensorInfo, shape: number[]): TensorInfo;
  multiply(a: TensorInfo, b: TensorInfo): TensorInfo;
  sum(input: TensorInfo, axis: number): TensorInfo;
  dispose(input: TensorInfo): void;
}

/** Execute the common contraction order, retaining backend-specific storage. */
export function einsumTensorInfos(
    equation: string, tensors: TensorInfo[], operations: EinsumTensorOperations): TensorInfo {
  const {allDims, summedDims, idDims} =
      decodeEinsumEquation(equation, tensors.length);
  checkEinsumDimSizes(allDims.length, idDims, tensors);
  const {path, steps} = getEinsumComputePath(summedDims, idDims);

  const nSteps = steps.length;
  let out: TensorInfo|null = null;
  let numDimsRemaining = allDims.length;
  const tensorsToDispose: TensorInfo[] = [];
  for (let i = 0; i < nSteps; ++i) {
    for (const idTerm of requiredKernelEntry(steps, i)) {
      const {permutationIndices: perm, expandDims: dimsToExpand} =
          getEinsumPermutation(numDimsRemaining, requiredKernelEntry(idDims, idTerm));
      let x: TensorInfo;
      if (isIdentityPermutation(perm)) {
        x = requiredKernelEntry(tensors, idTerm);
      } else {
        x = operations.transpose(requiredKernelEntry(tensors, idTerm), perm);
        tensorsToDispose.push(x);
      }
      const targetShape: number[] = x.shape.slice();
      for (const dim of dimsToExpand) {
        targetShape.splice(dim, 0, 1);
      }

      if (!arraysEqual(x.shape, targetShape)) {
        x = operations.reshape(x, targetShape);
        tensorsToDispose.push(x);
      }
      if (out === null) {
        out = x;
      } else {
        out = operations.multiply(x, out);
        tensorsToDispose.push(out);
      }
    }
    if (!(i < nSteps - 1)) continue;
    {
      const axis = requiredDimension(path, i);
      if (axis >= 0) {
        out = operations.sum(out, axis - (allDims.length - numDimsRemaining));
        tensorsToDispose.push(out);
      }
      numDimsRemaining--;
    }
  }

  // Clean up intermediate tensors.
  for (const tensorInfo of tensorsToDispose) {
    if (tensorInfo === out) {
      continue;
    }
    operations.dispose(tensorInfo);
  }

  return out;
}
