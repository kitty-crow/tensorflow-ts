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

import {backend_util, KernelConfig, KernelAttributes, NumericDataType, TensorInfo, TopK, TopKAttrs, TopKInputs, TypedArray, util} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from '../backend_webgpu';
import {topKImplCPU} from '../kernel_utils/shared';
import {MergeProgram, SwapProgram} from '../top_k_webgpu';
import {fill} from './Fill';
import {gatherV2} from './GatherV2';
import {reshape} from './Reshape';
import {slice} from './Slice';

function disposeIntermediate(
    backend: WebGPUBackend, tensorInfo: TensorInfo) {
  if (tensorInfo !== null) {
    backend.disposeData(tensorInfo.dataId);
  }
}

// Based on Algorithm 2 of Bitonic Top K, ref:
// https://anilshanbhag.in/static/papers/gputopk_sigmod18.pdf
export function topK(
    args: {inputs: TopKInputs, backend: WebGPUBackend, attrs: KernelAttributes<TopKAttrs>}):
    TensorInfo[] {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  const {k, sorted}= attrs;

  const xShape = x.shape;
  const lastDim = util.requiredNumericEntry(xShape, xShape.length - 1);

  if (backend.shouldExecuteOnCPU([x])) {
    const xVals = backend.readSync(x.dataId) as TypedArray;
    const [allTopKVals, allTopKIndices] =
        topKImplCPU(xVals, xShape, x.dtype as NumericDataType, k, sorted);

    return [
      backend.makeTensorInfo(
          allTopKVals.shape, allTopKVals.dtype, allTopKVals.values),
      backend.makeTensorInfo(
          allTopKIndices.shape, allTopKIndices.dtype, allTopKIndices.values)
    ];
  }

  if (k === 0) {
    xShape[xShape.length - 1] = 0;
    return [
      backend.makeTensorInfo(xShape, x.dtype, []),
      backend.makeTensorInfo(xShape, 'int32', [])
    ];
  }

  if (lastDim === 1 /* firstPass */) {
    return [
      x, fill({attrs: {shape: xShape, dtype: 'int32', value: 0}, backend})
    ];
  }

  return bitonicTopK(backend, x, k, lastDim);
}

/** Compute the GPU indices, then gather values from the original input. */
function bitonicTopK(backend: WebGPUBackend, x: TensorInfo, k: number,
    lastDim: number): TensorInfo[] {
  const xShape = x.shape;
  // Reshape into a 2d tensor [batch, lastDim] and compute topk along lastDim.
  const xSize = util.sizeFromShape(xShape);
  const batch = xSize / lastDim;
  const x2D = reshape({inputs: {x}, attrs: {shape: [batch, lastDim]}, backend});

  const kPow2 = util.roundUpToPow2(k);
  const lastDimPow2 = util.roundUpToPow2(lastDim);

  const indices = bitonicIndices(backend, x2D, {batch, lastDim, lastDimPow2, kPow2});

  return backend_util.finishTopK(x2D, indices, {batch, k, xShape}, {
    sliceIndices: (x, size) => slice(
        {inputs: {x}, backend, attrs: {begin: 0, size}}),
    gatherValues: (x, indices) => gatherV2(
        {inputs: {x, indices}, backend, attrs: {axis: 1, batchDims: 1}}),
    reshape: (x, shape) => reshape({inputs: {x}, attrs: {shape}, backend}),
    dispose: tensor => disposeIntermediate(backend, tensor)
  });
}

/** Dispatch a single bitonic pass and release only its previous index buffer. */
function runBitonicPass(
    backend: WebGPUBackend, source: TensorInfo, previous: TensorInfo,
    program: SwapProgram|MergeProgram, lastDim: number,
    uniforms: Array<{type: string, data: number[]}>): TensorInfo {
  // On the first pass the index input is unused, but the shader still needs
  // a bound tensor. Use the source for that binding without disposing it.
  const inputs = previous === null ? [source, source] : [source, previous];
  const firstPass = previous === null ? 1 : 0;
  const result = backend.runWebGPUProgram(program, inputs, 'int32', [
    {type: 'int32', data: [lastDim]}, {type: 'int32', data: [firstPass]},
    ...uniforms
  ]);
  disposeIntermediate(backend, previous);
  return result;
}

function bitonicIndices(
    backend: WebGPUBackend, source: TensorInfo,
    geometry: {batch: number, lastDim: number, lastDimPow2: number, kPow2: number}):
    TensorInfo {
  const {batch, lastDim, lastDimPow2, kPow2} = geometry;
  let indices: TensorInfo = null;
  const swap = (dir: number, inc: number, shape: number[]) => {
    indices = runBitonicPass(backend, source, indices, new SwapProgram(shape),
        lastDim, [
          {type: 'float32', data: [Number.NEGATIVE_INFINITY]},
          {type: 'int32', data: [dir]}, {type: 'int32', data: [inc]}
        ]);
  };
  // Sort local blocks before merging them, rebuilding each merged block.
  for (let len = 1; len < kPow2; len *= 2) {
    for (let inc = len; inc >= 1; inc /= 2) {
      swap(len * 2, inc, [batch, lastDimPow2]);
    }
  }
  for (let size = lastDimPow2; size > kPow2; size /= 2) {
    indices = runBitonicPass(backend, source, indices,
        new MergeProgram([batch, size / 2]), lastDim,
        [{type: 'int32', data: [kPow2]}]);
    for (let inc = kPow2 / 2; inc >= 1; inc /= 2) {
      swap(kPow2, inc, indices.shape);
    }
  }
  return indices;
}

export const topKConfig: KernelConfig = {
  kernelName: TopK,
  backendName: 'webgpu',
  kernelFunc: topK
};
