/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

import {backend_util, env, KernelConfig, KernelAttributes, NumericDataType, TensorInfo, TopK, TopKAttrs, TopKInputs, TypedArray, util} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {textureIsPacked} from '../tex_util';
import {topKImplCPU} from '../kernel_utils/shared';
import {MergeProgram, SwapProgram} from '../top_k_gpu';
import {fill} from './Fill';
import {gatherV2} from './GatherV2';
import {reshape} from './Reshape';
import {slice} from './Slice';

function disposeIntermediate(
    backend: MathBackendWebGL, tensorInfo: TensorInfo) {
  if (tensorInfo !== null) {
    backend.disposeIntermediateTensorInfo(tensorInfo);
  }
}

// Based on Algorithm 2 of Bitonic Top K, ref:
// https://anilshanbhag.in/static/papers/gputopk_sigmod18.pdf
export function topK(
    args: {inputs: TopKInputs, backend: MathBackendWebGL, attrs: KernelAttributes<TopKAttrs>}):
    TensorInfo[] {
  const {inputs, backend, attrs} = args;
  const {x} = inputs;
  const {k, sorted} = attrs;

  // Empirically determined constant used to determine last dim threshold for
  // handing off execution to the CPU.
  const cpuHandoffThreshold =
      env().getNumber('TOPK_LAST_DIM_CPU_HANDOFF_SIZE_THRESHOLD');

  // Empirically determined constant used to determine k threshold for handing
  // off execution to the CPU.
  const TOPK_K_CPU_HANDOFF_THRESHOLD =
      env().getNumber('TOPK_K_CPU_HANDOFF_THRESHOLD');

  const xShape = x.shape;
  const lastDim = util.requiredNumericEntry(xShape, xShape.length - 1);

  if (backend.shouldExecuteOnCPU([x]) ||
      lastDim < cpuHandoffThreshold ||
      k > TOPK_K_CPU_HANDOFF_THRESHOLD) {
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

  // Eagerly unpack x input since it is passed in to all the shaders which
  // require unpacked inputs.
  const xtexData = backend.texData.get(x.dataId);
  const xIsPacked = xtexData !== null && textureIsPacked(xtexData);
  const xUnPacked = xIsPacked ? backend.unpackTensor(x) : x;

  // Reshape into a 2d tensor [batch, lastDim] and compute topk along lastDim.
  const xSize = util.sizeFromShape(xShape);
  const batch = xSize / lastDim;
  const x2D = reshape(
      {inputs: {x: xUnPacked}, attrs: {shape: [batch, lastDim]}, backend});

  if (xIsPacked) {
    disposeIntermediate(backend, xUnPacked);
  }

  const kPow2 = util.roundUpToPow2(k);
  const lastDimPow2 = util.roundUpToPow2(lastDim);

  const indices = backend_util.runBitonicTopKIndices(
      x2D, {batch, lastDim, lastDimPow2, kPow2},
      (pass, inputs) => {
        const program = pass.kind === 'swap' ?
            new SwapProgram(pass.shape) : new MergeProgram(pass.shape);
        return backend.runWebGLProgram(program, inputs, 'int32', pass.uniforms);
      }, tensor => disposeIntermediate(backend, tensor));

  return backend_util.finishTopK(x2D, indices, {batch, k, xShape}, {
    sliceIndices: (x, size) => slice(
        {inputs: {x}, backend, attrs: {begin: 0, size}}),
    gatherValues: (x, indices) => gatherV2(
        {inputs: {x, indices}, backend, attrs: {axis: 1, batchDims: 1}}),
    reshape: (x, shape) => reshape({inputs: {x}, attrs: {shape}, backend}),
    dispose: tensor => disposeIntermediate(backend, tensor)
  });
}

export const topKConfig: KernelConfig = {
  kernelName: TopK,
  backendName: 'webgl',
  kernelFunc: topK
};
