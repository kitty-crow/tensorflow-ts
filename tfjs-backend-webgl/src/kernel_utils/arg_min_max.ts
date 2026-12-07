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

import {backend_util, env, TensorInfo, util} from '@tensorflow/tfjs-core';

import {ArgMinMaxProgram} from '../argminmax_gpu';
import {ArgMinMaxPackedProgram} from '../argminmax_packed_gpu';
import {MathBackendWebGL} from '../backend_webgl';
import {textureIsPacked} from '../tex_util';
import {reshape} from '../kernels/Reshape';
import {transpose} from '../kernels/Transpose';
import {shaderEntry} from '../packing_util';

function argReduce(
    backend: MathBackendWebGL, x: TensorInfo, reduceType: 'max'|'min',
    bestIndicesA: TensorInfo = null): TensorInfo {
  const reductionShape = bestIndicesA == null ? x.shape : bestIndicesA.shape;
  const batchSize = shaderEntry(reductionShape, 0);
  const inSize = shaderEntry(reductionShape, 1);
  const windowSize = backend_util.computeOptimalWindowSize(inSize);
  const reduceInfo =
      {windowSize, inSize, batchSize, outSize: Math.ceil(inSize / windowSize)};
  const program =
      new ArgMinMaxProgram(reduceInfo, reduceType, bestIndicesA == null);
  const inputs = [x];
  if (bestIndicesA != null) {
    inputs.push(bestIndicesA);
  }
  const output = backend.runWebGLProgram(program, inputs, 'int32');
  // No need to run another GPGPU program.
  if (shaderEntry(output.shape, 1) === 1) {
    return output;
  }
  const result = argReduce(backend, x, reduceType, output);
  backend.disposeIntermediateTensorInfo(output);
  return result;
}

function argReducePacked(
    backend: MathBackendWebGL, x: TensorInfo, reduceType: 'max'|'min',
    bestIndicesA: TensorInfo = null): TensorInfo {
  const inShape = bestIndicesA != null ? bestIndicesA.shape : x.shape;
  const inSize = shaderEntry(inShape, inShape.length - 1);
  const windowSize = backend_util.computeOptimalWindowSize(inSize);
  const program = new ArgMinMaxPackedProgram(
      inShape, windowSize, reduceType, bestIndicesA == null);
  const inputs = bestIndicesA == null ? [x] : [x, bestIndicesA];
  const output = backend.runWebGLProgram(program, inputs, 'int32');
  if (output.shape.length === x.shape.length) {
    const result = argReducePacked(backend, x, reduceType, output);
    backend.disposeIntermediateTensorInfo(output);
    return result;
  }
  return output;
}

export function argMinMaxReduce(
    backend: MathBackendWebGL, x: TensorInfo, axis: number,
    reduceType: 'min'|'max'): TensorInfo {
  const axes = [axis];
  backend_util.assertAxesAreInnerMostDims(
      'arg' + reduceType.charAt(0).toUpperCase() + reduceType.slice(1), axes,
      x.shape.length);
  if (env().getBool('WEBGL_PACK_REDUCE') && x.shape.length > 2) {
    return argReducePacked(backend, x, reduceType);
  }
  const intermediateTensorInfos: TensorInfo[] = [];
  // Eagerly unpack x input since it is passed in to all the shaders which
  // require unpacked inputs.
  const xtexData = backend.texData.get(x.dataId);
  const xIsPacked = xtexData !== null && textureIsPacked(xtexData);
  let xUnPacked = x;
  if (xIsPacked) {
    xUnPacked = backend.unpackTensor(x);
    intermediateTensorInfos.push(xUnPacked);
  }

  const [outShape, reduceShape] =
      backend_util.computeOutAndReduceShapes(xUnPacked.shape, axes);
  const inSize = util.sizeFromShape(reduceShape);
  const a2D = reshape(
      {inputs: {x: xUnPacked}, backend, attrs: {shape: [-1, inSize]}});
  intermediateTensorInfos.push(a2D);

  const reduced = argReduce(backend, a2D, reduceType);
  intermediateTensorInfos.push(reduced);
  const reshaped =
      reshape({inputs: {x: reduced}, backend, attrs: {shape: outShape}});

  intermediateTensorInfos.forEach(
      t => backend.disposeIntermediateTensorInfo(t));
  return reshaped;
}

/** Dispatch argument reductions through the shared axis and ownership policy. */
export function runArgKernel(
    args: {inputs: {x: TensorInfo}, backend: MathBackendWebGL,
      attrs: {axis: number}}, mode: 'max'|'min'): TensorInfo {
  const {inputs: {x}, backend, attrs: {axis}} = args;
  return backend_util.runArgReduction(x, axis, mode, {
    transpose: (input, perm) => transpose({inputs: {x: input}, backend, attrs: {perm}}),
    reduce: (input, innerAxis, kind) => argMinMaxReduce(backend, input, innerAxis, kind),
    dispose: input => backend.disposeIntermediateTensorInfo(input)
  });
}
