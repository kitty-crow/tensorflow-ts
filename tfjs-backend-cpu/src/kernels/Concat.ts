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

import {backend_util, Concat, ConcatAttrs, ConcatInputs, KernelConfig, KernelFunc, NamedTensorInfoMap, KernelAttributes, TensorInfo, util} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {requiredCpuEntry} from '../cpu_util';

import {complex} from './Complex';
import {concatImpl} from './Concat_impl';
import {identity} from './Identity';
import {imag} from './Imag';
import {real} from './Real';
import {reshape} from './Reshape';

// Keep the direct-call signature and check the registry's wider contract.
export function concat(args: {inputs: ConcatInputs|NamedTensorInfoMap, backend: MathBackendCPU, attrs: KernelAttributes<ConcatAttrs>}): TensorInfo;
export function concat(args: Parameters<KernelFunc>[0]): TensorInfo;
export function concat(
    args: Parameters<KernelFunc>[0]|{inputs: ConcatInputs|NamedTensorInfoMap, backend: MathBackendCPU, attrs: KernelAttributes<ConcatAttrs>}): TensorInfo {
  const {backend, attrs} = args;
  if (!(backend instanceof MathBackendCPU)) {
    throw new Error('Concat requires a MathBackendCPU backend.');
  }
  if (attrs == null || typeof attrs.axis !== 'number') {
    throw new Error('Concat requires a number axis attribute.');
  }
  const inputs = backend_util.requireOrderedKernelInputs(args.inputs);
  const axis = attrs.axis;

  const firstInput = requiredCpuEntry(inputs, 0);
  const $axis = requiredCpuEntry(util.parseAxisParam(axis, firstInput.shape), 0);

  const shapes = inputs.map(t => t.shape);
  backend_util.assertParamsConsistent(shapes, $axis);

  let outShape = backend_util.computeOutShape(inputs.map(t => t.shape), $axis);

  if (util.sizeFromShape(outShape) === 0) {
    return backend.makeTensorInfo(outShape, firstInput.dtype, []);
  }

  // Keep only non-empty tensors (ignore tensors with 0 in their shape).
  const $inputs = inputs.filter(t => util.sizeFromShape(t.shape) > 0);
  if ($inputs.length === 1) {
    return identity({inputs: {x: requiredCpuEntry($inputs, 0)}, backend});
  }

  if (requiredCpuEntry($inputs, 0).dtype === 'complex64') {
    return backend_util.concatComplexTensorInfos(
        $inputs, $axis, {
          real: input => real({inputs: {input}, backend}),
          imag: input => imag({inputs: {input}, backend}),
          concatenate: (parts, axis) => concat({inputs: parts, backend, attrs: {axis}}),
          combine: (real, imag) => complex({inputs: {real, imag}, backend}),
          dispose: input => backend.disposeIntermediateTensorInfo(input)
        });
  }

  // Any concat of n-dimensional tensors across any axis can be reduced to
  // a concatenation of two-dimensional tensors across the axis 1 by first
  // partitioning the axes of the original tensors into those less than the
  // axis to be concatenated and the rest. Then reshape the tensors
  // into a two-dimensional tensor by collapsing these two sets of axes and
  // concatenate the resulting matrices across the axis 1, finally reshaping
  // the result to have the proper shape.
  const inputs2D = backend_util.reshapeConcatInputs2D(
      $inputs, $axis,
      (x, shape) => reshape({inputs: {x}, backend, attrs: {shape}}), 'infer');

  const inputsValShapes = inputs2D.map(t => {
    return {vals: backend.requireValues(t.dataId), shape: t.shape};
  });

  // Concats 2d tensors along axis=1.
  outShape =
      backend_util.computeOutShape(inputs2D.map(t => t.shape), 1 /* axis */);
  const simplyConcat = requiredCpuEntry(requiredCpuEntry(inputs2D, 0).shape, 0) === 1;
  const outVals =
      concatImpl(inputsValShapes, outShape, firstInput.dtype, simplyConcat);

  const finalOutShape =
      backend_util.computeOutShape($inputs.map(t => t.shape), $axis);

  const outInfo =
      backend.makeTensorInfo(finalOutShape, firstInput.dtype, outVals);

  inputs2D.forEach(t => backend.disposeIntermediateTensorInfo(t));

  return outInfo;
}

export const concatConfig: KernelConfig = {
  kernelName: Concat,
  backendName: 'cpu',
  kernelFunc: concat
};
