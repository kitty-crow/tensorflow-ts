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

import {backend_util, BinaryInputs, DataType, KernelFunc, TensorInfo, TypedArray, UnaryInputs, upcastType} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from '../backend_webgpu';
import {BinaryOpComplexProgram} from '../binary_op_complex_webgpu';
import {BinaryOpType} from '../binary_op_util';
import {BinaryOpProgram} from '../binary_op_webgpu';
import {complex} from '../kernels/Complex';
import {UnaryOpType} from '../unary_op_util';
import {UnaryOpProgram} from '../unary_op_webgpu';

import {SimpleBinaryKernelImplCPU, SimpleUnaryKernelImplCPU} from './shared';

type UnaryKernelFuncConfig = {
  opType: UnaryOpType,
  // CG305: Unary kernels may omit a CPU fallback and use the GPU implementation.
  //@cg-expect-error
  cpuKernelImpl?: SimpleUnaryKernelImplCPU,
  // CG305: An omitted output dtype preserves the input dtype.
  //@cg-expect-error
  dtype?: DataType
};

/**
 * Template that creates a `KernelFunc` for unary ops.
 * @param opType Op type to create `UnaryOpProgram`.
 * @param cpuKernelImpl Optional. Shared functionality from tfjs-backend-cpu, it
 *     will be involved when necessary.
 * @param dtype Optional. If set, the result has this dtype. Otherwise, the
 *     result has the same dtype as the first input. This is mainly used in
 *     comparison kernels, such as Equal, Less, Greater, etc.
 */
export function unaryKernelFunc(
    // CG305: The kernel factory preserves omitted CPU fallback and dtype settings.
    //@cg-expect-error
    {opType, cpuKernelImpl, dtype}: UnaryKernelFuncConfig): KernelFunc {
  return ({inputs, backend}) => {
    const {x} = inputs as UnaryInputs;
    const webgpuBackend = backend as WebGPUBackend;

    const $dtype = dtype || x.dtype;
    if (webgpuBackend.shouldExecuteOnCPU([x]) && cpuKernelImpl != null) {
      const xData = webgpuBackend.tensorMap.get(x.dataId);
      const outValues = cpuKernelImpl(xData.values as TypedArray, $dtype);
      return webgpuBackend.makeTensorInfo(x.shape, $dtype, outValues);
    }

    const program: UnaryOpProgram = new UnaryOpProgram(x.shape, opType);
    return webgpuBackend.runWebGPUProgram(program, [x], $dtype);
  };
}

type BinaryKernelFuncConfig = {
  opType: BinaryOpType,
  // CG305: Binary kernels may omit the CPU implementation.
  //@cg-expect-error
  cpuKernelImpl?: SimpleBinaryKernelImplCPU,
  // CG305: Complex handling is optional and defaults to false.
  //@cg-expect-error
  supportsComplex?: boolean,
  // CG305: An omitted dtype uses the binary input upcast.
  //@cg-expect-error
  dtype?: DataType
};

/**
 * Template that creates a `KernelFunc` for binary ops.
 * @param opType Op type to create `BinaryOpProgram`.
 * @param cpuKernelImpl Optional. Shared functionality from tfjs-backend-cpu, it
 *     will be involved when necessary.
 * @param dtype Optional. If set, the result has this dtype. Otherwise, the
 *     result has the same dtype as the first input. This is mainly used in
 *     comparison kernels, such as Equal, Less, Greater, etc.
 */
export function binaryKernelFunc(
    // CG305: The optional fallback and dtype are forwarded to the selected binary path.
    //@cg-expect-error
    {opType, cpuKernelImpl, supportsComplex = false, dtype}:
        BinaryKernelFuncConfig): KernelFunc {
  return ({inputs, backend}) => {
    const {a, b} = inputs as BinaryInputs;
    const webgpuBackend = backend as WebGPUBackend;

    if (supportsComplex && a.dtype === 'complex64') {
      return complexBinaryKernel(webgpuBackend, opType, a, b);
    }

    const $dtype = dtype || upcastType(a.dtype, b.dtype);
    if ((a.dtype === 'string' || b.dtype === 'string' ||
         webgpuBackend.shouldExecuteOnCPU([a, b])) &&
        cpuKernelImpl != null) {
      const storageError = 'WebGPU binary operation has incompatible input storage.';
      const aData = webgpuBackend.tensorMap.get(a.dataId).values;
      const bData = webgpuBackend.tensorMap.get(b.dataId).values;
      const [decodedAVals, decodedBVals] = backend_util.binaryInputPair(
          [aData, bData], [a.dtype === 'string', b.dtype === 'string'],
          storageError);
      const [outValues, outShape] =
          cpuKernelImpl(a.shape, b.shape, decodedAVals, decodedBVals, $dtype);

      return webgpuBackend.makeTensorInfo(outShape, $dtype, outValues);
    }
    const program = new BinaryOpProgram(opType, a.shape, b.shape);
    return webgpuBackend.runWebGPUProgram(program, [a, b], $dtype);
  };
}

/** Keep the complex dispatch and intermediate disposal in a single path. */
function complexBinaryKernel(
    webgpuBackend: WebGPUBackend, opType: BinaryOpType, a: TensorInfo,
    b: TensorInfo): TensorInfo {
  const aData = webgpuBackend.tensorMap.get(a.dataId);
  const bData = webgpuBackend.tensorMap.get(b.dataId);
  const aParts = backend_util.requiredComplexParts(aData);
  const bParts = backend_util.requiredComplexParts(bData);
  let real: TensorInfo, imag: TensorInfo;
  if (opType !== BinaryOpType.MUL) {
    const [aReal, aImag] = backend_util.complexComponentViews(aParts, a.shape);
    const [bReal, bImag] = backend_util.complexComponentViews(bParts, b.shape);
    const runComponent = (aPart: TensorInfo, bPart: TensorInfo): TensorInfo => {
      const program = new BinaryOpProgram(opType, a.shape, b.shape);
      return webgpuBackend.runWebGPUProgram(
          program, [aPart, bPart], upcastType(aPart.dtype, bPart.dtype));
    };
    real = runComponent(aReal, bReal);
    imag = runComponent(aImag, bImag);
  } else {
    const realProgram = new BinaryOpComplexProgram(
        BinaryOpType.COMPLEX_MULTIPLY_REAL, a.shape, b.shape);
    const imagProgram = new BinaryOpComplexProgram(
        BinaryOpType.COMPLEX_MULTIPLY_IMAG, a.shape, b.shape);

    const inputs = [
      ...backend_util.complexComponentViews(aParts, a.shape),
      ...backend_util.complexComponentViews(bParts, b.shape)
    ];

    real = webgpuBackend.runWebGPUProgram(realProgram, inputs, 'float32');
    imag = webgpuBackend.runWebGPUProgram(imagProgram, inputs, 'float32');
  }

  const complexOutput =
      complex({inputs: {real, imag}, backend: webgpuBackend});

  webgpuBackend.disposeData(real.dataId);
  webgpuBackend.disposeData(imag.dataId);

  // TODO: Implement CPU forwarding for complex inputs.

  return complexOutput;
}
