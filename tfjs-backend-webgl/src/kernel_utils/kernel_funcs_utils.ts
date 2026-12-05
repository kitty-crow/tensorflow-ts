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

import { backend_util, BinaryInputs, DataType, env, KernelFunc, TensorInfo, TypedArray, UnaryInputs, upcastType} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {BinaryOpProgram} from '../binaryop_gpu';
import {BinaryOpPackedProgram} from '../binaryop_packed_gpu';
import {complex} from '../kernels/Complex';
import {LEAKYRELU, LEAKYRELU_PACKED} from '../kernels/LeakyRelu';
import {PRELU, PRELU_PACKED} from '../kernels/Prelu';
import * as unary_op from '../unaryop_gpu';
import {UnaryOpProgram} from '../unaryop_gpu';
import * as unary_packed_op from '../unaryop_packed_gpu';
import {UnaryOpPackedProgram} from '../unaryop_packed_gpu';

import {SimpleBinaryKernelImplCPU, SimpleUnaryKernelImplCPU} from './shared';

export const CHECK_NAN_SNIPPET_UNARY = `if (isnan(x)) return x;`;

type UnaryKernelFuncConfig = {
  opSnippet: string,
  // CG305: Packed shader code is optional; its absence selects the unpacked unary program.
  //@cg-expect-error
  packedOpSnippet?: string,
  // CG305: A unary kernel may omit its CPU implementation.
  //@cg-expect-error
  cpuKernelImpl?: SimpleUnaryKernelImplCPU,
  // CG305: An omitted output dtype uses the unary input dtype.
  //@cg-expect-error
  dtype?: DataType,
};

/**
 * Template that creates a `KernelFunc` for unary ops.
 * @param opSnippet Op snippet to create `UnaryOpProgram`.
 * @param packedOpSnippet Op snippet to create `UnaryOpPackedProgram`.
 * @param dtype Optional. If set, the result has this dtype. Otherwise, the
 *     result has the same dtype as the first input. This is mainly used in
 *     comparison kernels, such as Equal, Less, Greater, etc.
 */
export function unaryKernelFunc(
    // CG305: Preserve optional packed snippet, CPU implementation and result dtype at the unary kernel factory boundary.
    //@cg-expect-error
    {opSnippet, packedOpSnippet, cpuKernelImpl, dtype}: UnaryKernelFuncConfig):
    KernelFunc {
  return ({inputs, backend}) => {
    const {x} = inputs as UnaryInputs;
    const webglBackend = backend as MathBackendWebGL;

    const $dtype = dtype || x.dtype;
    if (webglBackend.shouldExecuteOnCPU([x]) && cpuKernelImpl != null) {
      const xData = webglBackend.texData.get(x.dataId);
      // CG305: CPU handoff obtains the backend's optional CPU storage under the existing handoff predicate.
      //@cg-expect-error
      const outValues = cpuKernelImpl(xData.values as TypedArray, $dtype);
      return webglBackend.makeTensorInfo(x.shape, $dtype, outValues);
    }

    const shouldUsePackedProgram =
        env().getBool('WEBGL_PACK_UNARY_OPERATIONS') && packedOpSnippet != null;
    let program: UnaryOpProgram|UnaryOpPackedProgram;
    if (shouldUsePackedProgram) {
      program = new UnaryOpPackedProgram(x.shape, packedOpSnippet);
    } else {
      program = new UnaryOpProgram(x.shape, opSnippet);
    }

    return webglBackend.runWebGLProgram(program, [x], $dtype);
  };
}

type BinaryKernelFuncConfig = {
  opSnippet: string,
  // CG305: Packed shader code is optional; its absence selects the unpacked binary program.
  //@cg-expect-error
  packedOpSnippet?: string,
  // CG305: Omitting bounds checks retains the binary kernel default.
  //@cg-expect-error
  checkOutOfBounds?: boolean,
  // CG305: Omitting complex support retains the binary kernel default.
  //@cg-expect-error
  supportsComplex?: boolean,
  // CG305: A binary kernel may omit its CPU implementation.
  //@cg-expect-error
  cpuKernelImpl?: SimpleBinaryKernelImplCPU,
  // CG305: An omitted result dtype uses the binary input upcast.
  //@cg-expect-error
  dtype?: DataType
};

/**
 * Template that creates a `KernelFunc` for binary ops.
 * @param opSnippet Op snippet to create `BinaryOpProgram`.
 * @param packedOpSnippet Op snippet to create `BinaryOpPackedProgram`.
 * @param checkOutOfBoundsForPackedProgram Whether to set checkOutOfBounds=true
 *     when creating BinaryOpPackedProgram.
 * @param dtype Optional. If set, the result has this dtype. Otherwise, the
 *     result has the same dtype as the first input. This is mainly used in
 *     comparison kernels, such as Equal, Less, Greater, etc.
 */
export function binaryKernelFunc({
  opSnippet,
  // CG305: Omitted packed shader code retains the unpacked dispatch.
  //@cg-expect-error
  packedOpSnippet,
  checkOutOfBounds = false,
  supportsComplex = false,
  // CG305: A binary CPU implementation is optional.
  //@cg-expect-error
  cpuKernelImpl,
  // CG305: Result dtype is optional and defaults to the input upcast.
  //@cg-expect-error
  dtype
}: BinaryKernelFuncConfig): KernelFunc {
  return ({inputs, backend}) => {
    const {a, b} = inputs as BinaryInputs;
    const webglBackend = backend as MathBackendWebGL;

    if (supportsComplex && a.dtype === 'complex64') {
      const aData = webglBackend.texData.get(a.dataId);
      const bData = webglBackend.texData.get(b.dataId);
      const aParts = backend_util.requiredComplexParts(aData);
      const bParts = backend_util.requiredComplexParts(bData);

      const [aReal, aImag] = backend_util.complexComponentViews(aParts, a.shape);
      const [bReal, bImag] = backend_util.complexComponentViews(bParts, b.shape);
      const runComponent = (aPart: TensorInfo, bPart: TensorInfo): TensorInfo => {
        const program = new BinaryOpProgram(opSnippet, a.shape, b.shape);
        return webglBackend.runWebGLProgram(
            program, [aPart, bPart], upcastType(aPart.dtype, bPart.dtype));
      };
      const real = runComponent(aReal, bReal);
      const imag = runComponent(aImag, bImag);

      const complexOutput =
          complex({inputs: {real, imag}, backend: webglBackend});

      webglBackend.disposeIntermediateTensorInfo(real);
      webglBackend.disposeIntermediateTensorInfo(imag);

      // TODO(annxingyuan): Implement CPU forwarding for complex inputs.

      return complexOutput;
    }

    const $dtype = dtype || upcastType(a.dtype, b.dtype);
    if ((a.dtype === 'string' || b.dtype === 'string' ||
         webglBackend.shouldExecuteOnCPU([a, b])) &&
        cpuKernelImpl != null) {
      const storageError = 'WebGL binary operation has incompatible input storage.';
      // CG305: Backend CPU storage can be absent; binaryInputPair validates both inputs.
      //@cg-expect-error
      const aVals = webglBackend.texData.get(a.dataId).values;
      // CG305: Backend CPU storage can be absent; binaryInputPair validates both inputs.
      //@cg-expect-error
      const bVals = webglBackend.texData.get(b.dataId).values;
      const [decodedAVals, decodedBVals] = backend_util.binaryInputPair(
          // CG305: The binary input validator must receive absent storage to reject it using the existing diagnostic.
          //@cg-expect-error
          [aVals, bVals], [a.dtype === 'string', b.dtype === 'string'],
          storageError);
      const [outValues, outShape] =
          cpuKernelImpl(a.shape, b.shape, decodedAVals, decodedBVals, $dtype);

      const out = webglBackend.makeTensorInfo(outShape, $dtype);
      const outData = webglBackend.texData.get(out.dataId);
      outData.values = outValues;
      return out;
    }

    const shouldUsePackedProgram =
        env().getBool('WEBGL_PACK_BINARY_OPERATIONS') &&
        packedOpSnippet != null;
    let program: BinaryOpProgram|BinaryOpPackedProgram;
    if (shouldUsePackedProgram) {
      program = new BinaryOpPackedProgram(
          packedOpSnippet, a.shape, b.shape, checkOutOfBounds);
    } else {
      program = new BinaryOpProgram(opSnippet, a.shape, b.shape);
    }

    return webglBackend.runWebGLProgram(program, [a, b], $dtype);
  };
}

export function mapActivationToShaderProgram(
    activation: backend_util.Activation, packed = false): string {
  const shaders = activationShaderPair(activation);
  return packed ? shaders[1] : shaders[0];
}

/** Each activation has an unpacked and a packed shader implementation. */
function activationShaderPair(activation: backend_util.Activation): [string, string] {
  switch (activation) {
    case 'linear':
      return [unary_op.LINEAR, unary_packed_op.LINEAR];
    case 'relu':
      return [unary_op.RELU, unary_packed_op.RELU];
    case 'elu':
      return [unary_op.ELU, unary_packed_op.ELU];
    case 'relu6':
      return [unary_op.RELU6, unary_packed_op.RELU6];
    case 'prelu':
      return [PRELU, PRELU_PACKED];
    case 'leakyrelu':
      return [LEAKYRELU, LEAKYRELU_PACKED];
    case 'sigmoid':
      return [unary_op.SIGMOID, unary_packed_op.SIGMOID];
    default:
      throw new Error(`Activation ${
          activation} has not been implemented for the WebGL backend.`);
  }
}
