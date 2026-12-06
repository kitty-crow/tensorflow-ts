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

import {backend_util, env, FusedConv2D, FusedConv2DAttrs, FusedConv2DInputs, KernelConfig, KernelAttributes, TensorInfo, util} from '@tensorflow/tfjs-core';

import {MathBackendWebGL} from '../backend_webgl';
import {Conv2DProgram} from '../conv_gpu';
import {Conv2DPackedProgram} from '../conv_packed_gpu';
import {mapActivationToShaderProgram} from '../kernel_utils/kernel_funcs_utils';

import {conv2dByMatMul, conv2dWithIm2Row, packedConv2DUniforms, selectConv2DPath} from './Conv2D_impl';
import {reshape} from './Reshape';

export function fusedConv2d(args: {
  inputs: FusedConv2DInputs,
  attrs: KernelAttributes<FusedConv2DAttrs>,
  backend: MathBackendWebGL
}) {
  const {inputs, backend, attrs} = args;
  // CG305: Bias and PReLU weights are optional inputs to the fused convolution kernel.
  //@cg-expect-error
  const {x, filter, bias, preluActivationWeights} = inputs;
  const {
    strides,
    pad,
    dataFormat,
    dilations,
    dimRoundingMode,
    activation,
    // CG305: The fused activation slope may be omitted for non-leaky activations.
    //@cg-expect-error
    leakyreluAlpha
  } = attrs;

  const $dataFormat = backend_util.convertConv2DDataFormat(dataFormat);
  const convInfo = backend_util.computeConv2DInfo(
      x.shape as [number, number, number, number],
      filter.shape as [number, number, number, number], strides, dilations, pad,
      dimRoundingMode, false /* depthwise */, $dataFormat);
  let out: TensorInfo;
  const intermediates: TensorInfo[] = [];

  const hasBias = bias != null;
  const hasPreluActivationWeights = preluActivationWeights != null;
  const hasLeakyreluAlpha = activation === 'leakyrelu';

  const prepareInputs = (): TensorInfo[] => {
    const inputs: TensorInfo[] = [x, filter];

    // If the input is a 1-D tensor, align it with the channels.
    //
    // For fusedConv2d, the inputs (x, W, bias, preluActivationWeights) are
    // supposed to be aligned with the dataFormat. The 4-D tensor inputs or
    // scalar inputs are originally aligned, but the 1-D tensor inputs are
    // supposed to be aligned with the channels (only bias and PReLU activation
    // weights could be a 1-D tensor).
    const alignInputWithDataFormat =
        (input: TensorInfo, dataFormat: 'NHWC'|'NCHW'): TensorInfo => {
          if (dataFormat === 'NCHW' && input.shape.length === 1 &&
              util.requiredNumericEntry(input.shape, 0) !== 1) {
            const alignedInput = reshape({
              inputs: {x: input},
              backend,
              attrs: {shape: [util.requiredNumericEntry(input.shape, 0), 1, 1]}
            });
            intermediates.push(alignedInput);
            return alignedInput;
          }
          return input;
        };

    if (hasBias) {
      inputs.push(alignInputWithDataFormat(bias, dataFormat));
    }

    if (hasPreluActivationWeights) {
      inputs.push(alignInputWithDataFormat(preluActivationWeights, dataFormat));
    }

    if (hasLeakyreluAlpha) {
      const $leakyreluAlpha = backend.makeTensorInfo(
          [], 'float32',
          // CG305: The leaky-ReLU slope is passed through to the existing scalar conversion contract.
          //@cg-expect-error
          util.toTypedArray([leakyreluAlpha], 'float32'));
      inputs.push($leakyreluAlpha);
      intermediates.push($leakyreluAlpha);
    }
    return inputs;
  };

  const path = selectConv2DPath(convInfo, $dataFormat === 'channelsLast', flag => env().getBool(flag));
  switch (path) {
    case 'matmul': {
      out = conv2dByMatMul({
        x,
        filter,
        convInfo,
        backend,
        // CG305: The pointwise path forwards the original optional bias.
        //@cg-expect-error
        bias,
        activation,
        // CG305: The pointwise path forwards the original optional PReLU weights.
        //@cg-expect-error
        preluActivationWeights,
        // CG305: The pointwise path forwards the optional leaky-ReLU slope.
        //@cg-expect-error
        leakyreluAlpha
      });
      break;
    }
    case 'packed': {
      const fusedActivation =
          activation ? mapActivationToShaderProgram(activation, true) : null;
      const program = new Conv2DPackedProgram(
        convInfo, hasBias, fusedActivation, hasPreluActivationWeights,
        hasLeakyreluAlpha);
      const customValues = packedConv2DUniforms(convInfo);
      const inputs = prepareInputs();
      out = backend.runWebGLProgram(program, inputs, 'float32', customValues);
      break;
    }
    case 'im2row': {
      out = conv2dWithIm2Row({
        x,
        filter,
        convInfo,
        backend,
        // CG305: The im2row path forwards the original optional bias.
        //@cg-expect-error
        bias,
        activation,
        // CG305: The im2row path forwards the original optional PReLU weights.
        //@cg-expect-error
        preluActivationWeights,
        // CG305: The im2row path forwards the optional leaky-ReLU slope.
        //@cg-expect-error
        leakyreluAlpha
      });
      break;
    }
    case 'direct': {
      const fusedActivation =
          activation ? mapActivationToShaderProgram(activation, false) : null;
      const program = new Conv2DProgram(
          convInfo, hasBias, fusedActivation, hasPreluActivationWeights,
          hasLeakyreluAlpha);

      const inputs = prepareInputs();
      out = backend.runWebGLProgram(program, inputs, 'float32');
      break;
    }
  }

  const outReshaped =
      reshape({inputs: {x: out}, backend, attrs: {shape: convInfo.outShape}});

  intermediates.push(out);
  intermediates.forEach(t => backend.disposeIntermediateTensorInfo(t));

  return outReshaped;
}

export const fusedConv2DConfig: KernelConfig = {
  kernelName: FusedConv2D,
  backendName: 'webgl',
  kernelFunc: fusedConv2d,
};
