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

import {FusedConv2D, FusedConv2DAttrs, FusedConv2DInputs, KernelConfig, KernelAttributes, TensorInfo, util} from '@tensorflow/tfjs-core';

import {MathBackendCPU} from '../backend_cpu';
import {applyActivation} from '../utils/fused_utils';
import {add} from './Add';
import {conv2D} from './Conv2D';
import {reshape} from './Reshape';

export function fusedConv2D(args: {
  inputs: FusedConv2DInputs,
  backend: MathBackendCPU,
  attrs: KernelAttributes<FusedConv2DAttrs>
}): TensorInfo {
  const {inputs, backend, attrs} = args;
  // CG305: Fused convolution permits absence of bias and PReLU weights; their application is activation-dependent.
  //@cg-expect-error
  const {x, filter, bias, preluActivationWeights} = inputs;
  const {
    strides,
    pad,
    dataFormat,
    dilations,
    dimRoundingMode,
    activation,
    // CG305: Leaky ReLU alpha may be omitted and is passed to the activation implementation.
    //@cg-expect-error
    leakyreluAlpha
  } = attrs;

  let result = conv2D({
    inputs: {x, filter},
    backend,
    attrs: {strides, pad, dataFormat, dilations, dimRoundingMode}
  });

  if (bias) {
    const resultOld = result;
    result = addConvBias(backend, result, bias, dataFormat);
    backend.disposeIntermediateTensorInfo(resultOld);
  }

  if (activation) {
    const resultOld = result;
    result = applyConvActivation(
        backend, result, activation, preluActivationWeights, leakyreluAlpha,
        dataFormat);
    backend.disposeIntermediateTensorInfo(resultOld);
  }

  return result;
}

// NCHW channel vectors must align with the channel of the convolution result.
function addConvBias(
    backend: MathBackendCPU, result: TensorInfo, bias: TensorInfo,
    dataFormat: FusedConv2DAttrs['dataFormat']): TensorInfo {
  if (dataFormat === 'NCHW' && bias.shape.length === 1 &&
      util.requiredNumericEntry(bias.shape, 0) !== 1) {
    const reshapedBias = reshape({
      inputs: {x: bias}, backend,
      attrs: {shape: [util.requiredNumericEntry(bias.shape, 0), 1, 1]}
    });
    const output = add({inputs: {a: result, b: reshapedBias}, backend}) as TensorInfo;
    backend.disposeIntermediateTensorInfo(reshapedBias);
    return output;
  }
  return add({inputs: {a: result, b: bias}, backend}) as TensorInfo;
}

// PReLU has the same NCHW alignment requirement, but other activations do not.
function applyConvActivation(
    backend: MathBackendCPU, result: TensorInfo,
    activation: FusedConv2DAttrs['activation'],
    // CG305: Non-PReLU activations do not require PReLU weights.
    //@cg-expect-error
    preluActivationWeights: FusedConv2DInputs['preluActivationWeights'],
    // CG305: The optional leaky ReLU alpha is forwarded unchanged.
    //@cg-expect-error
    leakyreluAlpha: FusedConv2DAttrs['leakyreluAlpha'],
    dataFormat: FusedConv2DAttrs['dataFormat']): TensorInfo {
  const alpha = dataFormat === 'NCHW' && activation === 'prelu' ?
      util.requiredProperty({weights: preluActivationWeights ?? null}, 'weights',
          () => new TypeError('PReLU requires activation weights.')) : null;
  if (alpha != null && alpha.shape.length === 1 &&
      util.requiredNumericEntry(alpha.shape, 0) !== 1) {
    const reshapedAlpha = reshape({
      inputs: {x: alpha}, backend,
      attrs: {shape: [util.requiredNumericEntry(alpha.shape, 0), 1, 1]}
    });
    const output = applyActivation(
        backend, result, activation, reshapedAlpha, leakyreluAlpha);
    backend.disposeIntermediateTensorInfo(reshapedAlpha);
    return output;
  }
  return applyActivation(
      backend, result, activation, preluActivationWeights, leakyreluAlpha);
}

export const fusedConv2DConfig: KernelConfig = {
  kernelName: FusedConv2D,
  backendName: 'cpu',
  kernelFunc: fusedConv2D
};
