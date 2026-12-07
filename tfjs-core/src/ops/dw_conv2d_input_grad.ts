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
import {ENGINE} from '../engine';
import {DepthwiseConv2dNativeBackpropInput, DepthwiseConv2dNativeBackpropInputAttrs, DepthwiseConv2dNativeBackpropInputInputs} from '../kernel_names';
import {Tensor3D, Tensor4D} from '../tensor';

import {ExplicitPadding} from './conv_util';
import {op} from './operation';
import {reshape} from './reshape';
import {batchedImageShape, unbatchedShape} from './shape_dimension';

function dwConvInputGrad<T extends Tensor3D|Tensor4D>(
    xShape: [number, number, number, number], dy: T, filter: Tensor4D,
    strides: [number, number]|number,
    pad: 'valid'|'same'|number|ExplicitPadding,
    dilations: [number, number]|number = [1, 1],
    // CG305: Preserve omission through to the registered kernel; an own undefined rounding attribute is observable and distinct from null.
    //@cg-expect-error
    dimRoundingMode?: 'floor'|'round'|'ceil'): T {
  let dy4D = dy as Tensor4D;
  let reshapedTo4D = false;
  if (dy.rank === 3) {
    reshapedTo4D = true;
    dy4D = reshape(dy, batchedImageShape(dy.shape, 4));
  }

  const inputs = {dy: dy4D, filter} satisfies DepthwiseConv2dNativeBackpropInputInputs;
  // CG305: Preserve the original optional rounding value in the kernel attribute object.
  //@cg-expect-error
  const attrs = {strides, pad, dimRoundingMode, dilations, inputShape: xShape} satisfies DepthwiseConv2dNativeBackpropInputAttrs;

  const res =
      // tslint:disable-next-line: no-unnecessary-type-assertion
      ENGINE.runKernel(
          DepthwiseConv2dNativeBackpropInput,
          inputs,
          attrs) as T;

  if (reshapedTo4D) {
    return reshape(res, unbatchedShape(res.shape, 4)) as T;
  }
  return res;
}

export const depthwiseConv2dNativeBackpropInput =
    op({depthwiseConv2dNativeBackpropInput: dwConvInputGrad});
