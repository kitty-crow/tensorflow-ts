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
import {DepthwiseConv2dNativeBackpropFilter, DepthwiseConv2dNativeBackpropFilterAttrs, DepthwiseConv2dNativeBackpropFilterInputs} from '../kernel_names';
import {Tensor3D, Tensor4D} from '../tensor';

import {ExplicitPadding} from './conv_util';
import {op} from './operation';
import {reshape} from './reshape';
import {batchedImageShape} from './shape_dimension';

function dwConvFilterGrad<T extends Tensor3D|Tensor4D>(
    x: T, dy: T, filterShape: [number, number, number, number],
    strides: [number, number]|number,
    pad: 'valid'|'same'|number|ExplicitPadding,
    dilations: [number, number]|number = [1, 1],
    // CG305: Preserve omission through to the registered kernel; an own undefined rounding attribute is observable and distinct from null.
    //@cg-expect-error
    dimRoundingMode?: 'floor'|'round'|'ceil'): Tensor4D {
  let x4D = x as Tensor4D;
  if (x.rank === 3) {
    x4D = reshape(x, batchedImageShape(x.shape, 4));
  }
  let dy4D = dy as Tensor4D;
  if (dy4D.rank === 3) {
    dy4D = reshape(dy, batchedImageShape(dy.shape, 4));
  }

  const inputs = {x: x4D, dy: dy4D} satisfies DepthwiseConv2dNativeBackpropFilterInputs;
  // CG305: Preserve the original optional rounding value in the kernel attribute object.
  //@cg-expect-error
  const attrs = {strides, pad, dimRoundingMode, dilations, filterShape} satisfies DepthwiseConv2dNativeBackpropFilterAttrs;

  // tslint:disable-next-line: no-unnecessary-type-assertion
  return ENGINE.runKernel(
             DepthwiseConv2dNativeBackpropFilter,
             inputs,
             attrs) as Tensor4D;
}

export const depthwiseConv2dNativeBackpropFilter =
    op({depthwiseConv2dNativeBackpropFilter: dwConvFilterGrad});
