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
import {depthwiseConv2d} from '../../ops/depthwise_conv2d';
import {getGlobalTensorClass, Tensor3D, Tensor4D} from '../../tensor';
import {Rank, TensorLike4D} from '../../types';

declare module '../../tensor' {
  interface Tensor<R extends Rank = Rank> {
    depthwiseConv2d<T extends Tensor3D|Tensor4D>(
        filter: Tensor4D|TensorLike4D, strides: [number, number]|number,
        // CG305: Chained depthwise_conv2d retains omitted dataFormat; the underlying operation owns default resolution.
        //@cg-expect-error
        pad: 'valid'|'same'|number, dataFormat?: 'NHWC'|'NCHW',
        // CG305: Chained depthwise_conv2d retains omitted dilations; the underlying operation owns default resolution.
        //@cg-expect-error
        dilations?: [number, number]|number,
        // CG305: Chained depthwise_conv2d retains omitted dimRoundingMode; the underlying operation owns default resolution.
        //@cg-expect-error
        dimRoundingMode?: 'floor'|'round'|'ceil'): T;
  }
}

getGlobalTensorClass().prototype.depthwiseConv2d =
    function<T extends Tensor3D|Tensor4D>(
        this: Tensor3D|Tensor4D,
        filter: Tensor4D|TensorLike4D, strides: [number, number]|number,
        // CG305: Chained depthwise_conv2d retains omitted dataFormat; the underlying operation owns default resolution.
        //@cg-expect-error
        pad: 'valid'|'same'|number, dataFormat?: 'NHWC'|'NCHW',
        // CG305: Chained depthwise_conv2d retains omitted dilations; the underlying operation owns default resolution.
        //@cg-expect-error
        dilations?: [number, number]|number,
        // CG305: Chained depthwise_conv2d retains omitted dimRoundingMode; the underlying operation owns default resolution.
        //@cg-expect-error
        dimRoundingMode?: 'floor'|'round'|'ceil'): T {
  this.throwIfDisposed();
  return depthwiseConv2d(
             this, filter, strides, pad, dataFormat, dilations,
             dimRoundingMode) as T;
};
