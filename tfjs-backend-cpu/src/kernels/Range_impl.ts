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

import {backend_util, DataTypeMap, RangeAttrs, TensorInfo, util} from '@tensorflow/tfjs-core';
import {fillNumericProgression} from '../cpu_util';

export function rangeImpl(
    start: number, stop: number, step: number,
    dtype: 'float32'|'int32'): DataTypeMap['float32' | 'int32'] {
  if (backend_util.isEmptyRange(start, stop, step)) {
    return util.makeZerosTypedArray(0, dtype);
  }

  const numElements = Math.abs(Math.ceil((stop - start) / step));
  const values = util.makeZerosTypedArray(numElements, dtype);

  return fillNumericProgression(
      values, start, backend_util.effectiveRangeStep(start, stop, step));
}

/** Create the range payload once, retaining the destination backend's storage. */
export function rangeTensor(
    attrs: RangeAttrs, backend: {
      makeTensorInfo(shape: number[], dtype: RangeAttrs['dtype'],
          values: DataTypeMap['float32'|'int32']): TensorInfo
    }): TensorInfo {
  const {start, stop, step, dtype} = attrs;
  const values = rangeImpl(start, stop, step, dtype);
  return backend.makeTensorInfo([values.length], dtype, values);
}
