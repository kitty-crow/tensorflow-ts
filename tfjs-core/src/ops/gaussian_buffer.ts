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

import {Rank, ShapeMap} from '../types';
import {buffer} from './buffer';
import {RandomBase} from './rand_util';

/** Fill a tensor buffer in index order with samples from the supplied generator. */
export function gaussianBuffer<R extends Rank>(
    shape: ShapeMap[R], dtype: 'float32'|'int32', generator: RandomBase) {
  const result = buffer<R, 'float32'|'int32'>(shape, dtype);
  for (let i = 0; i < result.values.length; i++) {
    result.values[i] = generator.nextValue();
  }
  return result;
}
