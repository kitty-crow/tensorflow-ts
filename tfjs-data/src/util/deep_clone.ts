/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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
 *
 * =============================================================================
 */

import * as tf from '@tensorflow/tfjs-core';
import {deepMap, DeepMapResult, isIterable} from './deep_map';

export function deepClone<T>(container: T): T {
  // Mapping preserves the input's enumerable structure and clones tensor leaves.
  // The generic public clone contract cannot express arbitrary JS prototypes.
  // CG305: The clone API accepts arbitrary containers and keeps their generic caller type.
  //@cg-expect-error
  return deepMap<unknown>(container, cloneIfTensor) as T;
}

// tslint:disable-next-line: no-any
// CG305: Deep-map's visitor receives arbitrary JavaScript values before runtime tensor and iterable checks.
//@cg-expect-error
function cloneIfTensor(item: unknown): DeepMapResult<unknown> {
  if (item instanceof tf.Tensor) {
    // CG305: Tensor clone retains the runtime tensor subtype selected by the input.
    //@cg-expect-error
    return ({value: item.clone(), recurse: false});
  }
  if (isIterable(item)) {
    return {value: null, recurse: true};
  } else {
    // CG305: Non-iterable non-tensor leaves are deliberately retained without coercion.
    //@cg-expect-error
    return {value: item, recurse: false};
  }
}
