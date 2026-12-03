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

import {zerosLike} from '../ops/zeros_like';
import {NamedGradientMap} from '../tape';
import {Tensor} from '../tensor';

/**
 * Shared policy for operations whose input gradient is zero.
 * The backpropagation contract currently requires a tensor, so it receives a
 * zero tensor rather than a stopped (null) gradient. If the engine gains
 * support for stopped gradients, this is the single policy to revisit.
 */
export function zeroInputGradient(dy: Tensor): NamedGradientMap {
  return {x: () => zerosLike(dy)};
}
