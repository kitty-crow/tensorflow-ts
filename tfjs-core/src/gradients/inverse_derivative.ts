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

import {add} from '../ops/add';
import {cast} from '../ops/cast';
import {div} from '../ops/div';
import {neg} from '../ops/neg';
import {scalar} from '../ops/scalar';
import {sqrt} from '../ops/sqrt';
import {square} from '../ops/square';
import {sub} from '../ops/sub';
import {Tensor} from '../tensor';

export type InverseKind = 'acos'|'asin'|'asinh'|'acosh'|'atan'|'atanh';

/** Derivatives of inverse trigonometric and hyperbolic operations. */
export function inverseDerivative(dy: Tensor, x: Tensor, kind: InverseKind): Tensor {
  const squared = square(cast(x, 'float32'));
  switch (kind) {
    case 'acos':
      return neg(div(dy, sqrt(sub(scalar(1), squared))));
    case 'asin':
      return div(dy, sqrt(sub(scalar(1), squared)));
    case 'asinh':
      return div(dy, sqrt(add(scalar(1), squared)));
    case 'acosh':
      return div(dy, sqrt(sub(squared, 1)));
    case 'atan':
      return div(dy, add(squared, 1));
    case 'atanh':
      return div(dy, sub(scalar(1), squared));
  }
}
