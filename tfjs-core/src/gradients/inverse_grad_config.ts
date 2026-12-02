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

import {GradConfig} from '../kernel_registry';
import {Tensor} from '../tensor';
import {assertArrayLength} from '../util_base';
import {InverseKind, inverseDerivative} from './inverse_derivative';

/** Preserve lazy evaluation and saved-input checks for inverse-op gradients. */
export function inverseGradConfig(kernelName: string, kind: InverseKind): GradConfig {
  return {
    kernelName,
    inputsToSave: ['x'],
    gradFunc: (dy: Tensor, saved: Tensor[]) => {
      assertArrayLength(saved, 1);
      const [x] = saved;
      return {x: () => inverseDerivative(dy, x, kind)};
    }
  };
}
