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
 * =============================================================================
 */

import {ExecutionContext} from '../executor/execution_context';
import * as arithmetic from './executors/arithmetic_executor';
import * as dynamic from './executors/dynamic_executor';
import {Node} from './types';

describe('unsupported converter operations', () => {
  const context = new ExecutionContext({}, {}, {});

  it('preserves the unsupported operation error for synchronous dispatch', () => {
    const invalidNode: Node = {
      name: 'missing', op: 'MissingOperation', category: 'arithmetic',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: []
    };
    expect(() => arithmetic.executeOp(invalidNode, {}, context))
        .toThrowError(TypeError, 'Node type MissingOperation is not implemented');
  });

  it('preserves the unsupported operation error for asynchronous dispatch', async () => {
    const invalidNode: Node = {
      name: 'missing', op: 'MissingOperation', category: 'dynamic',
      inputNames: [], inputs: [], inputParams: {}, attrParams: {}, children: []
    };
    const result = dynamic.executeOp(invalidNode, {}, context);
    expect(result instanceof Promise).toBeTrue();
    // CG305: Jasmine's matcher accepts unknown rejection values and asserts the precise error class and message.
    //@cg-expect-error
    await expectAsync(result)
        .toBeRejectedWithError(TypeError, 'Node type MissingOperation is not implemented');
  });
});
