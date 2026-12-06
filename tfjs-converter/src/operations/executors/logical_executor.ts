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

import {Tensor} from '@tensorflow/tfjs-core';
// tslint:disable-next-line: no-imports-from-dist
import * as tfOps from '@tensorflow/tfjs-core/dist/ops/ops_for_converter';

import {NamedTensorsMap} from '../../data/types';
import {ExecutionContext} from '../../executor/execution_context';
import {InternalOpExecutor, Node} from '../types';

import {getParamValue, unsupportedOpError} from './utils';

export const executeOp: InternalOpExecutor =
    (node: Node, tensorMap: NamedTensorsMap, context: ExecutionContext,
     ops: typeof tfOps = tfOps): Tensor[] => {
      const binary = binaryLogical(node.op);
      if (binary != null) {
        const a = getParamValue('a', node, tensorMap, context) as Tensor;
        const b = getParamValue('b', node, tensorMap, context) as Tensor;
        return [executeBinaryLogical(binary, ops, a, b)];
      }
      switch (node.op) {
        case 'LogicalNot':
          return [ops.logicalNot(getParamValue('a', node, tensorMap, context) as Tensor)];
        case 'Select':
        case 'SelectV2':
          return [ops.where(
              getParamValue('condition', node, tensorMap, context) as Tensor,
              getParamValue('a', node, tensorMap, context) as Tensor,
              getParamValue('b', node, tensorMap, context) as Tensor)];
        default:
          throw unsupportedOpError(node.op);
      }
    };

export const CATEGORY = 'logical';

type BinaryLogical = 'equal'|'notEqual'|'greater'|'greaterEqual'|'less'|'lessEqual'|'logicalAnd'|'logicalOr'|'bitwiseAnd';

function binaryLogical(op: string): BinaryLogical|null {
  switch (op) {
    case 'Equal': return 'equal';
    case 'NotEqual': return 'notEqual';
    case 'Greater': return 'greater';
    case 'GreaterEqual': return 'greaterEqual';
    case 'Less': return 'less';
    case 'LessEqual': return 'lessEqual';
    case 'LogicalAnd': return 'logicalAnd';
    case 'LogicalOr': return 'logicalOr';
    case 'BitwiseAnd': return 'bitwiseAnd';
    default: return null;
  }
}

/** Invoke the selected operation through its individual generic signature. */
function executeBinaryLogical(
    binary: BinaryLogical, ops: typeof tfOps, a: Tensor, b: Tensor): Tensor {
  switch (binary) {
    case 'equal': return ops.equal(a, b);
    case 'notEqual': return ops.notEqual(a, b);
    case 'greater': return ops.greater(a, b);
    case 'greaterEqual': return ops.greaterEqual(a, b);
    case 'less': return ops.less(a, b);
    case 'lessEqual': return ops.lessEqual(a, b);
    case 'logicalAnd': return ops.logicalAnd(a, b);
    case 'logicalOr': return ops.logicalOr(a, b);
    case 'bitwiseAnd': return ops.bitwiseAnd(a, b);
  }
}
