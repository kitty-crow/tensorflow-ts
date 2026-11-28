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
// tslint:disable-next-line: no-imports-from-dist
import * as tfOps from '@tensorflow/tfjs-core/dist/ops/ops_for_converter';

import {ExecutionContext} from '../../executor/execution_context';
import {Node} from '../types';

import {executeOp} from './logical_executor';
import {createTensorAttr, uncapitalize} from './test_helper';

/** Spy only on the operations exercised by this suite, keeping their signatures. */
function createOperationSpies() {
  const ops: typeof tfOps = {
    ...tfOps
  };
  return {
    ops,
    spies: {
      bitwiseAnd: spyOn(ops, 'bitwiseAnd').and.callThrough(),
      equal: spyOn(ops, 'equal').and.callThrough(),
      greater: spyOn(ops, 'greater').and.callThrough(),
      greaterEqual: spyOn(ops, 'greaterEqual').and.callThrough(),
      less: spyOn(ops, 'less').and.callThrough(),
      lessEqual: spyOn(ops, 'lessEqual').and.callThrough(),
      logicalAnd: spyOn(ops, 'logicalAnd').and.callThrough(),
      logicalNot: spyOn(ops, 'logicalNot').and.callThrough(),
      logicalOr: spyOn(ops, 'logicalOr').and.callThrough(),
      notEqual: spyOn(ops, 'notEqual').and.callThrough(),
      where: spyOn(ops, 'where').and.callThrough()
    }
  };
}

describe('logical', () => {
  let node: Node;
  const input1 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
  const input2 = [tfOps.scalar(2)] satisfies [ReturnType<typeof tfOps.scalar>];
  const context = new ExecutionContext({}, {}, {});

  beforeEach(() => {
    node = {
      name: 'test',
      op: '',
      category: 'logical',
      inputNames: ['input1', 'input2'],
      inputs: [],
      inputParams: {a: createTensorAttr(0), b: createTensorAttr(1)},
      attrParams: {},
      children: []
    };
  });

  describe('executeOp', () => {
    let spyOps: ReturnType<typeof createOperationSpies>['spies'];
    let spyOpsAsTfOps: typeof tfOps;

    beforeEach(() => {
      ({ops: spyOpsAsTfOps, spies: spyOps} = createOperationSpies());
    });

    ([
      'Equal', 'NotEqual', 'Greater', 'GreaterEqual', 'Less', 'LessEqual',
      'LogicalAnd', 'LogicalOr', 'BitwiseAnd'
    ] as const )
        .forEach(op => {
          it('should call tfOps.' + op, () => {
            node.op = op;
            spyOps[uncapitalize(op)].and.returnValue(input1[0]);
            executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

            expect(spyOps[uncapitalize(op)])
                .toHaveBeenCalledWith(input1[0], input2[0]);
          });
        });
    describe('LogicalNot', () => {
      it('should call tfOps.logicalNot', () => {
        node.op = 'LogicalNot';
        spyOps.logicalNot.and.returnValue(input1[0]);

        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.logicalNot).toHaveBeenCalledWith(input1[0]);
      });
    });

    describe('Select', () => {
      it('should call tfOps.where', () => {
        node.op = 'Select';
        node.inputNames = ['input1', 'input2', 'input3'];
        node.inputParams.condition = createTensorAttr(2);
        const input3 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        spyOps.where.and.returnValue(input1[0]);
        executeOp(node, {input1, input2, input3}, context, spyOpsAsTfOps);

        expect(spyOps.where)
            .toHaveBeenCalledWith(input3[0], input1[0], input2[0]);
      });
    });

    describe('SelectV2', () => {
      it('should call tfOps.where', () => {
        node.op = 'SelectV2';
        node.inputNames = ['input1', 'input2', 'input3'];
        node.inputParams.condition = createTensorAttr(2);
        const input3 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        spyOps.where.and.returnValue(input1[0]);
        executeOp(node, {input1, input2, input3}, context, spyOpsAsTfOps);

        expect(spyOps.where)
            .toHaveBeenCalledWith(input3[0], input1[0], input2[0]);
      });
    });
  });
});
