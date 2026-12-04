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

import {Tensor, test_util} from '@tensorflow/tfjs-core';
// tslint:disable-next-line: no-imports-from-dist
import * as tfOps from '@tensorflow/tfjs-core/dist/ops/ops_for_converter';

import {ExecutionContext} from '../../executor/execution_context';
import * as matrices from '../op_list/matrices';
import {Node} from '../types';

import {executeOp} from './matrices_executor';

// Register the related fused convolution dispatch specs in isolated CI runs.
import './convolution_executor_test';
import {createBoolAttr, createNumberAttr, defaultFusedDispatchFields, createNumericArrayAttr, createStrArrayAttr, createStrAttr, createTensorAttr, createTensorsAttr, validateParam} from './test_helper';

/** Spy only on the operations exercised by this suite, keeping their signatures. */
function createOperationSpies() {
  const ops: typeof tfOps = {
    ...tfOps,
    fused: {...tfOps.fused},
    linalg: {...tfOps.linalg}
  };
  return {
    ops,
    spies: {
      einsum: spyOn(ops, 'einsum').and.callThrough(),
      matMul: spyOn(ops, 'matMul').and.callThrough(),
      transpose: spyOn(ops, 'transpose').and.callThrough(),
      fused: {
        matMul: spyOn(ops.fused, 'matMul').and.callThrough()
      },
      linalg: {
        bandPart: spyOn(ops.linalg, 'bandPart').and.callThrough()
      }
    }
  };
}

describe('matrices', () => {
  let node: Node;
  const input1 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
  const input2 = [tfOps.scalar(2)] satisfies [ReturnType<typeof tfOps.scalar>];
  const context = new ExecutionContext({}, {}, {});
  let spyOps: ReturnType<typeof createOperationSpies>['spies'];
  let spyOpsAsTfOps: typeof tfOps;

  beforeEach(() => {
    ({ops: spyOpsAsTfOps, spies: spyOps} = createOperationSpies());
    node = {
      name: 'test',
      op: '',
      category: 'matrices',
      inputNames: ['input1', 'input2'],
      inputs: [],
      inputParams: {a: createTensorAttr(0), b: createTensorAttr(1)},
      attrParams: {},
      children: []
    };
  });

  describe('executeOp', () => {
    describe('MatMul', () => {
      it('should call tfOps.matMul', () => {
        node.op = 'MatMul';
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        spyOps.matMul.and.returnValue(input1[0]);
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

        expect(spyOps.matMul)
            .toHaveBeenCalledWith(input1[0], input2[0], true, false);
      });
    });
    describe('_FusedMatMul', () => {
      it('should call tfOps.fused.matMul', () => {
        node.op = '_FusedMatMul';
        node.inputParams['args'] = createTensorsAttr(2, 0);
        node.attrParams['fusedOps'] = createStrArrayAttr(['biasadd', 'relu']);
        node.attrParams['numArgs'] = createNumberAttr(1);
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        const input3 = [tfOps.scalar(3.0)] satisfies [ReturnType<typeof tfOps.scalar>];
        node.inputNames = ['input1', 'input2', 'input3'];
        spyOps.fused.matMul.and.returnValue(input1[0]);
        executeOp(node, {input1, input2, input3}, context, spyOpsAsTfOps);

        expect(spyOps.fused.matMul).toHaveBeenCalledWith({
          ...defaultFusedDispatchFields,
          a: input1[0],
          b: input2[0],
          transposeA: true,
          transposeB: false,
          bias: input3[0],
          activation: 'relu',
        });
      });
      it('should call tfOps.fused.matMul - prelu activation', () => {
        node.op = '_FusedMatMul';
        node.inputParams['args'] = createTensorsAttr(2, 0);
        node.attrParams['fusedOps'] = createStrArrayAttr(['biasadd', 'prelu']);
        node.attrParams['numArgs'] = createNumberAttr(2);
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        const input3 = [tfOps.scalar(3.0)] satisfies [ReturnType<typeof tfOps.scalar>];
        const input4 = [tfOps.scalar(4.0)] satisfies [ReturnType<typeof tfOps.scalar>];
        node.inputNames = ['input1', 'input2', 'input3', 'input4'];
        spyOps.fused.matMul.and.returnValue(input1[0]);
        executeOp(
            node, {input1, input2, input3, input4}, context, spyOpsAsTfOps);

        expect(spyOps.fused.matMul).toHaveBeenCalledWith({
          ...defaultFusedDispatchFields,
          a: input1[0],
          b: input2[0],
          transposeA: true,
          transposeB: false,
          bias: input3[0],
          activation: 'prelu',
          preluActivationWeights: input4[0],
        });
      });
      it('should call tfOps.fused.matMul - leakyrelu activation', () => {
        node.op = '_FusedMatMul';
        node.inputParams['args'] = createTensorsAttr(2, 0);
        node.attrParams['fusedOps'] =
            createStrArrayAttr(['biasadd', 'leakyrelu']);
        node.attrParams['numArgs'] = createNumberAttr(1);
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        node.attrParams.leakyreluAlpha = createNumberAttr(0.3);
        const input3 = [tfOps.scalar(3.0)] satisfies [ReturnType<typeof tfOps.scalar>];
        node.inputNames = ['input1', 'input2', 'input3'];
        spyOps.fused.matMul.and.returnValue(input1[0]);
        executeOp(node, {input1, input2, input3}, context, spyOpsAsTfOps);

        expect(spyOps.fused.matMul).toHaveBeenCalledWith({
          ...defaultFusedDispatchFields,
          a: input1[0],
          b: input2[0],
          transposeA: true,
          transposeB: false,
          bias: input3[0],
          activation: 'leakyrelu',
          leakyreluAlpha: 0.3
        });
      });
      it('should match json def.', () => {
        node.op = '_FusedMatMul';

        node.attrParams['fusedOps'] =
            createStrArrayAttr(['biasadd', 'leakyrelu']);
        node.attrParams['numArgs'] = createNumberAttr(1);
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        node.attrParams.leakyreluAlpha = createNumberAttr(0.3);

        expect(validateParam(node, matrices.json)).toBeTruthy();
      });
    });
    describe('BatchMatMul', () => {
      it('should call tfOps.matMul', () => {
        node.op = 'BatchMatMul';
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        spyOps.matMul.and.returnValue(input1[0]);
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

        expect(spyOps.matMul)
            .toHaveBeenCalledWith(input1[0], input2[0], true, false);
      });
    });
    describe('BatchMatMulV2', () => {
      it('should call tfOps.matMul', () => {
        node.op = 'BatchMatMulV2';
        node.attrParams.transposeA = createBoolAttr(true);
        node.attrParams.transposeB = createBoolAttr(false);
        spyOps.matMul.and.returnValue(input1[0]);
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

        expect(spyOps.matMul)
            .toHaveBeenCalledWith(input1[0], input2[0], true, false);
      });
    });
    describe('Einsum', () => {
      it('should call tfOps.einsum', () => {
        node.op = 'Einsum';
        node.inputParams = {tensors: createTensorsAttr(0, 0)};
        node.inputNames = ['input1', 'input2'];
        node.attrParams.equation = createStrAttr(',->');
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);
        const res = executeOp(node, {input1, input2}, context) as Tensor[];
        expect(spyOps.einsum).toHaveBeenCalledWith(',->', input1[0], input2[0]);
        expect(test_util.requiredTestElement(res, 0).dtype).toBe('float32');
        expect(test_util.requiredTestElement(res, 0).shape).toEqual([]);
      });
    });
    describe('Transpose', () => {
      it('should call tfOps.transpose', () => {
        node.op = 'Transpose';
        node.inputNames = ['input1', 'input2', 'input3'];
        node.inputParams.x = createTensorAttr(0);
        node.attrParams.perm = createNumericArrayAttr([1, 2]);
        spyOps.transpose.and.returnValue(input1[0]);
        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.transpose).toHaveBeenCalledWith(input1[0], [1, 2]);
      });
    });
    describe('MatrixBandPart', () => {
      it('should call tfOps.linalg.bandPart', () => {
        node.op = 'MatrixBandPart';
        node.inputNames = ['input1', 'input2', 'input3'];
        node.inputParams.a = createTensorAttr(0);
        node.inputParams.numLower = createTensorAttr(1);
        node.inputParams.numUpper = createTensorAttr(2);
        const input3 = [tfOps.scalar(3.0)] satisfies [ReturnType<typeof tfOps.scalar>];
        spyOps.linalg.bandPart.and.returnValue(input1[0]);
        executeOp(node, {input1, input2, input3}, context, spyOpsAsTfOps);

        expect(spyOps.linalg.bandPart)
            .toHaveBeenCalledWith(input1[0], input2[0], input3[0]);
      });
    });
  });
});
