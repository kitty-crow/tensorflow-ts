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
import {scalar} from '@tensorflow/tfjs-core';
// tslint:disable-next-line: no-imports-from-dist
import * as tfOps from '@tensorflow/tfjs-core/dist/ops/ops_for_converter';

import {ExecutionContext} from '../../executor/execution_context';
import * as basic_math from '../op_list/basic_math';
import {Node} from '../types';

import {executeOp} from './basic_math_executor';
import {createNumberAttr, createNumberAttrFromIndex, createTensorAttr, uncapitalize, validateParam} from './test_helper';

/** Spy only on the operations exercised by this suite, keeping their signatures. */
function createOperationSpies() {
  const ops: typeof tfOps = {
    ...tfOps
  };
  return {
    ops,
    spies: {
      abs: spyOn(ops, 'abs').and.callThrough(),
      acos: spyOn(ops, 'acos').and.callThrough(),
      acosh: spyOn(ops, 'acosh').and.callThrough(),
      asin: spyOn(ops, 'asin').and.callThrough(),
      asinh: spyOn(ops, 'asinh').and.callThrough(),
      atan: spyOn(ops, 'atan').and.callThrough(),
      atan2: spyOn(ops, 'atan2').and.callThrough(),
      atanh: spyOn(ops, 'atanh').and.callThrough(),
      ceil: spyOn(ops, 'ceil').and.callThrough(),
      clipByValue: spyOn(ops, 'clipByValue').and.callThrough(),
      complex: spyOn(ops, 'complex').and.callThrough(),
      cos: spyOn(ops, 'cos').and.callThrough(),
      cosh: spyOn(ops, 'cosh').and.callThrough(),
      elu: spyOn(ops, 'elu').and.callThrough(),
      erf: spyOn(ops, 'erf').and.callThrough(),
      exp: spyOn(ops, 'exp').and.callThrough(),
      expm1: spyOn(ops, 'expm1').and.callThrough(),
      floor: spyOn(ops, 'floor').and.callThrough(),
      imag: spyOn(ops, 'imag').and.callThrough(),
      isFinite: spyOn(ops, 'isFinite').and.callThrough(),
      isInf: spyOn(ops, 'isInf').and.callThrough(),
      isNaN: spyOn(ops, 'isNaN').and.callThrough(),
      leakyRelu: spyOn(ops, 'leakyRelu').and.callThrough(),
      log: spyOn(ops, 'log').and.callThrough(),
      log1p: spyOn(ops, 'log1p').and.callThrough(),
      neg: spyOn(ops, 'neg').and.callThrough(),
      prelu: spyOn(ops, 'prelu').and.callThrough(),
      real: spyOn(ops, 'real').and.callThrough(),
      reciprocal: spyOn(ops, 'reciprocal').and.callThrough(),
      relu: spyOn(ops, 'relu').and.callThrough(),
      relu6: spyOn(ops, 'relu6').and.callThrough(),
      round: spyOn(ops, 'round').and.callThrough(),
      rsqrt: spyOn(ops, 'rsqrt').and.callThrough(),
      selu: spyOn(ops, 'selu').and.callThrough(),
      sigmoid: spyOn(ops, 'sigmoid').and.callThrough(),
      sign: spyOn(ops, 'sign').and.callThrough(),
      sin: spyOn(ops, 'sin').and.callThrough(),
      sinh: spyOn(ops, 'sinh').and.callThrough(),
      softplus: spyOn(ops, 'softplus').and.callThrough(),
      sqrt: spyOn(ops, 'sqrt').and.callThrough(),
      square: spyOn(ops, 'square').and.callThrough(),
      tan: spyOn(ops, 'tan').and.callThrough(),
      tanh: spyOn(ops, 'tanh').and.callThrough()
    }
  };
}

describe('basic math', () => {
  let node: Node;
  const input1 = [scalar(1)] satisfies [ReturnType<typeof scalar>];
  const context = new ExecutionContext({}, {}, {});

  beforeEach(() => {
    node = {
      name: 'test',
      op: '',
      category: 'basic_math',
      inputNames: ['input1'],
      inputs: [],
      inputParams: {x: createTensorAttr(0)},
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
      'Abs',      'Acos',  'Asin',    'Atan',  'Ceil',  'Cos',   'Cosh',
      'Elu',      'Exp',   'Floor',   'Log',   'Imag',  'Neg',   'Real',
      'Relu',     'Selu',  'Sigmoid', 'Sin',   'Sinh',  'Sqrt',  'Square',
      'Tanh',     'Tan',   'Sign',    'Round', 'Expm1', 'Log1p', 'Reciprocal',
      'Softplus', 'Asinh', 'Acosh',   'Atanh', 'Erf'
    ] as const )
        .forEach(op => {
          it('should call tfOps.' + op, () => {
            node.op = op;
            spyOps[uncapitalize(op)].and.returnValue(input1[0]);
            executeOp(node, {input1}, context, spyOpsAsTfOps);

            expect(spyOps[uncapitalize(op)]).toHaveBeenCalledWith(input1[0]);
          });
          it('should match op def', () => {
            node.op = op;

            expect(validateParam(node, basic_math.json)).toBeTruthy();
          });
        });
    describe('Relu6', () => {
      it('should call tfOps.relu6', () => {
        node.op = 'Relu6';

        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.relu6).toHaveBeenCalledWith(input1[0]);
      });
      it('should match op def', () => {
        node.op = 'Relu6';

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('ClipByValue', () => {
      it('should call tfOps.clipByValue', () => {
        node.op = 'ClipByValue';
        node.inputNames = ['input1', 'input2', 'input3'];
        node.inputParams['clipValueMin'] = createNumberAttrFromIndex(1);
        node.inputParams['clipValueMax'] = createNumberAttrFromIndex(2);
        const input2 = [tfOps.scalar(2)] satisfies [ReturnType<typeof tfOps.scalar>];
        const input3 = [tfOps.scalar(3)];
        executeOp(node, {input1, input2, input3}, context, spyOpsAsTfOps);

        expect(spyOps.clipByValue).toHaveBeenCalledWith(input1[0], 2, 3);
      });
      it('should match op def', () => {
        node.op = 'ClipByValue';
        node.inputParams['clipValueMin'] = createNumberAttrFromIndex(1);
        node.inputParams['clipValueMax'] = createNumberAttrFromIndex(2);

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('Rsqrt', () => {
      it('should call tfOps.rsqrt', () => {
        const input1 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        node.op = 'Rsqrt';
        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.rsqrt).toHaveBeenCalledWith(input1[0]);
      });
      it('should match op def', () => {
        node.op = 'Rsqrt';

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('LeakyRelu', () => {
      it('should call tfOps.leakyRelu', () => {
        node.op = 'LeakyRelu';
        node.attrParams['alpha'] = createNumberAttr(1);
        node.inputNames = ['input1'];
        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.leakyRelu).toHaveBeenCalledWith(input1[0], 1);
      });
      it('should match op def', () => {
        node.op = 'LeakyRelu';
        node.attrParams['alpha'] = createNumberAttr(1);
        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('Prelu', () => {
      it('should call tfOps.Prelu', () => {
        node.op = 'Prelu';
        node.inputParams['x'] = createTensorAttr(0);
        node.inputParams['alpha'] = createTensorAttr(1);
        node.inputNames = ['input1', 'input2'];
        const input2 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

        expect(spyOps.prelu).toHaveBeenCalledWith(input1[0], input2[0]);
      });
      it('should match op def', () => {
        node.op = 'Prelu';
        node.inputParams['x'] = createTensorAttr(0);
        node.inputParams['alpha'] = createTensorAttr(1);
        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('Atan2', () => {
      it('should call tfOps.atan2', () => {
        node.op = 'Atan2';
        node.inputParams['y'] = createTensorAttr(1);
        node.inputNames = ['input1', 'input2'];
        const input2 = [tfOps.scalar(2)] satisfies [ReturnType<typeof tfOps.scalar>];
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

        expect(spyOps.atan2).toHaveBeenCalledWith(input1[0], input2[0]);
      });
      it('should match op def', () => {
        node.op = 'Atan2';
        node.inputParams['y'] = createTensorAttr(1);

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('ComplexAbs', () => {
      it('should call tfOps.abs', () => {
        node.op = 'ComplexAbs';
        node.inputNames = ['input1'];
        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.abs).toHaveBeenCalledWith(input1[0]);
      });
      it('should match op def', () => {
        node.op = 'ComplexAbs';

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('Complex', () => {
      it('should call tfOps.complex', () => {
        node.op = 'Complex';
        node.inputParams = {
          real: createTensorAttr(0),
          imag: createTensorAttr(1)
        };
        const input2 = [tfOps.scalar(2)] satisfies [ReturnType<typeof tfOps.scalar>];
        node.inputNames = ['input1', 'input2'];
        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);

        expect(spyOps.complex).toHaveBeenCalledWith(input1[0], input2[0]);
      });
      it('should match op def', () => {
        node.op = 'Complex';
        node.inputParams = {
          real: createTensorAttr(0),
          imag: createTensorAttr(1)
        };

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('IsNan', () => {
      it('should call tfOps.isNaN', () => {
        node.op = 'IsNan';

        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.isNaN).toHaveBeenCalledWith(input1[0]);
      });
      it('should match op def', () => {
        node.op = 'IsNan';

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('IsInf', () => {
      it('should call tfOps.isInf', () => {
        node.op = 'IsInf';

        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.isInf).toHaveBeenCalledWith(input1[0]);
      });
      it('should match op def', () => {
        node.op = 'IsInf';

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
    describe('IsFinite', () => {
      it('should call tfOps.isFinite', () => {
        node.op = 'IsFinite';

        executeOp(node, {input1}, context, spyOpsAsTfOps);

        expect(spyOps.isFinite).toHaveBeenCalledWith(input1[0]);
      });
      it('should match op def', () => {
        node.op = 'IsFinite';

        expect(validateParam(node, basic_math.json)).toBeTruthy();
      });
    });
  });
});
