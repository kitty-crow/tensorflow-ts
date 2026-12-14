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
import {memory, Tensor} from '@tensorflow/tfjs-core';
// tslint:disable-next-line: no-imports-from-dist
import * as tfOps from '@tensorflow/tfjs-core/dist/ops/ops_for_converter';

import {ExecutionContext} from '../../executor/execution_context';
import {ResourceManager} from '../../executor/resource_manager';
import * as dynamic from '../op_list/dynamic';
import {Node} from '../types';

import {executeOp} from './dynamic_executor';
import {createBoolAttr, createNumberAttrFromIndex, createTensorAttr, validateParam} from './test_helper';

/** Keep the dispatch spies tied to the concrete operation signatures. */
function createOperationSpies() {
  const ops: typeof tfOps = {
    ...tfOps,
    image: {...tfOps.image}
  };
  return {
    ops,
    spies: {
      setdiff1dAsync: spyOn(ops, 'setdiff1dAsync').and.callThrough(),
      whereAsync: spyOn(ops, 'whereAsync').and.callThrough(),
      image: {
        nonMaxSuppressionAsync: spyOn(ops.image, 'nonMaxSuppressionAsync').and.callThrough(),
        nonMaxSuppressionPaddedAsync: spyOn(ops.image, 'nonMaxSuppressionPaddedAsync').and.callThrough(),
        nonMaxSuppressionWithScoreAsync: spyOn(ops.image, 'nonMaxSuppressionWithScoreAsync').and.callThrough()
      }
    }
  };
}

describe('dynamic', () => {
  let node: Node;
  const input1 = [tfOps.tensor2d([0, 0, 1, 1], [1, 4])] satisfies [ReturnType<typeof tfOps.tensor2d>];
  const context = new ExecutionContext({}, {}, {});
  const resourceManager = new ResourceManager();
  let spyOps: ReturnType<typeof createOperationSpies>['spies'];
  let spyOpsAsTfOps: typeof tfOps;

  beforeEach(() => {
    ({ops: spyOpsAsTfOps, spies: spyOps} = createOperationSpies());
    node = {
      name: 'input1',
      op: '',
      category: 'dynamic',
      inputNames: ['input1'],
      inputs: [],
      inputParams: {},
      attrParams: {},
      children: []
    };
  });

  describe('executeOp', () => {
    describe('NonMaxSuppressionV2', () => {
      it('should return input', () => {
        node.op = 'NonMaxSuppressionV2';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.inputNames = ['input1', 'input2', 'input3', 'input4', 'input5'];
        const input2 = [tfOps.tensor1d([1])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const input3 = [tfOps.tensor1d([1])];
        const input4 = [tfOps.tensor1d([1])];
        const input5 = [tfOps.tensor1d([1])];
        spyOps.image.nonMaxSuppressionAsync.and.returnValue(Promise.resolve(input2[0]));

        const result = executeOp(
            node, {input1, input2, input3, input4, input5}, context, resourceManager,
            spyOpsAsTfOps);
        expect(spyOps.image.nonMaxSuppressionAsync)
            .toHaveBeenCalledWith(input1[0], input2[0], 1, 1, 1);
        expect(result instanceof Promise).toBeTruthy();
      });
      it('should match json def', () => {
        node.op = 'NonMaxSuppressionV2';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.inputNames = ['input1', 'input2', 'input3', 'input4', 'input5'];

        expect(validateParam(node, dynamic.json, 'NonMaxSuppressionV3'))
            .toBeTruthy();
      });
    });
    describe('NonMaxSuppressionV3', () => {
      it('should return input', () => {
        node.op = 'NonMaxSuppressionV3';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.inputNames = ['input1', 'input2', 'input3', 'input4', 'input5'];
        const input2 = [tfOps.tensor1d([1])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const input3 = [tfOps.tensor1d([1])];
        const input4 = [tfOps.tensor1d([1])];
        const input5 = [tfOps.tensor1d([1])];
        spyOps.image.nonMaxSuppressionAsync.and.returnValue(Promise.resolve(input2[0]));

        const result = executeOp(
            node, {input1, input2, input3, input4, input5}, context, resourceManager,
            spyOpsAsTfOps);
        expect(spyOps.image.nonMaxSuppressionAsync)
            .toHaveBeenCalledWith(input1[0], input2[0], 1, 1, 1);
        expect(result instanceof Promise).toBeTruthy();
      });
      it('should match json def', () => {
        node.op = 'NonMaxSuppressionV3';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.inputNames = ['input1', 'input2', 'input3', 'input4', 'input5'];

        expect(validateParam(node, dynamic.json, 'NonMaxSuppressionV3'))
            .toBeTruthy();
      });
    });

    describe('NonMaxSuppressionV4', () => {
      it('should return input', () => {
        node.op = 'NonMaxSuppressionV4';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.attrParams['padToMaxOutputSize'] = createBoolAttr(true);
        node.inputNames = ['input1', 'input2', 'input3', 'input4', 'input5'];
        const input2 = [tfOps.tensor1d([1])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const input3 = [tfOps.tensor1d([1])];
        const input4 = [tfOps.tensor1d([1])];
        const input5 = [tfOps.tensor1d([1])];

        spyOps.image.nonMaxSuppressionPaddedAsync.and.returnValue(Promise.resolve({selectedIndices: input2[0], validOutputs: input2[0]}));

        const result = executeOp(
            node, {input1, input2, input3, input4, input5}, context, resourceManager,
            spyOpsAsTfOps);
        expect(spyOps.image.nonMaxSuppressionPaddedAsync)
            .toHaveBeenCalledWith(input1[0], input2[0], 1, 1, 1, true);
        expect(result instanceof Promise).toBeTruthy();
      });
      it('should match json def', () => {
        node.op = 'NonMaxSuppressionV4';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.attrParams['padToMaxOutputSize'] = createBoolAttr(true);
        node.inputNames = ['input1', 'input2', 'input3', 'input4', 'input5'];

        expect(validateParam(node, dynamic.json, 'NonMaxSuppressionV4'))
            .toBeTruthy();
      });
    });

    describe('NonMaxSuppressionV5', () => {
      it('should return input', () => {
        node.op = 'NonMaxSuppressionV5';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.inputParams['softNmsSigma'] = createNumberAttrFromIndex(5);
        node.inputNames =
            ['input1', 'input2', 'input3', 'input4', 'input5', 'input6'];
        const input2 = [tfOps.tensor1d([1])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const input3 = [tfOps.tensor1d([1])];
        const input4 = [tfOps.tensor1d([1])];
        const input5 = [tfOps.tensor1d([1])];
        const input6 = [tfOps.tensor1d([1])];
        spyOps.image.nonMaxSuppressionWithScoreAsync.and.returnValue(Promise.resolve({selectedIndices: input2[0], selectedScores: input2[0]}));
        const result = executeOp(
            node, {input1, input2, input3, input4, input5, input6}, context,
            // CG305: The absent optional resource manager is required to exercise the existing spy dispatch.
            //@cg-expect-error
            undefined, spyOpsAsTfOps);
        expect(spyOps.image.nonMaxSuppressionWithScoreAsync)
            .toHaveBeenCalledWith(input1[0], input2[0], 1, 1, 1, 1);
        expect(result instanceof Promise).toBeTruthy();
      });
      it('should match json def', () => {
        node.op = 'NonMaxSuppressionV5';
        node.inputParams['boxes'] = createTensorAttr(0);
        node.inputParams['scores'] = createTensorAttr(1);
        node.inputParams['maxOutputSize'] = createNumberAttrFromIndex(2);
        node.inputParams['iouThreshold'] = createNumberAttrFromIndex(3);
        node.inputParams['scoreThreshold'] = createNumberAttrFromIndex(4);
        node.inputParams['softNmsSigma'] = createNumberAttrFromIndex(5);
        node.inputNames =
            ['input1', 'input2', 'input3', 'input4', 'input5', 'input6'];

        expect(validateParam(node, dynamic.json, 'NonMaxSuppressionV5'))
            .toBeTruthy();
      });
    });

    describe('Where', () => {
      it('should call tfOps.whereAsync', async () => {
        node.op = 'Where';
        node.inputParams = {'condition': createTensorAttr(0)};
        const input1 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        // spyOn(tfOps, 'whereAsync');

        const result =
            executeOp(node, {input1}, context, resourceManager, spyOpsAsTfOps);
        const [condition] = spyOps.whereAsync.calls.mostRecent().args;
        if (!(condition instanceof Tensor)) {
          throw new Error('Expected whereAsync to receive a tensor.');
        }
        expect(condition.dtype)
            .toEqual('bool');
        expect(condition.arraySync())
            .toEqual(1);
        expect(result instanceof Promise).toBeTruthy();
        const outputs = await result;
        outputs.forEach(output => output.dispose());
      });
      it('should match json def', () => {
        node.op = 'Where';
        node.inputParams = {'condition': createTensorAttr(0)};

        expect(validateParam(node, dynamic.json)).toBeTruthy();
      });
      it('should not have memory leak', async () => {
        node.op = 'Where';
        node.inputParams = {'condition': createTensorAttr(0)};
        const input1 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];

        const prevCount = memory().numTensors;
        await executeOp(node, {input1}, context);
        const afterCount = memory().numTensors;
        expect(afterCount).toEqual(prevCount + 1);
      });
    });

    describe('ListDiff', () => {
      it('should call tfOps.setdiff1dAsync', async () => {
        node.op = 'ListDiff';
        node.inputNames = ['input1', 'input2'];
        node.inputParams = {'x': createTensorAttr(0), 'y': createTensorAttr(1)};
        const input1 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        const input2 = [tfOps.scalar(1)] satisfies [ReturnType<typeof tfOps.scalar>];
        spyOps.setdiff1dAsync.and.returnValue(Promise.resolve([input1[0], input2[0]]));

        const result = executeOp(
            node, {input1, input2}, context, resourceManager, spyOpsAsTfOps);
        expect(spyOps.setdiff1dAsync)
            .toHaveBeenCalledWith(input1[0], input2[0]);
        expect(result instanceof Promise).toBeTruthy();
      });
      it('should match json def', () => {
        node.op = 'ListDiff';
        node.inputNames = ['input1', 'input2'];
        node.inputParams = {'x': createTensorAttr(0), 'y': createTensorAttr(1)};

        expect(validateParam(node, dynamic.json)).toBeTruthy();
      });
    });
  });
});
