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
import * as image from '../op_list/image';
import {Node} from '../types';

import {executeOp} from './image_executor';
import {createBoolAttr, createNumberAttr, createNumberAttrFromIndex, createNumericArrayAttrFromIndex, createStrAttr, createTensorAttr, validateParam} from './test_helper';

/** Keep the dispatch spies tied to the concrete operation signatures. */
function createOperationSpies() {
  const ops: typeof tfOps = {
    ...tfOps,
    image: {...tfOps.image}
  };
  return {
    ops,
    spies: {
      image: {
        cropAndResize: spyOn(ops.image, 'cropAndResize').and.callThrough(),
        resizeBilinear: spyOn(ops.image, 'resizeBilinear').and.callThrough(),
        resizeNearestNeighbor: spyOn(ops.image, 'resizeNearestNeighbor').and.callThrough(),
        transform: spyOn(ops.image, 'transform').and.callThrough()
      }
    }
  };
}

describe('image', () => {
  let node: Node;
  const input1 = [tfOps.tensor4d([1], [1, 1, 1, 1])] satisfies [ReturnType<typeof tfOps.tensor4d>];
  const context = new ExecutionContext({}, {}, {});
  let spyOps: ReturnType<typeof createOperationSpies>['spies'];
  let spyOpsAsTfOps: typeof tfOps;

  beforeEach(() => {
    ({ops: spyOpsAsTfOps, spies: spyOps} = createOperationSpies());
    node = {
      name: 'input1',
      op: '',
      category: 'image',
      inputNames: ['input1'],
      inputs: [],
      inputParams: {},
      attrParams: {},
      children: []
    };
  });

  describe('executeOp', () => {
    describe('ResizeBilinear', () => {
      it('should return input', () => {
        node.op = 'ResizeBilinear';
        node.inputParams['images'] = createTensorAttr(0);
        node.inputParams['size'] = createNumericArrayAttrFromIndex(1);
        node.attrParams['alignCorners'] = createBoolAttr(true);
        node.attrParams['halfPixelCenters'] = createBoolAttr(true);
        node.inputNames = ['input1', 'input2'];
        const input2 = [tfOps.tensor1d([1, 2])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const output = tfOps.tensor4d([0], [1, 1, 1, 1]);
        spyOps.image.resizeBilinear.and.returnValue(output);

        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);
        expect(spyOps.image.resizeBilinear)
            .toHaveBeenCalledWith(input1[0], [1, 2], true, true);
        output.dispose();
      });
      it('should match json def', () => {
        node.op = 'ResizeBilinear';
        node.inputParams['images'] = createTensorAttr(0);
        node.inputParams['size'] = createNumericArrayAttrFromIndex(1);
        node.attrParams['alignCorners'] = createBoolAttr(true);
        node.attrParams['halfPixelCenters'] = createBoolAttr(true);

        expect(validateParam(node, image.json)).toBeTruthy();
      });
    });
    describe('ResizeNearestNeighbor', () => {
      it('should return input', () => {
        node.op = 'ResizeNearestNeighbor';
        node.inputParams['images'] = createTensorAttr(0);
        node.inputParams['size'] = createNumericArrayAttrFromIndex(1);
        node.attrParams['alignCorners'] = createBoolAttr(true);
        node.attrParams['halfPixelCenters'] = createBoolAttr(true);
        node.inputNames = ['input1', 'input2'];
        const input2 = [tfOps.tensor1d([1, 2])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const output = tfOps.tensor4d([0], [1, 1, 1, 1]);
        spyOps.image.resizeNearestNeighbor.and.returnValue(output);

        executeOp(node, {input1, input2}, context, spyOpsAsTfOps);
        expect(spyOps.image.resizeNearestNeighbor)
            .toHaveBeenCalledWith(input1[0], [1, 2], true, true);
        output.dispose();
      });
      it('should match json def', () => {
        node.op = 'ResizeNearestNeighbor';
        node.inputParams['images'] = createTensorAttr(0);
        node.inputParams['size'] = createNumericArrayAttrFromIndex(1);
        node.attrParams['alignCorners'] = createBoolAttr(true);
        node.attrParams['halfPixelCenters'] = createBoolAttr(true);

        expect(validateParam(node, image.json)).toBeTruthy();
      });
    });
    describe('CropAndResize', () => {
      it('should return input', () => {
        node.op = 'CropAndResize';
        node.inputParams['image'] = createTensorAttr(0);
        node.inputParams['boxes'] = createTensorAttr(1);
        node.inputParams['boxInd'] = createTensorAttr(2);
        node.inputParams['cropSize'] = createNumericArrayAttrFromIndex(3);
        node.attrParams['method'] = createStrAttr('bilinear');
        node.attrParams['extrapolationValue'] = createNumberAttr(0.5);
        node.inputNames = ['input1', 'input2', 'input3', 'input4'];

        const output = tfOps.tensor4d([0], [1, 1, 1, 1]);
        spyOps.image.cropAndResize.and.returnValue(output);
        const input2 = [tfOps.tensor2d([0, 0, 1, 1], [1, 4])] satisfies [ReturnType<typeof tfOps.tensor2d>];
        const input3 = [tfOps.tensor1d([3])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const input4 = [tfOps.tensor1d([4, 5])];

        executeOp(node, {input1, input2, input3, input4}, context,
                  spyOpsAsTfOps);
        expect(spyOps.image.cropAndResize)
            .toHaveBeenCalledWith(
                input1[0], input2[0], input3[0], [4, 5], 'bilinear', 0.5);
        output.dispose();
      });

      it('should match json def', () => {
        node.op = 'CropAndResize';
        node.inputParams['image'] = createTensorAttr(0);
        node.inputParams['boxes'] = createTensorAttr(1);
        node.inputParams['boxInd'] = createTensorAttr(2);
        node.inputParams['cropSize'] = createNumericArrayAttrFromIndex(3);
        node.attrParams['method'] = createStrAttr('bilinear');
        node.attrParams['extrapolationValue'] = createNumberAttr(0.5);
        node.inputNames = ['input1', 'input2', 'input3', 'input4'];

        expect(validateParam(node, image.json)).toBeTruthy();
      });
    });
    describe('ImageProjectiveTransformV3', () => {
      it('should return input', () => {
        node.op = 'ImageProjectiveTransformV3';
        node.inputParams['images'] = createTensorAttr(0);
        node.inputParams['transforms'] = createTensorAttr(1);
        node.inputParams['outputShape'] = createNumericArrayAttrFromIndex(2);
        node.inputParams['fillValue'] = createNumberAttrFromIndex(3);
        node.attrParams['interpolation'] = createStrAttr('bilinear');
        node.attrParams['fillMode'] = createStrAttr('constant');
        node.inputNames = ['input1', 'input2', 'input3', 'input4'];

        const input1 = [tfOps.tensor4d([1], [1, 1, 1, 1])] satisfies [ReturnType<typeof tfOps.tensor4d>];
        const input2 = [tfOps.tensor2d([1, 2, 3, 4, 5, 6, 7, 8], [1, 8])] satisfies [ReturnType<typeof tfOps.tensor2d>];
        const input3 = [tfOps.tensor1d([4, 5])] satisfies [ReturnType<typeof tfOps.tensor1d>];
        const input4 = [tfOps.scalar(3)];

        executeOp(node, {input1, input2, input3, input4}, context,
                  spyOpsAsTfOps);
        expect(spyOps.image.transform)
            .toHaveBeenCalledWith(
                input1[0], input2[0], 'bilinear', 'constant', 3, [4, 5]);
      });

      it('should match json def', () => {
        node.op = 'ImageProjectiveTransformV3';
        node.inputParams['images'] = createTensorAttr(0);
        node.inputParams['transforms'] = createTensorAttr(1);
        node.inputParams['outputShape'] = createNumericArrayAttrFromIndex(2);
        node.inputParams['fillValue'] = createNumberAttrFromIndex(3);
        node.attrParams['interpolation'] = createStrAttr('bilinear');
        node.attrParams['fillMode'] = createStrAttr('constant');
        node.inputNames = ['input1', 'input2', 'input3', 'input4'];

        expect(validateParam(node, image.json)).toBeTruthy();
      });
    });
  });
});
