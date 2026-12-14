/**
 * @license
 * Copyright 2017 Google LLC. All Rights Reserved.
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

// Standalone shape-inference specs need the standard platform registration.
import * as fixtureChecks from "../test_util";
import '../base_side_effects';
import * as axis from './axis_util';
import {env} from '../environment';
import {inferShape} from '../tensor_util_env';
import {computePool2DInfo, computePool3DInfo} from './conv_util';
import {combineRaggedTensorToTensorShapes, getRaggedRank, RowPartitionType, validateDefaultValueShape} from './ragged_to_dense_util';
import {pixelBytes, pixelGeometry, readCanvasPixels, requireRegisteredPixelArgs, unpackRgbaPixels} from './pixel_util';
import * as complexUtil from '../backends/complex_util';
import {nonMaxSuppressionV3Impl, nonMaxSuppressionV4Impl, nonMaxSuppressionV5Impl} from '../backends/non_max_suppression_impl';
import {binaryInsert, binarySearch} from '../backends/non_max_suppression_util';
import {fingerPrint64, hexToLong} from '../hash_util';
import * as broadcast from './broadcast_util';
import {decodeEinsumEquation, getEinsumComputePath, getEinsumPermutation} from '../backends/einsum_util';
import {TensorInfo} from '../tensor_info';
import * as arrayOps from './array_ops_util';
import {calculateShapes} from './scatter_nd_util';
import {collectGatherOpShapeInfo, computeOutShape} from './segment_util';
import * as concat from './concat_util';
import * as slice from './slice_util';
import {depthToSpaceOutputShape, imageDimensions, matrixDimensions, matMulDimensions, batchMatMulGeometry, permutedShape, unpackShape, requiredKernelEntry, unbatchedShape, batchedImageShape, resizeAxisScale, shaderEntry, expandedShape} from './shape_dimension';

describe('tensor-like shape inference contracts', () => {
  it('uses indexed elements even when array iteration is overridden', () => {
    const environment = env();
    const previous = environment.getBool('TENSORLIKE_CHECK_SHAPE_CONSISTENCY');
    environment.set('TENSORLIKE_CHECK_SHAPE_CONSISTENCY', true);
    try {
      const input = [[1, 2], [3, 4]];
      const unexpected = () => { throw new Error('Unexpected array iteration'); };
      Object.defineProperty(input, 'values', {value: unexpected});
      Object.defineProperty(input, Symbol.iterator, {value: unexpected});
      expect(inferShape(input)).toEqual([2, 2]);
      const sparse = new Array<number>(2);
      sparse[1] = 1;
      expect(inferShape(sparse)).toEqual([2]);
      expect(() => inferShape([[1], ...new Array<number[]>(1)]))
          .toThrowError(/arr\[1\] is a primitive/);
    } finally {
      environment.set('TENSORLIKE_CHECK_SHAPE_CONSISTENCY', previous);
    }
  });
  it('preserves empty and nested shapes with consistency checking enabled', () => {
    const environment = env();
    const previous = environment.getBool('TENSORLIKE_CHECK_SHAPE_CONSISTENCY');
    environment.set('TENSORLIKE_CHECK_SHAPE_CONSISTENCY', true);
    try {
      expect(inferShape([])).toEqual([0]);
      expect(inferShape([[], []])).toEqual([2, 0]);
      expect(inferShape([[1, 2], [3, 4]])).toEqual([2, 2]);
      expect(() => inferShape([[1], [1, 2]])).toThrowError();
    } finally {
      environment.set('TENSORLIKE_CHECK_SHAPE_CONSISTENCY', previous);
    }
  });

  it('keeps typed-array shape inference when dtype is omitted', () => {
    expect(inferShape(new Float32Array([1, 2]))).toEqual([2]);
    expect(inferShape(new Float32Array(0))).toEqual([0]);
  });
});

describe('registered pixel input contracts', () => {
  it('retains actual pixel source and channel values at dispatch', () => {
    const pixels = {width: 1, height: 1, data: new Uint8Array([1, 2, 3, 4])};
    const args = requireRegisteredPixelArgs({pixels}, {numChannels: 3});
    expect(args.inputs.pixels).toBe(pixels);
    expect(args.attrs.numChannels).toBe(3);
    expect(requireRegisteredPixelArgs({pixels}, {numChannels: 0}).attrs.numChannels).toBe(0);
    const canvas = {width: 0, height: 1, getContext: (): null => null};
    expect(requireRegisteredPixelArgs({pixels: canvas}, {numChannels: 4}).inputs.pixels).toBe(canvas);
  });
  it('rejects missing pixel sources, dimensions and channel attributes', () => {
    const pixels = {width: 1, height: 1, data: new Uint8Array(4)};
    expect(() => requireRegisteredPixelArgs({}, {numChannels: 3})).toThrowError(TypeError);
    expect(() => requireRegisteredPixelArgs({pixels: {data: pixels.data}}, {numChannels: 3})).toThrowError(TypeError);
    expect(() => requireRegisteredPixelArgs({pixels}, {})).toThrowError(TypeError);
    expect(() => requireRegisteredPixelArgs({pixels}, {numChannels: '3'})).toThrowError(TypeError);
  });
});

describe('canvas pixel fallback contracts', () => {
  it('reads the requested rectangle from a structural 2D canvas', () => {
    const data = new Uint8ClampedArray([0, 255, 12, 255]);
    const canvas = {
      getContext: (kind: '2d') => {
        expect(kind).toBe('2d');
        return {
          getImageData: (x: number, y: number, w: number, h: number) => {
            expect([x, y, w, h]).toEqual([0, 0, 1, 1]);
            return {data};
          }
        };
      }
    };
    expect(readCanvasPixels(canvas, 1, 1)).toBe(data);
    expect(() => readCanvasPixels({getContext: () => null}, 1, 1))
        .toThrowError('Unable to obtain a 2D canvas context.');
  });

  it('preserves channel order, full RGBA copy and missing-byte zero filling', () => {
    const rgba = new Uint8Array([0, 255, 12, 99, 5, 6, 7, 8]);
    expect(unpackRgbaPixels(rgba, 2, 3))
        .toEqual(new Int32Array([0, 255, 12, 5, 6, 7]));
    expect(unpackRgbaPixels(rgba, 2, 1)).toEqual(new Int32Array([0, 5]));
    expect(unpackRgbaPixels(rgba, 2, 4)).toEqual(new Int32Array(rgba));
    expect(unpackRgbaPixels(new Uint8Array([9]), 1, 3))
        .toEqual(new Int32Array([9, 0, 0]));
    expect(unpackRgbaPixels(rgba, 0, 3)).toEqual(new Int32Array(0));
  });
});

describe('checked shape utility regressions', () => {
  it('interleaves coordinates including zero', () => {
    expect(axis.combineLocations([0, 2], [3, 0], [1, 3]))
        .toEqual([0, 3, 2, 0]);
  });
  it('preserves reduction axis order and zero dimensions', () => {
    expect(axis.computeOutAndReduceShapes([0, 2, 3], [2, 0]))
        .toEqual([[2], [3, 0]]);
    expect(() => axis.computeOutAndReduceShapes([2], [1])).toThrowError();
  });
  it('inverts a permutation without mutating it', () => {
    const permutation = [2, 0, 1, 3];
    expect(axis.getUndoAxesPermutation(permutation)).toEqual([1, 2, 0, 3]);
    expect(permutation).toEqual([2, 0, 1, 3]);
  });
  it('concatenates zero-length dimensions without mutating shapes', () => {
    const shapes = [[0, 3], [2, 3], [4, 3]];
    expect(() => concat.assertParamsConsistent(shapes, 0)).not.toThrow();
    expect(concat.computeOutShape(shapes, 0)).toEqual([6, 3]);
    expect(shapes).toEqual([[0, 3], [2, 3], [4, 3]]);
  });
  it('rejects missing concatenation shapes or dimensions', () => {
    expect(() => concat.computeOutShape([], 0)).toThrowError();
    expect(() => concat.computeOutShape([[2], []], 0)).toThrowError();
    expect(() => concat.assertParamsConsistent([[2, 3], [2, 4]], 0))
        .toThrowError();
  });
  it('preserves the historical broadcast dimension fallback', () => {
    expect(broadcast.getBroadcastDims([0, 1], [3, 4])).toEqual([0, 1]);
    expect(broadcast.getBroadcastDims([1], [0])).toEqual([]);
    expect(broadcast.getBroadcastDims([1, 3], [3])).toEqual([]);
  });
  it('calculates strided shapes and flat offsets', () => {
    expect(slice.computeOutShape([0, 1], [5, 7], [2, 3])).toEqual([3, 2]);
    expect(slice.computeOutShape([4], [0], [-2])).toEqual([2]);
    expect(slice.computeFlatOffset([1, 2, 3], [12, 4])).toBe(23);
    expect(slice.computeFlatOffset([], [])).toBe(1);
  });
  it('preserves contiguous slice detection', () => {
    expect(slice.isSliceContinous([5, 3], [1, 0], [2, 3])).toBe(true);
    expect(slice.isSliceContinous([5, 3], [0, 1], [5, 2])).toBe(false);
    expect(slice.isSliceContinous([], [], [])).toBe(true);
  });
  it('preserves masked reverse slicing and ellipsis expansion', () => {
    const reversed = slice.sliceInfo([4], [0], [0], [-1], 1, 1, 0, 0, 0);
    expect(reversed.finalShape).toEqual([4]);
    expect(reversed.begin).toEqual([3]);
    expect(reversed.end).toEqual([-1]);
    expect(reversed.strides).toEqual([-1]);
    const ellipsis = slice.sliceInfo([2, 3], [0], [0], [1], 0, 0, 1, 0, 0);
    expect(ellipsis.finalShape).toEqual([2, 3]);
    expect(ellipsis.isIdentity).toBe(true);
  });
  it('preserves shrink axes and rejects zero strides', () => {
    const shrink = slice.sliceInfo([2, 3], [1, 0], [0, 3], [1, 1],
        0, 0, 0, 0, 1);
    expect(shrink.finalShape).toEqual([3]);
    expect(shrink.begin).toEqual([1, 0]);
    expect(shrink.end).toEqual([2, 3]);
    expect(() => slice.sliceInfo([4], [0], [4], [0], 0, 0, 0, 0, 0))
        .toThrowError('strides[0] must be non-zero');
  });
  it('rejects missing required slice coordinates', () => {
    expect(() => slice.computeOutShape([0], [], [1])).toThrowError();
    expect(() => slice.computeFlatOffset([1, 2], [])).toThrowError();
  });
});

describe('checked matrix and image dimensions', () => {
  it('reads trailing dimensions, including zero and rectangular matrices', () => {
    expect(matrixDimensions([3, 2, 0])).toEqual([2, 0]);
    expect(matrixDimensions([2, 5])).toEqual([2, 5]);
    expect(() => matrixDimensions([2])).toThrowError();
  });
  it('preserves transpose-aware batch geometry and zero contraction', () => {
    const a = [2, 3, 4];
    const b = [1, 5, 3];
    expect(batchMatMulGeometry(a, b, true, true)).toEqual({
      innerShapeA: 3, innerShapeB: 3, outerShapeA: 4, outerShapeB: 5,
      batchDimA: 2, batchDimB: 1, outShape: [2, 4, 5],
      a3dShape: [2, 3, 4], b3dShape: [1, 5, 3]
    });
    expect(batchMatMulGeometry([2, 0], [0, 4], false, false).outShape)
        .toEqual([2, 4]);
    expect(matMulDimensions([3, 2], [3, 5], true, false)).toEqual({
      innerShapeA: 3, innerShapeB: 3, outerShapeA: 2, outerShapeB: 5
    });
    expect(matMulDimensions([2, 3], [5, 3], false, true)).toEqual({
      innerShapeA: 3, innerShapeB: 3, outerShapeA: 2, outerShapeB: 5
    });
    expect(a).toEqual([2, 3, 4]);
    expect(b).toEqual([1, 5, 3]);
  });
  it('retains GPU broadcast-first error ordering and exact contraction error', () => {
    expect(() => batchMatMulGeometry([2, 3, 4], [3, 5, 6], false, false))
        .toThrowError('Operands could not be broadcast together with shapes 2 and 3.');
    expect(() => batchMatMulGeometry([2, 3], [4, 5], false, false))
        .toThrowError('Error in matMul: inner shapes (3) and (4) of Tensors with shapes 2,3 and 4,5 and transposeA=false and transposeB=false must match.');
    expect(() => batchMatMulGeometry([2], [2, 3], false, false))
        .toThrowError(/Missing dimension/);
  });
  it('preserves image dimensions and rejects missing channels', () => {
    expect(imageDimensions([1, 0, 3, 4])).toEqual([1, 0, 3, 4]);
    expect(() => imageDimensions([1, 2, 3])).toThrowError();
  });
  it('computes depth to space for each layout without changing input', () => {
    const nhwc = [2, 3, 5, 12];
    expect(depthToSpaceOutputShape(nhwc, 2, 'NHWC')).toEqual([2, 6, 10, 3]);
    expect(depthToSpaceOutputShape([2, 12, 3, 5], 2, 'NCHW'))
        .toEqual([2, 3, 6, 10]);
    expect(depthToSpaceOutputShape([0, 3, 5, 12], 2, 'NHWC'))
        .toEqual([0, 6, 10, 3]);
    expect(nhwc).toEqual([2, 3, 5, 12]);
  });
});

describe('checked space, gather and scatter dimensions', () => {
  it('preserves reshape order and zero-sized dimensions', () => {
    expect(arrayOps.getReshaped([4, 0, 3], [2], 2)).toEqual([2, 2, 0, 3]);
    expect(arrayOps.getReshaped([2, 4, 3], [2], 2, false))
        .toEqual([2, 2, 2, 3]);
    expect(arrayOps.getReshapedPermuted([4, 0, 3], [2], 2))
        .toEqual([2, 0, 3]);
    expect(arrayOps.getSliceBeginCoords([[0, 2]], 1)).toEqual([0, 0]);
    expect(arrayOps.getSliceSize([2, 5], [[1, 2]], 1)).toEqual([2, 2]);
    expect(() => arrayOps.getSliceSize([2, 5], [[1]], 1)).toThrowError();
  });
  it('retains zero dimensions in gather and scatter shape metadata', () => {
    const x: TensorInfo = {dataId: {}, shape: [2, 3, 0], dtype: 'float32'};
    const indices: TensorInfo = {dataId: {}, shape: [2, 1], dtype: 'int32'};
    expect(collectGatherOpShapeInfo(x, indices, 1, 1)).toEqual({
      batchSize: 2, sliceSize: 0, outerSize: 1, dimSize: 3,
      outputShape: [2, 1, 0]
    });
    expect(computeOutShape([2, 0, 3], 0, 5)).toEqual([5, 0, 3]);
    expect(calculateShapes(x, indices, [3, 0])).toEqual({
      sliceRank: 1, numUpdates: 2, sliceSize: 0, strides: [1], outputSize: 0
    });
    expect(() => collectGatherOpShapeInfo(x, indices, 3, 0)).toThrowError();
  });
});

describe('checked einsum metadata', () => {
  it('preserves label order, contraction and scalar equations', () => {
    const decoded = decodeEinsumEquation('ij,jk -> ik', 2);
    expect(decoded).toEqual({
      allDims: ['i', 'k', 'j'], summedDims: [2], idDims: [[0, 2], [2, 1]]
    });
    expect(getEinsumPermutation(3, [2, 1])).toEqual({
      permutationIndices: [1, 0], expandDims: [0]
    });
    expect(getEinsumComputePath(decoded.summedDims, decoded.idDims))
        .toEqual({path: [2], steps: [[0, 1], []]});
    expect(decodeEinsumEquation('->', 1)).toEqual({
      allDims: [], summedDims: [], idDims: [[]]
    });
    expect(() => decodeEinsumEquation('ii->i', 1)).toThrowError();
  });
});

describe('fixed-width fingerprint state', () => {
  it('preserves existing reference hashes across multiple 64-byte blocks', () => {
    const bytes = new Uint8Array(132);
    let seed = 10;
    for (let i = 0; i < bytes.length; i++) {
      seed = (seed * 16807) % 2147483647;
      bytes[i] = (seed >> 1) & 255;
    }
    expect(fingerPrint64(bytes, 0)).toEqual(hexToLong('9ae16a3b2f90404f'));
    expect(fingerPrint64(bytes, 67)).toEqual(hexToLong('0ced753b45740875'));
    expect(fingerPrint64(bytes, 132)).toEqual(hexToLong('f2e4c5b6db6c154a'));
  });
});


describe('checked numeric kernel metadata', () => {
  it('interleaves and separates complex components including zero and NaN', () => {
    const real = new Float32Array([0, -2, NaN]);
    const imag = new Float32Array([3, 0, 4]);
    const combined = complexUtil.mergeRealAndImagArrays(real, imag);
    const split = complexUtil.splitRealAndImagArrays(combined);
    expect(split.real).toEqual(real);
    expect(split.imag).toEqual(imag);
    expect(complexUtil.getComplexWithIndex(combined, 1)).toEqual({real: -2, imag: 0});
    expect(complexUtil.complexWithEvenIndex(combined).imag).toEqual(new Float32Array([3, 4]));
    expect(complexUtil.complexWithOddIndex(combined).real).toEqual(new Float32Array([-2]));
    expect(() => complexUtil.getComplexWithIndex(combined, 3)).toThrowError(/Missing numeric entry/);
  });
  it('preserves legacy incomplete-pair extraction semantics', () => {
    const incomplete = new Float32Array([1, 2, 3]);
    expect(complexUtil.splitRealAndImagArrays(incomplete)).toEqual({real: new Float32Array([1]), imag: new Float32Array([2])});
    expect(complexUtil.complexWithOddIndex(incomplete).real).toEqual(new Float32Array());
    expect(complexUtil.complexWithEvenIndex(new Float32Array([1])).imag).toEqual(new Float32Array([NaN]));
  });
  it('keeps tied non-max suppression candidates in original index order', () => {
    const boxes = new Float32Array([0, 0, 1, 1, 0, 0, 1, 1, 3, 3, 4, 4]);
    const scores = new Float32Array([1, 1, 0.5]);
    expect(nonMaxSuppressionV3Impl(boxes, scores, 3, 0.5, 0).selectedIndices).toEqual([0, 2]);
    expect(nonMaxSuppressionV5Impl(boxes, scores, 3, 0.5, 0, 0).selectedIndices).toEqual([0, 2]);
  });
});

describe('shared backend shape transformations', () => {
  it('permutes zero and scalar shapes without mutating the input', () => {
    const shape = [2, 0, 3];
    expect(permutedShape(shape, [2, 0, 1])).toEqual([3, 2, 0]);
    expect(permutedShape([], [])).toEqual([]);
    expect(shape).toEqual([2, 0, 3]);
    expect(() => permutedShape(shape, [0, 1])).toThrowError();
    expect(() => permutedShape(shape, [0, 1, 3])).toThrowError();
  });
  it('retains a zero slice count and rejects an absent unpack axis', () => {
    expect(unpackShape([2, 0, 3], 1)).toEqual({num: 0, outShape: [2, 3]});
    expect(unpackShape([2], 0)).toEqual({num: 2, outShape: []});
    expect(() => unpackShape([2], 1)).toThrowError();
    expect(requiredKernelEntry([0, NaN], 0)).toBe(0);
    expect(Number.isNaN(requiredKernelEntry([0, NaN], 1))).toBe(true);
    expect(() => requiredKernelEntry([], 0)).toThrowError();
  });
});

describe('shared tensor pixel conversion', () => {
  it('preserves grayscale, RGB, RGBA, default alpha and byte rounding', () => {
    expect(pixelGeometry([1, 2])).toEqual([1, 2, 1]);
    expect(pixelGeometry([2, 3, 4])).toEqual([2, 3, 4]);
    expect(pixelBytes(new Float32Array([0, 0.5]), 1, 2, 1, 'float32', 255))
        .toEqual(new Uint8ClampedArray([0, 0, 0, 255, 128, 128, 128, 255]));
    expect(pixelBytes(new Int32Array([0, 12, 255]), 1, 1, 3, 'int32', 127.5))
        .toEqual(new Uint8ClampedArray([0, 12, 255, 128]));
    expect(pixelBytes(new Int32Array([0, 12, 255, 0]), 1, 1, 4, 'int32', 255))
        .toEqual(new Uint8ClampedArray([0, 12, 255, 0]));
  });
  it('preserves empty images and NaN coercion and rejects invalid storage', () => {
    expect(pixelGeometry([0, 2, 3])).toEqual([0, 2, 3]);
    expect(pixelBytes(new Float32Array(0), 0, 2, 3, 'float32', 255))
        .toEqual(new Uint8ClampedArray(0));
    expect(pixelBytes(new Float32Array([NaN]), 1, 1, 1, 'float32', 255))
        .toEqual(new Uint8ClampedArray([0, 0, 0, 255]));
    expect(() => pixelBytes(new Int32Array([256]), 1, 1, 1, 'int32', 255))
        .toThrowError(/range \[0 - 255\]/);
    expect(() => pixelBytes(new Float32Array([-0.1]), 1, 1, 1, 'float32', 255))
        .toThrowError(/range \[0 - 1\]/);
    expect(() => pixelBytes(new Float32Array(0), 1, 1, 1, 'float32', 255))
        .toThrowError(/Missing kernel entry/);
  });
});

describe('inserted batch-axis kernel result geometry', () => {
  it('retains zero dimensions and does not mutate either spatial rank', () => {
    const image = [1, 0, 3, 4];
    const volume = [1, 2, 0, 4, 5];
    const imageShape: [number, number, number] = unbatchedShape(image, 4);
    const volumeShape: [number, number, number, number] =
        unbatchedShape(volume, 5);
    expect(imageShape).toEqual([0, 3, 4]);
    expect(volumeShape).toEqual([2, 0, 4, 5]);
    expect(image).toEqual([1, 0, 3, 4]);
    expect(volume).toEqual([1, 2, 0, 4, 5]);
  });
  it('rejects an unexpected kernel result rank', () => {
    expect(() => unbatchedShape([1, 2, 3], 4)).toThrowError();
    expect(() => unbatchedShape([1, 2, 3, 4, 5], 4)).toThrowError();
    expect(() => unbatchedShape([1, 2, 3, 4], 5)).toThrowError();
  });
  it('rejects missing required spatial entries at either rank', () => {
    const image = [1, 2, 3, 4];
    delete image[2];
    const volume = [1, 2, 3, 4, 5];
    delete volume[4];
    expect(() => unbatchedShape(image, 4)).toThrowError(/Missing dimension at index 2/);
    expect(() => unbatchedShape(volume, 5)).toThrowError(/Missing dimension at index 4/);
  });
});


describe('checked ragged metadata', () => {
  it('retains zero dimensions, unknown dimensions and partition rank', () => {
    expect(combineRaggedTensorToTensorShapes(1, [-1, -1, -1], [4, 0]))
        .toEqual([-1, -1, 0]);
    expect(getRaggedRank([])).toBe(0);
    expect(getRaggedRank([RowPartitionType.FIRST_DIM_SIZE, RowPartitionType.ROW_SPLITS]))
        .toBe(1);
    expect(() => validateDefaultValueShape([1], [4, 0])).not.toThrow();
    expect(() => validateDefaultValueShape([2], [4, 0])).toThrowError();
  });
  it('rejects a missing required ragged dimension', () => {
    const missing = [4, 2];
    delete missing[1];
    expect(() => combineRaggedTensorToTensorShapes(1, [-1, -1, -1], missing))
        .toThrowError(/Missing dimension/);
  });
});

describe('checked image batching dimensions', () => {
  it('inserts a batch axis without mutating the original spatial shape', () => {
    const shape = [0, 3, 4];
    expect(batchedImageShape(shape, 4)).toEqual([1, 0, 3, 4]);
    expect(shape).toEqual([0, 3, 4]);
    expect(batchedImageShape([2, 0, 3, 4], 5)).toEqual([1, 2, 0, 3, 4]);
  });
  it('rejects invalid rank and missing spatial coordinates', () => {
    expect(() => batchedImageShape([2, 3], 4)).toThrowError();
    expect(() => batchedImageShape(new Array<number>(4), 5)).toThrowError();
  });
});

describe('checked elided slice bounds', () => {
  it('inserts full bounds and clamps negative explicit ends', () => {
    expect(slice.startIndicesWithElidedDims(0, 0, 1, [0, 1], [2, 3]))
        .toEqual([0, 1]);
    expect(slice.stopIndicesWithElidedDims(0, 0, 1, [0, -1], [2, 3]))
        .toEqual([2, 2]);
  });
  it('does not require masked bounds but rejects missing explicit bounds', () => {
    expect(slice.startIndicesWithElidedDims(2, 0, 1, [], [2, 3]))
        .toEqual([0, 0]);
    expect(slice.stopIndicesWithElidedDims(2, 0, 1, [], [2, 3]))
        .toEqual([2, 3]);
    expect(() => slice.startIndicesWithElidedDims(0, 0, 1, [], [2, 3]))
        .toThrowError(/Missing dimension/);
    expect(() => slice.stopIndicesWithElidedDims(0, 0, 1, [], [2, 3]))
        .toThrowError(/Missing dimension/);
  });
});

describe('dense axis bound contracts', () => {
  it('retains masked reverse bounds and negative shrink coordinates', () => {
    const reversed = slice.sliceInfo([4], [0], [0], [-1], 1, 1, 0, 0, 0);
    expect(reversed.begin).toEqual([3]);
    expect(reversed.end).toEqual([-1]);
    expect(reversed.finalShape).toEqual([4]);
    const shrunk = slice.sliceInfo([4], [-1], [0], [1], 0, 0, 0, 0, 1);
    expect(shrunk.begin).toEqual([3]);
    expect(shrunk.end).toEqual([4]);
    expect(shrunk.finalShape).toEqual([]);
  });
});

import {spatialDimensionDivides} from './space_to_batch_nd';

describe('spatial block divisibility', () => {
  it('checks the selected axis and permits zero padding and dimensions', () => {
    expect(spatialDimensionDivides(3, [[0, 1]], [2], 0)).toBe(true);
    expect(spatialDimensionDivides(3, [[0, 0]], [2], 0)).toBe(false);
    expect(spatialDimensionDivides(0, [[0, 0]], [2], 0)).toBe(true);
    expect(() => spatialDimensionDivides(3, [[]], [2], 0)).toThrow();
    expect(() => spatialDimensionDivides(3, [[0, 1]], [], 0)).toThrow();
  });
});


describe('shared backend resize and shader metadata', () => {
  it('preserves aligned, unaligned, singleton and empty output scales', () => {
    expect(resizeAxisScale(7, 4, true)).toBe(2);
    expect(resizeAxisScale(7, 4, false)).toBe(1.75);
    expect(resizeAxisScale(7, 1, true)).toBe(7);
    expect(resizeAxisScale(7, 0, true)).toBe(Infinity);
    expect(resizeAxisScale(0, 4, false)).toBe(0);
  });
  it('retains falsy shader entries and rejects missing indices', () => {
    expect(shaderEntry([0], 0)).toBe(0);
    expect(shaderEntry([''], 0)).toBe('');
    expect(shaderEntry([false], 0)).toBe(false);
    expect(() => shaderEntry([], 1)).toThrowError('Missing shader entry at index 1.');
    expect(() => shaderEntry([null], 0)).toThrowError('Missing shader entry at index 0.');
  });
});

describe('optional backend convolution rounding geometry', () => {
  it('preserves omitted and explicit null rounding in two dimensions', () => {
    const shape: [number, number, number, number] = [1, 4, 4, 1];
    const omitted = computePool2DInfo(shape, 1, 2, 1, 0);
    const absent = computePool2DInfo(shape, 1, 2, 1, 0, null);
    expect(absent).toEqual(omitted);
    expect(absent.outShape).toEqual([1, 2, 2, 1]);
    expect(computePool2DInfo(shape, 1, 2, 1, 0, 'floor').outShape)
        .toEqual([1, 2, 2, 1]);
    expect(computePool2DInfo(shape, 1, 2, 1, 0, 'ceil').outShape)
        .toEqual([1, 3, 3, 1]);
    expect(computePool2DInfo(shape, 1, 2, 1, 0, 'round').outShape)
        .toEqual([1, 3, 3, 1]);
  });

  it('preserves omitted and explicit null rounding in three dimensions', () => {
    const shape: [number, number, number, number, number] = [1, 4, 4, 4, 1];
    const omitted = computePool3DInfo(shape, 1, 2, 1, 0);
    const absent = computePool3DInfo(shape, 1, 2, 1, 0, null);
    expect(absent).toEqual(omitted);
    expect(absent.outShape).toEqual([1, 2, 2, 2, 1]);
    expect(computePool3DInfo(shape, 1, 2, 1, 0, 'ceil').outShape)
        .toEqual([1, 3, 3, 3, 1]);
  });
});

describe('shared range and expanded-shape contracts', () => {
  it('retains axis insertion, zero dimensions and the negative-axis bound', () => {
    const shape = [0, 3];
    expect(expandedShape(shape, 0)).toEqual([1, 0, 3]);
    expect(expandedShape(shape, -1)).toEqual([0, 3, 1]);
    expect(expandedShape(shape, -3)).toEqual([1, 0, 3]);
    expect(expandedShape([], 0)).toEqual([1]);
    expect(expandedShape(shape, 3)).toEqual([0, 3, 1]);
    expect(() => expandedShape(shape, -4))
        .toThrowError('Axis must be in the interval [-3, 2]');
    expect(shape).toEqual([0, 3]);
  });

  it('retains the direction-specific empty range and default step rules', () => {
    expect(arrayOps.isEmptyRange(2, 2, 1)).toBeTrue();
    expect(arrayOps.isEmptyRange(0, 3, -1)).toBeTrue();
    expect(arrayOps.isEmptyRange(3, 0, 2)).toBeTrue();
    expect(arrayOps.isEmptyRange(3, 0, 1)).toBeFalse();
    expect(arrayOps.isEmptyRange(3, 0, 0.5)).toBeFalse();
    expect(arrayOps.effectiveRangeStep(3, 0, 1)).toBe(-1);
    expect(arrayOps.effectiveRangeStep(0, 3, 1)).toBe(1);
    expect(arrayOps.effectiveRangeStep(3, 0, -2)).toBe(-2);
  });
});

describe('shared argument reduction ownership', () => {
  it('moves an outer axis innermost, keeps the original shape and releases the transpose', () => {
    const x: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 3]};
    const transposed: TensorInfo = {dataId: {}, dtype: 'float32', shape: [3, 2]};
    const out: TensorInfo = {dataId: {}, dtype: 'int32', shape: [3]};
    const disposed: TensorInfo[] = [];
    expect(axis.runArgReduction(x, 0, 'max', {
      transpose(input, perm) {
        expect(input).toBe(x);
        expect(perm).toEqual([1, 0]);
        return transposed;
      },
      reduce(input, innerAxis, mode) {
        expect(input).toBe(transposed);
        expect(innerAxis).toBe(1);
        expect(mode).toBe('max');
        return out;
      },
      dispose(input) { disposed.push(input); }
    })).toBe(out);
    expect(disposed).toEqual([transposed]);
    expect(x.shape).toEqual([2, 3]);
  });

  it('does not allocate or release a transpose for an innermost axis', () => {
    const x: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 3]};
    const out: TensorInfo = {dataId: {}, dtype: 'int32', shape: [2]};
    expect(axis.runArgReduction(x, -1, 'min', {
      transpose() { throw new Error('Unexpected transpose'); },
      reduce(input, innerAxis, mode) {
        expect(input).toBe(x);
        expect(innerAxis).toBe(1);
        expect(mode).toBe('min');
        return out;
      },
      dispose() { throw new Error('Unexpected disposal'); }
    })).toBe(out);
  });

  it('releases the owned transpose if dispatch fails', () => {
    const x: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 3]};
    const transposed: TensorInfo = {dataId: {}, dtype: 'float32', shape: [3, 2]};
    const disposed: TensorInfo[] = [];
    expect(() => axis.runArgReduction(x, 0, 'max', {
      transpose: () => transposed,
      reduce: () => { throw new Error('dispatch failure'); },
      dispose: input => { disposed.push(input); }
    })).toThrowError('dispatch failure');
    expect(disposed).toEqual([transposed]);
  });
});

describe('shared space/batch geometry', () => {
  it('matches the forward and inverse reshape and permutation geometry', () => {
    expect(arrayOps.spaceBatchGeometry([4, 2, 3, 1], [2, 2], true))
        .toEqual({reshaped: [2, 2, 1, 2, 3, 1],
          permuted: [2, 3, 0, 4, 1, 5], flattened: [1, 4, 6, 1]});
    expect(arrayOps.spaceBatchGeometry([1, 4, 6, 1], [2, 2], false))
        .toEqual({reshaped: [1, 2, 2, 3, 2, 1],
          permuted: [2, 4, 0, 1, 3, 5], flattened: [4, 2, 3, 1]});
  });

  it('retains the specified spatial paddings and zero pads the other axes', () => {
    const spatial = [[1, 2], [3, 4]];
    expect(arrayOps.spatialPaddings(4, 2, spatial))
        .toEqual([[0, 0], [1, 2], [3, 4], [0, 0]]);
    expect(spatial).toEqual([[1, 2], [3, 4]]);
  });
});


describe('slice normalization presence contracts', () => {
  it('normalizes omitted size without altering explicit zero or partial sizes', () => {
    const x: TensorInfo = {shape: [2, 3], dtype: 'float32', dataId: {}};
    expect(slice.parseSliceParams(x, 1)).toEqual([[1, 0], [1, 3]]);
    expect(slice.parseSliceParams(x, 1, null)).toEqual([[1, 0], [1, 3]]);
    expect(slice.parseSliceParams(x, [0, 1], [0])).toEqual([[0, 1], [0, 2]]);
    expect(() => slice.parseSliceParams(x, -1)).toThrowError(/negative begin/);
  });

  it('preserves unknown-dimension missing bounds and validates stride first', () => {
    const sparse = new Array<number>(1);
    const unknown = slice.sliceInfo([-1], sparse, sparse, [1], 0, 0, 0, 0, 0);
    expect(unknown.finalShape).toEqual([-1]);
    expect(unknown.begin).toEqual(Array.from(sparse));
    expect(unknown.end).toEqual(Array.from(sparse));
    expect(Object.keys(unknown.begin)).toEqual(['0']);
    const masked = slice.sliceInfo([4], [], [], [1], 1, 1, 0, 0, 0);
    expect(masked.begin).toEqual([0]);
    expect(masked.end).toEqual([4]);
    expect(() => slice.sliceInfo([4], [], [], [0], 0, 0, 0, 0, 0))
        .toThrowError('strides[0] must be non-zero');
    expect(() => slice.sliceInfo([4], [], [], [1], 0, 0, 0, 0, 0))
        .toThrowError(/Missing dimension/);
  });
});


describe('shared suppression result and comparator contracts', () => {
  it('preserves first duplicate insertion, absent comparator defaults and sparse indexed reads', () => {
    const values = [1, 2, 2, 4];
    expect(binarySearch(values, 2)).toBe(1);
    expect(binarySearch(values, 2, null)).toBe(1);
    binaryInsert(values, 2, null);
    expect(values).toEqual([1, 2, 2, 2, 4]);
    const sparse = new Array<number>(1);
    const seen: number[] = [];
    const compare = (target: number, entry: number) => {seen.push(entry); return 0;};
    expect(binarySearch(sparse, 1, compare)).toBe(0);
    expect(seen.length).toBe(1);
    expect(fixtureChecks.inspectTestOwnProperty(seen, 0).kind).toBe('undefined');
    const proto = [7];
    expect(Reflect.setPrototypeOf(sparse, proto)).toBeTrue();
    expect(binarySearch(sparse, 1, compare)).toBe(0);
    expect(fixtureChecks.requiredTestElement(seen, 1)).toBe(7);
    expect(Object.keys(sparse)).toEqual([]);
  });

  it('returns only the keys for each NMS version and retains zero padding', () => {
    const boxes = new Float32Array([0, 0, 1, 1]);
    const scores = new Float32Array([0.75]);
    const v3 = nonMaxSuppressionV3Impl(boxes, scores, 3, 0.5, 0);
    const v4 = nonMaxSuppressionV4Impl(boxes, scores, 3, 0.5, 0, true);
    const v5 = nonMaxSuppressionV5Impl(boxes, scores, 3, 0.5, 0, 0);
    expect(Object.keys(v3)).toEqual(['selectedIndices']);
    expect(v3.selectedIndices).toEqual([0]);
    expect(Object.keys(v4)).toEqual(['selectedIndices', 'validOutputs']);
    expect(v4.selectedIndices).toEqual([0, 0, 0]);
    expect(v4.validOutputs).toBe(1);
    expect(Object.keys(v5)).toEqual(['selectedIndices', 'selectedScores']);
    expect(v5.selectedScores).toEqual([0.75]);
  });
});
